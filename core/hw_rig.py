"""실제 장비 배선 (sim/rig.py의 MockRig와 같은 순서·같은 속성).

GUI는 rig.robot · rig.sensor · rig.safety · rig.logger · rig.exp · rig.ft_listeners · rig.cap_listeners만 쓰므로
가짜 장치와 실제 장비를 같은 화면으로 다룬다.

아직 실제 장비에서 돌려 보지 않았다. 첫 연결은 계획서 §9의 시험 순서대로 낮은 속도에서.
Cap: GW_Tactile 센서 (drivers/gw_tactile.py, config cap). 연결이 안 돼도 로봇 · 로드셀은 그대로 켜고,
    화면 Taxels 창의 Reconnect로 다시 붙인다 (cap.error에 이유).
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict
from typing import Callable, List, Optional

from core.experiment import Experiment, MotionConfig
from core.logger import RunLogger
from core.safety import SafetyLimits, SafetyMonitor
from drivers.gw_tactile import GWTactile
from drivers.rft_sensor import RFTSensor
from drivers.ur_robot import URRobot


def serial_port(sec: dict) -> str:
    """config의 직렬 포트. Windows는 port (COM3), Linux는 port_linux (/dev/ttyUSB0)가 있으면 그것을 쓴다."""
    if sys.platform != "win32" and sec.get("port_linux"):
        return str(sec["port_linux"])
    return str(sec["port"])


class HardwareRig:
    def __init__(self, run_root, cfg: dict, limits: Optional[SafetyLimits] = None,
                 motion: Optional[MotionConfig] = None, run_name: str = "run", log=None,
                 log_autostart: bool = True):
        ur, rft = cfg["ur"], cfg["rft"]
        rft_port = serial_port(rft)
        self.cfg = cfg
        capc = cfg.get("cap") or {}
        self.cap_cfg = capc
        self.pad = None                    # 가짜 장치 전용 기능을 GUI가 끄는 데 쓴다
        self.limits = limits or SafetyLimits(**cfg.get("safety", {}))
        self.motion = motion or MotionConfig(**cfg.get("motion", {}))
        self._log = log
        self.robot = URRobot(ur["ip"], float(ur["freq"]), log=log)
        self.robot.setup(ur["tcp"], ur["payload_kg"], ur["cog"])
        self.safety = SafetyMonitor(self.limits, robot=self.robot, press_sign=rft["press_sign"], log=log)
        meta = {
            "mode": "hardware",
            "rft": {"port": rft_port, "press_sign": rft["press_sign"], "rate_hz": rft.get("rate_hz")},
            "ur": {"ip": ur["ip"], "freq": ur["freq"], "tcp": ur["tcp"]},
            "safety": asdict(self.limits),
            "motion": asdict(self.motion),
        }
        sync = cfg.get("sync", {}) or {}
        meta["sync"] = {"rft_latency_s": float(sync.get("rft_latency_s", 0.0))}
        use_cap = bool(capc.get("enabled", True))
        meta["cap"] = {"source": "GW_Tactile" if use_cap else "none"}
        self.logger = RunLogger(run_root, meta=meta, name=run_name,
                                robot_latency_s=float(sync.get("robot_latency_s", 0.0)), autostart=log_autostart,
                                rate_hz=float((cfg.get("logging") or {}).get("rate_hz", 0.0)),
                                cap_extra=("scan_us", "t_rx") if use_cap else ())
        self.ft_listeners: List[Callable] = []
        self.cap_listeners: List[Callable] = []

        def on_sample(t, ft, ov):          # ① RFT 수신 스레드
            self.safety.check(t, ft, ov)   # 안전 판단이 가장 먼저
            self.logger.ft(t, ft, ov, self.safety.is_zeroing)
            for fn in self.ft_listeners:
                fn(t, ft, ov)

        def on_cap(t, fid, vals, extra=()):  # ② 센서 수신 스레드
            self.logger.cap(t, fid, vals, extra)
            for fn in self.cap_listeners:
                fn(t, fid, vals)

        def on_cap_info(info):
            self.logger.base_meta["cap"] = info      # 다음 기록 폴더에도
            self.logger.update_meta(cap=info)

        self.cap = None
        if use_cap:
            self.cap = GWTactile(serial_port({"port": capc.get("port", "auto"), "port_linux": capc.get("port_linux")}),
                                 baud=int(capc.get("baud", 115200)), bus=capc.get("bus", "auto"), on_frame=on_cap,
                                 log=log, rot=int(capc.get("rotate_cw_90", 0)), mirror=bool(capc.get("mirror", False)),
                                 latency_s=float(sync.get("cap_latency_s", 0.0)))
            self.cap.on_info = on_cap_info
        self.sensor = RFTSensor(rft_port, int(rft.get("baud", 921600)), press_sign=rft["press_sign"],
                                on_sample=on_sample, nominal_rate_hz=rft.get("rate_hz"), log_callback=log)
        self.safety.add_listener(lambda info: self.logger.event("TRIP", reason=info.reason, source=info.source))
        self.exp = Experiment(self.robot, self.sensor, self.safety, self.logger, self.motion)
        self._watchdog_hz = float(ur.get("watchdog_hz", 20))

    def start(self):
        self.logger.start()
        self.logger.attach_robot(self.robot, hz=125.0)
        if not self.sensor.connect():
            raise RuntimeError(f"Could not open the RFT on {self.sensor.port}")
        with self.safety.zeroing():        # 바이어스 전 원래 값(툴 무게 · 장착 예압)으로 대기 중 감시가 정지시키지 않게
            self.sensor.start_streaming()
            if not self.sensor.wait_for_data(1.0):
                raise RuntimeError("No data from the RFT (check cable, power and port)")
            self.sensor.bias(True)
            time.sleep(0.1)                # 바이어스가 걸린 샘플이 들어올 때까지 (Experiment._rezero와 같은 시간)
        self.safety.start_watchdog(lambda: self.sensor.last_rx)
        self.exp.start_worker()
        if self._watchdog_hz:
            self.robot.enable_watchdog(self._watchdog_hz)
        self.connect_cap()
        return self

    def connect_cap(self) -> dict:
        """센서를 (다시) 연결하고 수신을 시작한다. 실패해도 예외를 내지 않고 상태(error)로 돌려준다."""
        if self.cap is None:
            return {"source": "none", "connected": False, "error": "cap.enabled is false in config.yaml"}
        try:
            self.cap.connect()
            self.cap.start()
            self.logger.event("CAP_CONNECT", note=f"{self.cap.port} bus {self.cap.bus}")
        except Exception as e:
            if self._log:
                self._log(f"Tactile sensor not connected: {e}")
            self.logger.event("CAP_ERROR", note=str(e))
        return self.cap.status()

    def close(self):
        self.exp.stop_worker()             # 작업 중이면 로봇부터 세운다 (RFT를 끊은 뒤 힘 제어가 돌지 않게)
        self.safety.stop_watchdog()
        if self.cap is not None:
            self.cap.stop()
        self.sensor.disconnect()
        self.logger.close()
        self.robot.disconnect()
