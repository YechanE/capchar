"""가짜 장치와 실제 코드(RFTSensor, URRobot, SafetyMonitor, RunLogger, Experiment)를 한 번에 연결한다.
시험과 시나리오 스크립트가 같이 쓴다. 실제 장비용 main.py도 같은 순서로 연결하면 된다.

cap_source: "mock" = 가짜 Cap (sim/mock_cap.py, pF, 10 Hz).
            "gw"   = 실제 센서 수신 코드(drivers/gw_tactile.GWTactile)에 가짜 GW_Tactile 호스트(sim/mock_gw_host)를
                     붙인다 (raw 정수, 120 fps, bus 2에 칩 4개). 값은 가상 패드의 힘과 압자 위치로 만든다.
                     cap_mount_rot: 센서를 돌려 붙인 것처럼 모니터 칸 → 실제 탁셀을 시계 방향 90° 단위로 돌린다
                     (Taxels 창 Orientation을 같은 값으로 맞추면 탁셀 번호가 맞는다).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict
from typing import Callable, List, Optional

import numpy as np

from core.experiment import Experiment, MotionConfig
from core.logger import RunLogger
from core.safety import SafetyLimits, SafetyMonitor
from drivers.rft_sensor import RFTSensor
from drivers.ur_robot import URRobot
from drivers.gw_tactile import ADDRS, GWTactile, grid_pos, orient
from sim.contact import VirtualPad
from sim.mock_cap import MockCapStream
from sim.mock_gw_host import FakeGWHost
from sim.mock_rft import MockRFTSerial
from sim.mock_robot import MockURBackend

PRESS_SIGN = -1.0


class MockRig:
    def __init__(self, run_root, pad: Optional[VirtualPad] = None, limits: Optional[SafetyLimits] = None,
                 motion: Optional[MotionConfig] = None, run_name: str = "mock", unlock_delay_s: float = 1.0,
                 rft_noise_N: float = 0.005, with_cap: bool = True, watchdog_hz: float = 20.0,
                 extra_meta: Optional[dict] = None, log=None, cap_kwargs: Optional[dict] = None,
                 log_autostart: bool = True, log_rate_hz: float = 0.0, cap_source: str = "mock",
                 cap_mount_rot: int = 0):
        self.pad = pad or VirtualPad()
        self.cap_source = cap_source if with_cap else "none"
        c1 = self.pad.center(1)
        start = (float(c1[0]), float(c1[1]), float(c1[2]) + 0.01, math.pi, 0.0, 0.0)
        self.backend = MockURBackend(start_pose=start, unlock_delay_s=unlock_delay_s)
        self.arm = self.backend.arm
        self.rft = MockRFTSerial(arm=self.arm, surface=self.pad.surface, press_sign=PRESS_SIGN, noise_N=rft_noise_N)
        self.robot = URRobot("SIM", 500.0, backend=self.backend, log=log)
        self.robot.setup([0, 0, 0.115, 0, 0, 0], 0.35, [0, 0, 0.045])
        self.limits = limits or SafetyLimits(f_stop=3.0)
        self.safety = SafetyMonitor(self.limits, robot=self.robot, press_sign=PRESS_SIGN, log=log)
        self.motion = motion or MotionConfig()
        meta = {
            "mode": "mock",
            "rft": {"port": "SIM", "press_sign": PRESS_SIGN, "rate_hz": self.rft.rate_hz},
            "cap": {"frame_hz": 10.0} if cap_source == "mock" else {"source": "GW_Tactile (simulated host)"},
            "ur": {"freq": 500.0},
            "safety": asdict(self.limits),
            "motion": asdict(self.motion),
            "mock_truth": {"origin": list(self.pad.origin), "yaw_deg": self.pad.yaw_deg,
                           "tilt_x_deg": self.pad.tilt_x_deg, "tilt_y_deg": self.pad.tilt_y_deg,
                           "pitch_m": self.pad.pitch_m, "k_N_per_mm": self.pad.k_N_per_mm},
        }
        meta.update(extra_meta or {})
        self.logger = RunLogger(run_root, meta=meta, name=run_name, autostart=log_autostart, rate_hz=log_rate_hz,
                                cap_extra=("scan_us", "t_rx") if self.cap_source == "gw" else ())
        self.ft_listeners: List[Callable] = []    # GUI 그래프 등: (t, ft, overload), 빨리 끝낼 것
        self.cap_listeners: List[Callable] = []   # (t, frame_id, values)

        def on_sample(t, ft, ov):          # ① RFT 수신 스레드, 1 kHz
            self.safety.check(t, ft, ov)   # 안전 판단이 가장 먼저
            self.logger.ft(t, ft, ov, self.safety.is_zeroing)
            for fn in self.ft_listeners:
                fn(t, ft, ov)

        def on_cap(t, fid, vals, extra=()):
            self.logger.cap(t, fid, vals, extra)
            for fn in self.cap_listeners:
                fn(t, fid, vals)

        self.sensor = RFTSensor("SIM", press_sign=PRESS_SIGN, on_sample=on_sample, settle_s=0,
                                nominal_rate_hz=self.rft.rate_hz, serial_factory=self.rft.factory(),
                                log_callback=log)
        self.gw_host = None
        if self.cap_source == "gw":
            self.gw_host = FakeGWHost(chips={1: [], 2: list(ADDRS)}, fps=120.0, raw=self._gw_raw(int(cap_mount_rot)))
            self.cap = GWTactile("SIM-GW", serial_factory=self.gw_host.serial, on_frame=on_cap, log=log)

            def on_cap_info(info):
                self.logger.base_meta["cap"] = info
                self.logger.update_meta(cap=info)
            self.cap.on_info = on_cap_info
        else:
            self.cap = MockCapStream(self.arm, self.pad, on_frame=on_cap, **(cap_kwargs or {})) if with_cap else None
        if isinstance(self.cap, MockCapStream):
            self.logger.update_meta(mock_truth={**meta["mock_truth"], "cap_c0_pF": self.cap.c0,
                                                "cap_sens_per_N": self.cap.sens,
                                                "cap_sigma_m": self.cap.sigma, "cap_hysteresis": self.cap.hysteresis})
        self.safety.add_listener(lambda info: self.logger.event("TRIP", reason=info.reason, source=info.source))
        self.exp = Experiment(self.robot, self.sensor, self.safety, self.logger, self.motion)
        self._watchdog_hz = watchdog_hz

    def start(self):
        self.logger.start()
        self.logger.attach_robot(self.robot, hz=125.0)
        if not self.sensor.connect():
            raise RuntimeError("Simulated RFT failed to connect")
        with self.safety.zeroing():        # HardwareRig.start와 같음: 바이어스 전 원래 값으로 정지시키지 않게
            self.sensor.start_streaming()
            if not self.sensor.wait_for_data(1.0):
                raise RuntimeError("No data from the simulated RFT")
            self.sensor.bias(True)
            time.sleep(0.1)
        if self.cap_source == "gw":
            self.connect_cap()
        elif self.cap:
            self.cap.start()
        self.safety.start_watchdog(lambda: self.sensor.last_rx)
        self.exp.start_worker()
        if self._watchdog_hz:
            self.robot.enable_watchdog(self._watchdog_hz)   # 실행 스레드가 이미 kick 중
        return self

    def _gw_raw(self, mount_rot: int):
        """가짜 호스트의 칩 raw: 모니터 칸 → (붙인 방향대로) 실제 탁셀 → 그 탁셀과 압자 끝 거리 · 누르는 힘."""
        rng = random.Random(7)
        c0 = [400000 + rng.uniform(-20000, 20000) for _ in range(16)]
        sens = [0.25 * rng.uniform(0.8, 1.2) for _ in range(16)]    # 1 N에 약 25 %
        sigma = 0.0025

        def raw(bus, addr, ch, t):
            r, c = grid_pos(addr, ch)
            tr, tc = orient(r, c, mount_rot)
            k = tr * 4 + tc
            xyz = self.arm.pose_at(t)
            f = self.pad.surface.force_N(xyz)
            d = self.pad.in_plane_dist(xyz, k + 1)
            return int(c0[k] * (1.0 + sens[k] * f * math.exp(-d * d / (2 * sigma ** 2))) + rng.gauss(0.0, 800.0))
        return raw

    def connect_cap(self) -> dict:
        """HardwareRig.connect_cap과 같음 (cap_source "gw"일 때만)."""
        if self.cap_source != "gw":
            raise RuntimeError("The simulated sensor is always connected")
        try:
            self.cap.connect()
            self.cap.start()
            self.logger.event("CAP_CONNECT", note=f"{self.cap.port} bus {self.cap.bus}")
        except Exception as e:
            self.logger.event("CAP_ERROR", note=str(e))
        return self.cap.status()

    def approx_teach_poses(self, xy_err_m: float = 0.0001, height_m: float = 0.003, seed: int = 0) -> List[list]:
        """사람이 조그로 탁셀 1·4·13 위에 대략 맞춘 자세 흉내 (수평 오차 ±xy_err_m, 높이 약 height_m)."""
        rng = random.Random(seed)
        n = self.pad.n
        poses = []
        for tid in (1, n, n * (n - 1) + 1):
            c = self.pad.center(tid)
            poses.append([float(c[0]) + rng.uniform(-xy_err_m, xy_err_m),
                          float(c[1]) + rng.uniform(-xy_err_m, xy_err_m),
                          float(c[2]) + height_m, math.pi, 0.0, 0.0])
        return poses

    def close(self):
        self.exp.stop_worker()             # HardwareRig.close와 같음: 작업 중이면 로봇부터 세운다
        self.safety.stop_watchdog()
        if self.cap:
            self.cap.stop()
        self.sensor.disconnect()
        self.logger.close()
        self.backend.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
