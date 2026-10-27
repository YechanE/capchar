"""가짜 장치와 실제 코드(RFTSensor, URRobot, SafetyMonitor, RunLogger, Experiment)를 한 번에 연결한다.
시험과 시나리오 스크립트가 같이 쓴다. 실제 장비용 main.py도 같은 순서로 연결하면 된다.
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
from sim.contact import VirtualPad
from sim.mock_cap import MockCapStream
from sim.mock_rft import MockRFTSerial
from sim.mock_robot import MockURBackend

PRESS_SIGN = -1.0


class MockRig:
    def __init__(self, run_root, pad: Optional[VirtualPad] = None, limits: Optional[SafetyLimits] = None,
                 motion: Optional[MotionConfig] = None, run_name: str = "mock", unlock_delay_s: float = 1.0,
                 rft_noise_N: float = 0.005, with_cap: bool = True, watchdog_hz: float = 20.0,
                 extra_meta: Optional[dict] = None, log=None, cap_kwargs: Optional[dict] = None,
                 log_autostart: bool = True):
        self.pad = pad or VirtualPad()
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
            "cap": {"frame_hz": 10.0},
            "ur": {"freq": 500.0},
            "safety": asdict(self.limits),
            "motion": asdict(self.motion),
            "mock_truth": {"origin": list(self.pad.origin), "yaw_deg": self.pad.yaw_deg,
                           "tilt_x_deg": self.pad.tilt_x_deg, "tilt_y_deg": self.pad.tilt_y_deg,
                           "pitch_m": self.pad.pitch_m, "k_N_per_mm": self.pad.k_N_per_mm},
        }
        meta.update(extra_meta or {})
        self.logger = RunLogger(run_root, meta=meta, name=run_name, autostart=log_autostart)
        self.ft_listeners: List[Callable] = []    # GUI 그래프 등: (t, ft, overload), 빨리 끝낼 것
        self.cap_listeners: List[Callable] = []   # (t, frame_id, values)

        def on_sample(t, ft, ov):          # ① RFT 수신 스레드, 1 kHz
            self.safety.check(t, ft, ov)   # 안전 판단이 가장 먼저
            self.logger.ft(t, ft, ov)
            for fn in self.ft_listeners:
                fn(t, ft, ov)

        def on_cap(t, fid, vals):
            self.logger.cap(t, fid, vals)
            for fn in self.cap_listeners:
                fn(t, fid, vals)

        self.sensor = RFTSensor("SIM", press_sign=PRESS_SIGN, on_sample=on_sample, settle_s=0,
                                nominal_rate_hz=self.rft.rate_hz, serial_factory=self.rft.factory(),
                                log_callback=log)
        self.cap = MockCapStream(self.arm, self.pad, on_frame=on_cap, **(cap_kwargs or {})) if with_cap else None
        if self.cap:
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
        if self.cap:
            self.cap.start()
        self.safety.start_watchdog(lambda: self.sensor.last_rx)
        self.exp.start_worker()
        if self._watchdog_hz:
            self.robot.enable_watchdog(self._watchdog_hz)   # 실행 스레드가 이미 kick 중
        return self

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
