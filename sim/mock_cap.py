"""가상 4×4 Cap 리드아웃.

채널을 하나씩 순서대로 읽어 frame_hz로 16채널 프레임을 낸다 (현재 실제 보드처럼 전체 약 10 Hz,
첫 채널과 마지막 채널 사이 시차 약 94 ms).

    C_i = C0_i · (1 + S_i · F_eff · w_i) + 잡음
    F   : 압자가 표면을 누르는 힘 (VirtualPad의 강성 모델)
    F_eff = F + η · (F_peak − F) · F / F_peak   제하 중에만 (F < F_peak). η = hysteresis, 기본 0
          → 같은 힘에서 제하 곡선이 가압 곡선보다 높다. 최대 차이는 F = F_peak/2에서 η·F_peak/4.
          F_peak는 접촉할 때마다(F < 0.02 N이면) 새로 잡는다.
    w_i : 압자 끝과 탁셀 i 중심의 면내 거리 d에 대한 exp(−d²/2σ²) → 이웃 탁셀 크로스토크

on_frame(t, frame_id, [16 values]) 형태로 넘기므로, 나중에 만들 실제 Cap 수신 클래스와 같은 자리에 쓴다.
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Callable, List, Optional, Sequence


class MockCapStream(threading.Thread):
    def __init__(self, arm, pad, on_frame: Callable[[float, int, List[float]], None],
                 frame_hz: float = 10.0, c0_pF: Optional[Sequence[float]] = None,
                 sens_per_N: Optional[Sequence[float]] = None, sigma_m: float = 0.0025,
                 noise_rel: float = 3e-4, seed: int = 2, hysteresis: float = 0.0):
        super().__init__(name="mock-cap", daemon=True)
        rng = random.Random(seed)
        n = pad.n * pad.n
        self.arm, self.pad, self.on_frame = arm, pad, on_frame
        self.frame_hz = frame_hz
        self.c0 = list(c0_pF) if c0_pF else [10.0 + rng.uniform(-0.5, 0.5) for _ in range(n)]
        self.sens = list(sens_per_N) if sens_per_N else [0.05 * rng.uniform(0.8, 1.2) for _ in range(n)]
        self.sigma = sigma_m
        self.noise_rel = noise_rel
        self.hysteresis = float(hysteresis)
        self._f_peak = 0.0
        self._rng = random.Random(seed + 1)
        self._alive = True
        self.frames = 0

    def _channel(self, i: int) -> float:
        xyz = self.arm.pose_at(time.perf_counter())
        f = self.pad.surface.force_N(xyz)
        if f < 0.02:
            self._f_peak = 0.0
        self._f_peak = max(self._f_peak, f)
        if self.hysteresis and f < self._f_peak:
            f += self.hysteresis * (self._f_peak - f) * f / self._f_peak
        d = self.pad.in_plane_dist(xyz, i + 1)
        w = math.exp(-d * d / (2 * self.sigma ** 2))
        return self.c0[i] * (1.0 + self.sens[i] * f * w) + self._rng.gauss(0.0, self.c0[i] * self.noise_rel)

    def run(self):
        n = len(self.c0)
        dt = 1.0 / (self.frame_hz * n)
        t_next = time.perf_counter()
        fid = 0
        while self._alive:
            vals = []
            for i in range(n):
                t_next += dt
                wait = t_next - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                vals.append(self._channel(i))
            try:
                self.on_frame(time.perf_counter(), fid, vals)
            except Exception:
                pass
            fid += 1
            self.frames = fid

    def status(self) -> dict:
        """GUI Taxels 창이 실제 센서(GWTactile.status)와 같은 모양으로 읽는다."""
        return {"source": "simulated", "connected": self.is_alive(), "streaming": self.is_alive(), "port": "SIM",
                "host": "", "chips": {}, "bus": None, "rot": 0, "mirror": False, "fps": self.frame_hz,
                "frames": self.frames, "scan_us": 0, "error": None, "cells": []}

    def stop(self):
        self._alive = False
        if self.is_alive():
            self.join(timeout=1.0)
