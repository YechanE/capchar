"""로봇 좌표와 로드셀 샘플의 시각 맞추기 (core/sync.py).

가짜 RFT는 샘플을 만드는 순간의 로봇 위치로 힘을 계산하므로(힘 = 강성 × 압입 깊이), 일정한 속도로
패드를 누르는 동안 sync.csv의 높이 sh와 힘으로 거꾸로 구한 깊이 F/k를 비교하면 시각 오차를 잴 수 있다.
"""

import math
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

from core import frames
from core.experiment import MotionConfig
from core.safety import SafetyLimits
from core.sync import ClockMap, make_synced
from sim.contact import VirtualPad
from sim.rig import MockRig

V_MM_S = 2.0
K = 8.0


class ClockMapTests(unittest.TestCase):
    def test_sliding_minimum_offset(self):
        rng = np.random.default_rng(0)
        cm = ClockMap(window_s=2.0)
        offset = 123.456
        errs = []
        for k in range(5000):                       # 500 Hz, 10 s
            t_ctrl = k * 0.002
            lag = 0.0002 + rng.exponential(0.0015)  # 읽기 지연 ≥ 0.2 ms
            t_sync = cm.update(t_ctrl + offset + lag, t_ctrl)
            if k > 500:
                errs.append(t_sync - (t_ctrl + offset))
        errs = np.abs(errs)
        self.assertLess(errs.max(), 0.0005)         # 지연 최솟값(0.2 ms) 근처로 맞춰진다
        self.assertGreater(cm.stats()["read_lag_mean_ms"], 1.0)

    def test_robot_latency_correction(self):
        cm = ClockMap(robot_latency_s=0.004)
        self.assertAlmostEqual(cm.update(10.0, 1.0), 10.0 - 0.004)


class SyncedLogTests(unittest.TestCase):
    def test_pose_matches_force_in_time(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2, k_N_per_mm=K)
        rig = MockRig(tmp.name, pad=pad, limits=SafetyLimits(f_stop=8.0, dfdt_max=1e4, d_max=0.002),
                      motion=MotionConfig(bias_settle_s=0.2), rft_noise_N=0.005, with_cap=False).start()
        T = frames.sensor_frame(pad.center(1), pad.center(4), pad.center(13))
        e = rig.exp

        def press(e):
            e.set_frame(T)
            e._guarded_move(frames.tool_pose(T, pad.center(6), 0.0005, e.rotvec), 0.005)
            e._wait(0.3)
            e._rezero()
            e.safety.arm()
            e.log.phase("PRESS_TEST", 6)
            try:                                    # 법선 방향으로 일정 속도 2 mm/s, 0.5 mm 위에서 0.6 mm까지
                t_end = time.perf_counter() + 0.55
                while time.perf_counter() < t_end:
                    t0 = e.robot.init_period()
                    e._tick()
                    e.robot.speed_l([*(V_MM_S * 1e-3 * e.n_press), 0, 0, 0])
                    e.robot.wait_period(t0)
            finally:
                e._safe_speed_stop()
                e.safety.disarm()
            e._wait(0.1)
            e._guarded_move(frames.tool_pose(T, pad.center(6), 0.003, e.rotvec), 0.01)

        e.submit(press).result(timeout=30)
        rig.close()
        run = rig.logger.dir
        stats = rig.logger.sync_stats
        self.assertNotIn("error", stats)
        self.assertGreater(stats["robot_rate_hz"], 400)               # 제어기 샘플마다 (가짜 500 Hz)
        self.assertLess(stats["robot_gap_max_ms"], 3.0)

        s = pd.read_csv(run / "sync.csv")
        self.assertEqual(len(s), len(pd.read_csv(run / "ft.csv")))  # RFT 샘플마다 한 줄
        rb = pd.read_csv(run / "robot.csv")
        self.assertTrue(rb["t_sync"].notna().all())
        self.assertTrue((rb["t"] - rb["t_sync"] >= -1e-6).all())    # 맞춘 시각은 읽은 시각보다 늦지 않다

        # 누르는 중(1–4 N): 힘이 말하는 깊이와 sync.csv의 높이 비교 → 시각 오차
        m = (s["phase"] == "PRESS_TEST") & (-s["fz"] > 1.0) & (-s["fz"] < 4.0)
        depth_from_force = -s.loc[m, "fz"] / K                         # mm (누르면 fz 음수)
        depth_from_pose = -s.loc[m, "sh"]                              # mm (표면 아래가 +)
        dt_ms = ((depth_from_pose - depth_from_force) / V_MM_S * 1e3).to_numpy()
        self.assertGreater(len(dt_ms), 200)
        print(f"\n  sync timing error: median {np.median(dt_ms):+.3f} ms, "
              f"p5-p95 {np.percentile(dt_ms, 5):+.2f} .. {np.percentile(dt_ms, 95):+.2f} ms, n={len(dt_ms)}")
        self.assertLess(abs(np.median(dt_ms)), 1.0, f"median timing error {np.median(dt_ms):.2f} ms")

    def test_make_synced_rerun(self):
        """기록을 다시 합칠 수 있고 (RFT 지연 보정 포함), 로봇 기록 밖의 행은 빈칸."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rig = MockRig(tmp.name, with_cap=False).start()
        time.sleep(0.5)
        rig.close()
        a = make_synced(rig.logger.dir, rft_latency_s=0.0)
        b = make_synced(rig.logger.dir, rft_latency_s=0.004, out_name="sync_4ms.csv")
        self.assertEqual(a["rows"], b["rows"])
        s4 = pd.read_csv(rig.logger.dir / "sync_4ms.csv")
        s0 = pd.read_csv(rig.logger.dir / "sync.csv")
        self.assertAlmostEqual(float((s0["t"] - s4["t"]).median()), 0.004, places=6)
        self.assertTrue(math.isnan(s0["x"].iloc[0]) or s0["x"].notna().all())


if __name__ == "__main__":
    unittest.main()
