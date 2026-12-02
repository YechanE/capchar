"""로봇 좌표와 로드셀 샘플의 시각 맞추기 (core/sync.py).

가짜 RFT는 샘플을 만드는 순간의 로봇 위치로 힘을 계산하므로(힘 = 강성 × 압입 깊이), 일정한 속도로
패드를 누르는 동안 sync.csv의 높이 sh와 힘으로 거꾸로 구한 깊이 F/k를 비교하면 시각 오차를 잴 수 있다.
"""

import math
import json
import pathlib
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
        depth_from_pose = s.loc[m, "indent_depth_mm"]                  # mm (표면 아래가 +)
        np.testing.assert_allclose(depth_from_pose, -s.loc[m, "sh"], atol=1e-6)
        np.testing.assert_allclose(rb["indent_depth_mm"], np.maximum(0, -rb["sh"]), atol=1e-4, equal_nan=True)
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


class DepthSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = pathlib.Path(self.tmp.name)
        pad = VirtualPad(tilt_x_deg=25, tilt_y_deg=-15)
        self.T = frames.sensor_frame(pad.center(1), pad.center(4), pad.center(13))
        self.times = [-0.2, 0.5, 1.25, 1.5, 1.75, 2.5, 3.25, 4.0, 4.5, 5.0, 5.2]
        robot = []
        for timestamp, height in enumerate((1.0, 0, -0.2, -0.5, 0.4, -0.1)):
            position = pad.center(6) + height * 1e-3 * self.T[:3, 2]
            robot.append(dict(t=timestamp + 0.2, t_sync=timestamp, x=position[0], y=position[1], z=position[2],
                              rx=0, ry=0, rz=0, vx=0, vy=0, vz=0))
        # 구버전 robot.csv (depth 열 없음)도 위치로부터 SYNC 깊이를 재생성할 수 있어야 한다.
        pd.DataFrame(robot).to_csv(self.run / "robot.csv", index=False)
        pd.DataFrame([dict(t=t, fx=0, fy=0, fz=-1, tx=0, ty=0, tz=0, overload=0,
                           taxel="W1", phase="HOLD") for t in self.times]).to_csv(self.run / "ft.csv", index=False)
        self.write_meta(self.T.tolist())
        pd.DataFrame([
            dict(t=0, event="RUN_START", note=""),
            dict(t=0.2, event="MOVE", note=""),
            dict(t=1.5, event="CONTACT", note=json.dumps({"h_um": -100})),
            dict(t=3.0, event="MOVE", note=""),
            dict(t=4.0, event="CONTACT", note=json.dumps({"h_um": 400})),
            dict(t=5.0, event="IDLE", note=""),
        ]).to_csv(self.run / "events.csv", index=False)

    def write_meta(self, frame):
        (self.run / "meta.json").write_text(json.dumps({"frame_T": frame}), encoding="utf-8")

    def test_depth_is_synchronized_on_tilted_sensor_and_contact_resets_per_point(self):
        stats = make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv").set_index("t")
        np.testing.assert_allclose(sync.loc[[1.25, 1.5, 1.75, 2.5], "indent_depth_mm"],
                                   [0.05, 0.1, 0.15, 0.35], atol=1e-6)
        self.assertTrue(math.isnan(sync.loc[1.25, "contact_depth_mm"]))
        np.testing.assert_allclose(sync.loc[[1.5, 1.75, 2.5], "contact_depth_mm"], [0, 0.05, 0.25], atol=1e-6)
        self.assertTrue(math.isnan(sync.loc[3.25, "contact_depth_mm"]))
        self.assertEqual(sync.loc[4.5, "indent_depth_mm"], 0)
        self.assertAlmostEqual(sync.loc[4.5, "contact_depth_mm"], 0.25, places=6)
        self.assertTrue(math.isnan(sync.loc[5.0, "contact_depth_mm"]))
        for t in (-0.2, 5.2):
            self.assertTrue(math.isnan(sync.loc[t, "indent_depth_mm"]))
            self.assertTrue(math.isnan(sync.loc[t, "contact_depth_mm"]))
        self.assertEqual(len(sync), len(self.times))
        self.assertEqual(stats["rows_with_contact_depth"], 5)

    def test_grid_map_in_meta_gives_sensor_coordinates_through_the_three_points(self):
        # 세 점이 설계와 달라도(여기서는 P13을 2 mm 옆 · 1 mm 멀리) su · sv는 그 점들을 지나는 보간
        pad = VirtualPad(tilt_x_deg=25, tilt_y_deg=-15)
        p1, p4 = pad.center(1), pad.center(4)
        p13 = pad.center(13) + 0.002 * self.T[:3, 0] + 0.001 * self.T[:3, 1]
        G = frames.grid_map(p1, p4, p13, 5.5)
        (self.run / "meta.json").write_text(json.dumps({"frame_T": frames.sensor_frame(p1, p4, p13).tolist(),
                                                        "grid_map": G.tolist()}), encoding="utf-8")
        robot = pd.read_csv(self.run / "robot.csv")
        robot[["x", "y", "z"]] = np.tile(p13, (len(robot), 1))
        robot.to_csv(self.run / "robot.csv", index=False)
        make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv").set_index("t")
        np.testing.assert_allclose(sync.loc[[1.25, 2.5], ["su", "sv", "sh"]].to_numpy(), [[0, 16.5, 0]] * 2, atol=1e-5)

    def test_no_contact_search_leaves_contact_depth_blank(self):
        pd.DataFrame([dict(t=0, event="RUN_START", note="")]).to_csv(self.run / "events.csv", index=False)
        make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv")
        self.assertTrue(sync["contact_depth_mm"].isna().all())
        self.assertTrue(sync["indent_depth_mm"].notna().any())

    def test_empty_contact_events_do_not_prevent_surface_depth_logging(self):
        (self.run / "events.csv").write_text("", encoding="utf-8")
        make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv")
        self.assertTrue(sync["contact_depth_mm"].isna().all())
        self.assertTrue(sync["indent_depth_mm"].notna().any())

    def test_missing_frame_and_insufficient_robot_data_leave_depth_blank(self):
        self.write_meta(None)
        make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv")
        self.assertTrue(sync[["indent_depth_mm", "contact_height_mm", "contact_depth_mm"]].isna().all().all())
        self.write_meta(self.T.tolist())
        robot = pd.read_csv(self.run / "robot.csv").iloc[:1]
        robot.to_csv(self.run / "robot.csv", index=False)
        stats = make_synced(self.run)
        sync = pd.read_csv(self.run / "sync.csv")
        self.assertTrue(sync["indent_depth_mm"].isna().all())
        self.assertEqual(stats["rows_with_depth"], 0)


if __name__ == "__main__":
    unittest.main()
