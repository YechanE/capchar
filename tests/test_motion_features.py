"""로드셀 한계 정지(경고 · 대기 중 감시 · 한계 바꾸기), 좌표 기록(robot.csv 센서 좌표 · points · trace),
수직·수평 맞추기(정렬 · 센서 좌표 조그 · 저장 위치로 이동)."""

import math
import pathlib
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

from core import frames
from core.experiment import MotionConfig
from core.safety import SafetyLimits, SafetyMonitor
from sim.contact import VirtualPad
from sim.rig import MockRig
from tests.helpers import wait_until

FAST = MotionConfig(z_safe=0.003, z_near=0.0006, v_probe=0.002, v_teach_probe=0.002,
                    kp=1.5e-3, v_force_max=0.003, bias_settle_s=0.2)
ROOT = pathlib.Path(__file__).resolve().parents[1]


class SafetyWarnTests(unittest.TestCase):
    def mon(self, **kw):
        return SafetyMonitor(SafetyLimits(f_stop=2.0, **kw), robot=None, press_sign=-1.0)

    def feed(self, m, forces, t0=0.0, dt=0.001):
        for k, f in enumerate(forces):
            m.check(t0 + k * dt, [0, 0, -f, 0, 0, 0])

    def test_warn_once_then_rearm(self):
        m = self.mon(warn_frac=0.8)
        m.arm()
        got = []
        m.add_warn_listener(lambda f, lim: got.append(round(f, 2)))
        self.feed(m, np.linspace(0, 1.7, 400))           # 1.6 N를 지나며 한 번
        self.feed(m, [1.7] * 50, t0=1)
        self.assertEqual(len(got), 1)
        self.assertFalse(m.estop.is_set())
        self.feed(m, np.linspace(1.7, 1.0, 300), t0=2)  # 0.9 × 1.6 = 1.44 N 아래로 → 재무장
        self.feed(m, np.linspace(1.0, 1.7, 300), t0=3)
        self.assertEqual(len(got), 2)

    def test_always_on_watches_force_but_not_stale(self):
        m = self.mon()
        m.always_on = True                                # armed 아님 (대기 중)
        m.check_stale(last_rx=0.0, now=10.0)              # 10 s 끊김이어도 대기 중에는 정지 안 함
        self.assertFalse(m.estop.is_set())
        self.feed(m, np.linspace(0, 2.5, 1000))
        self.assertTrue(m.estop.is_set())
        self.assertEqual(m.last_trip.source, "force")

    def test_not_armed_not_always_ignores(self):
        m = self.mon()
        self.feed(m, np.linspace(0, 5, 1000))
        self.assertFalse(m.estop.is_set())

    def test_set_limits(self):
        m = self.mon()
        lim = m.set_limits(f_stop=4.5, warn_frac=0.7, d_max=0.002)
        self.assertEqual((lim["f_stop"], lim["warn_frac"], lim["d_max"]), (4.5, 0.7, 0.002))
        with self.assertRaises(KeyError):
            m.set_limits(nope=1)
        with self.assertRaises(ValueError):
            m.set_limits(f_stop=0)


class FrameAngleTests(unittest.TestCase):
    def test_vertical_keeps_yaw(self):
        cur = (Rotation.from_euler("z", 30, degrees=True) * Rotation.from_euler("x", 180 + 4, degrees=True)
               * Rotation.from_euler("y", 3, degrees=True)).as_rotvec()
        rv = frames.vertical_rotvec(cur)
        a = frames.tool_angles([0, 0, 0, *rv])
        self.assertLess(a.tilt_vertical_deg, 1e-6)
        x0 = Rotation.from_rotvec(cur).as_matrix()[:, 0]
        x1 = Rotation.from_rotvec(rv).as_matrix()[:, 0]
        self.assertAlmostEqual(math.degrees(math.atan2(x1[1], x1[0])), math.degrees(math.atan2(x0[1], x0[0])),
                               places=6)

    def test_surface_pose_angles_zero(self):
        pad = VirtualPad(yaw_deg=5.0, tilt_x_deg=1.0, tilt_y_deg=-0.5)
        T = frames.sensor_frame(pad.center(1), pad.center(4), pad.center(13))
        pose = frames.tool_pose(T, pad.center(6), 0.002)
        a = frames.tool_angles(pose, T)
        self.assertLess(a.tilt_surface_deg, 1e-6)
        self.assertLess(abs(a.yaw_deg), 1e-6)
        self.assertAlmostEqual(a.tilt_vertical_deg, pad.tilt_deg, places=6)
        np.testing.assert_allclose([a.su_mm, a.sv_mm, a.sh_mm], [6.0, 6.0, 2.0], atol=1e-6)


class RigMotionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2)
        self.rig = MockRig(tmp.name, pad=self.pad, limits=SafetyLimits(f_stop=3.0), motion=FAST,
                           unlock_delay_s=0.3).start()
        self.addCleanup(self.rig.close)
        self.T = frames.sensor_frame(self.pad.center(1), self.pad.center(4), self.pad.center(13))
        self.do(lambda e: e.set_frame(self.T))

    def do(self, fn, timeout=30):
        return self.rig.exp.submit(fn).result(timeout=timeout)

    def angles(self):
        return frames.tool_angles(self.rig.robot.tcp_pose(), self.T)

    def test_align_surface_from_tilted_pose(self):
        p = self.rig.robot.tcp_pose()
        tilted = (Rotation.from_rotvec(p[3:]) * Rotation.from_euler("xy", [3, -2], degrees=True)).as_rotvec()
        self.do(lambda e: e._guarded_move([*p[:3], *tilted], 0.05))
        self.assertGreater(self.angles().tilt_surface_deg, 3.0)
        res = self.do(lambda e: e.align("surface"))
        self.assertGreater(res["rotated_deg"], 3.0)
        a = self.angles()
        self.assertLess(a.tilt_surface_deg, 0.01)
        self.assertLess(abs(a.yaw_deg), 0.01)
        np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], p[:3], atol=1e-6)   # 위치는 그대로

    def test_align_base_vertical(self):
        self.do(lambda e: e.align("surface"))
        self.assertGreater(self.angles().tilt_vertical_deg, 0.3)                       # 센서가 0.36° 기울어 있음
        self.do(lambda e: e.align("base"))
        self.assertLess(self.angles().tilt_vertical_deg, 0.01)

    def test_align_refused_in_contact_and_when_far(self):
        self.rig.rft.set_extra_force([0, 0, -0.5, 0, 0, 0])
        time.sleep(0.05)
        with self.assertRaisesRegex(RuntimeError, "contact"):
            self.do(lambda e: e.align("surface"))
        self.rig.rft.set_extra_force([0] * 6)
        time.sleep(0.05)
        p = self.rig.robot.tcp_pose()
        far = (Rotation.from_rotvec(p[3:]) * Rotation.from_euler("x", 25, degrees=True)).as_rotvec()
        self.do(lambda e: e._guarded_move([*p[:3], *far], 0.2))
        with self.assertRaisesRegex(ValueError, "rotation"):
            self.do(lambda e: e.align("surface", max_deg=15.0))
        res = self.do(lambda e: e.align("surface"))            # 기본은 각 제한 없음
        self.assertAlmostEqual(res["rotated_deg"], 25.0, delta=1.0)

    def test_sensor_frame_jog_keeps_height(self):
        self.do(lambda e: e.align("surface"))
        h0 = self.angles().sh_mm
        su0 = self.angles().su_mm
        self.do(lambda e: e.jog([0.002, 0, 0], v=0.01, frame="sensor"))
        a = self.angles()
        self.assertAlmostEqual(a.sh_mm, h0, delta=0.002)                                # 표면과 평행 = 수평
        self.assertAlmostEqual(a.su_mm - su0, 2.0, delta=0.002)
        self.do(lambda e: e.jog([0, 0, -0.001], v=0.01, frame="sensor"))
        self.assertAlmostEqual(self.angles().sh_mm, h0 - 1.0, delta=0.002)

    def test_move_to_saved_point(self):
        pose = frames.tool_pose(self.T, self.pad.center(11), 0.002, self.rig.exp.rotvec)
        self.do(lambda e: e.move_to(pose, v=0.02, lift=0.003))
        np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], pose[:3], atol=2e-4)

    def test_coordinate_logs(self):
        log = self.rig.logger
        time.sleep(0.2)
        pt = log.save_point("시작", self.rig.robot.tcp_pose(), self.rig.robot.joint_q())
        self.assertAlmostEqual(pt["sh"], self.angles().sh_mm, places=3)
        name = log.start_trace()
        self.do(lambda e: e.jog([0.003, 0, 0], v=0.01, frame="sensor"))
        log.stop_trace()
        self.do(lambda e: e.jog([-0.003, 0, 0], v=0.01, frame="sensor"))
        log.save_point("", self.rig.robot.tcp_pose())
        self.rig.close()
        robot = pd.read_csv(log.dir / "robot.csv")
        self.assertTrue({"su", "sv", "sh", "tilt_v", "tilt_s", "yaw", "q0"} <= set(robot.columns))
        first = robot["sh"].first_valid_index()                                       # 좌표계를 넣은 뒤부터 채워짐
        self.assertTrue(robot.loc[first:, "sh"].notna().all())
        self.assertGreater(len(robot) - first, 100)
        tr = pd.read_csv(log.dir / name)
        self.assertGreater(len(tr), 30)                                                # 3 mm ÷ 10 mm/s × 125 Hz ≈ 40행
        self.assertAlmostEqual(tr["su"].max() - tr["su"].min(), 3.0, delta=0.05)       # 돌아오는 조그는 빠짐
        self.assertTrue(set(tr["t"]) <= set(robot["t"]))
        pts = pd.read_csv(log.dir / "points.csv")
        self.assertEqual(list(pts["name"]), ["시작", "P2"])
        ev = pd.read_csv(log.dir / "events.csv")
        self.assertEqual(list(ev.loc[ev["event"].str.startswith("TRACE"), "event"]), ["TRACE_START", "TRACE_STOP"])


class IdleWatchProcessTests(unittest.TestCase):
    """장치 프로세스: 대기 중 감시 켬/끔, 경고 알림, 한계 바꾸기."""

    def setUp(self):
        from core.rig_process import RigProxy
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg["mock"] = {"unlock_delay_s": 0.3}
        self.px = RigProxy(cfg, False, tmp.name).start()
        self.addCleanup(self.px.close)
        self.msgs = []
        self.px.on_message = self.msgs.append

    def pump(self, sec, cond=None):
        t_end = time.perf_counter() + sec
        while time.perf_counter() < t_end:
            self.px.poll(0.01)
            if cond and cond():
                return True
        return bool(cond and cond())

    def test_idle_warn_then_trip_and_toggle(self):
        self.assertTrue(self.px.info["watch_idle"])
        lim = self.px.call_sync("set_limits", f_stop=2.0, warn_frac=0.75)
        self.assertEqual(lim["f_stop"], 2.0)
        self.px.call_sync("mock_press", force=1.8, ramp_s=1.0)                   # 90% → 경고만
        self.assertTrue(self.pump(5, lambda: any(m[0] == "warn" for m in self.msgs)))
        self.pump(0.3)
        self.assertFalse(self.px.estop)
        self.px.call_sync("mock_press", force=2.6, ramp_s=1.0)                   # 넘으면 대기 중에도 정지
        self.assertTrue(self.pump(5, lambda: self.px.estop))
        trip = [m for m in self.msgs if m[0] == "trip"]
        self.assertIn("Press force", trip[0][1])
        self.px.call_sync("mock_clear_force")
        self.px.call_sync("recover", timeout=30)
        self.assertTrue(self.pump(3, lambda: not self.px.estop))
        self.px.call_sync("set_watch_idle", on=False)
        self.px.call_sync("mock_press", force=2.6, ramp_s=0.5)
        self.pump(1.5)
        self.assertFalse(self.px.estop)                                          # 끄면 대기 중에는 안 멈춤


if __name__ == "__main__":
    unittest.main()
