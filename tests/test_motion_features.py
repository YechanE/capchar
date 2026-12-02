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

    def test_normal_keeps_yaw_and_only_fixes_tilt(self):
        pad = VirtualPad(yaw_deg=5.0, tilt_x_deg=3.0, tilt_y_deg=-2.5)                 # 3.9° 기울어진 센서
        T = frames.sensor_frame(pad.center(1), pad.center(4), pad.center(13))
        cur = (Rotation.from_euler("z", 49.4, degrees=True) * Rotation.from_rotvec([math.pi, 0, 0])).as_rotvec()
        before = frames.tool_angles([0, 0, 0, *cur], T)
        self.assertGreater(before.tilt_surface_deg, 3.0)                                # 연직 툴 = 센서와 3.9° 어긋남
        rv = frames.normal_rotvec(cur, T)
        after = frames.tool_angles([0, 0, 0, *rv], T)
        self.assertLess(after.tilt_surface_deg, 1e-6)                                   # 압자 면 ∥ 센서 면
        self.assertAlmostEqual(after.yaw_deg, before.yaw_deg, places=6)                 # 요는 그대로
        z = Rotation.from_rotvec(rv).apply([0, 0, 1])
        np.testing.assert_allclose(z, -T[:3, 2], atol=1e-9)
        self.assertAlmostEqual(math.degrees((Rotation.from_rotvec(rv) * Rotation.from_rotvec(cur).inv()).magnitude()),
                               before.tilt_surface_deg, delta=0.05)                    # 기울기만큼만 돈다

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

    def test_align_normal_keeps_yaw(self):
        p = self.rig.robot.tcp_pose()
        tilted = (Rotation.from_euler("z", 30, degrees=True) * Rotation.from_rotvec(p[3:])
                  * Rotation.from_euler("xy", [3, -2], degrees=True)).as_rotvec()
        self.do(lambda e: e._guarded_move([*p[:3], *tilted], 0.2))
        yaw0 = self.angles().yaw_deg
        res = self.do(lambda e: e.align("normal"))
        self.assertGreater(res["rotated_deg"], 3.0)
        a = self.angles()
        self.assertLess(a.tilt_surface_deg, 0.01)
        self.assertAlmostEqual(a.yaw_deg, yaw0, delta=0.01)
        np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], p[:3], atol=1e-6)

    def _above(self, tid, h, tilt_deg=(0.0, 0.0)):
        """탁셀 tid 위 h [m]로 간다. 압자는 센서 법선에서 tilt_deg만큼 기울인 자세."""
        rv = (Rotation.from_rotvec(frames.tool_rotvec(self.T)) * Rotation.from_euler("xy", tilt_deg, degrees=True))
        pose = frames.tool_pose(self.T, self.pad.center(tid), h, rv.as_rotvec())
        self.do(lambda e: e.move_to(pose, v=0.02, lift=0.003))
        return pose

    def test_press_normal_to_depth_levels_face_and_returns(self):
        start = self._above(6, 0.0005, (2.0, -1.5))                                     # 0.5 mm 위, 2.5° 기울어짐
        self.assertGreater(self.angles().tilt_surface_deg, 2.0)
        names = []
        self.rig.logger.event_listeners.append(lambda row: names.append(row[1]))
        res = self.do(lambda e: e.press_normal(depth=0.0002, v=0.002, hold_s=0.3))
        self.assertEqual(res["mode"], "depth")
        self.assertAlmostEqual(res["rotated_deg"], 2.5, delta=0.1)
        self.assertAlmostEqual(res["h_start_mm"], 0.5, delta=0.01)
        self.assertAlmostEqual(res["h_hold_mm"], -0.2, delta=0.01)                       # 표면 아래 0.2 mm
        self.assertAlmostEqual(res["f_mean"], 8.0 * 0.2, delta=0.2)                     # 8 N/mm × 0.2 mm
        end = self.rig.robot.tcp_pose()
        np.testing.assert_allclose(end[:3], start[:3], atol=2e-5)                       # 출발 자리로 돌아옴
        a = self.angles()
        self.assertLess(a.tilt_surface_deg, 0.01)                                       # 압자 면 ∥ 센서 면
        self.assertFalse(self.rig.safety.armed)
        self.assertEqual([n for n in names if n.startswith("MANUAL")],
                         ["MANUAL_PRESS_START", "MANUAL_LEVEL", "MANUAL_DESCEND", "MANUAL_PRESS", "MANUAL_HOLD",
                          "MANUAL_RELEASE", "MANUAL_RETRACT", "MANUAL_PRESS_DONE"])

    def test_press_normal_path_stays_on_the_normal(self):
        self._above(11, 0.003)
        seen = []
        e = self.rig.exp
        orig = e._tick

        def tick():
            seen.append(self.rig.robot.tcp_pose()[:3])
            orig()
        e._tick = tick
        try:
            self.do(lambda e: e.press_normal(depth=0.0001, v=0.003, hold_s=0.1))
        finally:
            e._tick = orig
        d = np.asarray(seen) - self.pad.center(11)
        lateral = np.linalg.norm(d - np.outer(d @ self.T[:3, 2], self.T[:3, 2]), axis=1)
        self.assertLess(lateral.max(), 2e-5)                                            # 옆으로 0.02 mm 안
        self.assertAlmostEqual(float((d @ self.T[:3, 2]).min()), -0.0001, delta=1.5e-5)

    def test_press_normal_to_force(self):
        start = self._above(1, 0.0008)
        res = self.do(lambda e: e.press_normal(force=1.0, v=0.002, hold_s=0.4, ramp_Nps=4.0))
        self.assertEqual(res["mode"], "force")
        self.assertAlmostEqual(res["f_mean"], 1.0, delta=0.15)
        self.assertAlmostEqual(res["contact_h_mm"], 0.0, delta=0.05)
        self.assertAlmostEqual(res["h_hold_mm"], -1.0 / 8.0, delta=0.03)
        np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], start[:3], atol=2e-5)
        self.assertFalse(self.rig.safety.estop.is_set())

    def test_press_normal_refusals(self):
        self._above(6, 0.0005)
        e = self.rig.exp
        for kw, msg in [({}, "either"), ({"depth": 1e-4, "force": 1.0}, "either"),
                        ({"depth": 0.01}, "indentation depth limit"), ({"force": 99.0}, "stop limit"),
                        ({"force": 0.1}, "contact threshold"), ({"depth": 1e-4, "v": 0.05}, "Press speed")]:
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, msg):
                self.do(lambda e: e.press_normal(**kw))
        self._above(6, 0.03)
        with self.assertRaisesRegex(ValueError, "above the sensor surface"):
            self.do(lambda e: e.press_normal(depth=1e-4))
        T = e.T
        e.T = None
        try:
            with self.assertRaisesRegex(RuntimeError, "teach first"):
                self.do(lambda e: e.press_normal(depth=1e-4))
        finally:
            e.T = T

    def _tilted_above(self, tid, s, tilt_deg=(3.0, -2.0)):
        """탁셀 tid 중심 바로 위(베이스 +Z) s [m]에서 툴을 tilt_deg만큼 기울인 자세 (좌표계와 상관없이)."""
        rv = (Rotation.from_rotvec([math.pi, 0, 0]) * Rotation.from_euler("xy", tilt_deg, degrees=True)).as_rotvec()
        pose = [*map(float, self.pad.center(tid) + [0.0, 0.0, s]), *map(float, rv)]
        self.do(lambda e: e.move_to(pose, v=0.02, lift=0.003))
        return pose

    def test_press_down_keeps_xy_whatever_the_tilt(self):
        e = self.rig.exp
        contacts = []
        for tilt in ((0.0, 0.0), (3.0, -2.0), (-4.0, 5.0)):                            # 기울기만 바꿔 같은 곳을 누름
            start = self._tilted_above(6, 0.0015, tilt)
            T, G = e.T, e.G
            e.T = e.G = None                                                            # 좌표계 만들기 전
            seen = []
            orig = e._tick

            def tick():
                seen.append(self.rig.robot.tcp_pose())
                orig()
            e._tick = tick
            try:
                res = self.do(lambda e: e.press_down(depth=0.0001, v=0.002, hold_s=0.3, search=0.004))
            finally:
                e._tick = orig
                e.T, e.G = T, G
            self.assertEqual(res["axis"], "base")
            self.assertAlmostEqual(res["tilt_vertical_deg"], math.hypot(*tilt), delta=0.1)
            np.testing.assert_allclose(res["contact_pose"][:2], start[:2], atol=2e-5)  # x · y는 출발점 그대로
            pts = np.asarray([p[:3] for p in seen])
            self.assertLess(np.abs(pts[:, :2] - start[:2]).max(), 2e-5)                 # 바로 아래로만 움직임
            rot = [math.degrees((Rotation.from_rotvec(p[3:]) * Rotation.from_rotvec(start[3:]).inv()).magnitude())
                   for p in seen]
            self.assertLess(max(rot), 0.01)                                             # 툴 자세는 그대로
            np.testing.assert_allclose(Rotation.from_rotvec(res["contact_pose"][3:]).as_matrix(),
                                       Rotation.from_rotvec(start[3:]).as_matrix(), atol=1e-6)
            self.assertAlmostEqual(res["past_contact_mm"], 0.1, delta=0.01)
            self.assertGreater(res["f_mean"], 0.5)
            np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], start[:3], atol=2e-5)
            contacts.append(res["contact_pose"][:3])
        np.testing.assert_allclose(np.ptp(np.asarray(contacts), axis=0), 0, atol=3e-5)   # 기울기와 상관없이 같은 점

    def test_press_down_to_force_and_search_limit(self):
        start = self._tilted_above(11, 0.001, (-2.0, 4.0))
        res = self.do(lambda e: e.press_down(force=1.0, v=0.002, hold_s=0.4, ramp_Nps=4.0, search=0.003))
        self.assertAlmostEqual(res["f_mean"], 1.0, delta=0.15)
        self.assertIn("contact_h_mm", res)                                              # 좌표계가 있으면 높이도
        self.assertAlmostEqual(res["contact_h_mm"], 0.0, delta=0.06)
        np.testing.assert_allclose(self.rig.robot.tcp_pose()[:3], start[:3], atol=2e-5)
        self._tilted_above(11, 0.003, (-2.0, 4.0))
        with self.assertRaisesRegex(RuntimeError, "No contact after 1.0 mm"):
            self.do(lambda e: e.press_down(depth=0.0001, v=0.003, search=0.001))
        self.assertFalse(self.rig.safety.estop.is_set())
        with self.assertRaisesRegex(ValueError, "Search distance"):
            self.do(lambda e: e.press_down(depth=0.0001, search=0.05))

    def test_probe_and_gap_go_straight_down_even_if_tilted(self):
        start = self._tilted_above(6, 0.002, (4.0, -3.0))
        p = self.do(lambda e: e.probe_point(start))
        np.testing.assert_allclose(np.asarray(p)[:2], start[:2], atol=2e-5)             # 바로 아래 = x · y 그대로
        self.assertAlmostEqual(start[2] - p[2], 0.002, delta=0.06e-3)
        q = self.rig.exp._taxel_point(6, start, probe=False, gap_m=0.002)               # 기록한 끝 아래 gap
        np.testing.assert_allclose(q, self.pad.center(6), atol=1e-12)

    def test_normal_follows_height_differences_between_points(self):
        e = self.rig.exp
        p1, p4, p13 = (np.asarray(self.pad.center(k)) for k in (1, 4, 13))
        p13 = p13 + [0.0, 0.0, 0.0024]                                                  # 11-10처럼 P13만 2.4 mm 높게
        approx = [[*map(float, p), math.pi, 0.0, 0.0] for p in (p1, p4, p13)]           # 툴은 연직으로 기록
        try:
            res = self.do(lambda e: e.teach(approx, pitch_mm=6.0, n=4, probe=False))
            n = res.T[:3, 2]
            self.assertAlmostEqual(float(n @ (p4 - p1)), 0.0, places=12)                # 세 점 평면에 수직
            self.assertAlmostEqual(float(n @ (p13 - p1)), 0.0, places=12)
            self.assertGreater(frames.tilt_deg(res.T), 7.0)                             # 높이 차이만큼 기울어짐
            self._above(6, 0.002)
            pose = self.rig.robot.tcp_pose()
            self.do(lambda e: e._guarded_move([*pose[:3], math.pi, 0.0, 0.0], 0.2))     # 연직으로 되돌림
            res = self.do(lambda e: e.align("normal"))
            self.assertGreater(res["rotated_deg"], 7.0)
            np.testing.assert_allclose(frames.tool_z(self.rig.robot.tcp_pose()[3:]), -n, atol=1e-5)
        finally:
            self.do(lambda e: e.set_frame(self.T))

    def test_align_base_vertical(self):
        self.do(lambda e: e.align("normal"))
        self.assertGreater(self.angles().tilt_vertical_deg, 0.3)                       # 센서가 0.36° 기울어 있음
        self.do(lambda e: e.align("base"))
        self.assertLess(self.angles().tilt_vertical_deg, 0.01)

    def test_align_refused_in_contact_and_when_far(self):
        self.rig.rft.set_extra_force([0, 0, -0.5, 0, 0, 0])
        time.sleep(0.05)
        with self.assertRaisesRegex(RuntimeError, "contact"):
            self.do(lambda e: e.align("normal"))
        self.rig.rft.set_extra_force([0] * 6)
        time.sleep(0.05)
        p = self.rig.robot.tcp_pose()
        far = (Rotation.from_rotvec(p[3:]) * Rotation.from_euler("x", 25, degrees=True)).as_rotvec()
        self.do(lambda e: e._guarded_move([*p[:3], *far], 0.2))
        with self.assertRaisesRegex(ValueError, "rotation"):
            self.do(lambda e: e.align("normal", max_deg=15.0))
        res = self.do(lambda e: e.align("normal"))             # 기본은 각 제한 없음
        self.assertAlmostEqual(res["rotated_deg"], 25.0, delta=1.0)

    def test_sensor_frame_jog_keeps_height(self):
        self.do(lambda e: e.align("normal"))
        h0 = self.angles().sh_mm
        su0 = self.angles().su_mm
        self.do(lambda e: e.jog([0.002, 0, 0], v=0.01, frame="sensor"))
        a = self.angles()
        self.assertAlmostEqual(a.sh_mm, h0, delta=0.002)                                # 표면과 평행 = 수평
        self.assertAlmostEqual(a.su_mm - su0, 2.0, delta=0.002)
        self.do(lambda e: e.jog([0, 0, -0.001], v=0.01, frame="sensor"))
        self.assertAlmostEqual(self.angles().sh_mm, h0 - 1.0, delta=0.002)

    def test_rotation_jog_about_tip(self):
        self.do(lambda e: e.align("normal"))
        p0 = self.rig.robot.tcp_pose()
        self.do(lambda e: e.jog_rotate(0, 2.0, frame="sensor"))                         # 센서 x̂ 둘레 +2°
        p1 = self.rig.robot.tcp_pose()
        np.testing.assert_allclose(p1[:3], p0[:3], atol=1e-6)                           # 끝은 그대로
        d = Rotation.from_rotvec(p1[3:]) * Rotation.from_rotvec(p0[3:]).inv()           # 베이스에서 본 회전
        self.assertAlmostEqual(math.degrees(d.magnitude()), 2.0, delta=0.01)
        np.testing.assert_allclose(d.as_rotvec() / d.magnitude(), self.T[:3, 0], atol=1e-3)
        self.assertAlmostEqual(self.angles().tilt_surface_deg, 2.0, delta=0.01)
        self.do(lambda e: e.jog_rotate(2, -3.0, frame="base"))                          # 베이스 Z 둘레 −3°
        p2 = self.rig.robot.tcp_pose()
        d = Rotation.from_rotvec(p2[3:]) * Rotation.from_rotvec(p1[3:]).inv()
        np.testing.assert_allclose(d.as_rotvec(), [0, 0, math.radians(-3.0)], atol=1e-4)
        np.testing.assert_allclose(p2[:3], p0[:3], atol=1e-6)

    def test_wrist_jog_turns_about_flange_axis(self):
        tcp = [-0.05, 0.0, 0.06, 0.0, 0.0, 0.0]                                        # 실제 장비처럼 축에서 떨어진 끝
        self.rig.robot.setup(tcp, 0.35, [0, 0, 0.045])
        p0 = self.rig.robot.tcp_pose()
        flange = lambda p: np.array(p[:3]) - Rotation.from_rotvec(p[3:]).apply(tcp[:3])
        self.do(lambda e: e.jog_wrist(10.0))
        p1 = self.rig.robot.tcp_pose()
        np.testing.assert_allclose(flange(p1), flange(p0), atol=2e-4)                   # 플랜지는 제자리
        self.assertAlmostEqual(np.linalg.norm(np.subtract(p1[:3], p0[:3])), 2 * 0.05 * math.sin(math.radians(5)), delta=2e-4)
        z0, z1 = (Rotation.from_rotvec(p[3:]).apply([0, 0, 1]) for p in (p0, p1))
        np.testing.assert_allclose(z1, z0, atol=1e-6)                                   # 툴 Z(플랜지 축) 방향은 그대로

    def test_wrist_jog_sends_only_j6_on_real_robot(self):
        r = self.rig.robot
        q0 = [-0.165, -1.366, 2.204, -2.407, -1.565, 1.415]
        sent = []

        def move_j(q, v):                               # 실제 UR 대신: 받은 관절 값 기록 + 같은 끝 자세로 이동
            sent.append((list(q), v))
            r.move_l(frames.rotate_about_flange(r.tcp_pose(), r.tcp_offset, math.degrees(q[5] - q0[5])), 0.05)

        r.joint_q, r.move_j = (lambda: list(q0)), move_j
        self.do(lambda e: e.jog_wrist(-5.0))
        self.assertEqual(len(sent), 1)
        q, v = sent[0]
        np.testing.assert_allclose(q[:5], q0[:5], atol=0)                               # J1–J5는 그대로
        self.assertAlmostEqual(q[5] - q0[5], math.radians(-5.0), places=12)
        self.assertEqual(v, 0.1)

    def test_rotation_jog_refused_in_contact(self):
        self.rig.rft.set_extra_force([0, 0, -0.5, 0, 0, 0])
        time.sleep(0.05)
        with self.assertRaisesRegex(RuntimeError, "contact"):
            self.do(lambda e: e.jog_rotate(1, 1.0))
        self.rig.rft.set_extra_force([0] * 6)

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
