import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from core import frames
from core.path_planner import order_preset, parse_order, resample_polyline, waypoints_from_stroke
from sim.contact import VirtualPad


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2)
        self.p = [self.pad.center(t) for t in (1, 4, 13)]

    def test_frame_recovers_pad_orientation(self):
        T = frames.sensor_frame(*self.p)
        np.testing.assert_allclose(T[:3, 2], self.pad.normal, atol=1e-12)
        np.testing.assert_allclose(T[:3, 0], self.pad.ex, atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], self.pad.center(1), atol=1e-15)
        self.assertAlmostEqual(frames.tilt_deg(T), self.pad.tilt_deg, places=9)
        self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=12)

    def test_level_grid_axes(self):
        x, y = frames.level_grid_axes("+X")
        np.testing.assert_allclose(x, [1, 0, 0])
        np.testing.assert_allclose(y, [0, 1, 0])                  # 위에서 볼 때 반시계 90°
        x, y = frames.level_grid_axes("-Y", flip_cols=True)
        np.testing.assert_allclose(x, [0, -1, 0])
        np.testing.assert_allclose(y, [-1, 0, 0], atol=1e-12)
        x, _ = frames.level_grid_axes("Tool X", tool_rotvec=[math.pi, 0, 0])   # 아래를 향한 툴, 툴 X = 베이스 +X
        np.testing.assert_allclose(x, [1, 0, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            frames.level_grid_axes("Tool X", tool_rotvec=[0, math.pi / 2, 0])  # 툴 X가 연직

    def test_taxel_points_match_pad(self):
        pts = frames.taxel_points(*self.p)
        self.assertEqual(sorted(pts), list(range(1, 17)))
        for t, c in self.pad.centers().items():
            np.testing.assert_allclose(pts[t], c, atol=1e-12)

    def test_tool_points_into_surface(self):
        T = frames.sensor_frame(*self.p)
        rv = frames.tool_rotvec(T)
        R = Rotation.from_rotvec(rv).as_matrix()
        np.testing.assert_allclose(R[:, 2], -T[:3, 2], atol=1e-12)   # 툴 Z = −법선
        np.testing.assert_allclose(R[:, 0], T[:3, 0], atol=1e-12)    # 툴 X = 센서 x̂
        np.testing.assert_allclose(frames.tool_rotvec(np.eye(4)), [math.pi, 0, 0], atol=1e-12)

    def test_tool_pose_height_along_normal(self):
        T = frames.sensor_frame(*self.p)
        pose = frames.tool_pose(T, self.pad.center(6), 0.005)
        np.testing.assert_allclose(np.array(pose[:3]) - self.pad.center(6), 0.005 * self.pad.normal, atol=1e-12)

    def test_closest_rotvec_keeps_same_rotation(self):
        r = np.array([math.pi - 0.01, 0.0, 0.0])
        np.testing.assert_allclose(frames.closest_rotvec(r, [math.pi, 0, 0]), r)
        alt = frames.closest_rotvec(r, [-math.pi, 0, 0])
        self.assertLess(alt[0], -math.pi)
        np.testing.assert_allclose(Rotation.from_rotvec(alt).as_matrix(), Rotation.from_rotvec(r).as_matrix(), atol=1e-12)

    def test_check_teach(self):
        self.assertTrue(frames.check_teach(*self.p, pitch_mm=6.0).ok)
        p1 = self.p[0]
        stretched = [p1, p1 + (self.p[1] - p1) * 6.2 / 6.0, self.p[2]]
        chk = frames.check_teach(*stretched, pitch_mm=6.0)
        self.assertFalse(chk.ok)
        self.assertIn("Pitch", chk.warnings[0])

    def test_grid_to_base(self):
        np.testing.assert_allclose(frames.grid_to_base(*self.p, 6.0, 0.0, 6.0), self.pad.center(2), atol=1e-12)
        np.testing.assert_allclose(frames.grid_to_base(*self.p, 18.0, 18.0, 6.0), self.pad.center(16), atol=1e-12)

    def test_rotate_about_flange_matches_j6(self):
        """J6만 돌린 자세 = UR5e 순기구학에서 q5만 바꾼 자세 (실제 장비 TCP: 축에서 X −50 mm)."""
        from core import ur_kin
        tcp = [-0.05, 0.0, 0.06, 0.0, 0.0, 0.0]
        q = [-0.165491, -1.366427, 2.203523, -2.406834, -1.564552, 1.414748]   # 2026-10-27 실제 기록

        def fk(q):
            T = ur_kin.frames(q)[-1] @ ur_kin.pose_matrix(tcp)
            return T[:3, 3], Rotation.from_matrix(T[:3, :3])

        p0, R0 = fk(q)
        for deg in (30.0, -5.0, 0.1):
            p1, R1 = fk([*q[:5], q[5] + math.radians(deg)])
            got = frames.rotate_about_flange([*p0, *R0.as_rotvec()], tcp, deg)
            np.testing.assert_allclose(got[:3], p1, atol=1e-9)
            self.assertLess((Rotation.from_rotvec(got[3:]) * R1.inv()).magnitude(), 1e-9)
        self.assertAlmostEqual(np.linalg.norm(frames.rotate_about_flange([*p0, *R0.as_rotvec()], tcp, 180.0)[:3] - p0),
                               0.1, places=9)                   # 끝은 반지름 50 mm 원 위로


class GridMapTests(unittest.TestCase):
    """기록한 P1 · P4 · P13이 설계와 달라도(거리 · 각 · 높이 · 거울 배치) 센서 좌표가 그 세 점을 꼭 지난다."""
    CASES = {
        "2026-11-09 (P1 off, tilted)": ([-0.47701, 0.08897, 0.04234], [-0.49196, 0.06892, 0.04026],
                                        [-0.51192, 0.08894, 0.04036]),
        "mirrored (1→4 −Y, 1→13 −X)": ([-0.448, 0.0689, 0.0381], [-0.447, 0.0539, 0.0381], [-0.467, 0.0690, 0.0381]),
        "design": ([0.4, 0.1, 0.02], [0.4165, 0.1, 0.02], [0.4, 0.1165, 0.02]),
    }

    def test_points_land_exactly_on_their_grid_coordinates(self):
        for name, (p1, p4, p13) in self.CASES.items():
            with self.subTest(name):
                G = frames.grid_map(p1, p4, p13, 5.5)
                p1, p4, p13 = map(np.asarray, (p1, p4, p13))
                for p, uv in ((p1, (0, 0)), (p4, (16.5, 0)), (p13, (0, 16.5)), (p4 + p13 - p1, (16.5, 16.5))):
                    np.testing.assert_allclose(frames.to_grid(G, p), [*uv, 0.0], atol=1e-9)
                # 측정 웨이포인트(grid_to_base)와 같은 보간
                for u, v in ((5.5, 11.0), (2.75, 13.75), (-1.0, 18.0)):
                    q = frames.grid_to_base(p1, p4, p13, u, v, 5.5)
                    np.testing.assert_allclose(frames.to_grid(G, q), [u, v, 0.0], atol=1e-9)
                # h = 세 점 평면에서 위로 잰 거리
                nrm = frames.sensor_frame(p1, p4, p13)[:3, 2]
                np.testing.assert_allclose(frames.to_grid(G, p13 + 0.0012 * nrm), [0, 16.5, 1.2], atol=1e-9)
                a = frames.tool_angles([*p4, math.pi, 0, 0], frames.sensor_frame(p1, p4, p13), G)
                np.testing.assert_allclose([a.su_mm, a.sv_mm, a.sh_mm], [16.5, 0, 0], atol=1e-9)


class P1PinnedTests(unittest.TestCase):
    def test_p1_never_moves_whatever_p4_and_p13_are(self):
        # P4 · P13을 아무리 바꿔도 탁셀 1 위치 · 자세 · 센서 원점은 기록한 P1 그대로
        rng = np.random.default_rng(7)
        p1 = np.array([-0.477, 0.089, 0.0423])
        rv1 = (Rotation.from_euler("z", 37, degrees=True) * Rotation.from_rotvec([math.pi, 0, 0])).as_rotvec()
        for _ in range(50):
            p4 = p1 + rng.uniform(-0.03, 0.03, 3) * [1, 1, 0.1]
            p13 = p1 + rng.uniform(-0.03, 0.03, 3) * [1, 1, 0.1]
            if np.linalg.norm(np.cross(p4 - p1, p13 - p1)) < 1e-5:
                continue
            np.testing.assert_array_equal(frames.taxel_points(p1, p4, p13)[1], p1)
            np.testing.assert_allclose(frames.grid_to_base(p1, p4, p13, 0, 0, 5.5), p1, atol=0)
            np.testing.assert_allclose(frames.to_grid(frames.grid_map(p1, p4, p13, 5.5), p1), 0, atol=1e-12)
            T = frames.sensor_frame(p1, p4, p13)                  # 측정 자세 = P1 자세에서 기울기만 (요 그대로)
            np.testing.assert_allclose(frames.tool_z(frames.normal_rotvec(rv1, T)), -T[:3, 2], atol=1e-12)
            np.testing.assert_allclose(frames.sensor_frame(p1, p4, p13)[:3, 3], p1, atol=0)


class TeachMismatchTests(unittest.TestCase):
    def test_good_points_pass_even_with_hand_placement_error(self):
        self.assertEqual(frames.teach_mismatch([0, 0, 0], [0.0168, 0.0004, 0.0003], [-0.0003, 0.0163, -0.0002], 5.5), [])

    def test_points_from_2026_11_09_are_reported_from_p1(self):
        # 실제 기록 (접촉 없이 세 점): 거리 · 각 · 높이를 P1 기준으로 알리고, P1은 기준이라 탓하지 않는다
        p1, p4, p13 = [-0.47701, 0.08897, 0.04234], [-0.49196, 0.06892, 0.04026], [-0.51192, 0.08894, 0.04036]
        lines = frames.teach_mismatch(p1, p4, p13, 5.5)
        self.assertTrue(lines[0].startswith("P1 → P4: 25.0"))
        self.assertIn("P1 → P13: 34.9", lines[1])
        self.assertIn("Angle between them: 53.", lines[2])
        self.assertIn("-2.08 / -1.98 mm", lines[3])
        self.assertIn("P1 is the reference", lines[4])
        self.assertFalse(any("wrong place" in s for s in lines))

    def test_tilted_points_only_report_height(self):
        lines = frames.teach_mismatch([0, 0, 0], [0.0165, 0, 0.002], [0, 0.0165, 0], 5.5)
        self.assertEqual(len(lines), 5)
        self.assertIn("+2.00 / +0.00 mm", lines[3])


class PathTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(order_preset("raster"), list(range(1, 17)))
        self.assertEqual(order_preset("snake"), [1, 2, 3, 4, 8, 7, 6, 5, 9, 10, 11, 12, 16, 15, 14, 13])
        r = order_preset("random", seed=5)
        self.assertEqual(sorted(r), list(range(1, 17)))
        self.assertEqual(r, order_preset("random", seed=5))

    def test_parse_order(self):
        self.assertEqual(parse_order("1-4, 8-5, 9"), [1, 2, 3, 4, 8, 7, 6, 5, 9])
        self.assertEqual(parse_order("16, 1,,"), [16, 1])
        for bad in ("0", "1-17", "a", "3-"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_order(bad)

    def test_resample_and_stroke(self):
        pts = resample_polyline([(0, 0), (10, 0)], 3.0)
        np.testing.assert_allclose(pts[:, 0], [0, 3, 6, 9])
        pad = VirtualPad()
        wps = waypoints_from_stroke([(0, 0), (6, 0)], pad.center(1), pad.center(4), pad.center(13), 6.0, 6.0)
        self.assertEqual([w.id for w in wps], ["W1", "W2"])
        np.testing.assert_allclose(wps[1].p, pad.center(2), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
