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
