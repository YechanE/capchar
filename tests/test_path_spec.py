"""P4 완료 기준: 네 가지 입력 방식(프리셋 · 클릭/번호 입력 · 드로잉 · CSV) 모두 미리보기 점과 실제 웨이포인트가 일치."""

import pathlib
import tempfile
import unittest

import numpy as np

from core import frames
from core.path_planner import (PathSpec, base_to_grid, load_path_csv, order_preset, parse_order, save_path_csv,
                               taxel_uv)
from sim.contact import VirtualPad

PITCH = 6.0


class PathSpecTests(unittest.TestCase):
    def setUp(self):
        # 회전 2°, 기울기, 피치가 설계값에서 조금 벗어난 실제 센서를 흉내
        self.pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2,
                              pitch_m=0.00603)
        self.pts = [self.pad.center(1), self.pad.center(4), self.pad.center(13)]

    def assert_preview_matches(self, spec: PathSpec):
        """웨이포인트를 그리드 좌표로 되돌리면 미리보기 점과 같아야 한다 (1 µm 이내)."""
        wps = spec.waypoints(*self.pts, PITCH)
        prev = spec.preview_uv(PITCH)
        self.assertEqual([wp.id for wp in wps], spec.labels())
        self.assertEqual(len(wps), len(prev))
        back = np.array([base_to_grid(wp.p, *self.pts, PITCH) for wp in wps])
        np.testing.assert_allclose(back, prev, atol=1e-3)
        # 웨이포인트는 모두 센서 표면 위에 있다
        T = frames.sensor_frame(*self.pts)
        for wp in wps:
            self.assertLess(abs(float((wp.p - self.pts[0]) @ T[:3, 2])), 1e-9)
        return wps

    def test_presets(self):
        for name in ("raster", "snake", "random"):
            spec = PathSpec.from_order(order_preset(name, seed=4), source=name)
            wps = self.assert_preview_matches(spec)
            self.assertEqual(sorted(wp.id for wp in wps), list(range(1, 17)))

    def test_order_waypoints_are_taxel_centers(self):
        wps = PathSpec.from_order([1, 7, 16]).waypoints(*self.pts, PITCH)
        for wp in wps:
            np.testing.assert_allclose(wp.p, self.pad.center(wp.id), atol=1e-9)

    def test_5_5_mm_pitch_aligns_four_pixel_block_with_taxel_6(self):
        pad = VirtualPad(pitch_m=0.0055)
        pts = [pad.center(1), pad.center(4), pad.center(13)]
        coordinate = PathSpec.from_points([[5.5, 5.5]])
        taxel = PathSpec.from_order([6])
        np.testing.assert_allclose(taxel.preview_uv(5.5), coordinate.preview_uv(5.5))
        np.testing.assert_allclose(coordinate.waypoints(*pts, 5.5)[0].p, pad.center(6), atol=1e-12)
        np.testing.assert_allclose(base_to_grid(pad.center(6), *pts, 5.5), [5.5, 5.5], atol=1e-12)

    def test_click_and_text(self):
        self.assert_preview_matches(PathSpec.from_order([6, 7, 11, 10, 6], source="click"))
        spec = PathSpec.from_order(parse_order("1-4, 8-5, 9"), source="text")
        self.assertEqual(spec.order, [1, 2, 3, 4, 8, 7, 6, 5, 9])
        self.assert_preview_matches(spec)

    def test_draw(self):
        stroke = [[0.0, 0.0], [9.0, 2.0], [12.5, 15.0], [3.0, 18.0]]
        spec = PathSpec.from_stroke(stroke, spacing_mm=1.0)
        uv = spec.preview_uv(PITCH)
        chord = np.linalg.norm(np.diff(uv, axis=0), axis=1)     # 선을 따라 1 mm 간격 → 모서리에서만 직선거리가 짧음
        self.assertTrue(np.all(chord <= 1.0 + 1e-9))
        self.assertGreater(np.mean(np.isclose(chord, 1.0)), 0.9)
        np.testing.assert_allclose(uv[0], stroke[0])
        wps = self.assert_preview_matches(spec)
        self.assertEqual(wps[0].id, "W1")
        # 탁셀 중심을 지나는 그리드 좌표는 그 탁셀 위치와 같다
        np.testing.assert_allclose(PathSpec.from_points([taxel_uv(11, PITCH)]).waypoints(*self.pts, PITCH)[0].p,
                                   self.pad.center(11), atol=1e-9)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            for spec in (PathSpec.from_order([3, 2, 1, 5]),
                         PathSpec.from_stroke([[0, 0], [10, 4], [4, 12]], spacing_mm=2.0)):
                path = pathlib.Path(d) / f"{spec.kind}.csv"
                save_path_csv(spec, path, PITCH)
                back = load_path_csv(path)
                self.assertEqual(back.kind, spec.kind)
                np.testing.assert_allclose(back.preview_uv(PITCH), spec.preview_uv(PITCH), atol=1e-3)
                self.assert_preview_matches(back)

    def test_csv_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "bad.csv"
            p.write_text("taxel\n1\n17\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_path_csv(p)
            p.write_text("x,y\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_path_csv(p)

    def test_to_dict(self):
        self.assertEqual(PathSpec.from_order([1, 2], source="click").to_dict(),
                         {"kind": "order", "source": "click", "order": [1, 2]})
        d = PathSpec.from_points([[0.0, 1.0]], source="csv").to_dict()
        self.assertEqual(d["uv_mm"], [[0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
