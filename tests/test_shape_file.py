"""인덴터 형상 파일 읽기 · 검사 · 윤곽 인덴터, 그리고 센서 경계 안에서 꽉 채우는 경로 (Fit path)."""

import pathlib
import unittest

import numpy as np

from core.indenter import Indenter, preset
from core.path_planner import fit_axis, fit_path, outside_points, snake_grid
from core.shape_file import load_shape, parse_shape_text

SHAPES = pathlib.Path(__file__).resolve().parents[1] / "assets" / "indenter_shapes"
BOUNDS = [-2.0, 18.5]          # config.yaml sensor.bounds_mm, 경계 A = 탁셀 끝 (20.5 mm)
BOUNDS_GAP = [-2.75, 19.25]    # config.yaml sensor.bounds_gap_mm, 경계 B = 탁셀 + 빈 간격 절반 (22 mm)
STEP = 2.75

GOOD = """# 시험용
name: tri
unit: mm
order: ccw
vertices:
  1, 0
  0, 1
  -1, 0
"""


def shape(name):
    return Indenter.from_shape(load_shape(SHAPES / name))


class ShapeFileTests(unittest.TestCase):
    def test_shipped_files_load(self):
        names = {p.name: load_shape(p).name for p in SHAPES.glob("*.txt")}
        self.assertEqual(names, {"+ shape.txt": "+ shape", "r shape.txt": "r shape",
                                 "example_square.shape.txt": "example_square",
                                 "example_cross.shape.txt": "example_cross",
                                 "example_triangle.shape.txt": "example_triangle"})

    def test_file_y_up_becomes_grid_v_down(self):
        s = load_shape(SHAPES / "r shape.txt")
        self.assertEqual(s.vertices[0], (-8.05, 2.73))
        self.assertEqual(s.outline_uv()[0], (-8.05, -2.73))
        ind = Indenter.from_shape(s)
        self.assertEqual(ind.extent_mm(), (-8.05, 2.73, -2.73, 8.05))
        cu, cv = ind.centroid_mm()                    # 파일 무게중심 (−1.78, −1.78) → 앱 (−1.78, +1.78)
        self.assertAlmostEqual(cu, -1.781, places=3)
        self.assertAlmostEqual(cv, 1.781, places=3)

    def test_um_is_converted_to_mm(self):
        s = parse_shape_text(GOOD.replace("unit: mm", "unit: um").replace("1, 0\n  0, 1\n  -1, 0",
                                                                          "1000, 0\n  0, 1000\n  -1000, 0"))
        self.assertEqual(s.vertices, ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)))

    def test_rule_violations_are_rejected(self):
        bad = {
            "order": GOOD.replace("order: ccw", "order: cw"),
            "repeat": GOOD + "  1, 0\n",
            "unknown": GOOD.replace("name: tri", "name: tri\ncolour: red"),
            "missing": GOOD.replace("unit: mm\n", ""),
            "few": "name: a\nunit: mm\norder: ccw\nvertices:\n 0, 0\n 1, 0\n",
            "cross": "name: a\nunit: mm\norder: ccw\nvertices:\n 0,0\n 1,1\n 1,0\n 0,1\n",
            "number": GOOD.replace("0, 1", "0, x"),
        }
        for why, text in bad.items():
            with self.subTest(why), self.assertRaises(ValueError):
                parse_shape_text(text)

    def test_binary_file_error_names_the_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "blob.txt"
            p.write_bytes(bytes(range(256)))
            with self.assertRaisesRegex(ValueError, "blob.txt: not a UTF-8 text file"):
                load_shape(p)

    def test_outline_indenter_round_trip_and_taxels(self):
        ind = shape("+ shape.txt")
        back = Indenter.from_dict(ind.to_dict())
        self.assertEqual(back, ind)
        self.assertTrue(back.is_shape)
        # 센서 가운데 (8.25, 8.25)의 +자: 모서리 탁셀 네 개만 빠진다
        self.assertEqual(ind.covered_taxels((8.25, 8.25), 5.5, 4, 4.0), [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15])

    def test_pixel_indenter_keeps_old_taxel_rule(self):
        ind = preset("2x2")
        self.assertFalse(ind.is_shape)
        self.assertEqual(ind.covered_taxels((0, 0), 5.5, 4, 4.0), [1])
        self.assertEqual(ind.covered_taxels((2.75, 2.75), 5.5, 4, 4.0), [1, 2, 5, 6])
        self.assertEqual(ind.extent_mm(), (-2.75, 2.75, -2.75, 2.75))


class FitPathTests(unittest.TestCase):
    def test_axis_rule(self):
        # 남는 길이 1.47 mm > 0.5: 2.75 간격 4점 + 끝점
        np.testing.assert_allclose(fit_axis(6.05, 15.77), [6.05, 8.8, 11.55, 14.3, 15.77])
        # 남는 길이 0.5 mm ≤ 0.5: 짧은 칸 없이 양쪽 0.25 mm 여백
        np.testing.assert_allclose(fit_axis(1.0, 12.5), [1.25, 4.0, 6.75, 9.5, 12.25])
        np.testing.assert_allclose(fit_axis(3.0, 3.0), [3.0])          # 딱 한 곳
        self.assertEqual(fit_axis(4.0, 3.0), [])                        # 자리 없음

    def test_complex_shapes_stay_inside_both_boundaries(self):
        # assets/indenter_shapes/complex: 별·톱니·고리·나선·하트·µm 단위·TCP가 형상 밖인 것 등
        files = sorted((SHAPES / "complex").glob("*.txt"))
        self.assertEqual(len(files), 15)
        for f in files:
            ind = Indenter.from_shape(load_shape(f))
            for b in (BOUNDS, BOUNDS_GAP):
                with self.subTest(f.name, bounds=b):
                    uv = fit_path(ind, b).spec.uv_mm
                    self.assertGreaterEqual(len(uv), 6)
                    self.assertEqual(outside_points(ind, uv, b), [])
                    allp = (uv[:, None, :] + np.asarray(ind.outline)[None, :, :]).reshape(-1, 2)
                    self.assertTrue(np.all(allp >= b[0] - 1e-9) and np.all(allp <= b[1] + 1e-9))
                    self.assertTrue(np.all(np.linalg.norm(np.diff(uv, axis=0), axis=1) <= STEP + 1e-9))

    def test_snake_keeps_neighbours_one_step_apart(self):
        uv = snake_grid([0, 2.75, 5.5], [0, 2.75])
        np.testing.assert_allclose(uv, [[0, 0], [2.75, 0], [5.5, 0], [5.5, 2.75], [2.75, 2.75], [0, 2.75]])

    def test_counts_and_coverage_for_every_indenter(self):
        # 계획서 실험(감지 영역 A, 2.75 mm, 기준 0.5 mm)과 같은 결과: (점 수, 최소 덮임 %)
        cases = {
            "+ shape.txt": (9, 73), "r shape.txt": (25, 93), "example_square.shape.txt": (25, 99.5),
            "example_cross.shape.txt": (16, 81), "example_triangle.shape.txt": (25, 79),
        }
        inds = {k: shape(k) for k in cases}
        for k, n in (("single", 64), ("2x2", 49), ("4x2", 35), ("4x4", 25)):
            inds[k] = preset(k)
            cases[k] = (n, 99.5)
        for name, ind in inds.items():
            with self.subTest(name):
                res = fit_path(ind, BOUNDS)
                n, cov = cases[name]
                self.assertEqual(len(res.spec), n)
                self.assertGreaterEqual(res.coverage_pct, cov)
                uv = res.spec.uv_mm
                self.assertEqual(outside_points(ind, uv, BOUNDS), [])
                for poly in ind.polygons_mm():               # 모든 점에서 윤곽 꼭짓점이 경계 안
                    allp = (uv[:, None, :] + poly[None, :, :]).reshape(-1, 2)
                    self.assertTrue(np.all(allp >= BOUNDS[0] - 1e-9) and np.all(allp <= BOUNDS[1] + 1e-9))
                steps = np.linalg.norm(np.diff(uv, axis=0), axis=1)
                self.assertTrue(np.all(steps <= STEP + 1e-9))
                us = sorted(set(np.round(uv[:, 0], 9)))
                vs = sorted(set(np.round(uv[:, 1], 9)))
                for i in np.flatnonzero(steps < STEP - 1e-9):   # 짧은 칸은 마지막 열 · 마지막 줄에만
                    a, b = np.round(uv[i], 9), np.round(uv[i + 1], 9)
                    last_col = a[1] == b[1] and {a[0], b[0]} == {us[-2], us[-1]}
                    last_row = a[0] == b[0] and {a[1], b[1]} == {vs[-2], vs[-1]}
                    self.assertTrue(last_col or last_row, (name, i, a, b))

    def test_boundary_b_puts_pixel_blocks_on_the_taxel_lattice(self):
        # 경계 B에서 2×2·4×2·4×4 블록과 핀 하나는 2.75 mm 격자에 딱 맞아 짧은 칸이 없다
        for k, n in (("single", 64), ("2x2", 49), ("4x2", 35), ("4x4", 25)):
            with self.subTest(k):
                res = fit_path(preset(k), BOUNDS_GAP)
                uv = res.spec.uv_mm
                self.assertEqual(len(uv), n)
                self.assertAlmostEqual(res.shortest_mm, STEP)
                self.assertEqual(outside_points(preset(k), uv, BOUNDS_GAP), [])
                if k != "single":                          # 블록 중심이 탁셀 중심(5.5의 배수)을 지난다
                    np.testing.assert_allclose(np.mod(uv + 1e-9, STEP), 1e-9, atol=1e-6)
                    self.assertIn([0.0, 0.0], np.round(uv, 9).tolist())
        # 형상 파일: 점 수 (A, B)
        for name, (na, nb) in {"+ shape.txt": (9, 9), "r shape.txt": (25, 25), "example_square.shape.txt": (25, 36),
                               "example_cross.shape.txt": (16, 25), "example_triangle.shape.txt": (25, 36)}.items():
            with self.subTest(name):
                ind = shape(name)
                self.assertEqual((len(fit_path(ind, BOUNDS).spec), len(fit_path(ind, BOUNDS_GAP).spec)), (na, nb))
                self.assertEqual(outside_points(ind, fit_path(ind, BOUNDS_GAP).spec.uv_mm, BOUNDS_GAP), [])

    def test_default_block_on_taxel_centres_fits_boundary_b(self):
        from core.path_planner import order_preset, taxel_uv
        uv = [taxel_uv(i, 5.5) for i in order_preset("snake")]
        self.assertEqual(outside_points(preset("2x2"), uv, BOUNDS_GAP), [])

    def test_fit_reports_and_rejects_too_big(self):
        res = fit_path(shape("r shape.txt"), BOUNDS)
        d = res.to_dict()
        self.assertEqual((d["points"], d["step_mm"], d["edge_min_mm"]), (25, 2.75, 0.5))
        self.assertAlmostEqual(res.shortest_mm, 1.47, places=2)
        big = Indenter(((0, 0),), (0, 0), outline=((-11, -1), (11, -1), (11, 1), (-11, 1)), name="wide")
        with self.assertRaises(ValueError):
            fit_path(big, BOUNDS)

    def test_default_block_on_taxel_centres_leaves_sensor_area(self):
        # 2×2 블록을 바깥 탁셀 중심에 놓으면 0.75 mm 나간다 → 바깥 12탁셀이 경계 밖으로 표시됨
        from core.path_planner import order_preset, taxel_uv
        uv = [taxel_uv(i, 5.5) for i in order_preset("snake")]
        self.assertEqual(len(outside_points(preset("2x2"), uv, BOUNDS)), 12)


if __name__ == "__main__":
    unittest.main()
