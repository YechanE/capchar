"""인덴터 형상: 핀 정규화, 기준 핀 오프셋, 덮는 탁셀, 프리셋, 저장 형식."""

import unittest

import numpy as np

from core.indenter import Indenter, block_centers, preset


class IndenterTests(unittest.TestCase):
    def test_normalizes_to_top_left(self):
        ind = Indenter(((5, 4), (6, 4), (5, 5)), (6, 4), 2.0)
        self.assertEqual(ind.pins, ((0, 0), (0, 1), (1, 0)))
        self.assertEqual(ind.ref, (1, 0))
        self.assertEqual(ind.size, (2, 2))

    def test_offsets_from_reference_pin(self):
        ind = preset("L", 2.0)                                     # (0,0) (0,1) (0,2) (1,2), 기준 = 꺾이는 곳 (0,2)
        off = dict(zip(ind.pins, map(tuple, ind.offsets_mm())))
        self.assertEqual(off[(0, 2)], (0.0, 0.0))
        self.assertEqual(off[(0, 0)], (0.0, -4.0))                 # 위로 두 칸 = −v 4 mm
        self.assertEqual(off[(1, 2)], (2.0, 0.0))
        np.testing.assert_allclose(ind.pins_uv([6.0, 6.0])[ind.pins.index((1, 2))], [8.0, 6.0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Indenter((), (0, 0))
        with self.assertRaises(ValueError):
            Indenter(((0, 0),), (float("nan"), 0))
        with self.assertRaises(ValueError):
            Indenter(((0, 0),), (0, 0), 0.0)

    def test_covered_taxels(self):
        one = preset("single", 2.0)
        self.assertEqual(one.covered_taxels([0, 0], 6.0, 4, 4.0), [1])
        self.assertEqual(one.covered_taxels([3.0, 0], 6.0, 4, 4.0), [])          # 탁셀 사이 틈 (2–4 mm는 비어 있음)
        self.assertEqual(one.covered_taxels([2.5, 0], 6.0, 4, 4.0), [1])         # 핀 끝이 탁셀 1에 0.5 mm 걸침
        wide = Indenter(((0, 0), (1, 0), (2, 0), (3, 0)), (0, 0), 2.0)           # 1×4, 2 mm 칸 = 8 mm
        self.assertEqual(wide.covered_taxels([0, 0], 6.0, 4, 4.0), [1, 2])
        corner = Indenter(((0, 0), (1, 0), (0, 1), (1, 1)), (0, 0), 6.0)
        self.assertEqual(corner.covered_taxels([0, 0], 6.0, 4, 4.0), [1, 2, 5, 6])

    def test_dict_roundtrip_and_label(self):
        ind = preset("1x3", 2.0)
        self.assertEqual(Indenter.from_dict(ind.to_dict()), ind)
        self.assertIn("3 pins · 3×1 · 6 × 2 mm", ind.label())
        with self.assertRaises(ValueError):
            preset("star")

    def test_default_pixels_are_2_75_mm(self):
        self.assertEqual(preset("single").pixel_mm, 2.75)
        self.assertEqual(Indenter.from_dict({"pins": [[0, 0]], "ref": [0, 0]}).pixel_mm, 2.75)
        # 기존에 저장한 픽셀 크기는 그대로 유지한다.
        self.assertEqual(Indenter.from_dict(preset("single", 2.0).to_dict()).pixel_mm, 2.0)

    def test_center_between_pixels_and_normalization(self):
        ind = Indenter(((5, 4), (6, 4), (5, 5), (6, 5)), (5.5, 4.5))
        self.assertEqual(ind.ref, (0.5, 0.5))
        np.testing.assert_allclose(ind.offsets_mm(),
                                   [[-1.375, -1.375], [-1.375, 1.375], [1.375, -1.375], [1.375, 1.375]])
        np.testing.assert_allclose(ind.pins_uv([6, 6]).mean(axis=0), [6, 6])
        self.assertEqual(Indenter.from_dict(ind.to_dict()), ind)
        self.assertEqual(ind.covered_taxels([3, 3], 6, 4, 4), [1, 2, 5, 6])

    def test_center_can_be_in_empty_part_of_shape(self):
        ind = Indenter(((0, 0), (2, 0), (0, 2)), (2 / 3, 2 / 3))
        np.testing.assert_allclose(ind.offsets_mm().mean(axis=0), [0, 0], atol=1e-12)
        self.assertEqual(len(Indenter.from_dict(ind.to_dict()).pins), 3)

    def test_nonfinite_center_is_rejected(self):
        for ref in ((float("nan"), 0), (0, float("inf")), (float("-inf"), 0)):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                Indenter(((0, 0), (1, 1)), ref)

    def test_start_block_and_legacy_grid_alignment(self):
        block = preset("2x2")
        self.assertEqual(block.ref, (0.5, 0.5))
        self.assertEqual(block_centers(block.pins), ((0.5, 0.5),))
        self.assertEqual(block.pixel_mm * 2, 5.5)
        for legacy in (preset("single", 5.5), preset("2x2", 2.0)):
            fixed = legacy.aligned_to_grid()
            self.assertEqual(fixed.pins, legacy.pins)
            self.assertEqual(fixed.ref, legacy.ref)
            self.assertEqual(fixed.pixel_mm, 2.75)
        corner = Indenter(block.pins, (0, 0), 5.5)
        self.assertEqual(corner.aligned_to_grid(), Indenter(block.pins, (0, 0), 2.75))
        extended = preset("4x2").aligned_to_grid()
        self.assertEqual(len(extended.pins), 8)
        self.assertEqual(extended.ref, (0.5, 0.5))

    def test_pixel_and_grid_references_survive_fixed_size_and_roundtrip(self):
        for ref in ((0, 0), (0.5, 0.5), (0.5, 0), (-0.5, -0.5), (-2.5, 1.5)):
            with self.subTest(ref=ref):
                ind = Indenter(preset("2x2").pins, ref).aligned_to_grid()
                self.assertEqual(ind.ref, ref)
                self.assertEqual(Indenter.from_dict(ind.to_dict()).aligned_to_grid(), ind)
                np.testing.assert_allclose(ind.offsets_mm()[0], -np.array(ref) * 2.75)

    def test_start_block_covers_only_its_target_taxel(self):
        block = preset("2x2")
        for tid in range(1, 17):
            row, col = divmod(tid - 1, 4)
            self.assertEqual(block.covered_taxels([col * 5.5, row * 5.5], 5.5, 4, 4.0), [tid])


if __name__ == "__main__":
    unittest.main()
