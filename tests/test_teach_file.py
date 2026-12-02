"""티칭 대략 자세 P1 · P2 · P3 파일: 저장(최신 + 기록) · 불러오기 · 잘못된 값 거부."""

import json
import math
import pathlib
import tempfile
import unittest

from core import teach_file

APPROX = [[-0.4770118, 0.0889728, 0.0423450, 1.9918078, -2.4290619, -0.0055942],
          [-0.4919613, 0.0689152, 0.0402631, -2.2927140, 2.1453349, 0.0026337],
          None]


class TeachFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)

    def test_save_writes_latest_and_history_in_pendant_units_and_loads_back(self):
        latest = teach_file.save(self.dir, APPROX, tcp=[-0.05, 0, 0.06, 0, 0, 0])
        self.assertEqual(latest, self.dir / "teach_points.json")
        d = json.loads(latest.read_text(encoding="utf-8"))
        self.assertEqual(d["points"]["P1"]["taxel"], 1)
        self.assertAlmostEqual(d["points"]["P1"]["pose"][0], -477.0118, places=4)    # mm
        self.assertAlmostEqual(d["points"]["P1"]["pose"][3], 1.9918078, places=6)    # rad
        self.assertIsNone(d["points"]["P3"]["pose"])
        teach_file.save(self.dir, APPROX)                                             # 같은 초에 두 번
        self.assertEqual(len(list((self.dir / "history").glob("teach_points_*.json"))), 2)
        back = teach_file.load(latest)
        for a, b in zip(back[:2], APPROX[:2]):
            for x, y in zip(a, b):
                self.assertEqual(x, y)                                       # 비트까지 그대로
        self.assertIsNone(back[2])

    def test_hand_edited_mm_values_win_over_stored_si_values(self):
        latest = teach_file.save(self.dir, APPROX)
        d = json.loads(latest.read_text(encoding="utf-8"))
        d["points"]["P1"]["pose"][0] = -480.0                         # 파일을 열어 mm 값을 고침
        latest.write_text(json.dumps(d), encoding="utf-8")
        self.assertAlmostEqual(teach_file.load(latest)[0][0], -0.480, places=12)
        self.assertEqual(teach_file.load(latest)[1], APPROX[1])

    def test_loads_teach_record_from_run_meta(self):
        meta = self.dir / "meta.json"
        meta.write_text(json.dumps({"mode": "hardware", "teach_record": teach_file.to_dict(APPROX)}), encoding="utf-8")
        self.assertAlmostEqual(teach_file.load(meta)[1][1], APPROX[1][1], places=9)

    def test_bad_files_and_values_are_rejected_with_reason(self):
        cases = {
            "not json": ("{", "not valid JSON"),
            "no points": (json.dumps({"x": 1}), "no 'points'"),
            "all empty": (json.dumps({"points": {"P1": None, "P2": None, "P3": None}}), "no recorded point"),
            "five numbers": (json.dumps({"points": {"P1": {"pose": [1, 2, 3, 4, 5]}}}), "P1: six numbers"),
            "metres in mm": (json.dumps({"points": {"P2": {"pose": [-0.477, 0.089, 0.042, 3.1, 0, 0]}}}), None),
            "far": (json.dumps({"points": {"P1": {"pose": [-4770, 89, 42, 3.1, 0, 0]}}}), "more than 3000 mm"),
            "degrees": (json.dumps({"points": {"P1": {"pose": [-477, 89, 42, 180, 0, 0]}}}), "degrees instead"),
            "nan": ('{"points": {"P1": {"pose": [NaN, 0, 0, 0, 0, 0]}}}', "finite"),
        }
        for name, (text, msg) in cases.items():
            with self.subTest(name):
                f = self.dir / f"{name}.json"
                f.write_text(text, encoding="utf-8")
                if msg is None:                                   # 단위가 이상해도 수 자체는 받아들임
                    self.assertTrue(math.isclose(teach_file.load(f)[1][0], -0.000477))
                    continue
                with self.assertRaisesRegex(ValueError, msg):
                    teach_file.load(f)
        (self.dir / "bin.json").write_bytes(b"\xff\xfe\x00\x81")
        with self.assertRaisesRegex(ValueError, "bin.json: not a text file"):
            teach_file.load(self.dir / "bin.json")


if __name__ == "__main__":
    unittest.main()
