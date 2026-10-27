import csv
import json
import pathlib
import tempfile
import threading
import time
import unittest

from core.logger import RunLogger


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def event_names(d):
    return [r[1] for r in read(pathlib.Path(d) / "events.csv")[1:]]


class LoggerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_streams_and_meta(self):
        log = RunLogger(self.tmp.name, meta={"a": 1}, name="t")
        log.start()
        log.phase("HOLD", 7, 0, 2.0)
        for k in range(500):
            log.ft(k * 0.001, [0.1, 0.2, -2.0, 0.0, 0.0, 0.0], 0)
        log.cap(0.1, 0, [10.0] * 16)
        log.put("robot", [0.0, 0.0, 0.4, 0.0, 0.01, 3.14, 0.0, 0.0, 0.0, 0.0, 0.0])
        log.update_meta(frame_T=[[1, 0], [0, 1]])
        log.close()
        ft = read(log.dir / "ft.csv")
        self.assertEqual(ft[0][-2:], ["taxel", "phase"])
        self.assertEqual(len(ft), 501)
        self.assertEqual(ft[1][-2:], ["7", "HOLD"])
        ev = read(log.dir / "events.csv")
        self.assertEqual(ev[1][1], "LOG_START")
        self.assertEqual(ev[2][1:5], ["HOLD", "7", "0", "2.0"])
        self.assertEqual(ev[-1][1], "LOG_STOP")
        self.assertEqual(len(read(log.dir / "cap.csv")[1]), 18)
        self.assertEqual(len(read(log.dir / "robot.csv")), 2)
        meta = json.loads((log.dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["a"], 1)
        self.assertEqual(meta["frame_T"], [[1, 0], [0, 1]])
        self.assertEqual(log.rows["ft"], 500)

    def test_close_without_start_and_unique_dirs(self):
        a = RunLogger(self.tmp.name, name="same")
        b = RunLogger(self.tmp.name, name="same")
        self.assertNotEqual(a.dir, b.dir)
        a.event("X")
        a.close()
        b.close()
        self.assertEqual(event_names(a.dir), ["LOG_START", "X", "LOG_STOP"])

    def test_put_after_close_is_ignored(self):
        log = RunLogger(self.tmp.name)
        log.start()
        log.close()
        log.event("LATE")
        self.assertEqual(event_names(log.dir), ["LOG_START", "LOG_STOP"])

    def test_stop_start_new_folder_and_drop_while_off(self):
        log = RunLogger(self.tmp.name, meta={"a": 1}, name="first", autostart=False)
        log.start()
        self.assertFalse(log.recording)
        self.assertIsNone(log.dir)
        log.ft(0.0, [0] * 6)                           # 꺼져 있을 때는 버린다
        got = []
        log.event_listeners.append(got.append)
        log.event("SEEN_BUT_NOT_LOGGED")
        self.assertEqual(got[-1][1], "SEEN_BUT_NOT_LOGGED")   # 알림은 꺼져 있어도 간다
        log.update_meta(frame_T=[[1.0]])              # 다음 기록 폴더로 이어진다

        other = pathlib.Path(self.tmp.name) / "chosen" / "sub"
        d1 = log.start_recording(root=other, name="my run")
        self.assertEqual(d1.parent, other)
        self.assertTrue(d1.name.endswith("_my_run"))
        self.assertEqual(log.start_recording(), d1)    # 두 번 눌러도 같은 폴더
        for k in range(100):
            log.ft(k * 0.001, [0] * 6)
        pt = log.save_point("p", [0.4, 0, 0.1, 3.14, 0, 0])
        self.assertTrue(pt["logged"])
        synced = threading.Event()
        self.assertEqual(log.stop_recording(on_synced=lambda s: synced.set()), d1)
        self.assertIsNone(log.stop_recording())        # 이미 꺼짐
        log.ft(1.0, [0] * 6)
        pt2 = log.save_point("q", [0.4, 0, 0.1, 3.14, 0, 0])
        self.assertFalse(pt2["logged"])
        with self.assertRaises(RuntimeError):
            log.start_trace()

        d2 = log.start_recording(name="second")
        self.assertNotEqual(d1, d2)
        self.assertEqual(d2.parent, other)             # 저장 폴더는 기억한다
        for k in range(30):
            log.ft(k * 0.001, [0] * 6)
        log.close()
        self.assertEqual(len(read(d1 / "ft.csv")), 101)
        self.assertEqual(len(read(d2 / "ft.csv")), 31)
        self.assertEqual(len(read(d1 / "points.csv")), 2)
        self.assertFalse((d2 / "points.csv").exists())
        self.assertNotIn("SEEN_BUT_NOT_LOGGED", event_names(d1))
        for d in (d1, d2):
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["a"], 1)
            self.assertEqual(meta["frame_T"], [[1.0]])

    def test_stop_does_not_block_on_sync(self):
        """sync.csv 만들기는 따로 돈다: stop_recording은 파일만 닫고 바로 돌아온다."""
        log = RunLogger(self.tmp.name, name="s")
        log.start()

        class SlowClock:
            def stats(self):
                time.sleep(1.0)
                return {}
        log.clock = SlowClock()
        t0 = time.perf_counter()
        log.stop_recording()
        self.assertLess(time.perf_counter() - t0, 0.5)
        log.close()


if __name__ == "__main__":
    unittest.main()
