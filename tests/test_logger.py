import csv
import json
import pathlib
import tempfile
import threading
import time
import unittest

import numpy as np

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

    def test_rate_limits_each_stream_and_keeps_all_events(self):
        log = RunLogger(self.tmp.name, rate_hz=100)
        self.addCleanup(log.close)
        for k in range(1000):
            log.ft(10 + k * 0.001, [0] * 6)
            if k % 2 == 0:
                log.put("robot", [10 + k * 0.001])      # native 500 Hz
            if k % 100 == 0:
                log.cap(10 + k * 0.001, k, [1] * 16)   # native 10 Hz
            log.event("SAMPLE_EVENT")
        log.close()
        self.assertEqual(log.rows["ft"], 100)
        self.assertEqual(log.rows["robot"], 100)
        self.assertEqual(log.rows["cap"], 10)
        self.assertEqual(event_names(log.dir).count("SAMPLE_EVENT"), 1000)
        times = np.array([float(row[0]) for row in read(log.dir / "ft.csv")[1:]])
        np.testing.assert_allclose(np.diff(times), 0.01, atol=1e-6)

    def test_rate_change_full_rate_validation_and_session_reset(self):
        log = RunLogger(self.tmp.name, rate_hz=100)
        self.addCleanup(log.close)
        for k in range(1000):
            log.ft(k * 0.001, [0] * 6)
        log.set_rate_hz(25)
        for k in range(1000):
            log.ft(1 + k * 0.001, [0] * 6)
        log.set_rate_hz(0)
        for k in range(1000):
            log.ft(2 + k * 0.001, [0] * 6)
        for invalid in (-1, float("nan"), float("inf")):
            with self.subTest(rate=invalid), self.assertRaises(ValueError):
                log.set_rate_hz(invalid)
        first = log.stop_recording(wait_sync=True)
        self.assertEqual(log.rows["ft"], 1125)
        self.assertEqual(event_names(first).count("LOG_RATE"), 2)
        meta = json.loads((first / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["logging"]["rate_hz"], 0)
        second = log.start_recording(rate_hz=100)
        log.ft(0.0, [0] * 6)
        log.stop_recording(wait_sync=True)
        third = log.start_recording()
        log.ft(0.001, [0] * 6)                          # 같은 시간 구간이어도 새 세션의 첫 샘플은 저장
        log.close()
        self.assertEqual(len(read(second / "ft.csv")), 2)
        self.assertEqual(len(read(third / "ft.csv")), 2)
        self.assertEqual(log.status()["rate_hz"], 100)

    def test_trace_uses_saved_robot_rate_and_clock_keeps_all_samples(self):
        class Robot:
            def state(self):
                return time.perf_counter(), [0.4, 0, 0.1, 0, 0, 0], [0] * 6, None

        log = RunLogger(self.tmp.name, rate_hz=20, sync_on_close=False)
        self.addCleanup(log.close)
        log.start()
        log.start_trace()
        log.attach_robot(Robot())
        time.sleep(0.4)
        log.close()
        robot = read(log.dir / "robot.csv")[1:]
        trace = read(log.dir / "trace_01.csv")[1:]
        self.assertGreaterEqual(len(robot), 5)
        self.assertLessEqual(len(robot), 12)
        self.assertEqual(trace, robot)
        self.assertGreater(log.clock.n, len(robot) * 3)

    def test_put_after_close_is_ignored(self):
        log = RunLogger(self.tmp.name)
        log.start()
        log.close()
        log.event("LATE")
        self.assertEqual(event_names(log.dir), ["LOG_START", "LOG_STOP"])

    def test_surface_depth_column_uses_sensor_normal_and_stays_blank_without_frame(self):
        from core import frames
        from sim.contact import VirtualPad
        log = RunLogger(self.tmp.name)
        self.addCleanup(log.close)
        pose = [0.4, 0, 0.1, 0, 0, 0]
        _, cols = log._sensor_cols(pose)
        self.assertEqual(cols[-1], "")
        pad = VirtualPad(tilt_x_deg=25, tilt_y_deg=-15)
        T = frames.sensor_frame(pad.center(1), pad.center(4), pad.center(13))
        log.set_frame(T)
        for height in (0.5, 0, -0.3):
            position = pad.center(6) + height * 1e-3 * T[:3, 2]
            _, cols = log._sensor_cols([*position, 0, 0, 0])
            self.assertAlmostEqual(float(cols[2]), height, places=4)
            self.assertAlmostEqual(float(cols[-1]), max(0, -height), places=4)
        self.assertEqual(log.STREAMS["robot"][-1], "indent_depth_mm")
        self.assertEqual(log.base_meta["depth_columns"]["unit"], "mm")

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
