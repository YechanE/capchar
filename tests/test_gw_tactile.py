"""GW_Tactile 센서 수신 (drivers/gw_tactile.py): 모니터와 같은 칸 배치, 스트림 해석, 가짜 호스트로 연결 · 수신,
cap.csv 열, sync.csv에 붙는 탁셀 값."""

import math
import pathlib
import struct
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

from core.logger import RunLogger
from core.sync import make_synced
from drivers.gw_tactile import (ORIENTATIONS, GWTactile, crc16_xmodem, frame_values, grid_pos, orient, parse_grid_r,
                                parse_stream, taxel_cells)
from sim.mock_gw_host import FakeGWHost


def frame_bytes(chips, us=8000, raw=lambda b, a, ch: 400000):
    parts = []
    for b, a in chips:
        vals = [0] * 6
        for ch in (1, 2, 4, 5):
            vals[ch] = raw(b, a, ch)
        parts.append(bytes([b, a]) + struct.pack(">6i", *vals))
    return b"\xa5\x5a" + bytes([len(parts)]) + struct.pack("<I", us) + b"".join(parts)


def wait(cond, sec=3.0):
    end = time.perf_counter() + sec
    while time.perf_counter() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


class LayoutTests(unittest.TestCase):
    def test_default_layout_is_the_monitor_heatmap(self):
        """모니터 tactile_gui.py의 CHIP_BLOCK · CH_POS: r0c0 = 0x37 ch1, r3c3 = 0x34 ch5. 탁셀 k = 행 우선 r·c."""
        cells = taxel_cells()
        self.assertEqual(cells[0], (0, 0, 0x37, 1))
        self.assertEqual(cells[3], (0, 3, 0x36, 4))
        self.assertEqual(cells[12], (3, 0, 0x35, 2))
        self.assertEqual(cells[15], (3, 3, 0x34, 5))
        self.assertEqual([(r, c) for r, c, _, _ in cells], [divmod(k, 4) for k in range(16)])
        self.assertEqual(len({(a, ch) for *_, a, ch in cells}), 16)

    def test_orientations(self):
        self.assertEqual(orient(0, 0, rot=1), (0, 3))           # 시계 방향 90°: 왼쪽 위 → 오른쪽 위
        self.assertEqual(orient(0, 0, rot=2), (3, 3))
        self.assertEqual(orient(0, 0, rot=3), (3, 0))
        self.assertEqual(orient(0, 0, mirror=True), (0, 3))
        layouts = {tuple(taxel_cells(r, m)) for r, m in ORIENTATIONS}
        self.assertEqual(len(layouts), 8)                       # 8가지가 모두 다름
        for r, m in ORIENTATIONS:                               # 어느 방향이든 16칸을 한 번씩
            self.assertEqual(sorted((a, ch) for *_, a, ch in taxel_cells(r, m)),
                             sorted((a, ch) for *_, a, ch in taxel_cells()))

    def test_frame_values_missing_chip_is_nan(self):
        res = {(2, a): struct.pack(">6i", 0, 10 + a, 20 + a, 0, 40 + a, 50 + a) for a in (0x34, 0x35, 0x36)}
        v = frame_values(res, 2, taxel_cells())
        self.assertEqual(v[2], 10 + 0x36)                       # 탁셀 3 = 0x36 ch1
        self.assertTrue(math.isnan(v[0]))                       # 0x37 없음
        self.assertEqual(sum(math.isnan(x) for x in v), 4)


class StreamParseTests(unittest.TestCase):
    def test_frames_split_across_reads_and_noise(self):
        chips = [(1, 0x34), (1, 0x35)]
        f1 = frame_bytes(chips, us=8100, raw=lambda b, a, ch: 1000 * a + ch)
        f2 = frame_bytes(chips, us=8200)
        data = b"stray\r\n" + f1 + f2
        got, rest = [], b""
        for i in range(0, len(data), 7):                        # 7바이트씩 잘려 와도
            fr, rest = parse_stream(rest + data[i:i + 7])
            got += fr
        self.assertEqual([us for _, us in got], [8100, 8200])
        self.assertEqual(struct.unpack_from(">i", got[0][0][(1, 0x35)], 4 * 4)[0], 1000 * 0x35 + 4)
        self.assertEqual(rest, b"")

    def test_false_magic_with_bad_count_resyncs(self):
        f = frame_bytes([(2, 0x37)])
        got, rest = parse_stream(b"\xa5\x5a\x40junk" + f)        # n = 0x40 > 8 → 다음 매직에서
        self.assertEqual(len(got), 1)
        self.assertIn((2, 0x37), got[0][0])

    def test_grid_r_lines_check_crc(self):
        body = bytes([0x21, 24]) + struct.pack(">6i", 0, 5, 6, 0, 7, 8)
        c = crc16_xmodem(body)
        good = (body + bytes([c >> 8, c & 0xFF])).hex()
        bad = (body + bytes([c >> 8, (c + 1) & 0xFF])).hex()
        res, us = parse_grid_r(f"G1 34 {good}\r\nG2 34 {bad}\r\nG1 35 -\r\ngrid: 1 chip(s), 8 ms (8123 us)\r\n")
        self.assertEqual(list(res), [(1, 0x34)])
        self.assertEqual(us, 8123)


class FakeHostTests(unittest.TestCase):
    def setUp(self):
        self.host = FakeGWHost(chips={1: [], 2: [0x34, 0x35, 0x36, 0x37]}, fps=120.0)
        self.frames = []
        self.g = GWTactile("FAKE", serial_factory=self.host.serial,
                           on_frame=lambda t, f, v, e: self.frames.append((t, f, v, e)))

    def tearDown(self):
        self.g.stop()

    def test_connect_picks_the_board_with_chips_and_streams(self):
        st = self.g.connect()
        self.assertEqual((st["host"], st["bus"], st["chips"][2]), ("ESP32-C3", 2, [0x34, 0x35, 0x36, 0x37]))
        self.g.start()
        self.assertTrue(wait(lambda: len(self.frames) > 60))
        self.assertGreater(self.g.status()["fps"], 80)
        t, fid, vals, (scan_us, t_rx) = self.frames[-1]
        self.assertEqual(scan_us, 8100)
        self.assertLessEqual(t, t_rx)
        self.assertTrue(all(395000 < v < 420000 for v in vals))
        self.assertEqual([f for _, f, _, _ in self.frames[:5]], [0, 1, 2, 3, 4])
        ts = [x[0] for x in self.frames]
        self.assertTrue(all(b >= a for a, b in zip(ts, ts[1:])))   # 한 번에 온 프레임도 시각 순서
        # 칩 설정을 바꾸는 명령은 보내지 않는다 (모니터에서 한 설정을 그대로 쓴다)
        self.assertTrue(set(l.split()[0] for l in self.host.lines) <= {"baud", "ver", "bus", "scan", "grid"},
                        self.host.lines)

    def test_pressed_cell_lands_on_the_right_taxel_and_orientation_moves_it(self):
        self.g.connect()
        self.g.start()
        self.host.press(2, 0, 3)                                # 모니터 r0c3 (오른쪽 위)
        n = len(self.frames)
        self.assertTrue(wait(lambda: len(self.frames) > n + 10))
        v = self.frames[-1][2]
        self.assertEqual(int(np.argmax(v)) + 1, 4)              # 그대로면 탁셀 4
        self.g.set_options(rot=3)                               # 반시계 90° → 탁셀 1
        n = len(self.frames)
        self.assertTrue(wait(lambda: len(self.frames) > n + 10))
        self.assertEqual(int(np.argmax(self.frames[-1][2])) + 1, 1)
        self.g.set_options(rot=0, mirror=True)                  # 좌우 뒤집기 → 탁셀 1
        n = len(self.frames)
        self.assertTrue(wait(lambda: len(self.frames) > n + 10))
        self.assertEqual(int(np.argmax(self.frames[-1][2])) + 1, 1)
        self.assertEqual(self.g.meta()["taxel_cells"][0]["monitor"], "T2_r0c3")

    def test_stop_and_reconnect(self):
        self.g.connect()
        self.g.start()
        self.assertTrue(wait(lambda: len(self.frames) > 5))
        self.g.stop()
        self.assertFalse(self.g.connected)
        n = len(self.frames)
        time.sleep(0.2)
        self.assertEqual(len(self.frames), n)
        self.g.connect()
        self.g.start()
        self.assertTrue(wait(lambda: len(self.frames) > n + 5))
        self.assertEqual(self.host.opened, 2)

    def test_unplugged_cable_reports_and_stops(self):
        self.g.connect()
        self.g.start()
        self.assertTrue(wait(lambda: len(self.frames) > 5))
        self.host.unplug = True
        self.assertTrue(wait(lambda: not self.g.connected))
        self.assertIn("Sensor link lost", self.g.status()["error"])

    def test_no_chips_on_the_chosen_board(self):
        g = GWTactile("FAKE", bus=1, serial_factory=self.host.serial)
        with self.assertRaisesRegex(RuntimeError, "No sensor chips found on bus 1"):
            g.connect()
        self.assertFalse(g.connected)
        self.assertIn("bus 1", g.status()["error"])

    def test_no_reply(self):
        self.host.dead = True
        with self.assertRaisesRegex(RuntimeError, "No reply"):
            self.g.connect()


class LoggingTests(unittest.TestCase):
    def test_cap_csv_and_sync_csv_with_real_sensor_columns(self):
        """GWTactile → RunLogger: cap.csv에 raw 정수, 없는 칩은 빈칸, scan_us · t_rx. sync.csv에 그때의 탁셀 값."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = RunLogger(tmp.name, name="cap", cap_extra=("scan_us", "t_rx"), autostart=False)
        log.start()
        host = FakeGWHost(chips={1: [0x34, 0x35, 0x36], 2: []}, fps=100.0)
        g = GWTactile("FAKE", serial_factory=host.serial, on_frame=lambda t, f, v, e: log.cap(t, f, v, e))
        g.connect()
        d = log.start_recording()
        g.start()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.6:                   # ft 1 kHz 흉내 + 로봇 몇 줄
            t = time.perf_counter()
            log.ft(t, [0, 0, -0.1, 0, 0, 0])
            time.sleep(0.001)
        g.stop()
        log.stop_recording(wait_sync=False)
        log.close()
        cap = pd.read_csv(d / "cap.csv")
        self.assertEqual(list(cap.columns), ["t", "frame", *[f"c{i:02d}" for i in range(16)], "scan_us", "t_rx"])
        self.assertGreater(len(cap), 30)
        self.assertTrue(cap["c00"].isna().all())                # 탁셀 1 = 0x37 → 없음 → 빈칸
        self.assertTrue((cap["c02"] == cap["c02"].round()).all())   # raw 정수 그대로
        self.assertEqual(int(cap["scan_us"].iloc[0]), 8100)
        text = (d / "cap.csv").read_text().splitlines()[1]
        self.assertNotIn(".00000", text)
        # sync.csv: robot.csv가 없어도 되게 짧게 만든 기록에 make_synced
        (d / "robot.csv").write_text("t,t_ctrl,t_sync,x,y,z,rx,ry,rz,vx,vy,vz\n" + "".join(
            f"{t0 + k * 0.1:.6f},{k * 0.1},{t0 + k * 0.1:.6f},0.4,0,0.01,0,3.14,0,0,0,0\n" for k in range(8)))
        st = make_synced(d)
        s = pd.read_csv(d / "sync.csv")
        self.assertIn("c02", s.columns)
        self.assertIn("cap_age_ms", s.columns)
        self.assertGreater(st["rows_with_cap"], 0.8 * len(s) - 50)
        sd = s.dropna(subset=["cap_age_ms"])
        row = sd.iloc[len(sd) // 2]
        self.assertLess(row["cap_age_ms"], 60)
        prev = cap[cap["t"] <= row["t"]].iloc[-1]                # 그 ft 시각 이전 마지막 프레임 값
        self.assertEqual(int(row["c02"]), int(prev["c02"]))
        self.assertNotIn("e+05", (d / "sync.csv").read_text())   # raw를 %.7g로 자르지 않음


if __name__ == "__main__":
    unittest.main()
