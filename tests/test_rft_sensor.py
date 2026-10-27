import statistics
import time
import unittest

from drivers.rft_sensor import CMD_BIAS, RFTSensor
from sim.mock_rft import MockRFTSerial, build_response
from tests.helpers import wait_until

CONST = [1.0, -2.0, -3.5, 0.01, -0.02, 0.005]
ZERO_OFFSET = (0.0,) * 6


def close_to(a, b, tol=0.021):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.sensors = []

    def tearDown(self):
        for s in self.sensors:
            s.disconnect()

    def make(self, dev, **kw):
        samples = []
        s = RFTSensor("SIM", on_sample=lambda t, ft, ov: samples.append((t, ft, ov)),
                      settle_s=0, serial_factory=dev.factory(), **kw)
        self.assertTrue(s.connect())
        self.sensors.append(s)
        return s, samples

    def stream(self, s, seconds):
        self.assertTrue(s.start_streaming())
        self.assertTrue(s.wait_for_data(1.0), "첫 샘플이 오지 않음")
        time.sleep(seconds)

    def test_rate_and_decode(self):
        dev = MockRFTSerial(force_fn=lambda t: CONST, noise_N=0.0, offset=ZERO_OFFSET)
        s, samples = self.make(dev)
        self.stream(s, 0.5)
        s.stop_streaming()
        ts = [x[0] for x in samples]
        rate = (len(ts) - 1) / (ts[-1] - ts[0])
        self.assertTrue(900 < rate < 1100, f"수신률 {rate:.0f} Hz")
        self.assertTrue(close_to(samples[-1][1], CONST))
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(s.stats.bad_frames, 0)

    def test_other_responses_are_not_read_as_force(self):
        dev = MockRFTSerial(force_fn=lambda t: CONST, noise_N=0.0, offset=ZERO_OFFSET, respond_to_rate=True)
        s, samples = self.make(dev)
        self.stream(s, 0.05)
        s.set_data_rate(5)        # 스트리밍 중 응답(ID 15)이 섞여 들어옴
        s.send_command(10)        # 단일 읽기 응답(ID 10)도 섞임
        time.sleep(0.1)
        s.stop_streaming()
        self.assertGreaterEqual(s.stats.other_responses, 2)
        bad = [ft for _, ft, _ in samples if not close_to(ft, CONST)]
        self.assertEqual(bad, [], "다른 명령의 응답이 F/T 값으로 해석됨")

    def test_resync_after_garbage_and_bad_checksum(self):
        dev = MockRFTSerial(force_fn=lambda t: CONST, noise_N=0.0, offset=ZERO_OFFSET)
        s, samples = self.make(dev)
        self.stream(s, 0.05)
        n0 = len(samples)
        dev.inject_bytes(b"\x55\x0b\x00\x01\x02")
        dev.corrupt_next(3)
        time.sleep(0.15)
        s.stop_streaming()
        self.assertGreater(s.stats.bad_frames, 0)
        self.assertGreater(s.stats.dropped_bytes, 0)
        after = samples[n0:]
        self.assertGreater(len(after), 100, "잡음 뒤 수신이 이어지지 않음")
        self.assertTrue(all(close_to(ft, CONST) for _, ft, _ in after))

    def test_bias_is_sent_explicitly(self):
        dev = MockRFTSerial(force_fn=lambda t: [0.0] * 6, noise_N=0.0, offset=(0.4, -0.2, 0.8, 0, 0, 0))
        s, _ = self.make(dev)
        s.flag_bias = 1           # 로컬 상태가 센서와 어긋난 경우 (센서는 실제로 꺼져 있음)
        self.stream(s, 0.02)
        s.set_bias(True)          # 기존 코드라면 '이미 켜짐'으로 보고 아무것도 안 보냄
        time.sleep(0.05)
        self.assertEqual([c[2] for c in dev.commands if c[1] == CMD_BIAS][-1], 1)
        self.assertTrue(close_to(s.latest, [0.0] * 6))
        s.bias(False)
        time.sleep(0.05)
        self.assertEqual([c[2] for c in dev.commands if c[1] == CMD_BIAS][-1], 0)
        self.assertAlmostEqual(s.latest[2], 0.8, delta=0.021)

    def test_freeze_is_visible_through_latest_age(self):
        dev = MockRFTSerial(noise_N=0.0)
        s, _ = self.make(dev)
        self.stream(s, 0.02)
        self.assertLess(s.latest_age(), 0.01)
        dev.freeze()
        time.sleep(0.1)
        self.assertGreater(s.latest_age(), 0.08)
        self.assertTrue(s.is_streaming)
        dev.unfreeze()
        self.assertTrue(wait_until(lambda: s.latest_age() < 0.01, 0.5))

    def test_unplug_ends_stream_without_crash(self):
        dev = MockRFTSerial()
        s, _ = self.make(dev)
        self.stream(s, 0.02)
        dev.unplug(raise_error=True)
        self.assertTrue(wait_until(lambda: not s.is_streaming, 1.0))
        s.disconnect()            # 분리된 상태에서도 예외 없이 닫혀야 함

    def test_stop_right_after_start(self):
        dev = MockRFTSerial()
        s, _ = self.make(dev)
        s.start_streaming()
        s.stop_streaming()
        self.assertFalse(s.stream_thread.is_alive())
        self.assertFalse(s.is_streaming)

    def test_usb_bursts_and_backdating(self):
        def gaps(nominal):
            dev = MockRFTSerial(usb_latency_s=0.016, noise_N=0.0)
            s, samples = self.make(dev, nominal_rate_hz=nominal)
            self.stream(s, 0.3)
            s.stop_streaming()
            ts = [x[0] for x in samples]
            return [b - a for a, b in zip(ts, ts[1:])], s.stats

        raw_gaps, stats = gaps(None)
        self.assertGreater(stats.max_chunk_gap_s, 0.012, "16 ms 묶음 지연이 진단되지 않음")
        self.assertGreater(sum(g < 1e-4 for g in raw_gaps) / len(raw_gaps), 0.5)

        fixed_gaps, _ = gaps(1000.0)
        self.assertLess(sum(g < 1e-4 for g in fixed_gaps) / len(fixed_gaps), 0.1)
        self.assertAlmostEqual(statistics.median(fixed_gaps), 0.001, delta=0.0005)


class ParserTests(unittest.TestCase):
    def test_split_packets_and_0x55_inside_data(self):
        s = RFTSensor("SIM", settle_s=0)
        pkt = build_response(11, [1.0, 0.0, 435.2, 0.0, 0.0, 0.0])   # Fz raw = 0x5500 → 데이터 안에 0x55
        self.assertIn(0x55, pkt[1:])
        data = b"\x00\x55\x13" + pkt + pkt
        s._buf += data[:10]
        self.assertEqual(list(s._packets()), [])
        s._buf += data[10:]
        out = list(s._packets())
        self.assertEqual(len(out), 2)
        for p in out:
            self.assertEqual(p[0], 11)
            ft = s.get_ft_data(p[1:13])
            self.assertAlmostEqual(ft[0], 1.0, places=6)
            self.assertAlmostEqual(ft[2], 435.2, places=6)
        self.assertEqual(len(s._buf), 0)


if __name__ == "__main__":
    unittest.main()
