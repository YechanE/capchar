import threading
import time
import unittest

from core.safety import SafetyLimits, SafetyMonitor
from tests.helpers import wait_until


class FakeRobot:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail
        self._lock = threading.Lock()

    def emergency_stop(self):
        with self._lock:
            self.calls += 1
        if self.fail:
            raise RuntimeError("통신 끊김")


def ft_press(f, fx=0.0, fy=0.0, tx=0.0, ty=0.0):
    """누르는 힘 f [N] → press_sign = -1인 센서의 원시 F/T."""
    return [fx, fy, -f, tx, ty, 0.0]


class SafetyTests(unittest.TestCase):
    def make(self, **lim):
        self.robot = FakeRobot(fail=lim.pop("robot_fails", False))
        self.trips = []
        s = SafetyMonitor(SafetyLimits(**lim), robot=self.robot, press_sign=-1.0)
        s.add_listener(self.trips.append)
        s.arm()
        return s

    def test_force_limit_trips_once(self):
        s = self.make(f_stop=5.0)
        s.check(0.000, ft_press(4.9))
        self.assertFalse(s.estop.is_set())
        s.check(0.010, ft_press(5.1))
        s.check(0.011, ft_press(5.3))
        self.assertTrue(s.estop.is_set())
        self.assertEqual(self.robot.calls, 1)
        self.assertEqual([t.source for t in self.trips], ["force"])

    def test_pulling_force_does_not_trip(self):
        s = self.make(f_stop=5.0)
        s.check(0.0, ft_press(-20.0))
        self.assertFalse(s.estop.is_set())

    def test_not_armed_ignores_samples_but_user_stop_works(self):
        s = self.make(f_stop=1.0)
        s.disarm()
        s.check(0.0, ft_press(50.0))
        self.assertFalse(s.estop.is_set())
        self.assertTrue(s.trip("사용자 STOP 버튼"))
        self.assertEqual(self.trips[-1].source, "user")
        self.assertFalse(s.trip("두 번째 STOP"))
        self.assertEqual(self.robot.calls, 1)

    def test_lateral_torque_overload(self):
        cases = [
            (dict(f_lat=1.0), ft_press(0.5, fx=0.8, fy=0.8), 0, "lateral"),
            (dict(t_max=0.1), ft_press(0.5, ty=-0.12), 0, "torque"),
            (dict(overload_mask=0x01), ft_press(0.5), 0x01, "overload"),
        ]
        for lim, ft, ov, src in cases:
            with self.subTest(src=src):
                s = self.make(**lim)
                s.check(0.0, ft, ov)
                self.assertEqual(self.trips[-1].source, src)

    def test_overload_mask_ignores_other_bits(self):
        s = self.make(overload_mask=0x01)
        s.check(0.0, ft_press(0.5), 0x80)
        self.assertFalse(s.estop.is_set())

    def test_rate_of_rise(self):
        s = self.make(f_stop=6.0, dfdt_max=200.0)
        for k in range(10):                     # 1 ms마다 0.4 N → 400 N/s
            s.check(k * 0.001, ft_press(0.4 * k))
            if s.estop.is_set():
                break
        self.assertEqual(self.trips[-1].source, "rate")
        self.assertLess(self.trips[-1].ft[2] * -1, 6.0, "급상승 판정이 힘 한계보다 먼저 걸려야 함")

        s = self.make(f_stop=6.0, dfdt_max=200.0)
        for k in range(100):                    # 50 N/s 천천히 → 정지 안 함
            s.check(k * 0.001, ft_press(0.05 * k))
        self.assertFalse(s.estop.is_set())

    def test_reset_history_after_bias_step(self):
        s = self.make(dfdt_max=200.0)
        for k in range(5):
            s.check(k * 0.001, ft_press(-0.8))  # 바이어스 전 오프셋
        s.reset_history()
        for k in range(5, 10):
            s.check(k * 0.001, ft_press(0.0))   # 바이어스 후 0 — 계단 변화
        self.assertFalse(s.estop.is_set())

    def test_stale_watchdog_thread(self):
        s = self.make(stale_s=0.02)
        last_rx = [time.perf_counter()]
        s.start_watchdog(lambda: last_rx[0])
        try:
            for _ in range(20):                 # 데이터가 계속 오면 정지 안 함
                last_rx[0] = time.perf_counter()
                time.sleep(0.005)
            self.assertFalse(s.estop.is_set())
            t_stop = time.perf_counter()        # 이후 끊김
            self.assertTrue(wait_until(s.estop.is_set, 0.5))
            self.assertEqual(self.trips[-1].source, "stale")
            self.assertLess(self.trips[-1].t - t_stop, 0.035)
        finally:
            s.stop_watchdog()

    def test_depth_limit(self):
        s = self.make(d_max=0.001)
        s.check_depth(0.0009)
        self.assertFalse(s.estop.is_set())
        s.check_depth(0.0011)
        self.assertEqual(self.trips[-1].source, "depth")

    def test_estop_set_even_if_robot_call_fails(self):
        s = self.make(f_stop=1.0, robot_fails=True)
        s.check(0.0, ft_press(2.0))
        self.assertTrue(s.estop.is_set())
        self.assertEqual(len(self.trips), 1)

    def test_concurrent_trips_stop_robot_once(self):
        s = self.make()
        go = threading.Event()
        threads = [threading.Thread(target=lambda: (go.wait(), s.trip("동시 정지"))) for _ in range(8)]
        for t in threads:
            t.start()
        go.set()
        for t in threads:
            t.join()
        self.assertEqual(self.robot.calls, 1)
        self.assertEqual(len(self.trips), 1)

    def test_reset_clears_estop(self):
        s = self.make(f_stop=1.0)
        s.check(0.0, ft_press(2.0))
        s.reset()
        self.assertFalse(s.estop.is_set())
        self.assertEqual(s.last_trip.source, "force")

    def test_zeroing_ignores_raw_offset_steps(self):
        s = self.make(f_stop=5.0, f_lat=1.0, t_max=0.1, dfdt_max=200.0)
        s.always_on = True
        warned = []
        s.add_warn_listener(lambda f, lim: warned.append(f))
        for k in range(5):
            s.check(k * 0.001, ft_press(0.0))
        with s.zeroing():                       # 바이어스 끔: 원래 값(툴 무게 · 예압)이 계단으로 나옴
            for k in range(5, 15):
                s.check(k * 0.001, ft_press(8.0, fx=2.0, tx=0.3))
            for k in range(15, 25):             # 다시 켬: 0으로 계단 (중력 쪽 오프셋이면 위로 1.5 N)
                s.check(k * 0.001, ft_press(-1.5))
        for k in range(25, 35):
            s.check(k * 0.001, ft_press(0.0))
        self.assertFalse(s.estop.is_set())
        self.assertEqual(warned, [])
        s.check(0.04, ft_press(5.5))            # 끝나면 다시 본다
        self.assertEqual(self.trips[-1].source, "force")

    def test_zeroing_still_stops_on_overload_and_user(self):
        s = self.make(overload_mask=0x01)
        with s.zeroing():
            s.check(0.0, ft_press(0.0), 0x01)
            self.assertEqual(self.trips[-1].source, "overload")
            s.reset()
            self.assertTrue(s.trip("사용자 STOP 버튼"))

    def test_backing_off_allows_residual_force_only_while_falling(self):
        s = self.make(f_stop=2.0, f_lat=0.8)
        s.check(0.0, ft_press(2.3))             # 눌린 채 정지
        self.assertEqual(self.trips[-1].source, "force")
        with s.backing_off(ft_press(2.3, fx=1.0)):
            s.reset()
            for k in range(1, 50):              # 후퇴: 힘이 줄어듦 → 정지 안 함
                s.check(k * 0.001, ft_press(2.3 - 0.04 * k, fx=1.0))
            self.assertFalse(s.estop.is_set())
        s.reset()
        s.check(0.1, ft_press(2.1))             # 끝나면 원래 한계
        self.assertEqual(self.trips[-1].source, "force")

        s = self.make(f_stop=2.0)
        with s.backing_off(ft_press(2.3)):
            for k in range(500):                # 후퇴 방향이 틀려 힘이 커지면 (1 N/s) 2.3 + 0.3 N에서 정지
                s.check(k * 0.001, ft_press(2.3 + 0.001 * k))
                if s.estop.is_set():
                    break
        self.assertEqual(self.trips[-1].source, "force")
        self.assertAlmostEqual(-self.trips[-1].ft[2], 2.6, delta=0.01)


if __name__ == "__main__":
    unittest.main()
