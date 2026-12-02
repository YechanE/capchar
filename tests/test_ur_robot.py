import math
import threading
import time
import unittest

from drivers.ur_robot import RobotCommandError, URRobot
from sim.mock_robot import MockURBackend
from tests.helpers import wait_until

HOME = (0.40, 0.0, 0.20, math.pi, 0.0, 0.0)
TCP = [0.0, 0.0, 0.115, 0.0, 0.0, 0.0]


class URRobotTests(unittest.TestCase):
    def make(self, watchdog_hz=0.0, **arm_kw):
        arm_kw.setdefault("start_pose", HOME)
        arm_kw.setdefault("unlock_delay_s", 0.3)
        self.be = MockURBackend(**arm_kw)
        self.addCleanup(self.be.close)
        r = URRobot("SIM", 500.0, backend=self.be)
        r.setup(TCP, 0.35, [0.0, 0.0, 0.045], watchdog_hz=watchdog_hz)
        return r

    def test_watchdog_without_kicks_blocks_commands(self):
        r = self.make(watchdog_hz=20.0)
        time.sleep(0.12)                              # kick 없이 시간이 흐름
        self.assertFalse(r.is_program_running())
        with self.assertRaises(RobotCommandError):
            r.speed_l([0, 0, -0.005, 0, 0, 0])

    def test_async_move_returns_immediately_and_reaches_target(self):
        r = self.make()
        target = [0.40, 0.0, 0.19, math.pi, 0.0, 0.0]
        t0 = time.perf_counter()
        r.move_l(target, v=0.05)
        self.assertLess(time.perf_counter() - t0, 0.02, "비동기 이동이 블로킹됨")
        ticks = []
        p = r.wait_until_reached(target, tick=lambda: ticks.append(1), timeout=3.0)
        self.assertAlmostEqual(p[2], 0.19, delta=2e-4)
        self.assertGreater(len(ticks), 10, "기다리는 동안 tick()이 불려야 함")

    def test_rejects_pose_below_safety_plane(self):
        r = self.make(safety_plane_z=0.0)
        with self.assertRaises(ValueError):
            r.move_l([0.40, 0.0, -0.001, math.pi, 0.0, 0.0])
        self.assertAlmostEqual(r.tcp_pose()[2], 0.20, places=6)

    def test_speed_limits(self):
        r = self.make()
        with self.assertRaises(ValueError):
            r.speed_l([0, 0, -0.05, 0, 0, 0])          # 50 mm/s > 상한 10 mm/s
        with self.assertRaises(ValueError):
            r.move_l(HOME, v=0.5)                      # 0.5 m/s > 상한 0.25 m/s

    def test_move_j_sends_async_and_checks_limits(self):
        r = self.make()
        sent = []
        r.rc.isJointsWithinSafetyLimits = lambda q: q[5] < 3.0
        r.rc.moveJ = lambda q, v, a, asynchronous: sent.append((q, v, a, asynchronous)) or True
        q = [0.0, -1.3, 1.9, -2.17, -1.57, 0.5]
        r.move_j(q, v=0.1)
        self.assertEqual(sent, [(q, 0.1, 0.5, True)])
        with self.assertRaises(ValueError):
            r.move_j(q, v=1.0)                         # 1 rad/s > 상한 0.5 rad/s
        with self.assertRaises(ValueError):
            r.move_j([*q[:5], 3.5])                    # 안전 한계 밖
        self.assertEqual(len(sent), 1)

    def test_speed_then_stop(self):
        r = self.make()
        z0 = r.tcp_pose()[2]
        t_end = time.perf_counter() + 0.2
        while time.perf_counter() < t_end:
            t = r.init_period()
            r.speed_l([0, 0, -0.005, 0, 0, 0])
            r.wait_period(t)
        r.speed_stop(2.0)
        self.assertTrue(wait_until(lambda: abs(r.tcp_speed()[2]) < 1e-9, 0.2))
        self.assertAlmostEqual(z0 - r.tcp_pose()[2], 0.001, delta=0.0003)

    def test_emergency_stop_then_recover(self):
        r = self.make()
        r.speed_l([0, 0, -0.005, 0, 0, 0])
        time.sleep(0.05)
        r.emergency_stop()
        self.assertTrue(r.is_protective_stopped())
        self.assertEqual(r.tcp_speed()[:3], [0.0, 0.0, 0.0])
        with self.assertRaises(RobotCommandError):
            r.speed_l([0, 0, -0.005, 0, 0, 0])
        self.be.arm.tcp_offset = [0.0] * 6            # 재업로드로 설정이 날아간 상황을 흉내
        t0 = time.perf_counter()
        r.recover(timeout=3.0)
        self.assertGreaterEqual(time.perf_counter() - t0, 0.2, "해제 대기 시간 전에 풀리면 안 됨")
        self.assertFalse(r.is_protective_stopped())
        self.assertEqual(self.be.arm.tcp_offset, TCP, "복구 후 TCP가 다시 설정되어야 함")
        target = [0.40, 0.0, 0.195, math.pi, 0.0, 0.0]
        r.move_l(target)
        r.wait_until_reached(target, timeout=3.0)

    def test_watchdog_stops_robot_when_kicks_stop(self):
        r = self.make(watchdog_hz=20.0)               # 50 ms
        t_end = time.perf_counter() + 0.15
        while time.perf_counter() < t_end:            # 정상: 주기마다 kick
            t = r.init_period()
            r.kick_watchdog()
            r.speed_l([0, 0, -0.005, 0, 0, 0])
            r.wait_period(t)
        self.assertTrue(r.is_program_running())
        t_hang = time.perf_counter()                  # 여기서 PC 프로그램이 멈췄다고 가정
        self.assertTrue(wait_until(lambda: not r.is_program_running(), 0.5))
        self.assertTrue(wait_until(lambda: abs(r.tcp_speed()[2]) < 1e-9, 0.1))
        events = [e for e in self.be.arm.events if e[1] == "watchdog"]
        self.assertEqual(len(events), 1)
        self.assertLess(events[0][0] - t_hang, 0.08)

    def test_emergency_stop_does_not_wait_for_busy_lock(self):
        r = self.make()
        r.speed_l([0, 0, -0.005, 0, 0, 0])
        holding = threading.Event()
        release = threading.Event()

        def hog():
            with r.lock:
                holding.set()
                release.wait(1.0)

        th = threading.Thread(target=hog)
        th.start()
        holding.wait()
        t0 = time.perf_counter()
        r.emergency_stop()
        dt = time.perf_counter() - t0
        release.set()
        th.join()
        self.assertLess(dt, 0.1)
        self.assertTrue(r.is_protective_stopped())

    def test_safety_plane_stops_speed_motion(self):
        r = self.make(safety_plane_z=0.199)
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end and not r.is_protective_stopped():
            t = r.init_period()
            try:
                r.speed_l([0, 0, -0.005, 0, 0, 0])
            except RobotCommandError:
                break
            r.wait_period(t)
        self.assertTrue(r.is_protective_stopped())
        self.assertGreater(r.tcp_pose()[2], 0.199 - 0.0001)
        self.assertIn("Safety plane", [e for e in self.be.arm.events if e[1] == "protective_stop"][0][2])


if __name__ == "__main__":
    unittest.main()
