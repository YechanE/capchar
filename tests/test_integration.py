"""가짜 UR + 가상 센서 표면 + 가짜 RFT를 실제 드라이버·안전 감시와 연결한 시험."""

import math
import threading
import time
import unittest

from core.safety import SafetyLimits, SafetyMonitor
from drivers.rft_sensor import RFTSensor
from drivers.ur_robot import RobotCommandError, URRobot
from sim.contact import VirtualSurface
from sim.mock_rft import MockRFTSerial
from sim.mock_robot import MockURBackend
from tests.helpers import wait_until

K = 8.0                     # N/mm


class ChainTests(unittest.TestCase):
    def build(self, z0=0.002, f_stop=2.0):
        self.be = MockURBackend(start_pose=(0.40, 0.0, z0, math.pi, 0.0, 0.0), unlock_delay_s=0.3)
        self.addCleanup(self.be.close)
        self.surface = VirtualSurface(point=(0.40, 0.0, 0.0), k_N_per_mm=K)
        self.dev = MockRFTSerial(arm=self.be.arm, surface=self.surface, noise_N=0.005)
        self.robot = URRobot("SIM", 500.0, backend=self.be)
        self.robot.setup([0, 0, 0.115, 0, 0, 0], 0.35, [0, 0, 0.045])
        self.safety = SafetyMonitor(SafetyLimits(f_stop=f_stop), robot=self.robot, press_sign=-1.0)
        self.trace = []

        def on_sample(t, ft, ov):
            self.safety.check(t, ft, ov)
            self.trace.append((t, -ft[2]))

        self.sensor = RFTSensor("SIM", press_sign=-1.0, on_sample=on_sample, settle_s=0,
                                serial_factory=self.dev.factory())
        self.addCleanup(self.sensor.disconnect)
        self.assertTrue(self.sensor.connect())
        self.sensor.start_streaming()
        self.assertTrue(self.sensor.wait_for_data(1.0))
        self.sensor.bias(True)                     # 접촉 전 영점
        time.sleep(0.05)
        self.safety.arm()
        self.safety.start_watchdog(lambda: self.sensor.last_rx)
        self.addCleanup(self.safety.stop_watchdog)
        self.robot.enable_watchdog(20.0)           # 바로 descend()가 kick을 시작함

    def descend(self, v, until=None, timeout=5.0):
        """실행 스레드 흉내: 주기마다 E-STOP 확인 → kick → speedL."""
        t_end = time.perf_counter() + timeout
        while not self.safety.estop.is_set() and time.perf_counter() < t_end:
            t = self.robot.init_period()
            try:
                self.robot.kick_watchdog()
                self.robot.speed_l([0, 0, -v, 0, 0, 0])
            except RobotCommandError:
                self.assertTrue(self.safety.estop.is_set(),
                                f"정지 신호 없이 명령이 거부됨: {self.be.arm.events}")
                break
            if until and until():
                return True
            self.robot.wait_period(t)
        return False

    def test_overload_stops_robot_with_small_overshoot(self):
        self.build(z0=0.002, f_stop=2.0)
        self.descend(0.002)
        self.assertTrue(self.safety.estop.is_set())
        self.assertEqual(self.safety.last_trip.source, "force")
        self.assertTrue(self.robot.is_protective_stopped())
        t_trip = self.safety.last_trip.t
        time.sleep(0.1)
        peak = max(f for t, f in self.trace if t >= t_trip)
        self.assertLess(peak, 2.0 + 0.3, f"정점 {peak:.2f} N")
        self.assertLess(self.surface.force_N(self.robot.tcp_pose()), 2.0 + 0.3)

    def test_unplugged_sensor_stops_robot(self):
        self.build(z0=0.0005, f_stop=5.0)
        self.assertTrue(self.descend(0.002, until=lambda: self.sensor.fz_press() > 0.5))
        self.dev.unplug(raise_error=False)          # 케이블 분리: 데이터만 끊김
        t_cut = time.perf_counter()
        self.descend(0.002, timeout=1.0)
        self.assertEqual(self.safety.last_trip.source, "stale")
        self.assertLess(self.safety.last_trip.t - t_cut, SafetyLimits().stale_s + 0.04)
        self.assertTrue(self.robot.is_protective_stopped())
        # 끊긴 동안은 힘을 모르므로 stale_s 동안 2 mm/s로 더 들어간다 (0.1 s → 0.2 mm, 이 표면에서 약 K × 0.2 N)
        extra = K * 2.0 * (SafetyLimits().stale_s + 0.04)
        self.assertLess(self.surface.force_N(self.robot.tcp_pose()), 0.5 + extra + 0.3, "끊김 동안 너무 깊이 들어감")

    def test_contact_detection_height(self):
        self.build(z0=0.001, f_stop=2.0)
        hit = self.descend(0.001, until=lambda: self.sensor.fz_press() > 0.1)
        self.robot.speed_stop(2.0)
        self.assertTrue(hit)
        time.sleep(0.05)
        z = self.robot.tcp_pose()[2]
        expected = -0.1 / K * 1e-3                  # 0.1 N이 되는 깊이
        self.assertAlmostEqual(z, expected, delta=20e-6, msg=f"접촉 높이 {z * 1e6:.1f} µm")
        self.assertFalse(self.safety.estop.is_set())

    def test_sensor_overload_flag_stops_robot(self):
        self.build(z0=0.003, f_stop=5.0)
        stop = threading.Timer(0.1, lambda: self.dev.set_overload(0x01))
        stop.start()
        self.descend(0.002, timeout=1.0)
        stop.cancel()
        self.assertEqual(self.safety.last_trip.source, "overload")
        self.assertTrue(self.robot.is_protective_stopped())


if __name__ == "__main__":
    unittest.main()
