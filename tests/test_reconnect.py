"""Local/Remote and lost sockets: reconnect without motion, then explicit resume."""
import math
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from core import frames
from core.experiment import DONE, ERROR, ESTOP, EStop, MotionConfig, Protocol
from core.path_planner import waypoints_from_order
from drivers.ur_robot import RobotError, RobotStoppedError, URRobot
from sim.contact import VirtualPad
from sim.mock_robot import MockURBackend
from sim.rig import MockRig


class ReconnectDriverTests(unittest.TestCase):
    def setUp(self):
        self.be = MockURBackend(unlock_delay_s=0)
        self.addCleanup(self.be.close)
        self.r = URRobot("SIM", backend=self.be)
        self.tcp = [0, 0, 0.115, 0, 0, 0]
        self.r.setup(self.tcp, 0.35, [0, 0, 0.045])

    def lose_connection(self):
        self.r.rc.disconnect()
        self.r.rr.disconnect()
        self.r.dash.disconnect()

    def test_local_rejected_remote_restores_settings_without_motion(self):
        self.r.enable_watchdog(20)
        pose = self.r.tcp_pose()
        self.lose_connection()
        self.assertFalse(self.r.kick_watchdog())
        with self.assertRaises(RobotError):
            self.r.tcp_pose()
        self.be.arm.remote_control = False
        with self.assertRaisesRegex(RobotError, "Local mode"):
            self.r.reconnect()
        self.assertFalse(self.r.rc.isConnected())
        self.assertNotIn("reupload", [e[1] for e in self.be.arm.events])
        self.be.arm.remote_control = True
        self.be.arm.tcp_offset = [0] * 6
        self.be.arm.payload = (0, [0, 0, 0])
        self.assertEqual(self.r.reconnect(), pose)
        self.assertTrue(self.r.status()["connected"])
        self.assertEqual(self.be.arm.tcp_offset, self.tcp)
        self.assertEqual(self.be.arm.payload, (0.35, [0, 0, 0.045]))
        self.assertEqual(self.be.arm.watchdog_hz, 20)
        self.assertEqual(self.be.arm.mode, "idle")
        self.assertEqual(self.r.tcp_pose(), pose)

    def test_reconnect_does_not_release_protective_or_emergency_stop(self):
        self.be.arm.protective_stop("test")
        self.lose_connection()
        with self.assertRaises(RobotStoppedError):
            self.r.reconnect()
        self.assertTrue(self.be.arm.protective_stopped)
        self.assertNotIn("unlock", [e[1] for e in self.be.arm.events])
        self.be.arm.unlock_protective_stop()
        self.be.arm.press_estop()
        with self.assertRaises(RobotStoppedError):
            self.r.reconnect()
        self.assertTrue(self.be.arm.emergency_stopped)

    def test_failed_socket_reconnect_reports_error(self):
        self.lose_connection()
        with patch.object(self.r.rc, "reconnect", return_value=False):
            with self.assertRaisesRegex(RobotError, "RTDE control reconnect"):
                self.r.reconnect()
        self.assertFalse(self.r.is_connected())
        self.assertFalse(self.r._reconnecting)

    def test_frozen_receive_state_rejected_before_control_restored(self):
        self.lose_connection()
        with patch.object(self.r.rr, "getTimestamp", return_value=1.0):
            with self.assertRaisesRegex(RobotError, "No fresh robot state"):
                self.r.reconnect()
        self.assertFalse(self.r.rc.isConnected())
        self.assertFalse(self.r._reconnecting)

    def test_existing_prepare_path_can_restore_lost_sockets(self):
        self.lose_connection()
        self.assertTrue(self.r.ensure_running())
        self.assertFalse(self.r.ensure_running())
        self.assertTrue(self.r.is_program_running())


class ReconnectExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        motion = MotionConfig(z_safe=0.003, z_near=0.0006, v_probe=0.002, bias_settle_s=0.01)
        self.rig = MockRig(tmp.name, pad=VirtualPad(), motion=motion, with_cap=False)
        self.rig.start()
        self.addCleanup(self.rig.close)
        p = self.rig.pad
        self.T = frames.sensor_frame(p.center(1), p.center(4), p.center(13))
        self.rig.exp.set_frame(self.T)

    def test_disconnect_preserves_done_reconnect_waits_and_resume_finishes(self):
        r, e = self.rig, self.rig.exp
        wps = waypoints_from_order([1, 2], r.pad.centers())
        pr = Protocol(contact_search=False, press_depth=0.0001, hold_s=0.05, release_hold_s=0.01)
        measure = e.measure

        def lose_on_second(wp, protocol, cycle):
            if wp.id == 2:
                r.arm.remote_control = False
                r.robot.rc.disconnect()
                r.robot.rr.disconnect()
                e._tick()
            measure(wp, protocol, cycle)

        with patch.object(e, "measure", side_effect=lose_on_second):
            stopped = e.submit(lambda x: x.run(wps, pr)).result(15)
        self.assertEqual(stopped.status, ERROR, stopped.message)
        self.assertEqual(e.done, {(0, 0)})
        self.assertEqual(e.current[1], 1)
        r.arm.remote_control = True
        time.sleep(0.1)
        self.assertEqual(e.state, ERROR)  # Returning to Remote alone must not start work.
        with r.arm.lock:
            r.arm.pose[:3] = list(wps[1].p + 0.0003 * self.T[:3, 2])
        before = r.arm.snapshot()[0]
        e.request_pause()  # A pause requested before the link loss must not stick after Resume.
        result = e.submit(lambda x: x.reconnect_robot(), prepare_robot=False).result(5)
        self.assertFalse(result["estop"])
        self.assertEqual(r.robot.tcp_pose(), before)
        self.assertEqual(e.done, {(0, 0)})
        np.testing.assert_array_equal(e.T, self.T)
        time.sleep(0.1)
        self.assertEqual(e.done, {(0, 0)})
        moves, measured = [], []
        move = e._move

        def record_move(pose, v):
            moves.append(list(pose))
            return move(pose, v)

        def record_measure(wp, protocol, cycle):
            measured.append(wp.id)
            return measure(wp, protocol, cycle)

        with patch.object(e, "_move", side_effect=record_move), \
             patch.object(e, "measure", side_effect=record_measure):
            resumed = e.submit(lambda x: x.run(wps, pr, resume=True)).result(15)
        self.assertEqual(resumed.status, DONE, resumed.message)
        self.assertEqual(resumed.done, [(0, 0), (0, 1)])
        self.assertEqual(measured, [2])
        np.testing.assert_allclose(moves[0][:3], wps[1].p + e.motion.z_safe * self.T[:3, 2])
        self.assertEqual(moves[0][3:], before[3:])

    def test_resume_lift_follows_tilted_sensor_normal(self):
        e = self.rig.exp
        from scipy.spatial.transform import Rotation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xy", [15, 25], degrees=True).as_matrix()
        T[:3, 3] = [0.4, 0, 0.1]
        e.set_frame(T)
        pose = [*(T[:3, 3] + T[:3, 0] * 0.01 - T[:3, 2] * 0.0001), math.pi, 0, 0]
        with patch.object(e.robot, "tcp_pose", return_value=pose.copy()), patch.object(e, "_move") as move:
            e._lift_before_resume()
        target = move.call_args.args[0]
        np.testing.assert_allclose(np.asarray(target[:3]) - pose[:3], 0.0031 * T[:3, 2])
        self.assertEqual(target[3:], pose[3:])

    def test_reconnect_keeps_software_stop_and_blocks_resume_motion(self):
        e = self.rig.exp
        e.safety.estop.set()
        e._set_state(ESTOP)
        e.done = {(0, 0)}
        res = e.submit(lambda x: x.reconnect_robot(), prepare_robot=False).result(5)
        self.assertTrue(res["estop"])
        self.assertTrue(e.safety.estop.is_set())
        self.assertEqual(e.state, ESTOP)
        self.assertEqual(e.done, {(0, 0)})
        pose = [*e.T[:3, 3], math.pi, 0, 0]
        with patch.object(e.robot, "tcp_pose", return_value=pose), patch.object(e.robot, "move_l") as move:
            with self.assertRaises(EStop):
                e._lift_before_resume()
            move.assert_not_called()
