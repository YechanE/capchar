"""MockRig(가짜 장치 + 실제 코드)로 티칭 → 측정 → 기록 → 요약, 비상정지 → 복구 → 이어서 측정을 확인한다."""

import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis.summarize import summarize
from core import frames
from core.experiment import ABORTED, DONE, ERROR, ESTOP, PAUSED, MotionConfig, Protocol
from core.path_planner import Waypoint, waypoints_from_order
from core.safety import SafetyLimits
from sim.contact import VirtualPad
from sim.rig import MockRig
from tests.helpers import wait_until

FAST = MotionConfig(z_safe=0.003, z_near=0.0006, v_probe=0.002, v_teach_probe=0.002,
                    kp=1.5e-3, v_force_max=0.003, bias_settle_s=0.2)
PROTO = Protocol(force_steps=(0.5, 1.0), hold_s=0.6, ramp_Nps=4.0, release_hold_s=0.2)


class ExperimentTests(unittest.TestCase):
    def rig(self, offset=None, watch_idle=False, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        kw.setdefault("pad", VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2))
        r = MockRig(tmp.name, limits=SafetyLimits(f_stop=3.0), motion=FAST, unlock_delay_s=0.5, **kw)
        if offset is not None:
            r.rft.offset = list(offset)                 # 바이어스 전 원래 값
        r.safety.always_on = watch_idle                 # 장치 프로세스처럼 start 전에 (config.yaml watch_idle)
        r.start()
        self.addCleanup(r.close)
        return r

    def true_frame(self, rig):
        p = rig.pad
        return frames.sensor_frame(p.center(1), p.center(4), p.center(13))

    def events(self, rig):
        return pd.read_csv(rig.logger.dir / "events.csv")

    def test_press_speed_sets_descent_and_press_moves(self):
        rig = self.rig(with_cap=False)
        T = self.true_frame(rig)
        rig.exp.set_frame(T)
        wp = Waypoint(1, rig.pad.center(1))
        moves, searches = [], []
        move_l, descend = rig.robot.move_l, rig.exp._descend_until_contact
        rig.robot.move_l = lambda pose, v=0.05, a=0.3: (moves.append((list(pose), v)), move_l(pose, v, a))[1]
        rig.exp._descend_until_contact = lambda v, *a: (searches.append(v), descend(v, *a))[1]
        # 접촉 탐색 끔: 누름 · 제하 이동이 그 속도
        pr = Protocol(force_steps=(), hold_s=0.2, release_hold_s=0.1, contact_search=False, press_depth=0.0002,
                      release_height=0.001, press_speed=0.0004)
        self.assertEqual(rig.exp.submit(lambda e: e.run([wp], pr)).result(timeout=60).status, DONE)
        press = [v for pose, v in moves if abs((np.array(pose[:3]) - wp.p) @ T[:3, 2] + 0.0002) < 1e-9]
        release = [v for pose, v in moves if abs((np.array(pose[:3]) - wp.p) @ T[:3, 2] - 0.001) < 1e-9]
        self.assertEqual((press, release), ([0.0004], [0.0004]))
        # 접촉 탐색 켬: 접촉을 찾아 내려가는 속도
        pr = Protocol(force_steps=(0.5,), hold_s=0.3, ramp_Nps=4.0, release_hold_s=0.1, press_speed=0.0015)
        self.assertEqual(rig.exp.submit(lambda e: e.run([wp], pr)).result(timeout=60).status, DONE)
        self.assertEqual(searches, [0.0015])
        # 정하지 않으면 MotionConfig.v_probe, 범위 밖이면 움직이기 전에 거부
        self.assertEqual(rig.exp._press_v(Protocol()), FAST.v_probe)
        for bad in (0.0, -0.001, 0.0051, float("nan")):
            with self.assertRaisesRegex(ValueError, "Press speed"):
                rig.exp.check_protocol(Protocol(press_speed=bad))
        ev = list(self.events(rig)["note"].dropna())
        self.assertTrue(any("press speed 0.40 mm/s" in s for s in ev))

    def test_waypoint_orientation_is_used_when_pressing(self):
        # 웨이포인트에 기록한 툴 자세(rv)가 있으면 이동 · 누름 · 제하 모두 그 자세, 없으면 센서 법선 자세
        from scipy.spatial.transform import Rotation
        rig = self.rig(with_cap=False)
        T = self.true_frame(rig)
        rig.exp.set_frame(T)
        normal_rv = rig.exp.rotvec                       # 자세가 없을 때: 좌표계를 받을 때 요 그대로, 면 ∥ 센서
        np.testing.assert_allclose(frames.tool_z(normal_rv), -T[:3, 2], atol=1e-12)
        turned = (Rotation.from_rotvec(normal_rv) * Rotation.from_euler("z", 4, degrees=True)).as_rotvec()
        pr = Protocol(force_steps=(0.5,), hold_s=0.8, release_hold_s=0.1, contact_search=False,
                      press_depth=0.0002, release_height=0.001)
        for rv, want in ((turned, turned), (None, normal_rv)):
            wp = Waypoint(1, rig.pad.center(1), rv)
            fut = rig.exp.submit(lambda e: e.run([wp], pr))
            self.assertTrue(wait_until(lambda: rig.logger.state["phase"] == "HOLD", timeout=30))
            pose = rig.robot.tcp_pose()
            np.testing.assert_allclose(pose[:3], wp.p - 0.0002 * T[:3, 2], atol=2e-5)
            np.testing.assert_allclose(Rotation.from_rotvec(pose[3:]).as_matrix(),
                                       Rotation.from_rotvec(want).as_matrix(), atol=1e-4)
            self.assertEqual(fut.result(timeout=60).status, DONE)

    def test_teach_then_measure_two_taxels(self):
        rig = self.rig()
        teach = rig.exp.submit(lambda e: e.teach(rig.approx_teach_poses(xy_err_m=0.0001, height_m=0.0015),
                                                 pitch_mm=6.0)).result(timeout=60)
        self.assertTrue(teach.check.ok, teach.check.warnings)
        # 2 mm/s 프로빙 · 2 ms 주기 → 점마다 높이 ±4 µm → 18 mm에서 기울기 ±0.03° 정도
        self.assertAlmostEqual(teach.check.tilt_deg, rig.pad.tilt_deg, delta=0.05)
        centers = frames.taxel_points(*teach.points)
        wps = waypoints_from_order([6, 11], centers)
        res = rig.exp.submit(lambda e: e.run(wps, PROTO)).result(timeout=60)
        self.assertEqual(res.status, DONE, res.message)
        self.assertEqual(res.done, [(0, 0), (0, 1)])
        rig.close()
        ev = self.events(rig)
        self.assertEqual((ev["event"] == "TAXEL_DONE").sum(), 2)
        h = [json.loads(n)["h_um"] for n in ev.loc[ev["event"] == "CONTACT", "note"]]
        self.assertTrue(all(abs(x) < 30 for x in h), h)
        summary, sens = summarize(rig.logger.dir)
        self.assertEqual(len(summary), 4)
        self.assertLess((summary["F_mean"] - summary["target_N"]).abs().max(), 0.1)
        self.assertTrue((summary["dC_rel"] > 0).all())
        for _, s in sens.iterrows():
            truth = rig.cap.sens[int(s["taxel"]) - 1]
            self.assertAlmostEqual(s["sens_per_N"] / truth, 1.0, delta=0.1)
        self.assertGreater(rig.logger.rows["ft"], 1000)
        self.assertGreater(rig.logger.rows["robot"], 100)
        self.assertGreater(rig.logger.rows["cap"], 20)

    def test_estop_recover_and_resume(self):
        rig = self.rig()
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([1, 2], rig.pad.centers())

        def collide():
            ok = wait_until(lambda: rig.exp.current and rig.exp.current[1] == 1
                            and rig.logger.state["phase"] == "HOLD", timeout=30)
            if ok:
                rig.rft.set_extra_force([0, 0, -5.0, 0, 0, 0])

        threading.Thread(target=collide, daemon=True).start()
        res = rig.exp.submit(lambda e: e.run(wps, PROTO)).result(timeout=60)
        self.assertEqual(res.status, ESTOP)
        self.assertEqual(res.done, [(0, 0)])
        self.assertEqual(rig.safety.last_trip.source, "force")
        self.assertTrue(rig.robot.is_protective_stopped())
        rig.rft.set_extra_force([0.0] * 6)
        rig.exp.submit(lambda e: e.recover_and_retract()).result(timeout=30)
        self.assertFalse(rig.robot.is_protective_stopped())
        self.assertLess(rig.sensor.fz_press(), 0.1, "후퇴 후에도 누르고 있음")
        res = rig.exp.submit(lambda e: e.run(wps, PROTO, resume=True)).result(timeout=60)
        self.assertEqual(res.status, DONE, res.message)
        self.assertEqual(res.done, [(0, 0), (0, 1)])
        rig.close()
        ev = list(self.events(rig)["event"])
        self.assertLess(ev.index("ESTOP"), ev.index("RECOVERED"))
        self.assertEqual(ev.count("TAXEL_DONE"), 2)
        summary, _ = summarize(rig.logger.dir)
        self.assertEqual(sorted(summary["taxel"]), [1, 1, 2, 2], "끊긴 시도의 유지 구간이 요약에 섞임")
        self.assertLess((summary["F_mean"] - summary["target_N"]).abs().max(), 0.1)

    def test_pause_waits_at_safe_height(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([1, 2], rig.pad.centers())
        fut = rig.exp.submit(lambda e: e.run(wps, PROTO))
        self.assertTrue(wait_until(lambda: rig.logger.state["phase"] == "PRESS", timeout=30))
        rig.exp.request_pause()                         # 첫 탁셀을 누르는 도중 → 끝내고 멈춰야 함
        self.assertTrue(wait_until(lambda: rig.exp.state == PAUSED, timeout=30))
        self.assertEqual(rig.exp.done, {(0, 0)})
        p = np.array(rig.robot.tcp_pose()[:3])
        self.assertAlmostEqual(float((p - wps[0].p) @ rig.pad.normal), FAST.z_safe, delta=2e-4)
        time.sleep(0.2)                                 # 멈춰 있는 동안에도 watchdog이 유지돼야 함
        self.assertTrue(rig.robot.is_program_running())
        rig.exp.resume()
        self.assertEqual(fut.result(timeout=60).status, DONE)

    def test_wrong_frame_stops_without_contact(self):
        rig = self.rig(with_cap=False)
        T = self.true_frame(rig)
        T[:3, 3] += 0.005 * T[:3, 2]                    # 표면이 실제보다 5 mm 위에 있다고 잘못 앎
        rig.exp.set_frame(T)
        rig.exp.motion.max_probe_travel = 0.004          # 기본은 제한 없음 → 이 시험에서만 4 mm로
        wps = [Waypoint(1, rig.pad.center(1) + 0.005 * rig.pad.normal)]
        res = rig.exp.submit(lambda e: e.run(wps, PROTO)).result(timeout=60)
        self.assertEqual(res.status, ERROR)
        self.assertIn("No contact", res.message)
        self.assertTrue(wait_until(lambda: abs(rig.robot.tcp_speed()[2]) < 1e-9, 0.5))
        self.assertLess(rig.sensor.fz_press(), 0.1)

    def test_teach_from_taxel_one_only(self):
        # 바닥과 평행한 센서, 탁셀 1 → 4가 베이스 +X: 한 점만 프로빙하고 나머지는 피치로 놓아 측정
        rig = self.rig(pad=VirtualPad(origin=(0.391, -0.009, 0.0012)), with_cap=False)
        approx = rig.approx_teach_poses(xy_err_m=0.00005, height_m=0.0015)[0]
        teach = rig.exp.submit(lambda e: e.teach_one(approx, pitch_mm=6.0, row_dir="+X")).result(timeout=60)
        self.assertEqual(len(teach.points), 3)
        centers = frames.taxel_points(*teach.points)
        err = max(np.linalg.norm((centers[k] - rig.pad.center(k))[:2]) for k in centers)
        self.assertLess(err, 1e-4, "탁셀 위치 오차가 P1 수평 오차(±0.05 mm)보다 큼")
        res = rig.exp.submit(lambda e: e.run(waypoints_from_order([16], centers), PROTO)).result(timeout=60)
        self.assertEqual(res.status, DONE, res.message)
        self.assertEqual(rig.logger.meta.get("teach_mode"), "one_point row +X")

    def test_large_raw_offset_does_not_stop_start_teach_or_measure(self):
        # 바이어스를 끄면 실제 RFT는 툴 무게 · 장착 예압이 든 원래 값을 낸다. 하나하나가 한계를 넘는 값:
        # 횡력 2.5 N > 2 N, 토크 0.2 N·m > 0.15, Fz 1.5 N 계단 → 약 300 N/s > 200
        rig = self.rig(offset=(2.5, -0.4, 1.5, 0.2, -0.05, 0.0), watch_idle=True, with_cap=False)
        time.sleep(0.2)
        self.assertFalse(rig.safety.estop.is_set(), rig.safety.last_reason)
        teach = rig.exp.submit(lambda e: e.teach(rig.approx_teach_poses(xy_err_m=0.0001, height_m=0.0015),
                                                 pitch_mm=6.0)).result(timeout=60)
        self.assertTrue(teach.check.ok, teach.check.warnings)
        wps = waypoints_from_order([6], frames.taxel_points(*teach.points))
        res = rig.exp.submit(lambda e: e.run(wps, PROTO)).result(timeout=60)
        self.assertEqual(res.status, DONE, res.message)
        self.assertIsNone(rig.safety.last_trip)

    def test_recover_when_stopped_while_still_pressed(self):
        rig = self.rig(watch_idle=True, with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([6], rig.pad.centers())
        fut = rig.exp.submit(lambda e: e.run(wps, Protocol(force_steps=(2.0,), hold_s=5.0, ramp_Nps=4.0)))
        self.assertTrue(wait_until(lambda: rig.logger.state["phase"] == "HOLD", timeout=30))
        rig.safety.set_limits(f_stop=1.5)               # 2 N으로 누르는 채로 힘 한계 정지
        self.assertEqual(fut.result(timeout=30).status, ESTOP)
        self.assertEqual(rig.safety.last_trip.source, "force")
        self.assertGreater(rig.sensor.fz_press(), 1.5, "정지 뒤에도 눌려 있어야 이 시험이 의미 있음")
        rig.exp.submit(lambda e: e.recover_and_retract()).result(timeout=30)
        self.assertFalse(rig.safety.estop.is_set())
        self.assertFalse(rig.robot.is_protective_stopped())
        self.assertLess(rig.sensor.fz_press(), 0.1, "후퇴 후에도 누르고 있음")
        rig.close()
        self.assertIn("RECOVERED", list(self.events(rig)["event"]))

    def test_close_while_pressing_stops_robot_before_sensor_goes(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([6], rig.pad.centers())
        fut = rig.exp.submit(lambda e: e.run(wps, Protocol(force_steps=(3.0,), hold_s=5.0, ramp_Nps=1.0)))
        self.assertTrue(wait_until(lambda: rig.logger.state["phase"] == "PRESS" and rig.sensor.fz_press() > 1.0,
                                   timeout=30))
        true_f = lambda: rig.sensor.press_sign * rig.rft.true_ft()[2]
        peak, stop = [true_f()], threading.Event()

        def watch():
            while not stop.is_set():
                peak[0] = max(peak[0], true_f())
                time.sleep(0.001)

        threading.Thread(target=watch, daemon=True).start()
        rig.close()                                     # 창을 닫을 때와 같은 순서 (장치 프로세스 → rig.close)
        stop.set()
        self.assertEqual(fut.result(timeout=5).status, ESTOP)
        self.assertEqual(rig.safety.last_trip.source, "user")
        self.assertIn("closed", rig.safety.last_reason)
        self.assertLess(peak[0], 1.5, "RFT를 끊은 뒤에도 힘 제어가 계속 누름")
        self.assertIn("protective_stop", [e[1] for e in rig.arm.events])

    def test_close_while_paused_aborts_without_estop(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([1, 2], rig.pad.centers())
        fut = rig.exp.submit(lambda e: e.run(wps, PROTO))
        self.assertTrue(wait_until(lambda: rig.logger.state["phase"] == "PRESS", timeout=30))
        rig.exp.request_pause()
        self.assertTrue(wait_until(lambda: rig.exp.state == PAUSED, timeout=30))
        rig.close()
        self.assertEqual(fut.result(timeout=5).status, ABORTED)
        self.assertFalse(rig.safety.estop.is_set())
        self.assertNotIn("protective_stop", [e[1] for e in rig.arm.events])

    def test_run_without_contact_search_presses_to_depth(self):
        # 접촉 탐색 끔: 탁셀마다 티칭한 표면에서 0.15 mm 아래까지 곧장 → 유지 → 올라옴. 힘 단계 · CONTACT 없음
        rig = self.rig()
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([6, 11], rig.pad.centers())
        pr = Protocol(contact_search=False, press_depth=0.00015, release_height=0.0045,
                      hold_s=0.6, release_hold_s=0.1)
        seen, stop = [], threading.Event()
        released = []
        original_wait = rig.exp._wait

        def wait(sec):
            if rig.logger.state["phase"] == "RELEASE":
                p = np.array(rig.robot.tcp_pose()[:3])
                released.append(float((p - rig.exp.current[2].p) @ rig.pad.normal))
            original_wait(sec)

        def watch():                                    # 유지 중 TCP 높이(실제 표면 기준)와 힘
            while not stop.is_set():
                cur = rig.exp.current
                if cur and rig.logger.state["phase"] == "HOLD":
                    p = np.array(rig.robot.tcp_pose()[:3])
                    seen.append((float((p - cur[2].p) @ rig.pad.normal), rig.sensor.fz_press()))
                time.sleep(0.01)

        threading.Thread(target=watch, daemon=True).start()
        with patch.object(rig.exp, "_wait", side_effect=wait):
            res = rig.exp.submit(lambda e: e.run(wps, pr)).result(timeout=60)
        stop.set()
        self.assertEqual(res.status, DONE, res.message)
        self.assertEqual(res.done, [(0, 0), (0, 1)])
        h, f = np.array(seen).T
        np.testing.assert_allclose(h, -0.00015, atol=2e-5)
        self.assertAlmostEqual(float(np.median(f)), 8.0 * 0.15, delta=0.15)   # 가짜 센서 강성 8 N/mm
        self.assertEqual(len(released), 2)
        np.testing.assert_allclose(released, pr.release_height, atol=2e-5)
        final_height = float((np.array(rig.robot.tcp_pose()[:3]) - wps[-1].p) @ rig.pad.normal)
        self.assertAlmostEqual(final_height, pr.release_height, delta=2e-5)  # z_safe보다 높게 설정해도 다시 내려가지 않음
        rig.close()
        ev = self.events(rig)
        names = list(ev["event"])
        self.assertNotIn("CONTACT", names)
        self.assertEqual((names.count("HOLD"), names.count("TAXEL_DONE")), (2, 2))
        self.assertIn("depth 0.15 mm", ev.loc[ev["event"] == "RUN_START", "note"].iloc[0])
        self.assertIn("release height 4.50 mm", ev.loc[ev["event"] == "RUN_START", "note"].iloc[0])
        summary, _ = summarize(rig.logger.dir)
        self.assertEqual(sorted(summary["taxel"]), [6, 11])
        self.assertTrue((summary["dC_rel"] > 0).all())

    def test_run_without_contact_search_still_stops_on_force(self):
        # 표면을 실제보다 0.5 mm 아래로 잘못 앎 → 0.15 mm가 실제로는 0.65 mm (5 N) → 힘 한계 3 N에서 정지
        rig = self.rig(with_cap=False)
        T = self.true_frame(rig)
        T[:3, 3] -= 0.0005 * T[:3, 2]
        rig.exp.set_frame(T)
        wps = [Waypoint(6, rig.pad.center(6) - 0.0005 * rig.pad.normal)]
        res = rig.exp.submit(lambda e: e.run(wps, Protocol(contact_search=False, press_depth=0.00015))).result(timeout=60)
        self.assertEqual(res.status, ESTOP)
        self.assertEqual(rig.safety.last_trip.source, "force")

    def test_press_depth_beyond_limit_is_rejected_before_motion(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        z0 = rig.robot.tcp_pose()[2]
        pr = Protocol(contact_search=False, press_depth=rig.safety.lim.d_max + 0.0005)
        fut = rig.exp.submit(lambda e: e.run(waypoints_from_order([6], rig.pad.centers()), pr))
        with self.assertRaisesRegex(ValueError, "deeper than the indentation depth limit"):
            fut.result(timeout=10)
        self.assertAlmostEqual(rig.robot.tcp_pose()[2], z0, places=6)

    def test_invalid_or_unreachable_release_height_is_rejected_before_motion(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        wps = waypoints_from_order([6], rig.pad.centers())
        before = rig.robot.tcp_pose()
        for height in (-0.001, float("nan"), float("inf")):
            with self.subTest(height=height), self.assertRaisesRegex(ValueError, "Release height"):
                rig.exp.run(wps, Protocol(contact_search=False, release_height=height))
        # 기본 대기 높이는 통과하지만 새로 설정한 제하 높이는 도달할 수 없음.
        normal = rig.pad.normal
        allowed = lambda pose: float((np.array(pose[:3]) - wps[0].p) @ normal) < 0.004
        with patch.object(rig.robot, "check_pose", side_effect=allowed):
            with self.assertRaisesRegex(ValueError, "outside the safety limits"):
                rig.exp.run(wps, Protocol(contact_search=False, release_height=0.0045))
        np.testing.assert_allclose(rig.robot.tcp_pose(), before, atol=1e-8)

    def test_unreachable_waypoint_is_rejected_before_motion(self):
        rig = self.rig(with_cap=False)
        rig.exp.set_frame(self.true_frame(rig))
        z0 = rig.robot.tcp_pose()[2]
        fut = rig.exp.submit(lambda e: e.run([Waypoint(1, np.array([2.0, 0.0, 0.0]))], PROTO))
        with self.assertRaises(ValueError):
            fut.result(timeout=10)
        self.assertAlmostEqual(rig.robot.tcp_pose()[2], z0, places=6)


if __name__ == "__main__":
    unittest.main()
