"""장치 프로세스(core/rig_process.py)와 RigProxy: GUI 없이 명령·응답·정지·도달성 검사를 확인한다."""

import json
import pathlib
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
import yaml

from core.experiment import DONE, ESTOP, Protocol
from core.path_planner import PathSpec
from core.rig_process import RigProxy
from tests.helpers import wait_until

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROTO = Protocol(force_steps=(0.5, 1.0), hold_s=0.4, ramp_Nps=4.0, release_hold_s=0.2)


def cfg():
    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    c["mock"] = {"unlock_delay_s": 0.5}
    c["logging"].update(autostart=True)           # 이 시험들은 시작하자마자 기록 폴더가 있어야 한다
    return c


class RigProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        config = cfg()
        cls.pitch = config["sensor"]["pitch_mm"]
        cls.px = RigProxy(config, hardware=False, run_root=cls.tmp.name).start()
        approx = cls.px.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.002, seed=3)
        cls.teach = cls.px.call_sync("teach", timeout=60, approx=approx, pitch_mm=cls.pitch, n=4)

    @classmethod
    def tearDownClass(cls):
        cls.px.close()
        cls.tmp.cleanup()

    def wps(self, order):
        return PathSpec.from_order(order).waypoints(*self.teach.points, self.pitch)

    def run_job(self, name, timeout=90, **kw):
        return self.px.call_sync(name, timeout=timeout, **kw)

    def test_search_depth_limits_descent(self):
        self.assertIsNone(self.px.info["search_depth"])                # 기본: 닿을 때까지
        approx = self.px.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.008, seed=3)
        self.assertAlmostEqual(self.px.call_sync("set_search_depth", depth_m=0.003), 0.003)
        try:
            with self.assertRaisesRegex(RuntimeError, "No contact after 3.0 mm"):   # 8 mm 위에서 3 mm만 내려감
                self.run_job("teach_one", approx=approx[0], pitch_mm=self.pitch, n=4, row_dir="+X")
        finally:
            self.assertIsNone(self.px.call_sync("set_search_depth", depth_m=None))
            self.px.call_sync("update_meta")
        self.run_job("teach", timeout=60, approx=self.px.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.002,
                                                                     seed=3), pitch_mm=self.pitch, n=4)

    def test_teach_without_contact_uses_recorded_height_and_does_not_move(self):
        # 8 mm 위에서 Max descent 0.3 mm면 프로빙은 실패하지만, 접촉 없이(기록한 높이 − 간격)는 만들어진다
        approx = self.px.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.008, seed=3)
        self.px.call_sync("set_search_depth", depth_m=0.0003)
        try:
            with self.assertRaisesRegex(RuntimeError, "No contact after 0.3 mm"):
                self.run_job("teach_one", approx=approx[0], pitch_mm=self.pitch, n=4, row_dir="+X")
            self.px.poll()
            before = np.array(self.px.pose)
            one = self.run_job("teach_one", approx=approx[0], pitch_mm=self.pitch, n=4, row_dir="+X",
                               probe=False, gap_m=0.008)
            self.px.poll()
            np.testing.assert_allclose(self.px.pose, before, atol=1e-6)                  # 움직이지 않음
            np.testing.assert_allclose(one.points[0], np.array(approx[0][:3]) - [0, 0, 0.008], atol=1e-12)
            np.testing.assert_allclose(one.points[1] - one.points[0], [3 * self.pitch * 1e-3, 0, 0], atol=1e-12)
            three = self.run_job("teach", approx=approx, pitch_mm=self.pitch, n=4, probe=False, gap_m=0.008)
            for p, a in zip(three.points, approx):
                np.testing.assert_allclose(p, np.array(a[:3]) - [0, 0, 0.008], atol=1e-12)
            # 기록 높이 − 간격이 실제 표면과 거의 같다 (가짜 센서의 대략 자세 = 탁셀 위 8 mm)
            np.testing.assert_allclose(three.points[0], self.teach.points[0], atol=3e-4)
            meta = json.loads((pathlib.Path(self.px.log["dir"]) / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["teach_mode"], "three_point no contact")
        finally:
            self.px.call_sync("set_search_depth", depth_m=None)
            self.run_job("teach", timeout=60, approx=self.px.call_sync("approx_poses", xy_err_m=0.0001,
                                                                         height_m=0.002, seed=3), pitch_mm=self.pitch, n=4)

    def test_telemetry_has_joints_force_and_robot_status(self):
        self.assertTrue(wait_until(lambda: (self.px.poll(), self.px.extra.get("robot"))[1], 3.0))
        ex = self.px.extra
        self.assertEqual(len(ex["ft6"]), 6)
        self.assertIn("q", ex)                                          # 가짜 로봇은 None
        self.assertTrue(ex["robot"]["program"])
        self.assertLess(ex["rx_age"], 0.1)
        self.assertEqual(len(self.px.info["tcp"]), 6)

    def test_logging_rate_changes_saved_rows_without_slowing_device_data(self):
        old = self.px.call_sync("log_status")["rate_hz"]
        try:
            st = self.px.call_sync("set_log_rate", rate_hz=25)
            self.assertTrue(st["recording"])
            time.sleep(0.2)                           # 이전 속도에서 큐에 쌓인 행을 먼저 파일에 쓴다
            before = self.px.call_sync("log_status")
            time.sleep(1.0)
            after = self.px.call_sync("log_status")
            for stream in ("ft", "robot"):
                count = after["rows"][stream] - before["rows"][stream]
                self.assertGreaterEqual(count, 15)
                self.assertLess(count, 45)
            self.assertTrue(wait_until(lambda: (self.px.poll(), self.px.extra.get("rx_age", 1))[1] < 0.1, 3))
            self.assertEqual(self.px.call_sync("set_log_rate", rate_hz=0)["rate_hz"], 0)
        finally:
            self.px.call_sync("set_log_rate", rate_hz=old)

    def test_reconnect_job_preserves_frame_without_motion(self):
        after = time.perf_counter() + 0.1  # Wait for a state after teach's deceleration finishes.
        self.assertTrue(wait_until(lambda: (self.px.poll(), self.px.t_now >= after
                                            and self.px.pose is not None)[1], 3))
        before = list(self.px.pose)
        result = self.run_job("reconnect", timeout=10)
        self.assertFalse(result["estop"])
        np.testing.assert_allclose(result["pose"], before, atol=1e-8)
        self.assertEqual(self.run_job("check", wps=self.wps([1, 16])), [])
        self.assertTrue(self.px.proc.is_alive())

    def test_hello_and_teach(self):
        self.assertTrue(self.px.info["mock"])
        self.assertTrue(pathlib.Path(self.px.info["run_dir"]).is_dir())
        self.assertTrue(self.teach.check.ok, self.teach.check.warnings)

    def test_unreachable_column_is_reported(self):
        self.px.call_sync("mock_wall", on=True)
        try:
            spec = PathSpec.from_order([1, 2, 3, 4, 8, 7])
            wps = spec.waypoints(*self.teach.points, self.pitch)
            self.assertEqual(self.run_job("check", wps=wps), [3, 4])        # 4열 = 탁셀 4, 8 = 순번 3, 4
            kind, bad = self.run_job("run", wps=wps, protocol=PROTO)
            self.assertEqual((kind, bad), ("bad", [3, 4]))                    # 움직이기 전에 거부
            kind, bad = self.run_job("dry", wps=wps, offset=0.005)
            self.assertEqual((kind, bad), ("bad", [3, 4]))
        finally:
            self.px.call_sync("mock_wall", on=False)
        self.assertEqual(self.run_job("check", wps=self.wps([4, 8])), [])

    def test_dry_run_stays_in_air(self):
        self.px.poll(0.05)
        self.px.ft.clear()
        kind, r = self.run_job("dry", wps=self.wps([1, 16, 4]), offset=0.005)
        self.assertEqual((kind, r.status), ("dry", DONE), r.message)
        self.assertEqual(len(r.done), 3)
        self.px.poll(0.05)
        self.assertLess(max(f for _, f in self.px.ft), 0.05)                # 한 번도 닿지 않음

    def test_jog(self):
        t_end = time.perf_counter() + 1
        while self.px.pose is None and time.perf_counter() < t_end:
            self.px.poll(0.02)
        p0 = np.array(self.px.pose[:3])
        pose = self.run_job("jog", delta=[0.001, 0.0, 0.002], v=0.01)
        np.testing.assert_allclose(np.array(pose[:3]) - p0, [0.001, 0.0, 0.002], atol=2e-5)
        self.run_job("jog", delta=[-0.001, 0.0, -0.002], v=0.01)

    def test_run_survives_frozen_gui_then_stop_and_recover(self):
        rid = self.px.call("run", wps=self.wps([6, 7]), protocol=PROTO)
        time.sleep(3.0)                       # GUI가 3초 동안 poll하지 않음 (멈춘 창 흉내)
        while rid not in self.px._replies:
            self.px.poll(0.02)
        ok, (kind, r) = self.px._replies.pop(rid)
        self.assertEqual(r.status, DONE, r.message)

        rid = self.px.call("run", wps=self.wps([10, 11]), protocol=PROTO)
        t_end = time.perf_counter() + 1.5
        while time.perf_counter() < t_end:
            self.px.poll(0.02)
        self.px.stop()
        while rid not in self.px._replies:
            self.px.poll(0.02)
        ok, (kind, r) = self.px._replies.pop(rid)
        self.assertEqual(r.status, ESTOP)
        self.assertIn("STOP", r.message)
        self.assertTrue(self.px.estop)
        self.run_job("recover", timeout=30)
        t_end = time.perf_counter() + 1
        while self.px.estop and time.perf_counter() < t_end:
            self.px.poll(0.02)
        self.assertFalse(self.px.estop)
        kind, r = self.run_job("run", wps=self.wps([10, 11]), protocol=PROTO, resume=True)
        self.assertEqual(r.status, DONE, r.message)


class GuiDeathTests(unittest.TestCase):
    def test_gui_pipe_closed_stops_robot_and_exits(self):
        with tempfile.TemporaryDirectory() as d:
            px = RigProxy(cfg(), hardware=False, run_root=d).start()
            run_dir = pathlib.Path(px.info["run_dir"])
            px.conn.close()                   # GUI 프로세스가 죽은 것과 같음
            px.proc.join(15)
            self.assertFalse(px.proc.is_alive())
            ev = pd.read_csv(run_dir / "events.csv")
            trips = ev[ev["event"] == "TRIP"]
            self.assertEqual(len(trips), 1)
            self.assertIn("GUI", trips.iloc[0]["note"])
            px.close()


if __name__ == "__main__":
    unittest.main()
