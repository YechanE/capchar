"""GUI (화면 없이 offscreen): 경로 편집기의 클릭·드로잉, 미리보기 재생, 메인 창에서 드라이런과 도달 불가 표시."""

import os
import pathlib
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import yaml

try:
    from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QMessageBox
except ImportError:                                   # PySide6 없이도 나머지 시험은 돈다
    QApplication = None

ROOT = pathlib.Path(__file__).resolve().parents[1]


def app():
    return QApplication.instance() or QApplication([])


def pump(sec, cond=None):
    a = app()
    t_end = time.perf_counter() + sec
    while time.perf_counter() < t_end:
        a.processEvents()
        if cond and cond():
            return True
        time.sleep(0.005)
    return bool(cond and cond())


def mouse(view, kind, uv, buttons=None):
    """그리드 좌표 uv [mm]에 마우스 이벤트를 보낸다."""
    p = QPointF(view.mapFromScene(QPointF(*uv)))
    t = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    btn = Qt.NoButton if kind == "move" else Qt.LeftButton
    held = Qt.LeftButton if kind in ("press", "move") else Qt.NoButton
    QApplication.sendEvent(view.viewport(), QMouseEvent(t, p, view.viewport().mapToGlobal(p), btn, held,
                                                        Qt.NoModifier))


@unittest.skipIf(QApplication is None, "PySide6 없음")
class PathEditorTests(unittest.TestCase):
    def setUp(self):
        from gui.path_editor import PathEditor
        app()
        self.ed = PathEditor(6.0, 4)
        self.ed.resize(400, 400)
        self.ed.show()
        pump(0.1)

    def tearDown(self):
        self.ed.close()

    def test_click_taxels(self):
        got = []
        self.ed.taxelClicked.connect(got.append)
        self.ed.set_mode("click")
        for uv in ([0, 0], [6.4, 0.3], [18, 18], [3.0, 3.0]):          # 마지막은 탁셀 사이 빈칸
            mouse(self.ed, "press", uv)
            mouse(self.ed, "release", uv)
        self.assertEqual(got, [1, 2, 16])

    def test_draw_stroke(self):
        from core.path_planner import PathSpec
        got = []
        self.ed.strokeFinished.connect(got.append)
        self.ed.set_mode("draw")
        pts = [[0, 0], [3, 0], [6, 0], [6, 3], [6, 6]]
        mouse(self.ed, "press", pts[0])
        for p in pts[1:]:
            mouse(self.ed, "move", p)
        mouse(self.ed, "release", pts[-1])
        self.assertEqual(len(got), 1)
        stroke = np.array(got[0])
        np.testing.assert_allclose(stroke[[0, -1]], [[0, 0], [6, 6]], atol=0.2)   # 화면 픽셀 반올림 정도
        spec = PathSpec.from_stroke(got[0], 1.0)
        self.ed.set_spec(spec)
        np.testing.assert_allclose(self.ed.preview_points(), spec.preview_uv(6.0))
        self.assertEqual(len(spec), 13)                                           # 12 mm를 1 mm 간격

    def test_preview_plays_every_point_in_order(self):
        from core.path_planner import PathSpec
        self.ed.set_spec(PathSpec.from_order([5, 6, 7]))
        steps = []
        self.ed.previewStep.connect(steps.append)
        self.ed.start_preview(interval_ms=20)
        self.assertTrue(pump(3.0, lambda: steps and steps[-1] == -1))
        self.assertEqual(steps, [0, 1, 2, -1])
        self.assertFalse(self.ed.previewing)


@unittest.skipIf(QApplication is None, "PySide6 없음")
class MainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from core.experiment import Protocol
        from core.rig_process import RigProxy
        from gui.main_window import MainWindow
        app()
        cls.msgs = []
        cls._saved = {n: getattr(QMessageBox, n) for n in ("warning", "critical", "information", "question")}
        for n in ("warning", "critical", "information"):
            setattr(QMessageBox, n, staticmethod(lambda *a, n=n, **k: cls.msgs.append((n, a[1], a[2]))))
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg["mock"] = {"unlock_delay_s": 0.5}
        cfg["logging"] = {"autostart": False, "name": "gui"}
        cls.rig = RigProxy(cfg, False, cls.tmp.name).start()
        cls.settings = QSettings(str(pathlib.Path(cls.tmp.name) / "settings.ini"), QSettings.IniFormat)
        cls.win = MainWindow(cls.rig, protocol=Protocol(force_steps=(0.5, 1.0), hold_s=0.4, ramp_Nps=4.0,
                                                        release_hold_s=0.2), settings=cls.settings)
        cls.win.resize(1400, 850)
        cls.win.show()
        cls.win.mock_fill_approx()
        cls.win.teach()
        assert pump(60, lambda: not cls.win.busy)

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.rig.close()
        cls.tmp.cleanup()
        for n, f in cls._saved.items():
            setattr(QMessageBox, n, f)

    def setUp(self):
        self.msgs.clear()

    def test_robot_panel_draws_and_scans(self):
        w, panel = self.win, self.win.robot_panel
        self.assertTrue(pump(5, lambda: panel.lbl_q.text().startswith("Joints")))
        self.assertIn("simulation", panel.lbl_q.text())               # 가짜 로봇은 관절 값이 없어 역기구학
        self.assertEqual(panel.rows["force"][1].text(), f"{w.limits['f_stop']:.2f} N")
        self.assertEqual(panel.rows["gap"][1].text(), f"{w.limits['stale_s'] * 1e3:.0f} ms")
        self.assertEqual(panel.rows["script"][1].text(), "running")
        self.rig.call_sync("mock_wall", on=True)                        # 4열 앞에 가상 경계
        try:
            w.scan_boundary()
            self.assertTrue(pump(60, lambda: not w.busy))
        finally:
            self.rig.call_sync("mock_wall", on=False)
        res = panel._scan
        self.assertIsNotNone(res)
        top = np.array(res["top"])
        xs = np.array(res["xs"])
        wall_x = self.rig.call_sync("approx_poses")[0][0] + 0.015       # 탁셀 1 x + 2.5피치 = 3열과 4열 사이
        self.assertTrue(top[xs < wall_x - 0.07].any(), "경계 안쪽이 허용으로 나와야 함")
        self.assertFalse(top[xs > wall_x + 0.07].any(), "경계 바깥이 막힘으로 나와야 함")

    def test_teach_shown(self):
        w = self.win
        self.assertIsNotNone(w.teach_points)
        self.assertTrue(w.lbl_tilt.text().endswith("°"))
        self.assertEqual(w.lbl_warn.text(), "")
        self.assertTrue(w.btn_start.isEnabled())

    def test_input_methods_update_editor(self):
        w = self.win
        w.preset("raster")
        self.assertEqual(w.spec.order, list(range(1, 17)))
        w.ed_order.setText("1-3, 7")
        w.apply_text()
        self.assertEqual(w.spec.order, [1, 2, 3, 7])
        w.ed_order.setText("1, 20")
        w.apply_text()
        self.assertEqual(self.msgs[-1][0], "warning")
        self.assertEqual(w.spec.order, [1, 2, 3, 7])                      # 잘못된 입력은 경로를 안 바꿈
        w.btn_click.click()
        w.click_taxel(9)
        w.click_taxel(10)
        self.assertEqual((w.spec.source, w.spec.order), ("click", [9, 10]))
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "p.csv"
            p.write_text("u_mm,v_mm\n0,0\n3,3\n6,6\n", encoding="utf-8")
            w.load_csv(str(p))
        self.assertEqual(w.spec.kind, "points")
        # 미리보기 점 = 실제 웨이포인트 (그리드로 되돌린 값)
        from core.path_planner import base_to_grid
        back = np.array([base_to_grid(wp.p, *w.teach_points, 6.0) for wp in w.waypoints()])
        np.testing.assert_allclose(back, w.editor.preview_points(), atol=1e-3)

    def test_unreachable_marked_red_and_run_refused(self):
        w = self.win
        w.ed_order.setText("3, 4, 8")
        w.apply_text()
        w.btn_wall.setChecked(True)
        try:
            pump(0.2)
            s0 = w.rig.state
            w.start_run()
            self.assertTrue(pump(30, lambda: not w.busy))
            self.assertEqual(w.editor.bad, {1, 2})
            self.assertEqual(self.msgs[-1][0], "warning")
            self.assertIn("4", self.msgs[-1][2])
            self.assertEqual(w.rig.state, s0)                               # 실행 상태로 가지 않음 (움직이지 않음)
        finally:
            w.btn_wall.setChecked(False)
            pump(0.2)
        w.check_reach()
        self.assertTrue(pump(30, lambda: not w.busy))
        self.assertEqual(w.editor.bad, set())

    def test_dry_run(self):
        w = self.win
        w.ed_order.setText("1, 16")
        w.apply_text()
        w.dry_run()
        self.assertTrue(pump(60, lambda: not w.busy and "done" in w.lbl_prog.text()))
        self.assertIn("done", w.lbl_prog.text())
        self.assertEqual(self.msgs, [])

    def test_stop_button_trips_and_recover(self):
        w = self.win
        w.ed_order.setText("6")
        w.apply_text()
        w.start_run()
        self.assertTrue(pump(10, lambda: w.rig.state == "RUNNING"))
        w.btn_stop.click()
        self.assertTrue(pump(10, lambda: not w.busy))
        self.assertTrue(w.rig.estop)
        self.assertTrue(w.btn_recover.isEnabled())
        self.assertFalse(w.btn_start.isEnabled())
        w.recover()
        self.assertTrue(pump(30, lambda: not w.busy and not w.rig.estop))
        self.assertTrue(w.btn_resume.isEnabled())
        w.start_run(resume=True)
        self.assertTrue(pump(60, lambda: not w.busy))
        self.assertIn("done", w.lbl_prog.text())

    def test_contact_search_off_presses_to_depth(self):
        w, panel = self.win, self.win.robot_panel
        try:
            w.chk_search.setChecked(False)
            w.sp_depth.setValue(0.15)
            self.assertFalse(w.tbl.isEnabled())                            # 힘 단계는 쓰지 않음
            self.assertTrue(w.sp_depth.isEnabled())
            self.assertIn("0.15 mm", w.chip_press.text())
            self.assertIn("0.15 mm below", w.lbl_search.text())
            self.assertFalse(self.settings.value("contact_search", True, type=bool))   # 다음에 켤 때도 기억
            pr = w.protocol()
            self.assertFalse(pr.contact_search)
            self.assertAlmostEqual(pr.press_depth, 0.00015)
            self.assertTrue(pump(2, lambda: "0.15 mm depth" in panel.rows["press"][1].text()))
            w.sp_depth.setValue(w.limits["d_max"] * 1e3 + 0.5)               # 압입 깊이 한계보다 깊음 → 시작 안 함
            w.start_run()
            self.assertEqual(self.msgs[-1][:2], ("warning", "Protocol"))
            self.msgs.clear()
            w.sp_depth.setValue(0.15)
            w.ed_order.setText("6, 7")
            w.apply_text()
            w.lbl_prog.setText("Ready")
            w.start_run()
            self.assertTrue(pump(60, lambda: "Run done" in w.lbl_prog.text()), w.lbl_prog.text())
            self.assertEqual(self.msgs, [])
        finally:
            w.chk_search.setChecked(True)
            w.sp_depth.setValue(0.3)
        self.assertTrue(w.tbl.isEnabled())
        self.assertIn("force steps", w.chip_press.text())
        self.assertTrue(pump(2, lambda: "force steps" in panel.rows["press"][1].text()))

    def test_align_buttons_and_readout(self):
        w = self.win
        w.btn_align_b.click()                                             # 베이스 연직
        self.assertTrue(pump(30, lambda: not w.busy))
        pump(0.2)
        self.assertIn("✓", w.lbl_tilt_v.text())
        self.assertNotIn("✓", w.lbl_tilt_s.text())                        # 센서가 0.36° 기울어 있음
        w.btn_align_s.click()                                             # 표면에 수직
        self.assertTrue(pump(30, lambda: not w.busy))
        pump(0.2)
        self.assertIn("✓", w.lbl_tilt_s.text())
        self.assertIn("✓", w.lbl_yaw.text())
        self.assertEqual(self.msgs, [])

    def ensure_logging(self):
        w = self.win
        if not w.logging_on:
            w.start_logging()
            self.assertTrue(pump(10, lambda: w.logging_on))

    def test_sensor_jog_save_point_trace_and_goto(self):
        w = self.win
        self.ensure_logging()
        w.jog_frame.setCurrentIndex(1)
        self.assertEqual(sorted(b.text() for b in w.jog_buttons), sorted(["+u", "−u", "+v", "−v", "+n", "−n"]))
        w.ed_point.setText("시작")
        w.save_point()
        self.assertTrue(pump(5, lambda: len(w.points) == 1))
        w.btn_trace.setChecked(True)
        pump(0.2)
        sh0 = float(w.lbl_suv.text().split()[2])
        w.jog((1, 0, 0))                                                   # 센서 +x 1 mm, 높이 그대로
        self.assertTrue(pump(20, lambda: not w.busy))
        pump(0.2)
        su, sv, sh = map(float, w.lbl_suv.text().split())
        self.assertAlmostEqual(sh, sh0, delta=0.01)
        w.btn_trace.setChecked(False)
        self.assertTrue(pump(5, lambda: w.lbl_trace.text().startswith("Saved")))
        w.tbl_pts.selectRow(0)
        w.goto_point()
        self.assertTrue(pump(30, lambda: not w.busy))
        pump(0.2)
        self.assertAlmostEqual(float(w.lbl_suv.text().split()[0]), w.points[0]["su"], delta=0.01)
        w.jog_frame.setCurrentIndex(0)
        name = w.lbl_trace.text().split()[1]
        self.assertTrue((pathlib.Path(w.rig.log["dir"]) / name).exists())
        self.assertTrue((pathlib.Path(w.rig.log["dir"]) / "points.csv").exists())
        self.assertEqual(self.msgs, [])

    def test_apply_limits(self):
        w = self.win
        w.left_tabs.setCurrentIndex(3)
        w.lim_spins["f_stop"].setValue(2.5)
        w.lim_spins["warn_frac"].setValue(70)
        w.apply_limits()
        self.assertTrue(pump(5, lambda: w.f_stop == 2.5))
        self.assertAlmostEqual(w.limits["warn_frac"], 0.70)
        w.lim_spins["f_stop"].setValue(3.0)
        w.lim_spins["warn_frac"].setValue(80)
        w.apply_limits()
        self.assertTrue(pump(5, lambda: w.f_stop == 3.0))


@unittest.skipIf(QApplication is None, "PySide6 없음")
class LoggingBarTests(unittest.TestCase):
    """CSV LOGGING 막대: 저장 폴더 고르기, 시작·정지, 새 폴더, sync.csv, 꺼져 있을 때 실행하면 묻기."""

    @classmethod
    def setUpClass(cls):
        from core.experiment import Protocol
        from core.rig_process import RigProxy
        from gui.main_window import MainWindow
        app()
        cls.asked = []
        cls.answer = QMessageBox.Yes
        cls._saved = {n: getattr(QMessageBox, n) for n in ("warning", "critical", "information", "question")}
        for n in ("warning", "critical", "information"):
            setattr(QMessageBox, n, staticmethod(lambda *a, **k: None))
        QMessageBox.question = staticmethod(lambda *a, **k: (cls.asked.append(a[1]), cls.answer)[1])
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg["mock"] = {"unlock_delay_s": 0.3}
        cfg["logging"] = {"autostart": False}
        cls.rig = RigProxy(cfg, False, cls.tmp.name).start()
        cls.settings = QSettings(str(pathlib.Path(cls.tmp.name) / "settings.ini"), QSettings.IniFormat)
        cls.win = MainWindow(cls.rig, protocol=Protocol(force_steps=(0.5,), hold_s=0.3, ramp_Nps=4.0,
                                                        release_hold_s=0.1), settings=cls.settings)
        cls.win.show()
        cls.win.mock_fill_approx()
        cls.win.teach()
        assert pump(60, lambda: not cls.win.busy)

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.rig.close()
        cls.tmp.cleanup()
        for n, f in cls._saved.items():
            setattr(QMessageBox, n, f)

    def test_start_stop_new_folders_and_sync(self):
        w = self.win
        self.assertTrue(pump(10, lambda: w.btn_log.isEnabled()))
        self.assertFalse(w.logging_on)
        self.assertEqual(w.lbl_log_state.text(), "Not logging")
        chosen = pathlib.Path(self.tmp.name) / "my data" / "day1"
        w.ed_log_root.setText(str(chosen))
        w.ed_log_name.setText("sample A")
        w.btn_log.click()
        self.assertTrue(pump(10, lambda: w.logging_on))
        d1 = pathlib.Path(w.rig.log["dir"])
        self.assertEqual(d1.parent, chosen)
        self.assertTrue(d1.name.endswith("_sample_A"))
        self.assertFalse(w.ed_log_root.isEnabled())                       # 기록 중에는 경로를 못 바꿈
        self.assertEqual(w.btn_log.text(), "■  Stop logging")
        self.assertTrue(pump(3, lambda: w.rig.log["rows"]["ft"] > 500))
        self.assertIn("load-cell", w.lbl_log_stats.text())
        w.btn_log.click()
        self.assertTrue(pump(10, lambda: not w.logging_on and w.btn_log.isEnabled()))
        self.assertTrue(pump(20, lambda: w.lbl_log_stats.text().startswith("Saved")))
        for f in ("ft.csv", "robot.csv", "events.csv", "meta.json", "sync.csv"):
            self.assertTrue((d1 / f).exists(), f)
        n_ft = len((d1 / "ft.csv").read_text(encoding="utf-8").splitlines())
        pump(0.5)                                                          # 꺼진 뒤에는 늘지 않는다
        self.assertEqual(len((d1 / "ft.csv").read_text(encoding="utf-8").splitlines()), n_ft)
        self.assertEqual(self.settings.value("log_root"), str(chosen))     # 다음에 켤 때도 기억
        self.assertEqual(self.settings.value("log_name"), "sample A")

        w.btn_log.click()
        self.assertTrue(pump(10, lambda: w.logging_on))
        d2 = pathlib.Path(w.rig.log["dir"])
        self.assertNotEqual(d1, d2)
        self.assertEqual(d2.parent, chosen)
        w.btn_log.click()
        self.assertTrue(pump(10, lambda: not w.logging_on and w.btn_log.isEnabled()))

    def test_run_while_not_logging_asks(self):
        w = self.win
        if w.logging_on:
            w.btn_log.click()
            self.assertTrue(pump(10, lambda: not w.logging_on))
        w.ed_log_root.setText(str(pathlib.Path(self.tmp.name) / "runs_q"))
        w.ed_order.setText("6")
        w.apply_text()
        self.asked.clear()
        type(self).answer = QMessageBox.Cancel                             # 취소 → 아무것도 안 함
        w.start_run()
        pump(0.5)
        self.assertEqual(self.asked, ["CSV logging is off"])
        self.assertFalse(w.logging_on)
        self.assertEqual(w.busy, "")
        type(self).answer = QMessageBox.Yes                                # 예 → 기록을 켜고 실행
        w.start_run()
        self.assertTrue(pump(60, lambda: w.logging_on and not w.busy and "done" in w.lbl_prog.text()))
        d = pathlib.Path(w.rig.log["dir"])
        meta = __import__("json").loads((d / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["path"]["order"], [6])                       # 경로·프로토콜이 새 폴더 meta에 들어감
        self.assertIn("frame_T", meta)                                      # 티칭한 좌표계도 이어짐
        w.btn_log.click()
        self.assertTrue(pump(10, lambda: not w.logging_on and w.btn_log.isEnabled()))


if __name__ == "__main__":
    unittest.main()
