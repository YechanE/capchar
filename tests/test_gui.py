"""GUI (화면 없이 offscreen): 경로 편집기의 클릭·드로잉, 미리보기 재생, 메인 창에서 드라이런과 도달 불가 표시."""

import json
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
REF_MODELS = ROOT / "assets" / "ref_models"       # Google Drive ref 2 · ref 3 · tactile_sr에서 받은 모델 (없으면 그 시험은 건너뜀)
SR_PT = REF_MODELS / "sr" / "models" / "espcn_final.pt"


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
        self.ed = PathEditor(5.5, 4)
        self.ed.resize(400, 400)
        self.ed.show()
        pump(0.1)

    def tearDown(self):
        self.ed.close()

    def test_click_grid_points_including_gaps_and_edges(self):
        got = []
        self.ed.pointClicked.connect(got.append)
        self.ed.set_mode("click")
        for uv in ([0.05, -0.05], [2.8, 0.1], [2.7, 2.8], [5.5, 5.5],
                   [-2.75, 19.25], [-4, -4]):
            mouse(self.ed, "press", uv)
            mouse(self.ed, "release", uv)
        self.assertEqual(got, [[0, 0], [2.75, 0], [2.75, 2.75], [5.5, 5.5], [-2.75, 19.25]])

    def test_all_81_grid_points_can_be_selected(self):
        axis = np.arange(-1, 8) * 2.75
        np.testing.assert_array_equal(self.ed.click_grid_axis(), axis)
        for u in axis:
            for v in axis:
                self.assertEqual(self.ed.snap_grid_point(u, v), [u, v])

    def test_grid_numbers_start_at_top_left_and_run_across_rows(self):
        self.assertEqual(self.ed.grid_point_uv(1), [-2.75, -2.75])
        self.assertEqual(self.ed.grid_point_uv(9), [19.25, -2.75])
        self.assertEqual(self.ed.grid_point_uv(10), [-2.75, 0])
        self.assertEqual(self.ed.grid_point_uv(11), [0, 0])
        self.assertEqual(self.ed.grid_point_uv(81), [19.25, 19.25])
        for number in range(1, 82):
            self.assertEqual(self.ed.grid_point_number(self.ed.grid_point_uv(number)), number)
        self.assertIsNone(self.ed.grid_point_number([0.1, 0]))
        for number in (0, 82):
            with self.assertRaises(ValueError):
                self.ed.grid_point_uv(number)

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
        np.testing.assert_allclose(self.ed.preview_points(), spec.preview_uv(self.ed.pitch))
        self.assertIn(len(spec), (12, 13))  # 12 mm 선, 화면 픽셀 반올림에 따라 끝점 직전까지 표본화
        self.assertTrue(np.all(np.linalg.norm(np.diff(spec.uv_mm, axis=0), axis=1) <= 1.0 + 1e-9))

    def test_preview_plays_every_point_in_order(self):
        from core.path_planner import PathSpec
        self.ed.set_spec(PathSpec.from_order([5, 6, 7]))
        steps = []
        self.ed.previewStep.connect(steps.append)
        self.ed.start_preview(interval_ms=20)
        self.assertTrue(pump(3.0, lambda: steps and steps[-1] == -1))
        self.assertEqual(steps, [0, 1, 2, -1])
        self.assertFalse(self.ed.previewing)

    def test_four_mm_taxels_with_1_5_mm_gap_and_aligned_block(self):
        from gui.path_editor import PathEditor
        from core.indenter import preset
        from core.path_planner import PathSpec
        from PySide6.QtWidgets import QGraphicsRectItem
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["sensor"]
        ed = PathEditor(cfg["pitch_mm"], cfg["n"], pad_mm=cfg["pad_mm"])
        try:
            self.assertEqual((ed.n, ed.pad, ed.pitch), (4, 4.0, 5.5))
            self.assertEqual(PathEditor().pitch, ed.pitch)
            rects = [item.rect() for item in ed.scene().items() if isinstance(item, QGraphicsRectItem)]
            self.assertEqual(len(rects), 16)
            for rect in rects:
                self.assertEqual((rect.width(), rect.height()), (4.0, 4.0))
            self.assertEqual(ed.taxel_rect(2).left() - ed.taxel_rect(1).right(), 1.5)
            self.assertEqual(ed.taxel_rect(5).top() - ed.taxel_rect(1).bottom(), 1.5)
            self.assertEqual(ed.taxel_rect(6).center(), QPointF(5.5, 5.5))
            self.assertEqual(ed.taxel_at(5.5, 5.5), 6)
            self.assertEqual(ed.taxel_at(1.99, 0), 1)
            self.assertIsNone(ed.taxel_at(2.5, 0))
            self.assertIsNone(ed.taxel_at(0, 2.5))
            ed.set_spec(PathSpec.from_order([1, 2, 6, 16]))
            np.testing.assert_allclose(ed.preview_points(), [[0, 0], [5.5, 0], [5.5, 5.5], [16.5, 16.5]])
            ed.set_indenter(preset("2x2"))
            for tid in range(1, 17):
                center = ed.taxel_rect(tid).center()
                self.assertEqual(ed._footprint([center.x(), center.y()]).boundingRect(), ed.taxel_cell_rect(tid))
            ed.set_marker([5.5, 5.5])
            self.assertEqual(ed._marker.path().boundingRect().center(), ed.taxel_rect(6).center())
        finally:
            ed.close()


@unittest.skipIf(QApplication is None, "PySide6 없음")
class IndenterEditorTests(unittest.TestCase):
    def setUp(self):
        from core.indenter import preset
        from gui.indenter_editor import IndenterEditor
        app()
        self.ed = IndenterEditor(preset("2x2"))
        self.ed.resize(400, 400)
        self.ed.show()
        pump(0.1)

    def tearDown(self):
        self.ed.close()

    def test_mouse_picks_midpoint_without_adding_pixels(self):
        c, r = min(self.ed.pins)
        pins = set(self.ed.pins)
        self.ed.set_mode("ref")
        mouse(self.ed, "press", (c + 1, r + 1))   # 네 픽셀이 만나는 점 (장면 좌표)
        self.assertEqual(self.ed.indenter().ref, (0.5, 0.5))
        self.assertEqual(self.ed.pins, pins)
        mouse(self.ed, "press", (-0.15, -0.15))    # 화면 격자 밖은 무시
        self.assertEqual(self.ed.pins, pins)
        self.assertEqual(self.ed.indenter().ref, (0.5, 0.5))

    def test_adding_and_removing_pixels_keeps_reference(self):
        ref = self.ed.ref
        c, r = min(self.ed.pins)
        self.ed.click_cell((c + 2, r))
        self.assertEqual(self.ed.ref, ref)
        self.assertEqual(len(self.ed.pins), 5)
        self.ed.set_reference(ref)
        self.assertEqual(self.ed.ref, ref)  # 전체 도심 쪽으로 분수 칸만큼 밀리지 않음
        self.ed.click_cell((c + 2, r))
        self.ed.click_cell((c, r))
        self.assertEqual(len(self.ed.pins), 3)
        self.assertEqual(self.ed.ref, ref)

    def test_every_pixel_of_start_block_can_be_removed_until_one_remains(self):
        pins = sorted(self.ed.pins)
        ref = self.ed.ref
        for index, cell in enumerate(pins[:-1]):
            mouse(self.ed, "press", (cell[0] + 0.5, cell[1] + 0.5))
            self.assertNotIn(cell, self.ed.pins)
            self.assertEqual(len(self.ed.pins), 3 - index)
            self.assertEqual(self.ed.ref, ref)
            saved = self.ed.indenter()
            self.assertEqual(saved.aligned_to_grid(), saved)
        last = next(iter(self.ed.pins))
        self.ed.click_cell(last)
        self.assertEqual(len(self.ed.pins), 1)
        self.ed.set_indenter(saved)
        self.assertEqual(self.ed.indenter(), saved)

    def test_pixel_center_grid_intersection_and_edge_can_be_selected(self):
        from core.indenter import preset
        self.ed.set_indenter(preset("4x2"))
        c, r = min(self.ed.pins)
        self.ed.set_reference((c + 2.5, r + 0.5))
        self.assertEqual(self.ed.indenter().ref, (2.5, 0.5))
        self.ed.set_mode("ref")
        pins = set(self.ed.pins)
        mouse(self.ed, "press", (c + 2.5, r + 0.5))  # 픽셀 중심
        self.assertEqual(self.ed.indenter().ref, (2, 0))
        mouse(self.ed, "press", (c + 2, r + 1))      # 격자 교차점
        self.assertEqual(self.ed.indenter().ref, (1.5, 0.5))
        mouse(self.ed, "press", (c + 2, r + 0.5))    # 격자선 중점
        self.assertEqual(self.ed.indenter().ref, (1.5, 0))
        mouse(self.ed, "press", (1, 1))              # 빈 격자에서도 형상 추가 없이 선택
        self.assertEqual(self.ed.ref, (0.5, 0.5))
        self.assertEqual(self.ed.pins, pins)
        self.ed.set_reference((c + 2.5, r + 0.5))
        self.ed.set_mode("pins")
        self.ed.click_cell((c + 3, r))
        self.assertEqual(self.ed.indenter().ref, (2.5, 0.5))  # 형상을 바꿔도 기준점 유지

    def test_fractional_reference_survives_recentering(self):
        from core.indenter import Indenter
        ind = Indenter(((0, 0), (1, 0), (0, 1), (1, 1)), (0.5, 0.5))
        self.ed.set_indenter(ind)
        self.assertEqual(self.ed.indenter(), ind)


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
        cfg["logging"].update(autostart=False, name="gui")
        cls.rig = RigProxy(cfg, False, cls.tmp.name).start()
        cls.settings = QSettings(str(pathlib.Path(cls.tmp.name) / "settings.ini"), QSettings.IniFormat)
        cls.win = MainWindow(cls.rig, protocol=Protocol(force_steps=(0.5, 1.0), hold_s=0.4, ramp_Nps=4.0,
                                                        release_hold_s=0.2), settings=cls.settings)
        assert cls.win.sp_log_hz.value() == cfg["logging"]["rate_hz"]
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

    def test_reconnect_button_preserves_resume_and_does_not_start_run(self):
        w = self.win
        pump(0.1)
        before = list(w.rig.pose)
        T, wps, can_resume = w.T.copy(), w.wps, w.can_resume
        try:
            w.can_resume = True
            w._update_buttons()
            self.assertTrue(w.btn_reconnect.isEnabled())
            w.btn_reconnect.click()
            self.assertEqual(w.busy, "reconnect")
            self.assertFalse(w.btn_reconnect.isEnabled())
            self.assertTrue(pump(10, lambda: not w.busy))
            self.assertTrue(w.can_resume)
            self.assertTrue(w.btn_resume.isEnabled())
            self.assertIs(w.wps, wps)
            np.testing.assert_array_equal(w.T, T)
            self.assertTrue(pump(2, lambda: w.rig.pose is not None))
            np.testing.assert_allclose(w.rig.pose, before, atol=1e-8)
            self.assertIn("No motion", w.statusBar().currentMessage())
            self.assertEqual(self.msgs, [])
        finally:
            w.can_resume = can_resume
            w._update_buttons()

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

    def test_teach_points_auto_save_edit_and_load(self):
        from unittest import mock
        from core import teach_file
        import gui.main_window as mw
        w = self.win
        before = [None if a is None else list(a) for a in w.approx]
        folder = pathlib.Path(self.tmp.name) / "teach_points"
        self.assertEqual(w.teach_dir(), folder.resolve())                    # 설정 파일 옆
        hist = lambda: len(list((folder / "history").glob("*.json")))
        try:
            # Record → 바로 파일로 (펜던트 단위 mm · rad)
            pump(0.2)
            n0 = hist() if folder.exists() else 0
            w.record_approx(0)
            p1 = list(w.approx[0])
            d = json.loads((folder / "teach_points.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(d["points"]["P1"]["pose"][0], p1[0] * 1e3, places=9)
            self.assertEqual(hist(), n0 + 1)
            self.assertIn("teach_points.json", w.lbl_teach_file.text())

            # 값 입력: P2만 고치고 P3은 비움. 고치지 않은 P1은 반올림 없이 그대로
            def typed(dlg):
                for c, x in enumerate(["-491.9613", "68.9152", "40.2631", "-2.292714", "2.145335", "0.002634"]):
                    dlg.tbl.item(1, c).setText(x)
                for c in range(6):
                    dlg.tbl.item(2, c).setText("")
                dlg.accept()
                return dlg.result()
            with mock.patch.object(mw.TeachPointsDialog, "exec", typed):
                w.btn_teach_edit.click()
            self.assertEqual(w.approx[0], p1)
            np.testing.assert_allclose(w.approx[1], [-0.4919613, 0.0689152, 0.0402631, -2.292714, 2.145335, 0.002634],
                                       atol=1e-12)
            self.assertIsNone(w.approx[2])
            self.assertEqual(w.lbl_approx[2].text(), "not recorded")
            self.assertTrue(w.btn_go_rec[2].isEnabled())                     # 티칭한 뒤에는 기록 없이도 티칭한 점으로
            self.assertEqual(teach_file.load(folder / "teach_points.json")[1], w.approx[1])
            self.assertEqual(hist(), n0 + 2)
            saved_file = sorted((folder / "history").glob("*.json"))[-1]

            # 잘못 입력하면 창이 안 닫히고 이유를 알림
            dlg = mw.TeachPointsDialog(w, w.approx, (1, 4, 13), w.rig.pose)
            dlg.tbl.item(2, 0).setText("12")                                 # 한 칸만
            dlg.accept()
            self.assertNotEqual(dlg.result(), mw.QDialog.Accepted)
            self.assertIn("P3: fill all six values", self.msgs[-1][2])
            dlg.tbl.selectRow(2)
            dlg._use_current()                                               # 지금 로봇 자세로 채우기
            self.assertEqual(dlg.values()[2], [float(x) for x in w.rig.pose])

            # 불러오기: 저장해 둔 파일로 되돌림, 잘못된 파일은 경고만
            w.mock_fill_approx()
            w.load_teach_values(str(saved_file))
            self.assertEqual(w.approx[0], p1)
            self.assertIsNone(w.approx[2])
            bad = pathlib.Path(self.tmp.name) / "bad.json"
            bad.write_text('{"points": {"P1": {"pose": [1, 2, 3]}}}', encoding="utf-8")
            self.msgs.clear()
            w.load_teach_values(str(bad))
            self.assertEqual(self.msgs[-1][:2], ("warning", "Load teach points"))
            self.assertEqual(w.approx[0], p1)
            with mock.patch.object(mw.QFileDialog, "getOpenFileName", lambda *a, **k: (str(saved_file), "")):
                w.btn_teach_load.click()                                     # 버튼은 저장 폴더에서 연다
            self.assertEqual(w.approx[0], p1)
        finally:
            w._apply_teach_values(before)

    def test_press_speed_in_protocol_card(self):
        w = self.win
        before = w.sp_speed.value()
        try:
            self.assertEqual(w.sp_speed.maximum(), 5.0)
            self.assertAlmostEqual(w.protocol().press_speed, before * 1e-3)
            w.sp_speed.setValue(0.8)
            self.assertAlmostEqual(w.protocol().press_speed, 0.0008)
            self.assertEqual(w.settings.value("press_speed_mm_s", type=float), 0.8)    # 다음에 켤 때도
            w.sp_speed.setValue(9.0)
            self.assertEqual(w.sp_speed.value(), 5.0)                         # 상한 5 mm/s
        finally:
            w.sp_speed.setValue(before)

    def test_go_back_to_recorded_point_exactly_and_remember_it(self):
        from scipy.spatial.transform import Rotation
        w = self.win
        before = [None if a is None else list(a) for a in w.approx]
        try:
            self.assertEqual([b.text() for b in w.btn_go_rec], ["Go"] * 3)
            pump(0.2)
            w.record_approx(0)                                              # 지금 자세를 P1로 기록
            rec = list(w.approx[0])
            self.assertEqual(json.loads(w.settings.value("teach_approx"))[0], rec)
            w.jog_frame.setCurrentIndex(0)
            w.jog_step.setCurrentIndex(2)                                    # 5 mm
            for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                w.jog(d)
                self.assertTrue(pump(30, lambda: not w.busy))
            pump(0.2)
            self.assertGreater(np.linalg.norm(np.array(w.rig.pose[:3]) - rec[:3]), 0.008)
            taught = w.teach_points
            w.teach_points = None                                           # 티칭 전: Go = 기록한 자세 그대로
            w._update_buttons()
            self.assertTrue(w.btn_go_rec[0].isEnabled())
            w.btn_go_rec[0].click()
            w.teach_points = taught
            self.assertEqual(w.busy, "move_to")
            self.assertTrue(pump(60, lambda: not w.busy))
            pump(0.2)
            np.testing.assert_allclose(w.rig.pose[:3], rec[:3], atol=2e-5)  # 기록한 위치 · 자세 그대로
            np.testing.assert_allclose(Rotation.from_rotvec(w.rig.pose[3:]).as_matrix(),
                                       Rotation.from_rotvec(rec[3:]).as_matrix(), atol=1e-4)
            # 다시 켜도 기록이 남음 (설정에서 되살림)
            w.approx = [None, None, None]
            w._restore_approx()
            self.assertEqual(w.approx[0], rec)
            self.assertTrue(w.lbl_approx[0].text().endswith("(saved)"))
            self.assertEqual(self.msgs, [])
        finally:
            w.jog_step.setCurrentIndex(1)
            for i, a in enumerate(before):
                if a is not None:
                    w._set_approx(i, a)
            w._update_buttons()

    def test_run_uses_one_pose_p1_yaw_face_parallel_to_plane(self):
        from scipy.spatial.transform import Rotation
        from core.frames import tool_angles, tool_z
        from core.path_planner import PathSpec
        w = self.win
        saved_approx, saved_spec = w.teach_approx, w.spec
        R0 = Rotation.from_rotvec([np.pi, 0, 0])
        # 기록할 때마다 툴을 조금씩 다르게 돌리고 기울였다고 둠: 측정은 P1의 요만 쓰고, 면은 평면에 평행
        w.teach_approx = [[*a[:3], *(Rotation.from_euler("z", d, degrees=True) * R0
                                      * Rotation.from_euler("xy", [t, -2.0], degrees=True)).as_rotvec()]
                          for a, d, t in zip(saved_approx, (49.4, 47.0, 52.0), (3.0, 1.0, 4.0))]
        n = w.T[:3, 2]
        try:
            w.set_spec(PathSpec.from_order([1, 4, 13, 6, 16]))
            wps = w.waypoints()
            for wp in wps:
                np.testing.assert_allclose(tool_z(wp.rv), -n, atol=1e-9)                 # 면 ∥ 세 점 평면
                np.testing.assert_allclose(Rotation.from_rotvec(wp.rv).as_matrix(),
                                           Rotation.from_rotvec(wps[0].rv).as_matrix(), atol=1e-12)   # 모든 점 같은 자세
            self.assertAlmostEqual(tool_angles([0, 0, 0, *wps[0].rv], w.T).yaw_deg,
                                   tool_angles(w.teach_approx[0], w.T).yaw_deg, places=6)   # 요 = P1 기록
            for wp, p in zip(wps[:3], w.teach_points):
                np.testing.assert_allclose(wp.p, p, atol=1e-12)                          # 위치는 기록한 점 그대로
            w.set_spec(PathSpec.from_order([1, 4, 13]))
            w.dry_run()
            self.assertTrue(pump(120, lambda: not w.busy))
            pump(0.2)
            np.testing.assert_allclose(tool_z(w.rig.pose[3:]), -n, atol=1e-4)
            np.testing.assert_allclose(w.rig.pose[:2], np.asarray(w.teach_points[2])[:2], atol=1e-4)
            self.assertEqual([m for m in self.msgs if m[0] != "information"], [])
        finally:
            w.teach_approx = saved_approx
            w.set_spec(saved_spec)

    def test_frame_goes_exactly_through_recorded_points_even_if_skewed_or_mirrored(self):
        w = self.win
        try:
            w._seg_teach_src[1].click()
            w.sp_teach_gap.setValue(0.0)
            w.mock_fill_approx()
            a0, a1, a2 = (np.array(a) for a in w.approx)
            ex, ey = a1[:3] - a0[:3], a2[:3] - a0[:3]
            w._set_approx(1, [*(a0[:3] + ex * 20 / 16.5), *a0[3:]])                     # P4 3.5 mm 멀리
            w._set_approx(2, [*(a0[:3] - ey + 0.001 * ex / np.linalg.norm(ex)), *a0[3:]])  # P13 반대쪽 (거울) · 1 mm 옆
            rec = [list(a) for a in w.approx]
            w.btn_teach.click()
            self.assertTrue(pump(20, lambda: not w.busy))
            self.msgs.clear()                                                # 설계와 다르다는 안내 창은 정상

            def suv():
                pump(0.3)
                return [float(x) for x in w.lbl_suv.text().split()]
            w.sp_goto_h.setValue(0.0)                                        # Go = 티칭한 점 바로 위 0 mm
            for i, want in ((2, [0, 16.5, 0]), (1, [16.5, 0, 0]), (0, [0, 0, 0])):
                w.btn_go_rec[i].click()
                self.assertTrue(pump(60, lambda: not w.busy))
                got = suv()                                                  # 멈출 때까지 잠깐 기다린 뒤 읽음
                np.testing.assert_allclose(w.rig.pose[:3], rec[i][:3], atol=2e-5)
                np.testing.assert_allclose(got, want, atol=0.02)
            # 센서 조그 +v는 기록한 P13 쪽으로 (거울 배치여도), u · 높이는 그대로
            w.jog_frame.setCurrentIndex(1)
            w.jog((0, 1, 0))
            self.assertTrue(pump(30, lambda: not w.busy))
            np.testing.assert_allclose(suv(), [0, 1.0, 0], atol=0.02)
            self.assertEqual(self.msgs, [])
        finally:
            w.sp_goto_h.setValue(2.0)
            w.jog_frame.setCurrentIndex(0)
            w._seg_teach_src[0].click()
            w.mock_fill_approx()
            w.teach()
            self.assertTrue(pump(60, lambda: not w.busy))

    def test_misplaced_recorded_point_warns_after_building_frame(self):
        w = self.win
        try:
            w._seg_teach_src[1].click()
            w.mock_fill_approx()
            p1 = list(w.approx[0])
            w._set_approx(0, [p1[0] + 0.015, p1[1], p1[2] + 0.002, *p1[3:]])    # 11-09처럼 P1만 15 mm 옆 · 2 mm 위
            w.btn_teach.click()
            self.assertTrue(pump(20, lambda: not w.busy))
            warn = [m for m in self.msgs if m[1] == "Check the taught points"]
            self.assertEqual(len(warn), 1)
            self.assertIn("P1 → P4", warn[0][2])
            self.assertIn("P1 is the reference", warn[0][2])
            self.msgs.clear()
            w.mock_fill_approx()                                             # 제대로 기록하면 경고 없음
            w.btn_teach.click()
            self.assertTrue(pump(20, lambda: not w.busy))
            self.assertEqual(self.msgs, [])
        finally:
            w._seg_teach_src[0].click()
            w.mock_fill_approx()
            w.teach()
            self.assertTrue(pump(60, lambda: not w.busy))

    def test_teach_without_contact_from_recorded_points(self):
        w = self.win
        T0 = w.T.copy()
        try:
            self.assertEqual(w.btn_teach_one.text(), "Probe P1 and build frame")
            self.assertFalse(w.sp_teach_gap.isEnabled())
            w._seg_teach_src[1].click()
            self.assertEqual(w.btn_teach_one.text(), "Build frame from P1 (no contact)")
            self.assertEqual(w.btn_teach.text(), "Build frame from recorded points")
            self.assertTrue(w.sp_teach_gap.isEnabled())
            w.sp_teach_gap.setValue(2.0)                                     # 가짜 대략 자세 = 탁셀 위 2 mm
            self.assertFalse(w.settings.value("teach_probe", type=bool))
            w.mock_fill_approx()
            w.btn_teach_one.click()
            self.assertTrue(pump(20, lambda: not w.busy))
            np.testing.assert_allclose(w.teach_points[0], np.array(w.approx[0][:3]) - [0, 0, 0.002], atol=1e-12)
            np.testing.assert_allclose(w.T[:3, 3], T0[:3, 3], atol=3e-4)    # 프로빙한 표면과 거의 같음
            self.assertEqual(self.msgs, [])
        finally:
            w._seg_teach_src[0].click()
            w.sp_teach_gap.setValue(0.0)
            w.mock_fill_approx()
            w.teach()
            self.assertTrue(pump(60, lambda: not w.busy))
        self.assertTrue(w.settings.value("teach_probe", type=bool))

    def test_go_after_teaching_uses_the_run_pose_and_height(self):
        from core.frames import tool_angles, tool_z
        from core.path_planner import PathSpec
        w = self.win
        self.assertEqual([b.text() for b in w.btn_go_rec], ["Go"] * 3)
        self.assertTrue(all(b.isEnabled() for b in w.btn_go_rec))
        n = w.T[:3, 2]
        w.set_spec(PathSpec.from_order([1, 4, 13]))
        for i, wp in enumerate(w.waypoints()):                              # 계산: 측정과 같은 위치 · 자세
            pose = w.goto_taught_pose(i, 2.0)
            np.testing.assert_allclose(pose[:3], wp.p + 2e-3 * n, atol=1e-12)
            np.testing.assert_allclose(pose[3:], wp.rv, atol=1e-12)
        try:                                                                 # 버튼으로 실제 이동
            for i, h in enumerate([2.0, 2.0, 0.5]):
                w.sp_goto_h.setValue(h)
                w.btn_go_rec[i].click()
                self.assertEqual(w.busy, "move_to")
                self.assertTrue(pump(60, lambda: not w.busy))
                pump(0.3)
                p = np.array(w.rig.pose)
                np.testing.assert_allclose(p[:3], np.asarray(w.teach_points[i]) + h * 1e-3 * n, atol=2e-5)
                np.testing.assert_allclose(tool_z(p[3:]), -n, atol=1e-4)
            self.assertIn("✓", w.lbl_tilt_s.text())
            self.assertEqual(w.settings.value("goto_height_mm", type=float), 0.5)
            self.assertEqual(self.msgs, [])
        finally:
            w.sp_goto_h.setValue(2.0)

    def test_press_here_along_normal(self):
        from core.frames import tool_angles
        w = self.win
        w.sp_goto_h.setValue(0.5)
        old = (w.sp_man_depth.value(), w.sp_man_force.value(), w.sp_man_speed.value(), w.sp_man_hold.value())
        try:
            w.btn_go_rec[1].click()                                         # P4 위 0.5 mm
            self.assertTrue(pump(60, lambda: not w.busy))
            pump(0.2)
            start = np.array(w.rig.pose)
            self.assertTrue(w.btn_press.isEnabled())
            w._seg_man_mode[0].click()
            self.assertTrue(not w.sp_man_depth.isHidden() and w.sp_man_force.isHidden())   # 탭과 상관없이
            w.sp_man_depth.setValue(0.1)
            w.sp_man_speed.setValue(2.0)
            w.sp_man_hold.setValue(0.3)
            peak = []
            w.btn_press.click()
            self.assertEqual(w.busy, "press")
            self.assertFalse(w.btn_press.isEnabled())
            self.assertTrue(pump(60, lambda: (peak.append(w.rig.ft[-1][1] if w.rig.ft else 0), not w.busy)[1]))
            pump(0.2)
            self.assertIn("Pressed from h 0.50 mm to h -0.10", w.lbl_press.text())
            self.assertGreater(max(peak), 0.3)                              # 실제로 눌렸다
            np.testing.assert_allclose(w.rig.pose[:3], start[:3], atol=3e-5)            # 출발 자리로 돌아옴
            self.assertLess(tool_angles(w.rig.pose, w.T).tilt_surface_deg, 0.01)
            self.assertEqual(w.settings.value("manual_depth_mm", type=float), 0.1)

            w._seg_man_mode[1].click()                                      # 힘까지
            self.assertEqual(w.lbl_man_target.text(), "Target force")
            w.sp_man_force.setValue(0.8)
            w.btn_press.click()
            self.assertTrue(pump(60, lambda: not w.busy))
            self.assertIn("contact at h", w.lbl_press.text())
            mean = float(w.lbl_press.text().split("mean ")[1].split(" N")[0])
            self.assertAlmostEqual(mean, 0.8, delta=0.15)
            self.assertEqual(self.msgs, [])

            w.sp_man_force.setValue(w.f_stop + 1)                           # 정지 한계 이상은 보내지 않음
            w.btn_press.click()
            self.assertEqual(w.busy, "")
            self.assertEqual(self.msgs[-1][:2], ("warning", "Manual press"))
        finally:
            w._seg_man_mode[0].click()
            for sp, x in zip((w.sp_man_depth, w.sp_man_force, w.sp_man_speed, w.sp_man_hold), old):
                sp.setValue(x)
            w.sp_goto_h.setValue(2.0)

    def test_manual_press_straight_down_and_use_contact(self):
        from scipy.spatial.transform import Rotation
        w = self.win
        before = [None if a is None else list(a) for a in w.approx]
        old = (w.sp_man_depth.value(), w.sp_man_speed.value(), w.sp_man_hold.value(), w.sp_man_search.value())
        try:
            w._seg_man_axis[1].click()                                      # Base −Z
            self.assertEqual(w.settings.value("manual_axis"), "base")
            self.assertFalse(w.sp_man_search.isHidden())
            self.assertEqual(w.lbl_man_target.text(), "Depth past contact")
            taught = w.teach_points
            w.teach_points = None                                           # 좌표계 없이도 바로 아래로는 누를 수 있음
            w._update_buttons()
            self.assertTrue(w.btn_press.isEnabled())
            w._seg_man_axis[0].click()
            self.assertFalse(w.btn_press.isEnabled())
            w._seg_man_axis[1].click()
            w.teach_points = taught
            w._update_buttons()
            self.assertFalse(any(b.isEnabled() for b in w.btn_use_contact))
            w.sp_goto_h.setValue(2.0)
            w.btn_go_rec[0].click()                                         # P1 위 2 mm → 툴을 RX 5° 기울임
            self.assertTrue(pump(60, lambda: not w.busy))
            w.jog_frame.setCurrentIndex(0)
            w.jog_rot_step.setCurrentIndex(2)
            w.jog_rotate(0, 1)
            self.assertTrue(pump(60, lambda: not w.busy))
            w.jog_rot_step.setCurrentIndex(1)
            pump(0.2)
            start = np.array(w.rig.pose)
            w._seg_man_mode[0].click()
            w.sp_man_depth.setValue(0.1)
            w.sp_man_speed.setValue(3.0)
            w.sp_man_hold.setValue(0.2)
            w.sp_man_search.setValue(4.0)
            w.btn_press.click()
            self.assertEqual(w.busy, "press")
            self.assertTrue(pump(60, lambda: not w.busy))
            pump(0.2)
            self.assertIn("Straight down, tool", w.lbl_press.text())
            tilt = float(w.lbl_press.text().split("tool ")[1].split("°")[0])
            self.assertGreater(tilt, 4.5)                                   # RX 5°로 기울인 채로 눌렀다
            self.assertIn("held 0.1", w.lbl_press.text())
            np.testing.assert_allclose(w.rig.pose[:3], start[:3], atol=3e-5)            # 바로 위로 돌아옴
            c = np.array(w.last_contact)
            np.testing.assert_allclose(c[:2], start[:2], atol=3e-5)                      # 접촉점 x · y = 출발점
            np.testing.assert_allclose(Rotation.from_rotvec(c[3:]).as_matrix(),
                                       Rotation.from_rotvec(start[3:]).as_matrix(), atol=1e-6)
            self.assertTrue(all(b.isEnabled() for b in w.btn_use_contact))
            w.btn_use_contact[0].click()                                    # 접촉점을 P1으로
            np.testing.assert_allclose(w.approx[0], c, atol=1e-12)
            self.assertEqual(self.msgs, [])
        finally:
            w._seg_man_axis[0].click()
            for sp, x in zip((w.sp_man_depth, w.sp_man_speed, w.sp_man_hold, w.sp_man_search), old):
                sp.setValue(x)
            for i, a in enumerate(before):
                w._set_approx(i, a)
            w._store_approx()
            w._update_buttons()

    def test_normal_to_sensor_turns_to_the_plane_through_points_with_height_differences(self):
        from core.frames import tool_z
        w = self.win
        try:
            w._seg_teach_src[1].click()
            w.sp_teach_gap.setValue(0.0)
            w.mock_fill_approx()
            a = list(w.approx[2])
            w._set_approx(2, [*a[:2], a[2] + 0.0024, *a[3:]])               # P13만 2.4 mm 높게 (11-10 기록처럼)
            w.btn_teach.click()
            self.assertTrue(pump(20, lambda: not w.busy))
            p1, p4, p13 = (np.asarray(p) for p in w.teach_points)
            n = w.T[:3, 2]
            self.assertAlmostEqual(float(n @ (p13 - p1)), 0.0, places=12)   # 높이 차이가 법선에 들어감
            self.assertAlmostEqual(float(n @ (p4 - p1)), 0.0, places=12)
            self.assertGreater(float(w.lbl_tilt.text().rstrip("°")), 7.0)
            self.assertGreater(float(w.lbl_normal.text().rstrip("°")), 7.0)  # 기록한 툴(연직)과 법선 사이
            self.msgs.clear()                                                # 높이 차이 안내 창은 정상
            w.btn_align_n.click()                                            # Normal to sensor · keep yaw
            self.assertTrue(pump(60, lambda: not w.busy))
            pump(0.3)
            np.testing.assert_allclose(tool_z(w.rig.pose[3:]), -n, atol=1e-4)
            self.assertIn("✓", w.lbl_tilt_s.text())
            for wp in w.waypoints():                                         # 측정 자세도 같은 평면에 수직
                np.testing.assert_allclose(tool_z(wp.rv), -n, atol=1e-9)
            self.assertEqual(self.msgs, [])
        finally:
            w._seg_teach_src[0].click()
            w.mock_fill_approx()
            w.teach()
            self.assertTrue(pump(60, lambda: not w.busy))

    def test_input_methods_update_editor(self):
        w = self.win
        w.preset("raster")
        self.assertEqual(w.spec.order, list(range(1, 17)))
        w.ed_order.setText("1-3, 7")
        w.apply_text()
        expected = [w.editor.grid_point_uv(number) for number in (1, 2, 3, 7)]
        np.testing.assert_allclose(w.spec.uv_mm, expected)
        w.ed_order.setText("1, 82")
        w.apply_text()
        self.assertEqual(self.msgs[-1][0], "warning")
        np.testing.assert_allclose(w.spec.uv_mm, expected)  # 잘못된 입력은 경로를 안 바꿈
        w.btn_click.click()
        np.testing.assert_allclose(w.spec.uv_mm, expected)  # 클릭 모드로 바꿔도 유지
        w.clear_path()
        w.click_taxel(9)
        w.click_taxel(10)
        self.assertEqual((w.spec.kind, w.spec.source), ("points", "click"))
        np.testing.assert_allclose(w.spec.uv_mm, [[0, 11], [5.5, 11]])
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "p.csv"
            p.write_text("u_mm,v_mm\n0,0\n3,3\n6,6\n", encoding="utf-8")
            w.load_csv(str(p))
        self.assertEqual(w.spec.kind, "points")
        # 미리보기 점 = 실제 웨이포인트 (그리드로 되돌린 값)
        from core.path_planner import base_to_grid
        back = np.array([base_to_grid(wp.p, *w.teach_points, w.pitch) for wp in w.waypoints()])
        np.testing.assert_allclose(back, w.editor.preview_points(), atol=1e-3)

    def test_grid_click_path_preview_waypoints_and_csv_match(self):
        from core.path_planner import base_to_grid, load_path_csv
        w = self.win
        old = w.spec
        try:
            w.btn_click.click()
            w.clear_path()
            w.editor.resize(450, 450)
            pump(0.1)
            points = [[0, 0], [2.75, 0], [2.75, 2.75], [5.5, 5.5], [-2.75, 19.25]]
            for uv in points:
                mouse(w.editor, "press", uv)
                mouse(w.editor, "release", uv)
            self.assertEqual((w.spec.kind, w.spec.source), ("points", "click"))
            self.assertTrue(w.btn_click.isChecked())
            np.testing.assert_allclose(w.editor.preview_points(), points)
            self.assertIn("5 points · click", w.lbl_path.text())
            back = np.array([base_to_grid(wp.p, *w.teach_points, w.pitch) for wp in w.waypoints()])
            np.testing.assert_allclose(back, points, atol=1e-9)
            with tempfile.TemporaryDirectory() as folder:
                target = pathlib.Path(folder) / "grid.csv"
                w.save_csv(str(target))
                imported = load_path_csv(target)
                np.testing.assert_allclose(imported.preview_uv(w.pitch), points)
            footprint = w.editor._footprint(points[-1]).boundingRect()
            self.assertTrue(w.editor.extent().contains(footprint))
            w.clear_path()
            self.assertEqual(w.spec.kind, "points")
            self.assertEqual(len(w.spec), 0)
        finally:
            w.set_spec(old)

    def test_numbered_grid_order_and_reclick_remove_points(self):
        from core.path_planner import base_to_grid
        w = self.win
        old = w.spec
        try:
            w.ed_order.setText("1-3, 12, 21-19")
            w.apply_text()
            numbers = [1, 2, 3, 12, 21, 20, 19]
            expected = [w.editor.grid_point_uv(number) for number in numbers]
            self.assertEqual(w.spec.source, "typed")
            np.testing.assert_allclose(w.editor.preview_points(), expected)
            back = [base_to_grid(wp.p, *w.teach_points, w.pitch) for wp in w.waypoints()]
            np.testing.assert_allclose(back, expected, atol=1e-9)
            # 번호 입력으로 만든 경로의 가운데 점도 다시 클릭하면 제거되고 재번호를 매긴다.
            mouse(w.editor, "press", expected[3])
            mouse(w.editor, "release", expected[3])
            remaining = expected[:3] + expected[4:]
            np.testing.assert_allclose(w.spec.uv_mm, remaining)
            self.assertEqual(w.spec.labels(), [f"W{i}" for i in range(1, 7)])
            self.assertIn("6 points", w.lbl_path.text())
            self.assertEqual(w.ed_order.text(), "1, 2, 3, 21, 20, 19")
            # 다시 누르면 맨 뒤에 추가, 한 번 더 누르면 다시 삭제.
            w.click_point(expected[3])
            np.testing.assert_allclose(w.spec.uv_mm[-1], expected[3])
            w.click_point(expected[3])
            np.testing.assert_allclose(w.spec.uv_mm, remaining)
            for uv in remaining:
                w.click_point(uv)
            self.assertEqual(len(w.spec), 0)
            self.assertEqual(w.lbl_path.text(), "no path")
            # 프리셋 경로에서도 선택된 점을 누르면 그 점만 제거.
            w.preset("raster")
            w.click_point([0, 0])
            self.assertEqual(len(w.spec), 15)
            self.assertFalse(any(np.array_equal(uv, [0, 0]) for uv in w.spec.uv_mm))
        finally:
            w.set_spec(old)

    def test_unreachable_marked_red_and_run_refused(self):
        w = self.win
        w.ed_order.setText("15, 17, 35")  # 탁셀 3, 4, 8 중심의 격자 번호
        w.apply_text()
        w.btn_wall.setChecked(True)
        try:
            pump(0.2)
            s0 = w.rig.state
            w.start_run()
            self.assertTrue(pump(30, lambda: not w.busy))
            self.assertEqual(w.editor.bad, {1, 2})
            self.assertEqual(self.msgs[-1][0], "warning")
            self.assertIn("W2", self.msgs[-1][2])
            self.assertEqual(w.rig.state, s0)                               # 실행 상태로 가지 않음 (움직이지 않음)
        finally:
            w.btn_wall.setChecked(False)
            pump(0.2)
        w.check_reach()
        self.assertTrue(pump(30, lambda: not w.busy))
        self.assertEqual(w.editor.bad, set())

    def test_dry_run(self):
        w = self.win
        w.ed_order.setText("11, 71")
        w.apply_text()
        w.dry_run()
        self.assertTrue(pump(60, lambda: not w.busy and "done" in w.lbl_prog.text()))
        self.assertIn("done", w.lbl_prog.text())
        self.assertEqual(self.msgs, [])

    def test_stop_button_trips_and_recover(self):
        w = self.win
        w.ed_order.setText("31")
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
            w.sp_release_height.setValue(2.5)
            self.assertFalse(w.tbl.isEnabled())                            # 힘 단계는 쓰지 않음
            self.assertTrue(w.sp_depth.isEnabled())
            self.assertTrue(w.sp_release_height.isEnabled())
            self.assertIn("0.15 mm", w.chip_press.text())
            self.assertIn("0.15 mm below", w.lbl_search.text())
            self.assertFalse(self.settings.value("contact_search", True, type=bool))   # 다음에 켤 때도 기억
            pr = w.protocol()
            self.assertFalse(pr.contact_search)
            self.assertAlmostEqual(pr.press_depth, 0.00015)
            self.assertAlmostEqual(pr.release_height, 0.0025)
            self.assertAlmostEqual(self.settings.value("release_height_mm", type=float), 2.5)
            self.assertIn("2.50 mm above", w.lbl_search.text())
            self.assertTrue(pump(2, lambda: "0.15 mm depth" in panel.rows["press"][1].text()))
            self.assertIn("2.50 mm above", panel.rows["release"][1].text())
            w.sp_depth.setValue(w.limits["d_max"] * 1e3 + 0.5)               # 압입 깊이 한계보다 깊음 → 시작 안 함
            w.start_run()
            self.assertEqual(self.msgs[-1][:2], ("warning", "Protocol"))
            self.msgs.clear()
            w.sp_depth.setValue(0.15)
            w.ed_order.setText("31, 33")
            w.apply_text()
            w.lbl_prog.setText("Ready")
            w.start_run()
            self.assertTrue(pump(60, lambda: "Run done" in w.lbl_prog.text()), w.lbl_prog.text())
            self.assertEqual(self.msgs, [])
            meta = json.loads((pathlib.Path(w.rig.log["dir"]) / "meta.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(meta["protocol"]["release_height"], 0.0025)
        finally:
            w.chk_search.setChecked(True)
            w.sp_depth.setValue(0.3)
            w.sp_release_height.setValue(1.0)
        self.assertTrue(w.tbl.isEnabled())
        self.assertFalse(w.sp_release_height.isEnabled())
        self.assertIn("force steps", w.chip_press.text())
        self.assertTrue(pump(2, lambda: "force steps" in panel.rows["press"][1].text()))

    def test_logging_rate_can_change_while_recording_and_is_remembered(self):
        w = self.win
        if not w.logging_on:
            w.start_logging()
            self.assertTrue(pump(10, lambda: w.logging_on))
        old = w.sp_log_hz.value()
        try:
            w.sp_log_hz.setValue(25)
            w.sp_log_hz.editingFinished.emit()
            self.assertTrue(pump(5, lambda: w.rig.log.get("rate_hz") == 25 and w.sp_log_hz.isEnabled()))
            self.assertEqual(self.settings.value("log_rate_hz", type=float), 25)
            self.assertTrue(w.logging_on)
            meta = json.loads((pathlib.Path(w.rig.log["dir"]) / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["logging"]["rate_hz"], 25)
            w.sp_log_hz.setValue(0)
            w.sp_log_hz.editingFinished.emit()
            self.assertTrue(pump(5, lambda: w.rig.log.get("rate_hz") == 0 and w.sp_log_hz.isEnabled()))
            self.assertEqual(w.sp_log_hz.text(), "Full rate")
            self.assertEqual(self.msgs, [])
        finally:
            w.sp_log_hz.setValue(old)
            w.apply_log_rate()
            self.assertTrue(pump(5, lambda: w.rig.log.get("rate_hz") == old and w.sp_log_hz.isEnabled()))

    def test_align_buttons_and_readout(self):
        w = self.win
        w.btn_align_b.click()                                             # 베이스 연직
        self.assertTrue(pump(30, lambda: not w.busy))
        pump(0.2)
        self.assertIn("✓", w.lbl_tilt_v.text())
        self.assertNotIn("✓", w.lbl_tilt_s.text())                        # 센서가 0.36° 기울어 있음
        w.jog_rot_step.setCurrentIndex(2)
        w.jog_rotate(2, 1)                                                # J6 +5°: 요를 바꿔 둠
        self.assertTrue(pump(30, lambda: not w.busy))
        w.jog_rot_step.setCurrentIndex(1)
        pump(0.2)
        yaw0 = float(w.lbl_yaw.text().split("°")[0])
        w.btn_align_n.click()                                             # 기울기만 고침, 요는 그대로
        self.assertTrue(pump(30, lambda: not w.busy))
        pump(0.2)
        self.assertIn("✓", w.lbl_tilt_s.text())
        self.assertAlmostEqual(float(w.lbl_yaw.text().split("°")[0]), yaw0, delta=0.01)
        self.assertEqual(self.msgs, [])

    def ensure_logging(self):
        w = self.win
        if not w.logging_on:
            w.start_logging()
            self.assertTrue(pump(10, lambda: w.logging_on))

    def test_indenter_shape_and_reference(self):
        from core.indenter import Indenter, preset
        w = self.win
        ed = w.ind_editor
        w.set_indenter(preset("2x2"))
        c, r = min(ed.pins)
        ed.set_mode("pins")
        for cell in ((c + 2, r), (c + 2, r + 1)):
            ed.click_cell(cell)
        self.assertEqual(len(w.indenter.pins), 6)
        self.assertEqual(w.indenter.ref, (0.5, 0.5))
        ed.set_mode("ref")
        ed.set_reference((c + 1.5, r + 0.5))
        self.assertEqual(w.indenter.ref, (1.5, 0.5))
        ed.set_mode("pins")
        ed.click_cell((c + 2, r))
        self.assertEqual(w.indenter.ref, (1.5, 0.5))
        self.assertEqual(w.indenter.pixel_mm, 2.75)
        self.assertIs(w.editor.indenter, w.indenter)
        self.assertEqual(w.lbl_ind.text(), "5 pins")
        saved = Indenter.from_dict(json.loads(self.settings.value("indenter")))
        self.assertEqual(saved, w.indenter)
        self.assertEqual(w._load_indenter(None), w.indenter)
        w.set_indenter(preset("single", 5.5))
        self.assertEqual(ed.indenter(), preset("single"))
        self.assertFalse(hasattr(w, "sp_pixel"))  # 픽셀 크기를 바꾸는 입력은 없음
        self.assertEqual(self.msgs, [])

    def test_shape_import_and_generate_trajectory_stay_inside_sensor(self):
        from core.indenter import preset
        w = self.win
        before = w.indenter
        try:
            w.preset("snake")                                               # 손으로 고른 경로에서 시작
            w.import_shape(str(ROOT / "assets" / "indenter_shapes" / "r shape.txt"))
            self.assertTrue(w.indenter.is_shape)
            self.assertEqual(w.lbl_ind.text(), "shape · r shape")
            self.assertFalse(w.btn_ind_pins.isEnabled())
            self.assertEqual(w.ind_editor.indenter(), w.indenter)
            # 불러오자마자 경로가 바로 생성됨
            self.assertEqual((w.spec.kind, w.spec.source, len(w.spec)), ("points", "fit", 25))
            self.assertEqual(w.editor.outside, set())
            self.assertEqual(w.fit_info["points"], 25)
            self.assertIn("25 points", w.lbl_fit.text())
            w.ind_editor.click_cell((0, 0))                                 # 형상 윤곽은 클릭으로 바뀌지 않음
            self.assertTrue(w.indenter.is_shape)
            self.assertEqual(w._load_indenter(None), w.indenter)            # 다음 실행에도 기억
            # 생성한 경로를 쓰는 중에 인덴터를 바꾸면 그 인덴터로 바로 다시 생성
            w.set_indenter(preset("4x4"))
            self.assertEqual((w.spec.source, len(w.spec), w.editor.outside), ("fit", 25, set()))
            self.assertEqual(w.fit_info["points"], 25)
            w.set_indenter(preset("2x2"))
            self.assertEqual(len(w.spec), 49)
            # 센서보다 크면 창 없이 결과 줄에 이유, 큰 블록이 빠지면 다시 생성
            big = [(c, r) for c in range(8) for r in range(8)]
            from core.indenter import Indenter
            w.set_indenter(Indenter(tuple(big), (3.5, 3.5)))
            self.assertIsNone(w.fit_info)
            self.assertIn("No trajectory", w.lbl_fit.text())
            w.set_indenter(preset("2x2"))
            self.assertEqual((w.spec.source, len(w.spec)), ("fit", 49))
            # 버튼으로 다시 생성해도 같은 경로
            w.btn_ind_gen.click()
            self.assertEqual(len(w.spec), 49)
            w.btn_fit.click()
            self.assertEqual(len(w.spec), 49)
            # 손으로 만든 경로는 인덴터를 바꿔도 그대로 (경계 밖 점만 빨갛게)
            w.preset("snake")
            w.set_indenter(preset("4x4"))
            self.assertEqual((w.spec.kind, len(w.spec)), ("order", 16))
            self.assertTrue(w.editor.outside)
            self.assertIn("outside the sensor area", w.lbl_fit.text())
            w.import_shape(str(ROOT / "README.md"))                         # 형식이 아닌 파일은 경고만
            self.assertEqual(self.msgs[-1][:2], ("warning", "Import indenter shape"))
            self.assertEqual(w.indenter, preset("4x4"))
            self.assertEqual([m for m in self.msgs if m[1] != "Import indenter shape"], [])
        finally:
            w.preset("snake")
            w.set_indenter(before)

    def test_import_shape_dialog_opens_in_shape_folder(self):
        from unittest import mock
        import gui.main_window as mw
        w = self.win
        before = w.indenter
        shapes = ROOT / "assets" / "indenter_shapes"
        seen = []

        def pick(result):
            def f(parent, title, start, filt):
                seen.append(start)
                return result, filt
            return f
        from gui import theme
        theme.apply(QApplication.instance())                                    # GTK 파일 창은 이 앱에서 안 그려짐
        self.assertTrue(QApplication.testAttribute(Qt.AA_DontUseNativeDialogs))
        try:
            w.settings.remove("shape_dir")
            with mock.patch.object(mw.QFileDialog, "getOpenFileName", pick("")):   # 처음 · 취소
                w.btn_ind_shape.click()
            self.assertEqual(pathlib.Path(seen[-1]), shapes)
            self.assertTrue(any(shapes.glob("*.txt")))
            w.settings.setValue("shape_dir", str(ROOT / "no such folder"))           # 지운 폴더면 다시 기본 폴더
            with mock.patch.object(mw.QFileDialog, "getOpenFileName", pick(str(shapes / "+ shape.txt"))):
                w.btn_ind_shape.click()
            self.assertEqual(pathlib.Path(seen[-1]), shapes)
            self.assertEqual(w.lbl_ind.text(), "shape · + shape")
            self.assertEqual((w.spec.source, len(w.spec)), ("fit", 9))
        finally:
            w.preset("snake")
            w.set_indenter(before)

    def test_sensor_boundary_a_or_b(self):
        from core.indenter import preset
        w = self.win
        before = w.indenter
        try:
            w.preset("snake")
            w.set_indenter(preset("2x2"))
            w.btn_bounds_taxel.click()
            self.assertEqual((w.bounds_key, w.bounds), ("taxel", [-2.0, 18.5]))
            self.assertEqual(len(w.editor.outside), 12)                     # A: 바깥 탁셀 중심의 2×2는 0.75 mm 나감
            w.btn_bounds_gap.click()
            self.assertEqual(w.bounds_key, "gap")
            np.testing.assert_allclose(w.bounds, [-2.75, 19.25, -2.75, 19.25])
            self.assertEqual(w.editor.outside, set())                       # B: 점선 칸 안이라 모두 안쪽
            self.assertEqual(w.editor.bounds, (-2.75, 19.25, -2.75, 19.25))
            self.assertEqual(self.settings.value("bounds"), "gap")
            w.btn_fit.click()
            self.assertEqual(len(w.spec), 49)
            self.assertEqual(w.spec.uv_mm[0].tolist(), [0.0, 0.0])          # B: 탁셀 1 중심에서 시작
            self.assertEqual(w.fit_info["bounds_mm"], [-2.75, 19.25, -2.75, 19.25])
            w.btn_bounds_taxel.click()                                      # 생성한 경로는 새 경계로 바로 다시 생성
            self.assertEqual((len(w.spec), w.spec.uv_mm[0].tolist()), (49, [0.75, 0.75]))
            self.assertEqual(w.fit_info["bounds_mm"], [-2.0, 18.5, -2.0, 18.5])
            self.assertEqual(self.msgs, [])
        finally:
            w.btn_bounds_taxel.click()
            w.preset("snake")
            w.set_indenter(before)

    def test_deleting_start_block_pixels_is_not_undone_by_save_or_reload(self):
        from core.indenter import preset
        w = self.win
        old = w.indenter
        try:
            w.set_indenter(preset("2x2"))
            w.btn_ind_pins.click()
            global_ref = w.ind_editor.ref
            for count in (3, 2, 1):
                cell = min(w.ind_editor.pins)
                mouse(w.ind_editor, "press", (cell[0] + 0.5, cell[1] + 0.5))
                self.assertEqual(len(w.indenter.pins), count)
                self.assertEqual(w.ind_editor.ref, global_ref)
                self.assertEqual(w.ind_editor.indenter(), w.indenter)
                self.assertEqual(w._load_indenter(None), w.indenter)
                self.assertIs(w.editor.indenter, w.indenter)
                self.assertEqual(w.indenter.pixel_mm, 2.75)
            w.ind_editor.click_cell(next(iter(w.ind_editor.pins)))
            self.assertEqual(len(w.indenter.pins), 1)
        finally:
            w.set_indenter(old)

    def test_indenter_center_buttons_preview_and_saved_settings(self):
        from core.indenter import Indenter, preset
        w = self.win
        old = w.indenter
        try:
            w.set_indenter(preset("4x2", 2.0))
            self.assertEqual(w.indenter.pixel_mm, 2.75)
            w.btn_ind_start.click()
            w.btn_ind_center.click()
            self.assertEqual(w.indenter.pixel_mm, 2.75)
            self.assertEqual(w.indenter.ref, (0.5, 0.5))
            self.assertEqual(len(w.indenter.pins), 4)
            self.assertEqual(w.ind_editor.indenter(), w.indenter)
            self.assertIs(w.editor.indenter, w.indenter)
            self.assertIn("5.5 × 5.5 mm", w.lbl_ind_detail.text())
            rect = w.editor._footprint([5.5, 5.5]).boundingRect()
            self.assertEqual(rect, w.editor.taxel_cell_rect(6))
            self.assertAlmostEqual(rect.width(), 5.5)
            saved = Indenter.from_dict(json.loads(self.settings.value("indenter")))
            self.assertEqual(saved, w.indenter)
            self.assertEqual(w._load_indenter(None), w.indenter)
            w.btn_ind_center.click()
            self.assertEqual(w.ind_editor.mode, "ref")
        finally:
            w.btn_ind_pins.click()
            w.set_indenter(old)

    def test_legacy_saved_pixel_size_and_reference_are_migrated(self):
        from core.indenter import Indenter, preset
        old = self.settings.value("indenter")
        try:
            for legacy in (preset("single", 5.5), Indenter(preset("2x2").pins, (0, 0), 5.5)):
                self.settings.setValue("indenter", json.dumps(legacy.to_dict()))
                self.assertEqual(self.win._load_indenter(None), legacy.aligned_to_grid())
        finally:
            self.settings.setValue("indenter", old)

    def test_center_block_chooses_pixel_or_grid_without_changing_shape(self):
        from core.indenter import Indenter, preset
        w = self.win
        old = w.indenter
        try:
            w.set_indenter(preset("2x2"))
            w.btn_ind_center.click()
            self.assertEqual(w.btn_ind_center.text(), "Center block")
            self.assertTrue(w.btn_ind_center.isChecked())
            self.assertEqual(w.ind_editor.mode, "ref")
            c, r = min(w.ind_editor.pins)
            pins = w.indenter.pins
            for scene_point, expected_ref in (((c + 0.5, r + 0.5), (0, 0)),
                                               ((c + 1, r + 1), (0.5, 0.5)),
                                               ((c + 1, r + 0.5), (0.5, 0))):
                mouse(w.ind_editor, "press", scene_point)
                self.assertEqual(w.indenter.ref, expected_ref)
                self.assertEqual(w.indenter.pins, pins)
                self.assertEqual(w._load_indenter(None), w.indenter)
                saved = Indenter.from_dict(json.loads(self.settings.value("indenter")))
                self.assertEqual(saved.ref, expected_ref)
                np.testing.assert_allclose(w.editor.indenter.pins_uv([5.5, 5.5])[0],
                                           np.array([5.5, 5.5]) - np.array(expected_ref) * 2.75)
        finally:
            w.btn_ind_pins.click()
            w.set_indenter(old)

    def test_rotation_jog_buttons(self):
        w = self.win
        w.jog_frame.setCurrentIndex(1)
        self.assertEqual(sorted(b.text() for b in w.jog_rot_buttons),
                         sorted(["+Ru", "−Ru", "+Rv", "−Rv", "+J6", "−J6"]))
        w.jog_rot_step.setCurrentIndex(0)                                  # 0.1°
        w.jog_rotate(0, 1)                                                 # 센서 u 둘레 +0.1°
        self.assertTrue(pump(20, lambda: not w.busy))
        w.jog_rotate(2, -1)                                                # J6 −0.1°
        self.assertTrue(pump(20, lambda: not w.busy))
        w.jog_frame.setCurrentIndex(0)
        self.assertEqual(sorted(b.text() for b in w.jog_rot_buttons),
                         sorted(["+RX", "−RX", "+RY", "−RY", "+J6", "−J6"]))
        self.assertEqual(self.msgs, [])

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
        w.ed_order.setText("31")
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
        self.assertEqual((meta["path"]["kind"], meta["path"]["source"]), ("points", "typed"))
        self.assertEqual(meta["path"], w.spec.to_dict())                   # 경로·프로토콜이 새 폴더 meta에 들어감
        self.assertIn("frame_T", meta)                                      # 티칭한 좌표계도 이어짐
        w.btn_log.click()
        self.assertTrue(pump(10, lambda: not w.logging_on and w.btn_log.isEnabled()))


@unittest.skipIf(QApplication is None, "PySide6 없음")
class AppSettingsTests(unittest.TestCase):
    """앱 폴더마다 settings.ini: 복사본이 원본의 저장 폴더를 이어 쓰지 않는다."""

    def test_folder_settings_take_shared_values_but_not_other_log_root(self):
        from main import app_settings
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            copy, orig = tmp / "app (copy)", tmp / "app"
            copy.mkdir()
            shared = QSettings(str(tmp / "shared.conf"), QSettings.IniFormat)
            shared.setValue("bounds", "gap")
            shared.setValue("log_name", "session")
            shared.setValue("log_root", str(orig / "runs"))                 # 원본 폴더
            s = app_settings(copy, shared)
            self.assertEqual(pathlib.Path(s.fileName()), copy / "settings.ini")
            self.assertTrue((copy / "settings.ini").exists())
            self.assertEqual((s.value("bounds"), s.value("log_name")), ("gap", "session"))
            self.assertIsNone(s.value("log_root"))                           # 기본값(이 폴더의 runs)을 씀
            s.setValue("bounds", "taxel")
            s.setValue("log_root", str(tmp / "elsewhere"))                   # 사용자가 고른 곳은 그대로 기억
            s.sync()
            shared.setValue("bounds", "gap")
            again = app_settings(copy, shared)                               # 두 번째부터는 공통 설정을 안 봄
            self.assertEqual((again.value("bounds"), again.value("log_root")), ("taxel", str(tmp / "elsewhere")))
            self.assertEqual(shared.value("log_root"), str(orig / "runs"))   # 공통 설정은 건드리지 않음
            inside = tmp / "app2"
            inside.mkdir()
            shared.setValue("log_root", str(inside / "data"))                # 자기 폴더 안이면 유지
            self.assertEqual(app_settings(inside, shared).value("log_root"), str(inside / "data"))


@unittest.skipIf(QApplication is None, "PySide6 없음")
class TaxelWindowTests(unittest.TestCase):
    """Taxels 창: 메인 창과 같이 뜨고, 가짜 Cap(pF)은 배치가 고정, 칸을 누르면 Signals 그래프 채널이 바뀐다."""

    @classmethod
    def setUpClass(cls):
        from core.rig_process import RigProxy
        from gui.main_window import MainWindow
        app()
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg["logging"].update(autostart=False)
        cls.rig = RigProxy(cfg, False, cls.tmp.name).start()
        cls.settings = QSettings(str(pathlib.Path(cls.tmp.name) / "settings.ini"), QSettings.IniFormat)
        cls.win = MainWindow(cls.rig, settings=cls.settings)
        cls.win.resize(1400, 850)
        cls.win.show()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.rig.close()
        cls.tmp.cleanup()

    def test_opens_with_the_main_window_and_shows_16_values(self):
        tw = self.win.taxel_win
        self.assertTrue(pump(3, lambda: tw.isVisible()))
        self.assertTrue(pump(3, lambda: all(v == v for v in tw.grid.vals)))
        self.assertIn("Simulated sensor", tw.lbl_status.text())
        self.assertEqual(tw.chip.text(), "Live")
        self.assertFalse(tw.cmb_orient.isEnabled())             # 가짜 Cap은 배치가 정해져 있다
        self.assertFalse(tw.btn_reconnect.isEnabled())
        self.assertIsNot(tw.parent(), None)                     # 메인 창이 닫히면 같이 닫힌다
        self.assertTrue(tw.isWindow())                          # 따로 뜬 창
        # 메인 창의 딸린 창: 최대화된 메인 창 뒤로 숨지 않는다 (Keep on top으로 창을 새로 만들어도)
        self.assertIs(tw.windowHandle().transientParent(), self.win.windowHandle())
        tw.chk_top.setChecked(True)
        pump(0.2)
        self.assertTrue(tw.isVisible())
        self.assertIs(tw.windowHandle().transientParent(), self.win.windowHandle())
        tw.chk_top.setChecked(False)
        pump(0.2)
        self.assertIs(tw.windowHandle().transientParent(), self.win.windowHandle())

    def test_click_a_taxel_to_plot_it(self):
        tw = self.win.taxel_win
        self.win.show_taxels()
        pump(0.3)
        from PySide6.QtTest import QTest
        QTest.mouseClick(tw.grid, Qt.LeftButton, pos=tw.grid.cell_rect(5).center().toPoint())
        self.assertEqual(self.win.cb_chan.currentIndex(), 6)
        pump(0.2)
        self.assertIn("channel 6", self.win.lbl_cap.text())
        self.win.cb_chan.setCurrentIndex(0)

    def test_zero_views_and_reopen(self):
        tw = self.win.taxel_win
        self.win.show_taxels()
        tw.request_zero()
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        pump(0.3)
        self.assertTrue(all(abs(v) < 2.0 for v in tw.grid.vals))     # 공중: ΔC/C₀ 거의 0 %
        tw._seg_view[2].click()
        pump(0.2)
        self.assertTrue(all(5 < v < 15 for v in tw.grid.vals))         # Raw: 가짜 Cap은 약 10 pF
        tw._seg_view[0].click()
        tw.close()
        self.assertFalse(tw.isVisible())
        self.assertFalse(self.settings.value("taxel_win/open", True, type=bool))
        self.win.btn_taxels.click()
        self.assertTrue(tw.isVisible())
        self.assertTrue(self.settings.value("taxel_win/open", False, type=bool))

    @unittest.skipUnless((REF_MODELS / "ref3").is_dir(), "ref 2 · ref 3 파일 없음")
    def test_models_on_the_simulated_pf_sensor(self):
        """가짜 Cap은 값이 pF (count 변환 없이 3차식), 10 fps라 slip 판정기는 '의미 없음'을 알린다."""
        tw = self.win.taxel_win
        self.win.show_taxels()
        self.assertIsNone(tw.load_model(REF_MODELS / "ref2/261029/sum16_model_eval/sum16_coefficients.csv"))
        self.assertIsNone(tw.load_model(REF_MODELS / "ref3/Slip_detection_realtime/model/model_s0.pt"))
        tw.request_zero()
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        cap = list(self.rig.cap)
        d = np.array(cap[-1][1]) - tw.base
        self.assertTrue(tw._pf())
        np.testing.assert_allclose(tw.taxel_forces(d), tw.force_model.forces(d))   # 배치 고정, pF 그대로
        self.assertTrue(pump(3, lambda: "not meaningful" in tw.lbl_slip.text()))
        self.assertIn("Model expects ~119 fps, sensor gives 10 fps", tw.lbl_slip.text())
        tw.unload_model("force")
        tw.unload_model("slip")
        self.assertFalse(tw.model_row.isVisible())

    @unittest.skipUnless(SR_PT.exists(), "tactile_sr 파일 없음")
    def test_super_resolution_on_the_simulated_pf_sensor(self):
        """가짜 Cap (pF)도 count로 바꿔 넣고 8×8을 그리지만 '의미 없음'을 알린다."""
        tw = self.win.taxel_win
        self.win.show_taxels()
        self.assertIsNone(tw.load_model(SR_PT, "sr"))
        tw._seg_view[4].click()
        tw.request_zero()
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        self.assertTrue(pump(3, lambda: tw.sr_result is not None))
        np.testing.assert_allclose(tw._sr_counts([2.1]), [2 ** 20])
        self.assertTrue(pump(1, lambda: "Simulated pF sensor: not meaningful" in tw.lbl_sr.text()))
        self.assertEqual(len(tw.grid.sub["vals"]), 64)
        np.testing.assert_array_equal(tw._sub_perm, np.arange(64))       # 배치 고정 = 모니터 방향 그대로
        tw.unload_model("sr")
        self.assertEqual(tw.view_grp.checkedId(), 0)
        self.assertIsNone(tw.grid.sub)


@unittest.skipIf(QApplication is None, "PySide6 없음")
class TaxelWindowGWTests(unittest.TestCase):
    """실제 센서 수신 코드 + 가짜 GW_Tactile 호스트 (90° 돌려 붙인 센서): Orientation을 맞추면 누른 탁셀이 맞게 보이고,
    기록 중에는 바꿀 수 없다. cap.csv와 sync.csv에 raw가 남는다."""

    @classmethod
    def setUpClass(cls):
        from core.rig_process import RigProxy
        from gui.main_window import MainWindow
        app()
        cls._saved = {n: getattr(QMessageBox, n) for n in ("warning", "critical", "information", "question")}
        for n in ("warning", "critical", "information"):
            setattr(QMessageBox, n, staticmethod(lambda *a, **k: None))
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        cfg["logging"].update(autostart=False)
        cfg["mock"] = {"cap": "gw", "cap_mount_rot": 1}
        cls.rig = RigProxy(cfg, False, cls.tmp.name).start()
        cls.settings = QSettings(str(pathlib.Path(cls.tmp.name) / "settings.ini"), QSettings.IniFormat)
        cls.win = MainWindow(cls.rig, settings=cls.settings)
        cls.win.resize(1400, 850)
        cls.win.show()
        assert pump(5, lambda: cls.win.taxel_win.isVisible())

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.rig.close()
        cls.tmp.cleanup()
        for n, f in cls._saved.items():
            setattr(QMessageBox, n, f)

    def _press_t1(self):
        """좌표계 없이 Base −Z로 탁셀 1을 눌러 유지하는 동안 가장 크게 변한 탁셀 번호."""
        w = self.win
        w._seg_man_axis[1].click()
        w._seg_man_mode[0].click()
        w.sp_man_search.setValue(15.0)
        w.sp_man_speed.setValue(4.0)
        w.sp_man_depth.setValue(0.2)
        w.sp_man_hold.setValue(1.0)
        w.press_here()
        self.assertTrue(pump(20, lambda: w.rig.ft and w.rig.ft[-1][1] > 1.0))
        pump(0.5)
        vals = list(w.taxel_win.grid.vals)
        self.assertTrue(pump(30, lambda: not w.busy))
        return int(np.nanargmax(vals)) + 1

    @unittest.skipUnless((REF_MODELS / "ref3").is_dir(), "ref 2 · ref 3 파일 없음")
    def test_models_force_view_slip_state_and_meta(self):
        """ref 2 힘 모델 + ref 3 slip 앙상블: 쉴 때 IDLE · Σ 약 0, 누르면 CONTACT · Σ > 0, 'Force N' 보기,
        meta.json에 파일 · sha256, 다음에 켤 때 다시 읽기, 잘못된 파일은 이유를 돌려주고 그대로."""
        from core import tactile_models as tm
        from gui.sensor_window import SensorWindow
        w, tw = self.win, self.win.taxel_win
        force_csv = REF_MODELS / "ref2/261029/sum16_model_eval/sum16_coefficients.csv"
        slip_dir = REF_MODELS / "ref3/Slip_detection_realtime/model"
        self.assertFalse(tw._seg_view[3].isEnabled())
        self.assertIn("not a PyTorch checkpoint", tw.load_model(REF_MODELS / "ref3/README.md", "slip"))
        self.assertIn("missing column", tw.load_model(REF_MODELS / "ref2/261029/offsets_template.csv", "force"))
        self.assertIsNone(tw.force_model)
        self.assertIsNone(tw.slip)
        self.assertIsNone(tw.load_model(force_csv))
        self.assertIsNone(tw.load_model(slip_dir, "slip"))
        self.assertIn("Force: sum16_coefficients.csv (T1)", tw.lbl_models.text())
        self.assertIn("Slip: model/ (5 models)", tw.lbl_models.text())
        self.assertTrue(tw.model_row.isVisible())
        self.assertTrue(tw._seg_view[3].isEnabled())
        tw._seg_view[3].click()
        tw.request_zero()
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        self.assertIn(tw.lbl_slip.text(), ("Filling the 0.5 s window…", ""))
        self.assertTrue(pump(5, lambda: tw.slip_result is not None))   # 영점 뒤 0.5 s 창이 차면 판정
        pump(0.5)
        self.assertEqual(tw.chip_slip.text(), "IDLE")
        self.assertLess(abs(tw.total_force()), 0.3)
        self.assertEqual(tw.legend.unit, "N")
        self.assertTrue(tw.lbl_total.text().startswith("Σ "))

        w._seg_man_axis[1].click()
        w._seg_man_mode[0].click()
        w.sp_man_search.setValue(15.0)
        w.sp_man_speed.setValue(4.0)
        w.sp_man_depth.setValue(0.3)
        w.sp_man_hold.setValue(1.5)
        w.press_here()
        self.assertTrue(pump(20, lambda: w.rig.ft and w.rig.ft[-1][1] > 1.0))
        self.assertTrue(pump(1.0, lambda: tw.chip_slip.text() in ("CONTACT", "SLIP")))
        self.assertGreater(tw.total_force(), 0.5)
        self.assertGreater(max(tw.grid.vals), 0.2)                # Force N: 누른 탁셀 [N]
        self.assertTrue(pump(30, lambda: not w.busy))
        self.assertTrue(pump(5, lambda: tw.chip_slip.text() == "IDLE"))

        w.ed_log_root.setText(str(pathlib.Path(self.tmp.name) / "runs_models"))
        w.toggle_logging()
        self.assertTrue(pump(5, lambda: w.logging_on))
        pump(0.5)
        w.toggle_logging()
        self.assertTrue(pump(15, lambda: not w.logging_on))
        d = sorted((pathlib.Path(self.tmp.name) / "runs_models").iterdir())[-1]
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))["tactile_models"]
        self.assertEqual(meta["force"]["file"], str(force_csv.resolve()))
        self.assertEqual(meta["force"]["sha256"], tm.file_sha256(force_csv))
        self.assertEqual(len(meta["slip"]["files"]), 5)
        self.assertEqual(meta["slip"]["sha256"][0], tm.file_sha256(slip_dir / "model_s0.pt"))
        self.assertEqual((meta["slip"]["win"], meta["slip"]["thr"]), (60, 0.9))

        other = SensorWindow(w, self.settings, self.rig, False)  # 다음에 켤 때: 저장된 모델을 다시 읽는다
        self.assertEqual(other.force_model.sha256, tm.file_sha256(force_csv))
        self.assertEqual(len(other.slip.nets), 5)
        other.deleteLater()

        tw.unload_model("force")
        tw.unload_model("slip")
        self.assertEqual(tw.view_grp.checkedId(), 0)
        self.assertFalse(tw._seg_view[3].isEnabled())
        self.assertFalse(tw.model_row.isVisible())
        self.assertIsNone(self.settings.value("taxel_win/slip_model", None))

    @unittest.skipUnless(SR_PT.exists() and (REF_MODELS / "ref3").is_dir(), "tactile_sr · ref 3 파일 없음")
    def test_super_resolution_depth_view_follows_orientation_and_meta(self):
        """tactile_sr ESPCN: 'Depth µm' 보기 (탁셀마다 2×2 칸), 90° 돌려 붙인 센서에 Orientation을 맞추고 탁셀 1을 누르면
        접촉 칸이 생기고 가장 깊은 칸이 탁셀 1 안, 떼면 접촉 없음. meta.json에 파일 · sha256 · 기준선 방식, 다시 켜면 다시 읽기."""
        from core import tactile_models as tm
        from gui.sensor_window import SensorWindow
        w, tw = self.win, self.win.taxel_win
        self.assertIn("is a slip detector checkpoint", tw.load_model(
            REF_MODELS / "ref3/Slip_detection_realtime/model/model_s0.pt", "sr"))
        self.assertIn("tactile super-resolution model", tw.load_model(SR_PT, "slip"))
        self.assertIsNone(tw.sr)
        self.assertFalse(tw._seg_view[4].isEnabled())
        if (w.rig.extra.get("cap") or {}).get("rot") != 1:
            tw._set_orient(1)
            self.assertTrue(pump(3, lambda: (w.rig.extra.get("cap") or {}).get("rot") == 1))
        self.assertIsNone(tw.load_model(SR_PT, "sr"))
        self.assertIn("8×8: espcn_final.pt (ESPCN)", tw.lbl_models.text())
        self.assertTrue(tw.sr_row.isVisible() and tw._seg_view[4].isEnabled())
        tw._seg_view[4].click()
        tw.request_zero()
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        self.assertTrue(pump(3, lambda: tw.sr_result is not None))
        pump(0.5)
        self.assertTrue(tw.lbl_sr.text().startswith("8×8: no contact"), tw.lbl_sr.text())
        self.assertEqual((tw.legend.unit, tw.legend.signed), ("µm", False))
        self.assertGreaterEqual(tw.legend.rng, 100.0)                        # Auto 범위 바닥 0.1 mm

        w._seg_man_axis[1].click()
        w._seg_man_mode[0].click()
        w.sp_man_search.setValue(15.0)
        w.sp_man_speed.setValue(4.0)
        w.sp_man_depth.setValue(0.3)
        w.sp_man_hold.setValue(1.5)
        w.press_here()
        self.assertTrue(pump(20, lambda: w.rig.ft and w.rig.ft[-1][1] > 1.5))
        self.assertTrue(pump(1.0, lambda: tw.lbl_sr.text().startswith("8×8: contact")), tw.lbl_sr.text())
        disp = np.array(tw.grid.sub["vals"]).reshape(8, 8)
        i, j = np.unravel_index(np.nanargmax(disp), disp.shape)
        self.assertEqual((i // 2) * 4 + j // 2 + 1, 1)                       # 화면 칸 → 탁셀 1
        self.assertTrue(any(tw.grid.sub["mask"]))
        self.assertTrue(pump(30, lambda: not w.busy))
        self.assertTrue(pump(5, lambda: tw.lbl_sr.text().startswith("8×8: no contact")), tw.lbl_sr.text())
        self.assertGreaterEqual(tw.sr.n_rezero, 1)                           # 뗀 뒤 공중에서 기준선을 다시 잡음

        w.ed_log_root.setText(str(pathlib.Path(self.tmp.name) / "runs_sr"))
        w.toggle_logging()
        self.assertTrue(pump(5, lambda: w.logging_on))
        pump(0.5)
        w.toggle_logging()
        self.assertTrue(pump(15, lambda: not w.logging_on))
        d = sorted((pathlib.Path(self.tmp.name) / "runs_sr").iterdir())[-1]
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))["tactile_models"]["super_resolution"]
        self.assertEqual(meta["file"], str(SR_PT.resolve()))
        self.assertEqual(meta["sha256"], tm.file_sha256(SR_PT))
        self.assertEqual((meta["arch"], meta["params"]), ("espcn", 595076))
        self.assertIn("baseline follows drift", meta["track_air"])

        tw.chk_sr_drift.setChecked(False)                                     # 끄면 영점 그대로
        self.assertFalse(tw.sr.track_air)
        self.assertFalse(self.settings.value("taxel_win/sr_follow_drift", True, type=bool))
        other = SensorWindow(w, self.settings, self.rig, False)              # 다음에 켤 때 다시 읽기 (설정도)
        self.assertEqual(other.sr.sha256, tm.file_sha256(SR_PT))
        self.assertFalse(other.sr.track_air)
        self.assertTrue(other._seg_view[4].isChecked())
        other.deleteLater()
        tw.chk_sr_drift.setChecked(True)
        tw.unload_model("sr")
        self.assertEqual(tw.view_grp.checkedId(), 0)
        self.assertFalse(tw._seg_view[4].isEnabled())
        self.assertFalse(tw.sr_row.isVisible())
        self.assertIsNone(self.settings.value("taxel_win/sr_model", None))

    def test_orientation_maps_the_pressed_cell_to_taxel_1(self):
        w, tw = self.win, self.win.taxel_win
        pump(1.0)
        self.assertIn("GW_Tactile", tw.lbl_status.text())
        self.assertIn("bus 2 (4 of 4 chips)", tw.lbl_status.text())
        self.assertTrue(tw.cmb_orient.isEnabled())
        self.assertEqual(w.chip_cap.text(), "Cap · live")
        self.assertEqual(self._press_t1(), 13)                  # 90° 돌려 붙인 센서: 모니터 r3c0 = 그대로면 탁셀 13
        tw.cmb_orient.setCurrentIndex(1)
        tw._set_orient(1)                                       # 시계 방향 90°
        self.assertTrue(pump(3, lambda: (w.rig.extra.get("cap") or {}).get("rot") == 1))
        self.assertTrue(pump(3, lambda: tw.lbl_zero.text() == "zero set"))
        self.assertEqual(self._press_t1(), 1)
        self.assertEqual(int(self.settings.value("taxel_win/orientation")), 1)

    def test_logging_locks_the_layout_and_saves_raw(self):
        w, tw = self.win, self.win.taxel_win
        w.ed_log_root.setText(str(pathlib.Path(self.tmp.name) / "runs"))
        w.toggle_logging()
        self.assertTrue(pump(5, lambda: w.logging_on))
        self.assertTrue(pump(2, lambda: not tw.cmb_orient.isEnabled()))
        self.assertTrue(pump(3, lambda: w.rig.log.get("rows", {}).get("cap", 0) > 100))
        w.toggle_logging()
        self.assertTrue(pump(15, lambda: not w.logging_on))
        self.assertTrue(pump(3, lambda: tw.cmb_orient.isEnabled()))
        d = sorted((pathlib.Path(self.tmp.name) / "runs").iterdir())[-1]
        self.assertTrue(pump(15, lambda: (d / "sync.csv").exists()))
        import pandas as pd
        cap = pd.read_csv(d / "cap.csv")
        self.assertEqual(list(cap.columns)[-2:], ["scan_us", "t_rx"])
        self.assertTrue((cap["c00"] > 300000).all())            # raw 정수
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["cap"]["source"], "GW_Tactile")
        self.assertEqual(len(meta["cap"]["taxel_cells"]), 16)



@unittest.skipIf(QApplication is None, "PySide6 없음")
@unittest.skipUnless(SR_PT.exists(), "tactile_sr 파일 없음")
class TaxelWindowSRReplayTests(unittest.TestCase):
    """tactile_sr 예제 로그(실제 센서 raw, 십자 압자)의 첫 누름을 Taxels 창에 30 Hz 묶음으로 흘려 넣는다: 창의 8×8은
    같은 프레임을 SuperRes에 바로 넣은 것과 같고, 90° 돌려 붙였다고 하면 화면의 8×8도 시계 방향 90° 돈다."""

    class FakeRig:
        def __init__(self):
            import collections
            self.t_now, self.log, self.cap, self.meta = 0.0, {}, collections.deque(maxlen=2400), {}

        def call(self, name, *a, cb=None, **k):
            if name == "update_meta":
                self.meta.update(k)

    @classmethod
    def setUpClass(cls):
        import importlib.util
        app()
        spec = importlib.util.spec_from_file_location("make_sr_reference", ROOT / "tools" / "make_sr_reference.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t, raw = mod.load_log(REF_MODELS / "sr" / "examples" / "example_tactile_S3_cross.csv")
        keep = t - t[0] < 11.0                                   # 첫 누름 (5.5 – 9.7 s)
        cls.t, cls.raw = t[keep] - t[0], raw[keep]

    def replay(self, rot):
        from core import tactile_models as tm
        from drivers.gw_tactile import ADDRS, taxel_cells
        from gui.sensor_window import SensorWindow
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = QSettings(str(pathlib.Path(tmp.name) / "s.ini"), QSettings.IniFormat)
        rig = self.FakeRig()
        tw = SensorWindow(None, settings, rig, False)
        self.addCleanup(tw.deleteLater)
        self.assertIsNone(tw.load_model(SR_PT, "sr"))
        tw._seg_view[4].click()
        cells = taxel_cells(rot, False)
        X = self.raw[:, [r * 4 + c for (r, c, _, _) in cells]]           # 탁셀 순서로 온다
        status = {"source": "GW_Tactile", "connected": True, "bus": 2, "chips": {2: list(ADDRS)}, "rot": rot,
                  "mirror": False, "fps": 125.0, "cells": [list(c) for c in cells]}
        alone, i, shown, worst = tm.load_sr(SR_PT), 0, [], 0.0
        for tick in np.arange(0, self.t[-1], 1 / 30):
            j0 = i
            while i < len(self.t) and self.t[i] <= tick:
                rig.cap.append((float(self.t[i]), list(X[i])))
                i += 1
            rig.t_now = float(tick)
            started = tw.sr.base is not None and tw._sr_t is not None
            tw.refresh(rig.cap, status, None)
            if alone.base is None and tw.sr.base is not None:
                alone.set_baseline(tw._zero_frames[:, tw._order])          # 창의 영점 = 같은 8프레임
            if started and i > j0:
                last = [r for r in alone.push_many(self.raw[j0:i], self.t[j0:i]) if r is not None][-1]
                worst = max(worst, float(np.abs(last["depth"] - tw.sr_result["depth"]).max()))
                shown.append(np.array(tw.grid.sub["vals"]).reshape(8, 8))
        return tw, rig, worst, shown

    def test_window_matches_the_model_and_turns_with_orientation(self):
        tw0, rig, worst, shown0 = self.replay(0)
        self.assertEqual(worst, 0.0)
        self.assertGreater(len(shown0), 250)
        deep = max(shown0, key=lambda a: np.nanmax(a))
        self.assertGreater(np.nanmax(deep), 600.0)                           # 첫 누름 가장 깊은 칸 약 0.76 mm
        self.assertEqual(rig.meta["tactile_models"]["super_resolution"]["arch"], "espcn")
        _, _, worst1, shown1 = self.replay(1)
        self.assertEqual(worst1, 0.0)
        n = min(len(shown0), len(shown1))
        diff = max(float(np.nanmax(np.abs(np.rot90(a, -1) - b))) for a, b in zip(shown0[:n], shown1[:n]))
        self.assertEqual(diff, 0.0)


if __name__ == "__main__":
    unittest.main()
