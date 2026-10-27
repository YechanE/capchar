"""CapChar 메인 창 (계획서 §10).

머리 막대: 앱 이름 · 모드(가짜/실제) · 장치 상태 칩 · 실행 상태 · STOP (늘 보임)
왼쪽: 실시간 값 + 탭(Move · Teach · Points · Safety)   가운데: 경로 · 프로토콜   오른쪽: 신호 그래프 · 실행 · 이벤트

장치(RFT 수신 · 안전 감시 · 실행 스레드 · 로거)는 별도 프로세스에서 돈다 (core/rig_process.py).
이 창은 RigProxy로 명령을 보내고, 30 Hz 타이머에서 poll()로 알림·그래프 데이터를 받는다.
그래서 창이 멈추거나 닫혀도 장치 쪽 안전 감시는 그대로 동작한다. 이 창에는 다른 스레드가 없다.
화면 글은 영어, 색과 모양은 gui/theme.py.
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.experiment import ABORTED, DONE, ERROR, ESTOP, IDLE, PAUSED, RUNNING, TEACHING, Protocol
from core.frames import ROW_DIRS, tool_angles
from core.path_planner import (PathSpec, base_to_grid, load_path_csv, order_preset, parse_order,
                               save_path_csv)
from gui import theme
from gui.path_editor import PathEditor
from gui.robot_panel import RobotPanel
from gui.theme import C

STATE_TEXT = {IDLE: "Idle", TEACHING: "Teaching", RUNNING: "Running", PAUSED: "Paused", ESTOP: "E-STOP",
              DONE: "Done", ABORTED: "Aborted", ERROR: "Error"}
STATE_CHIP = {IDLE: "idle", TEACHING: "info", RUNNING: "info", PAUSED: "warn", ESTOP: "bad",
              DONE: "ok", ABORTED: "warn", ERROR: "bad"}
EVENT_SKIP = {"BIAS", "DESCEND", "PRESS", "RETRACT", "IDLE", "DRY"}   # 이벤트 창에 너무 자주 나오는 단계
EVENT_COLOR = {"TRIP": C["danger"], "ESTOP": C["danger"], "ERROR": C["danger"], "WARN": C["warn"],
               "RUN_DONE": C["ok"], "DRY_RUN_DONE": C["ok"], "TEACH_DONE": C["ok"], "RECOVERED": C["ok"],
               "TAXEL_DONE": C["text2"]}
PRESETS = [("raster", "Raster"), ("snake", "Serpentine"), ("random", "Random")]


class MainWindow(QMainWindow):
    def __init__(self, rig, pitch_mm: float = 6.0, n: int = 4, protocol: Optional[Protocol] = None,
                 dry_run_offset: float = 0.005, jog_speed: float = 0.005, draw_spacing_mm: float = 1.0,
                 settings: Optional[QSettings] = None):
        """rig: core.rig_process.RigProxy (start()까지 끝난 것).
        settings: 저장 폴더·이름을 기억할 곳 (기본: 사용자별 QSettings "CapChar"). 시험은 임시 ini를 넘긴다."""
        super().__init__()
        self.settings = settings if settings is not None else QSettings("CapChar", "CapChar")
        theme.apply(QApplication.instance())
        self.rig = rig
        self.pitch, self.n = float(pitch_mm), int(n)
        self.dry_offset, self.jog_speed = dry_run_offset, jog_speed
        self.mock = bool(rig.info.get("mock"))
        self.limits = dict(rig.info["limits"])
        self.f_stop = float(self.limits["f_stop"])
        self.points = []                                # 저장한 위치 (장치 프로세스가 돌려준 dict)
        self.f_contact = float(rig.info["f_contact"])
        self.teach_points = None                        # 자동 프로빙으로 잰 P1, P2, P3
        self.T = None
        self.approx = [None, None, None]                # 조그로 맞춘 대략 자세
        self.spec: Optional[PathSpec] = None
        self.wps = None                                 # 마지막으로 실행에 넘긴 웨이포인트
        self.reps = 1
        self.busy = ""                                  # 장치 프로세스에 넘긴 작업 이름
        self.can_resume = False
        self.run_t0 = None
        self.n_plan = 0
        self.c0 = None
        self._chan = 0
        self.dead = False
        self.tracing = False
        self.setWindowTitle("CapChar — " + ("Simulation" if self.mock else "Hardware"))
        rig.on_message = self._on_message

        root = QWidget()
        root.setObjectName("root")
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.setMenuWidget(self._build_header())         # 창 맨 위, 오른쪽 패널 위까지 이어짐
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        # 열마다 스크롤 영역: 창이 작으면 잘리지 않고 스크롤 막대가 생긴다 (기본 폭은 _fit_columns가 내용에 맞춤)
        self._pr0 = protocol or Protocol()
        self._cols = [self._build_left(), self._build_middle(self._pr0, draw_spacing_mm), self._build_right()]
        self._apply_search_mode()                        # Teach 탭의 접촉 탐색 켬/끔을 Protocol 카드에도 보인다
        for col in self._cols:
            sc = self._scroll(col)
            sc.setMinimumWidth(200)
            split.addWidget(sc)
        split.setStretchFactor(0, 25)
        split.setStretchFactor(1, 40)
        split.setStretchFactor(2, 35)
        self.split = split
        self._fitted = False
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(12, 12, 12, 8)
        bl.setSpacing(12)
        bl.addWidget(self._build_logbar())
        bl.addWidget(split, 1)
        v.addWidget(body, 1)
        self.setCentralWidget(root)
        self.robot_panel = RobotPanel(rig.info, self.mock, on_scan=self.scan_boundary)
        dock = QDockWidget("Robot && limits", self)
        dock.setObjectName("robotDock")
        dock.setWidget(self.robot_panel)
        # 왼쪽 · 오른쪽으로 옮길 수만 있다. 떼어 내면 OpenGL 문맥이 바뀌어 pyqtgraph 3D 셰이더가 깨진다 (실측)
        dock.setFeatures(QDockWidget.DockWidgetMovable)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setMinimumWidth(320)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.dock_robot = dock
        self._n_tick = 0

        self.lbl_dir = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_dir)
        self.statusBar().setSizeGripEnabled(False)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.stop_now, context=Qt.ApplicationShortcut)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(33)
        self.set_spec(PathSpec.from_order(order_preset("snake", self.n), source="snake"))
        self._seg_preset[1].setChecked(True)
        self._on_state(rig.state)
        self._show_log(rig.log or {})

    # ── 머리 막대 ────────────────────────────────────────────────
    def _build_header(self) -> QWidget:
        f = QFrame()
        f.setObjectName("header")
        h = QHBoxLayout(f)
        h.setContentsMargins(16, 6, 12, 6)
        h.setSpacing(10)
        name = QVBoxLayout()
        name.setSpacing(0)
        name.addWidget(theme.label("CapChar", "appName"))
        name.addWidget(theme.elided("Capacitive tactile sensor characterization · UR5e + RFT", "appSub"))
        h.addLayout(name, 1)
        h.addSpacing(6)
        h.addWidget(theme.chip("SIMULATION" if self.mock else "HARDWARE", "sim" if self.mock else "hw"),
                    0, Qt.AlignVCenter)
        self.chip_robot = theme.chip("Robot")
        self.chip_rft = theme.chip("Load cell")
        self.chip_cap = theme.chip("Cap")
        self.chip_frame = theme.chip("Frame")
        self.chip_rec = theme.chip("")
        self.chip_rec.hide()
        self.chip_log = theme.chip("Logging · off")
        for c in (self.chip_rec, self.chip_log, self.chip_robot, self.chip_rft, self.chip_cap, self.chip_frame):
            h.addWidget(c, 0, Qt.AlignVCenter)
        h.addSpacing(10)
        self.lbl_state = QLabel("Idle")
        self.lbl_state.setObjectName("stateBadge")
        self.lbl_state.setProperty("chip", "idle")
        self.lbl_state.setMinimumWidth(96)
        self.lbl_state.setAlignment(Qt.AlignCenter)
        h.addWidget(self.lbl_state, 0, Qt.AlignVCenter)
        h.addSpacing(6)
        self.btn_stop = theme.button("STOP", "danger", "Emergency stop (Space). Stops the robot immediately.")
        self.btn_stop.setObjectName("stop")
        self.btn_stop.setMinimumHeight(36)
        self.btn_stop.clicked.connect(self.stop_now)
        h.addWidget(self.btn_stop)
        hint = theme.label("Space", "hint")
        h.addWidget(hint)
        return f

    # ── CSV 기록 막대 ─────────────────────────────────────────────
    def _build_logbar(self) -> QWidget:
        f = QFrame()
        f.setObjectName("card")
        h = QHBoxLayout(f)
        h.setContentsMargins(12, 6, 10, 6)
        h.setSpacing(8)
        t = theme.label("CSV LOGGING", "cardTitle")
        h.addWidget(t)
        self.lbl_log_dot = QLabel("●")
        self.lbl_log_dot.setStyleSheet(f"color: {C['faint']}; font-size: 13pt;")
        h.addWidget(self.lbl_log_dot)
        self.lbl_log_state = theme.label("Not logging", "section")
        self.lbl_log_state.setMinimumWidth(92)
        h.addWidget(self.lbl_log_state)
        h.addSpacing(4)
        h.addWidget(theme.label("Save to", "kvKey"))
        default_root = self.rig.log.get("root") if self.rig.log else ""
        self.ed_log_root = QLineEdit(str(self.settings.value("log_root", default_root) or default_root))
        self.ed_log_root.setToolTip("Each Start creates a new folder <date_time>_<name> inside this folder")
        self.ed_log_root.setMinimumWidth(120)
        h.addWidget(self.ed_log_root, 3)
        self.btn_log_browse = theme.button("Browse…")
        self.btn_log_browse.clicked.connect(self.browse_log_root)
        h.addWidget(self.btn_log_browse)
        h.addWidget(theme.label("Name", "kvKey"))
        default_name = self.rig.log.get("name") if self.rig.log else ""
        self.ed_log_name = QLineEdit(str(self.settings.value("log_name", default_name) or default_name))
        self.ed_log_name.setPlaceholderText("session name")
        self.ed_log_name.setMinimumWidth(120)
        self.ed_log_name.setMaximumWidth(170)
        h.addWidget(self.ed_log_name, 1)
        self.btn_log = theme.button("●  Start logging", "primary")
        self.btn_log.setMinimumWidth(130)
        self.btn_log.clicked.connect(self.toggle_logging)
        h.addWidget(self.btn_log)
        self.lbl_log_stats = theme.elided("", "hint")
        h.addWidget(self.lbl_log_stats, 2)
        self.btn_log_open = theme.button("Open folder", "ghost", "Open the current (or last) logging folder")
        self.btn_log_open.clicked.connect(self.open_log_folder)
        h.addWidget(self.btn_log_open)
        return f

    # ── 왼쪽 ────────────────────────────────────────────────────
    def _build_left(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        c, v = theme.card("Live")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.lbl_force = theme.label("+0.000", "metric")
        row.addWidget(self.lbl_force)
        row.addWidget(theme.label("N", "metricUnit"), 0, Qt.AlignBottom)
        row.addStretch(1)
        self.lbl_rft = theme.label("press force", "hint")
        row.addWidget(self.lbl_rft, 0, Qt.AlignBottom)
        v.addLayout(row)
        self.bar_force = QProgressBar()
        self.bar_force.setRange(0, 100)
        self.bar_force.setTextVisible(False)
        v.addWidget(self.bar_force)
        self.lbl_bar = theme.label("", "hint")
        v.addWidget(self.lbl_bar)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        for j, axis in enumerate(("x", "y", "z")):
            g.addWidget(theme.label(axis, "kvKey"), 0, j + 1, Qt.AlignRight)
        self.lbl_tcp = [theme.label("–", "kvVal") for _ in range(3)]
        self.lbl_sen = [theme.label("–", "kvVal") for _ in range(3)]
        g.addWidget(theme.label("Base TCP  mm", "kvKey"), 1, 0)
        g.addWidget(theme.label("Sensor  mm", "kvKey"), 2, 0)
        for j in range(3):
            for lab in (self.lbl_tcp[j], self.lbl_sen[j]):
                lab.setAlignment(Qt.AlignRight)
            g.addWidget(self.lbl_tcp[j], 1, j + 1)
            g.addWidget(self.lbl_sen[j], 2, j + 1)
        g.setColumnStretch(0, 1)
        v.addLayout(g)
        lay.addWidget(c)

        tabs = QTabWidget()
        tabs.addTab(self._scroll(self._tab_move()), "Move")
        tabs.addTab(self._scroll(self._tab_teach()), "Teach")
        tabs.addTab(self._scroll(self._tab_record()), "Points")
        tabs.addTab(self._scroll(self._tab_safety()), "Safety")
        self.left_tabs = tabs
        lay.addWidget(tabs, 1)
        return w

    @staticmethod
    def _scroll(inner: QWidget) -> QScrollArea:
        return theme.FitScroll(inner)                     # 칸에 맞추고, 최소 크기보다 좁아질 때만 스크롤

    @staticmethod
    def _page() -> tuple:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 4, 4)
        lay.setSpacing(12)
        return w, lay

    def _tab_move(self) -> QWidget:
        w, lay = self._page()
        c, v = theme.card("Jog")
        seg, self.jog_frame_grp, self._seg_frame = theme.segmented(["Base frame", "Sensor frame"])
        self._seg_frame[0].setChecked(True)
        self.jog_frame = _FrameSelect(self.jog_frame_grp)
        self.jog_frame_grp.idClicked.connect(lambda _: self._jog_labels())
        v.addWidget(seg)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.jog_buttons = []
        for (d, r, col) in [((0, 1, 0), 0, 1), ((-1, 0, 0), 1, 0), ((1, 0, 0), 1, 2),
                            ((0, -1, 0), 2, 1), ((0, 0, 1), 0, 4), ((0, 0, -1), 2, 4)]:
            b = theme.button("")
            b.setProperty("jog", "1")
            b.setProperty("dir", d)
            b.clicked.connect(lambda _=False, d=d: self.jog(d))
            grid.addWidget(b, r, col)
            self.jog_buttons.append(b)
        self.jog_step = QComboBox()
        self.jog_step.addItems(["0.1 mm", "1 mm", "5 mm"])
        self.jog_step.setCurrentIndex(1)
        self.jog_step.setToolTip("Step per click")
        grid.addWidget(self.jog_step, 1, 1)
        grid.setColumnMinimumWidth(3, 12)
        grid.setColumnStretch(5, 1)
        v.addLayout(grid)
        self.lbl_jog_hint = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_jog_hint)
        self._jog_labels()
        lay.addWidget(c)

        c, v = theme.card("Align tool")
        v.addWidget(theme.label("Rotates the indenter about its tip. The TCP position does not change.", "hint", wrap=True))
        self.btn_align_s = theme.button("Normal to sensor surface", "primary",
                                        "Tool Z = −surface normal, tool X = taxel row (1 → 4). "
                                        "Same orientation the measurement uses. Available after teaching.")
        self.btn_align_s.clicked.connect(lambda: self.align("surface"))
        self.btn_align_b = theme.button("Vertical to robot base",
                                        tip="Tool Z = −base Z, yaw unchanged. For the first setup before teaching.")
        self.btn_align_b.clicked.connect(lambda: self.align("base"))
        v.addWidget(self.btn_align_s)                   # 위아래로: 좁은 화면에서도 글이 잘리지 않게
        v.addWidget(self.btn_align_b)
        g = QGridLayout()
        g.setVerticalSpacing(5)
        self.lbl_tilt_v, self.lbl_tilt_s, self.lbl_yaw = (theme.label("–", "kvVal") for _ in range(3))
        self.lbl_suv = theme.label("–", "kvVal")
        rows = [("Tilt from vertical", self.lbl_tilt_v), ("Tilt from surface normal", self.lbl_tilt_s),
                ("Yaw to taxel row", self.lbl_yaw), ("Sensor u · v · h  mm", self.lbl_suv)]
        for r, (k, lab) in enumerate(rows):
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            lab.setAlignment(Qt.AlignRight)
            g.addWidget(lab, r, 1)
        v.addLayout(g)
        v.addWidget(theme.label("Refused while in contact. No rotation-angle limit: watch the cable on large turns.", "hint", wrap=True))
        lay.addWidget(c)
        lay.addStretch(1)
        return w

    def _tab_teach(self) -> QWidget:
        w, lay = self._page()
        c, v = theme.card("Teach points")
        v.addWidget(theme.label("Jog or hand-guide the indenter 2–3 mm above taxels 1, 4 and 13, record each, "
                                "then run auto-probing.", "hint", wrap=True))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.lbl_approx = []
        for i, tid in enumerate((1, self.n, self.n * (self.n - 1) + 1)):
            b = theme.button(f"Record P{i + 1}", tip=f"Store the current TCP pose as the rough position above taxel {tid}")
            b.clicked.connect(lambda _=False, i=i: self.record_approx(i))
            g.addWidget(theme.label(f"Taxel {tid}", "kvKey"), i, 0)
            g.addWidget(b, i, 1)
            lab = theme.label("not recorded", "hint")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(lab, i, 2)
            self.lbl_approx.append(lab)
        g.setColumnStretch(2, 1)
        v.addLayout(g)
        if self.mock:
            b = theme.button("Fill with simulated rough positions", "ghost")
            b.clicked.connect(self.mock_fill_approx)
            v.addWidget(b)
        self.btn_teach = theme.button("Auto-probe and build frame", "primary")
        self.btn_teach.clicked.connect(self.teach)
        v.addWidget(self.btn_teach)
        lay.addWidget(c)

        c, v = theme.card("Teach from taxel 1 only")
        v.addWidget(theme.label("Record P1 above taxel 1 only. The other taxels are placed at the design pitch "
                                "along the directions below (sensor assumed level with the robot base).", "hint", wrap=True))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.cmb_row = QComboBox()
        self.cmb_row.addItems(list(ROW_DIRS))
        self.cmb_row.setToolTip("Direction from taxel 1 to taxel 4, in the robot base frame (pendant Feature = Base, "
                                "not View). 'Tool X' uses the indenter's current X axis, flattened.")
        self.chk_flip = QCheckBox("Flip column direction (1 → 13)")
        self.chk_flip.setToolTip("Unchecked: taxel 13 lies 90° counter-clockwise from the row direction seen from above")
        g.addWidget(theme.label("Row 1 → 4 along", "kvKey"), 0, 0)
        g.addWidget(self.cmb_row, 0, 1)
        g.addWidget(self.chk_flip, 1, 0, 1, 2)
        v.addLayout(g)
        self.btn_teach_one = theme.button("Probe P1 and build frame", "primary")
        self.btn_teach_one.clicked.connect(self.teach_one)
        v.addWidget(self.btn_teach_one)
        v.addWidget(theme.label("Check the result with Preview and Dry run +5 mm before pressing.", "hint", wrap=True))
        lay.addWidget(c)

        self.chk_search = QCheckBox("On")
        self.chk_search.setToolTip("On: every taxel in a run searches for contact, then follows the force steps.\n"
                                   "Off: every taxel goes straight to the press depth below the taught surface and "
                                   "holds there (no force control).\nAuto-probing for teaching always searches.")
        self.chk_search.setChecked(self.settings.value("contact_search", self._pr0.contact_search, type=bool))
        c, v = theme.card("Contact search", self.chk_search)
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.sp_search = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=100.0, singleStep=0.5, suffix=" mm")
        self.sp_search.setSpecialValueText("No limit")
        self.sp_search.setAlignment(Qt.AlignRight)
        self.sp_search.setToolTip("How far the indenter may go down while looking for contact. 0 = until it touches. "
                                  "Measured from where the slow search starts: the recorded P1–P3 height when "
                                  "teaching, 1 mm above the taught surface in a run. Nothing touched within it → "
                                  "the job stops with 'No contact'.")
        saved = self.settings.value("search_depth_mm", None)
        start = self.rig.info.get("search_depth")
        self.sp_search.setValue(float(saved) if saved is not None else (start or 0.0) * 1e3)
        self.sp_search.editingFinished.connect(self.apply_search_depth)
        self.sp_depth = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=20.0, singleStep=0.05, suffix=" mm")
        self.sp_depth.setAlignment(Qt.AlignRight)
        self.sp_depth.setToolTip("Contact search off: how far below the taught surface every taxel is pressed. "
                                 "Must not be deeper than the indentation depth limit (Safety tab).")
        self.sp_depth.setValue(float(self.settings.value("press_depth_mm", self._pr0.press_depth * 1e3)))
        for r, (k, sp) in enumerate([("Max descent", self.sp_search), ("Press depth", self.sp_depth)]):
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.lbl_search = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_search)
        self.chk_search.toggled.connect(self._apply_search_mode)
        self.sp_depth.valueChanged.connect(self._apply_search_mode)
        lay.addWidget(c)
        if saved is not None:
            self.apply_search_depth()                    # 지난번 값을 장치 프로세스에도 넣는다

        c, v = theme.card("Sensor frame")
        g = QGridLayout()
        g.setVerticalSpacing(5)
        self.lbl_tilt, self.lbl_pitch, self.lbl_angle = (theme.label("–", "kvVal") for _ in range(3))
        for r, (k, lab) in enumerate([("Sensor tilt θ", self.lbl_tilt), ("Pitch x / y", self.lbl_pitch),
                                      ("Axis angle", self.lbl_angle)]):
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            lab.setAlignment(Qt.AlignRight)
            g.addWidget(lab, r, 1)
        v.addLayout(g)
        self.lbl_warn = theme.label("", "bad", wrap=True)
        v.addWidget(self.lbl_warn)
        lay.addWidget(c)
        lay.addStretch(1)
        return w

    def _tab_record(self) -> QWidget:
        w, lay = self._page()
        c, v = theme.card("Saved positions", theme.label("points.csv", "hint"))
        h = QHBoxLayout()
        self.ed_point = QLineEdit()
        self.ed_point.setPlaceholderText("Name (optional)")
        self.ed_point.returnPressed.connect(self.save_point)
        self.btn_save_pt = theme.button("Save current", "primary")
        self.btn_save_pt.clicked.connect(self.save_point)
        h.addWidget(self.ed_point, 1)
        h.addWidget(self.btn_save_pt)
        v.addLayout(h)
        self.tbl_pts = QTableWidget(0, 5)
        self.tbl_pts.setHorizontalHeaderLabels(["#", "Name", "x / u", "y / v", "z / h"])
        hh = self.tbl_pts.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_pts.verticalHeader().setVisible(False)
        self.tbl_pts.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_pts.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_pts.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_pts.setAlternatingRowColors(True)
        self.tbl_pts.setShowGrid(False)
        self.tbl_pts.setMinimumHeight(160)
        v.addWidget(self.tbl_pts)
        h = QHBoxLayout()
        self.btn_goto = theme.button("Move to selected", tip="Lifts 3 mm, moves above the point, then lowers onto it.")
        self.btn_goto.clicked.connect(self.goto_point)
        self.btn_pts_path = theme.button("Use as path", tip="Measure at the saved positions, in order (after teaching).")
        self.btn_pts_path.clicked.connect(self.points_to_path)
        h.addWidget(self.btn_goto, 1)
        h.addWidget(self.btn_pts_path, 1)
        v.addLayout(h)
        v.addWidget(theme.label("Base x · y · z before teaching, sensor u · v · h after (mm).", "hint", wrap=True))
        lay.addWidget(c)

        c, v = theme.card("Trajectory recording", theme.label("trace_NN.csv", "hint"))
        self.btn_trace = theme.button("●  Start recording", "rec", checkable=True)
        self.btn_trace.toggled.connect(self.toggle_trace)
        v.addWidget(self.btn_trace)
        self.lbl_trace = theme.label("Record any stretch of motion: jog, hand-guiding or a measurement.", "hint", wrap=True)
        v.addWidget(self.lbl_trace)
        lay.addWidget(c)

        c, v = theme.card("Always recorded")
        v.addWidget(theme.label(
            "robot.csv — every controller sample (500 Hz on UR5e): base pose, joints, and after teaching the "
            "sensor-frame position and tilt.\n"
            "sync.csv — written when the session closes: one row per load-cell sample (1 kHz) with the robot "
            "pose interpolated at that exact time.", "hint", wrap=True))
        lay.addWidget(c)
        lay.addStretch(1)
        return w

    def _tab_safety(self) -> QWidget:
        w, lay = self._page()
        c, v = theme.card("Load-cell limits", theme.label("stop the robot when exceeded", "hint"))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        g.setHorizontalSpacing(10)
        self.lim_spins = {}
        for r, (key, label, scale, suffix, lo, hi, dec) in enumerate([
                ("f_stop", "Press force", 1, " N", 0.1, 100, 2),
                ("warn_frac", "Warn at", 100, " % of stop", 10, 99, 0),
                ("f_lat", "Lateral force", 1, " N", 0.1, 100, 2),
                ("t_max", "Torque |Tx|, |Ty|", 1, " N·m", 0.01, 10, 3),
                ("dfdt_max", "Force rise rate", 1, " N/s", 1, 10000, 0),
                ("d_max", "Indentation depth", 1e3, " mm", 0.05, 20, 2)]):
            sp = QDoubleSpinBox(decimals=dec, minimum=lo, maximum=hi, suffix=suffix)
            sp.setValue(self.limits[key] * scale)
            sp.setProperty("scale", scale)
            sp.setAlignment(Qt.AlignRight)
            g.addWidget(theme.label(label, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
            self.lim_spins[key] = sp
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.btn_limits = theme.button("Apply limits", "primary")
        self.btn_limits.clicked.connect(self.apply_limits)
        v.addWidget(self.btn_limits)
        self.chk_idle = QCheckBox("Also watch while idle")
        self.chk_idle.setToolTip("Stops the robot on force, lateral force, torque, rise rate or overload even when this "
                                 "program is not moving it — e.g. hand-guiding or pendant jogging.")
        self.chk_idle.setChecked(bool(self.rig.info.get("watch_idle", True)))
        self.chk_idle.toggled.connect(lambda on: self.rig.call("set_watch_idle", on=on))
        v.addWidget(self.chk_idle)
        v.addWidget(theme.label(
            "Checked on every load-cell sample (1 kHz) in the device process, so it keeps working if this window "
            "freezes. A warning only notifies. Data-gap and depth limits apply only while this program moves the "
            "robot.", "hint", wrap=True))
        lay.addWidget(c)

        if self.mock:
            c, v = theme.card("Simulation tests")
            b = theme.button("Inject collision  +5 N")
            b.clicked.connect(lambda: self.rig.call("mock_collision", force=5.0))
            v.addWidget(b)
            b = theme.button("Slow press to 85 % (warn only)")
            b.clicked.connect(lambda: self.rig.call("mock_press", force=0.85 * self.f_stop, ramp_s=2.0))
            v.addWidget(b)
            b = theme.button("Clear injected force", "ghost")
            b.clicked.connect(lambda: self.rig.call("mock_clear_force"))
            v.addWidget(b)
            self.btn_wall = theme.button("Make column 4 unreachable", checkable=True)
            self.btn_wall.toggled.connect(lambda on: self.rig.call("mock_wall", on=on))
            v.addWidget(self.btn_wall)
            lay.addWidget(c)
        lay.addStretch(1)
        return w

    # ── 가운데 ──────────────────────────────────────────────────
    def _build_middle(self, pr: Protocol, spacing: float) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.lbl_path = theme.chip("", "info")
        c, v = theme.card("Path", self.lbl_path)
        h = QHBoxLayout()
        seg, self.preset_grp, self._seg_preset = theme.segmented([t for _, t in PRESETS])
        for i, (key, _) in enumerate(PRESETS):
            self._seg_preset[i].clicked.connect(lambda _=False, k=key: self.preset(k))
        h.addWidget(seg)
        h.addStretch(1)
        seg2, self.mode_group, (self.btn_click, self.btn_draw) = theme.segmented(["Click", "Draw"])
        self.btn_click.setToolTip("Click taxels in the order to measure")
        self.btn_draw.setToolTip("Drag to draw a path; it is resampled at the spacing below")
        self.btn_click.clicked.connect(lambda: self.set_mode("click"))
        self.btn_draw.clicked.connect(lambda: self.set_mode("draw"))
        h.addWidget(seg2)
        v.addLayout(h)
        h = QHBoxLayout()
        self.ed_order = QLineEdit()
        self.ed_order.setPlaceholderText("Order, e.g. 1-4, 8-5, 9-12, 16-13")
        self.ed_order.returnPressed.connect(self.apply_text)
        b = theme.button("Apply")
        b.clicked.connect(self.apply_text)
        h.addWidget(self.ed_order, 1)
        h.addWidget(b)
        v.addLayout(h)

        self.editor = PathEditor(self.pitch, self.n)
        self.editor.taxelClicked.connect(self.click_taxel)
        self.editor.strokeFinished.connect(self.stroke)
        self.editor.previewStep.connect(self._on_preview_step)
        v.addWidget(self.editor, 1)
        dot = lambda col, txt: f'<span style="color:{col}; font-size:11pt;">●</span>&nbsp;{txt}'
        legend = QLabel("&nbsp;&nbsp;&nbsp;".join([dot(C["accent"], "planned"), dot(C["warn_fill"], "current"),
                                                    dot(C["ok"], "done"), dot(C["danger"], "unreachable"),
                                                    "⊕&nbsp;indenter (red = in contact)"]))
        legend.setObjectName("hint")
        legend.setAlignment(Qt.AlignCenter)
        legend.setWordWrap(True)
        v.addSpacing(4)
        v.addWidget(legend)

        h = QHBoxLayout()
        h.addWidget(theme.label("Draw spacing", "kvKey"))
        self.sp_spacing = QDoubleSpinBox(decimals=2, minimum=0.2, maximum=20.0, singleStep=0.5, suffix=" mm")
        self.sp_spacing.setValue(spacing)
        h.addWidget(self.sp_spacing)
        h.addStretch(1)
        for txt, tip, fn in [("Clear", "Clear the path", self.clear_path),
                             ("Import…", "Import a path CSV (taxel, or u_mm,v_mm columns)", self.load_csv),
                             ("Export…", "Export the path as CSV", self.save_csv)]:
            b = theme.button(txt, "ghost", tip)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            h.addWidget(b)
        v.addLayout(h)
        h = QHBoxLayout()
        self.btn_preview = theme.button("▶  Preview", tip="Play the path order on the grid without moving the robot")
        self.btn_preview.clicked.connect(self.toggle_preview)
        self.btn_check = theme.button("Check reachability", tip="Ask the robot whether every waypoint is inside its "
                                                                "safety limits. Unreachable points turn red.")
        self.btn_check.clicked.connect(self.check_reach)
        h.addWidget(self.btn_preview, 1)
        h.addWidget(self.btn_check, 1)
        v.addLayout(h)
        lay.addWidget(c, 1)

        self.chip_press = theme.chip()                   # 접촉 탐색 켬 · 끔 (높이를 늘리지 않게 머리 줄에)
        self.chip_press.setProperty("compact", True)    # 제목 줄 높이를 넘지 않게 (가운데 열이 꼭 맞음)
        c, v = theme.card("Protocol", self.chip_press)
        top = QHBoxLayout()
        top.setSpacing(12)
        left = QVBoxLayout()
        self.tbl = QTableWidget(0, 1)
        self.tbl.setHorizontalHeaderLabels(["Force steps  N"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.verticalHeader().setDefaultSectionSize(26)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setShowGrid(False)
        self.tbl.setMaximumHeight(130)
        self.tbl.setMinimumWidth(150)
        for fval in pr.force_steps:
            self._add_step(fval)
        left.addWidget(self.tbl)
        hb = QHBoxLayout()
        self._step_btns = []
        for txt, fn in [("+ Step", lambda: self._add_step(1.0)), ("− Remove", self._del_step)]:
            b = theme.button(txt, "ghost")
            b.clicked.connect(fn)
            hb.addWidget(b)
            self._step_btns.append(b)
        left.addLayout(hb)
        top.addLayout(left, 1)
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.sp_hold = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=60.0, suffix=" s")
        self.sp_hold.setValue(pr.hold_s)
        self.sp_ramp = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20.0, suffix=" N/s")
        self.sp_ramp.setValue(pr.ramp_Nps)
        self.sp_release = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=10.0, suffix=" s")
        self.sp_release.setValue(pr.release_hold_s)
        self.sp_repeat = QSpinBox(minimum=1, maximum=100)
        self.sp_repeat.setValue(pr.repeats)
        self.sp_repeat.setSuffix(" ×")
        for r, (k, sp) in enumerate([("Hold per step", self.sp_hold), ("Ramp", self.sp_ramp),
                                     ("Hold after release", self.sp_release), ("Repeats", self.sp_repeat)]):
            sp.setAlignment(Qt.AlignRight)
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
        g.setRowStretch(4, 1)
        top.addLayout(g, 1)
        v.addLayout(top)
        self.tbl.setToolTip("Target forces in order. Add a step down (e.g. 0.5, 1, 2, 1, 0.5) to measure hysteresis.")
        lay.addWidget(c)
        return w

    # ── 오른쪽 ──────────────────────────────────────────────────
    def _build_right(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        pg.setConfigOptions(antialias=True)
        self.cb_chan = QComboBox()
        self.cb_chan.addItem("Cap: follow current taxel")
        self.cb_chan.addItems([f"Cap: channel {i}" for i in range(1, self.n * self.n + 1)])
        c, v = theme.card("Signals · last 10 s", self.cb_chan)
        self.plot_f = pg.PlotWidget()
        theme.plot_style(self.plot_f, "press force", "N")
        self.curve_f = self.plot_f.plot(pen=pg.mkPen(C["series_force"], width=2))
        self.line_stop = pg.InfiniteLine(angle=0, pen=pg.mkPen(C["danger"], width=1.2, style=Qt.DashLine),
                                         label="stop", labelOpts={"position": 0.04, "color": C["danger"],
                                                                  "anchors": [(0, 0), (0, 0)]})   # 선 아래 (위는 그래프 끝이라 잘림)
        self.line_warn = pg.InfiniteLine(angle=0, pen=pg.mkPen(C["warn_fill"], width=1, style=Qt.DotLine),
                                         label="warn", labelOpts={"position": 0.96, "color": C["warn"],
                                                                  "anchors": [(1, 0), (1, 0)]})   # stop과 겹치지 않게 오른쪽 끝
        self.plot_f.addItem(self.line_stop)
        self.plot_f.addItem(self.line_warn)
        self.plot_c = pg.PlotWidget()
        theme.plot_style(self.plot_c, "ΔC/C₀", "%")
        self.plot_c.setXLink(self.plot_f)
        self.curve_c = self.plot_c.plot(pen=pg.mkPen(C["series_cap"], width=2), symbol="o", symbolSize=5,
                                        symbolBrush=C["series_cap"], symbolPen=pg.mkPen(C["card"], width=1))
        self.lbl_cap = theme.label("", "hint")
        v.addWidget(self.plot_f, 3)
        v.addWidget(self.lbl_cap)
        v.addWidget(self.plot_c, 2)
        lay.addWidget(c, 3)                               # 남는 높이는 그래프에 3, 이벤트 기록에 1

        c, v = theme.card("Run")
        self.lbl_prog = QLabel("Ready")
        self.lbl_prog.setStyleSheet("font-size: 10.5pt; font-weight: 600;")
        self.lbl_prog.setWordWrap(True)
        v.addWidget(self.lbl_prog)
        self.bar_run = QProgressBar()
        self.bar_run.setRange(0, 100)
        self.bar_run.setTextVisible(False)
        v.addWidget(self.bar_run)
        h = QHBoxLayout()
        h.setSpacing(6)
        self.btn_start = theme.button("▶  Start", "primary")
        self.btn_start.setMinimumHeight(34)
        self.btn_start.clicked.connect(lambda: self.start_run(resume=False))
        self.btn_dry = theme.button(f"Dry run  +{self.dry_offset * 1e3:.0f} mm",
                                    tip="Visit every waypoint in the air, without touching the sensor")
        self.btn_dry.clicked.connect(self.dry_run)
        self.btn_pause = theme.button("Pause", checkable=True, tip="Finish the current taxel, then wait")
        self.btn_pause.toggled.connect(self.toggle_pause)
        self.btn_abort = theme.button("Abort", tip="Finish the current taxel, then end the run")
        self.btn_abort.clicked.connect(lambda: self.rig.call("abort"))
        h.addWidget(self.btn_start, 2)
        h.addWidget(self.btn_dry, 2)
        h.addWidget(self.btn_pause, 1)
        h.addWidget(self.btn_abort, 1)
        v.addLayout(h)
        h = QHBoxLayout()
        h.setSpacing(6)
        self.btn_recover = theme.button("Recover", tip="After an E-STOP: release the protective stop and back off 2 mm")
        self.btn_recover.clicked.connect(self.recover)
        self.btn_resume = theme.button("Resume run", tip="Continue the stopped run from the interrupted taxel")
        self.btn_resume.clicked.connect(lambda: self.start_run(resume=True))
        h.addWidget(self.btn_recover, 1)
        h.addWidget(self.btn_resume, 1)
        v.addLayout(h)
        lay.addWidget(c)

        c, v = theme.card("Event log")
        self.list_ev = QListWidget()
        self.list_ev.setObjectName("log")
        self.list_ev.setMinimumHeight(90)
        self.list_ev.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)   # 선호 높이로 그래프 자리를 뺏지 않게
        self.list_ev.setUniformItemSizes(True)
        v.addWidget(self.list_ev, 1)
        lay.addWidget(c, 1)
        return w

    # ── 경로 ────────────────────────────────────────────────────
    def set_spec(self, spec: Optional[PathSpec]):
        self.spec = spec
        self.editor.set_spec(spec)
        if spec is None or not len(spec):
            theme.set_chip(self.lbl_path, "no path", "idle")
        elif spec.kind == "order":
            theme.set_chip(self.lbl_path, f"{len(spec)} taxels · {spec.source}", "info")
        else:
            seg = np.linalg.norm(np.diff(spec.uv_mm, axis=0), axis=1).sum() if len(spec) > 1 else 0.0
            theme.set_chip(self.lbl_path, f"{len(spec)} points · {spec.source} · {seg:.1f} mm", "info")
        self._update_buttons()

    def preset(self, key: str):
        self.set_mode("click", uncheck=True)
        self.set_spec(PathSpec.from_order(order_preset(key, self.n, seed=int(time.time())), source=key))
        self._seg_preset[[k for k, _ in PRESETS].index(key)].setChecked(True)

    def _clear_preset(self):
        self.preset_grp.setExclusive(False)
        for b in self._seg_preset:
            b.setChecked(False)
        self.preset_grp.setExclusive(True)

    def set_mode(self, mode: str, uncheck: bool = False):
        if uncheck:
            self.mode_group.setExclusive(False)
            self.btn_click.setChecked(False)
            self.btn_draw.setChecked(False)
            self.mode_group.setExclusive(True)
        else:
            self._clear_preset()
            (self.btn_click if mode == "click" else self.btn_draw).setChecked(True)
        self.editor.set_mode(mode)
        if mode == "click" and not uncheck and (self.spec is None or self.spec.source != "click"):
            self.set_spec(PathSpec.from_order([], source="click"))

    def click_taxel(self, tid: int):
        prev = self.spec.order if self.spec is not None and self.spec.source == "click" else []
        self.set_spec(PathSpec.from_order(prev + [tid], source="click"))

    def stroke(self, pts):
        self.set_spec(PathSpec.from_stroke(pts, self.sp_spacing.value()))

    def apply_text(self):
        try:
            spec = PathSpec.from_order(parse_order(self.ed_order.text(), self.n), source="typed")
        except ValueError as e:
            QMessageBox.warning(self, "Path order", str(e))
            return
        self.set_mode("click", uncheck=True)
        self._clear_preset()
        self.set_spec(spec)

    def clear_path(self):
        self.set_spec(PathSpec.from_order([], source="click") if self.btn_click.isChecked() else None)

    def load_csv(self, path: Optional[str] = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import path CSV", "", "CSV (*.csv)")
            if not path:
                return
        try:
            spec = load_path_csv(path, self.n)
        except Exception as e:
            QMessageBox.warning(self, "Import path CSV", str(e))
            return
        self.set_mode("click", uncheck=True)
        self._clear_preset()
        self.set_spec(spec)

    def save_csv(self, path: Optional[str] = None):
        if not self.spec or not len(self.spec):
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export path CSV", "path.csv", "CSV (*.csv)")
            if not path:
                return
        save_path_csv(self.spec, path, self.pitch, self.n)

    def toggle_preview(self):
        if self.editor.previewing:
            self.editor.stop_preview()
        else:
            self.editor.start_preview()
            self.btn_preview.setText("■  Stop preview")

    def _on_preview_step(self, i: int):
        if i < 0:
            self.btn_preview.setText("▶  Preview")
            self.lbl_prog.setText("Ready")
            self.bar_run.setValue(0)
        else:
            self.lbl_prog.setText(f"Preview  {i + 1} / {len(self.spec)}  ·  {self._wp_name(self.spec.labels()[i])}")
            self.bar_run.setValue(int(100 * (i + 1) / len(self.spec)))

    @staticmethod
    def _wp_name(wp_id) -> str:
        return f"taxel {wp_id}" if isinstance(wp_id, int) else str(wp_id)

    def waypoints(self):
        return self.spec.waypoints(*self.teach_points, self.pitch, self.n)

    # ── 프로토콜 ────────────────────────────────────────────────
    def _add_step(self, fval: float):
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        it = QTableWidgetItem(f"{fval:g}")
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.tbl.setItem(r, 0, it)

    def _del_step(self):
        rows = sorted({i.row() for i in self.tbl.selectedIndexes()}, reverse=True) or [self.tbl.rowCount() - 1]
        for r in rows:
            if r >= 0:
                self.tbl.removeRow(r)

    def protocol(self) -> Protocol:
        search = self.chk_search.isChecked()
        depth = self.sp_depth.value() * 1e-3
        steps = []
        if search:                                       # 접촉 탐색을 끄면 힘 단계는 쓰지 않는다
            for r in range(self.tbl.rowCount()):
                it = self.tbl.item(r, 0)
                try:
                    steps.append(float(it.text()))
                except (AttributeError, ValueError):
                    raise ValueError(f"Force step {r + 1} is not a number") from None
            if not steps:
                raise ValueError("Add at least one force step")
            over = [f for f in steps if f >= self.f_stop]
            if over:
                raise ValueError(f"Force steps {over} N are at or above the stop limit {self.f_stop} N")
        elif depth > self.limits["d_max"] + 1e-9:
            raise ValueError(f"Press depth {depth * 1e3:.2f} mm is deeper than the indentation depth limit "
                             f"{self.limits['d_max'] * 1e3:.2f} mm. Raise the limit on the Safety tab first.")
        return Protocol(force_steps=tuple(steps), hold_s=self.sp_hold.value(), ramp_Nps=self.sp_ramp.value(),
                        release_hold_s=self.sp_release.value(), repeats=self.sp_repeat.value(),
                        contact_search=search, press_depth=depth)

    def _apply_search_mode(self, *_):
        """Contact search 켬/끔 · 누르는 깊이를 저장하고, 쓰지 않는 칸을 끄고, 설명을 바꾼다."""
        on, mm = self.chk_search.isChecked(), self.sp_depth.value()
        self.settings.setValue("contact_search", on)
        self.settings.setValue("press_depth_mm", mm)
        self.sp_depth.setEnabled(not on)
        for w in (self.tbl, self.sp_ramp, *self._step_btns):
            w.setEnabled(on)
        if on:
            self.lbl_search.setText("Runs: each taxel descends slowly from 1 mm above the taught surface until it "
                                    "touches, then follows the force steps. Max descent limits that search "
                                    "(0 = no limit); auto-probing for teaching uses it too.")
        else:
            self.lbl_search.setText(f"Runs: each taxel goes straight down to {mm:.2f} mm below the taught surface, "
                                    "holds for 'Hold per step', then rises: no contact search, no force control. "
                                    "The force limits still stop the robot. With one-point teaching the surface is "
                                    "assumed level, so a tilted sensor is pressed deeper on its high side. "
                                    "Auto-probing for teaching still searches for contact.")
        self.tbl.setHorizontalHeaderLabels(["Force steps  N" if on else "Force steps  (not used)"])
        if on:
            theme.set_chip(self.chip_press, "contact search · force steps", "info")
            self.chip_press.setToolTip("Each taxel: search for contact, then the force steps below (Teach tab → "
                                       "Contact search)")
        else:
            theme.set_chip(self.chip_press, f"no contact search · {mm:.2f} mm deep", "warn")
            self.chip_press.setToolTip(f"Contact search is off (Teach tab): each point is pressed {mm:.2f} mm below "
                                       "the taught surface and held for 'Hold per step'. Force steps and ramp are "
                                       "not used.")

    # ── 안전 한계 ────────────────────────────────────────────────
    def apply_limits(self):
        if self.rig.state in (RUNNING, PAUSED, TEACHING) or self.busy:
            QMessageBox.information(self, "Safety limits", "Limits cannot change while the robot is moving. "
                                                           "Apply them after it stops.")
            self._show_limits()
            return
        kw = {k: sp.value() / sp.property("scale") for k, sp in self.lim_spins.items()}
        self.rig.call("set_limits", cb=self._limits_done, **kw)

    def _limits_done(self, ok: bool, val):
        if not ok:
            QMessageBox.warning(self, "Safety limits", str(val))
        else:
            self.limits = dict(val)
            self.f_stop = float(val["f_stop"])
            self.statusBar().showMessage(
                f"Limits applied — stop {self.f_stop:.2f} N, warn {val['warn_frac'] * 100:.0f} %, "
                f"lateral {val['f_lat']:.2f} N, torque {val['t_max']:.3f} N·m", 6000)
        self._show_limits()

    def _show_limits(self):
        for k, sp in self.lim_spins.items():
            sp.setValue(self.limits[k] * sp.property("scale"))

    # ── 이동 · 정렬 ──────────────────────────────────────────────
    def _jog_labels(self):
        sensor = self.jog_frame.currentIndex() == 1
        names = ("u", "v", "n") if sensor else ("X", "Y", "Z")
        for b in self.jog_buttons:
            d = b.property("dir")
            k = [i for i in range(3) if d[i]][0]
            b.setText(("+" if d[k] > 0 else "−") + names[k])
        self.lbl_jog_hint.setText("u · v move parallel to the sensor surface (height kept); n moves along the "
                                  "surface normal, + away from it." if sensor else
                                  "Moves along the robot base axes. Hand-guide from the teach pendant.")
        if hasattr(self, "btn_start"):
            self._update_buttons()

    def align(self, mode: str):
        self.submit("align", mode=mode)

    # ── CSV 기록 ─────────────────────────────────────────────────
    @property
    def logging_on(self) -> bool:
        return bool(self.rig.log.get("recording"))

    def browse_log_root(self):
        start = self.ed_log_root.text().strip() or str(pathlib.Path.cwd())
        d = QFileDialog.getExistingDirectory(self, "Choose the folder to save logs in", start)
        if d:
            self.ed_log_root.setText(str(pathlib.Path(d)))

    def toggle_logging(self):
        if self.logging_on:
            self.stop_logging()
        else:
            self.start_logging()

    def start_logging(self, then=None):
        root = self.ed_log_root.text().strip()
        if not root:
            QMessageBox.information(self, "CSV logging", "Choose a folder to save logs in first.")
            return
        name = self.ed_log_name.text().strip()
        self.settings.setValue("log_root", root)
        self.settings.setValue("log_name", name)
        self.btn_log.setEnabled(False)
        if then is not None:                           # 기록이 켜질 때까지 실행 버튼을 막는다 (두 번 눌림 방지)
            self.busy = "start logging"
            self._update_buttons()

        def done(ok, st):
            self.btn_log.setEnabled(True)
            if then is not None:
                self.busy = ""
                self._update_buttons()
            if not ok:
                QMessageBox.warning(self, "CSV logging", f"Could not start logging in\n{root}\n\n{st}")
                return
            self.rig.log = st
            self._show_log(st)
            self.statusBar().showMessage(f"Logging to {st['dir']}", 5000)
            if then:
                then()
        self.rig.call("log_start", cb=done, root=root, name=name)

    def stop_logging(self):
        if self.rig.state in (RUNNING, PAUSED, TEACHING) and QMessageBox.question(
                self, "Stop logging", "A run is in progress. Stop logging anyway?\n"
                                      "The rest of the run will not be saved.") != QMessageBox.Yes:
            return
        self.btn_log.setEnabled(False)

        def done(ok, st):
            self.btn_log.setEnabled(True)
            if not ok:
                QMessageBox.warning(self, "CSV logging", str(st))
                return
            self.rig.log = st
            self._last_log_dir = st.get("dir") or getattr(self, "_last_log_dir", "")
            self._show_log(st)
            self.lbl_log_stats.setText("Writing sync.csv …")
            self.statusBar().showMessage(f"Logging stopped — files closed in {st.get('dir', '')}", 6000)
        self.rig.call("log_stop", cb=done)

    def open_log_folder(self):
        d = self.rig.log.get("dir") or getattr(self, "_last_log_dir", "") or self.ed_log_root.text().strip()
        if d and pathlib.Path(d).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(pathlib.Path(d).resolve())))   # Windows 탐색기 · Ubuntu 파일

    def _ensure_logging(self, then):
        """실행 전에: 기록이 꺼져 있으면 켤지 묻는다. Yes → 켜고 실행, No → 기록 없이 실행, Cancel → 취소."""
        if self.logging_on:
            then()
            return
        ans = QMessageBox.question(self, "CSV logging is off",
                                   "CSV logging is off, so this run would not be saved.\n\n"
                                   "Start logging now?", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if ans == QMessageBox.Yes:
            self.start_logging(then=then)
        elif ans == QMessageBox.No:
            then()

    def _show_log(self, st: dict):
        on = bool(st.get("recording"))
        if on:
            self._last_log_dir = st.get("dir", "")
        if on != getattr(self, "_log_shown", None):      # 켬/끔이 바뀔 때만 모양을 다시 (30 Hz로 불림)
            self._log_shown = on
            self.lbl_log_dot.setStyleSheet(f"color: {C['danger'] if on else C['faint']}; font-size: 13pt;")
            self.lbl_log_state.setText("Logging" if on else "Not logging")
            self.btn_log.setText("■  Stop logging" if on else "●  Start logging")
            self.btn_log.setProperty("variant", "danger" if on else "primary")
            theme.restyle(self.btn_log)
            for w in (self.ed_log_root, self.ed_log_name, self.btn_log_browse):
                w.setEnabled(not on)
            theme.set_chip(self.chip_log, "Logging · on" if on else "Logging · off", "bad" if on else "idle")
            d = st.get("dir") if on else getattr(self, "_last_log_dir", "")
            self.lbl_dir.setText((f"Logging to  {d}" if on else f"Last log  {d}") if d else "Not logging")
        if on:
            rows = st.get("rows", {})
            e = int(st.get("elapsed_s", 0))
            self.lbl_log_stats.setText(f"{e // 3600:02d}:{e % 3600 // 60:02d}:{e % 60:02d}  ·  "
                                       f"{rows.get('ft', 0):,} load-cell  ·  {rows.get('robot', 0):,} robot rows")
            self.lbl_log_stats.setToolTip(st.get("dir", ""))
        elif not self.lbl_log_stats.text().startswith(("Writing", "Saved")):
            self.lbl_log_stats.setText("")

    # ── 좌표 기록 ────────────────────────────────────────────────
    def save_point(self):
        name = self.ed_point.text().strip()
        self.ed_point.clear()
        self.rig.call("save_point", cb=self._point_saved, label=name)

    def _point_saved(self, ok: bool, pt):
        if not ok:
            QMessageBox.warning(self, "Save position", str(pt))
            return
        self.points.append(pt)
        self._fill_points()
        self.statusBar().showMessage(f"Saved {pt['name']} → points.csv" if pt.get("logged", True) else
                                     f"Saved {pt['name']} in the table only — CSV logging is off", 5000)

    def _fill_points(self):
        self.tbl_pts.setRowCount(len(self.points))
        for r, pt in enumerate(self.points):
            if self.T is not None:
                a = tool_angles(pt["pose"], self.T)
                xyz = (a.su_mm, a.sv_mm, a.sh_mm)
            else:
                xyz = tuple(1e3 * x for x in pt["pose"][:3])
            for col, txt in enumerate([str(pt["n"]), pt["name"], *(f"{x:.2f}" for x in xyz)]):
                it = QTableWidgetItem(txt)
                if col >= 2:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.tbl_pts.setItem(r, col, it)

    def _selected_point(self):
        rows = sorted({i.row() for i in self.tbl_pts.selectedIndexes()})
        return self.points[rows[0]] if rows else None

    def goto_point(self):
        pt = self._selected_point()
        if pt is None:
            QMessageBox.information(self, "Move to position", "Select a saved position first.")
            return
        self.submit("move_to", pose=pt["pose"], v=0.01, lift=0.003)

    def points_to_path(self):
        if self.teach_points is None:
            QMessageBox.information(self, "Use as path", "Teach the sensor frame first.")
            return
        if not self.points:
            return
        uv = [base_to_grid(pt["pose"][:3], *self.teach_points, self.pitch, self.n) for pt in self.points]
        self.set_mode("click", uncheck=True)
        self._clear_preset()
        self.set_spec(PathSpec.from_points(uv, source="saved"))

    def toggle_trace(self, on: bool):
        if on and not self.logging_on:
            QMessageBox.information(self, "Trajectory recording", "Start CSV logging first: traces are saved in "
                                                                  "the logging folder.")
            self.btn_trace.blockSignals(True)
            self.btn_trace.setChecked(False)
            self.btn_trace.blockSignals(False)
            return
        self.btn_trace.setText("■  Stop recording" if on else "●  Start recording")

        def done(ok, name, on=on):
            if not ok:
                self.lbl_trace.setText(f"Failed: {name}")
                return
            self.tracing = on
            self.lbl_trace.setText(f"Recording {name} …" if on else f"Saved {name}")
            if on:
                theme.set_chip(self.chip_rec, f"●  REC  {name}", "bad")
                self.chip_rec.show()
            else:
                self.chip_rec.hide()
        self.rig.call("trace_start" if on else "trace_stop", cb=done)

    # ── 장치 프로세스에 일 넘기기 ────────────────────────────────
    def submit(self, name: str, **kw) -> bool:
        if self.dead:
            return False
        if self.busy:
            QMessageBox.information(self, "Busy", f"Wait for '{self.busy}' to finish, then try again.")
            return False
        self.busy = name
        self.rig.call(name, cb=lambda ok, val: self._on_job(name, ok, val), **kw)
        self._update_buttons()
        return True

    def _on_job(self, name: str, ok: bool, res):
        self.busy = ""
        if name in ("teach", "teach_one"):
            if not ok:
                QMessageBox.critical(self, "Teaching failed", str(res))
            else:
                self._show_teach(res)
        elif name == "scan_boundary":
            if not ok:
                QMessageBox.warning(self, "Robot boundary scan", str(res))
            else:
                self.robot_panel.set_scan(res)
                n_ok = sum(map(sum, res["top"])) + sum(map(sum, res["side"]))
                self.statusBar().showMessage(f"Robot boundary scanned: {n_ok} allowed positions", 6000)
        elif name in ("run", "dry"):
            if not ok:
                QMessageBox.critical(self, "Run failed", str(res))
            elif res[0] == "bad":
                self.editor.set_bad(res[1])
                labels = self.spec.labels()
                QMessageBox.warning(self, "Unreachable waypoints",
                                    "Outside the robot's safety limits: "
                                    + ", ".join(self._wp_name(labels[i]) for i in res[1])
                                    + "\n\nThey are marked red on the grid. Edit the path or check the robot's "
                                      "safety settings.")
            else:
                r = res[1]
                self.can_resume = name == "run" and r.status in (ESTOP, ABORTED, ERROR)
                what = "Dry run" if name == "dry" else "Run"
                self.lbl_prog.setText(f"{what} {STATE_TEXT.get(r.status, r.status).lower()}  ·  "
                                      f"{len(r.done)} / {self.n_plan}  ·  {r.elapsed_s:.0f} s"
                                      + (f"\n{r.message}" if r.message else ""))
                self.bar_run.setValue(int(100 * len(r.done) / max(1, self.n_plan)))
                if r.status == DONE:
                    self.editor.set_progress(None, range(len(self.wps)))
        elif name == "check":
            if not ok:
                QMessageBox.critical(self, "Reachability check failed", str(res))
            else:
                self.editor.set_bad(res)
                self.statusBar().showMessage("All waypoints reachable" if not res
                                             else f"{len(res)} waypoints unreachable (red)", 5000)
        elif name == "recover":
            if not ok:
                QMessageBox.critical(self, "Recovery failed", str(res))
            else:
                self.statusBar().showMessage("Recovered. Remove the cause, then press Resume run.", 8000)
        elif name in ("jog", "move_to") and not ok:
            QMessageBox.critical(self, "Move failed", str(res))
        elif name == "align":
            if not ok:
                QMessageBox.warning(self, "Align tool", str(res))
            else:
                self.statusBar().showMessage(f"Aligned — rotated {res['rotated_deg']:.3f}°", 5000)
        self._update_buttons()

    # ── 버튼 동작 ────────────────────────────────────────────────
    def jog(self, d):
        step = (0.1e-3, 1e-3, 5e-3)[self.jog_step.currentIndex()]
        frame = "sensor" if self.jog_frame.currentIndex() == 1 else "base"
        if frame == "sensor" and self.T is None:
            QMessageBox.information(self, "Jog", "Sensor-frame jog needs a taught sensor frame.")
            return
        self.submit("jog", delta=[step * x for x in d], v=self.jog_speed, frame=frame)

    def _set_approx(self, i: int, pose):
        self.approx[i] = list(pose)
        self.lbl_approx[i].setObjectName("kvVal")
        theme.restyle(self.lbl_approx[i])
        self.lbl_approx[i].setText("{:.2f}  {:.2f}  {:.2f}".format(*(1e3 * np.array(pose[:3]))))

    def record_approx(self, i: int):
        if self.rig.pose is None:
            return
        self._set_approx(i, self.rig.pose)
        self._update_buttons()

    def mock_fill_approx(self):
        for i, pose in enumerate(self.rig.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.002, seed=3)):
            self._set_approx(i, pose)
        self._update_buttons()

    def teach(self):
        self.submit("teach", approx=list(self.approx), pitch_mm=self.pitch, n=self.n)

    def apply_search_depth(self):
        mm = self.sp_search.value()
        self.settings.setValue("search_depth_mm", mm)
        self.rig.call("set_search_depth", depth_m=mm * 1e-3 if mm > 0 else None,
                      cb=lambda ok, val: self.statusBar().showMessage(
                          ("Contact search: no limit" if val is None else f"Contact search: {val * 1e3:.1f} mm")
                          if ok else f"Could not set contact search: {val}", 5000))

    def scan_boundary(self):
        self.submit("scan_boundary", step=0.06)

    def teach_one(self):
        self.submit("teach_one", approx=list(self.approx[0]), pitch_mm=self.pitch, n=self.n,
                    row_dir=self.cmb_row.currentText(), flip_cols=self.chk_flip.isChecked())

    def _show_teach(self, res):
        self.teach_points, self.T = res.points, res.T
        c = res.check
        self.lbl_tilt.setText(f"{c.tilt_deg:.3f}°")
        self.lbl_pitch.setText(f"{c.pitch_x_mm:.3f} / {c.pitch_y_mm:.3f} mm")
        self.lbl_angle.setText(f"{c.axis_angle_deg:.2f}°")
        self.lbl_warn.setText("\n".join(c.warnings))
        self.editor.set_bad([])
        self._fill_points()

    def _ready(self) -> bool:
        if self.teach_points is None:
            QMessageBox.information(self, "Teach first", "Build the sensor frame with auto-probing first (Teach tab).")
            return False
        if not self.spec or not len(self.spec):
            QMessageBox.information(self, "No path", "Choose a path first.")
            return False
        return True

    def check_reach(self):
        if self._ready():
            try:
                pr = self.protocol()                     # 접촉 탐색을 끈 측정이면 누르는 깊이도 본다
            except ValueError:
                pr = None
            self.submit("check", wps=self.waypoints(), protocol=pr)

    def start_run(self, resume: bool = False):
        if not self._ready():
            return
        try:
            pr = self.protocol()
        except ValueError as e:
            QMessageBox.warning(self, "Protocol", str(e))
            return
        self._ensure_logging(lambda: self._start_run(pr, resume))

    def _start_run(self, pr: Protocol, resume: bool):
        if self.busy:
            return
        if not (resume and self.wps is not None):     # 이어하기는 멈춘 경로 그대로
            self.wps = self.waypoints()
            self.editor.set_spec(self.spec)
            self.rig.call("update_meta", path=self.spec.to_dict(), protocol={
                "force_steps": list(pr.force_steps), "hold_s": pr.hold_s, "ramp_Nps": pr.ramp_Nps,
                "release_hold_s": pr.release_hold_s, "repeats": pr.repeats,
                "contact_search": pr.contact_search, "press_depth": pr.press_depth})
        self.reps = pr.repeats
        self.n_plan = len(self.wps) * pr.repeats
        self.run_t0 = time.perf_counter()
        self.can_resume = False
        self.bar_run.setValue(0)
        self.submit("run", wps=self.wps, protocol=pr, resume=resume)

    def dry_run(self):
        if self._ready():
            self._ensure_logging(self._dry_run)

    def _dry_run(self):
        if self.busy:
            return
        self.wps = self.waypoints()
        self.reps = 1
        self.editor.set_spec(self.spec)
        self.n_plan = len(self.wps)
        self.run_t0 = time.perf_counter()
        self.bar_run.setValue(0)
        self.submit("dry", wps=self.wps, offset=self.dry_offset)

    def toggle_pause(self, on: bool):
        self.rig.call("pause" if on else "resume")
        self.btn_pause.setText("Continue" if on else "Pause")

    def stop_now(self):
        """STOP 버튼·Space: 장치 프로세스의 명령 스레드가 바로 safety.trip()을 부른다."""
        if not self.dead:
            self.rig.stop()

    def recover(self):
        if not self.rig.estop:
            return
        ans = QMessageBox.question(self, "Recover",
                                   "Have you checked and removed the cause of the stop?\n\n"
                                   "This releases the protective stop and backs the tool off 2 mm along the normal.")
        if ans != QMessageBox.Yes:
            return
        if self.mock:
            self.rig.call("mock_clear_force")
        self.submit("recover")

    # ── 장치 프로세스 알림 (poll()에서, Qt 스레드) ─────────────────
    def _on_message(self, m):
        kind = m[0]
        if kind == "state":
            self._on_state(m[1])
        elif kind == "progress":
            self._on_progress(*m[1:])
        elif kind == "trip":
            self.lbl_prog.setText(f"Stopped — {m[1]}")
            self.statusBar().showMessage(f"E-STOP: {m[1]}. Check the cause, then press Recover.", 0)
            self._update_buttons()
        elif kind == "warn":
            self.statusBar().showMessage(f"Warning: press force {m[1]:.2f} N "
                                         f"({m[1] / m[2] * 100:.0f} % of the {m[2]:.2f} N stop limit)", 6000)
            self._add_line(time.strftime("%H:%M:%S"), "WARN", f"press force {m[1]:.2f} N / stop {m[2]:.2f} N")
        elif kind == "event":
            self._on_event(m[1])
        elif kind == "log_synced":
            st = m[1]
            if st.get("error"):
                self.lbl_log_stats.setText("sync.csv failed — see meta.json")
            else:
                self.lbl_log_stats.setText(f"Saved  ·  sync.csv {st.get('rows', 0):,} rows")
            self.lbl_log_stats.setToolTip(st.get("dir", ""))
        elif kind == "log":
            self._add_line(time.strftime("%H:%M:%S"), "LOG", m[1])
        elif kind == "dead":
            self.dead = True
            self.lbl_state.setText("Offline")
            self.lbl_state.setProperty("chip", "bad")
            theme.restyle(self.lbl_state)
            self._update_buttons()
            QMessageBox.critical(self, "Device process", "The device process has exited. Check the console output and "
                                                         "restart the program.")

    def _on_state(self, s: str):
        self.lbl_state.setText(STATE_TEXT.get(s, s))
        self.lbl_state.setProperty("chip", STATE_CHIP.get(s, "idle"))
        theme.restyle(self.lbl_state)
        if s not in (RUNNING, PAUSED) and self.btn_pause.isChecked():
            self.btn_pause.blockSignals(True)
            self.btn_pause.setChecked(False)
            self.btn_pause.setText("Pause")
            self.btn_pause.blockSignals(False)
        self._update_buttons()

    def _on_progress(self, k: int, n_plan: int, cycle: int, wp_id, done):
        if not self.wps:
            return
        L = len(self.wps)
        i = k % L
        self.editor.set_progress(i, [j for (c, j) in done if c == cycle])
        left = ""
        if self.run_t0 and k > 0 and done:
            per = (time.perf_counter() - self.run_t0) / max(1, len(done))
            left = f"  ·  ~{max(1, math.ceil(per * (n_plan - len(done)) / 60))} min left"
        reps = max(1, n_plan // L)
        self.lbl_prog.setText(f"{self._wp_name(wp_id).capitalize()}  ({i + 1} / {L})"
                              + (f"  ·  cycle {cycle + 1} / {reps}" if reps > 1 else "") + left)
        self.bar_run.setValue(int(100 * len(done) / max(1, n_plan)))
        if isinstance(wp_id, int):
            self._chan = wp_id - 1

    def _on_event(self, row):
        t, name, taxel, cycle, target, note = row
        if name == "BIAS" and self.rig.cap:
            self.c0 = np.array(self.rig.cap[-1][1])     # 압자가 공중에 있을 때 = C₀
        if name in EVENT_SKIP:
            return
        txt = ""
        if taxel != "":
            txt += f"taxel {taxel}"
        if target != "":
            txt += f"  {float(target):g} N"
        if note:
            try:
                d = json.loads(note)
                txt += "  " + ", ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())
            except (ValueError, AttributeError):
                txt += f"  {note}"
        self._add_line(time.strftime("%H:%M:%S"), name, txt.strip())

    def _add_line(self, ts: str, name: str, txt: str):
        it = QListWidgetItem(f"{ts}  {name:<13} {txt}")
        col = EVENT_COLOR.get(name)
        if col:
            it.setForeground(QColor(col))
        elif name == "LOG":
            it.setForeground(QColor(C["muted"]))
        self.list_ev.addItem(it)
        if self.list_ev.count() > 500:
            self.list_ev.takeItem(0)
        self.list_ev.scrollToBottom()

    def _update_buttons(self):
        s = self.rig.state
        estop = self.rig.estop
        free = not self.busy and not estop and not self.dead
        taught = self.teach_points is not None
        has_path = bool(self.spec and len(self.spec))
        for b in self.jog_buttons:
            b.setEnabled(free)
        self.btn_teach.setEnabled(free and all(a is not None for a in self.approx))
        self.btn_teach_one.setEnabled(free and self.approx[0] is not None)
        self.robot_panel.btn_scan.setEnabled(free and s not in (RUNNING, PAUSED, TEACHING))
        self.btn_align_s.setEnabled(free and taught)
        self.btn_align_b.setEnabled(free)
        self.btn_goto.setEnabled(free and bool(self.points))
        self.btn_pts_path.setEnabled(taught and bool(self.points))
        moving = s in (RUNNING, PAUSED, TEACHING) or bool(self.busy)
        self.btn_limits.setEnabled(not moving and not self.dead)
        self.btn_start.setEnabled(free and taught and has_path)
        self.btn_dry.setEnabled(free and taught and has_path)
        self.btn_check.setEnabled(free and taught and has_path)
        self.btn_resume.setEnabled(free and taught and self.can_resume)
        self.btn_pause.setEnabled(s in (RUNNING, PAUSED) and not estop)
        self.btn_abort.setEnabled(s in (RUNNING, PAUSED) and not estop)
        self.btn_recover.setEnabled(estop and not self.busy and not self.dead)
        self.btn_recover.setProperty("variant", "danger" if self.btn_recover.isEnabled() else "")
        theme.restyle(self.btn_recover)

    # ── 30 Hz 갱신 ───────────────────────────────────────────────
    def _refresh(self):
        if self.dead:
            return
        was_estop, was_state = self.rig.estop, self.rig.state
        self.rig.poll()
        if self.dead:
            return
        if self.rig.estop != was_estop or self.rig.state != was_state:
            self._update_buttons()
        now = self.rig.t_now
        age = time.perf_counter() - self.rig.t_rx if self.rig.t_rx else float("inf")
        warn_f = self.limits["warn_frac"] * self.f_stop
        if self.rig.ft:
            a = np.array(self.rig.ft)
            m = a[:, 0] > now - 10.0
            self.curve_f.setData(a[m, 0] - now, a[m, 1])
            seen = a[m, 1] if m.any() else a[-1:, 1]
            self.plot_f.setYRange(min(-0.2, float(seen.min()) * 1.1), max(self.f_stop * 1.18, float(seen.max()) * 1.08),
                                  padding=0)              # 정지선·경고선이 늘 보이게
            f = a[-1, 1]
            self.lbl_force.setText(f"{f:+.3f}")
            frac = max(0.0, f) / self.f_stop
            self.bar_force.setValue(int(min(100, round(frac * 100))))
            level = "bad" if frac >= 1 else "warn" if f >= warn_f else ""
            if self.bar_force.property("level") != level:
                self.bar_force.setProperty("level", level)
                theme.restyle(self.bar_force)
            self.lbl_bar.setText(f"{frac * 100:.0f} % of the {self.f_stop:.2f} N stop limit"
                                 + ("  ·  WARNING" if level == "warn" else ""))
        self.lbl_rft.setText("press force" if age < 0.5 else f"no data for {age:.1f} s")
        self.line_stop.setValue(self.f_stop)
        self.line_warn.setValue(warn_f)
        ch = self.cb_chan.currentIndex() - 1 if self.cb_chan.currentIndex() > 0 else self._chan
        cap_live = bool(self.rig.cap) and now - self.rig.cap[-1][0] < 1.0
        if self.rig.cap:
            t = np.array([x[0] for x in self.rig.cap])
            vals = np.array([x[1][ch] for x in self.rig.cap])
            c0 = self.c0[ch] if self.c0 is not None else vals[0]
            m = t > now - 10.0
            self.curve_c.setData(t[m] - now, (vals[m] / c0 - 1.0) * 100)
            self.lbl_cap.setText(f"Capacitance change, channel {ch + 1}")
        else:
            self.lbl_cap.setText("No capacitance data")
        self._update_chips(age, cap_live)
        if self.rig.log:
            self._show_log(self.rig.log)
        shown = "E-STOP" if self.rig.estop else STATE_TEXT.get(self.rig.state, self.rig.state)
        if self.lbl_state.text() != shown and not self.dead:   # 대기 중 STOP도 E-STOP으로 보인다
            self.lbl_state.setText(shown)
            self.lbl_state.setProperty("chip", "bad" if self.rig.estop else STATE_CHIP.get(self.rig.state, "idle"))
            theme.restyle(self.lbl_state)
        self._n_tick += 1
        if self._n_tick % 3 == 0:                       # 로봇 그림 · 한계 표는 10 Hz
            self.robot_panel.refresh(self.rig, self.limits, self.chk_idle.isChecked(), self.sp_search.value(),
                                     self.teach_points, self.T,
                                     press_mm=None if self.chk_search.isChecked() else self.sp_depth.value())
        if self.rig.pose is None:
            return
        p = np.array(self.rig.pose[:3])
        for j in range(3):
            self.lbl_tcp[j].setText(f"{1e3 * p[j]:.2f}")
        ang = tool_angles(self.rig.pose, self.T)
        ok = lambda deg: "  ✓" if abs(deg) < 0.05 else ""
        self.lbl_tilt_v.setText(f"{ang.tilt_vertical_deg:.3f}°{ok(ang.tilt_vertical_deg)}")
        if self.T is not None:
            self.lbl_tilt_s.setText(f"{ang.tilt_surface_deg:.3f}°{ok(ang.tilt_surface_deg)}")
            self.lbl_yaw.setText(f"{ang.yaw_deg:+.3f}°{ok(ang.yaw_deg)}")
            self.lbl_suv.setText(f"{ang.su_mm:.2f}  {ang.sv_mm:.2f}  {ang.sh_mm:.2f}")
            for j, v in enumerate((ang.su_mm, ang.sv_mm, ang.sh_mm)):
                self.lbl_sen[j].setText(f"{v:.2f}")
        else:
            for lab in (self.lbl_tilt_s, self.lbl_yaw, self.lbl_suv):
                lab.setText("after teaching")
        if self.T is not None and not self.editor.previewing:
            uv = base_to_grid(p, *self.teach_points, self.pitch, self.n)
            h = float((p - self.teach_points[0]) @ self.T[:3, 2])
            contact = bool(self.rig.ft) and self.rig.ft[-1][1] > self.f_contact
            self.editor.set_marker(uv if h < 0.02 else None, contact)

    def _update_chips(self, rft_age: float, cap_live: bool):
        if self.rig.estop:
            theme.set_chip(self.chip_robot, "Robot · stopped", "bad")
        elif self.rig.pose is None:
            theme.set_chip(self.chip_robot, "Robot · no data", "bad")
        else:
            theme.set_chip(self.chip_robot, "Robot · ready" if not self.busy else "Robot · moving",
                           "ok" if not self.busy else "info")
        theme.set_chip(self.chip_rft, "Load cell · live" if rft_age < 0.5 else "Load cell · no data",
                       "ok" if rft_age < 0.5 else "bad")
        theme.set_chip(self.chip_cap, "Cap · live" if cap_live else "Cap · none", "ok" if cap_live else "idle")
        theme.set_chip(self.chip_frame, "Frame · taught" if self.T is not None else "Frame · not taught",
                       "ok" if self.T is not None else "warn")

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._fitted:
            self._fitted = True
            QTimer.singleShot(200, self._fit_columns)        # 최대화가 끝난 뒤의 폭으로

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == ev.Type.WindowStateChange and self._fitted:
            QTimer.singleShot(150, self._fit_columns)        # 최대화 · 복원하면 다시 맞춤

    def _fit_columns(self):
        """오른쪽 패널은 창의 약 21 %(320–420 px), 세 열은 내용이 잘리지 않는 최소 폭을 먼저 주고
        남는 폭을 25 : 40 : 35로 나눈다. 1536×816(1920×1080, 125 %) 화면에서 가로 스크롤 없이 들어간다."""
        dock_w = max(340, min(440, int(self.width() * 0.22)))
        self.resizeDocks([self.dock_robot], [dock_w], Qt.Horizontal)
        QApplication.processEvents()
        tabs = max(self.left_tabs.widget(i).widget().minimumSizeHint().width() for i in range(self.left_tabs.count()))
        sb = self.split.widget(1).verticalScrollBar().sizeHint().width() + 2  # 세로 스크롤 막대 (테마에서 10 px)
        need = [max(self._cols[0].minimumSizeHint().width(), tabs + 10 + sb),  # 탭 테두리 + 탭 안 스크롤 막대
                *(c.minimumSizeHint().width() + sb for c in self._cols[1:])]
        total = sum(self.split.sizes())
        extra = total - sum(need)
        if extra >= 0:
            sizes = [n + int(extra * f) for n, f in zip(need, (0.25, 0.40, 0.35))]
        else:                                                                # 화면이 작으면 비율대로 (스크롤 막대가 생김)
            sizes = [int(total * n / sum(need)) for n in need]
        self.split.setSizes(sizes)

    def closeEvent(self, ev):
        self.timer.stop()
        super().closeEvent(ev)


class _FrameSelect:
    """구분 버튼 묶음을 콤보처럼 (currentIndex / setCurrentIndex) 쓰게 하는 얇은 감싸개."""

    def __init__(self, grp):
        self.grp = grp

    def currentIndex(self) -> int:
        return max(0, self.grp.checkedId())

    def setCurrentIndex(self, i: int):
        self.grp.button(i).click()
