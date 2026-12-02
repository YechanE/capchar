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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDockWidget, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.experiment import ABORTED, DONE, ERROR, ESTOP, IDLE, PAUSED, RUNNING, TEACHING, Experiment, Protocol
from core.frames import ROW_DIRS, grid_map, normal_rotvec, teach_mismatch, tool_angles
from core.indenter import PRESETS as IND_PRESETS, Indenter, preset as indenter_preset
from core.path_planner import (PathSpec, Waypoint, base_to_grid, fit_path, load_path_csv, order_preset,
                               outside_points, parse_order, save_path_csv, sensor_bounds, taxel_uv)
from core import teach_file
from core.shape_file import load_shape
from gui import theme
from gui.indenter_editor import IndenterEditor
from gui.path_editor import PathEditor
from gui.robot_panel import RobotPanel
from gui.sensor_window import SensorWindow
from gui.theme import C

APP_DIR = pathlib.Path(__file__).resolve().parent.parent
SHAPE_DIR = APP_DIR / "assets" / "indenter_shapes"   # 함께 넣은 형상 파일

STATE_TEXT = {IDLE: "Idle", TEACHING: "Teaching", RUNNING: "Running", PAUSED: "Paused", ESTOP: "E-STOP",
              DONE: "Done", ABORTED: "Aborted", ERROR: "Error"}
STATE_CHIP = {IDLE: "idle", TEACHING: "info", RUNNING: "info", PAUSED: "warn", ESTOP: "bad",
              DONE: "ok", ABORTED: "warn", ERROR: "bad"}
EVENT_SKIP = {"BIAS", "DESCEND", "PRESS", "RETRACT", "IDLE", "DRY"}   # 이벤트 창에 너무 자주 나오는 단계
EVENT_COLOR = {"TRIP": C["danger"], "ESTOP": C["danger"], "ERROR": C["danger"], "WARN": C["warn"],
               "RUN_DONE": C["ok"], "DRY_RUN_DONE": C["ok"], "TEACH_DONE": C["ok"], "RECOVERED": C["ok"],
               "MANUAL_PRESS_DONE": C["ok"],
               "TAXEL_DONE": C["text2"]}
PRESETS = [("raster", "Raster"), ("snake", "Serpentine"), ("random", "Random")]


class MainWindow(QMainWindow):
    def __init__(self, rig, pitch_mm: float = 5.5, n: int = 4, protocol: Optional[Protocol] = None,
                 dry_run_offset: float = 0.005, jog_speed: float = 0.005, draw_spacing_mm: float = 1.0,
                 settings: Optional[QSettings] = None, pad_mm: Optional[float] = None,
                 indenter: Optional[dict] = None, bounds_mm=None, fit: Optional[dict] = None, bounds_gap_mm=None):
        """rig: core.rig_process.RigProxy (start()까지 끝난 것).
        settings: 저장 폴더·이름을 기억할 곳 (기본: 사용자별 QSettings "CapChar"). 시험은 임시 ini를 넘긴다.
        pad_mm: 탁셀 한 변 [mm] (그림용). indenter: 처음 인덴터 형상 (Indenter.to_dict, config.yaml의 indenter).
        bounds_mm: 센서 경계 A [lo, hi] 또는 [u0, u1, v0, v1] (기본: 탁셀 끝 = 감지 영역 외곽). fit: config.yaml의 fit_path.
        bounds_gap_mm: 센서 경계 B (기본: A에서 탁셀 사이 빈 간격의 절반만큼 넓힘 = 점선 칸 외곽). Path 탭에서 고른다."""
        super().__init__()
        self.settings = settings if settings is not None else QSettings("CapChar", "CapChar")
        theme.apply(QApplication.instance())
        self.rig = rig
        self.pitch, self.n = float(pitch_mm), int(n)
        self.pad_mm = pad_mm
        pad = 4.0 if pad_mm is None else float(pad_mm)
        a = list(bounds_mm) if bounds_mm is not None else [-pad / 2, (self.n - 1) * self.pitch + pad / 2]
        gap = (self.pitch - pad) / 2
        if bounds_gap_mm is not None:
            b = list(bounds_gap_mm)
        else:
            u0, u1, v0, v1 = sensor_bounds(a)
            b = [u0 - gap, u1 + gap, v0 - gap, v1 + gap]
        self.bounds_options = {"taxel": a, "gap": b}    # A: 탁셀 끝 · B: 탁셀 + 바깥 빈 간격 절반
        key = self.settings.value("bounds", "taxel")
        self.bounds_key = key if key in self.bounds_options else "taxel"
        fit = fit or {}
        self.fit_step = float(fit.get("step_mm", 2.75))
        self.fit_edge_min = float(fit.get("edge_min_mm", 0.5))
        self.fit_info: Optional[dict] = None              # 마지막 Generate trajectory 결과 (meta.json에 기록)
        self.auto_fit = False                             # 생성한 경로를 쓰는 중: 인덴터가 바뀌면 다시 생성
        self.indenter = self._load_indenter(indenter)
        self.dry_offset, self.jog_speed = dry_run_offset, jog_speed
        self.mock = bool(rig.info.get("mock"))
        self.limits = dict(rig.info["limits"])
        self.f_stop = float(self.limits["f_stop"])
        self.points = []                                # 저장한 위치 (장치 프로세스가 돌려준 dict)
        self.f_contact = float(rig.info["f_contact"])
        self.teach_points = None                        # 자동 프로빙으로 잰 P1, P2, P3
        self.T = None
        self.G = None                                   # 기록한 세 점을 꼭 지나는 센서 좌표 (frames.grid_map)
        self.approx = [None, None, None]                # 조그로 맞춘 대략 자세
        self.teach_approx = None                        # 티칭할 때 쓴 대략 자세 (P1, P4, P13). Go to의 '티칭 자세'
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
        self.set_indenter(self.indenter)                 # 이전 저장 형상도 고정 픽셀·블록 중점으로 저장
        self.set_bounds(self.bounds_key)
        self._seg_preset[1].setChecked(True)
        self._on_state(rig.state)
        self._show_log(rig.log or {})
        self._cur_taxel = None                           # 지금 재는 탁셀 (Taxels 창 테두리)
        self.taxel_win = SensorWindow(self, self.settings, rig, self.mock, on_pick=lambda k: self.cb_chan.setCurrentIndex(k))
        self.taxel_win.on_layout_change = lambda: setattr(self, "c0", None)
        self.taxel_win.apply_saved(rig.info.get("cap") or {})
        if self.sp_log_hz.value() != float((rig.log or {}).get("rate_hz", 0.0)):
            self.apply_log_rate()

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
        h.addWidget(theme.label("Rate", "kvKey"))
        self.sp_log_hz = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=1000.0, singleStep=10.0, suffix=" Hz")
        self.sp_log_hz.setSpecialValueText("Full rate")
        self.sp_log_hz.setMinimumWidth(100)
        self.sp_log_hz.setToolTip("Maximum CSV samples per second for each stream (load cell, robot, capacitance "
                                 "and trajectory). Sync CSV follows the saved load-cell samples. "
                                 "0 = full input rate. Events are always saved. "
                                 "Can change while logging; device sampling, control and safety keep their original rates.")
        self.sp_log_hz.setValue(float(self.settings.value("log_rate_hz", (self.rig.log or {}).get("rate_hz", 0.0))))
        self.sp_log_hz.editingFinished.connect(self.apply_log_rate)
        h.addWidget(self.sp_log_hz)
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
        tabs.addTab(self._scroll(self._tab_indenter()), "Indenter")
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

    def _tab_indenter(self) -> QWidget:
        w, lay = self._page()
        self.lbl_ind = theme.chip("", "info")
        c, v = theme.card("Indenter shape", self.lbl_ind)
        v.addWidget(theme.label("Pixels are fixed at 2.75 × 2.75 mm. Start with four pixels in a 2×2 block "
                                "(5.5 × 5.5 mm). Use Center block, then click a pixel or a grid point to set the TCP. "
                                "The selected center follows the path. One taxel pitch = two pixels.",
                                "hint", wrap=True))
        seg, _, btns = theme.segmented([t for _, t in IND_PRESETS], exclusive=False)
        for b, (key, _) in zip(btns, IND_PRESETS):
            b.setCheckable(False)
            b.setToolTip("Start from this shape")
            b.clicked.connect(lambda _=False, k=key: self.set_indenter(indenter_preset(k)))
        v.addWidget(seg)
        seg, self.ind_mode_grp, (self.btn_ind_pins, self.btn_ind_center) = theme.segmented(["Pixels", "Center block"])
        self.btn_ind_pins.setChecked(True)
        self.btn_ind_pins.setToolTip("Click cells to add or remove pins")
        self.btn_ind_center.setToolTip("Click inside a pixel to use its center, or click a grid intersection / edge "
                                      "to use that grid point. The shape does not change.")
        self.btn_ind_pins.clicked.connect(lambda: self.ind_editor.set_mode("pins"))
        self.btn_ind_center.clicked.connect(lambda: self.ind_editor.set_mode("ref"))
        v.addWidget(seg)
        self.ind_editor = IndenterEditor(self.indenter)
        self.ind_editor.setMinimumHeight(240)
        self.ind_editor.changed.connect(self.set_indenter)
        v.addWidget(self.ind_editor, 1)
        h = QHBoxLayout()
        h.addWidget(theme.label("Pixel: 2.75 × 2.75 mm (fixed)", "kvKey"))
        self.btn_ind_start = theme.button("Reset 2×2", tip="Start with four 2.75 mm pixels and their shared center")
        self.btn_ind_start.clicked.connect(lambda: self.set_indenter(indenter_preset("2x2")))
        h.addWidget(self.btn_ind_start)
        self.btn_ind_shape = theme.button("Import shape…", tip="Load an indenter outline file (.txt, indenter_shapes "
                                          "format). Its origin (0, 0) becomes the TCP.")
        self.btn_ind_shape.clicked.connect(lambda: self.import_shape())
        h.addWidget(self.btn_ind_shape)
        h.addStretch(1)
        v.addLayout(h)
        self.btn_ind_gen = theme.button("Generate trajectory", "primary",
                                        tip="Make the path for this indenter now (same as the button in the Path card)")
        self.btn_ind_gen.clicked.connect(lambda: self.fit_path())
        v.addWidget(self.btn_ind_gen)
        self.lbl_ind_detail = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_ind_detail)
        v.addWidget(theme.label("Shown in the sensor-grid orientation (right = taxel 1 → 4, down = 1 → 13), as the "
                                "indenter sits after 'Normal to sensor surface'. Set the robot TCP to the selected "
                                "center on the contact plane (config.yaml ur.tcp / pendant).", "hint", wrap=True))
        lay.addWidget(c)
        lay.addStretch(1)
        self._show_indenter()
        return w

    def _load_indenter(self, default: Optional[dict]) -> Indenter:
        """마지막 형상 → 설정 → 2×2 시작 블록. 사용자가 선택한 중심을 유지한다."""
        for src in (self.settings.value("indenter", None), default):
            if not src:
                continue
            try:
                return Indenter.from_dict(json.loads(src) if isinstance(src, str) else src).aligned_to_grid()
            except (ValueError, KeyError, TypeError):
                continue
        return indenter_preset("2x2")

    def set_indenter(self, ind: Indenter):
        ind = ind.aligned_to_grid()
        self.indenter = ind
        if self.ind_editor.indenter() != ind:
            self.ind_editor.set_indenter(ind)
        self.editor.set_indenter(ind)
        self.settings.setValue("indenter", json.dumps(ind.to_dict()))
        self._show_indenter()
        if self.auto_fit and not self.busy:              # 생성한 경로를 쓰는 중이면 새 인덴터로 바로 다시 생성
            self.fit_path(quiet=True)
        else:
            self._mark_outside()

    def import_shape(self, path: Optional[str] = None):
        if not path:
            start = self.settings.value("shape_dir", "")    # 처음에는 함께 넣은 형상 폴더에서 연다
            if not start or not pathlib.Path(start).is_dir():
                start = str(SHAPE_DIR)
            path, _ = QFileDialog.getOpenFileName(self, "Import indenter shape", start, "Indenter shape (*.txt)")
            if not path:
                return
        try:
            shape = load_shape(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Import indenter shape", str(e))
            return
        self.settings.setValue("shape_dir", str(pathlib.Path(path).parent))
        self.set_indenter(Indenter.from_shape(shape))
        if not self.auto_fit:                            # 형상을 불러오면 그 형상의 경로를 바로 만든다
            self.fit_path()
        self.statusBar().showMessage(f"Indenter shape: {shape.name} ({pathlib.Path(path).name})", 5000)

    def _show_indenter(self):
        ind = self.indenter
        k = len(ind.pins)
        if ind.is_shape:
            theme.set_chip(self.lbl_ind, f"shape · {ind.name or 'outline'}", "info")
        else:
            theme.set_chip(self.lbl_ind, f"{k} pin{'s' if k != 1 else ''}", "info")
        for b in (self.btn_ind_pins, self.btn_ind_center):   # 형상 파일 윤곽은 픽셀 편집 · 중점 선택을 쓰지 않음
            b.setEnabled(not ind.is_shape)
        self.lbl_ind.setToolTip(ind.label())
        self.lbl_ind_detail.setText(ind.label())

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
        v.addWidget(theme.label("Rotate about the indenter tip (position kept)", "hint", wrap=True))
        rgrid = QGridLayout()
        rgrid.setSpacing(6)
        self.jog_rot_buttons = []
        for axis in range(3):
            for r, sign in ((0, 1), (1, -1)):
                b = theme.button("")
                b.setProperty("jog", "1")
                b.setProperty("rot", (axis, sign))
                b.clicked.connect(lambda _=False, a=axis, s=sign: self.jog_rotate(a, s))
                rgrid.addWidget(b, r, axis)
                self.jog_rot_buttons.append(b)
        self.jog_rot_step = QComboBox()
        self.jog_rot_step.addItems(["0.1°", "1°", "5°"])
        self.jog_rot_step.setCurrentIndex(1)
        self.jog_rot_step.setToolTip("Angle per click")
        rgrid.addWidget(self.jog_rot_step, 0, 4, 2, 1)
        rgrid.setColumnMinimumWidth(3, 12)
        rgrid.setColumnStretch(5, 1)
        v.addLayout(rgrid)
        self.lbl_jog_hint = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_jog_hint)
        self._jog_labels()
        lay.addWidget(c)

        c, v = theme.card("Align tool")
        v.addWidget(theme.label("Rotates the indenter about its tip (the TCP in config.yaml ur.tcp). The tip position "
                                "does not change if the TCP matches the real tip.", "hint", wrap=True))
        self.btn_align_n = theme.button("Normal to sensor", "primary",
                                        "Tool Z = −sensor normal: the indenter face is parallel to the plane through "
                                        "P1, P4 and P13. Only the tilt changes; yaw stays (turn it with ±J6). The same "
                                        "orientation runs and Go use. Available after teaching.")
        self.btn_align_n.clicked.connect(lambda: self.align("normal"))
        self.btn_align_b = theme.button("Vertical to robot base",
                                        tip="Tool Z = −base Z, yaw unchanged. For the first setup before teaching.")
        self.btn_align_b.clicked.connect(lambda: self.align("base"))
        v.addWidget(self.btn_align_n)                   # 위아래로: 좁은 화면에서도 글이 잘리지 않게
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

        c, v = theme.card("Manual press")
        seg, self.man_axis_grp, self._seg_man_axis = theme.segmented(["Sensor normal", "Base −Z"])
        self._seg_man_axis[0].setToolTip("Straight down the taught sensor normal (−n); u · v stay as they are. Needs a "
                                         "taught frame.")
        self._seg_man_axis[1].setToolTip("Straight down in the robot base frame (−Z), whatever the indenter tilt: x · y "
                                         "stay where the tip is. No frame needed: use it to try tilts on the same spot "
                                         "before recording P1, P4, P13.")
        self._seg_man_axis[1 if self.settings.value("manual_axis", "normal") == "base" else 0].setChecked(True)
        self.man_axis_grp.idClicked.connect(self._apply_manual_mode)
        v.addWidget(seg)
        seg, self.man_mode_grp, self._seg_man_mode = theme.segmented(["To depth", "To force"])
        self._seg_man_mode[0].setToolTip("Position control: go to the depth below the taught surface (the plane "
                                         "through P1, P4, P13) and hold. Like a run with contact search off.")
        self._seg_man_mode[1].setToolTip("Search for contact, then force control to the target and hold. Like a run "
                                         "with contact search on (uses Ramp from the Protocol card).")
        self._seg_man_mode[1 if self.settings.value("manual_mode", "depth") == "force" else 0].setChecked(True)
        self.man_mode_grp.idClicked.connect(self._apply_manual_mode)
        v.addWidget(seg)
        g = QGridLayout()
        g.setVerticalSpacing(6)

        def spin(key, default, decimals, lo, hi, step, suffix, tip):
            sp = QDoubleSpinBox(decimals=decimals, minimum=lo, maximum=hi, singleStep=step, suffix=suffix)
            sp.setAlignment(Qt.AlignRight)
            sp.setToolTip(tip)
            sp.setValue(float(self.settings.value(key, default)))
            sp.valueChanged.connect(lambda x: self.settings.setValue(key, x))
            return sp
        self.sp_man_depth = spin("manual_depth_mm", 0.3, 2, 0.0, 20.0, 0.05, " mm",
                                 "Depth below the taught surface, along the normal. At most the indentation depth "
                                 "limit (Safety tab).")
        self.sp_man_force = spin("manual_force_N", 1.0, 2, 0.05, 100.0, 0.1, " N",
                                 "Target press force. Must be below the stop limit (Safety tab).")
        self.sp_man_speed = spin("manual_speed_mm_s", 0.25, 2, 0.05, Experiment.MAX_PRESS_SPEED * 1e3, 0.05, " mm/s",
                                 "Speed below 1 mm above the surface (pressing, releasing, searching). Above that "
                                 "it moves at 10 mm/s.")
        self.sp_man_hold = spin("manual_hold_s", 2.0, 1, 0.0, 600.0, 0.5, " s", "How long to stay pressed")
        self.sp_man_search = spin("manual_search_mm", 5.0, 1, 0.1, Experiment.MAX_PRESS_START * 1e3, 0.5, " mm",
                                  "Base −Z: how far to go down looking for contact, from where the tip is now, at "
                                  "Press speed. Nothing touched within it → stops with 'No contact'.")
        self.lbl_man_target = theme.label("Depth below surface", "kvKey")
        g.addWidget(self.lbl_man_target, 0, 0)
        g.addWidget(self.sp_man_depth, 0, 1)                # 깊이 · 힘 중 고른 쪽만 보인다
        g.addWidget(self.sp_man_force, 0, 1)
        for r, (k, sp) in enumerate([("Press speed", self.sp_man_speed), ("Hold", self.sp_man_hold)], start=1):
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
        self.lbl_man_search = theme.label("Search up to", "kvKey")
        g.addWidget(self.lbl_man_search, 3, 0)
        g.addWidget(self.sp_man_search, 3, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.btn_press = theme.button("Press here", "primary", "Press at the current position along the sensor normal. "
                                                               "STOP / Space stops at once.")
        self.btn_press.clicked.connect(self.press_here)
        v.addWidget(self.btn_press)
        self.lbl_press = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_press)
        h = QHBoxLayout()
        h.addWidget(theme.label("Use contact as", "kvKey"))
        self.btn_use_contact = []
        for i in range(3):
            b = theme.button(f"P{i + 1}", tip=f"Store the last Base −Z contact point (and the tool pose it was pressed with) as "
                                              f"P{i + 1} on the Teach tab. With Surface height → Recorded, gap 0, "
                                              "it is used as the surface point as it is.")
            b.clicked.connect(lambda _=False, i=i: self.use_contact(i))
            h.addWidget(b, 1)
            self.btn_use_contact.append(b)
        v.addLayout(h)
        self.last_contact = None                         # 마지막 수동 누르기의 접촉 자세 (Use contact as P1–P3)
        lay.addWidget(c)
        self._apply_manual_mode()
        lay.addStretch(1)
        return w

    def _tab_teach(self) -> QWidget:
        w, lay = self._page()
        c, v = theme.card("Surface height")
        seg, self.teach_src_grp, self._seg_teach_src = theme.segmented(["Probe (touch)", "Recorded (no contact)"])
        self._seg_teach_src[0].setToolTip("Go down slowly from each recorded point until the indenter touches the "
                                          "sensor; that height is the surface.")
        self._seg_teach_src[1].setToolTip("Do not move or touch: the recorded TCP height minus the gap below is the "
                                          "surface. Place the tip carefully (e.g. just touching) before Record.")
        probe = self.settings.value("teach_probe", True, type=bool)
        self._seg_teach_src[0 if probe else 1].setChecked(True)
        self.teach_src_grp.idClicked.connect(self._apply_teach_src)
        v.addWidget(seg)
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.sp_teach_gap = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=20.0, singleStep=0.1, suffix=" mm")
        self.sp_teach_gap.setAlignment(Qt.AlignRight)
        self.sp_teach_gap.setToolTip("Recorded (no contact): how far the tip was above the sensor when you pressed "
                                     "Record. 0 = the tip was touching the surface.")
        self.sp_teach_gap.setValue(float(self.settings.value("teach_gap_mm", 0.0)))
        self.sp_teach_gap.valueChanged.connect(lambda x: self.settings.setValue("teach_gap_mm", x))
        g.addWidget(theme.label("Tip above surface at Record", "kvKey"), 0, 0)
        g.addWidget(self.sp_teach_gap, 0, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.lbl_teach_src = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_teach_src)
        lay.addWidget(c)

        c, v = theme.card("Teach points")
        v.addWidget(theme.label("Jog or hand-guide the indenter 2–3 mm above taxels 1, 4 and 13, record each, "
                                "then run auto-probing.", "hint", wrap=True))
        g = QGridLayout()
        g.setVerticalSpacing(6)
        self.lbl_approx = []
        self.btn_go_rec = []
        for i, tid in enumerate((1, self.n, self.n * (self.n - 1) + 1)):
            b = theme.button(f"Record P{i + 1}", tip=f"Store the current TCP pose as the rough position above taxel {tid}")
            b.clicked.connect(lambda _=False, i=i: self.record_approx(i))
            g.addWidget(theme.label(f"Taxel {tid}", "kvKey"), i, 0)
            g.addWidget(b, i, 1)
            lab = theme.label("not recorded", "hint")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(lab, i, 2)
            self.lbl_approx.append(lab)
            go = theme.button("Go", tip=f"After teaching: above taught taxel {tid} at 'Go height', in the run pose "
                                        "(face parallel to the sensor, P1 yaw). Before teaching: exactly the recorded "
                                        "pose. Lifts 5 mm, moves, then lowers.")
            go.clicked.connect(lambda _=False, i=i: self.go_point(i))
            g.addWidget(go, i, 3)
            self.btn_go_rec.append(go)
        self.sp_goto_h = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=20.0, singleStep=0.5, suffix=" mm")
        self.sp_goto_h.setAlignment(Qt.AlignRight)
        self.sp_goto_h.setToolTip("Go after teaching: height above the taught surface, along the sensor normal. "
                                  "0 = on the surface point (touches the sensor).")
        self.sp_goto_h.setValue(float(self.settings.value("goto_height_mm", 2.0)))
        self.sp_goto_h.valueChanged.connect(lambda x: self.settings.setValue("goto_height_mm", x))
        g.addWidget(theme.label("Go height", "kvKey"), 3, 0)
        g.addWidget(self.sp_goto_h, 3, 1, 1, 3)
        g.setColumnStretch(2, 1)
        v.addLayout(g)
        h = QHBoxLayout()
        self.btn_teach_edit = theme.button("Edit values…", tip="Type P1–P3 as the pendant shows them (Feature = Base): "
                                                              "x y z mm, rx ry rz rad")
        self.btn_teach_edit.clicked.connect(self.edit_teach_values)
        self.btn_teach_load = theme.button("Load…", tip="Load P1–P3 from a saved teach_points file or from a run's "
                                                       "meta.json")
        self.btn_teach_load.clicked.connect(lambda: self.load_teach_values())
        h.addWidget(self.btn_teach_edit, 1)
        h.addWidget(self.btn_teach_load, 1)
        v.addLayout(h)
        self.lbl_teach_file = theme.label(f"Every change is saved to {self.teach_dir() / 'teach_points.json'} "
                                          "(older versions in history/).", "hint", wrap=True)
        v.addWidget(self.lbl_teach_file)
        self._restore_approx()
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
        self._apply_teach_src()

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
        self.sp_release_height = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=20.0, singleStep=0.05, suffix=" mm")
        self.sp_release_height.setAlignment(Qt.AlignRight)
        self.sp_release_height.setToolTip("Contact search off: height above the taught surface after pressing, "
                                          "held for 'Hold after release'. Measured along the sensor normal. "
                                          "For example, 1 mm press depth + 2 mm release height = 3 mm upward travel.")
        self.sp_release_height.setValue(float(self.settings.value("release_height_mm", self._pr0.release_height * 1e3)))
        for r, (k, sp) in enumerate([("Max descent", self.sp_search), ("Press depth", self.sp_depth),
                                     ("Release height", self.sp_release_height)]):
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.lbl_search = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_search)
        self.chk_search.toggled.connect(self._apply_search_mode)
        self.sp_depth.valueChanged.connect(self._apply_search_mode)
        self.sp_release_height.valueChanged.connect(self._apply_search_mode)
        lay.addWidget(c)
        if saved is not None:
            self.apply_search_depth()                    # 지난번 값을 장치 프로세스에도 넣는다

        c, v = theme.card("Sensor frame")
        g = QGridLayout()
        g.setVerticalSpacing(5)
        self.lbl_tilt, self.lbl_pitch, self.lbl_angle = (theme.label("–", "kvVal") for _ in range(3))
        self.lbl_normal = theme.label("–", "kvVal")
        self.lbl_normal.setToolTip("Angle between the tool recorded at P1 and the normal of the plane through the "
                                   "points: how far 'Normal to sensor' turns the indenter at P1")
        for r, (k, lab) in enumerate([("Sensor tilt θ", self.lbl_tilt), ("Pitch x / y", self.lbl_pitch),
                                      ("Axis angle", self.lbl_angle), ("Tool at P1 vs normal", self.lbl_normal)]):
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
            "robot.csv — at the CSV logging Rate (up to 500 Hz on UR5e): base pose, joints, and after teaching the "
            "sensor-frame position and tilt.\n"
            "sync.csv — written when the session closes: one row per saved load-cell sample with the robot "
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
        self.btn_click.setToolTip("Click a 2.75 mm grid point to add it; click a selected point again to remove it")
        self.btn_draw.setToolTip("Drag to draw a path; it is resampled at the spacing below")
        self.btn_click.clicked.connect(lambda: self.set_mode("click"))
        self.btn_draw.clicked.connect(lambda: self.set_mode("draw"))
        h.addWidget(seg2)
        v.addLayout(h)
        h = QHBoxLayout()
        self.ed_order = QLineEdit()
        self.ed_order.setPlaceholderText("Grid order, e.g. 1-5, 12, 21-25")
        self.ed_order.setToolTip("Grid #1 is the top-left point. Numbers run right, then down. "
                                 "Enter numbers, commas and ranges; for example 1-5, 12, 21-25.")
        self.ed_order.returnPressed.connect(self.apply_text)
        b = theme.button("Apply")
        b.clicked.connect(self.apply_text)
        h.addWidget(self.ed_order, 1)
        h.addWidget(b)
        v.addLayout(h)

        self.editor = PathEditor(self.pitch, self.n, pad_mm=self.pad_mm)
        self.editor.set_indenter(self.indenter)
        self.editor.pointClicked.connect(self.click_point)
        self.editor.strokeFinished.connect(self.stroke)
        self.editor.previewStep.connect(self._on_preview_step)
        v.addWidget(self.editor, 1)
        gap = self.editor.pitch - self.editor.pad
        v.addWidget(theme.label(f"{self.n}×{self.n} taxels · {self.editor.pad:g}×{self.editor.pad:g} mm · "
                                f"gap {gap:g} mm · pitch {self.pitch:g} mm. Origin: taxel 1 center (0, 0). "
                                f"Click grid: 2.75 mm · #1–{len(self.editor.click_grid_axis()) ** 2}, "
                                "top-left → right → next row. Click again to remove. T = taxel; blue = visit order.",
                                "hint", wrap=True))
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
        h = QHBoxLayout()
        h.addWidget(theme.label("Sensor boundary", "kvKey"))
        wa, wb = (sensor_bounds(x)[1] - sensor_bounds(x)[0] for x in (self.bounds_options["taxel"], self.bounds_options["gap"]))
        seg, self.bounds_grp, (self.btn_bounds_taxel, self.btn_bounds_gap) = theme.segmented(
            [f"A · taxel edge {wa:g} mm", f"B · taxel + gap {wb:g} mm"])
        self.btn_bounds_taxel.setToolTip("The whole indenter stays on the taxels' outer edges")
        self.btn_bounds_gap.setToolTip("The indenter may reach half the taxel gap beyond the outer taxels "
                                       "(the dashed cells)")
        self.btn_bounds_taxel.clicked.connect(lambda: self.set_bounds("taxel"))
        self.btn_bounds_gap.clicked.connect(lambda: self.set_bounds("gap"))
        h.addWidget(seg)
        h.addStretch(1)
        v.addLayout(h)
        self.btn_fit = theme.button(f"Generate trajectory  {self.fit_step:g} mm",
                                    tip="Fill the sensor area with the current indenter: every point keeps the whole "
                                        "indenter inside the sensor bounds. Points are spaced at the fit step; only the "
                                        "last step of a row or column is shorter so the path reaches the edge.")
        self.btn_fit.clicked.connect(self.fit_path)
        v.addWidget(self.btn_fit)
        self.lbl_fit = theme.label("", "hint", wrap=True)   # 가운데 열이 좁아도 잘리지 않게 버튼 아래 줄
        v.addWidget(self.lbl_fit)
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
        self.sp_speed = QDoubleSpinBox(decimals=2, minimum=0.05, maximum=Experiment.MAX_PRESS_SPEED * 1e3,
                                       singleStep=0.1, suffix=" mm/s")
        self.sp_speed.setToolTip("How fast each taxel is pressed. Contact search on: the slow descent from 1 mm "
                                 "above the surface until contact (the force steps then follow Ramp). Off: the move "
                                 "down to Press depth and back up to Release height. Faster means the indenter "
                                 "goes a little deeper before contact is detected or a stop takes effect.")
        v0 = (self.rig.info.get("motion") or {}).get("v_probe", 0.001) if pr.press_speed is None else pr.press_speed
        self.sp_speed.setValue(float(self.settings.value("press_speed_mm_s", v0 * 1e3)))
        self.sp_speed.valueChanged.connect(lambda x: self.settings.setValue("press_speed_mm_s", x))
        for r, (k, sp) in enumerate([("Hold per step", self.sp_hold), ("Ramp", self.sp_ramp),
                                     ("Press speed", self.sp_speed), ("Hold after release", self.sp_release),
                                     ("Repeats", self.sp_repeat)]):
            sp.setAlignment(Qt.AlignRight)
            g.addWidget(theme.label(k, "kvKey"), r, 0)
            g.addWidget(sp, r, 1)
        g.setRowStretch(5, 1)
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
        head = QWidget()
        hh = QHBoxLayout(head)
        hh.setContentsMargins(0, 0, 0, 0)
        hh.setSpacing(6)
        self.btn_taxels = theme.button("Taxels ↗", "ghost", "Show the tactile sensor's 16 taxels in a separate window "
                                                          "(move and resize it anywhere)")
        self.btn_taxels.clicked.connect(self.show_taxels)
        hh.addWidget(self.btn_taxels)
        hh.addWidget(self.cb_chan)
        c, v = theme.card("Signals · last 10 s", head)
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
        self.btn_reconnect = theme.button("Reconnect", tip="After Local operation: switch the pendant to Remote, "
                                         "then reconnect. This restores communication without moving the robot.")
        self.btn_reconnect.clicked.connect(lambda: self.submit("reconnect"))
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
        h.addWidget(self.btn_reconnect, 1)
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
        self.fit_info = None
        self.auto_fit = spec is not None and spec.source == "fit"   # 손으로 만든 경로는 자동으로 바꾸지 않음
        self.editor.set_spec(spec)
        if spec is None or not len(spec):
            theme.set_chip(self.lbl_path, "no path", "idle")
        elif spec.kind == "order":
            theme.set_chip(self.lbl_path, f"{len(spec)} taxels · {spec.source}", "info")
        else:
            seg = np.linalg.norm(np.diff(spec.uv_mm, axis=0), axis=1).sum() if len(spec) > 1 else 0.0
            theme.set_chip(self.lbl_path, f"{len(spec)} points · {spec.source} · {seg:.1f} mm", "info")
        self._mark_outside()
        self._update_buttons()

    def fit_path(self, quiet: bool = False):
        """Generate trajectory: 현재 인덴터가 센서 경계 안에 머무는 꽉 찬 지그재그 경로 (core.path_planner.fit_path).
        quiet: 인덴터가 바뀌어 자동으로 다시 만들 때. 실패하면 창 대신 결과 줄에 이유를 적고 자동 모드를 유지한다."""
        try:
            res = fit_path(self.indenter, self.bounds, self.fit_step, self.fit_edge_min)
        except ValueError as e:
            if quiet:
                self.fit_info = None
                self._mark_outside()
                self.lbl_fit.setText(f"No trajectory: {e}")
            else:
                QMessageBox.warning(self, "Generate trajectory", str(e))
            return
        self.set_mode("click", uncheck=True)
        self._clear_preset()
        self.ed_order.setText("")
        self.set_spec(res.spec)
        self.fit_info = res.to_dict()
        self.lbl_fit.setText(f"{len(res.spec)} points · {res.coverage_pct:.0f} % of the sensor area pressed · "
                             f"shortest step {res.shortest_mm:.2f} mm")

    @property
    def bounds(self):
        """지금 고른 센서 경계 (Generate trajectory · 경계 밖 표시 · meta.json)."""
        return self.bounds_options[self.bounds_key]

    def set_bounds(self, key: str):
        """센서 경계 A(\"taxel\") 또는 B(\"gap\"). 생성한 경로를 쓰는 중이면 새 경계로 바로 다시 생성."""
        self.bounds_key = key
        self.settings.setValue("bounds", key)
        (self.btn_bounds_taxel if key == "taxel" else self.btn_bounds_gap).setChecked(True)
        self.editor.set_bounds(self.bounds)
        if self.auto_fit and not self.busy:
            self.fit_path(quiet=True)
        else:
            self._mark_outside()

    def _mark_outside(self):
        """인덴터 일부가 센서 경계 밖으로 나가는 경로 점을 빨간 발자국으로 표시 (실행은 막지 않음)."""
        if not hasattr(self, "lbl_fit"):
            return
        pts = self.spec.preview_uv(self.pitch, self.n) if self.spec is not None and len(self.spec) else []
        bad = outside_points(self.indenter, pts, self.bounds) if len(pts) else []
        self.editor.set_outside(bad)
        if bad:
            self.lbl_fit.setText(f"{len(bad)} of {len(pts)} points put the indenter outside the sensor area (red).")
        elif self.fit_info is None:
            self.lbl_fit.setText("")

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
        if mode == "click" and not uncheck:
            points = self.spec.preview_uv(self.pitch, self.n) if self.spec is not None else []
            self.set_spec(PathSpec.from_points(points, source="click"))

    def click_taxel(self, tid: int):
        self.click_point(taxel_uv(tid, self.pitch, self.n).tolist())

    def click_point(self, uv):
        prev = self.spec.preview_uv(self.pitch, self.n).tolist() if self.spec is not None else []
        point = list(uv)
        points = [p for p in prev if p != point] if point in prev else prev + [point]
        self._clear_preset()
        self.btn_click.setChecked(True)
        self.editor.set_mode("click")
        self.set_spec(PathSpec.from_points(points, source="click"))
        numbers = [self.editor.grid_point_number(p) for p in points]
        self.ed_order.setText(", ".join(map(str, numbers)) if all(number is not None for number in numbers) else "")

    def stroke(self, pts):
        self.set_spec(PathSpec.from_stroke(pts, self.sp_spacing.value()))

    def apply_text(self):
        try:
            order = parse_order(self.ed_order.text(), len(self.editor.click_grid_axis()))
            spec = PathSpec.from_points([self.editor.grid_point_uv(number) for number in order], source="typed")
        except ValueError as e:
            QMessageBox.warning(self, "Grid path order", str(e).replace("Taxel", "Grid"))
            return
        self.set_mode("click", uncheck=True)
        self._clear_preset()
        self.set_spec(spec)

    def clear_path(self):
        self.set_spec(PathSpec.from_points([], source="click") if self.btn_click.isChecked() else None)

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
        wps = self.spec.waypoints(*self.teach_points, self.pitch, self.n)
        rv = self.run_rotvec()
        return [Waypoint(w.id, w.p, rv) for w in wps]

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
                        contact_search=search, press_depth=depth,
                        release_height=self.sp_release_height.value() * 1e-3,
                        press_speed=self.sp_speed.value() * 1e-3)

    def _apply_search_mode(self, *_):
        """Contact search 켬/끔 · 누르는 깊이 · 제하 높이를 저장하고, 쓰지 않는 칸을 끄고, 설명을 바꾼다."""
        on, mm = self.chk_search.isChecked(), self.sp_depth.value()
        release_mm = self.sp_release_height.value()
        self.settings.setValue("contact_search", on)
        self.settings.setValue("press_depth_mm", mm)
        self.settings.setValue("release_height_mm", release_mm)
        self.sp_depth.setEnabled(not on)
        self.sp_release_height.setEnabled(not on)
        for w in (self.tbl, self.sp_ramp, *self._step_btns):
            w.setEnabled(on)
        if on:
            self.lbl_search.setText("Runs: each taxel descends slowly from 1 mm above the taught surface until it "
                                    "touches, then follows the force steps. Max descent limits that search "
                                    "(0 = no limit); auto-probing for teaching uses it too.")
        else:
            self.lbl_search.setText(f"Runs: each taxel goes straight down to {mm:.2f} mm below the taught surface, "
                                    f"holds for 'Hold per step', then rises to {release_mm:.2f} mm above the surface "
                                    "for 'Hold after release': no contact search, no force control. "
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
                                       f"not used. It then rises to {release_mm:.2f} mm above the surface for "
                                       "'Hold after release'.")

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
        for b in self.jog_rot_buttons:
            axis, sign = b.property("rot")
            b.setText(("+" if sign > 0 else "−") + ("J6" if axis == 2 else "R" + names[axis]))
        self.lbl_jog_hint.setText(("u · v move parallel to the sensor surface (height kept); n moves along the "
                                   "surface normal, + away from it. Ru · Rv tilt about the sensor axes. " if sensor else
                                   "Moves along the robot base axes; RX · RY tilt about them. ")
                                  + "J6 turns only the last wrist joint (flange axis), so an off-axis tip swings "
                                  "around it.")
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

    def apply_log_rate(self):
        if not self.sp_log_hz.isEnabled():
            return
        hz = self.sp_log_hz.value()
        self.sp_log_hz.setEnabled(False)

        def done(ok, st):
            self.sp_log_hz.setEnabled(True)
            if not ok:
                self.sp_log_hz.setValue(float((self.rig.log or {}).get("rate_hz", 0.0)))
                QMessageBox.warning(self, "CSV logging", f"Could not set logging rate: {st}")
                return
            self.settings.setValue("log_rate_hz", hz)
            self.rig.log = st
            self._show_log(st)
            rate = f"{hz:g} Hz per stream" if hz else "full input rate"
            self.statusBar().showMessage(f"CSV logging rate: {rate}", 5000)
        self.rig.call("set_log_rate", cb=done, rate_hz=hz)

    def start_logging(self, then=None):
        root = self.ed_log_root.text().strip()
        if not root:
            QMessageBox.information(self, "CSV logging", "Choose a folder to save logs in first.")
            return
        name = self.ed_log_name.text().strip()
        self.settings.setValue("log_root", root)
        self.settings.setValue("log_name", name)
        self.settings.setValue("log_rate_hz", self.sp_log_hz.value())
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
        self.rig.call("log_start", cb=done, root=root, name=name, rate_hz=self.sp_log_hz.value())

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
                a = tool_angles(pt["pose"], self.T, self.G)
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
                msg = str(res)
                if "No contact after" in msg:                # 티칭 프로빙도 Max descent만큼만 내려간다
                    msg += (f"\n\nTeach probing starts at the recorded height and goes down at most Max descent "
                            f"({self.sp_search.text()}, Contact search card). Set it to 0 (no limit) or more than "
                            f"the gap above the sensor, or choose Surface height → Recorded (no contact).")
                QMessageBox.critical(self, "Teaching failed", msg)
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
        elif name == "reconnect":
            if not ok:
                QMessageBox.warning(self, "Robot reconnect", str(res))
            else:
                message = ("Robot reconnected. Safety stop remains active: check the cause, then use Recover."
                           if res.get("estop") else "Robot reconnected. No motion. Press Resume run when ready.")
                self.statusBar().showMessage(message, 10000)
        elif name in ("jog", "jog_rotate", "jog_wrist", "move_to") and not ok:
            QMessageBox.critical(self, "Move failed", str(res))
        elif name == "align":
            if not ok:
                QMessageBox.warning(self, "Align tool", str(res))
            else:
                self.statusBar().showMessage(f"Aligned — rotated {res['rotated_deg']:.3f}°", 5000)
        elif name == "press":
            if not ok:
                msg = str(res)
                if "No contact after" in msg and self._manual_base():
                    msg += ("\n\nBase −Z searches down from where the tip is, at most 'Search up to'. Move closer or "
                            "raise it.")
                elif "No contact after" in msg:
                    msg += (f"\n\nTo force searches from 1 mm above the surface (or from the tip, if lower) and goes "
                            f"down at most Max descent ({self.sp_search.text()}, Teach tab → Contact search), and "
                            f"never deeper than the indentation depth limit below the taught surface.")
                self.lbl_press.setText(f"Press failed: {res}")
                QMessageBox.warning(self, "Manual press", msg)
            else:
                self._show_press(res)
        self._update_buttons()

    # ── 버튼 동작 ────────────────────────────────────────────────
    def jog(self, d):
        step = (0.1e-3, 1e-3, 5e-3)[self.jog_step.currentIndex()]
        frame = "sensor" if self.jog_frame.currentIndex() == 1 else "base"
        if frame == "sensor" and self.T is None:
            QMessageBox.information(self, "Jog", "Sensor-frame jog needs a taught sensor frame.")
            return
        self.submit("jog", delta=[step * x for x in d], v=self.jog_speed, frame=frame)

    def jog_rotate(self, axis: int, sign: int):
        deg = (0.1, 1.0, 5.0)[self.jog_rot_step.currentIndex()]
        if axis == 2:                                    # Z는 마지막 관절(J6)만 돌린다
            self.submit("jog_wrist", deg=sign * deg)
            return
        frame = "sensor" if self.jog_frame.currentIndex() == 1 else "base"
        if frame == "sensor" and self.T is None:
            QMessageBox.information(self, "Jog", "Sensor-frame jog needs a taught sensor frame.")
            return
        self.submit("jog_rotate", axis=axis, deg=sign * deg, frame=frame)

    def _set_approx(self, i: int, pose, saved: bool = False):
        """P1 · P2 · P3 (i = 0, 1, 2) 표시를 바꾼다. pose가 None이면 비운다. 저장은 _store_approx."""
        if pose is None:
            self.approx[i] = None
            self.lbl_approx[i].setObjectName("hint")
            theme.restyle(self.lbl_approx[i])
            self.lbl_approx[i].setText("not recorded")
            self.lbl_approx[i].setToolTip("")
            return
        self.approx[i] = [float(x) for x in pose]
        self.lbl_approx[i].setObjectName("kvVal")
        theme.restyle(self.lbl_approx[i])
        self.lbl_approx[i].setText("{:.2f}  {:.2f}  {:.2f}".format(*(1e3 * np.array(pose[:3])))
                                   + ("  (saved)" if saved else ""))
        self.lbl_approx[i].setToolTip("TCP pose: x y z {:.4f} {:.4f} {:.4f} mm, rx ry rz {:.5f} {:.5f} {:.5f} rad"
                                      .format(*teach_file.mm_from_m(self.approx[i]))
                                      + (" (kept from the last session)" if saved else ""))

    def teach_dir(self) -> pathlib.Path:
        """P1–P3 자동 저장 폴더: 설정 파일(settings.ini) 옆 teach_points/ (사용자 공통 설정이면 앱 폴더)."""
        if self.settings.format() == QSettings.IniFormat and self.settings.fileName():
            return pathlib.Path(self.settings.fileName()).resolve().parent / "teach_points"
        return APP_DIR / "teach_points"

    def _store_approx(self):
        """P1–P3을 설정(다시 켜도 남게)과 파일(teach_points.json + history/)에 바로 저장한다."""
        self.settings.setValue("teach_approx", json.dumps(self.approx))
        if all(a is None for a in self.approx):
            return
        try:
            path = teach_file.save(self.teach_dir(), self.approx, tcp=self.rig.info.get("tcp"))
            self.lbl_teach_file.setText(f"Saved {time.strftime('%H:%M:%S')} to {path} (older versions in history/).")
        except OSError as e:
            self.lbl_teach_file.setText(f"Could not save the teach points: {e}")

    def _taxel_ids(self):
        return (1, self.n, self.n * (self.n - 1) + 1)

    def _apply_teach_values(self, poses):
        for i, pose in enumerate(poses):
            self._set_approx(i, pose)
        self._store_approx()
        self._update_buttons()

    def edit_teach_values(self):
        dlg = TeachPointsDialog(self, self.approx, self._taxel_ids(), self.rig.pose)
        if dlg.exec() == QDialog.Accepted:
            self._apply_teach_values(dlg.poses)
            self.statusBar().showMessage("Teach points updated from typed values", 5000)

    def load_teach_values(self, path: Optional[str] = None):
        if not path:
            d = self.teach_dir()
            path, _ = QFileDialog.getOpenFileName(self, "Load teach points", str(d if d.is_dir() else APP_DIR),
                                                  "Teach points (*.json)")
            if not path:
                return
        try:
            poses = teach_file.load(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Load teach points", str(e))
            return
        self._apply_teach_values(poses)
        self.statusBar().showMessage(f"Teach points loaded from {pathlib.Path(path).name}", 5000)

    def _restore_approx(self):
        try:
            saved = json.loads(self.settings.value("teach_approx", "") or "null")
        except (TypeError, ValueError):
            return
        if not isinstance(saved, list) or len(saved) != len(self.approx):
            return
        for i, pose in enumerate(saved):
            if isinstance(pose, list) and len(pose) == 6:
                self._set_approx(i, pose, saved=True)
        if any(a is not None for a in self.approx) and not (self.teach_dir() / "teach_points.json").exists():
            self._store_approx()                         # 파일 저장 전에 기록한 점도 파일로 남긴다

    def record_approx(self, i: int):
        if self.rig.pose is None:
            return
        self._set_approx(i, self.rig.pose)
        self._store_approx()
        self._update_buttons()

    def mock_fill_approx(self):
        self._apply_teach_values(self.rig.call_sync("approx_poses", xy_err_m=0.0001, height_m=0.002, seed=3))

    def _teach_probe(self) -> bool:
        return self.teach_src_grp.checkedId() != 1

    def _teach_gap_m(self) -> float:
        return 0.0 if self._teach_probe() else self.sp_teach_gap.value() * 1e-3

    def _apply_teach_src(self, _=None):
        probe = self._teach_probe()
        self.settings.setValue("teach_probe", probe)
        self.sp_teach_gap.setEnabled(not probe)
        self.btn_teach.setText("Auto-probe and build frame" if probe else "Build frame from recorded points")
        self.btn_teach_one.setText("Probe P1 and build frame" if probe else "Build frame from P1 (no contact)")
        self.lbl_teach_src.setText(
            "Each recorded point is probed down to contact (Max descent in Contact search limits how far)." if probe
            else "No motion, no contact: the surface is the recorded TCP height minus the gap above. Its accuracy "
                 "is only as good as where you placed the tip; with contact search off, Press depth is measured "
                 "from this height.")

    def teach(self):
        if self.submit("teach", approx=list(self.approx), pitch_mm=self.pitch, n=self.n,
                       probe=self._teach_probe(), gap_m=self._teach_gap_m()):
            self._pending_approx = [list(a) for a in self.approx]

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
        if self.submit("teach_one", approx=list(self.approx[0]), pitch_mm=self.pitch, n=self.n,
                       row_dir=self.cmb_row.currentText(), flip_cols=self.chk_flip.isChecked(),
                       probe=self._teach_probe(), gap_m=self._teach_gap_m()):
            self._pending_approx = [list(self.approx[0])] * 3      # P4 · P13도 P1을 기록한 자세

    def run_rotvec(self):
        """측정 · 드라이런 · 도달 확인 · Go가 쓰는 툴 자세. 모든 점에서 같다: P1을 기록한 자세에서 기울기만 고쳐
        툴 Z = −법선 (압자 면 ∥ P1 · P4 · P13 평면), 요는 P1 기록 그대로. 기록한 자세가 없으면 None
        (실행 스레드가 좌표계를 받을 때의 자세에서 기울기만 고친 자세를 쓴다)."""
        if not self.teach_approx or self.T is None:
            return None
        return normal_rotvec(self.teach_approx[0][3:6], self.T)

    def _manual_base(self) -> bool:
        return self.man_axis_grp.checkedId() == 1

    def _apply_manual_mode(self, _=None):
        """수동 누르기: 방향(센서 법선 · 베이스 −Z)과 방식(깊이 · 힘)에 맞게 칸을 보이고 설명을 바꾼다."""
        tool, force = self._manual_base(), self.man_mode_grp.checkedId() == 1
        self.settings.setValue("manual_axis", "base" if tool else "normal")
        self.settings.setValue("manual_mode", "force" if force else "depth")
        self.sp_man_depth.setVisible(not force)
        self.sp_man_force.setVisible(force)
        self.lbl_man_search.setVisible(tool)
        self.sp_man_search.setVisible(tool)
        self.lbl_man_target.setText("Target force" if force else "Depth past contact" if tool else "Depth below surface")
        if tool:
            txt = ("Straight down in the base frame (−Z) from where the tip is, whatever the tilt, no frame needed: "
                   "searches for contact at Press speed up to 'Search up to', then "
                   + ("holds the force with force control (Ramp from the Protocol card) and releases to 0 N"
                      if force else "goes the depth further and holds there without force control")
                   + ", and comes straight back up. Then 'Use contact as' stores the contact point.")
        else:
            txt = ("Along the taught sensor normal at the current u · v, face first made parallel to the sensor: "
                   + ("searches for contact from 1 mm above the surface (or from the tip, if lower), holds the force "
                      "with force control (Ramp from the Protocol card), releases to 0 N" if force else
                      "goes to the depth below the taught surface (plane through P1, P4, P13) and holds there "
                      "without force control")
                   + ", then goes back up.")
        self.lbl_press.setText(txt + " The force limits still stop the robot.")
        if hasattr(self, "btn_start"):
            self._update_buttons()

    def press_here(self):
        tool = self._manual_base()
        if self.T is None and not tool:
            QMessageBox.information(self, "Manual press", "Sensor normal needs a taught frame. Choose Base −Z to "
                                                          "press straight down before teaching.")
            return
        kw = dict(axis="base" if tool else "normal", v=self.sp_man_speed.value() * 1e-3,
                  hold_s=self.sp_man_hold.value())
        if tool:
            kw.update(search=self.sp_man_search.value() * 1e-3)
        if self.man_mode_grp.checkedId() == 1:
            f = self.sp_man_force.value()
            if f >= self.f_stop:
                QMessageBox.warning(self, "Manual press", f"Target force {f:.2f} N is at or above the stop "
                                                          f"limit {self.f_stop:.2f} N (Safety tab).")
                return
            kw.update(force=f, ramp_Nps=self.sp_ramp.value())
        else:
            d = self.sp_man_depth.value() * 1e-3
            if d > self.limits["d_max"] + 1e-9:
                QMessageBox.warning(self, "Manual press",
                                    f"Depth {d * 1e3:.2f} mm is deeper than the indentation depth limit "
                                    f"{self.limits['d_max'] * 1e3:.2f} mm. Raise the limit on the Safety tab first.")
                return
            kw.update(depth=d)
        self.submit("press", **kw)

    def _show_press(self, res: dict):
        if res.get("axis") == "base":
            self.last_contact = res.get("contact_pose")
            c = res["contact_pose"]
            txt = (f"Straight down, tool {res['tilt_vertical_deg']:.2f}° from vertical: contact after "
                   f"{res['contact_travel_mm']:.3f} mm at x y z {c[0] * 1e3:.2f} {c[1] * 1e3:.2f} {c[2] * 1e3:.2f} mm"
                   + (f" (h {res['contact_h_mm']:.3f} mm)" if "contact_h_mm" in res else "")
                   + f", held {res.get('past_contact_mm', float('nan')):.3f} mm past it")
        else:
            txt = (f"Pressed from h {res['h_start_mm']:.2f} mm to h {res.get('h_hold_mm', float('nan')):.3f} mm"
                   + (f" (contact at h {res['contact_h_mm']:.3f} mm)" if "contact_h_mm" in res else ""))
        if "f_mean" in res:
            txt += f" · hold force mean {res['f_mean']:.2f} N, max {res['f_max']:.2f} N"
        if res.get("rotated_deg", 0) > 0.01:
            txt += f" · face levelled first ({res['rotated_deg']:.2f}°)"
        self.lbl_press.setText(txt + ". Back at the start.")
        self.statusBar().showMessage("Press done", 5000)
        self._update_buttons()

    def use_contact(self, i: int):
        """마지막 베이스 −Z 누르기의 접촉 자세(접촉점 + 그때 툴 자세)를 P1 · P2 · P3 (i = 0, 1, 2)로 기록한다."""
        if self.last_contact is None:
            return
        self._set_approx(i, self.last_contact)
        self._store_approx()
        self._update_buttons()
        self.statusBar().showMessage(f"P{i + 1} = last contact point. Build the frame with Surface height → Recorded "
                                     "(no contact), gap 0, to use it as the surface.", 8000)

    def goto_taught_pose(self, i: int, height_mm: float = 2.0):
        """티칭한 P1 · P4 · P13 (i = 0, 1, 2) 위 height_mm 자세. 측정이 그 점에서 쓰는 자세와 같다."""
        if self.teach_points is None:
            return None
        p = np.asarray(self.teach_points[i], float)
        rv = self.run_rotvec()
        if rv is None:
            rv = normal_rotvec(self.rig.pose[3:] if self.rig.pose is not None else (math.pi, 0.0, 0.0), self.T)
        return [*map(float, p + height_mm * 1e-3 * self.T[:3, 2]), *map(float, rv)]

    def go_point(self, i: int):
        """Teach points 줄의 Go: 티칭한 뒤에는 그 탁셀 위 Go height(측정 자세), 그 전에는 기록한 자세 그대로."""
        if self.teach_points is not None:
            self.submit("move_to", pose=self.goto_taught_pose(i, self.sp_goto_h.value()), v=0.01, lift=0.005)
        elif self.approx[i] is not None:
            self.submit("move_to", pose=list(self.approx[i]), v=0.01, lift=0.005)

    def _show_teach(self, res):
        self.teach_points, self.T = res.points, res.T
        self.G = res.G if getattr(res, "G", None) is not None else grid_map(*res.points, pitch_mm=self.pitch, n=self.n)
        self.teach_approx = getattr(self, "_pending_approx", None)
        c = res.check
        self.lbl_tilt.setText(f"{c.tilt_deg:.3f}°")
        self.lbl_pitch.setText(f"{c.pitch_x_mm:.3f} / {c.pitch_y_mm:.3f} mm")
        self.lbl_angle.setText(f"{c.axis_angle_deg:.2f}°")
        self.lbl_normal.setText("–" if not self.teach_approx else
                                f"{tool_angles(self.teach_approx[0], self.T).tilt_surface_deg:.3f}°")
        self.lbl_warn.setText("\n".join(c.warnings))
        self.editor.set_bad([])
        self._fill_points()
        bad = teach_mismatch(*res.points, pitch_mm=self.pitch, n=self.n)
        if bad:                                          # 손으로 기록한 점이 크게 틀리면 측정 전에 바로 알린다
            QMessageBox.warning(self, "Check the taught points",
                                "The three points are far from the design layout of taxels 1, 4 and 13:\n\n"
                                + "\n".join("• " + s for s in bad)
                                + "\n\nThe frame goes exactly through the three recorded points (P1 is the "
                                  "origin) and the other taxels are interpolated between them, so a run follows them "
                                  "as recorded. If P4 or P13 is not over its taxel, check it with Go next to Record, "
                                  "re-record it and build the frame again.")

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
            self.rig.call("update_meta", path=self.spec.to_dict(), indenter=self.indenter.to_dict(),
                          sensor_bounds_mm=self.bounds, sensor_boundary=self.bounds_key, path_fit=self.fit_info,
                          run_orientation="normal to sensor, yaw as recorded at P1",
                          teach_record=teach_file.to_dict(self.teach_approx or self.approx, self._taxel_ids(),
                                                          self.rig.info.get("tcp")),
                          protocol={
                "force_steps": list(pr.force_steps), "hold_s": pr.hold_s, "ramp_Nps": pr.ramp_Nps,
                "release_hold_s": pr.release_hold_s, "repeats": pr.repeats,
                "contact_search": pr.contact_search, "press_depth": pr.press_depth,
                "release_height": pr.release_height, "press_speed": pr.press_speed})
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
        self._cur_taxel = wp_id if isinstance(wp_id, int) else None

    def _on_event(self, row):
        t, name, taxel, cycle, target, note = row
        if name == "BIAS" and self.rig.cap:
            self.c0 = np.array(self.rig.cap[-1][1])     # 압자가 공중에 있을 때 = C₀
            self.taxel_win.zero_at_bias()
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
        for b in self.jog_buttons + self.jog_rot_buttons:
            b.setEnabled(free)
        self.btn_teach.setEnabled(free and all(a is not None for a in self.approx))
        self.btn_teach_one.setEnabled(free and self.approx[0] is not None)
        for b in (self.btn_teach_edit, self.btn_teach_load):
            b.setEnabled(s != TEACHING)
        self.robot_panel.btn_scan.setEnabled(free and s not in (RUNNING, PAUSED, TEACHING))
        self.btn_align_n.setEnabled(free and taught)
        self.btn_align_b.setEnabled(free)
        self.btn_press.setEnabled(free and (taught or self._manual_base()) and s not in (RUNNING, PAUSED, TEACHING))
        for b in self.btn_use_contact:
            b.setEnabled(self.last_contact is not None and s != TEACHING)
        self.btn_goto.setEnabled(free and bool(self.points))
        for b, a in zip(self.btn_go_rec, self.approx):
            b.setEnabled(free and (taught or a is not None))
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
        self.btn_reconnect.setEnabled(not self.busy and not self.dead and s not in (RUNNING, PAUSED, TEACHING))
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
        if self.taxel_win.isVisible():
            running = self.rig.state in (RUNNING, PAUSED)
            self.taxel_win.refresh(self.rig.cap, self.rig.extra.get("cap") or self.rig.info.get("cap") or {},
                                   self._cur_taxel if running else None)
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
                                     press_mm=None if self.chk_search.isChecked() else self.sp_depth.value(),
                                     release_mm=self.sp_release_height.value())
        if self.rig.pose is None:
            return
        p = np.array(self.rig.pose[:3])
        for j in range(3):
            self.lbl_tcp[j].setText(f"{1e3 * p[j]:.2f}")
        ang = tool_angles(self.rig.pose, self.T, self.G)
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
        elif self.rig.pose is None or self.rig.extra.get("robot", {}).get("connected") is False:
            theme.set_chip(self.chip_robot, "Robot · no data", "bad")
        else:
            theme.set_chip(self.chip_robot, "Robot · ready" if not self.busy else "Robot · moving",
                           "ok" if not self.busy else "info")
        theme.set_chip(self.chip_rft, "Load cell · live" if rft_age < 0.5 else "Load cell · no data",
                       "ok" if rft_age < 0.5 else "bad")
        st = self.rig.extra.get("cap") or self.rig.info.get("cap") or {}
        if cap_live:
            theme.set_chip(self.chip_cap, "Cap · live", "ok")
        elif st.get("source") == "GW_Tactile" and not st.get("connected"):
            theme.set_chip(self.chip_cap, "Cap · not connected", "bad")
        else:
            theme.set_chip(self.chip_cap, "Cap · none", "idle")
        self.chip_cap.setToolTip(st.get("error") or "")
        theme.set_chip(self.chip_frame, "Frame · taught" if self.T is not None else "Frame · not taught",
                       "ok" if self.T is not None else "warn")

    def show_taxels(self):
        self.taxel_win.show()
        self.taxel_win.raise_()
        self.taxel_win.activateWindow()

    def _open_taxels_at_start(self):
        """켤 때: 메인 창이 다 뜬 뒤(최대화 포함) 그 위에 띄운다. 키보드 초점은 메인 창에 둔다."""
        self.taxel_win.show()
        self.taxel_win.raise_()

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._fitted:
            self._fitted = True
            QTimer.singleShot(200, self._fit_columns)        # 최대화가 끝난 뒤의 폭으로
            if self.settings.value("taxel_win/open", True, type=bool):   # 지난번에 열어 두었으면 (처음엔 열림)
                QTimer.singleShot(350, self._open_taxels_at_start)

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
        if self.taxel_win.isVisible():
            self.taxel_win.save_state()                  # 자식 창은 closeEvent 없이 같이 닫힌다 (열림 상태는 그대로 기억)
        super().closeEvent(ev)


class TeachPointsDialog(QDialog):
    """P1 · P2 · P3 자세를 직접 입력한다 (펜던트 Move 화면, Feature = Base와 같은 단위: mm · rad 회전벡터).
    고치지 않은 줄은 원래 값을 그대로 돌려준다 (표시용 반올림으로 P1이 바뀌지 않게)."""

    COLS = ("X mm", "Y mm", "Z mm", "RX rad", "RY rad", "RZ rad")

    def __init__(self, parent, approx, taxels, current=None):
        super().__init__(parent)
        self.setWindowTitle("Teach points")
        self.poses = list(approx)
        self._orig = list(approx)
        self._current = current
        lay = QVBoxLayout(self)
        lay.addWidget(theme.label("TCP pose of each point as the teach pendant shows it (Move screen, Feature = Base, "
                                  "the same TCP as config ur.tcp): position in mm, rotation vector in rad. Leave a "
                                  "whole row empty for a point you do not use. P1 is the reference.", "hint", wrap=True))
        self.tbl = QTableWidget(3, 6)
        self.tbl.setHorizontalHeaderLabels(list(self.COLS))
        self.tbl.setVerticalHeaderLabels([f"P{k + 1} · taxel {t}" for k, t in enumerate(taxels)])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._texts = []
        for r, pose in enumerate(approx):
            self._fill_row(r, pose)
            self._texts.append(self._row_texts(r))
        lay.addWidget(self.tbl)
        h = QHBoxLayout()
        b = theme.button("Use current robot pose for the selected row", "ghost")
        b.setEnabled(current is not None)
        b.clicked.connect(self._use_current)
        h.addWidget(b)
        h.addStretch(1)
        lay.addLayout(h)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        self.resize(760, 260)

    def _fill_row(self, r, pose):
        vals = [""] * 6 if pose is None else [f"{x:.4f}" for x in teach_file.mm_from_m(pose)[:3]] + \
            [f"{x:.6f}" for x in pose[3:6]]
        for c, t in enumerate(vals):
            it = QTableWidgetItem(t)
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tbl.setItem(r, c, it)

    def _row_texts(self, r):
        return [(self.tbl.item(r, c).text() if self.tbl.item(r, c) else "").strip() for c in range(6)]

    def _use_current(self):
        rows = sorted({i.row() for i in self.tbl.selectedIndexes()})
        if rows and self._current is not None:
            self._fill_row(rows[0], self._current)
            self._orig[rows[0]] = list(self._current)
            self._texts[rows[0]] = self._row_texts(rows[0])

    def values(self):
        """표 → P1 · P2 · P3 자세 [m, rad] (빈 줄은 None). 잘못된 칸이 있으면 ValueError."""
        out = []
        for r in range(3):
            t = self._row_texts(r)
            if t == self._texts[r]:                  # 고치지 않은 줄: 원래 값 그대로
                out.append(None if self._orig[r] is None else list(self._orig[r]))
            elif not any(t):
                out.append(None)
            elif not all(t):
                raise ValueError(f"P{r + 1}: fill all six values or leave the whole row empty")
            else:
                try:
                    out.append(teach_file.m_from_mm(teach_file.check_pose_mm([float(x) for x in t], f"P{r + 1}")))
                except ValueError as e:
                    raise ValueError(str(e) if "P" in str(e)[:3] else f"P{r + 1}: {e}") from None
        if all(p is None for p in out):
            raise ValueError("Enter at least P1")
        return out

    def accept(self):
        try:
            self.poses = self.values()
        except ValueError as e:
            QMessageBox.warning(self, "Teach points", str(e))
            return
        super().accept()


class _FrameSelect:
    """구분 버튼 묶음을 콤보처럼 (currentIndex / setCurrentIndex) 쓰게 하는 얇은 감싸개."""

    def __init__(self, grp):
        self.grp = grp

    def currentIndex(self) -> int:
        return max(0, self.grp.checkedId())

    def setCurrentIndex(self, i: int):
        self.grp.button(i).click()
