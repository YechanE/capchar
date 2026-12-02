"""'Taxels' 창: 촉각 센서 탁셀 16개를 따로 뜬 창에 보인다 (옮기고 크기를 바꿀 수 있고, 위치 · 설정을 기억).

메인 창과 같은 데이터(RigProxy.cap: 탁셀 1 … 16 순서)를 30 Hz로 그린다. 기록은 장치 프로세스가 하므로
이 창을 닫거나 옮겨도 cap.csv에는 영향이 없다.

보기: ΔC/C₀ % · Δ raw · Raw. Δ의 기준(zero)은 화면 표시용이다 (CSV에는 raw가 그대로 남는다).
    Zero = 다음 8프레임 평균, 'Zero before each taxel'이면 측정 중 탁셀마다 영점(BIAS) 때 다시 잡는다.
배치: CapChar 탁셀 격자 (탁셀 1 = 왼쪽 위, 1 → 4 = u, 1 → 13 = v, Path 그림과 같은 방향). 칸 아래 작은 글자가
    GW_Tactile Monitor 히트맵의 칸(r·c)과 칩 주소/채널이다. Orientation으로 모니터 칸 → 탁셀 번호 방향을 맞춘다.
모델 (Load model ▾, core/tactile_models.py): Cap2Force 계수 CSV (ref 2) → 'Force N' 보기와 Σ 힘,
    slip 판정기 .pt 하나 또는 .pt 폴더 (ref 3) → IDLE / CONTACT / SLIP. 둘 다 같은 영점(Zero)을 기준으로 이 창에서만
    계산한다 (cap.csv에는 raw가 그대로). 어떤 파일(경로 · sha256)과 설정을 썼는지는 meta.json의 tactile_models에 남는다.
    모델 입력은 모니터 칸 순서라 Orientation이 바뀌어도 같은 칸에 들어간다. 마지막으로 불러온 파일은 다음에 켤 때 다시 읽는다.
    초해상 .pt (tactile_sr_package의 espcn_final.pt · taxelformer_final.pt) → 'Depth µm' 보기: 탁셀마다 2×2 칸(2.75 mm)의
    압입 깊이, 주황 테두리 = 접촉 칸(확률 > 0.5). 기준선 = 영점 프레임의 중앙값, 글리치 제거 때문에 1프레임 늦다.
    8×8 지도는 모니터 방향으로 나오므로 Orientation과 같은 회전 · 뒤집기를 해서 탁셀 격자에 맞춘다.
"""

from __future__ import annotations

import collections
import math
import pathlib
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QByteArray, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QMenu,
                               QMessageBox, QSizePolicy, QVBoxLayout, QWidget)

from core import tactile_models as tm
from drivers.gw_tactile import ORIENTATIONS, orient, orientation_name, taxel_cells
from gui import theme
from gui.theme import C

POS, NEG = (229, 72, 77), (47, 111, 222)          # GW_Tactile Monitor와 같은 끝 색 (+ 빨강, − 파랑)
VIEWS = ("dc", "diff", "raw", "force", "depth")
ZERO_FRAMES = 8
SLIP_HOLD_S = 0.6                                  # 짧은 slip 경보도 이만큼 보인다 (Slip_detection_realtime GUI와 같음)
SLIP_GAP_S = 0.25                                  # 프레임이 이만큼 끊기면 slip 창을 비우고 다시 채운다
SR_MAX_FRAMES = 240                                # 초해상: 한 번에 계산하는 최대 프레임 (창을 오래 가려 두었을 때)
SR_RANGE_FLOOR_UM = 100.0                          # Depth 보기 Auto 범위의 최솟값 (0.1 mm 미만은 헛 접촉일 수 있음)
MODEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "assets" / "ref_models"


def heat(t: float):
    """t = −1 … +1 → (배경, 글자). 0 = 흰색."""
    if t != t:
        return QColor(C["subtle"]), QColor(C["faint"])
    t = max(-1.0, min(1.0, t))
    a = abs(t)
    c = POS if t > 0 else NEG
    bg = QColor(*(int(255 + (x - 255) * a) for x in c))
    return bg, QColor("#ffffff" if a > 0.62 else C["text"])


class TaxelGrid(QWidget):
    """4×4 칸. 창 크기에 맞춰 정사각형으로 그린다. 칸을 누르면 picked(탁셀 번호 1 … 16)."""
    picked = Signal(int)

    def __init__(self, n: int = 4):
        super().__init__()
        self.n = n
        self.vals = [math.nan] * (n * n)            # 칸에 적을 값
        self.frac = [math.nan] * (n * n)            # 색 (−1 … +1)
        self.fmt = "{:+.1f}"
        self.cells = []                              # 탁셀마다 (모니터 r, c, 칩, 채널)
        self.bus = None
        self.current: Optional[int] = None           # 지금 재는 탁셀 (1 …)
        self.sub: Optional[dict] = None              # 8×8 보기: vals · frac · mask · fmt (화면 칸 순서 I·8 + J)
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)

    def _geom(self):
        side = min(self.width(), self.height()) - 4
        gap = max(3.0, side * 0.012)
        cell = (side - gap * (self.n - 1)) / self.n
        x0 = (self.width() - side) / 2
        y0 = (self.height() - side) / 2
        return x0, y0, cell, gap

    def cell_rect(self, k: int) -> QRectF:
        x0, y0, cell, gap = self._geom()
        r, c = divmod(k, self.n)
        return QRectF(x0 + c * (cell + gap), y0 + r * (cell + gap), cell, cell)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        _, _, cell, _ = self._geom()
        f_val = QFont(theme.FONT)
        f_val.setPixelSize(max(9, int(cell * 0.2)))
        f_val.setBold(True)
        f_small = QFont(theme.FONT)
        f_small.setPixelSize(max(8, int(cell * 0.105)))
        for k in range(self.n * self.n):
            rc = self.cell_rect(k)
            if self.sub is not None:
                self._paint_sub(p, k, rc, cell, f_small)
                continue
            bg, fg = heat(self.frac[k])
            p.setPen(QPen(QColor(C["border_strong"]), 1))
            p.setBrush(bg)
            p.drawRoundedRect(rc, cell * 0.06, cell * 0.06)
            if self.current == k + 1:                # 지금 재는 탁셀
                p.setPen(QPen(QColor(C["accent"]), max(3.0, cell * 0.045)))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(rc.adjusted(1.5, 1.5, -1.5, -1.5), cell * 0.06, cell * 0.06)
            v = self.vals[k]
            p.setPen(fg)
            p.setFont(f_val)
            p.drawText(rc, Qt.AlignCenter, "—" if v != v else self.fmt.format(v))
            p.setFont(f_small)
            pad = cell * 0.07
            inner = rc.adjusted(pad, pad * 0.6, -pad, -pad * 0.6)
            p.drawText(inner, Qt.AlignLeft | Qt.AlignTop, f"T{k + 1}")
            if k < len(self.cells) and self.cells[k]:
                r, c, addr, ch = self.cells[k]
                sub = (f"T{self.bus} " if self.bus else "") + f"r{r}c{c} · {addr:02X}/{ch}"
                p.setPen(fg if fg.name() == "#ffffff" else QColor(C["muted"]))
                p.drawText(inner, Qt.AlignHCenter | Qt.AlignBottom, sub)
        p.end()

    def _paint_sub(self, p: QPainter, k: int, rc: QRectF, cell: float, f_small: QFont):
        """초해상 보기: 탁셀 칸 하나를 2×2로 나눠 칸마다 깊이를 칠하고, 접촉 칸의 바깥 경계를 주황으로 긋는다."""
        s = self.sub
        r0, c0 = divmod(k, self.n)
        half = rc.width() / 2
        p.setPen(QPen(QColor(C["border_strong"]), 1))
        p.setBrush(QColor(C["card"]))
        p.drawRoundedRect(rc, cell * 0.06, cell * 0.06)
        f_val = QFont(theme.FONT)
        f_val.setPixelSize(max(8, int(cell * 0.14)))
        f_val.setBold(True)
        m = s["mask"]
        inside = lambda i, j: 0 <= i < 8 and 0 <= j < 8 and bool(m[i * 8 + j])
        edge = QPen(QColor(C["warn_fill"]), max(2.5, cell * 0.035))
        for a in range(2):
            for b in range(2):
                i, j = 2 * r0 + a, 2 * c0 + b
                q = i * 8 + j
                box = QRectF(rc.x() + b * half, rc.y() + a * half, half, half).adjusted(1.5, 1.5, -1.5, -1.5)
                bg, fg = heat(-s["frac"][q])                 # 깊이 ≥ 0 → 흰색 … 파랑 (tactile_sr 뷰어와 같은 쪽)
                p.setPen(Qt.NoPen)
                p.setBrush(bg)
                p.drawRect(box)
                v = s["vals"][q]
                p.setPen(QColor(C["faint"]) if v != v or abs(v) < 0.5 else fg)   # 0은 흐리게 (닿은 칸이 눈에 띄게)
                p.setFont(f_val)
                p.drawText(box, Qt.AlignCenter, "—" if v != v else s["fmt"].format(v))
                if inside(i, j):
                    p.setPen(edge)
                    for di, dj, a0, a1 in ((-1, 0, box.topLeft(), box.topRight()),
                                           (1, 0, box.bottomLeft(), box.bottomRight()),
                                           (0, -1, box.topLeft(), box.bottomLeft()),
                                           (0, 1, box.topRight(), box.bottomRight())):
                        if not inside(i + di, j + dj):
                            p.drawLine(a0, a1)
        if self.current == k + 1:
            p.setPen(QPen(QColor(C["accent"]), max(3.0, cell * 0.045)))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(rc.adjusted(1.5, 1.5, -1.5, -1.5), cell * 0.06, cell * 0.06)
        p.setFont(f_small)
        dark = heat(-s["frac"][2 * r0 * 8 + 2 * c0])[1].name() == "#ffffff"   # 왼쪽 위 칸이 진하면 흰 글자
        p.setPen(QColor("#ffffff" if dark else C["muted"]))
        pad = cell * 0.04
        p.drawText(rc.adjusted(pad, pad * 0.4, -pad, -pad), Qt.AlignLeft | Qt.AlignTop, f"T{k + 1}")

    def mousePressEvent(self, ev):
        pos = ev.position()
        for k in range(self.n * self.n):
            if self.cell_rect(k).contains(pos):
                self.picked.emit(k + 1)
                return


class Legend(QWidget):
    def __init__(self):
        super().__init__()
        self.rng, self.unit = 1.0, "%"
        self.signed = True                           # False: 0 … rng (Depth 보기, 흰색 … 파랑)
        self.setFixedHeight(30)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        bar = QRectF(8, 2, w - 16, 10)
        g = QLinearGradient(bar.topLeft(), bar.topRight())
        for i in range(11):
            g.setColorAt(i / 10, heat(-1 + 2 * i / 10 if self.signed else -i / 10)[0])
        p.setPen(QPen(QColor(C["border_strong"]), 1))
        p.setBrush(g)
        p.drawRoundedRect(bar, 3, 3)
        f = QFont(theme.FONT)
        f.setPixelSize(11)
        p.setFont(f)
        p.setPen(QColor(C["muted"]))
        if self.signed:
            txt = lambda v: f"{v:+.3g} {self.unit}".strip()
            lo, mid, hi = txt(-self.rng), f"0 {self.unit}".strip(), txt(self.rng)
        else:
            txt = lambda v: f"{v:.3g} {self.unit}".strip()
            lo, mid, hi = f"0 {self.unit}".strip(), txt(self.rng / 2), txt(self.rng)
        p.drawText(QRectF(8, 14, w / 3, 14), Qt.AlignLeft, lo)
        p.drawText(QRectF(w / 3, 14, w / 3, 14), Qt.AlignHCenter, mid)
        p.drawText(QRectF(w * 2 / 3 - 8, 14, w / 3, 14), Qt.AlignRight, hi)
        p.end()


class SensorWindow(QWidget):
    """메인 창에 딸린 떠 있는 창(Qt.Tool): 따로 옮기고 크기를 바꾼다. 메인 창 위에 늘 보이고, 메인 창이 닫히면 같이 닫힌다.

    Qt.Window로 두면 X11(GNOME)에서 WM_TRANSIENT_FOR가 붙지 않아 최대화된 메인 창 뒤로 숨었다 (Qt xcb는 Dialog · Tool
    같은 종류에만 붙인다). Tool은 작업 표시줄에 따로 나오지 않으므로 다시 열 때는 메인 창의 'Taxels ↗'를 쓴다."""

    def __init__(self, parent, settings, rig, mock: bool, on_pick: Optional[Callable[[int], None]] = None):
        super().__init__(parent, Qt.Tool | Qt.WindowTitleHint | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint)
        self.settings, self.rig, self.mock = settings, rig, mock
        self.on_pick = on_pick
        self.on_layout_change: Optional[Callable[[], None]] = None   # 보드 · 방향이 바뀌면 (메인 창 그래프의 C₀를 버림)
        self.setWindowTitle("CapChar — Taxels")
        self.setObjectName("root")
        self.base: Optional[np.ndarray] = None       # Δ의 기준 (표시용)
        self._zero_t: Optional[float] = None         # 이 시각 뒤 ZERO_FRAMES 프레임 평균으로 기준을 잡는다
        self._status: dict = {}
        self._key = None                             # 상태 중 버튼에 영향을 주는 값 (바뀔 때만 다시 맞춘다)
        self._busy = False
        self.force_model: Optional[tm.ForceModel] = None
        self.slip: Optional[tm.SlipDetector] = None
        self.slip_result: Optional[dict] = None      # 마지막 판정
        self.slip_alarms = 0                         # 불러온 뒤 slip 경보 수
        self._slip_t: Optional[float] = None         # slip 판정기에 넣은 마지막 프레임 시각
        self._slip_hold = -1e9                       # 이 시각까지 SLIP으로 보인다
        self._zero_frames: Optional[np.ndarray] = None   # 영점을 잡은 프레임 (탁셀 순서)
        self._order = np.arange(16)                  # 탁셀 순서 → 모니터 칸 순서 (모델 입력)
        self._inv = np.arange(16)                    # 모니터 칸 순서 → 탁셀 순서
        self._model_errors: list = []                # 켤 때 저장된 모델을 못 읽은 이유
        self.sr: Optional[tm.SuperRes] = None
        self.sr_result: Optional[dict] = None        # 마지막 8×8 지도 (depth, contact: 모니터 방향)
        self._sr_t: Optional[float] = None           # 초해상에 넣은 마지막 프레임 시각
        self._sr_hist = collections.deque()          # (시각, 최대 깊이 mm): Depth 보기 Auto 범위
        self._sub_perm = np.arange(64)               # 화면 8×8 칸 → 모델 출력 칸 (Orientation)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.chip = theme.chip("Sensor", "idle")
        top.addWidget(self.chip)
        self.lbl_status = theme.elided("", "hint")
        top.addWidget(self.lbl_status, 1)
        lay.addLayout(top)

        row = QHBoxLayout()
        row.setSpacing(8)
        seg, self.view_grp, self._seg_view = theme.segmented(["ΔC/C₀ %", "Δ raw", "Raw", "Force N", "Depth µm"])
        self._seg_view[0].setToolTip("Change from the zero, relative to the zero value")
        self._seg_view[1].setToolTip("Raw minus the zero (chip counts; pF on the simulated sensor)")
        self._seg_view[2].setToolTip("Raw value as the chip sends it (colour still shows the change from the zero)")
        self._seg_view[3].setEnabled(False)
        self._seg_view[4].setEnabled(False)
        view = str(settings.value("taxel_win/view", "dc"))
        self._seg_view[VIEWS.index(view) if view in VIEWS[:3] else 0].setChecked(True)
        self.view_grp.idClicked.connect(lambda i: (settings.setValue("taxel_win/view", VIEWS[i]), self._redraw()))
        row.addWidget(seg)
        row.addSpacing(6)
        row.addWidget(theme.label("Range ±", "kvKey"))
        self.sp_range = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=1e9, singleStep=1.0)
        self.sp_range.setToolTip("Colour range. Auto: the largest change in the last 2 s")
        self.sp_range.setValue(float(settings.value("taxel_win/range", 20.0)))
        self.sp_range.valueChanged.connect(lambda v: settings.setValue("taxel_win/range", v))
        row.addWidget(self.sp_range)
        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setChecked(settings.value("taxel_win/auto_range", True, type=bool))
        self.chk_auto.toggled.connect(lambda on: (settings.setValue("taxel_win/auto_range", on),
                                                  self.sp_range.setEnabled(not on)))
        self.sp_range.setEnabled(not self.chk_auto.isChecked())
        row.addWidget(self.chk_auto)
        row.addStretch(1)
        self.btn_zero = theme.button("Zero", tip=f"Use the average of the next {ZERO_FRAMES} frames as the zero "
                                                  "(display only; cap.csv keeps the raw values)")
        self.btn_zero.clicked.connect(self.request_zero)
        row.addWidget(self.btn_zero)
        lay.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(theme.label("Board", "kvKey"))
        self.cmb_bus = QComboBox()
        self.cmb_bus.addItems(["Tactile 1 (bus 1)", "Tactile 2 (bus 2)"])
        self.cmb_bus.setToolTip("Which sensor board is measured and saved to cap.csv. Not while logging.")
        self.cmb_bus.activated.connect(self._set_bus)
        row.addWidget(self.cmb_bus)
        row.addWidget(theme.label("Orientation", "kvKey"))
        self.cmb_orient = QComboBox()
        for rot, mir in ORIENTATIONS:
            self.cmb_orient.addItem(orientation_name(rot, mir)[0].upper() + orientation_name(rot, mir)[1:])
        self.cmb_orient.setToolTip("How the monitor's heatmap maps to CapChar taxel numbers (taxel 1 = top-left here, "
                                   "1 → 4 along u, 1 → 13 along v). Press taxel 1 with the robot and turn this until T1 "
                                   "changes. Not while logging.")
        self.cmb_orient.activated.connect(self._set_orient)
        for cb, n in ((self.cmb_bus, 10), (self.cmb_orient, 12)):   # 긴 이름이 창의 최소 폭을 키우지 않게 (펼치면 다 보임)
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(n)
            cb.view().setMinimumWidth(cb.view().sizeHintForColumn(0) + 24)
        row.addWidget(self.cmb_orient, 1)
        self.btn_reconnect = theme.button("Reconnect", tip="Find the sensor host again (after plugging in the USB cable, "
                                                           "or closing GW_Tactile Monitor)")
        self.btn_reconnect.clicked.connect(self._reconnect)
        row.addWidget(self.btn_reconnect)
        lay.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(theme.label("Model", "kvKey"))
        self.lbl_models = theme.elided("None loaded", "hint")
        row.addWidget(self.lbl_models, 1)
        self.btn_model = theme.button("Load model ▾", tip="Load a force calibration (Cap2Force coefficient CSV), a "
                                                          "slip detector (.pt from train_nn.py, or a folder of them "
                                                          "= ensemble) or a 4×4 → 8×8 super-resolution model "
                                                          "(tactile_sr .pt). Recorded in meta.json.")
        menu = QMenu(self.btn_model)
        menu.addAction("Force calibration (Cap2Force .csv)…", lambda: self._pick_model("force"))
        menu.addAction("Slip detector (one .pt)…", lambda: self._pick_model("slip"))
        menu.addAction("Slip detector ensemble (folder of .pt)…", lambda: self._pick_model("slip_dir"))
        menu.addAction("Super-resolution 8×8 (tactile_sr .pt)…", lambda: self._pick_model("sr"))
        menu.addSeparator()
        self.act_unload_force = menu.addAction("Remove force model", lambda: self.unload_model("force"))
        self.act_unload_slip = menu.addAction("Remove slip detector", lambda: self.unload_model("slip"))
        self.act_unload_sr = menu.addAction("Remove super-resolution", lambda: self.unload_model("sr"))
        self.btn_model.setMenu(menu)
        self.btn_model.setStyleSheet("QPushButton::menu-indicator { image: none; width: 0px; }")   # 글자에 ▾가 있다
        row.addWidget(self.btn_model)
        lay.addLayout(row)

        self.grid = TaxelGrid()
        self.grid.picked.connect(self._picked)
        lay.addWidget(self.grid, 1)
        self.model_row = QWidget()
        row = QHBoxLayout(self.model_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.chip_slip = theme.chip("IDLE", "idle")
        self.chip_slip.setToolTip("Slip detector: IDLE = no contact, CONTACT = touching without slip (or not decided "
                                  "yet), SLIP = slip alarm (held for at least 0.6 s)")
        row.addWidget(self.chip_slip)
        self.lbl_slip = theme.elided("", "hint")
        row.addWidget(self.lbl_slip, 1)
        self.lbl_total = theme.label("", "kvVal")
        self.lbl_total.setToolTip("Sum of the 16 taxel forces from the force calibration")
        row.addWidget(self.lbl_total)
        lay.addWidget(self.model_row)
        self.sr_row = QWidget()
        row = QHBoxLayout(self.sr_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.lbl_sr = theme.elided("", "hint")
        row.addWidget(self.lbl_sr, 1)
        self.chk_sr_drift = QCheckBox("Follow drift")
        self.chk_sr_drift.setToolTip("8×8: take the baseline again whenever nothing touches for 0.3 s (as the tactile_sr "
                                     "package does offline). Off = keep the zero until you press Zero.")
        self.chk_sr_drift.setChecked(settings.value("taxel_win/sr_follow_drift", True, type=bool))
        self.chk_sr_drift.toggled.connect(self._set_sr_drift)
        row.addWidget(self.chk_sr_drift)
        lay.addWidget(self.sr_row)
        self.legend = Legend()
        lay.addWidget(self.legend)
        row = QHBoxLayout()
        self.chk_bias = QCheckBox("Zero before each taxel")
        self.chk_bias.setToolTip("During a run, take the zero again while the indenter is in the air above each taxel "
                                 "(when the load cell is zeroed)")
        self.chk_bias.setChecked(settings.value("taxel_win/zero_at_bias", True, type=bool))
        self.chk_bias.toggled.connect(lambda on: settings.setValue("taxel_win/zero_at_bias", on))
        row.addWidget(self.chk_bias)
        self.chk_top = QCheckBox("Keep on top")
        self.chk_top.setChecked(settings.value("taxel_win/on_top", False, type=bool))
        self.chk_top.toggled.connect(self._on_top)
        row.addWidget(self.chk_top)
        row.addStretch(1)
        self.lbl_zero = theme.label("", "hint")
        row.addWidget(self.lbl_zero)
        lay.addLayout(row)
        lay.addWidget(theme.label("Click a taxel to plot it in the main window (Signals). Blue outline = taxel being "
                                  "measured.", "hint", wrap=True))
        if self.chk_top.isChecked():
            self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        geo = settings.value("taxel_win/geometry", None)
        if isinstance(geo, QByteArray) and not geo.isEmpty():
            self.restoreGeometry(geo)
        else:
            self.resize(520, 640)
        self._sync_controls()
        self._load_saved_models()

    # ── 설정 ─────────────────────────────────────────────────────
    def _on_top(self, on: bool):
        self.settings.setValue("taxel_win/on_top", on)
        vis = self.isVisible()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, on)
        if vis:
            self.show()

    def _reply(self, what: str):
        def cb(ok, val):
            self._busy = False
            if ok and isinstance(val, dict):
                self._status = val
                self._sync_controls()
                self._relayout()
            elif not ok:
                self.lbl_status.setText(f"{what}: {val}")
                self._sync_controls()
        return cb

    def _set_bus(self, i: int):
        self._busy = True
        self.rig.call("cap_set", cb=self._reply("Board"), bus=i + 1)
        self.settings.setValue("taxel_win/bus", i + 1)

    def _set_orient(self, i: int):
        rot, mir = ORIENTATIONS[i]
        self._busy = True
        self.rig.call("cap_set", cb=self._reply("Orientation"), rot=rot, mirror=mir)
        self.settings.setValue("taxel_win/orientation", i)

    def _reconnect(self):
        self.rig.call("cap_connect", cb=lambda ok, val: None if ok else self.lbl_status.setText(f"Reconnect: {val}"))
        self.lbl_status.setText("Connecting to the sensor host…")
        self._relayout()

    def _relayout(self):
        """탁셀 순서가 바뀜: 예전 순서로 잡은 영점은 버리고, 바뀐 뒤 프레임으로 다시 잡는다."""
        self.base = None
        self._zero_frames = None
        if self.slip is not None:
            self.slip.base = None
            self.slip.restart()
        if self.sr is not None:
            self.sr.base = None
            self.sr_result = None
        self._zero_t = self.rig.t_now + 0.15             # 텔레메트리로 늦게 오는 바뀌기 전 프레임은 건너뛴다
        self.lbl_zero.setText("zeroing…")
        if self.on_layout_change:
            self.on_layout_change()

    def apply_saved(self, status: dict):
        """켤 때: Taxels 창에서 마지막으로 고른 보드 · 방향을 장치에 보낸다 (기록 중이 아닐 때)."""
        if status.get("source") != "GW_Tactile" or not status.get("connected"):
            return
        kw = {}
        bus = self.settings.value("taxel_win/bus", None)
        if bus is not None and int(bus) != status.get("bus") and status.get("chips", {}).get(int(bus)):
            kw["bus"] = int(bus)
        o = self.settings.value("taxel_win/orientation", None)
        if o is not None and 0 <= int(o) < len(ORIENTATIONS):
            rot, mir = ORIENTATIONS[int(o)]
            if (rot, mir) != (status.get("rot"), status.get("mirror")):
                kw.update(rot=rot, mirror=mir)
        if kw:
            self.rig.call("cap_set", cb=self._reply("Saved taxel settings"), **kw)

    def _sync_controls(self):
        st = self._status
        logging = bool((self.rig.log or {}).get("recording"))
        gw = st.get("source") == "GW_Tactile"              # 가짜 Cap(pF)은 배치가 정해져 있다
        live = bool(st.get("connected")) and gw
        chips = st.get("chips") or {}
        for i in range(2):
            item = self.cmb_bus.model().item(i)
            n = len(chips.get(i + 1, []))
            item.setEnabled(n > 0)
            item.setText(f"Tactile {i + 1} (bus {i + 1}) · {n} chip{'s' if n != 1 else ''}")
        if st.get("bus") in (1, 2) and self.cmb_bus.currentIndex() != st["bus"] - 1:
            self.cmb_bus.setCurrentIndex(st["bus"] - 1)
        k = ORIENTATIONS.index((st.get("rot", 0), bool(st.get("mirror", False)))) if (st.get("rot", 0), bool(
            st.get("mirror", False))) in ORIENTATIONS else 0
        if self.cmb_orient.currentIndex() != k:
            self.cmb_orient.setCurrentIndex(k)
        for w, tip in ((self.cmb_bus, "Which sensor board is measured and saved to cap.csv"),
                       (self.cmb_orient, "How the monitor's heatmap maps to CapChar taxel numbers (taxel 1 = top-left "
                                         "here, 1 → 4 along u, 1 → 13 along v). Press taxel 1 with the robot and turn "
                                         "this until T1 changes")):
            w.setEnabled(live and not logging and not self._busy)
            w.setToolTip(tip + (". Stop CSV logging to change this." if logging else
                                "." if gw else ". The simulated sensor has a fixed layout."))
        self.btn_reconnect.setEnabled(gw and not logging)

    # ── 영점 ─────────────────────────────────────────────────────
    def request_zero(self):
        self._zero_t = self.rig.t_now
        self.lbl_zero.setText("zeroing…")

    def zero_at_bias(self):
        if self.chk_bias.isChecked():
            self.request_zero()

    def _try_zero(self, cap):
        if self._zero_t is None:
            if self.base is None and len(cap) >= ZERO_FRAMES:
                self._zero_t = cap[-1][0] - 1e9                         # 처음 받은 프레임들로 자동
            else:
                return
        new = [v for (t, v) in cap if t > self._zero_t]
        if len(new) >= ZERO_FRAMES:
            self._zero_frames = np.array(new[:ZERO_FRAMES], float)
            self.base = np.nanmean(self._zero_frames, axis=0)
            self._zero_t = None
            self.lbl_zero.setText("zero set")
            self._slip_baseline()
            self._sr_baseline()

    # ── 그리기 (메인 창 30 Hz) ───────────────────────────────────
    def refresh(self, cap, status: dict, current: Optional[int]):
        self._status = st = status or {}
        key = (st.get("connected"), st.get("bus"), st.get("rot"), st.get("mirror"), str(st.get("chips")),
               bool((self.rig.log or {}).get("recording")), self._busy)
        if key != self._key:
            self._key = key
            self._sync_controls()
        self.grid.current = current
        self._cap = cap
        self._order = tm.monitor_order(st.get("cells"))
        self._inv = np.argsort(self._order)
        self._sub_perm = self._sub_order(st.get("cells"))
        self._try_zero(cap)
        self._run_slip(cap)
        self._run_sr(cap)
        self._show_status(cap)
        self._show_models()
        self._redraw()

    def _show_status(self, cap):
        st = self._status
        now = self.rig.t_now
        live = bool(cap) and now - cap[-1][0] < 1.0
        if st.get("source") == "simulated":
            text = f"Simulated sensor · {st.get('fps', 10):g} fps · values in pF"
        elif st.get("connected"):
            bus = st.get("bus")
            n = len((st.get("chips") or {}).get(bus, []))
            text = (f"GW_Tactile · {st.get('port', '')} · {st.get('host', '')} · bus {bus} ({n} of 4 chips) · "
                    f"{st.get('fps', 0):.1f} fps · I2C {st.get('scan_us', 0) / 1000:.1f} ms")
            if st.get("error"):
                text += f" · {st['error']}"
        else:
            text = "Not connected: " + (st.get("error") or "waiting for the device process")
        if self.lbl_status.text() != text and not self._busy:
            self.lbl_status.setText(text)
        kind, word = ("ok", "Live") if live else (("bad", "Not connected") if not st.get("connected")
                                                    else ("warn", "No data"))
        theme.set_chip(self.chip, word, kind)

    def _redraw(self):
        cap = getattr(self, "_cap", None)
        g = self.grid
        g.cells = [tuple(x) for x in (self._status.get("cells") or [])]
        g.bus = self._status.get("bus")
        view = VIEWS[max(0, self.view_grp.checkedId())]
        if view == "depth" and self.sr is not None:
            self._redraw_depth()
            return
        g.sub = None
        self.legend.signed = True
        if not cap:
            g.vals = g.frac = [math.nan] * 16
            g.update()
            return
        v = np.array(cap[-1][1], float)
        base = self.base if self.base is not None and len(self.base) == len(v) else v
        d = v - base
        dc = np.where(base != 0, d / np.where(base != 0, base, 1) * 100.0, np.nan)
        if (view == "force" and self.force_model is None) or view == "depth":     # 모델을 뺀 뒤
            view = "dc"
        force = self.taxel_forces(d) if view == "force" else None
        shown = {"dc": dc, "diff": d, "raw": v, "force": force}[view]
        color_src = dc if view == "dc" else (force if view == "force" else d)
        if self.chk_auto.isChecked():               # 최근 2 s의 가장 큰 변화
            now = cap[-1][0]
            recent = np.array([x[1] for x in cap if x[0] > now - 2.0], float)
            rd = recent - base
            if view == "dc":
                rd = rd / np.where(base != 0, base, 1) * 100.0
            elif view == "force":
                rd = self.taxel_forces(rd)
            m = float(np.nanmax(np.abs(rd))) if np.isfinite(rd).any() else 0.0
            floor = {"dc": 1.0, "force": 0.05}.get(view) or (
                max(1e-3, float(np.nanmedian(np.abs(base))) * 0.01 if np.isfinite(base).any() else 1.0))
            rng = max(m * 1.1, floor)
        else:
            rng = self.sp_range.value()
        g.vals = list(shown)
        g.frac = list(color_src / rng)
        fin = v[np.isfinite(v)]
        whole = bool(len(fin)) and bool(np.all(fin == np.round(fin)))   # 실제 센서 raw = 정수, 가짜 = pF
        g.fmt = {"dc": "{:+.1f}", "diff": "{:+.0f}" if whole else "{:+.3f}", "raw": "{:.0f}" if whole else "{:.3f}",
                 "force": "{:+.2f}"}[view]
        self.legend.rng = rng
        self.legend.unit = {"dc": "%", "force": "N"}.get(view) or ("counts" if whole else "pF")
        self.legend.update()
        g.update()

    def _redraw_depth(self):
        """Depth µm 보기: 초해상 8×8 지도 (탁셀마다 2×2 칸). 접촉 칸 = 확률 > 0.5."""
        g, r = self.grid, self.sr_result
        if r is None:
            dep, mask = np.full(64, np.nan), np.zeros(64, bool)
        else:
            dep = r["depth"].reshape(-1)[self._sub_perm] * 1000.0
            mask = r["contact"].reshape(-1)[self._sub_perm] > 0.5
        if self.chk_auto.isChecked():               # 최근 2 s의 가장 깊은 칸
            m = max((d for _, d in self._sr_hist), default=0.0) * 1000.0
            rng = max(m * 1.1, SR_RANGE_FLOOR_UM)
        else:
            rng = self.sp_range.value()
        g.sub = dict(vals=list(dep), frac=list(dep / rng), mask=list(mask), fmt="{:.0f}")
        self.legend.signed = False
        self.legend.rng = rng
        self.legend.unit = "µm"
        self.legend.update()
        g.update()

    def _sub_order(self, cells) -> np.ndarray:
        """화면 8×8 칸 (I·8 + J) → 모델 출력 칸 (모니터 방향 i·8 + j). 탁셀 표가 어느 Orientation인지 찾아 같은 회전 ·
        뒤집기를 8×8에 한다. 표가 없으면 (가짜 Cap) 그대로."""
        cells = [tuple(c)[:2] if c else None for c in (cells or [])]
        for rot, mir in ORIENTATIONS:
            if len(cells) == 16 and cells == [tuple(c[:2]) for c in taxel_cells(rot, mir)]:
                perm = np.empty(64, int)
                for i in range(8):
                    for j in range(8):
                        a, b = orient(i, j, rot, mir, n=8)
                        perm[a * 8 + b] = i * 8 + j
                return perm
        return np.arange(64)

    # ── 모델 (Cap2Force · slip) ──────────────────────────────────
    def _pf(self) -> bool:
        """값이 이미 pF인지 (가짜 Cap). 실제 센서 · 가짜 GW 호스트는 칩 raw count."""
        return self._status.get("source") == "simulated"

    def taxel_forces(self, d) -> np.ndarray:
        """Δ (…, 16, 탁셀 순서; raw count 또는 가짜 Cap pF) → 탁셀마다 힘 [N] (탁셀 순서)."""
        d = np.asarray(d, float)
        dcap = d[..., self._order] * (1.0 if self._pf() else tm.COUNTS_TO_PF)
        return self.force_model.forces(dcap)[..., self._inv]

    def total_force(self) -> Optional[float]:
        cap = getattr(self, "_cap", None)
        if self.force_model is None or not cap or self.base is None:
            return None
        return float(np.nansum(self.taxel_forces(np.array(cap[-1][1], float) - self.base)))

    def load_model(self, path, kind: str = "") -> Optional[str]:
        """모델을 읽는다. kind = force | slip | sr (비우면 .csv = force, 나머지 = slip). 실패하면 이유(영어), 성공하면 None."""
        p = pathlib.Path(path)
        kind = kind or ("force" if p.suffix.lower() == ".csv" else "slip")
        try:
            if kind == "force":
                self.force_model = tm.load_force_csv(p)
            elif kind == "sr":
                self.sr = tm.load_sr(p)
                self.sr.track_air = self.chk_sr_drift.isChecked()
                self._sr_baseline()
            else:
                self.slip = tm.load_slip(p)
                self.slip_result, self.slip_alarms = None, 0
                self._slip_baseline()
        except tm.ModelError as e:
            return str(e)
        except OSError as e:
            return f"{p.name}: {e.strerror or e}"
        self.settings.setValue(f"taxel_win/{kind}_model", str(p.resolve()))
        self._model_errors = [m for m in self._model_errors if not m.startswith(kind)]
        self._models_changed()
        return None

    def unload_model(self, kind: str):
        if kind == "force":
            self.force_model = None
            if self.view_grp.checkedId() == VIEWS.index("force"):
                self._seg_view[0].click()
        elif kind == "sr":
            self.sr = self.sr_result = None
            if self.view_grp.checkedId() == VIEWS.index("depth"):
                self._seg_view[0].click()
        else:
            self.slip = self.slip_result = None
        self.settings.remove(f"taxel_win/{kind}_model")
        self._models_changed()

    def _pick_model(self, kind: str):
        start = str(self.settings.value("taxel_win/model_dir", "") or (MODEL_DIR if MODEL_DIR.is_dir() else ""))
        if kind == "slip_dir":
            path = QFileDialog.getExistingDirectory(self, "Choose a folder of slip-detector .pt files (ensemble)",
                                                    start)
        elif kind == "force":
            path, _ = QFileDialog.getOpenFileName(self, "Load force calibration", start,
                                                  "Cap2Force coefficients (*.csv)")
        elif kind == "sr":
            path, _ = QFileDialog.getOpenFileName(self, "Load super-resolution model", start,
                                                  "tactile_sr model, e.g. espcn_final.pt (*.pt)")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Load slip detector", start, "Slip detector checkpoint (*.pt)")
        if not path:
            return
        self.settings.setValue("taxel_win/model_dir", str(pathlib.Path(path).parent))
        err = self.load_model(path, "slip" if kind == "slip_dir" else kind)
        if err:
            QMessageBox.warning(self, "Load model", err)

    def _load_saved_models(self):
        """켤 때: 지난번에 불러온 모델을 다시 읽는다. 못 읽으면 창을 띄우지 않고 Model 줄에 이유를 보인다."""
        for kind in ("force", "slip", "sr"):
            path = self.settings.value(f"taxel_win/{kind}_model", "")
            if path:
                err = self.load_model(path, kind)
                if err:
                    self._model_errors.append(f"{kind}: {err}")
        self._models_changed()
        view = str(self.settings.value("taxel_win/view", ""))
        if (view == "force" and self.force_model is not None) or (view == "depth" and self.sr is not None):
            self._seg_view[VIEWS.index(view)].setChecked(True)

    def models_meta(self) -> dict:
        return {"force": self.force_model.meta() if self.force_model else None,
                "slip": self.slip.meta() if self.slip else None,
                "super_resolution": self.sr.meta() if self.sr else None}

    def _models_changed(self):
        fm = self.force_model
        self._seg_view[VIEWS.index("force")].setEnabled(fm is not None)
        self._seg_view[VIEWS.index("force")].setToolTip(
            "Force per taxel from the force calibration [N]" if fm else "Load a force calibration first (Load model)")
        self._seg_view[VIEWS.index("depth")].setEnabled(self.sr is not None)
        self._seg_view[VIEWS.index("depth")].setToolTip(
            "Indentation depth per 2.75 mm cell from the super-resolution model [µm]; orange outline = contact "
            "(probability over 0.5)" if self.sr else "Load a super-resolution model first (Load model)")
        self.act_unload_force.setEnabled(fm is not None)
        self.act_unload_slip.setEnabled(self.slip is not None)
        self.act_unload_sr.setEnabled(self.sr is not None)
        self.model_row.setVisible(fm is not None or self.slip is not None)
        self.chip_slip.setVisible(self.slip is not None)
        self.lbl_slip.setVisible(self.slip is not None)
        self.sr_row.setVisible(self.sr is not None)
        parts = []
        if fm:
            parts.append(f"Force: {fm.name} (T{fm.board}" + (", single-taxel fit)" if fm.single_taxel else ")"))
        if self.slip:
            parts.append(f"Slip: {self.slip.name}")
        if self.sr:
            parts.append(f"8×8: {self.sr.name} ({self.sr.arch_name})")
        parts += [f"Saved {e.split(':', 1)[0]} model not loaded:{e.split(':', 1)[1]}" for e in self._model_errors]
        self.lbl_models.setText(" · ".join(parts) or "None loaded")
        self.rig.call("update_meta", tactile_models=self.models_meta())
        self._show_models()

    def _slip_baseline(self):
        """slip 판정기의 정지 레벨 = 이 창의 영점 프레임 (모니터 칸 순서). 영점이 없으면 잡힐 때까지 판정하지 않는다."""
        if self.slip is None:
            return
        z = self._zero_frames
        if z is not None and z.shape[1:] == (16,) and np.isfinite(z).all():
            self.slip.set_baseline(z[:, self._order])
        else:
            self.slip.base = None
        self.slip.restart()
        self.slip_result = None                      # 새 창이 찰 때까지 'Filling …'
        self._slip_t = None

    def _run_slip(self, cap):
        """지난번 뒤로 들어온 프레임을 slip 판정기에 차례로 넣는다."""
        det = self.slip
        if det is None or not cap or det.base is None:
            return
        if self._slip_t is None:                     # 영점 뒤 프레임부터
            self._slip_t = cap[-1][0]
            return
        new = []
        for t, v in reversed(cap):
            if t <= self._slip_t:
                break
            new.append((t, v))
        if not new:
            return
        new.reverse()
        if new[0][0] - self._slip_t > SLIP_GAP_S:    # 끊김 (창을 닫아 두었거나 telemetry가 밀림): 창을 다시 채운다
            det.restart()
            new = new[-(det.win + 1):]
        self._slip_t = new[-1][0]
        x = np.array([v for _, v in new], float)[:, self._order]
        if not np.isfinite(x).all():                 # 칩이 빠진 칸이 있으면 판정하지 않는다
            det.restart()
            self.slip_result = None
            return
        for (t, _), r in zip(new, det.push_many(x)):
            if r is None:
                continue
            self.slip_result = r
            if r["onset"]:
                self.slip_alarms += 1
            if r["state"] == "slip":
                self._slip_hold = t + SLIP_HOLD_S

    def _sr_counts(self, x) -> np.ndarray:
        """초해상 입력 단위 = 칩 raw count. 가짜 Cap은 pF라서 count로 바꾼다 (Cap2Force와 같은 2.1 / 2²⁰ pF/count)."""
        x = np.asarray(x, float)
        return x / tm.COUNTS_TO_PF if self._pf() else x

    def _sr_baseline(self):
        """초해상 기준선 = 이 창의 영점 프레임의 중앙값 (모니터 칸 순서). 영점이 없으면 잡힐 때까지 계산하지 않는다."""
        if self.sr is None:
            return
        z = self._zero_frames
        if z is not None and z.shape[1:] == (16,) and np.isfinite(z).all():
            self.sr.set_baseline(self._sr_counts(z[:, self._order]))
        else:
            self.sr.base = None
        self.sr_result = None
        self._sr_t = None
        self._sr_hist.clear()

    def _set_sr_drift(self, on: bool):
        self.settings.setValue("taxel_win/sr_follow_drift", on)
        if self.sr is not None:
            self.sr.track_air = on
            self._sr_baseline()                      # 끄면 영점으로 돌아간다
            self.rig.call("update_meta", tactile_models=self.models_meta())

    def _run_sr(self, cap):
        """지난번 뒤로 들어온 프레임을 초해상에 넣는다 (한 번에 계산). 화면에는 마지막 지도만 보인다."""
        sr = self.sr
        if sr is None or not cap or sr.base is None:
            return
        if self._sr_t is None:                       # 영점 뒤 프레임부터
            self._sr_t = cap[-1][0]
            return
        new = []
        for t, v in reversed(cap):
            if t <= self._sr_t or len(new) >= SR_MAX_FRAMES:
                break
            new.append((t, v))
        if not new:
            return
        new.reverse()
        if new[0][0] - self._sr_t > SLIP_GAP_S:      # 끊김: 글리치 제거 버퍼를 다시 채운다
            sr.restart()
        self._sr_t = new[-1][0]
        x = np.array([v for _, v in new], float)[:, self._order]
        if not np.isfinite(x).all():                 # 칩이 빠진 칸이 있으면 계산하지 않는다
            sr.restart()
            self.sr_result = None
            return
        for (t, _), r in zip(new, sr.push_many(self._sr_counts(x), [t for t, _ in new])):
            if r is not None:
                self.sr_result = r
                self._sr_hist.append((t, float(r["depth"].max())))
        while self._sr_hist and self._sr_hist[0][0] < self._sr_t - 2.0:
            self._sr_hist.popleft()

    def _show_sr(self):
        sr, r = self.sr, self.sr_result
        if sr is None:
            return
        if sr.base is None:
            text = "8×8 super-resolution waits for the zero"
        elif r is None:
            text = "8×8 super-resolution: starting…"
        else:
            s = tm.sr_summary(r["depth"], r["contact"])
            um = s["max_depth_mm"] * 1000.0
            if s["reliable"]:
                text = f"8×8: contact · {s['n_cells']} cells ({s['area_mm2']:.0f} mm²) · deepest {um:.0f} µm"
            elif s["n_cells"]:
                text = (f"8×8: {s['n_cells']} shallow cells under 0.1 mm (may be false contact) · "
                        f"deepest {um:.0f} µm")
            else:
                text = f"8×8: no contact · deepest {um:.0f} µm"
        if self._pf():
            text = "Simulated pF sensor: not meaningful · " + text
        if self.lbl_sr.text() != text:
            self.lbl_sr.setText(text)

    def _show_models(self):
        f = self.total_force()
        self.lbl_total.setText("" if self.force_model is None else ("Σ — N" if f is None else f"Σ {f:+.2f} N"))
        self._show_sr()
        det = self.slip
        if det is None:
            return
        r = self.slip_result
        if det.base is None:
            word, kind, text = "IDLE", "idle", "Slip detector waits for the zero"
        elif r is None:
            word, kind, text = "IDLE", "idle", f"Filling the {det.win / det.fs:.1f} s window…"
        else:
            p = r["p"]
            slip = r["state"] == "slip" or (self._slip_t or 0.0) < self._slip_hold
            word, kind = ("SLIP", "bad") if slip else (("CONTACT", "info") if r["state"] == "contact" else ("IDLE", "idle"))
            text = (f"P(slip) {p[2]:.2f} · P(stable) {p[1]:.2f}"
                    + (f" · contact {r['t_contact']:.2f} s" if r["state"] != "idle" else "")
                    + f" · {self.slip_alarms} slip alarm{'s' if self.slip_alarms != 1 else ''}")
        fps = float(self._status.get("fps") or 0.0)
        if fps and abs(fps - det.fs) > 0.25 * det.fs:
            text = f"Model expects ~{det.fs:.0f} fps, sensor gives {fps:.0f} fps: not meaningful · " + text
        theme.set_chip(self.chip_slip, word, kind)
        if self.lbl_slip.text() != text:
            self.lbl_slip.setText(text)

    def _picked(self, taxel: int):
        if self.on_pick:
            self.on_pick(taxel)

    def save_state(self):
        self.settings.setValue("taxel_win/geometry", self.saveGeometry())

    def closeEvent(self, ev):
        self.save_state()
        self.settings.setValue("taxel_win/open", False)
        super().closeEvent(ev)

    def showEvent(self, ev):
        # 메인 창의 딸린 창(transient): 최대화된 메인 창이 앞으로 와도 이 창이 그 위에 남는다. 창이 화면에 뜨기 전에 붙이고,
        # Keep on top을 바꾸면 창을 새로 만들므로 매번 다시 붙인다.
        p = self.parentWidget()
        h = self.windowHandle()
        if p is not None and h is not None and p.windowHandle() is not None and h.transientParent() is not p.windowHandle():
            h.setTransientParent(p.windowHandle())
        super().showEvent(ev)
        self.settings.setValue("taxel_win/open", True)
