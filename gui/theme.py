"""CapChar GUI 디자인 토큰과 Qt 스타일시트.

색은 역할 이름으로만 쓴다 (C["accent"], C["danger"] …). 그래프 색은 dataviz 기본 팔레트의 범주 1번(파랑)과
3번(청록)을 쓰고, 상태색(정상·경고·위험)은 그래프 색과 겹치지 않게 따로 둔다.
"""

from __future__ import annotations

import sys

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPalette
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

C = {
    "bg": "#f3f4f6",          # 창 바탕
    "card": "#ffffff",
    "subtle": "#f7f8fa",      # 표 머리, 눌린 칸
    "border": "#e2e5ea",
    "border_strong": "#cfd4dc",
    "text": "#111827",
    "text2": "#4b5563",
    "muted": "#6b7280",
    "faint": "#9ca3af",
    "accent": "#2a78d6",
    "accent_hover": "#256abf",
    "accent_press": "#1c5cab",
    "accent_tint": "#e8f1fc",
    "danger": "#d93b3b",
    "danger_hover": "#c42f2f",
    "danger_press": "#a82525",
    "danger_tint": "#fdecec",
    "warn": "#b97a00",
    "warn_fill": "#eda100",
    "warn_tint": "#fdf3dc",
    "ok": "#1f8a4c",
    "ok_tint": "#e3f4ea",
    "series_force": "#2a78d6",   # 범주 1
    "series_cap": "#1baf7a",     # 범주 3
}
if sys.platform == "win32":
    FONT = "Segoe UI"
    MONO = "Cascadia Mono, Consolas, monospace"
else:                          # Ubuntu 기본 글꼴. 한글(원본 RFT 로그 등)은 fontconfig가 Noto Sans CJK로 대신 그린다
    FONT = "Ubuntu"
    MONO = "DejaVu Sans Mono, Ubuntu Mono, monospace"

QSS = f"""
* {{ font-family: "{FONT}"; font-size: 9.5pt; color: {C['text']}; }}
QMainWindow, QWidget#root {{ background: {C['bg']}; }}
QToolTip {{ background: {C['text']}; color: white; border: none; padding: 6px 8px; border-radius: 4px; }}

/* 머리 막대 */
QFrame#header {{ background: {C['card']}; border-bottom: 1px solid {C['border']}; }}
QLabel#appName {{ font-size: 15pt; font-weight: 700; letter-spacing: -0.3px; }}
QLabel#appSub {{ color: {C['muted']}; font-size: 9pt; }}

/* 카드 */
QFrame#card {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px; }}
QLabel#cardTitle {{ color: {C['muted']}; font-size: 8pt; font-weight: 700; letter-spacing: 0.8px; }}
QLabel#section {{ color: {C['text2']}; font-weight: 600; padding-top: 4px; }}
QLabel#hint {{ color: {C['muted']}; font-size: 8.5pt; }}
QLabel#mono {{ font-family: {MONO}; font-size: 9.5pt; }}
QLabel#metric {{ font-family: {MONO}; font-size: 22pt; font-weight: 600; letter-spacing: -0.5px; }}
QLabel#metricUnit {{ color: {C['muted']}; font-size: 11pt; }}
QLabel#kvKey {{ color: {C['muted']}; }}
QLabel#kvVal {{ font-family: {MONO}; }}
QLabel#good {{ color: {C['ok']}; font-weight: 600; }}
QLabel#bad {{ color: {C['danger']}; }}

/* 상태 칩 */
QLabel[chip] {{ border-radius: 11px; padding: 3px 10px; font-size: 8.5pt; font-weight: 600; }}
QLabel[compact="true"] {{ border-radius: 7px; padding: 1px 9px; }}
QLabel[chip="idle"] {{ background: {C['subtle']}; color: {C['muted']}; border: 1px solid {C['border']}; }}
QLabel[chip="ok"] {{ background: {C['ok_tint']}; color: {C['ok']}; }}
QLabel[chip="info"] {{ background: {C['accent_tint']}; color: {C['accent_press']}; }}
QLabel[chip="warn"] {{ background: {C['warn_tint']}; color: {C['warn']}; }}
QLabel[chip="bad"] {{ background: {C['danger_tint']}; color: {C['danger']}; }}
QLabel[chip="sim"] {{ background: #fff4d6; color: #8a5a00; border: 1px solid #f2d68a; letter-spacing: 0.6px; }}
QLabel[chip="hw"] {{ background: {C['text']}; color: white; letter-spacing: 0.6px; }}
QLabel#stateBadge {{ font-size: 10pt; font-weight: 700; padding: 5px 14px; border-radius: 14px; }}

/* 버튼 */
QPushButton {{ background: {C['card']}; border: 1px solid {C['border_strong']}; border-radius: 6px;
               padding: 5px 12px; min-height: 18px; color: {C['text']}; }}
QPushButton:hover {{ background: {C['subtle']}; border-color: {C['faint']}; }}
QPushButton:pressed {{ background: {C['border']}; }}
QPushButton:checked {{ background: {C['accent_tint']}; border-color: {C['accent']}; color: {C['accent_press']}; }}
QPushButton:disabled {{ color: {C['faint']}; background: {C['subtle']}; border-color: {C['border']}; }}
QPushButton[variant="primary"] {{ background: {C['accent']}; border: 1px solid {C['accent']}; color: white;
                                  font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {C['accent_hover']}; }}
QPushButton[variant="primary"]:pressed {{ background: {C['accent_press']}; }}
QPushButton[variant="primary"]:disabled {{ background: #a9c8ee; border-color: #a9c8ee; color: white; }}
QPushButton[variant="danger"] {{ background: {C['danger']}; border: 1px solid {C['danger']}; color: white;
                                 font-weight: 700; }}
QPushButton[variant="danger"]:hover {{ background: {C['danger_hover']}; }}
QPushButton[variant="danger"]:pressed {{ background: {C['danger_press']}; }}
QPushButton#stop {{ font-size: 13pt; letter-spacing: 1px; padding: 6px 22px; border-radius: 8px; }}
QPushButton[variant="ghost"] {{ background: transparent; border: 1px solid transparent; color: {C['text2']}; }}
QPushButton[variant="ghost"]:hover {{ background: {C['subtle']}; border-color: {C['border']}; }}
QPushButton[variant="ghost"]:disabled {{ background: transparent; border-color: transparent; color: {C['faint']}; }}
QPushButton[variant="rec"]:checked {{ background: {C['danger_tint']}; border-color: {C['danger']}; color: {C['danger']};
                                      font-weight: 600; }}
QPushButton[jog="1"] {{ font-family: {MONO}; font-weight: 600; min-width: 40px; min-height: 26px; padding: 4px 8px; }}

/* 구분 버튼 묶음 (segmented) */
QPushButton[seg] {{ border-radius: 0px; margin: 0px; padding: 5px 12px; background: {C['card']}; }}
QPushButton[seg="first"] {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; }}
QPushButton[seg="last"] {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px; }}
QPushButton[seg="only"] {{ border-radius: 6px; }}
QPushButton[seg]:checked {{ background: {C['accent']}; border-color: {C['accent']}; color: white; font-weight: 600; }}

/* 입력 */
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ background: {C['card']}; border: 1px solid {C['border_strong']};
    border-radius: 6px; padding: 4px 8px; min-height: 18px; selection-background-color: {C['accent']}; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{ border: 1px solid {C['accent']}; }}
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {{ color: {C['faint']}; background: {C['subtle']}; }}
QDoubleSpinBox::up-button, QSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::down-button {{ width: 16px;
    border: none; background: transparent; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{ border: 1px solid {C['border']}; selection-background-color: {C['accent_tint']};
    selection-color: {C['text']}; outline: 0; padding: 4px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {C['border_strong']};
    background: {C['card']}; }}
QCheckBox::indicator:checked {{ background: {C['accent']}; border-color: {C['accent']}; }}

/* 탭 */
QTabWidget::pane {{ border: none; background: transparent; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {C['muted']}; padding: 8px 12px; margin-right: 2px;
    border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {C['text']}; }}
QTabBar::tab:selected {{ color: {C['accent']}; border-bottom: 2px solid {C['accent']}; }}

/* 표 · 목록 */
QTableWidget {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 6px; gridline-color: transparent;
    selection-background-color: {C['accent_tint']}; selection-color: {C['text']}; alternate-background-color: #fafbfc; }}
QTableWidget::item {{ padding: 3px 6px; border-bottom: 1px solid #f0f1f4; }}
QHeaderView::section {{ background: {C['subtle']}; color: {C['muted']}; border: none; border-bottom: 1px solid {C['border']};
    padding: 5px 6px; font-size: 8.5pt; font-weight: 600; }}
QListWidget#log {{ background: #fbfbfc; border: 1px solid {C['border']}; border-radius: 6px; font-family: {MONO};
    font-size: 8.5pt; padding: 4px; }}
QListWidget#log::item {{ padding: 1px 2px; }}

/* 진행 막대 */
QProgressBar {{ background: {C['subtle']}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 3px; }}
QProgressBar[level="warn"]::chunk {{ background: {C['warn_fill']}; }}
QProgressBar[level="bad"]::chunk {{ background: {C['danger']}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {C['border_strong']}; border-radius: 3px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QSplitter::handle {{ background: transparent; width: 8px; }}
QStatusBar {{ background: {C['card']}; border-top: 1px solid {C['border']}; color: {C['muted']}; }}
QStatusBar QLabel {{ color: {C['muted']}; }}
QMessageBox QLabel {{ font-size: 9.5pt; }}
"""


def apply(app: QApplication):
    """앱 전체에 글꼴·팔레트·스타일시트를 한 번 적용한다."""
    if app is None or app.property("capcharTheme"):
        return
    app.setProperty("capcharTheme", True)
    # Ubuntu GNOME에서 GTK 파일 창이 이 앱 안에서는 그려지지 않아(화면만 어두워지고 멈춤) Qt 파일 창을 쓴다
    app.setAttribute(Qt.AA_DontUseNativeDialogs)
    app.setStyle("Fusion")
    f = QFont(FONT)
    f.setPointSizeF(9.5)
    app.setFont(f)
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(C["bg"]))
    pal.setColor(QPalette.Base, QColor(C["card"]))
    pal.setColor(QPalette.Text, QColor(C["text"]))
    pal.setColor(QPalette.Highlight, QColor(C["accent"]))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def restyle(w: QWidget):
    """동적 속성(chip, level …)을 바꾼 뒤 스타일을 다시 계산한다."""
    w.style().unpolish(w)
    w.style().polish(w)


def card(title: str = "", right: QWidget = None, spacing: int = 8):
    """흰 카드. (카드, 안쪽 세로 레이아웃)."""
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 12, 14, 14)
    lay.setSpacing(spacing)
    if title or right:
        h = QHBoxLayout()
        h.setSpacing(8)
        if title:
            t = QLabel(title.upper())
            t.setObjectName("cardTitle")
            h.addWidget(t)
        h.addStretch(1)
        if right is not None:
            h.addWidget(right)
        lay.addLayout(h)
    return f, lay


def label(text: str = "", kind: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if kind:
        lab.setObjectName(kind)
    lab.setWordWrap(wrap)
    return lab


class ElidedLabel(QLabel):
    """한 줄 라벨. 칸이 좁아지면 글을 '…'로 줄여 그리고(창이 깨지지 않게), 전체 글은 툴팁으로 보인다."""

    def __init__(self, text: str = "", kind: str = "", mode=Qt.ElideRight):
        super().__init__(text)
        if kind:
            self.setObjectName(kind)
        self._mode = mode
        self.setToolTip(text)

    def setText(self, text: str):
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, ev):
        p = QPainter(self)
        r = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, r.width())
        self.style().drawItemText(p, r, self.alignment() | Qt.AlignVCenter, self.palette(), self.isEnabled(), text,
                                  self.foregroundRole())


class FitScroll(QScrollArea):
    """내용을 보이는 칸에 맞춰 늘리고, 내용의 최소 크기보다 칸이 작아질 때만 스크롤 막대를 낸다.

    QScrollArea(widgetResizable)는 줄바꿈 라벨이 있으면 '선호 높이'로 내용을 키워서, 그래프처럼 선호 높이가 큰
    위젯이 칸을 다 차지하고 아래 카드(Run · Event log)가 화면 밖으로 밀렸다."""

    def __init__(self, inner: QWidget):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setWidget(inner)

    def _need(self, width: int) -> QSize:
        w = self.widget()
        m = w.minimumSizeHint()
        lay = w.layout()
        h = lay.minimumHeightForWidth(width) if lay is not None and lay.hasHeightForWidth() else m.height()
        return QSize(m.width(), max(h, m.height()))

    def fit(self):
        w = self.widget()
        if w is None:
            return
        full = self.size()
        sb = self.verticalScrollBar().sizeHint().width()
        width = full.width()
        need = self._need(width)
        if need.height() > full.height():               # 세로 스크롤이 생기면 그만큼 폭이 준다
            width -= sb
            need = self._need(width)
        width = max(width, need.width())
        height = max(full.height() - (sb if width > full.width() else 0), need.height())
        if w.size() != QSize(width, height):
            w.resize(width, height)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit()

    def eventFilter(self, obj, ev):
        if obj is self.widget() and ev.type() == ev.Type.LayoutRequest:
            self.fit()
        return super().eventFilter(obj, ev)

    def setWidget(self, w: QWidget):
        super().setWidget(w)
        w.installEventFilter(self)


def elided(text: str = "", kind: str = "", mode=Qt.ElideRight) -> ElidedLabel:
    return ElidedLabel(text, kind, mode)


def chip(text: str = "", kind: str = "idle") -> QLabel:
    lab = QLabel(text)
    lab.setProperty("chip", kind)
    lab.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return lab


def set_chip(lab: QLabel, text: str, kind: str):
    if lab.text() != text:
        lab.setText(text)
    if lab.property("chip") != kind:
        lab.setProperty("chip", kind)
        restyle(lab)


def button(text: str, variant: str = "", tip: str = "", checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    if variant:
        b.setProperty("variant", variant)
    if tip:
        b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(_pointer())
    return b


def segmented(items, exclusive: bool = True):
    """나란히 붙은 버튼 묶음. (위젯, QButtonGroup, [버튼])."""
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(0)
    grp = QButtonGroup(w)
    grp.setExclusive(exclusive)
    btns = []
    n = len(items)
    for i, txt in enumerate(items):
        b = QPushButton(txt)
        b.setCheckable(True)
        b.setProperty("seg", "only" if n == 1 else "first" if i == 0 else "last" if i == n - 1 else "mid")
        b.setCursor(_pointer())
        if i:
            b.setStyleSheet("margin-left: -1px;")
        grp.addButton(b, i)
        h.addWidget(b)
        btns.append(b)
    return w, grp, btns


def _pointer():
    from PySide6.QtCore import Qt
    return Qt.PointingHandCursor


def plot_style(pw, left: str, units: str):
    """pyqtgraph PlotWidget을 카드 안에 어울리게."""
    import pyqtgraph as pg
    pw.setBackground(C["card"])
    pi = pw.getPlotItem()
    pi.showGrid(x=True, y=True, alpha=0.12)
    for ax_name in ("left", "bottom"):
        ax = pi.getAxis(ax_name)
        ax.setPen(pg.mkPen(C["border_strong"]))
        ax.setTextPen(pg.mkPen(C["muted"]))
        ax.setStyle(tickLength=-4)
    pi.getAxis("left").setWidth(54)
    pi.setLabel("left", left, units=units, **{"color": C["muted"], "font-size": "9pt"})
    pi.setLabel("bottom", "time", units="s", **{"color": C["muted"], "font-size": "9pt"})
    pi.setMenuEnabled(False)
    pi.hideButtons()
    return pi
