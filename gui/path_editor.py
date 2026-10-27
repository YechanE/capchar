"""4×4 그리드 경로 편집기 (계획서 §10 가운데 칸).

장면 좌표 = 그리드 좌표 (u, v) [mm]: 탁셀 1 중심이 원점, 오른쪽이 u(탁셀 1 → 4), 아래가 v(탁셀 1 → 13).
화면에 그리는 점은 PathSpec.preview_uv()에서 나오고, 실제 웨이포인트는 같은 PathSpec.waypoints()에서
나오므로 미리보기와 실제 경로가 어긋나지 않는다.

모드
- "click": 탁셀을 누르면 taxelClicked(번호)
- "draw":  끌어서 그린 선을 strokeFinished([[u, v], …])
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from core.path_planner import PathSpec
from gui.theme import C, FONT

SUBSTRATE = QColor(C["subtle"])
SUBSTRATE_EDGE = QColor(C["border"])
PAD = QColor("#e9edf2")
PAD_EDGE = QColor("#d3d9e1")
PAD_TEXT = QColor(C["faint"])
PATH = QColor(C["accent"])
BAD = QColor(C["danger"])
DONE = QColor(C["ok"])
CURRENT = QColor(C["warn_fill"])
MARKER = QColor(C["text"])
TEXT_PT = 24.0


class PathEditor(QGraphicsView):
    taxelClicked = Signal(int)
    strokeFinished = Signal(list)
    previewStep = Signal(int)          # 미리보기 중 몇 번째 점인지 (-1 = 끝)

    def __init__(self, pitch_mm: float = 6.0, n: int = 4, parent=None):
        super().__init__(parent)
        self.pitch, self.n = float(pitch_mm), int(n)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setBackgroundBrush(QBrush(QColor(C["card"])))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMinimumSize(200, 200)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.mode = "click"
        self.spec: Optional[PathSpec] = None
        self.bad: set = set()           # 도달 불가 웨이포인트 순번
        self.done: set = set()          # 이번 회차에 끝낸 순번
        self.current: Optional[int] = None
        self._stroke: List[List[float]] = []
        self._stroke_item = None
        self._marker = None
        self._marker_uv = None
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._preview_tick)
        self._preview_i = -1
        self._redraw()

    # ── 외부에서 부르는 것 ───────────────────────────────────────
    def extent(self) -> QRectF:
        h = self.pitch * 0.75
        span = (self.n - 1) * self.pitch
        return QRectF(-h, -h, span + 2 * h, span + 2 * h)

    def set_mode(self, mode: str):
        self.mode = mode
        self.setCursor(Qt.CrossCursor if mode == "draw" else Qt.PointingHandCursor)

    def set_spec(self, spec: Optional[PathSpec]):
        self.spec = spec
        self.bad, self.done, self.current = set(), set(), None
        self.stop_preview()
        self._redraw()

    def set_bad(self, indices: Iterable[int]):
        self.bad = set(indices)
        self._redraw()

    def set_progress(self, current: Optional[int], done: Iterable[int]):
        self.current, self.done = current, set(done)
        self._redraw()

    def set_marker(self, uv: Optional[Sequence[float]], contact: bool = False):
        """압자 위치 (실시간 또는 미리보기). None이면 숨김."""
        self._marker_uv = None if uv is None else (float(uv[0]), float(uv[1]), contact)
        self._draw_marker()

    def start_preview(self, interval_ms: int = 350):
        if not self.spec or not len(self.spec):
            return
        self._preview_i = -1
        self._preview_timer.start(interval_ms)

    def stop_preview(self):
        if self._preview_timer.isActive():
            self._preview_timer.stop()
            self.set_marker(None)
            self.current = None
            self._redraw()
            self.previewStep.emit(-1)

    @property
    def previewing(self) -> bool:
        return self._preview_timer.isActive()

    def preview_points(self) -> np.ndarray:
        """지금 화면에 그린 경로 점 (N, 2) [mm]."""
        if not self.spec:
            return np.zeros((0, 2))
        return self.spec.preview_uv(self.pitch, self.n)

    # ── 그리기 ──────────────────────────────────────────────────
    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fitInView(self.extent(), Qt.KeepAspectRatio)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.fitInView(self.extent(), Qt.KeepAspectRatio)

    def _redraw(self):
        sc = self.scene()
        sc.clear()
        self._stroke_item = None
        self._marker = None
        sc.setSceneRect(self.extent())
        P = self.pitch
        s = P * 0.8
        span = (self.n - 1) * P
        sub = QPainterPath()
        m = P * 0.58
        sub.addRoundedRect(QRectF(-m, -m, span + 2 * m, span + 2 * m), P * 0.22, P * 0.22)
        sc.addPath(sub, QPen(SUBSTRATE_EDGE, P * 0.025), QBrush(SUBSTRATE))
        font = QFont(FONT)
        font.setPointSizeF(TEXT_PT)               # 큰 글꼴로 만들고 줄여 그린다 (아주 작은 글꼴은 글자 간격이 깨짐)
        for r in range(self.n):
            for c in range(self.n):
                x, y = c * P, r * P
                pad = QPainterPath()
                pad.addRoundedRect(QRectF(x - s / 2, y - s / 2, s, s), P * 0.12, P * 0.12)
                sc.addPath(pad, QPen(PAD_EDGE, P * 0.02), QBrush(PAD))
                t = sc.addSimpleText(str(r * self.n + c + 1), font)
                t.setBrush(QBrush(PAD_TEXT))
                t.setScale(P * 0.17 / TEXT_PT)
                t.setPos(x - s / 2 + P * 0.07, y - s / 2 + P * 0.04)
        if self.spec and len(self.spec):
            pts = self.preview_points()
            path = QPainterPath(QPointF(*pts[0]))
            for p in pts[1:]:
                path.lineTo(QPointF(*p))
            line = QColor(PATH)
            line.setAlpha(150)
            sc.addPath(path, QPen(line, P * 0.045, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            rad = P * (0.17 if self.spec.kind == "order" else 0.08)
            small = QFont(FONT)
            small.setBold(True)
            small.setPointSizeF(TEXT_PT)
            k_text = rad * 0.95 / TEXT_PT
            for k, (u, v) in enumerate(pts):
                col = BAD if k in self.bad else CURRENT if k == self.current else DONE if k in self.done else PATH
                sc.addEllipse(QRectF(u - rad, v - rad, 2 * rad, 2 * rad), QPen(QColor(C["card"]), rad * 0.22),
                              QBrush(col))
                if self.spec.kind == "order":
                    lab = sc.addSimpleText(str(k + 1), small)
                    lab.setBrush(QBrush(Qt.white))
                    lab.setScale(k_text)
                    br = lab.boundingRect()
                    lab.setPos(u - br.width() * k_text / 2, v - br.height() * k_text / 2)
        self._draw_marker()

    def _draw_marker(self):
        sc = self.scene()
        if self._marker is not None:
            sc.removeItem(self._marker)
            self._marker = None
        if self._marker_uv is None:
            return
        u, v, contact = self._marker_uv
        r = self.pitch * 0.3
        col = BAD if contact else MARKER
        pen = QPen(col, self.pitch * 0.035)
        fill = QColor(col)
        fill.setAlpha(40 if contact else 18)
        path = QPainterPath()
        path.addEllipse(QPointF(u, v), r, r)
        for a, b in (((-1.5, 0), (-0.55, 0)), ((0.55, 0), (1.5, 0)), ((0, -1.5), (0, -0.55)), ((0, 0.55), (0, 1.5))):
            path.moveTo(u + a[0] * r, v + a[1] * r)
            path.lineTo(u + b[0] * r, v + b[1] * r)
        self._marker = sc.addPath(path, pen, QBrush(fill))
        self._marker.setZValue(10)

    def _preview_tick(self):
        pts = self.preview_points()
        self._preview_i += 1
        if self._preview_i >= len(pts):
            self.stop_preview()
            return
        self.current = self._preview_i
        self.done = set(range(self._preview_i))
        self._redraw()
        self.set_marker(pts[self._preview_i])
        self.previewStep.emit(self._preview_i)

    # ── 마우스 ──────────────────────────────────────────────────
    def _uv(self, ev) -> List[float]:
        p = self.mapToScene(ev.position().toPoint())
        e = self.extent()
        return [min(max(p.x(), e.left()), e.right()), min(max(p.y(), e.top()), e.bottom())]

    def taxel_at(self, u: float, v: float) -> Optional[int]:
        c, r = round(u / self.pitch), round(v / self.pitch)
        if 0 <= c < self.n and 0 <= r < self.n and max(abs(u - c * self.pitch), abs(v - r * self.pitch)) <= self.pitch * 0.39:
            return r * self.n + c + 1
        return None

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return super().mousePressEvent(ev)
        uv = self._uv(ev)
        if self.mode == "click":
            t = self.taxel_at(*uv)
            if t:
                self.taxelClicked.emit(t)
        elif self.mode == "draw":
            self._stroke = [uv]

    def mouseMoveEvent(self, ev):
        if self.mode == "draw" and self._stroke and ev.buttons() & Qt.LeftButton:
            uv = self._uv(ev)
            if np.hypot(uv[0] - self._stroke[-1][0], uv[1] - self._stroke[-1][1]) > 0.05:
                self._stroke.append(uv)
                sc = self.scene()
                if self._stroke_item is not None:
                    sc.removeItem(self._stroke_item)
                path = QPainterPath(QPointF(*self._stroke[0]))
                for p in self._stroke[1:]:
                    path.lineTo(QPointF(*p))
                self._stroke_item = sc.addPath(path, QPen(CURRENT, self.pitch * 0.04, Qt.DashLine))
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self.mode == "draw" and self._stroke:
            stroke, self._stroke = self._stroke, []
            if len(stroke) >= 2:
                self.strokeFinished.emit(stroke)
            else:
                self._redraw()
        super().mouseReleaseEvent(ev)
