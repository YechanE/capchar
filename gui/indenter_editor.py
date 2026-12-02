"""인덴터 형상 편집기: 픽셀 격자에서 핀을 쌓고 중점(TCP)을 고른다.

격자 방향은 경로 편집기와 같다 (오른쪽 = u, 탁셀 1 → 4 · 아래 = v, 탁셀 1 → 13). 장면 좌표 = 칸 (한 칸 = 1).

모드
- "pins": 칸을 누르면 핀을 켜고 끈다 (마지막 픽셀 하나는 유지)
- "ref": 픽셀 중심 또는 격자의 교차점·변의 중점을 선택 (형상은 바꾸지 않음)
오른쪽 클릭도 같은 중점 선택. 픽셀을 추가해도 선택한 중점은 이동하지 않는다.

형상 파일 인덴터(Indenter.outline)는 윤곽과 TCP(파일 원점)만 그리고 클릭으로 바꾸지 않는다.
"""

from __future__ import annotations

import math
from typing import Optional, Set

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from core.indenter import DEFAULT_PIXEL_MM, Cell, Indenter, Reference, preset
from gui.theme import C

CELL = QColor(C["subtle"])
CELL_EDGE = QColor(C["border"])
PIN = QColor(C["accent"])
REF = QColor(C["warn_fill"])


class IndenterEditor(QGraphicsView):
    changed = Signal(object)            # Indenter

    def __init__(self, indenter: Optional[Indenter] = None, grid: int = 9, parent=None):
        super().__init__(parent)
        self.grid = int(grid)
        self.pixel_mm = DEFAULT_PIXEL_MM
        self.mode = "pins"
        self.pins: Set[Cell] = set()
        self.ref: Reference = (0, 0)
        self.shape: Optional[Indenter] = None   # 형상 파일 인덴터 (있으면 보기만)
        self._shape_off = (0.0, 0.0)            # 형상 TCP의 장면 좌표 [칸]
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor(C["card"])))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMinimumSize(180, 180)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setCursor(Qt.PointingHandCursor)
        self.set_indenter(indenter or preset("2x2"))

    # ── 외부에서 부르는 것 ───────────────────────────────────────
    def set_indenter(self, ind: Indenter):
        """격자 가운데에 놓는다 (신호는 내지 않음)."""
        ind = ind.aligned_to_grid()
        if ind.is_shape:
            self.shape = ind
            u0, u1, v0, v1 = (x / ind.pixel_mm for x in ind.extent_mm())
            self.grid = max(9, math.ceil(u1 - u0) + 2, math.ceil(v1 - v0) + 2)
            self._shape_off = (self.grid / 2 - (u0 + u1) / 2, self.grid / 2 - (v0 + v1) / 2)
            self.pixel_mm = ind.pixel_mm
            self._redraw()
            return
        self.shape = None
        w, h = ind.size
        self.grid = max(self.grid, w + 2, h + 2)
        c0, r0 = (self.grid - w) // 2, (self.grid - h) // 2
        self.pins = {(c + c0, r + r0) for c, r in ind.pins}
        self.ref = (ind.ref[0] + c0, ind.ref[1] + r0)
        self.pixel_mm = ind.pixel_mm
        self._redraw()

    def indenter(self) -> Indenter:
        if self.shape is not None:
            return self.shape
        return Indenter(tuple(self.pins), self.ref, self.pixel_mm)

    def set_mode(self, mode: str):
        self.mode = mode
        self.setCursor(Qt.CrossCursor if mode == "ref" else Qt.PointingHandCursor)
        self._redraw()

    def click_cell(self, cell: Cell, set_ref: bool = False):
        """칸 하나를 누른 것과 같다 (마우스 · 시험 공통)."""
        if self.shape is not None:
            return
        if set_ref or self.mode == "ref":
            self.set_reference(cell)
            return
        if cell in self.pins:
            if len(self.pins) == 1:
                return
            self.pins.remove(cell)
        else:
            self.pins.add(cell)
        self._redraw()
        self.changed.emit(self.indenter())

    def set_reference(self, point: Reference):
        """형상을 바꾸지 않고 화면 격자 안의 기준점을 고른다."""
        if self.shape is not None:
            return
        if not all(-0.5 <= value <= self.grid - 0.5 for value in point):
            return
        self.ref = (float(point[0]), float(point[1]))
        self._redraw()
        self.changed.emit(self.indenter())

    def reference_at(self, x: float, y: float) -> Optional[Reference]:
        """칸 안은 픽셀 중심, 격자선 근처는 교차점 또는 변의 중점으로 맞춘다."""
        if not (0 <= x <= self.grid and 0 <= y <= self.grid):
            return None
        def snap(value):
            boundary = round(value)
            return boundary - 0.5 if abs(value - boundary) <= 0.18 else int(value // 1)
        return snap(x), snap(y)

    # ── 그리기 ──────────────────────────────────────────────────
    def _extent(self) -> QRectF:
        return QRectF(-0.2, -0.2, self.grid + 0.4, self.grid + 0.4)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fitInView(self._extent(), Qt.KeepAspectRatio)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.fitInView(self._extent(), Qt.KeepAspectRatio)

    def _redraw(self):
        sc = self.scene()
        sc.clear()
        sc.setSceneRect(self._extent())
        g = 0.06
        if self.shape is not None:
            self._redraw_shape(g)
            return
        for r in range(self.grid):
            for c in range(self.grid):
                cell = (c, r)
                rc, rr = self.ref
                in_reference_block = cell in self.pins and abs(c - rc) <= 0.5 and abs(r - rr) <= 0.5
                col = REF if in_reference_block else PIN if cell in self.pins else CELL
                path = QPainterPath()
                path.addRoundedRect(QRectF(c + g, r + g, 1 - 2 * g, 1 - 2 * g), 0.14, 0.14)
                sc.addPath(path, QPen(CELL_EDGE if col is CELL else col, 0.03), QBrush(col))
        if self.mode == "ref":
            for k in range(self.grid + 1):
                sc.addLine(k, 0, k, self.grid, QPen(CELL_EDGE, 0.015))
                sc.addLine(0, k, self.grid, k, QPen(CELL_EDGE, 0.015))
        c, r = self.ref
        self._draw_tcp(c + 0.5, r + 0.5)
        self.fitInView(self._extent(), Qt.KeepAspectRatio)

    def _redraw_shape(self, g: float):
        """형상 윤곽 (칸 = 2.75 mm 눈금 위)과 TCP."""
        sc = self.scene()
        for r in range(self.grid):
            for c in range(self.grid):
                path = QPainterPath()
                path.addRoundedRect(QRectF(c + g, r + g, 1 - 2 * g, 1 - 2 * g), 0.14, 0.14)
                sc.addPath(path, QPen(CELL_EDGE, 0.03), QBrush(CELL))
        ox, oy = self._shape_off
        k = 1.0 / self.shape.pixel_mm
        poly = QPolygonF([QPointF(ox + u * k, oy + v * k) for u, v in self.shape.outline])
        fill = QColor(PIN)
        fill.setAlpha(170)
        sc.addPolygon(poly, QPen(PIN, 0.06), QBrush(fill))
        cu, cv = self.shape.centroid_mm()
        cx, cy = ox + cu * k, oy + cv * k
        for a, b in (((-0.22, -0.22), (0.22, 0.22)), ((-0.22, 0.22), (0.22, -0.22))):   # 무게중심 ×
            sc.addLine(cx + a[0], cy + a[1], cx + b[0], cy + b[1], QPen(QColor(C["text"]), 0.05))
        self._draw_tcp(ox, oy)
        self.fitInView(self._extent(), Qt.KeepAspectRatio)

    def _draw_tcp(self, cx: float, cy: float):
        sc = self.scene()
        mark = QPainterPath()
        mark.addEllipse(QPointF(cx, cy), 0.2, 0.2)
        for a, b in (((-0.38, 0), (-0.2, 0)), ((0.2, 0), (0.38, 0)), ((0, -0.38), (0, -0.2)), ((0, 0.2), (0, 0.38))):
            mark.moveTo(cx + a[0], cy + a[1])
            mark.lineTo(cx + b[0], cy + b[1])
        sc.addPath(mark, QPen(QColor(C["text"]), 0.11))
        sc.addPath(mark, QPen(Qt.white, 0.045))

    # ── 마우스 ──────────────────────────────────────────────────
    def mousePressEvent(self, ev):
        if ev.button() not in (Qt.LeftButton, Qt.RightButton):
            return super().mousePressEvent(ev)
        if self.shape is not None:
            return
        p = self.mapToScene(ev.position().toPoint())
        if ev.button() == Qt.RightButton or self.mode == "ref":
            point = self.reference_at(p.x(), p.y())
            if point is not None:
                self.set_reference(point)
            return
        c, r = int(p.x() // 1), int(p.y() // 1)
        if 0 <= c < self.grid and 0 <= r < self.grid:
            self.click_cell((c, r), set_ref=ev.button() == Qt.RightButton)
