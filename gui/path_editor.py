"""4×4 그리드 경로 편집기 (계획서 §10 가운데 칸).

장면 좌표 = 그리드 좌표 (u, v) [mm]: 탁셀 1 중심이 원점, 오른쪽이 u(탁셀 1 → 4), 아래가 v(탁셀 1 → 13).
화면에 그리는 점은 PathSpec.preview_uv()에서 나오고, 실제 웨이포인트는 같은 PathSpec.waypoints()에서
나오므로 미리보기와 실제 경로가 어긋나지 않는다.

모드
- "click": 2.75 mm 격자점에 맞춰 pointClicked([u, v])
- "draw":  끌어서 그린 선을 strokeFinished([[u, v], …])

인덴터(core.indenter.Indenter)를 주면 압자 표시와 경로 시작점에 핀 모양(또는 형상 파일 윤곽)을 겹쳐 그린다
(선택한 중점 = 경로 점). set_outside()로 받은 점에는 센서 경계를 벗어나는 발자국을 빨간 점선으로 그린다.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from core.indenter import DEFAULT_PIXEL_MM, Indenter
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
    pointClicked = Signal(list)
    strokeFinished = Signal(list)
    previewStep = Signal(int)          # 미리보기 중 몇 번째 점인지 (-1 = 끝)

    def __init__(self, pitch_mm: float = 5.5, n: int = 4, parent=None, pad_mm: Optional[float] = None):
        super().__init__(parent)
        self.pitch, self.n = float(pitch_mm), int(n)
        self.pad = 4.0 if pad_mm is None else float(pad_mm)  # 탁셀 한 변 [mm]
        self.indenter: Optional[Indenter] = None
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.TextAntialiasing)
        self.setBackgroundBrush(QBrush(QColor(C["card"])))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMinimumSize(300, 300)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.mode = "click"
        self.spec: Optional[PathSpec] = None
        self.bad: set = set()           # 도달 불가 웨이포인트 순번
        self.outside: set = set()       # 인덴터가 센서 경계 밖으로 나가는 순번
        self.bounds = None              # 센서 경계 (u0, u1, v0, v1) [mm]. 빨간 점선 사각형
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
        h = max(self.pitch * 0.75, self.pad / 2 + 2.5)  # 좌표 눈금 자리 포함
        if self.indenter is not None:                # 가장자리 탁셀에 놓인 인덴터도 다 보이게
            reach = np.abs(self.indenter.extent_mm()).max() + self.pitch * 0.15
            h = max(h, self.pitch / 2 + reach)  # 외곽 격자점에 놓인 인덴터도 전부 표시
        span = (self.n - 1) * self.pitch
        return QRectF(-h, -h, span + 2 * h, span + 2 * h)

    def set_mode(self, mode: str):
        self.mode = mode
        self.setCursor(Qt.CrossCursor)

    def click_grid_axis(self) -> np.ndarray:
        """탁셀 1 중심이 원점인 2.75 mm 격자. 외곽은 반 피치까지."""
        lo = int(np.ceil(-self.pitch / 2 / DEFAULT_PIXEL_MM))
        hi = int(np.floor((self.n - 0.5) * self.pitch / DEFAULT_PIXEL_MM))
        return np.arange(lo, hi + 1) * DEFAULT_PIXEL_MM

    def snap_grid_point(self, u: float, v: float) -> Optional[List[float]]:
        """격자 안의 클릭을 가장 가까운 격자점에 맞춘다. 그림 밖 여백은 무시."""
        axis = self.click_grid_axis()
        lo, hi = float(axis[0]), float(axis[-1])
        tolerance = 1.0 / max(abs(self.transform().m11()), 1e-9)  # 화면 1px 반올림 오차
        if not (lo - tolerance <= u <= hi + tolerance and lo - tolerance <= v <= hi + tolerance):
            return None
        return [float(np.clip(round(value / DEFAULT_PIXEL_MM) * DEFAULT_PIXEL_MM, lo, hi)) for value in (u, v)]

    def grid_point_uv(self, number: int) -> List[float]:
        """왼쪽 위부터 행 우선으로 매긴 격자 번호를 좌표 [mm]로 변환."""
        axis = self.click_grid_axis()
        if not 1 <= number <= len(axis) ** 2:
            raise ValueError(f"Grid numbers must be between 1 and {len(axis) ** 2}")
        row, col = divmod(number - 1, len(axis))
        return [float(axis[col]), float(axis[row])]

    def grid_point_number(self, uv: Sequence[float]) -> Optional[int]:
        """격자에 정확히 놓인 좌표의 번호. 임의의 드로잉 좌표는 None."""
        axis = self.click_grid_axis()
        col, row = (int(round((value - axis[0]) / DEFAULT_PIXEL_MM)) for value in uv)
        if (0 <= col < len(axis) and 0 <= row < len(axis)
                and np.allclose(uv, [axis[col], axis[row]], atol=1e-9, rtol=0)):
            return row * len(axis) + col + 1
        return None

    def set_spec(self, spec: Optional[PathSpec]):
        self.spec = spec
        self.bad, self.done, self.current = set(), set(), None
        self.stop_preview()
        self._redraw()

    def set_indenter(self, ind: Optional[Indenter]):
        self.indenter = ind
        self._redraw()
        self.fitInView(self.extent(), Qt.KeepAspectRatio)

    def set_bad(self, indices: Iterable[int]):
        self.bad = set(indices)
        self._redraw()

    def set_bounds(self, bounds):
        from core.path_planner import sensor_bounds
        self.bounds = None if bounds is None else sensor_bounds(bounds)
        self._redraw()

    def set_outside(self, indices: Iterable[int]):
        self.outside = set(indices)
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
        s = self.pad
        span = (self.n - 1) * P
        sub = QPainterPath()
        m = P * 0.58
        sub.addRoundedRect(QRectF(-m, -m, span + 2 * m, span + 2 * m), P * 0.22, P * 0.22)
        sc.addPath(sub, QPen(SUBSTRATE_EDGE, P * 0.025), QBrush(SUBSTRATE))
        # 탁셀마다 피치 크기의 칸: 2×2 인덴터 시작 블록이 이 외곽과 정확히 겹친다.
        cells = QPainterPath()
        for tid in range(1, self.n * self.n + 1):
            cells.addRect(self.taxel_cell_rect(tid))
        sc.addPath(cells, QPen(PAD_EDGE, 0, Qt.DashLine), QBrush(Qt.NoBrush))
        font = QFont(FONT)
        font.setPointSizeF(TEXT_PT)               # 큰 글꼴로 만들고 줄여 그린다 (아주 작은 글꼴은 글자 간격이 깨짐)
        for r in range(self.n):
            for c in range(self.n):
                x, y = c * P, r * P
                tid = r * self.n + c + 1
                pad = sc.addRect(self.taxel_rect(tid), QPen(PAD_EDGE, 0), QBrush(PAD))
                pad.setToolTip(f"Taxel {tid} · ({x:g}, {y:g}) mm · {s:g} × {s:g} mm")
                t = sc.addSimpleText(f"T{tid}", font)
                t.setBrush(QBrush(PAD_TEXT))
                t.setScale(P * 0.17 / TEXT_PT)
                t.setPos(x - s / 2 + P * 0.07, y - s / 2 + P * 0.04)
        self._draw_rulers()
        self._draw_click_grid()
        if self.bounds is not None:                                    # 센서 경계
            u0, u1, v0, v1 = self.bounds
            edge = QColor(BAD)
            edge.setAlpha(170)
            item = sc.addRect(QRectF(u0, v0, u1 - u0, v1 - v0), QPen(edge, P * 0.012, Qt.DashDotLine), QBrush(Qt.NoBrush))
            item.setZValue(3)
            item.setToolTip(f"Sensor boundary {u0:g} … {u1:g} × {v0:g} … {v1:g} mm")
        if self.spec and len(self.spec):
            pts = self.preview_points()
            path = QPainterPath(QPointF(*pts[0]))
            for p in pts[1:]:
                path.lineTo(QPointF(*p))
            line = QColor(PATH)
            line.setAlpha(150)
            sc.addPath(path, QPen(line, P * 0.045, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            numbered = self.spec.kind == "order" or self.spec.source in ("click", "typed")
            rad = P * (0.17 if numbered else 0.08)
            small = QFont(FONT)
            small.setBold(True)
            small.setPointSizeF(TEXT_PT)
            k_text = rad * 0.95 / TEXT_PT
            for k, (u, v) in enumerate(pts):
                col = BAD if k in self.bad else CURRENT if k == self.current else DONE if k in self.done else PATH
                point = sc.addEllipse(QRectF(u - rad, v - rad, 2 * rad, 2 * rad),
                                      QPen(QColor(C["card"]), rad * 0.22), QBrush(col))
                grid_number = self.grid_point_number([u, v])
                grid_label = f" · grid #{grid_number}" if grid_number is not None else ""
                point.setToolTip(f"Visit {k + 1}{grid_label} · ({u:g}, {v:g}) mm · click again to remove")
                if numbered:
                    lab = sc.addSimpleText(str(k + 1), small)
                    lab.setBrush(QBrush(Qt.white))
                    lab.setScale(k_text)
                    br = lab.boundingRect()
                    lab.setPos(u - br.width() * k_text / 2, v - br.height() * k_text / 2)
            if self.indenter is not None and self.outside:             # 센서 경계를 벗어나는 발자국
                out = QPainterPath()
                for k in sorted(i for i in self.outside if i < len(pts)):
                    out.addPath(self._footprint(pts[k]))
                item = sc.addPath(out, QPen(BAD, P * 0.018, Qt.DashLine), QBrush(Qt.NoBrush))
                item.setZValue(4)
                item.setToolTip(f"{len(self.outside)} points put the indenter outside the sensor area")
            if self.indenter is not None and not self.previewing:      # 시작점에 놓인 인덴터
                start = sc.addPath(self._footprint(pts[0]), QPen(MARKER, P * 0.02, Qt.DashLine), QBrush(Qt.NoBrush))
                start.setZValue(5)
        self._draw_marker()

    def _draw_click_grid(self):
        """Draw the selectable 2.75 mm lattice over both taxels and gaps."""
        sc = self.scene()
        axis = self.click_grid_axis()
        lo, hi = float(axis[0]), float(axis[-1])
        line = QColor(C["accent"])
        line.setAlpha(38)
        pen = QPen(line, 0)
        for value in axis:
            sc.addLine(value, lo, value, hi, pen)
            sc.addLine(lo, value, hi, value, pen)
        dot = QColor(C["accent"])
        dot.setAlpha(105)
        radius = DEFAULT_PIXEL_MM * 0.045
        font = QFont(FONT)
        font.setPointSizeF(TEXT_PT)
        scale = 0.45 / TEXT_PT
        for u in axis:
            for v in axis:
                sc.addEllipse(QRectF(u - radius, v - radius, 2 * radius, 2 * radius),
                              QPen(Qt.NoPen), QBrush(dot))
                number = self.grid_point_number([u, v])
                label = sc.addSimpleText(str(number), font)
                label.setBrush(QBrush(QColor(C["muted"])))
                label.setScale(scale)
                label.setPos(u + 0.15, v + 0.12)
                label.setToolTip(f"Grid #{number} · ({u:g}, {v:g}) mm")

    def _draw_rulers(self):
        """탁셀 1 중심을 (0, 0)으로 하는 mm 눈금. 화면과 경로가 같은 좌표를 쓴다."""
        sc = self.scene()
        axis = -max(self.pad, self.pitch) / 2 - 0.55
        span = (self.n - 1) * self.pitch
        pen = QPen(PAD_EDGE, 0)
        sc.addLine(0, axis, span, axis, pen)
        sc.addLine(axis, 0, axis, span, pen)
        font = QFont(FONT)
        font.setPointSizeF(TEXT_PT)
        scale = 0.65 / TEXT_PT
        for i in range(self.n):
            value = i * self.pitch
            sc.addLine(value, axis - 0.12, value, axis + 0.12, pen)
            sc.addLine(axis - 0.12, value, axis + 0.12, value, pen)
            for horizontal in (True, False):
                lab = sc.addSimpleText(f"{value:g}", font)
                lab.setBrush(QBrush(PAD_TEXT))
                lab.setScale(scale)
                rect = lab.boundingRect()
                width, height = rect.width() * scale, rect.height() * scale
                if horizontal:
                    lab.setPos(value - width / 2, axis - height - 0.15)
                else:
                    lab.setPos(axis - width - 0.2, value - height / 2)

    def taxel_rect(self, tid: int) -> QRectF:
        """탁셀의 실제 정사각형 영역 [mm]. 그림과 클릭 판정에서 함께 사용."""
        r, c = divmod(tid - 1, self.n)
        return QRectF(c * self.pitch - self.pad / 2, r * self.pitch - self.pad / 2, self.pad, self.pad)

    def taxel_cell_rect(self, tid: int) -> QRectF:
        """탁셀과 양쪽 절반 gap을 합친 피치 크기의 칸 [mm]."""
        r, c = divmod(tid - 1, self.n)
        return QRectF((c - 0.5) * self.pitch, (r - 0.5) * self.pitch, self.pitch, self.pitch)

    def _footprint(self, uv) -> QPainterPath:
        """선택한 중점이 uv에 있을 때 핀들(한 변 pixel_mm 정사각형) 또는 형상 윤곽."""
        path = QPainterPath()
        u, v = float(uv[0]), float(uv[1])
        for poly in self.indenter.polygons_mm():
            path.addPolygon(QPolygonF([QPointF(u + x, v + y) for x, y in poly]))
            path.closeSubpath()
        return path

    def _draw_marker(self):
        sc = self.scene()
        if self._marker is not None:
            sc.removeItem(self._marker)
            self._marker = None
        if self._marker_uv is None:
            return
        u, v, contact = self._marker_uv
        r = self.pitch * 0.3 if self.indenter is None else min(self.pitch * 0.3, self.indenter.pixel_mm * 0.35)
        col = BAD if contact else MARKER
        pen = QPen(col, self.pitch * 0.035)
        fill = QColor(col)
        fill.setAlpha(40 if contact else 18)
        path = self._footprint((u, v)) if self.indenter is not None else QPainterPath()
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
        if 0 <= c < self.n and 0 <= r < self.n and self.taxel_rect(r * self.n + c + 1).contains(QPointF(u, v)):
            return r * self.n + c + 1
        return None

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return super().mousePressEvent(ev)
        uv = self._uv(ev)
        if self.mode == "click":
            point = self.snap_grid_point(*uv)
            if point is not None:
                self.pointClicked.emit(point)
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
