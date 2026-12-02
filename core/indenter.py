"""인덴터 형상: 픽셀(핀) 격자에서 고른 칸들과 선택한 중점(TCP).

좌표는 센서 그리드와 같은 방향이다: u = 탁셀 1 → 4 (오른쪽), v = 탁셀 1 → 13 (아래) [mm].
측정 자세는 툴 X = 센서 x̂이므로 압자를 'Normal to sensor surface'로 맞추면 화면에 그린 방향 그대로 센서 위에 놓인다
(J6으로 돌리면 그만큼 돌아간다).
경로 점에는 선택한 중점이 놓이고 (로봇 TCP), 각 핀은 그 점 기준으로 따라간다.

형상 파일(core.shape_file)로 만든 인덴터는 핀 대신 윤곽 다각형(outline, TCP 기준 [mm])을 가진다.
그때 pins/ref는 쓰지 않고 (0, 0) 한 칸으로 둔다. 그림 · 덮는 탁셀 · 센서 경계 검사는 polygons_mm()을 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]          # (col, row): col → u, row → v
Reference = Tuple[float, float]  # 핀 중심 좌표 기준. 픽셀 사이 중점도 허용
Polygon = Tuple[Tuple[float, float], ...]
DEFAULT_PIXEL_MM = 2.75


def points_in_polygon(pts: np.ndarray, poly) -> np.ndarray:
    """(N, 2) 점들이 다각형 안에 있는지 (짝홀 규칙, 경계는 어느 쪽이든)."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    poly = np.asarray(poly, float)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < xc)
    return inside


def _polygon_overlaps_rect(poly, x0: float, x1: float, y0: float, y1: float, eps: float = 1e-9) -> bool:
    """다각형과 사각형의 내부가 겹치는지 (변이 닿기만 하면 False)."""
    x0, x1, y0, y1 = x0 + eps, x1 - eps, y0 + eps, y1 - eps
    n = len(poly)
    for i in range(n):                                   # 변이 사각형 안을 지나는지 (Liang–Barsky)
        (px, py), (qx, qy) = poly[i], poly[(i + 1) % n]
        dx, dy = qx - px, qy - py
        t0, t1, ok = 0.0, 1.0, True
        for p, q in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
            if p == 0:
                if q < 0:
                    ok = False
                    break
                continue
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                ok = False
                break
        if ok:
            return True
    center = np.array([[(x0 + x1) / 2, (y0 + y1) / 2]])  # 사각형이 다각형 안에 통째로 있는 경우
    return bool(points_in_polygon(center, poly)[0])


def block_centers(pins: Sequence[Cell]) -> Tuple[Reference, ...]:
    """네 픽셀이 모두 있는 2×2 블록의 중점 (핀 중심 좌표 기준)."""
    cells = set(pins)
    return tuple((c + 0.5, r + 0.5) for c, r in sorted(cells)
                 if {(c + 1, r), (c, r + 1), (c + 1, r + 1)} <= cells)


@dataclass(frozen=True)
class Indenter:
    pins: Tuple[Cell, ...]      # 고른 칸. 왼쪽 위 칸이 (0, 0)이 되게 맞춘다
    ref: Reference              # 선택한 중심 (TCP). 픽셀 중심·격자점 모두 가능
    pixel_mm: float = DEFAULT_PIXEL_MM  # 칸 하나의 크기 = 핀 간격
    outline: Optional[Polygon] = None   # 형상 파일 윤곽 (u, v) [mm], TCP 기준. 있으면 pins 대신 쓴다
    name: str = ""                      # 형상 파일의 name

    def __post_init__(self):
        pins = sorted({(int(c), int(r)) for c, r in self.pins})
        if not pins:
            raise ValueError("An indenter needs at least one pin")
        ref = (float(self.ref[0]), float(self.ref[1]))
        if not all(np.isfinite(value) for value in ref):
            raise ValueError(f"Reference point must be finite: {ref}")
        if not np.isfinite(self.pixel_mm) or not self.pixel_mm > 0:
            raise ValueError(f"Pixel size must be positive: {self.pixel_mm}")
        c0, r0 = min(c for c, _ in pins), min(r for _, r in pins)
        object.__setattr__(self, "pins", tuple((c - c0, r - r0) for c, r in pins))
        object.__setattr__(self, "ref", (ref[0] - c0, ref[1] - r0))
        object.__setattr__(self, "pixel_mm", float(self.pixel_mm))
        if self.outline is not None:
            outline = tuple((float(u), float(v)) for u, v in self.outline)
            if len(outline) < 3 or not all(np.isfinite(outline).ravel()):
                raise ValueError("An outline needs at least 3 finite vertices")
            object.__setattr__(self, "outline", outline)

    @classmethod
    def from_shape(cls, shape) -> "Indenter":
        """core.shape_file.ShapeFile → 윤곽 인덴터. TCP = 파일 원점."""
        return cls(((0, 0),), (0.0, 0.0), DEFAULT_PIXEL_MM, outline=shape.outline_uv(), name=shape.name)

    @property
    def is_shape(self) -> bool:
        return self.outline is not None

    def polygons_mm(self) -> List[np.ndarray]:
        """TCP 기준 발자국 다각형들 [mm]: 윤곽 하나, 또는 핀마다 정사각형."""
        if self.outline is not None:
            return [np.array(self.outline)]
        h = self.pixel_mm / 2
        return [np.array([[u + h, v - h], [u + h, v + h], [u - h, v + h], [u - h, v - h]])
                for u, v in self.offsets_mm()]

    def extent_mm(self) -> Tuple[float, float, float, float]:
        """TCP 기준 발자국 외곽 (u_min, u_max, v_min, v_max) [mm]."""
        allp = np.vstack(self.polygons_mm())
        return float(allp[:, 0].min()), float(allp[:, 0].max()), float(allp[:, 1].min()), float(allp[:, 1].max())

    def centroid_mm(self) -> Tuple[float, float]:
        """TCP 기준 발자국 무게중심 [mm] (핀은 같은 크기 정사각형이라 핀 중심 평균)."""
        if self.outline is None:
            c = self.offsets_mm().mean(axis=0)
            return float(c[0]), float(c[1])
        p = np.array(self.outline)
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
        a = cross.sum() / 2
        return float(((p[:, 0] + q[:, 0]) * cross).sum() / (6 * a)), float(((p[:, 1] + q[:, 1]) * cross).sum() / (6 * a))

    @property
    def size(self) -> Cell:
        """외곽 칸 수 (열, 행)."""
        return max(c for c, _ in self.pins) + 1, max(r for _, r in self.pins) + 1

    def offsets_mm(self) -> np.ndarray:
        """선택한 중점에서 각 핀 중심까지 (N, 2) [mm], pins 순서."""
        rc, rr = self.ref
        return np.array([[(c - rc) * self.pixel_mm, (r - rr) * self.pixel_mm] for c, r in self.pins])

    def aligned_to_grid(self) -> "Indenter":
        """GUI용: 픽셀을 2.75 mm로 고정하되 사용자가 고른 중심은 유지한다."""
        return Indenter(self.pins, self.ref, DEFAULT_PIXEL_MM, self.outline, self.name)

    def pins_uv(self, uv: Sequence[float]) -> np.ndarray:
        """선택한 중점이 uv에 있을 때 각 핀 중심 (N, 2) [mm]."""
        return np.asarray(uv, float) + self.offsets_mm()

    def covered_taxels(self, uv: Sequence[float], pitch_mm: float, n: int, pad_mm: float) -> List[int]:
        """중점이 uv에 있을 때 핀(정사각형, 한 변 pixel_mm)이 조금이라도 겹치는 탁셀 번호 (pad_mm 정사각형)."""
        if self.outline is not None:
            poly = np.asarray(uv, float) + np.array(self.outline)
            h = pad_mm / 2.0
            return [r * n + c + 1 for r in range(n) for c in range(n)
                    if _polygon_overlaps_rect(poly, c * pitch_mm - h, c * pitch_mm + h, r * pitch_mm - h, r * pitch_mm + h)]
        half = (self.pixel_mm + pad_mm) / 2.0 - 1e-9
        out = set()
        for pu, pv in self.pins_uv(uv):
            for r in range(n):
                for c in range(n):
                    if abs(pu - c * pitch_mm) < half and abs(pv - r * pitch_mm) < half:
                        out.add(r * n + c + 1)
        return sorted(out)

    def label(self) -> str:
        if self.outline is not None:
            u0, u1, v0, v1 = self.extent_mm()
            cu, cv = self.centroid_mm()
            return (f"{self.name or 'shape'} · {len(self.outline)} vertices · {u1 - u0:.2f} × {v1 - v0:.2f} mm · "
                    f"TCP = file origin · centroid ({cu:+.2f}, {cv:+.2f}) mm from TCP")
        w, h = self.size
        k = len(self.pins)
        return (f"{k} pin{'s' if k != 1 else ''} · {w}×{h} · {w * self.pixel_mm:g} × {h * self.pixel_mm:g} mm · "
                f"TCP at col {self.ref[0] + 1:g}, row {self.ref[1] + 1:g}")

    def to_dict(self) -> dict:
        d = {"pins": [list(p) for p in self.pins], "ref": list(self.ref), "pixel_mm": self.pixel_mm}
        if self.outline is not None:
            d.update(name=self.name, outline=[list(p) for p in self.outline], centroid=list(self.centroid_mm()))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Indenter":
        outline = d.get("outline")
        return cls(tuple(tuple(p) for p in d["pins"]), tuple(d["ref"]), float(d.get("pixel_mm", DEFAULT_PIXEL_MM)),
                   tuple(tuple(p) for p in outline) if outline is not None else None, str(d.get("name", "")))


def preset(name: str, pixel_mm: float = DEFAULT_PIXEL_MM) -> Indenter:
    """블록 형상은 왼쪽 위 2×2 블록 중점을 기준으로 시작한다."""
    cells: Dict[str, Tuple[Sequence[Cell], Reference]] = {
        "single": ([(0, 0)], (0, 0)),
        "1x3":    ([(0, 0), (1, 0), (2, 0)], (0, 0)),
        "2x2":    ([(0, 0), (1, 0), (0, 1), (1, 1)], (0.5, 0.5)),
        "4x2":    ([(c, r) for r in range(2) for c in range(4)], (0.5, 0.5)),
        "2x4":    ([(c, r) for r in range(4) for c in range(2)], (0.5, 0.5)),
        "4x4":    ([(c, r) for r in range(4) for c in range(4)], (0.5, 0.5)),
        "L":      ([(0, 0), (0, 1), (0, 2), (1, 2)], (0, 2)),
    }
    if name not in cells:
        raise ValueError(f"Unknown indenter preset: {name}")
    pins, ref = cells[name]
    return Indenter(tuple(pins), ref, pixel_mm)


PRESETS = (("2x2", "2×2 start"), ("4x2", "4×2"), ("2x4", "2×4"), ("4x4", "4×4"))
