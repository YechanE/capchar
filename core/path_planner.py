"""측정 경로: 순서 프리셋, 번호 입력, 드로잉 리샘플 → 웨이포인트."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.frames import grid_to_base


@dataclass
class Waypoint:
    id: Union[int, str]       # 탁셀 번호, 또는 드로잉 점이면 'W3' 같은 이름
    p: np.ndarray             # 표면 위 점 (베이스 좌표, m)
    rv: Optional[np.ndarray] = None   # 이 점에서 쓸 툴 자세 (회전벡터). None이면 측정 기본 자세 (센서 법선)


def order_preset(name: str, n: int = 4, seed=None) -> List[int]:
    rows = [[r * n + c + 1 for c in range(n)] for r in range(n)]
    if name == "raster":
        return [i for row in rows for i in row]
    if name == "snake":
        return [i for r, row in enumerate(rows) for i in (row if r % 2 == 0 else row[::-1])]
    if name == "random":
        seq = [i for row in rows for i in row]
        random.Random(seed).shuffle(seq)
        return seq
    raise ValueError(f"Unknown preset: {name}")


def parse_order(text: str, n: int = 4) -> List[int]:
    """'1-4, 8-5, 9' → [1, 2, 3, 4, 8, 7, 6, 5, 9]"""
    out: List[int] = []
    for tok in text.replace(" ", "").split(","):
        if not tok:
            continue
        try:
            if "-" in tok:
                a, b = map(int, tok.split("-"))
                step = 1 if b >= a else -1
                out += list(range(a, b + step, step))
            else:
                out.append(int(tok))
        except ValueError:
            raise ValueError(f"Cannot read '{tok}': use numbers, commas and ranges such as 8-5") from None
    bad = sorted({i for i in out if not 1 <= i <= n * n})
    if bad:
        raise ValueError(f"Taxel numbers outside 1–{n * n}: {bad}")
    return out


def resample_polyline(pts_mm: Sequence[Sequence[float]], spacing_mm: float) -> np.ndarray:
    """GUI에서 그린 선을 일정 간격의 점으로."""
    pts = np.asarray(pts_mm, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.arange(0.0, s[-1] + 1e-9, spacing_mm)
    return np.column_stack([np.interp(targets, s, pts[:, k]) for k in range(2)])


def waypoints_from_order(order: Sequence[int], centers: Dict[int, np.ndarray]) -> List[Waypoint]:
    return [Waypoint(i, np.asarray(centers[i], float)) for i in order]


def waypoints_from_stroke(stroke_mm, p1, p2, p3, pitch_mm: float, spacing_mm: float, n: int = 4) -> List[Waypoint]:
    pts = resample_polyline(stroke_mm, spacing_mm)
    return [Waypoint(f"W{k + 1}", grid_to_base(p1, p2, p3, u, v, pitch_mm, n)) for k, (u, v) in enumerate(pts)]


# ── GUI 경로 모델 ─────────────────────────────────────────────────
# 그리드 좌표 (u, v) [mm]: 탁셀 1 중심이 원점, u = 열 방향 (탁셀 1 → 4), v = 행 방향 (탁셀 1 → 13),
# 설계 피치 단위. 화면의 미리보기와 실제 웨이포인트가 같은 함수(PathSpec)에서 나오게 한다.

def taxel_uv(tid: int, pitch_mm: float, n: int = 4) -> np.ndarray:
    r, c = divmod(tid - 1, n)
    return np.array([c * pitch_mm, r * pitch_mm])


def base_to_grid(p, p1, p2, p3, pitch_mm: float, n: int = 4) -> np.ndarray:
    """grid_to_base의 역: 베이스 좌표 점을 그리드 (u, v) [mm]로. 표면에서 떨어진 성분은 버린다."""
    p1 = np.asarray(p1, float)
    E = np.column_stack([(np.asarray(p2, float) - p1) / (n - 1), (np.asarray(p3, float) - p1) / (n - 1)])
    ab = np.linalg.lstsq(E, np.asarray(p, float) - p1, rcond=None)[0]
    return ab * pitch_mm


@dataclass
class PathSpec:
    """GUI에서 정한 경로 하나.

    kind = "order":  탁셀 번호 순서 (프리셋, 클릭, 번호 입력, 번호 CSV)
    kind = "points": 그리드 위 점 (드로잉 리샘플, 좌표 CSV)
    """
    kind: str
    order: List[int] = None
    uv_mm: np.ndarray = None
    source: str = ""

    @classmethod
    def from_order(cls, order: Sequence[int], source: str = "order") -> "PathSpec":
        return cls("order", order=[int(i) for i in order], source=source)

    @classmethod
    def from_points(cls, uv_mm, source: str = "points") -> "PathSpec":
        uv = np.asarray(uv_mm, float).reshape(-1, 2)
        return cls("points", uv_mm=uv, source=source)

    @classmethod
    def from_stroke(cls, stroke_mm, spacing_mm: float) -> "PathSpec":
        return cls.from_points(resample_polyline(stroke_mm, spacing_mm), source="draw")

    def __len__(self) -> int:
        return len(self.order) if self.kind == "order" else len(self.uv_mm)

    def labels(self) -> List[Union[int, str]]:
        """웨이포인트 id와 같은 이름 (탁셀 번호 또는 W1, W2 …)."""
        if self.kind == "order":
            return list(self.order)
        return [f"W{k + 1}" for k in range(len(self.uv_mm))]

    def preview_uv(self, pitch_mm: float, n: int = 4) -> np.ndarray:
        """화면에 그릴 점 (N, 2) [mm]."""
        if self.kind == "order":
            return np.array([taxel_uv(i, pitch_mm, n) for i in self.order]).reshape(-1, 2)
        return np.array(self.uv_mm, float)

    def waypoints(self, p1, p2, p3, pitch_mm: float, n: int = 4) -> List[Waypoint]:
        """티칭한 세 점으로 실제 웨이포인트를 만든다."""
        if self.kind == "order":
            from core.frames import taxel_points
            return waypoints_from_order(self.order, taxel_points(p1, p2, p3, n))
        return [Waypoint(lab, grid_to_base(p1, p2, p3, u, v, pitch_mm, n))
                for lab, (u, v) in zip(self.labels(), self.uv_mm)]

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "source": self.source}
        if self.kind == "order":
            d["order"] = list(self.order)
        else:
            d["uv_mm"] = np.round(self.uv_mm, 4).tolist()
        return d


def load_path_csv(path, n: int = 4) -> PathSpec:
    """경로 CSV 읽기. 머리줄이 'taxel'이면 번호 순서, 'u_mm,v_mm'이면 그리드 좌표 [mm]."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError("The CSV is empty")
    head = [c.strip().lower() for c in rows[0]]
    body = rows[1:]
    if "taxel" in head:
        k = head.index("taxel")
        order = [int(float(r[k])) for r in body]
        bad = sorted({i for i in order if not 1 <= i <= n * n})
        if bad:
            raise ValueError(f"Taxel numbers outside 1–{n * n}: {bad}")
        return PathSpec.from_order(order, source="csv")
    if "u_mm" in head and "v_mm" in head:
        ku, kv = head.index("u_mm"), head.index("v_mm")
        return PathSpec.from_points([[float(r[ku]), float(r[kv])] for r in body], source="csv")
    raise ValueError("The header must be 'taxel' or 'u_mm,v_mm'")


def save_path_csv(spec: PathSpec, path, pitch_mm: float, n: int = 4):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if spec.kind == "order":
            w.writerow(["taxel"])
            w.writerows([[i] for i in spec.order])
        else:
            w.writerow(["u_mm", "v_mm"])
            w.writerows([[f"{u:.4f}", f"{v:.4f}"] for u, v in spec.preview_uv(pitch_mm, n)])


# ── 인덴터 맞춤 경로: 센서 경계 안 · 2.75 mm · 끝 맞춤 ─────────────────────
# 경계가 사각형이라 TCP 허용 범위도 사각형이고 u, v를 따로 정할 수 있다 (윤곽의 최소·최대만 필요).
# 축마다: 허용 길이 L = (n − 1)·step + r. r ≤ edge_min이면 n점을 가운데에, 크면 왼쪽 끝부터 step으로 n점 + 오른쪽 끝점.
# 후보 8개를 인덴터 9개로 비교해 고른 방법 (덮임이 최대이면서 가장 고르게 누르고 짧은 칸이 줄 끝에만 생김).

def sensor_bounds(bounds) -> Tuple[float, float, float, float]:
    """[lo, hi] (두 축 같음) 또는 [u0, u1, v0, v1] → (u0, u1, v0, v1) [mm]."""
    b = [float(x) for x in bounds]
    if len(b) == 2:
        return b[0], b[1], b[0], b[1]
    if len(b) == 4:
        return b[0], b[1], b[2], b[3]
    raise ValueError(f"Sensor bounds need 2 or 4 numbers: {bounds}")


def fit_axis(a: float, b: float, step: float = 2.75, edge_min: float = 0.5) -> List[float]:
    """허용 범위 [a, b] 안의 점. 간격 step, 끝까지 닿도록 마지막 칸만 짧게 (남는 길이가 edge_min 이하면 가운데 맞춤)."""
    L = b - a
    if L < -1e-9:
        return []
    n = int(math.floor(max(L, 0.0) / step + 1e-9)) + 1
    r = max(L - (n - 1) * step, 0.0)
    if r <= edge_min + 1e-12:
        return [a + r / 2 + k * step for k in range(n)]
    return [a + k * step for k in range(n)] + [b]


def allowed_range(indenter, bounds) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """인덴터 전체가 경계 안에 있도록 TCP가 갈 수 있는 범위 ((u_lo, u_hi), (v_lo, v_hi)) [mm]."""
    u0, u1, v0, v1 = sensor_bounds(bounds)
    eu0, eu1, ev0, ev1 = indenter.extent_mm()
    return (u0 - eu0, u1 - eu1), (v0 - ev0, v1 - ev1)


def snake_grid(us: Sequence[float], vs: Sequence[float]) -> np.ndarray:
    """줄마다 방향을 바꿔 잇는다 (이웃한 점 사이 = 격자 간격)."""
    out = []
    for i, v in enumerate(vs):
        out += [(u, v) for u in (us if i % 2 == 0 else list(us)[::-1])]
    return np.array(out, float).reshape(-1, 2)


def outside_points(indenter, uv_points, bounds, tol: float = 1e-6) -> List[int]:
    """인덴터 일부가 센서 경계 밖으로 나가는 경로 점의 순번."""
    (ua, ub), (va, vb) = allowed_range(indenter, bounds)
    pts = np.asarray(uv_points, float).reshape(-1, 2)
    bad = (pts[:, 0] < ua - tol) | (pts[:, 0] > ub + tol) | (pts[:, 1] < va - tol) | (pts[:, 1] > vb + tol)
    return [int(i) for i in np.flatnonzero(bad)]


def coverage_pct(indenter, uv_points, bounds, res_mm: float = 0.1) -> float:
    """센서 경계 사각형 중 경로의 인덴터가 한 번이라도 누르는 면적 [%] (res_mm 간격 표본)."""
    from core.indenter import points_in_polygon
    u0, u1, v0, v1 = sensor_bounds(bounds)
    gu = np.arange(u0 + res_mm / 2, u1, res_mm)
    gv = np.arange(v0 + res_mm / 2, v1, res_mm)
    grid = np.column_stack([a.ravel() for a in np.meshgrid(gu, gv)])
    hit = np.zeros(len(grid), bool)
    polys = indenter.polygons_mm()
    for p in np.asarray(uv_points, float).reshape(-1, 2):
        for poly in polys:
            lo, hi = poly.min(axis=0) + p, poly.max(axis=0) + p
            box = (grid[:, 0] >= lo[0]) & (grid[:, 0] <= hi[0]) & (grid[:, 1] >= lo[1]) & (grid[:, 1] <= hi[1])
            idx = np.flatnonzero(box & ~hit)
            if len(idx):
                hit[idx] |= points_in_polygon(grid[idx], poly + p)
    return float(hit.mean() * 100.0)


@dataclass
class FitResult:
    spec: PathSpec
    allowed: Tuple[Tuple[float, float], Tuple[float, float]]
    bounds: Tuple[float, float, float, float]
    step_mm: float
    edge_min_mm: float
    coverage_pct: float
    shortest_mm: float

    def to_dict(self) -> dict:
        return {"method": "edge-fit snake", "bounds_mm": list(self.bounds), "step_mm": self.step_mm,
                "edge_min_mm": self.edge_min_mm, "points": len(self.spec), "coverage_pct": round(self.coverage_pct, 2),
                "shortest_step_mm": round(self.shortest_mm, 4),
                "allowed_tcp_mm": [list(map(lambda x: round(x, 4), r)) for r in self.allowed]}


def fit_path(indenter, bounds, step_mm: float = 2.75, edge_min_mm: float = 0.5) -> FitResult:
    """인덴터가 센서 경계를 벗어나지 않으면서 센서를 거의 꽉 채우는 지그재그 경로."""
    if not step_mm > 0:
        raise ValueError(f"Step must be positive: {step_mm}")
    (ua, ub), (va, vb) = allowed_range(indenter, bounds)
    if ub < ua - 1e-9 or vb < va - 1e-9:
        u0, u1, v0, v1 = sensor_bounds(bounds)
        eu0, eu1, ev0, ev1 = indenter.extent_mm()
        raise ValueError(f"The indenter ({eu1 - eu0:.2f} × {ev1 - ev0:.2f} mm) does not fit inside the sensor area "
                         f"({u1 - u0:.2f} × {v1 - v0:.2f} mm)")
    us = fit_axis(ua, max(ub, ua), step_mm, edge_min_mm)
    vs = fit_axis(va, max(vb, va), step_mm, edge_min_mm)
    uv = snake_grid(us, vs)
    steps = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    spec = PathSpec.from_points(uv, source="fit")
    return FitResult(spec, ((ua, ub), (va, vb)), sensor_bounds(bounds), float(step_mm), float(edge_min_mm),
                     coverage_pct(indenter, uv, bounds), float(steps.min()) if len(steps) else 0.0)
