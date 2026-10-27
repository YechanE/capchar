"""측정 경로: 순서 프리셋, 번호 입력, 드로잉 리샘플 → 웨이포인트."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

import numpy as np

from core.frames import grid_to_base


@dataclass
class Waypoint:
    id: Union[int, str]       # 탁셀 번호, 또는 드로잉 점이면 'W3' 같은 이름
    p: np.ndarray             # 표면 위 점 (베이스 좌표, m)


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
