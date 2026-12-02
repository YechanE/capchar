"""인덴터 형상 파일(*.txt): 바닥면 윤곽을 꼭짓점으로 적은 텍스트 (indenter_shapes/README.md 형식).

파일 좌표는 위에서 내려다본 모습으로 +X 오른쪽, +Y 위쪽이고 원점이 인덴터 중심(= 로봇 TCP)이다.
앱 그리드는 v가 아래쪽(탁셀 1 → 13)이므로 읽을 때 (u, v) = (x, −y)로 바꾼다. 그림은 그대로이고 부호만 바뀐다.
검사 규칙은 indenter_shapes/render_shape.py와 같다 (형식 오류 · 방향 불일치 · 교차하는 변은 거부).
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import List, Tuple

REQUIRED_KEYS = ("name", "unit", "order")
OPTIONAL_KEYS = ("description",)
UNIT_MM = {"mm": 1.0, "um": 1e-3}


@dataclass(frozen=True)
class ShapeFile:
    name: str
    unit: str
    order: str                                   # "ccw" | "cw" (파일에 적은 방향, 위에서 본 기준)
    description: str
    vertices: Tuple[Tuple[float, float], ...]    # 파일 좌표 (x, y) [mm], +Y 위

    def outline_uv(self) -> Tuple[Tuple[float, float], ...]:
        """앱 그리드 좌표 (u, v) = (x, −y) [mm]. TCP 기준."""
        return tuple((x, -y) for x, y in self.vertices)

    def area_mm2(self) -> float:
        return abs(signed_area(self.vertices))

    def centroid(self) -> Tuple[float, float]:
        """파일 좌표 무게중심 [mm]."""
        return centroid(self.vertices)


def signed_area(vertices) -> float:
    n = len(vertices)
    return 0.5 * math.fsum(vertices[i][0] * vertices[(i + 1) % n][1] - vertices[(i + 1) % n][0] * vertices[i][1]
                           for i in range(n))


def centroid(vertices) -> Tuple[float, float]:
    a = signed_area(vertices)
    n = len(vertices)
    cx = cy = 0.0
    for i in range(n):
        (x0, y0), (x1, y1) = vertices[i], vertices[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    return cx / (6 * a), cy / (6 * a)


def _segments_cross(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 1e-12) - (v < -1e-12)

    def on_segment(a, b, c):
        return (min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12
                and min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12)

    o1, o2, o3, o4 = orient(p1, p2, q1), orient(p1, p2, q2), orient(q1, q2, p1), orient(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    return any(o == 0 and on_segment(a, b, c) for o, a, b, c in
               ((o1, p1, p2, q1), (o2, p1, p2, q2), (o3, q1, q2, p1), (o4, q1, q2, p2)))


def parse_shape_text(text: str, source: str = "shape") -> ShapeFile:
    """형상 파일 내용을 읽고 검사한다. 규칙 위반이면 ValueError (어느 줄인지 포함)."""
    meta, vertices, in_vertices = {}, [], False
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        where = f"{source}:{lineno}"
        if in_vertices:
            parts = line.replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError(f"{where}: a vertex needs two values 'x, y': {raw.strip()!r}")
            try:
                vertices.append((float(parts[0]), float(parts[1])))
            except ValueError:
                raise ValueError(f"{where}: not a number: {raw.strip()!r}") from None
            continue
        key, sep, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not sep:
            raise ValueError(f"{where}: expected 'key: value': {raw.strip()!r}")
        if key == "vertices":
            if value:
                raise ValueError(f"{where}: nothing may follow 'vertices:'")
            in_vertices = True
        elif key in REQUIRED_KEYS or key in OPTIONAL_KEYS:
            if key in meta:
                raise ValueError(f"{where}: '{key}' appears twice")
            meta[key] = value
        else:
            raise ValueError(f"{where}: unknown key '{key}'")

    missing = [k for k in REQUIRED_KEYS if not meta.get(k)]
    if missing:
        raise ValueError(f"{source}: missing keys: {', '.join(missing)}")
    if not in_vertices:
        raise ValueError(f"{source}: no 'vertices:' line")
    unit, order = meta["unit"].lower(), meta["order"].lower()
    if unit not in UNIT_MM:
        raise ValueError(f"{source}: unit must be mm or um (got '{meta['unit']}')")
    if order not in ("ccw", "cw"):
        raise ValueError(f"{source}: order must be ccw or cw (got '{meta['order']}')")

    if len(vertices) >= 4 and vertices[0] == vertices[-1]:
        raise ValueError(f"{source}: the last vertex repeats the first; the outline closes by itself, remove it")
    if len(vertices) < 3:
        raise ValueError(f"{source}: an outline needs at least 3 vertices (got {len(vertices)})")
    n = len(vertices)
    for i in range(n):
        if vertices[i] == vertices[(i + 1) % n]:
            raise ValueError(f"{source}: vertices {i + 1} and {(i + 1) % n + 1} are the same point")
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _segments_cross(vertices[i], vertices[(i + 1) % n], vertices[j], vertices[(j + 1) % n]):
                raise ValueError(f"{source}: edges {i + 1}→{(i + 1) % n + 1} and {j + 1}→{(j + 1) % n + 1} cross")
    area = signed_area(vertices)
    if abs(area) < 1e-12:
        raise ValueError(f"{source}: the outline has zero area")
    actual = "ccw" if area > 0 else "cw"
    if actual != order:
        raise ValueError(f"{source}: order is {order} but the vertices run {actual}")

    k = UNIT_MM[unit]
    return ShapeFile(meta["name"], unit, order, meta.get("description", ""),
                     tuple((x * k, y * k) for x, y in vertices))


def load_shape(path) -> ShapeFile:
    path = pathlib.Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path.name}: not a UTF-8 text file") from None
    return parse_shape_text(text, path.name)


def shape_files(folder) -> List[pathlib.Path]:
    """폴더 안의 형상 파일 (*.txt, README 제외)."""
    return sorted(p for p in pathlib.Path(folder).glob("*.txt") if p.is_file())
