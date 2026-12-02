"""티칭 대략 자세 P1 · P2 · P3 저장 · 불러오기 (JSON).

파일 안의 자세는 펜던트 Move 화면(Feature = Base)과 같은 단위로 적는다:
위치 x · y · z [mm], 회전 rx · ry · rz [rad] (회전벡터). 프로그램 안에서는 m · rad로 쓴다.
GUI는 Record · 값 입력 · 불러오기 때마다 teach_points.json(최신)과 history/에 한 벌씩 자동 저장한다.
측정 기록 폴더의 meta.json에도 같은 내용(teach_record)이 남아, 그 파일에서 다시 불러올 수 있다.
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
from typing import List, Optional, Sequence

NAMES = ("P1", "P2", "P3")
POS_LIMIT_MM = 3000.0           # 이보다 먼 위치는 단위 실수(m를 mm 칸에)로 본다


def check_pose_mm(values: Sequence[float], name: str = "pose") -> List[float]:
    """[x, y, z mm, rx, ry, rz rad] 여섯 개가 유한한 수인지 보고 float 목록으로 돌려준다."""
    try:
        v = [float(x) for x in values]
    except (TypeError, ValueError):
        raise ValueError(f"{name}: six numbers are needed (x, y, z mm, rx, ry, rz rad)") from None
    if len(v) != 6:
        raise ValueError(f"{name}: six numbers are needed (x, y, z mm, rx, ry, rz rad), got {len(v)}")
    if not all(math.isfinite(x) for x in v):
        raise ValueError(f"{name}: every value must be a finite number")
    if max(abs(x) for x in v[:3]) > POS_LIMIT_MM:
        raise ValueError(f"{name}: position {v[:3]} mm is more than {POS_LIMIT_MM:.0f} mm from the base")
    if math.sqrt(sum(x * x for x in v[3:])) > 2 * math.pi + 1e-6:
        raise ValueError(f"{name}: rotation vector {v[3:]} rad is longer than 2π (degrees instead of radians?)")
    return v


def mm_from_m(pose: Sequence[float]) -> List[float]:
    return [*(float(x) * 1e3 for x in pose[:3]), *(float(x) for x in pose[3:6])]


def m_from_mm(pose: Sequence[float]) -> List[float]:
    return [*(float(x) * 1e-3 for x in pose[:3]), *(float(x) for x in pose[3:6])]


def to_dict(approx: Sequence[Optional[Sequence[float]]], taxels: Sequence[int] = (1, 4, 13),
            tcp: Optional[Sequence[float]] = None, saved_at: Optional[str] = None) -> dict:
    """approx: P1 · P2 · P3 자세 [m, rad] (없으면 None) → 파일에 쓸 dict."""
    pts = {}
    for name, tid, pose in zip(NAMES, taxels, approx):
        pts[name] = {"taxel": int(tid), "pose": None if pose is None else mm_from_m(pose)}
        if pose is not None:
            pts[name]["pose_si"] = [float(x) for x in pose]   # m · rad 원래 값: 다시 불러와도 비트까지 같게
    d = {"saved": saved_at or datetime.datetime.now().isoformat(timespec="seconds"),
         "units": "x y z mm, rx ry rz rad (rotation vector), robot base frame, TCP below",
         "points": pts}
    if tcp is not None:
        d["tcp"] = [float(x) for x in tcp]
    return d


def from_dict(d: dict) -> List[Optional[List[float]]]:
    """to_dict 형식 (또는 meta.json의 teach_record) → P1 · P2 · P3 자세 [m, rad], 없는 점은 None."""
    if isinstance(d, dict) and "points" not in d and isinstance(d.get("teach_record"), dict):
        d = d["teach_record"]                      # 측정 기록 폴더의 meta.json
    if not isinstance(d, dict) or not isinstance(d.get("points"), dict):
        raise ValueError("Not a teach-points file: no 'points' with P1, P2, P3")
    out: List[Optional[List[float]]] = []
    for name in NAMES:
        p = d["points"].get(name)
        pose = p.get("pose") if isinstance(p, dict) else p
        if pose is None:
            out.append(None)
            continue
        m = m_from_mm(check_pose_mm(pose, name))
        si = p.get("pose_si") if isinstance(p, dict) else None
        if isinstance(si, list) and len(si) == 6 and all(abs(float(a) - b) < 1e-9 for a, b in zip(si, m)):
            m = [float(x) for x in si]                 # mm 값을 손으로 고치지 않았으면 원래 값 그대로
        out.append(m)
    if all(p is None for p in out):
        raise ValueError("The file has no recorded point (P1, P2 and P3 are all empty)")
    return out


def save(folder, approx, taxels=(1, 4, 13), tcp=None) -> pathlib.Path:
    """folder/teach_points.json(최신)을 덮어쓰고 folder/history/에 시각을 붙인 사본을 남긴다. 최신 파일 경로를 돌려준다."""
    folder = pathlib.Path(folder)
    (folder / "history").mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    text = json.dumps(to_dict(approx, taxels, tcp, now.isoformat(timespec="seconds")), indent=2, ensure_ascii=False)
    latest = folder / "teach_points.json"
    latest.write_text(text + "\n", encoding="utf-8")
    stem = f"teach_points_{now:%Y-%m-%d_%H%M%S}"
    hist, k = folder / "history" / f"{stem}.json", 2
    while hist.exists():
        hist, k = folder / "history" / f"{stem}_{k}.json", k + 1
    hist.write_text(text + "\n", encoding="utf-8")
    return latest


def load(path) -> List[Optional[List[float]]]:
    path = pathlib.Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError:
        raise ValueError(f"{path.name}: not a text file") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{path.name}: not valid JSON ({e.msg}, line {e.lineno})") from None
    try:
        return from_dict(d)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from None
