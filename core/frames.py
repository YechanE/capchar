"""센서 표면 좌표계 (계획서 §5).

탁셀 1·4·13 중심을 프로빙한 세 점 P1, P2, P3(베이스 좌표, m)로
- 센서 좌표계 T (x̂: P1→P2, ẑ: 표면 법선 위쪽, ŷ = ẑ × x̂)
- 16개 탁셀 중심 (세 점 보간 → 피치·회전 자동 반영)
- 압자가 표면에 수직으로 향하는 UR 자세
를 계산한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def _arr(p) -> np.ndarray:
    return np.asarray(p, dtype=float)


def tool_z(rotvec) -> np.ndarray:
    """툴 Z축 단위벡터 (베이스 좌표). 압자가 향한 쪽 = 누르는 쪽."""
    return Rotation.from_rotvec(_arr(rotvec)).apply([0.0, 0.0, 1.0])


def sensor_frame(p1, p2, p3) -> np.ndarray:
    """P1 = 탁셀 1, P2 = 탁셀 4, P3 = 탁셀 13 중심 → 4×4 변환행렬 (원점 P1).
    법선 ẑ는 세 점이 이루는 평면에 수직이라, 점들 사이 높이 차이가 그대로 기울기가 된다."""
    p1, p2, p3 = _arr(p1), _arr(p2), _arr(p3)
    x = p2 - p1
    x /= np.linalg.norm(x)
    z = np.cross(x, p3 - p1)
    z /= np.linalg.norm(z)
    if z[2] < 0:                         # 법선이 위(베이스 +Z 쪽)를 향하게
        z = -z
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p1
    return T


ROW_DIRS = ("+X", "-X", "+Y", "-Y", "Tool X")


def level_grid_axes(row_dir: str, flip_cols: bool = False, tool_rotvec=None):
    """센서가 베이스 바닥과 평행하다고 보고 행(탁셀 1 → n)과 열(1 → n(n−1)+1) 방향 단위벡터를 정한다 (한 점 티칭).

    row_dir: 베이스 축 "+X" "-X" "+Y" "-Y" (펜던트 Feature = Base 기준), 또는 "Tool X" (지금 툴 X를 수평면에 투영).
    열 방향은 위에서 볼 때 행 방향을 반시계로 90° 돌린 쪽 (+X → +Y). flip_cols면 반대쪽.
    """
    if row_dir == "Tool X":
        x = Rotation.from_rotvec(_arr(tool_rotvec)).as_matrix()[:, 0].copy()
        x[2] = 0.0
        if np.linalg.norm(x) < 1e-3:
            raise ValueError("Tool X is nearly vertical: choose a base axis for the row direction")
    else:
        axes = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0)}
        if row_dir not in axes:
            raise ValueError(f"Unknown row direction: {row_dir}")
        x = _arr(axes[row_dir])
    x = x / np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    return x, (-y if flip_cols else y)


def tilt_deg(T: np.ndarray) -> float:
    """센서 법선과 베이스 Z 사이 각 [°]."""
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0))))


def taxel_points(p1, p2, p3, n: int = 4) -> Dict[int, np.ndarray]:
    """세 점을 보간한 n×n 탁셀 중심. 번호는 1부터, 행 우선 (1–4가 첫 행)."""
    p1, p2, p3 = _arr(p1), _arr(p2), _arr(p3)
    ex, ey = (p2 - p1) / (n - 1), (p3 - p1) / (n - 1)
    return {r * n + c + 1: p1 + c * ex + r * ey for r in range(n) for c in range(n)}


def grid_map(p1, p2, p3, pitch_mm: float, n: int = 4) -> np.ndarray:
    """기록한 세 점을 꼭 지나는 센서 좌표 변환 G (4×4, 아핀): G @ [u, v, h, 1] (mm) = 베이스 [x, y, z, 1] (m).

    u · v는 grid_to_base · taxel_points와 같은 보간이라 P1 = (0, 0), P2(탁셀 n) = ((n−1)·피치, 0),
    P3(탁셀 n(n−1)+1) = (0, (n−1)·피치)에 정확히 놓인다. 세 점 사이 거리나 각이 설계와 달라도(거울 배치 포함) 그대로 따른다.
    h는 세 점이 이루는 평면에서 법선(위쪽) 방향 높이라 세 점 모두 h = 0.
    """
    p1 = _arr(p1)
    span = (n - 1) * pitch_mm
    G = np.eye(4)
    G[:3, 0] = (_arr(p2) - p1) / span                  # m / mm
    G[:3, 1] = (_arr(p3) - p1) / span
    G[:3, 2] = sensor_frame(p1, p2, p3)[:3, 2] * 1e-3  # 평면에 수직이라 h는 평면에서의 실제 거리
    G[:3, 3] = p1
    return G


def to_grid(G: np.ndarray, p) -> np.ndarray:
    """베이스 점 p [m] → 센서 좌표 [u, v, h] mm (grid_map의 역)."""
    G = _arr(G)
    return np.linalg.solve(G[:3, :3], _arr(p)[:3] - G[:3, 3])


def grid_to_base(p1, p2, p3, u_mm: float, v_mm: float, pitch_mm: float, n: int = 4) -> np.ndarray:
    """GUI 드로잉 좌표 (탁셀 1 중심 기준, 설계 피치 단위 mm) → 베이스 좌표."""
    p1 = _arr(p1)
    ex, ey = (_arr(p2) - p1) / (n - 1), (_arr(p3) - p1) / (n - 1)
    return p1 + (u_mm / pitch_mm) * ex + (v_mm / pitch_mm) * ey


@dataclass
class TeachCheck:
    pitch_x_mm: float
    pitch_y_mm: float
    axis_angle_deg: float
    tilt_deg: float
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings


def check_teach(p1, p2, p3, pitch_mm: float, n: int = 4,
                pitch_tol_mm: float = 0.1, angle_tol_deg: float = 1.0) -> TeachCheck:
    """계산된 피치와 두 축 사이 각을 설계값과 비교한다.

    세 점을 맞출 때 수평 오차가 점마다 ±0.1 mm면 18 mm 영역에서 축 사이 각이 최대 약 0.6° 틀어진다.
    각이 틀어지면 보간한 그리드가 비스듬해지므로, 경고에 맨 끝 탁셀이 밀리는 거리를 같이 적는다.
    """
    p1 = _arr(p1)
    ex, ey = (_arr(p2) - p1) / (n - 1), (_arr(p3) - p1) / (n - 1)
    px, py = np.linalg.norm(ex) * 1e3, np.linalg.norm(ey) * 1e3
    ang = float(np.degrees(np.arccos(np.clip(ex @ ey / (np.linalg.norm(ex) * np.linalg.norm(ey)), -1, 1))))
    warn = []
    if abs(px - pitch_mm) > pitch_tol_mm or abs(py - pitch_mm) > pitch_tol_mm:
        warn.append(f"Pitch {px:.3f} / {py:.3f} mm (design {pitch_mm} mm, tolerance ±{pitch_tol_mm} mm)")
    if abs(ang - 90.0) > angle_tol_deg:
        corner = (n - 1) * pitch_mm * math.tan(math.radians(abs(ang - 90.0)))
        warn.append(f"Axis angle {ang:.2f}° (tolerance 90 ± {angle_tol_deg}°): the far-corner taxel shifts by about {corner:.2f} mm")
    return TeachCheck(float(px), float(py), ang, tilt_deg(sensor_frame(p1, p2, p3)), warn)


def teach_mismatch(p1, p2, p3, pitch_mm: float, n: int = 4, span_tol_mm: float = 1.0, angle_tol_deg: float = 3.0,
                   height_tol_mm: float = 1.0) -> List[str]:
    """세 점이 탁셀 1 · n · n(n−1)+1로 보기 어려울 만큼 틀렸으면 사람이 읽을 설명 줄을 돌려준다 (괜찮으면 빈 목록).

    check_teach보다 너그러운 기준: 접촉 없이 손으로 맞춘 점도 1 mm 안팎이면 넘어간다.
    P1이 기준이라 P1은 탓하지 않는다 (좌표계는 P1에 고정, P4 · P13은 방향과 간격만 정한다).
    """
    p1, p2, p3 = _arr(p1) * 1e3, _arr(p2) * 1e3, _arr(p3) * 1e3
    span = (n - 1) * pitch_mm
    d4, d13 = p2 - p1, p3 - p1
    l4, l13 = float(np.linalg.norm(d4[:2])), float(np.linalg.norm(d13[:2]))
    ang = float(np.degrees(np.arccos(np.clip(d4[:2] @ d13[:2] / max(l4 * l13, 1e-12), -1, 1))))
    bad = (abs(l4 - span) > span_tol_mm or abs(l13 - span) > span_tol_mm or abs(ang - 90.0) > angle_tol_deg
           or abs(d4[2]) > height_tol_mm or abs(d13[2]) > height_tol_mm)
    if not bad:
        return []
    lines = [f"P1 → P{n}: {l4:.2f} mm (design {span:.2f})",
             f"P1 → P{n * (n - 1) + 1}: {l13:.2f} mm (design {span:.2f})",
             f"Angle between them: {ang:.1f}° (design 90°)",
             f"Height of P{n} / P{n * (n - 1) + 1} from P1: {d4[2]:+.2f} / {d13[2]:+.2f} mm (design 0 on a level sensor)",
             f"P1 is the reference and stays where it was recorded; P{n} and P{n * (n - 1) + 1} only set the "
             f"directions and spacing from it."]
    return lines


def closest_rotvec(r: Sequence[float], ref: Sequence[float]) -> np.ndarray:
    """같은 회전을 나타내는 두 회전벡터(θ·a, (θ−2π)·a) 중 ref에 가까운 쪽.
    압자가 아래를 향하면 회전각이 π 근처라 표현이 뒤집히기 쉬워서 로그·보간을 매끄럽게 하려는 것."""
    r = _arr(r)
    ang = np.linalg.norm(r)
    if ang < 1e-9:
        return r
    alt = r * (1.0 - 2.0 * math.pi / ang)
    return alt if np.linalg.norm(alt - _arr(ref)) < np.linalg.norm(r - _arr(ref)) else r


def rotate_about_flange(pose: Sequence[float], tcp: Sequence[float], deg: float) -> np.ndarray:
    """마지막 관절(J6)만 deg만큼 돌렸을 때의 TCP 자세. tcp: 플랜지 → 압자 끝 [x, y, z, rx, ry, rz].
    J6은 플랜지 Z축 둘레로 돌므로, 압자 끝이 그 축에서 떨어져 있으면 끝은 축 둘레로 원을 그리며 옮겨 간다."""
    Rt = Rotation.from_rotvec(_arr(tcp[3:6]))
    Rf = Rotation.from_rotvec(_arr(pose[3:6])) * Rt.inv()          # 플랜지 자세
    pf = _arr(pose[:3]) - Rf.apply(_arr(tcp[:3]))
    Rf2 = Rf * Rotation.from_euler("z", deg, degrees=True)          # 플랜지 자기 Z축 둘레
    return np.array([*(pf + Rf2.apply(_arr(tcp[:3]))), *closest_rotvec((Rf2 * Rt).as_rotvec(), pose[3:6])])


def tool_rotvec(T: np.ndarray, ref: Sequence[float] = (math.pi, 0.0, 0.0)) -> np.ndarray:
    """툴 Z = −법선(표면을 향함), 툴 X = 센서 x̂인 자세의 회전벡터."""
    x, y, z = T[:3, 0], T[:3, 1], T[:3, 2]
    Rt = np.column_stack([x, -y, -z])    # 행렬식 +1 유지
    return closest_rotvec(Rotation.from_matrix(Rt).as_rotvec(), ref)


def _tool_z_to(current: Sequence[float], z) -> np.ndarray:
    """툴 Z를 z 방향으로 세운 자세. 툴 X는 지금 툴 X를 z에 수직인 면에 투영한 방향 (요 각은 유지)."""
    R = Rotation.from_rotvec(_arr(current)).as_matrix()
    z = _arr(z) / np.linalg.norm(z)
    x = R[:, 0] - (R[:, 0] @ z) * z
    if np.linalg.norm(x) < 1e-6:                 # 툴 X가 거의 z와 나란하면 툴 Y로 정한다
        x = np.cross(R[:, 1], z)
    x /= np.linalg.norm(x)
    Rt = np.column_stack([x, np.cross(z, x), z])
    return closest_rotvec(Rotation.from_matrix(Rt).as_rotvec(), current)


def vertical_rotvec(current: Sequence[float]) -> np.ndarray:
    """툴 Z = 베이스 −Z (연직 아래)인 자세. 툴 X는 지금 툴 X를 수평면에 투영한 방향 (요 각은 유지)."""
    return _tool_z_to(current, [0.0, 0.0, -1.0])


def normal_rotvec(current: Sequence[float], T: np.ndarray) -> np.ndarray:
    """툴 Z = 센서 법선 반대 (압자 면이 세 점 평면과 평행). 툴 X는 지금 툴 X를 센서 면에 투영한 방향이라
    요 각(tool_angles의 yaw)은 그대로, 기울기만 바뀐다. 측정 · Go to · 수동 누르기의 '센서와 평행' 자세."""
    return _tool_z_to(current, -_arr(T)[:3, 2])


@dataclass
class ToolAngles:
    tilt_vertical_deg: float           # 툴 Z와 베이스 −Z 사이 각
    tilt_surface_deg: float = math.nan  # 툴 Z와 센서 법선 반대 사이 각 (0이면 표면에 수직)
    yaw_deg: float = math.nan           # 툴 X를 표면에 투영했을 때 센서 x̂와 이루는 각
    su_mm: float = math.nan             # TCP의 센서 좌표 (탁셀 1 중심 원점, x̂ · ŷ · 법선)
    sv_mm: float = math.nan
    sh_mm: float = math.nan             # 표면에서의 높이 (+ = 위)


def tool_angles(pose: Sequence[float], T=None, G=None) -> ToolAngles:
    """지금 압자가 얼마나 수직·수평인지 (GUI 표시, robot.csv 기록).
    G(grid_map)가 있으면 센서 좌표 su · sv · sh는 기록한 세 점을 꼭 지나는 보간으로 낸다 (없으면 직교 좌표계 T)."""
    R = Rotation.from_rotvec(_arr(pose[3:6])).as_matrix()
    tz, tx = R[:, 2], R[:, 0]
    tv = float(np.degrees(np.arccos(np.clip(-tz[2], -1.0, 1.0))))
    if T is None:
        return ToolAngles(tv)
    n, ex, ey = T[:3, 2], T[:3, 0], T[:3, 1]
    ts = float(np.degrees(np.arccos(np.clip(-tz @ n, -1.0, 1.0))))
    xp = tx - (tx @ n) * n
    yaw = float(np.degrees(np.arctan2(xp @ ey, xp @ ex)))
    if G is not None:
        su, sv, sh = to_grid(G, pose[:3])
        return ToolAngles(tv, ts, yaw, float(su), float(sv), float(sh))
    d = (_arr(pose[:3]) - T[:3, 3]) * 1e3
    return ToolAngles(tv, ts, yaw, float(d @ ex), float(d @ ey), float(d @ n))


def tool_pose(T: np.ndarray, p, h: float = 0.0, rotvec=None) -> List[float]:
    """표면 위 점 p에서 법선 방향으로 h [m] 떨어진 UR 자세 [x, y, z, rx, ry, rz]."""
    pos = _arr(p) + h * T[:3, 2]
    rv = tool_rotvec(T) if rotvec is None else _arr(rotvec)
    return [float(v) for v in (*pos, *rv)]
