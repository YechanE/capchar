"""UR 로봇 순기구학 (화면 그림용)과 수치 역기구학 (관절 값을 주지 않는 가짜 로봇을 그릴 때만).

DH 값은 Universal Robots 공개 값. UR5e는 실제 장비의 관절 값으로 맞춰 봤다:
RTDE가 준 TCP 위치와 0.6 mm 안 (2026-10-26, TCP [0, 0, 0.115]).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DH = {
    "UR5e": dict(d=(0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996), a=(0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)),
    "UR5": dict(d=(0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823), a=(0.0, -0.425, -0.39225, 0.0, 0.0, 0.0)),
}
ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)
SEED = (0.0, -1.3, 1.9, -2.17, -math.pi / 2, 0.0)   # 팔꿈치 위, 툴 아래 (센서를 누르는 자세)


def pose_matrix(pose: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(list(pose[3:6])).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def frames(q: Sequence[float], model: str = "UR5e") -> list:
    """베이스와 관절 6개 뒤의 4×4 변환 (7개). 마지막이 플랜지."""
    d, a = DH[model]["d"], DH[model]["a"]
    T = np.eye(4)
    out = [T]
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        A = np.array([[ct, -st * ca, st * sa, a[i] * ct],
                      [st, ct * ca, -ct * sa, a[i] * st],
                      [0.0, sa, ca, d[i]],
                      [0.0, 0.0, 0.0, 1.0]])
        T = T @ A
        out.append(T)
    return out


def joint_points(q: Sequence[float], tcp: Optional[Sequence[float]] = None, model: str = "UR5e") -> np.ndarray:
    """그릴 점들 (베이스, 관절 1–6 원점, 플랜지, [TCP]) [m], (N, 3)."""
    fr = frames(q, model)
    pts = [f[:3, 3] for f in fr]
    if tcp is not None:
        pts.append((fr[-1] @ pose_matrix(tcp))[:3, 3])
    return np.array(pts)


def ik_near(pose: Sequence[float], tcp: Sequence[float], q0: Optional[Sequence[float]] = None,
            model: str = "UR5e", tol_m: float = 1e-3) -> Optional[np.ndarray]:
    """TCP 자세 pose가 되는 관절 값을 q0 가까이에서 찾는다 (그림용, 정밀하지 않아도 됨). 못 찾으면 None."""
    target = pose_matrix(pose) @ np.linalg.inv(pose_matrix(tcp))     # 플랜지 자세
    r_target = Rotation.from_matrix(target[:3, :3])

    def err(q):
        F = frames(q, model)[-1]
        rot = (r_target.inv() * Rotation.from_matrix(F[:3, :3])).as_rotvec()
        return np.concatenate([F[:3, 3] - target[:3, 3], 0.1 * rot])  # 0.1 rad ≈ 1 cm 무게

    # 실제 장비가 쓰는 자세 묶음만: 팔 위(어깨 −180…0°), 팔꿈치 위(0…180°), 툴 아래(손목 2 −180…0°).
    # 실제 측정 자세 예: [−12.6, −64.3, 137.6, −159.6, −89.7, 91.5]°
    lo = np.array([-2 * math.pi, -math.pi, 0.0, -2 * math.pi, -math.pi, -2 * math.pi])
    hi = np.array([2 * math.pi, 0.0, math.pi, 2 * math.pi, 0.0, 2 * math.pi])
    if q0 is None:                                                   # 베이스 각은 목표 방향에서 (q = 0이면 팔이 −X 쪽)
        q0 = [math.atan2(-target[1, 3], -target[0, 3]), *SEED[1:]]
    x0 = np.clip(np.asarray(q0, float), lo + 1e-6, hi - 1e-6)
    sol = least_squares(err, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
    return sol.x if np.linalg.norm(sol.fun) < tol_m else None
