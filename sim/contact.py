"""가상 센서 표면과 4×4 패드.

VirtualSurface: 평면 아래로 들어간 깊이 × 강성 = 누르는 힘
VirtualPad:     위치·회전·기울기를 가진 4×4 탁셀 배열 (티칭이 이를 찾아내는지 시험하려는 것)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class VirtualSurface:
    point: Tuple[float, float, float] = (0.40, 0.0, 0.0)   # 표면 위 한 점 [m, 베이스 좌표]
    normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)   # 바깥(위) 방향 법선
    k_N_per_mm: float = 8.0                                 # 센서 + 압자 강성

    def __post_init__(self):
        n = math.sqrt(sum(c * c for c in self.normal))
        self.normal = tuple(float(c) / n for c in self.normal)
        self.point = tuple(float(c) for c in self.point)

    def depth_m(self, xyz: Sequence[float]) -> float:
        """TCP가 표면 아래로 들어간 깊이 [m] (위에 있으면 0)."""
        return max(0.0, sum((p - x) * n for p, x, n in zip(self.point, xyz, self.normal)))

    def force_N(self, xyz: Sequence[float]) -> float:
        """누르는 힘 [N], 압축 = 양수."""
        return self.k_N_per_mm * self.depth_m(xyz) * 1e3


@dataclass
class VirtualPad:
    origin: Tuple[float, float, float] = (0.391, -0.009, 0.0)   # 탁셀 1 중심 [m]
    pitch_m: float = 0.006
    n: int = 4
    yaw_deg: float = 0.0          # 베이스 Z축 기준 그리드 회전
    tilt_x_deg: float = 0.0       # 기울기 (작은 값)
    tilt_y_deg: float = 0.0
    k_N_per_mm: float = 8.0
    surface: VirtualSurface = field(init=False)

    def __post_init__(self):
        R = Rotation.from_euler("ZYX", [self.yaw_deg, self.tilt_y_deg, self.tilt_x_deg], degrees=True).as_matrix()
        self.ex, self.ey, self.normal = R[:, 0], R[:, 1], R[:, 2]
        self._o = np.asarray(self.origin, float)
        self.surface = VirtualSurface(point=tuple(self._o), normal=tuple(self.normal), k_N_per_mm=self.k_N_per_mm)

    def center(self, tid: int) -> np.ndarray:
        r, c = divmod(tid - 1, self.n)
        return self._o + c * self.pitch_m * self.ex + r * self.pitch_m * self.ey

    def centers(self) -> Dict[int, np.ndarray]:
        return {t: self.center(t) for t in range(1, self.n * self.n + 1)}

    def in_plane_dist(self, xyz: Sequence[float], tid: int) -> float:
        d = np.asarray(xyz, float) - self.center(tid)
        d -= (d @ self.normal) * self.normal
        return float(np.linalg.norm(d))

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.normal[2], -1.0, 1.0))))
