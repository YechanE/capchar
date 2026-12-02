# -*- coding: utf-8 -*-
"""센서 기하와 단위 (학습 때와 같은 정의).

배열 방향: 로거의 r{행}c{열} 과 같습니다.
  입력  ΔC[k], k = 4*r + c  (탁셀 번호 = k + 1, r0c0 = 탁셀 1)
  출력  map[i, j] (8×8)  →  탁셀 (i // 2, j // 2) 을 2×2 로 나눈 한 칸
좌표 [mm]: u = 열 방향 (탁셀 1→4), v = 행 방향 (탁셀 1→13), 탁셀 1 중심이 원점.
"""
from __future__ import annotations

import numpy as np

PITCH = 5.5            # 탁셀 중심 간격 [mm] (전극 5 mm)
PIX = 2.75             # 출력 칸 크기 [mm] = 압자 핀 크기
LO, HI = -2.75, 19.25  # 센서 영역 [mm]
N_LR, N_HR = 4, 8
SCALE_X = 1e4          # 모델 입력 = ΔC [counts] / 1e4
CELL_AREA = PIX * PIX  # 7.5625 mm²


def taxel_centers() -> np.ndarray:
    """(16, 2) 탁셀 k 의 (u, v) 중심 [mm]."""
    r, c = np.divmod(np.arange(16), 4)
    return np.column_stack([c * PITCH, r * PITCH]).astype(float)


def hr_centers() -> np.ndarray:
    """(8, 8, 2) 출력 칸 [i, j] 의 (u, v) 중심 [mm]."""
    c = LO + PIX * (np.arange(N_HR) + 0.5)
    U, V = np.meshgrid(c, c)
    return np.stack([U, V], -1)
