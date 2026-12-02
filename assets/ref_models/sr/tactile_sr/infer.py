# -*- coding: utf-8 -*-
"""4×4 ΔC → 8×8 압입 깊이·접촉 확률 추론."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch

from .geometry import CELL_AREA, SCALE_X, hr_centers
from .models import ARCH

PKG = Path(__file__).resolve().parents[1]
MODEL_DIR = PKG / "models"
ALIAS = {"espcn": "espcn", "tf": "taxelformer", "taxelformer": "taxelformer"}


class SuperResolver:
    """적용용 초해상 모델.

    >>> sr = SuperResolver("espcn")                 # models/espcn_final.pt
    >>> out = sr.predict(dC)                        # dC: (N,16) [counts], 채널 k = 4*r + c
    >>> out["depth"].shape, out["contact"].shape    # (N,8,8) [mm], (N,8,8) [0–1]
    """

    def __init__(self, model: str = "espcn", device: str = "cpu", weights: str | Path | None = None):
        if weights is None:
            arch = ALIAS[model.lower()]
            weights = MODEL_DIR / f"{arch}_final.pt"
        else:
            arch = ALIAS[model.lower()]
        self.arch, self.weights, self.device = arch, Path(weights), torch.device(device)
        self.net = ARCH[arch]()
        self.net.load_state_dict(torch.load(self.weights, map_location="cpu"))
        self.net.to(self.device).eval()

    @torch.no_grad()
    def predict(self, dC_counts, batch: int = 8192) -> dict:
        x = np.asarray(dC_counts, np.float32).reshape(-1, 16) / SCALE_X
        dep, con = [], []
        for i in range(0, len(x), batch):
            d, lg, _ = self.net(torch.from_numpy(x[i:i + batch]).to(self.device))
            dep.append(d.cpu().numpy()); con.append(torch.sigmoid(lg).cpu().numpy())
        if not dep:
            return dict(depth=np.zeros((0, 8, 8), np.float32), contact=np.zeros((0, 8, 8), np.float32))
        return dict(depth=np.concatenate(dep), contact=np.concatenate(con))


def summarize(depth, contact, thr: float = 0.5, min_depth: float = 0.1) -> dict:
    """프레임별 요약: 최대 깊이 [mm], 접촉 칸 수, 접촉 면적 [mm²], 깊이 가중 중심 (u, v) [mm],
    reliable_contact = 접촉 칸이 있고 최대 깊이 ≥ min_depth [mm].

    닿지 않은 프레임에서도 모델이 0.1 mm 미만의 얕은 접촉을 1–3칸 그리는 경우가 있어(특히 뗀 직후 실리콘이
    돌아오는 동안), 0.1 mm 문턱을 두면 헛 접촉이 1/10 이하로 줄고 실제 접촉(유지)은 그대로 남습니다.
    """
    depth, contact = np.asarray(depth), np.asarray(contact)
    n = (contact > thr).sum((1, 2))
    w = depth.sum((1, 2))
    C = hr_centers()
    cu = (depth * C[..., 0]).sum((1, 2)) / np.maximum(w, 1e-12)
    cv = (depth * C[..., 1]).sum((1, 2)) / np.maximum(w, 1e-12)
    has = (w > 1e-3) & (n > 0)
    dmax = depth.reshape(len(depth), -1).max(1) if len(depth) else np.zeros(0)
    return dict(max_depth_mm=dmax, reliable_contact=(n > 0) & (dmax >= min_depth),
                n_contact_cells=n, contact_area_mm2=n * CELL_AREA,
                centroid_u_mm=np.where(has, cu, np.nan), centroid_v_mm=np.where(has, cv, np.nan))


class StreamingSR:
    """실시간 적용용: 프레임 하나씩 넣으면 결과를 돌려준다.

    기준선은 시작할 때 공중 상태 프레임으로 calibrate() 하거나 baseline= 으로 준다 (드리프트는 보정하지 않음 —
    긴 측정이면 비접촉 때 recalibrate() 를 다시 부르세요). despike=True 면 3-프레임 중앙값 때문에 결과가 1프레임 늦습니다.
    """

    def __init__(self, sr: SuperResolver, baseline=None, despike: bool = True):
        self.sr, self.despike = sr, despike
        self.baseline = None if baseline is None else np.asarray(baseline, float)
        self.buf = deque(maxlen=3)

    def calibrate(self, raw_frames):
        self.baseline = np.median(np.asarray(raw_frames, float).reshape(-1, 16), 0)
        self.buf.clear()

    recalibrate = calibrate

    def push(self, raw16):
        if self.baseline is None:
            raise RuntimeError("calibrate() 로 기준선을 먼저 정하세요")
        self.buf.append(np.asarray(raw16, float).reshape(16))
        if self.despike:
            if len(self.buf) < 3:
                return None
            x = np.median(np.stack(self.buf), 0)          # 가운데(1프레임 전) 프레임의 값
        else:
            x = self.buf[-1]
        out = self.sr.predict((x - self.baseline)[None])
        return dict(dC=x - self.baseline, depth=out["depth"][0], contact=out["contact"][0])
