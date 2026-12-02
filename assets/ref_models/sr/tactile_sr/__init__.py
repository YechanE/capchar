# -*- coding: utf-8 -*-
"""4×4 정전용량 촉각 센서 2배 초해상 (4×4 ΔC → 8×8 압입 깊이 · 접촉 확률).

    from tactile_sr import load_tactile_csv, preprocess, SuperResolver, summarize
    t, raw, info = load_tactile_csv("tactile_xxx.csv")
    P = preprocess(t, raw)                     # 글리치 제거 + 자동 기준선
    out = SuperResolver("espcn").predict(P["dC"])
"""
from .geometry import CELL_AREA, PIX, PITCH, hr_centers, taxel_centers  # noqa: F401
from .infer import StreamingSR, SuperResolver, summarize  # noqa: F401
from .preprocess import despike, estimate_baseline, load_tactile_csv, preprocess  # noqa: F401

__version__ = "1.0.0"
