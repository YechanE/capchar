# -*- coding: utf-8 -*-
"""원시 촉각 로그 → 모델 입력 ΔC.

학습 데이터는 누름마다 로봇 이벤트로 앞·뒤 공중 구간을 잡아 기준선을 선형 보정했습니다.
새 데이터에는 로봇 이벤트가 없을 수 있으므로, 여기서는 신호만으로 공중(비접촉) 구간을 찾아
그 구간들의 중앙값을 시간 축으로 선형 연결해 기준선(드리프트 포함)을 만듭니다.
같은 5개 세션에서 학습 때 기준선과 비교한 결과는 README 의 '전처리 검증'에 있습니다.

순서: 읽기 → (선택) 3-프레임 중앙값 글리치 제거 → 기준선 추정 → ΔC = 값 − 기준선
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_tactile_csv(path, bus: int | None = None):
    """04_capchar 촉각 로그(tactile_*.csv) 읽기.

    반환: t (N,) [s], raw (N,16) [counts, 채널 k = 4*r + c], info(dict)
    bus=None 이면 값이 들어 있는 첫 버스(T1, T2, …)를 씁니다.
    """
    df = pd.read_csv(path, comment="#")
    buses = sorted({int(m.group(1)) for c in df.columns if (m := re.match(r"T(\d+)_r\dc\d_raw$", c))})
    if not buses:
        raise ValueError(f"{path}: 'T<n>_r<r>c<c>_raw' 열이 없습니다")
    if bus is None:
        ok = [b for b in buses if df[[f"T{b}_r{r}c{c}_raw" for r in range(4) for c in range(4)]].notna().all(1).mean() > 0.5]
        if not ok:
            raise ValueError(f"{path}: 값이 채워진 버스가 없습니다 (있는 버스 {buses})")
        bus = ok[0]
    cols = [f"T{bus}_r{r}c{c}_raw" for r in range(4) for c in range(4)]
    sub = df[["t"] + cols].dropna()
    t = sub["t"].to_numpy(float)
    raw = sub[cols].to_numpy(float)
    order = np.argsort(t, kind="stable")
    info = dict(file=str(Path(path).name), bus=bus, buses=buses, n_frames=len(t),
                duration_s=float(t[order][-1] - t[order][0]) if len(t) else 0.0,
                frame_dt_ms=float(np.median(np.diff(t[order])) * 1e3) if len(t) > 1 else None)
    return t[order], raw[order], info


def despike(x: np.ndarray) -> np.ndarray:
    """채널별 3-프레임 이동 중앙값 (한 프레임 글리치 제거).

    가장자리 두 프레임은 가장 가까운 세 프레임의 중앙값을 써서, 첫·끝 프레임의 글리치도 지운다.
    """
    x = np.asarray(x, float)
    if len(x) < 3:
        return x.copy()
    out = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), 0)
    return np.concatenate([out[:1], out, out[-1:]])


def _runs(mask):
    """True 구간들의 (시작, 끝+1) 목록."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def estimate_baseline(t, x, init_s=1.0, thr_counts=4000.0, thr_sigma=6.0, guard_s=0.3, min_air_s=0.3, iters=4):
    """공중 구간을 찾아 채널별 기준선 (N,16) 을 만든다.

    1) 처음 init_s 초를 공중으로 보고 기준선 · 잡음을 잰다.
    2) ΣΔC < 문턱(학습 때 접촉 시작 판정과 같은 max(6σ, 4000 counts)) 인 프레임을 공중 후보로,
       접촉 앞뒤 guard_s 초는 빼고, min_air_s 초 이상 이어진 구간만 쓴다.
    3) 구간마다 채널별 중앙값을 그 구간 중심 시각에 두고 시간 축으로 선형 연결 (양 끝은 상수).
    4) 새 기준선으로 2–3 을 iters 번 반복.
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    w0 = t < t[0] + init_s
    if w0.sum() < 5:
        w0 = np.zeros(len(t), bool)
        w0[: min(len(t), 50)] = True
    b0 = np.median(x[w0], 0)
    s0 = (x[w0] - b0).sum(1)
    sig_tot = 1.4826 * np.median(np.abs(s0 - np.median(s0))) if w0.sum() > 5 else 0.0
    thr = max(thr_sigma * sig_tot, thr_counts)
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.01
    g = max(int(round(guard_s / dt)), 0)
    B = np.repeat(b0[None], len(t), 0)
    segs = []
    for _ in range(iters):
        s = (x - B).sum(1)
        busy = np.abs(s) >= thr
        if g:
            busy = np.convolve(busy.astype(float), np.ones(2 * g + 1), "same") > 0
        air = ~busy
        segs = [(a, b) for a, b in _runs(air) if t[b - 1] - t[a] >= min_air_s]
        if not segs:
            break
        tc = np.array([t[a:b].mean() for a, b in segs])
        med = np.array([np.median(x[a:b], 0) for a, b in segs])
        B = np.column_stack([np.interp(t, tc, med[:, k]) for k in range(x.shape[1])])
    air = np.zeros(len(t), bool)
    for a, b in segs:
        air[a:b] = True
    info = dict(threshold_counts=float(thr), noise_sum_sigma=float(sig_tot), n_air_segments=len(segs),
                air_fraction=float(air.mean()), drift_max_counts=float(np.abs(B - B[:1]).max()) if len(B) else 0.0)
    return B, air, info


def preprocess(t, raw, despike_input=True, baseline="auto", init_s=1.0, baseline_values=None):
    """원시 값 → ΔC [counts].

    baseline = "auto"  : 공중 구간 자동 검출 + 드리프트 선형 보정 (기본)
               "first" : 처음 init_s 초의 중앙값 하나 (짧은 기록, 드리프트 무시)
               "given" : baseline_values (16,) 를 그대로 사용
               "none"  : raw 가 이미 ΔC 인 경우
    """
    x = despike(raw) if despike_input else np.asarray(raw, float)
    info = dict(despike=bool(despike_input), baseline=baseline)
    if baseline == "auto":
        B, air, bi = estimate_baseline(t, x, init_s=init_s)
        info.update(bi)
    elif baseline == "first":
        w0 = t < t[0] + init_s
        B = np.repeat(np.median(x[w0], 0)[None], len(t), 0)
        air = w0
    elif baseline == "given":
        B = np.repeat(np.asarray(baseline_values, float)[None], len(t), 0)
        air = np.zeros(len(t), bool)
    elif baseline == "none":
        B = np.zeros_like(x)
        air = np.zeros(len(t), bool)
    else:
        raise ValueError(f"baseline={baseline!r}")
    return dict(t=np.asarray(t, float), dC=x - B, baseline=B, air=air, info=info)
