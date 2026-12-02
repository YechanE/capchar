# -*- coding: utf-8 -*-
"""패키지 점검:  python tests/check_package.py

1) 최종 모델 두 개가 열리고 출력 모양·값 범위가 맞는지
2) 검증용 LOSO 모델이 보고서 31에 실린 값을 그대로 다시 내는지 (가중치·모델 구조가 학습 때와 같다는 확인)
3) 예제 로그 전체를 전처리 → 추론까지 돌려 접촉이 잡히는지
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from tactile_sr import SuperResolver, load_tactile_csv, preprocess, summarize  # noqa: E402

ok = True
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass


def check(cond, msg):
    global ok
    print(("  통과  " if cond else "  실패  ") + msg)
    ok &= bool(cond)


def iou(pred, gt):
    p, g = np.asarray(pred).ravel() > 0.5, np.asarray(gt).ravel() > 0.5
    u = (p | g).sum()
    return np.nan if u == 0 else (p & g).sum() / u


S = json.loads((PKG / "examples" / "report31_samples.json").read_text(encoding="utf-8"))["samples"]
X = np.array([s["dC_counts"] for s in S])

print("1) 최종 모델")
for m in ["espcn", "taxelformer"]:
    sr = SuperResolver(m)
    o = sr.predict(X)
    check(o["depth"].shape == (len(X), 8, 8) and np.isfinite(o["depth"]).all() and (o["depth"] >= 0).all()
          and ((o["contact"] >= 0) & (o["contact"] <= 1)).all(), f"{m}_final: 출력 (N,8,8), 깊이 >= 0, 접촉 0-1")
    ious = [iou(c, s["gt_contact"]) for c, s in zip(o["contact"], S)]
    print(f"        참고: 보고서 31 표본 평균 IoU {np.nanmean(ious):.3f} (최종 모델은 이 프레임들로 학습했으므로 성능 지표가 아님)")

print("2) 보고서 31 값 재현 (검증용 LOSO 모델, 학습 때 기준선 입력)")
for arch, key in [("espcn", "report31_espcn_loso_depth_mm"), ("taxelformer", "report31_tf_loso_depth_mm")]:
    worst = 0.0
    for shp in ["single", "cross", "stair"]:
        idx = [i for i, s in enumerate(S) if s["shape"] == shp]
        w = PKG / "models" / "validated_loso" / f"{'espcn' if arch == 'espcn' else 'tf'}_loso_{shp}.pt"
        o = SuperResolver(arch, weights=w).predict(X[idx])
        ref = np.array([S[i][key] for i in idx]).reshape(-1, 8, 8)
        worst = max(worst, float(np.abs(o["depth"] - ref).max()))
    check(worst < 1e-3, f"{arch}: 27개 표본 x 64칸 최대 차이 {worst * 1000:.3f} um "
                        "(허용 1 um: 보고서 값의 0.1 um 반올림 + 한 번에 계산한 프레임 수에 따른 부동소수점 차이)")

print("3) 예제 로그 전체 적용")
f = PKG / "examples" / "example_tactile_S3_cross.csv"
t, raw, info = load_tactile_csv(f)
P = preprocess(t, raw)
o = SuperResolver("espcn").predict(P["dC"])
Sm = summarize(o["depth"], o["contact"])
check(info["n_frames"] > 10000 and info["bus"] == 2, f"읽기: {info['n_frames']:,} 프레임, 버스 T{info['bus']}, {info['duration_s']:.1f} s")
check(P["info"]["n_air_segments"] >= 9, f"공중 구간 {P['info']['n_air_segments']}개 (누름 9회 사이)")
peak = Sm["n_contact_cells"].max()
check(10 <= peak <= 20, f"가장 깊이 누른 순간 접촉 {peak}칸 (십자 압자 핀 20개, 기울기로 일부만 닿음)")
raw_air = (Sm["n_contact_cells"][P["air"]] > 0).mean()
rel_air = Sm["reliable_contact"][P["air"]].mean()
check(rel_air < 0.01, f"공중으로 판정된 구간의 '믿을 만한 접촉'(최대 깊이 >= 0.1 mm) 프레임 {rel_air * 100:.2f}% "
                      f"(문턱 없이 접촉 칸만 보면 {raw_air * 100:.1f}% - 대부분 뗀 직후 실리콘이 돌아오는 동안의 얕은 헛 접촉)")
hold_like = Sm["max_depth_mm"] > 0.5
check(Sm["reliable_contact"][hold_like].all(), f"깊게 누른 프레임({hold_like.sum():,}개)은 모두 믿을 만한 접촉으로 판정")
print("\n모두 통과" if ok else "\n실패 항목이 있습니다")
sys.exit(0 if ok else 1)
