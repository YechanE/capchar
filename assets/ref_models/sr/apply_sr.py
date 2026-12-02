# -*- coding: utf-8 -*-
"""촉각 로그 파일에 초해상 모델을 적용한다.

    python apply_sr.py examples/example_tactile_S3_cross.csv
    python apply_sr.py 내_로그.csv --out 결과폴더 --model taxelformer --maps-csv

입력 : 04_capchar 촉각 로그 (tactile_*.csv, 'T<n>_r<r>c<c>_raw' 열) — 여러 파일이나 폴더도 가능
출력 : <이름>_sr.npz        모든 프레임의 ΔC, 8×8 깊이 [mm], 8×8 접촉 확률, 공중 구간, 기준선
       <이름>_sr_summary.csv 프레임별 요약 (시각, ΣΔC, 최대 깊이, 접촉 면적, 중심, 16채널 ΔC)
       <이름>_sr_viewer.html 브라우저 뷰어 (--no-html 로 끔)
       <이름>_sr_maps.csv    8×8 값 전체를 넓은 표로 (--maps-csv 일 때)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):        # 한국어 Windows 콘솔(cp949)에서 µ 같은 글자로 멈추지 않게
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tactile_sr import SuperResolver, load_tactile_csv, preprocess, summarize  # noqa: E402
from tactile_sr.viewer import write_viewer  # noqa: E402


def inputs(paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            yield from sorted(p.rglob("*tactile*.csv"))
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(description="4×4 촉각 ΔC → 8×8 초해상 (압입 깊이·접촉)")
    ap.add_argument("input", nargs="+", help="tactile_*.csv 파일 또는 그런 파일이 든 폴더")
    ap.add_argument("--out", default="sr_output", help="출력 폴더 (기본 sr_output)")
    ap.add_argument("--model", default="espcn", choices=["espcn", "taxelformer", "tf"])
    ap.add_argument("--bus", type=int, default=None, help="촉각 버스 번호 (기본: 값이 있는 첫 버스)")
    ap.add_argument("--baseline", default="auto", choices=["auto", "first"],
                    help="auto = 공중 구간 자동 검출 + 드리프트 보정 (기본), first = 처음 몇 초의 값 하나")
    ap.add_argument("--init-seconds", type=float, default=1.0, help="처음 이만큼은 압자가 닿지 않은 상태여야 함 (기본 1 s)")
    ap.add_argument("--no-despike", action="store_true", help="3-프레임 중앙값 글리치 제거 끄기 (모델은 켠 상태로 학습)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--maps-csv", action="store_true", help="8×8 값 전체를 CSV 로도 저장")
    ap.add_argument("--no-html", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sr = SuperResolver(a.model, device=a.device)
    for f in inputs(a.input):
        t0 = time.time()
        t, raw, info = load_tactile_csv(f, bus=a.bus)
        P = preprocess(t, raw, despike_input=not a.no_despike, baseline=a.baseline, init_s=a.init_seconds)
        R = sr.predict(P["dC"])
        S = summarize(R["depth"], R["contact"])
        stem = f.stem
        meta = dict(source=str(f), model=sr.arch, weights=sr.weights.name, **info, **P["info"])
        np.savez_compressed(out / f"{stem}_sr.npz", t=t, dC=P["dC"].astype(np.float32), depth=R["depth"].astype(np.float32),
                            contact=R["contact"].astype(np.float32), air=P["air"], baseline=P["baseline"].astype(np.float32),
                            meta=json.dumps(meta, ensure_ascii=False))
        tab = pd.DataFrame(dict(t=np.round(t, 4), t_rel_s=np.round(t - t[0], 4), sum_dC=np.round(P["dC"].sum(1), 1),
                                air=P["air"].astype(int), reliable_contact=S["reliable_contact"].astype(int),
                                max_depth_mm=np.round(S["max_depth_mm"], 5),
                                n_contact_cells=S["n_contact_cells"], contact_area_mm2=np.round(S["contact_area_mm2"], 4),
                                centroid_u_mm=np.round(S["centroid_u_mm"], 3), centroid_v_mm=np.round(S["centroid_v_mm"], 3)))
        for k in range(16):
            tab[f"dC_r{k // 4}c{k % 4}"] = np.round(P["dC"][:, k], 1)
        tab.to_csv(out / f"{stem}_sr_summary.csv", index=False, encoding="utf-8-sig")
        if a.maps_csv:
            cols = {f"depth_mm_i{i}j{j}": np.round(R["depth"][:, i, j], 5) for i in range(8) for j in range(8)}
            cols.update({f"contact_i{i}j{j}": np.round(R["contact"][:, i, j], 4) for i in range(8) for j in range(8)})
            pd.DataFrame(dict(t=np.round(t, 4), **cols)).to_csv(out / f"{stem}_sr_maps.csv", index=False)
        if not a.no_html:
            m = (f"{f.name} · 모델 {sr.arch} · 프레임 {len(t):,}개 ({info['duration_s']:.1f} s) · 버스 T{info['bus']} · "
                 f"글리치 제거 {'켬' if P['info']['despike'] else '끔'} · 기준선 {P['info']['baseline']}"
                 + (f" (공중 구간 {P['info']['n_air_segments']}개, 문턱 {P['info']['threshold_counts']:.0f} counts)" if a.baseline == "auto" else ""))
            write_viewer(out / f"{stem}_sr_viewer.html", t, P["dC"], R["depth"], R["contact"], P["air"], m)
        print(f"{f.name}: {len(t):,} 프레임, 최대 깊이 {S['max_depth_mm'].max() * 1000:.0f} um, "
              f"믿을 만한 접촉 프레임 {S['reliable_contact'].mean() * 100:.0f}%, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
