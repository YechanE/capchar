"""측정 폴더 요약 (계획서 §8 분석 단계의 첫 부분).

    python -m analysis.summarize runs/2026-10-23_153012_mock16

유지(HOLD) 구간마다 누르는 힘과 Cap 16채널을 평균해 summary.csv를 만들고,
탁셀별 감도(ΔC/C₀ 대 F 기울기)를 sensitivity.csv로 낸다.

- 각 유지 구간의 앞 settle_frac(기본 20%)은 힘이 자리 잡는 시간으로 보고 버린다.
- Cap 프레임은 채널을 차례로 읽느라 한 프레임이 약 100 ms에 걸치므로, 프레임 전체가 구간 안에
  들어온 것만 쓴다 (프레임 시각 t는 프레임 끝).
- C₀는 같은 탁셀·회차의 바이어스 구간(압자가 공중에 있을 때) 평균이다.
- crosstalk_max = 누른 탁셀 외 채널 중 가장 큰 |ΔC/C₀| ÷ 누른 탁셀의 |ΔC/C₀|
- MOVE부터 다음 MOVE까지를 한 번의 시도로 보고, TAXEL_DONE까지 간 시도만 쓴다.
  비상정지로 중간에 끊긴 시도는 빼고, 복구 후 다시 잰 값만 남는다.
- branch: 한 시도 안에서 앞서 더 큰 힘을 유지한 적이 있으면 "unload"(제하), 아니면 "load"(가압).
  감도는 가압 구간만으로 맞춘다 (히스테리시스가 기울기를 흐리지 않게). step은 시도 안의 유지 순번.
- d00 … d15: 그 유지 구간의 16채널 ΔC/C₀ 전부 (크로스토크 행렬용, analysis/report.py).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

CHANS = [f"c{i:02d}" for i in range(16)]


def _prepare(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.sort_values("t").reset_index(drop=True)
    ev["t_end"] = ev["t"].shift(-1)
    ev["attempt"] = (ev["event"] == "MOVE").cumsum()
    complete = set(ev.loc[ev["event"] == "TAXEL_DONE", "attempt"])
    ev["complete"] = ev["attempt"].isin(complete)
    ev["taxel_n"] = pd.to_numeric(ev["taxel"], errors="coerce")
    return ev


def _windows(ev: pd.DataFrame, name: str) -> pd.DataFrame:
    w = ev[(ev["event"] == name) & ev["complete"]].dropna(subset=["t_end", "taxel_n"])
    return w


def summarize(run_dir, settle_frac: float = 0.2):
    run = pathlib.Path(run_dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    sign = float(meta.get("rft", {}).get("press_sign", -1.0))
    frame_s = 1.0 / float(meta.get("cap", {}).get("frame_hz", 10.0))
    ft = pd.read_csv(run / "ft.csv", usecols=["t", "fz"])
    cap = pd.read_csv(run / "cap.csv")
    ev = _prepare(pd.read_csv(run / "events.csv"))
    has_cap = len(cap) > 0

    base = {}
    for _, b in _windows(ev, "BIAS").iterrows():
        sel = cap[(cap["t"] - frame_s >= b["t"]) & (cap["t"] <= b["t_end"])]
        if len(sel):
            base[b["attempt"]] = sel[CHANS].mean()

    rows = []
    peak, step = {}, {}
    for _, h in _windows(ev, "HOLD").iterrows():
        taxel, cycle = int(h["taxel_n"]), h["cycle"]
        a = int(h["attempt"])
        branch = "unload" if h["target_N"] < peak.get(a, -np.inf) - 1e-9 else "load"
        peak[a] = max(peak.get(a, -np.inf), h["target_N"])
        step[a] = step.get(a, -1) + 1
        t0 = h["t"] + settle_frac * (h["t_end"] - h["t"])
        t1 = h["t_end"]
        f = sign * ft.loc[(ft["t"] >= t0) & (ft["t"] < t1), "fz"]
        row = dict(taxel=taxel, cycle=cycle, attempt=a, step=step[a], branch=branch, target_N=h["target_N"],
                   F_mean=f.mean(), F_std=f.std(), n_ft=len(f))
        c = cap[(cap["t"] - frame_s >= t0) & (cap["t"] <= t1)]
        b = base.get(h["attempt"])
        if has_cap and len(c) and b is not None and 1 <= taxel <= 16:
            d = (c[CHANS].mean() - b) / b
            own = d[CHANS[taxel - 1]]
            others = d.drop(CHANS[taxel - 1]).abs().max()
            row.update(C0_pF=b[CHANS[taxel - 1]], C_pF=c[CHANS[taxel - 1]].mean(), dC_rel=own,
                       crosstalk_max=others / abs(own) if own else np.nan, n_cap=len(c),
                       **{f"d{i:02d}": float(d[CHANS[i]]) for i in range(16)})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(run / "summary.csv", index=False)

    sens_rows = []
    if "dC_rel" in summary:
        for taxel, g in summary.dropna(subset=["dC_rel"]).groupby("taxel"):
            g = g[g["branch"] == "load"]
            if len(g) >= 2:
                slope, icpt = np.polyfit(g["F_mean"], g["dC_rel"], 1)
                pred = slope * g["F_mean"] + icpt
                ss = ((g["dC_rel"] - g["dC_rel"].mean()) ** 2).sum()
                r2 = 1 - ((g["dC_rel"] - pred) ** 2).sum() / ss if ss > 0 else np.nan
                sens_rows.append(dict(taxel=taxel, sens_per_N=slope, intercept=icpt, r2=r2,
                                      crosstalk_max=g["crosstalk_max"].max(), n_points=len(g)))
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(run / "sensitivity.csv", index=False)
    return summary, sens


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="측정 폴더 요약")
    ap.add_argument("run_dir")
    ap.add_argument("--settle", type=float, default=0.2)
    args = ap.parse_args(argv)
    summary, sens = summarize(args.run_dir, args.settle)
    pd.set_option("display.width", 140)
    print(summary.round(4).to_string(index=False))
    if len(sens):
        print()
        print(sens.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
