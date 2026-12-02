"""tests/data/sr_torch_ref.npz 만들기: tactile_sr_package (진짜 torch)의 결과. tests/test_tactile_models.py가
core/tactile_models.py(numpy판)와 맞춰 본다.

torch가 있는 Python으로 실행한다 (CapChar .venv에는 torch가 없고, miniconda에는 pandas가 없어서 빈 pandas를 끼운다):
    ~/miniconda3/bin/python -I tools/make_sr_reference.py assets/ref_models/sr tests/data/sr_torch_ref.npz
담는 것:
  r31_*    보고서 31 표본 27개 (examples/report31_samples.json)에 최종 모델 두 개 (SuperResolver.predict)
  st_*     예제 로그 전체를 StreamingSR로 한 프레임씩 (기준선 = 처음 8프레임 중앙값, 글리치 제거 켬):
           프레임마다 최대 깊이 · 접촉 칸 수, 50프레임마다 8×8 지도 (ESPCN), TaxelFormer는 최대 깊이만
  off_*    같은 로그를 패키지 오프라인 경로로 (preprocess 자동 기준선 → ESPCN): 공중 구간, '믿을 만한 접촉'
"""

import csv
import json
import pathlib
import sys
import types

import numpy as np

EVERY = 50


def load_log(path):
    """tactile_sr.load_tactile_csv와 같은 규칙: 값이 채워진 첫 버스의 _raw 16열 (k = 4·r + c), 빈 줄은 빼고 시각 순."""
    lines = [ln for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    rows = list(csv.reader(lines))
    head, rows = rows[0], rows[1:]
    for bus in (1, 2):
        cols = [head.index(f"T{bus}_r{r}c{c}_raw") for r in range(4) for c in range(4)]
        if np.mean([all(r[i] for i in cols) for r in rows]) > 0.5:
            break
    ti = head.index("t")
    keep = [r for r in rows if r[ti] and all(r[i] for i in cols)]
    t = np.array([float(r[ti]) for r in keep])
    raw = np.array([[float(r[i]) for i in cols] for r in keep])
    o = np.argsort(t, kind="stable")
    return t[o], raw[o]


def main(pkg: str, out: str):
    pkg = pathlib.Path(pkg).resolve()
    sys.modules.setdefault("pandas", types.ModuleType("pandas"))
    sys.path.insert(0, str(pkg))
    import torch
    from tactile_sr import SuperResolver, StreamingSR, preprocess, summarize
    torch.set_num_threads(4)                         # 한 프레임씩 돌릴 때 스레드가 많으면 몇십 배 느려진다
    R = {}
    S = json.loads((pkg / "examples" / "report31_samples.json").read_text(encoding="utf-8"))["samples"]
    X = np.array([s["dC_counts"] for s in S], float)
    R["r31_X"] = X
    for m in ("espcn", "taxelformer"):
        o = SuperResolver(m).predict(X)
        R[f"r31_{m}_depth"], R[f"r31_{m}_contact"] = o["depth"].astype(np.float32), o["contact"].astype(np.float32)
    t, raw = load_log(pkg / "examples" / "example_tactile_S3_cross.csv")
    R["log_n"], R["log_raw_sum"] = len(t), raw.sum(0)
    R["st_idx"] = idx = np.arange(2, len(t), EVERY)
    for m in ("espcn", "taxelformer"):
        st = StreamingSR(SuperResolver(m))
        st.calibrate(raw[:8])
        dmax = np.full(len(t), np.nan, np.float32)
        ncell = np.full(len(t), -1, np.int16)
        maps_d, maps_c = {}, {}
        for i, x in enumerate(raw):
            r = st.push(x)
            if r is None:
                continue
            dmax[i], ncell[i] = r["depth"].max(), (r["contact"] > 0.5).sum()
            maps_d[i], maps_c[i] = r["depth"], r["contact"]
        R[f"st_{m}_maxdepth"], R[f"st_{m}_ncells"] = dmax, ncell
        if m == "espcn":
            R["st_espcn_depth"] = np.stack([maps_d[i] for i in idx]).astype(np.float32)
            R["st_espcn_contact"] = np.stack([maps_c[i] for i in idx]).astype(np.float32)
        print(f"streaming {m}: max depth {np.nanmax(dmax) * 1000:.0f} um")
    P = preprocess(t, raw)
    o = SuperResolver("espcn").predict(P["dC"])
    Sm = summarize(o["depth"], o["contact"])
    R["off_air"], R["off_reliable"] = P["air"], Sm["reliable_contact"]
    print(f"offline: {P['info']['n_air_segments']} air segments, reliable contact in air "
          f"{Sm['reliable_contact'][P['air']].mean() * 100:.2f}%")
    np.savez_compressed(out, **R)
    print("saved", out, pathlib.Path(out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
