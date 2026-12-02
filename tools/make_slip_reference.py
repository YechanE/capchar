"""tests/data/slip_torch_ref.npz 만들기: ref 3 Slip_detection_realtime/slipnet.SlipDetector (진짜 torch)를 녹화 trial에
돌린 프레임마다의 확률 · 판정. tests/test_tactile_models.py가 core/tactile_models.py(numpy판)와 맞춰 본다.

torch가 있는 Python으로 실행한다 (CapChar .venv에는 torch가 없다):
    ~/miniconda3/bin/python -I tools/make_slip_reference.py assets/ref_models/ref3 tests/data/slip_torch_ref.npz
replay.py와 같은 순서: raw 열 (칩 0x34..0x37 × 채널 1, 2, 4, 5), baseline = 처음 1 s, 모델 = model/ 폴더 앙상블, 기본 판정값.
"""

import importlib.util
import pathlib
import re
import sys

import numpy as np

TRIALS = ("261104_slip_pen/trial_003_tac.csv", "261104_stable_pen/trial_003_tac.csv")
STATES = {"idle": 0, "contact": 1, "slip": 2}


def main(ref3: str, out: str):
    ref3 = pathlib.Path(ref3)
    spec = importlib.util.spec_from_file_location("slipnet", ref3 / "Slip_detection_realtime" / "slipnet.py")
    sn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sn)
    res = {}
    for k, name in enumerate(TRIALS):
        path = ref3 / "data" / name
        hdr = path.read_text().splitlines()[0].split(",")
        d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        bus = re.match(r"b(\d)_", hdr[2]).group(1)
        t, x = d[:, 0], d[:, [hdr.index("b%s_%02X_ch%d" % (bus, a, c)) for a in sn.ADDRS for c in sn.CHS]]
        det = sn.SlipDetector(str(ref3 / "Slip_detection_realtime" / "model"))
        det.set_baseline(x[t - t[0] < 1.0])
        p = np.full((len(t), 3), np.nan)
        s = np.full(len(t), -1)
        o = np.zeros(len(t), bool)
        for i, raw in enumerate(x):
            r = det.push(raw)
            if r:
                p[i], s[i], o[i] = r["p"], STATES[r["state"]], r["onset"]
        print(f"{name}: {len(t)} frames, {int(o.sum())} slip onsets, {int((s == 2).sum())} slip frames")
        res[f"P{k}"], res[f"S{k}"], res[f"O{k}"] = p.astype(np.float32), s.astype(np.int8), o
    np.savez_compressed(out, trials=np.array(TRIALS), **res)


if __name__ == "__main__":
    main(*sys.argv[1:3])
