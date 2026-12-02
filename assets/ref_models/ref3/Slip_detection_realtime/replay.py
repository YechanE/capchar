# -*- coding: utf-8 -*-
"""녹화된 raw 택타일 파일을 프레임 단위로 SlipDetector 에 흘려서 실시간 동작을 그대로 재현 (센서 없이 확인용).

  python replay.py ../TIPA_Slip/data/261104_slip_pen/trial_003_tac.csv
  python replay.py ../TIPA_Slip/data/261104_slip_pen/trial_003_tac.csv --plot
  python replay.py recordings/261105_213523_stable_tac.csv       gui.py 로 녹화한 파일 (라벨 비교 없이 경보만)

- baseline = 파일 처음 --calib 초 (녹화 시작 직후는 노크 전이라 아무것도 안 닿아 있음).
  실제 realtime.py 와 같은 방식 (학습 때의 '그 trial 전체 idle 중앙값' 보다 불리한 조건).
- 같은 폴더에 trial_NNN_labeled.csv 가 있으면 라벨과 비교:
    채널 배치 확인 (raw -> r1c1..r4c4 가 labeled csv 와 같은지), slip 검출률/지연, stable 오경보, idle 오경보/분
- 주의: model/ 의 모델은 모든 trial 로 학습한 배포용이라 TIPA_Slip 데이터에선 점수가 좋게 나옴 (학습 데이터).
  공정하게 보려면 --model ../TIPA_Slip/results/cnn_ampnorm_press_trial/model.pt 로 그 test trial 들
  (slipfinger/002, stablefinger/002, slip_pen/003, stable_pen/003, stable_papercup/002) 을 돌릴 것.
"""
import argparse, glob, os, re, time
import numpy as np

from slipnet import SlipDetector, ADDRS, CHS, NAMES

HERE = os.path.dirname(os.path.abspath(__file__))


def load_raw(path):
    with open(path) as f:
        hdr = f.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    bus = re.match(r"b(\d)_", hdr[2]).group(1)
    idx = [hdr.index("b%s_%02X_ch%d" % (bus, a, c)) for a in ADDRS for c in CHS]    # 드라이버와 같은 raw 순서
    return d[:, 0], d[:, idx]


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def compare(t, y, alarm):
    lat, miss, fa, n_st = [], 0, 0, 0
    for c in (1, 2):
        for s0, s1 in runs(y == c):
            hit = np.flatnonzero(alarm[s0:s1 + 1])
            if c == 2:
                if len(hit):
                    lat.append(t[s0 + hit[0]] - t[s0])
                else:
                    miss += 1
            else:
                n_st += 1
                fa += bool(len(hit))
    rise = alarm & ~np.concatenate([[False], alarm[:-1]])
    idle = y == 0
    idle_min = idle.sum() * np.median(np.diff(t)) / 60
    return dict(lat=lat, miss=miss, st_fa=fa, n_st=n_st, idle_fa=int((rise & idle).sum()), idle_min=idle_min)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="trial_NNN_tac.csv (glob 가능)")
    ap.add_argument("--model", default=os.path.join(HERE, "model"), help=".pt 하나 또는 .pt 폴더 (앙상블)")
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--holdoff", type=float, default=0.15)
    ap.add_argument("--calib", type=float, default=1.0, help="baseline 잡을 처음 구간 (s)")
    ap.add_argument("--plot", action="store_true", help="--out 폴더에 <세션>_trial_NNN.png 저장")
    ap.add_argument("--out", default=os.path.join(HERE, "replay_out"))
    a = ap.parse_args()

    files = sorted({f for p in a.files for f in glob.glob(p)})
    tot = dict(lat=[], miss=0, st_fa=0, n_st=0, idle_fa=0, idle_min=0.0)
    for path in files:
        t, X = load_raw(path)
        det = SlipDetector(a.model, a.thr, a.k, a.holdoff)
        dev = det.set_baseline(X[t - t[0] < a.calib])
        P = np.full((len(t), 3), np.nan)
        state = np.array(["idle"] * len(t), dtype=object)
        dt = []
        for i, x in enumerate(X):
            t0 = time.perf_counter()
            r = det.push(x)
            dt.append(time.perf_counter() - t0)
            if r:
                P[i], state[i] = r["p"], r["state"]
                if r["onset"]:
                    print(f"  {t[i] - t[0]:7.2f}s  SLIP  (contact {r['t_contact'] * 1000:.0f} ms, P(slip) {r['p'][2]:.2f})")
        alarm = state == "slip"
        name = os.path.relpath(path, os.path.dirname(os.path.dirname(path)))
        print(f"{name}: {len(t)} frames, {len(t) / (t[-1] - t[0]):.1f} Hz, calib max|d|/scale {dev:.2f}, "
              f"infer {np.median(dt) * 1000:.2f} ms/frame (p99 {np.percentile(dt, 99) * 1000:.2f}), "
              f"slip alarms {int((alarm & ~np.concatenate([[False], alarm[:-1]])).sum())}")

        lab = path.replace("_tac.csv", "_labeled.csv")
        y = None
        if os.path.exists(lab):
            with open(lab) as f:
                hdr = f.readline().strip().split(",")
            L = np.loadtxt(lab, delimiter=",", skiprows=1, ndmin=2)
            if len(L) == len(t):
                from slipnet import ORDER
                cells = [hdr.index("r%dc%d" % (r, c)) for r in range(1, 5) for c in range(1, 5)]
                same = np.array_equal(X[:, ORDER], L[:, cells])
                y = L[:, hdr.index("label")].astype(int)
                c = compare(t, y, alarm)
                for k in tot:
                    tot[k] = tot[k] + c[k]
                lat = np.array(c["lat"]) * 1000
                print(f"   layout {'OK' if same else 'MISMATCH (raw -> r1c1.. differs from labeled csv!)'} | "
                      f"slip {len(lat)}/{len(lat) + c['miss']} detected"
                      + (f", latency med {np.median(lat):.0f} ms" if len(lat) else "")
                      + f" | stable FA {c['st_fa']}/{c['n_st']} | idle FA {c['idle_fa']} in {c['idle_min']:.1f} min")
            else:
                print(f"   (labeled csv rows {len(L)} != tac rows {len(t)} — skip compare)")
        if a.plot:
            os.makedirs(a.out, exist_ok=True)
            png = os.path.join(a.out, name.replace(os.sep, "_").replace("/", "_").replace("_tac.csv", ".png"))
            plot(png, t - t[0], X, det, P, alarm, y, name)

    n = len(tot["lat"]) + tot["miss"]
    if n or tot["n_st"]:
        lat = np.array(tot["lat"]) * 1000
        print("=" * 70)
        print(f"total: slip detect {len(lat)}/{n} ({len(lat) / max(n, 1):.1%})"
              + (f", latency med {np.median(lat):.0f} ms / p90 {np.percentile(lat, 90):.0f} ms" if len(lat) else "")
              + f" | stable FA {tot['st_fa']}/{tot['n_st']} ({tot['st_fa'] / max(tot['n_st'], 1):.1%})"
              + f" | idle FA {tot['idle_fa'] / max(tot['idle_min'], 1e-9):.2f}/min")


def plot(path, t, X, det, P, alarm, y, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from slipnet import ORDER
    fig, ax = plt.subplots(3 if y is not None else 2, 1, figsize=(14, 7), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 0.5, 2] if y is not None else [3, 2]))
    ax[0].plot(t, (X[:, ORDER] - det.base) / det.sdx, lw=0.6)
    ax[0].set_ylabel("Δ / scale (16 ch)")
    ax[0].set_title(title)
    if y is not None:
        for c, col in ((-1, "0.6"), (1, "tab:blue"), (2, "tab:red")):
            ax[1].fill_between(t, 0, 1, where=y == c, color=col, lw=0, step="mid")
        ax[1].set_yticks([]); ax[1].set_ylabel("true")
    a2 = ax[-1]
    a2.plot(t, P[:, 2], color="tab:red", lw=0.8, label="P(slip)")
    a2.plot(t, P[:, 1], color="tab:blue", lw=0.8, label="P(stable)")
    a2.fill_between(t, 0, 1, where=alarm, color="tab:red", alpha=0.25, lw=0, step="mid", label="SLIP alarm")
    a2.axhline(det.thr, color="k", lw=0.5, ls="--")
    a2.set_ylim(-0.05, 1.05); a2.legend(loc="upper right", ncol=3, fontsize=8); a2.set_xlabel("t [s]")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    print(f"   -> {path}")


if __name__ == "__main__":
    main()
