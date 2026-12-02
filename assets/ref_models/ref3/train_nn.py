# -*- coding: utf-8 -*-
"""택타일 16ch -> idle / stable / slip 분류 (작은 1D CNN).

  python train_nn.py                              trial split, CNN
  python train_nn.py --model gru                  비교: 작은 GRU
  python train_nn.py --model logreg               비교: 손 특징 + 로지스틱 회귀 (NN 이 필요한지 기준선)
  python train_nn.py --split object               leave-one-object-out (finger / pen / papercup, 3-fold)
  python train_nn.py --split all                  배포용: 모든 trial 로 학습 -> results/cnn_ampnorm_press_all/model.pt
  python train_nn.py --no-amp-norm                윈도우별 진폭 정규화 끄기 (기본은 켬)
  python train_nn.py --no-press-aug               press 증강 끄기 (기본은 켬)

처리
  1. 입력: trial_*_labeled.csv 의 r1c1..r4c4 만 (F/T 는 라벨 생성용이라 입력에 안 넣음)
  2. 정규화: trial 마다 idle 구간 중앙값을 빼서 Δ (trial 별 오프셋 암기 방지, drift 는 노이즈의 <1배 실측)
           -> 학습셋 채널별 std 로 나눔. 1차 차분도 붙여서 32ch
  3. 윈도우: --win 샘플 (기본 60 = 0.5 s @ 119 Hz), 라벨 = 마지막 샘플 라벨 (실시간과 같은 조건)
           -1 (노크) 이 섞인 윈도우는 버림
  4. 분할: trial 단위 (랜덤 윈도우 분할 금지 — 한 trial 에 한 가지 접촉 클래스만 있어서 새어 나감)
           early stopping 용 val = 각 학습 trial 의 마지막 20% (시간순)
  5. 평가: 윈도우 단위 macro-F1 / confusion matrix, 접촉 이벤트 단위 다수결 정확도, 그림
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE, IDLE, STABLE, SLIP = -1, 0, 1, 2
NAMES = ["idle", "stable", "slip"]
CH = [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)]
HERE = os.path.dirname(os.path.abspath(__file__))

# trial split 의 test: (물체, 모드) 마다 trial 이 2개 이상이면 마지막 것. slip_papercup 은 1개뿐이라 학습에만 사용
TEST_TRIALS = {"slipfinger/002", "stablefinger/002", "slip_pen/003", "stable_pen/003", "stable_papercup/002"}


# ---------------------------------------------------------------- 데이터
def load_trials(root):
    trials = []
    for f in sorted(glob.glob(os.path.join(root, "*", "trial_*_labeled.csv"))):
        with open(f) as fh:
            hdr = fh.readline().strip().split(",")
        d = np.loadtxt(f, delimiter=",", skiprows=1)
        sess = os.path.basename(os.path.dirname(f)).split("_", 1)[1]        # 261104_slip_pen -> slip_pen
        obj = sess.replace("slip", "").replace("stable", "").strip("_")     # pen / papercup / finger
        name = f"{sess}/{os.path.basename(f)[6:9]}"
        X = d[:, [hdr.index(c) for c in CH]]
        y = d[:, hdr.index("label")].astype(int)
        base = np.median(X[y == IDLE], 0)                                   # trial 별 정지 레벨
        trials.append(dict(name=name, obj=obj, t=d[:, 0], dx=X - base, y=y))
    return trials


def smooth_cols(x, n):
    """채널별 중심 이동평균 (양 끝은 있는 샘플만으로)."""
    k = np.ones(n)
    w = np.convolve(np.ones(len(x)), k, "same")
    return np.column_stack([np.convolve(x[:, j], k, "same") / w for j in range(x.shape[1])])


def features(trials, scale, smooth_n=7):
    """Δ/scale 를 누르는 성분 (이동평균, ~60 ms) 과 나머지 (노이즈·빠른 변화) 로 나눠 (N, 32) float32.
    둘을 더하면 원래 Δ/scale. 차분 채널은 윈도우를 자를 때 만듦 (Windows.get).
    나눠 두는 이유: 학습 때 누르는 성분만 크기를 바꿔서 (press 증강) '신호가 작으면 slip' 지름길을 막음."""
    out = []
    for tr in trials:
        a = tr["dx"] / scale[0]
        sm = smooth_cols(a, smooth_n)
        out.append(np.concatenate([sm, a - sm], 1).astype(np.float32))
    return out


def window_index(y, win, stride, lo=0, hi=None):
    """[lo, hi) 안에서 끝 인덱스 목록 (윈도우 + 차분용 1 샘플이 구간 안 + -1 없음)."""
    hi = len(y) if hi is None else hi
    bad = np.concatenate([[0], np.cumsum(y == IGNORE)])
    e = np.arange(lo + win, hi, stride)
    return e[(bad[e + 1] - bad[e + 1 - win]) == 0]


class Windows:
    """trial 들을 하나로 이어붙인 텐서 + 윈도우 끝 인덱스. 배치마다 잘라서 (B, 32, W) 생성 (메모리 절약)."""

    def __init__(self, feats, ys, ends, win, scale):
        offs = np.cumsum([0] + [len(f) for f in feats[:-1]])
        self.Z = torch.from_numpy(np.concatenate(feats))
        self.Y = torch.from_numpy(np.concatenate(ys)).long()
        self.e = torch.from_numpy(np.concatenate([o + e for o, e in zip(offs, ends)])).long()
        self.tid = np.concatenate([np.full(len(e), i) for i, e in enumerate(ends)])
        self.ar = torch.arange(-win, 1)                                         # 차분 때문에 1 샘플 더
        self.ratio = torch.tensor(scale[0] / scale[1], dtype=torch.float32)    # Δ/sdx 의 차분 -> 차분/sdd

    def __len__(self):
        return len(self.e)

    def get(self, idx, press=None):
        """press: 윈도우별 누르는 성분 배율 (B,) — None 이면 원래 신호."""
        e = self.e[idx]
        z = self.Z[e[:, None] + self.ar]                                       # (B, W+1, 32)
        sm, rs = z[..., :16], z[..., 16:]
        a = sm * press[:, None, None] + rs if press is not None else sm + rs
        d = (a[:, 1:] - a[:, :-1]) * self.ratio
        x = torch.cat([a[:, 1:], d], 2)                                        # (B, W, 32)
        return x.transpose(1, 2).contiguous(), self.Y[e]


# ---------------------------------------------------------------- 모델
class CNN(nn.Module):
    def __init__(self, cin=32, ncls=3, drop=0.3):
        super().__init__()
        def blk(i, o, d):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(o), nn.ReLU())
        self.f = nn.Sequential(blk(cin, 32, 1), blk(32, 64, 2), blk(64, 64, 4))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(64, ncls))

    def forward(self, x):
        return self.head(self.f(x).mean(-1))


class GRU(nn.Module):
    def __init__(self, cin=32, ncls=3, h=32):
        super().__init__()
        self.rnn = nn.GRU(cin, h, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, ncls))

    def forward(self, x):
        o, _ = self.rnn(x.transpose(1, 2))
        return self.head(o[:, -1])


class LogReg(nn.Module):
    """손 특징 (채널별 Δ 평균, Δ 범위, 차분 RMS, 차분 최대|.|) -> 선형."""

    def __init__(self, cin=32, ncls=3):
        super().__init__()
        self.lin = nn.Linear(cin * 2, ncls)

    def forward(self, x):
        a, d = x[:, :16], x[:, 16:]
        f = torch.cat([a.mean(-1), a.amax(-1) - a.amin(-1), d.pow(2).mean(-1).sqrt(), d.abs().amax(-1)], 1)
        return self.lin(f)


def amp_norm(x):
    """윈도우 단위로 Δ 16ch 의 최대 |.| 로 나눔 (모양만 남김). 차분도 같은 값으로 나눔."""
    s = x[:, :16].abs().amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return x / s


def augment(x, g):
    B = x.shape[0]
    x = x * (1 + 0.2 * (2 * torch.rand(B, 1, 1, generator=g) - 1))                 # 전체 진폭 ±20%
    x = x * (1 + 0.05 * torch.randn(B, x.shape[1], 1, generator=g))                 # 채널별 게인 ±5%
    off = torch.zeros(B, x.shape[1], 1)
    off[:, :16] = 0.1 * torch.randn(B, 16, 1, generator=g)                          # Δ 채널 오프셋
    return x + off + 0.05 * torch.randn(x.shape, generator=g)


# ---------------------------------------------------------------- 평가
def confusion(y, p, n=3):
    m = np.zeros((n, n), int)
    np.add.at(m, (y, p), 1)
    return m


def macro_f1(m):
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return f1.mean(), f1


@torch.no_grad()
def predict(model, ds, a, bs=2048):
    model.eval()
    P = []
    for i in range(0, len(ds), bs):
        x, _ = ds.get(torch.arange(i, min(i + bs, len(ds))))
        if a.amp_norm:
            x = amp_norm(x)
        P.append(F.softmax(model(x), -1))
    return torch.cat(P).numpy()


def events(y):
    """정답 접촉 구간 [(s, e_incl, label)] (label 1/2 의 연속 구간)."""
    d = np.flatnonzero(np.diff(np.concatenate([[-9], y, [-9]])) != 0)
    return [(s, e - 1, y[s]) for s, e in zip(d[:-1], d[1:]) if y[s] in (STABLE, SLIP)]


def event_eval(trials, ends, preds):
    """접촉 구간마다: 그 안에서 끝나는 윈도우 예측의 다수결 (idle 포함 3클래스). -> confusion 3x3."""
    m = np.zeros((3, 3), int)
    for tr, e, p in zip(trials, ends, preds):
        lab = np.full(len(tr["y"]), -1)
        lab[e] = p.argmax(1)
        for s, t, c in events(tr["y"]):
            v = lab[s:t + 1]
            v = v[v >= 0]
            if len(v):
                m[c, np.bincount(v, minlength=3).argmax()] += 1
    return m


def fmt_cm(m):
    w = max(8, len(str(m.max())) + 2)
    s = " " * 8 + "".join(f"{n:>{w}}" for n in NAMES) + "   <- pred\n"
    for i, n in enumerate(NAMES):
        s += f"{n:>8}" + "".join(f"{v:>{w}}" for v in m[i]) + "\n"
    return s


def alarms(p, t, thr, k, holdoff):
    """온라인 판정 (Slip_detection_realtime 과 같은 규칙):
    접촉 시작 = 예측이 idle 에서 벗어난 시각. 접촉 시작 후 holdoff s 동안은 경보 금지
    (접촉 초반엔 slip/stable 구분 정보가 없어서 stable 오경보가 거의 다 여기서 남 — 실측).
    그 뒤 P(slip) >= thr 가 k 프레임 연속이면 경보."""
    run, t_on, out = 0, None, np.zeros(len(p), bool)
    for i in range(len(p)):
        if p[i].argmax() == IDLE:
            t_on, run = None, 0
            continue
        if t_on is None:
            t_on = t[i]
        run = run + 1 if p[i, SLIP] >= thr else 0
        out[i] = run >= k and t[i] - t_on >= holdoff
    return out


def latency_eval(trials, ends, preds, thr, k, holdoff):
    """slip 접촉: 접촉 시작(라벨 시작) -> 첫 경보까지 지연. stable 접촉: 경보가 하나라도 나면 오경보.
    idle: 경보 상승 에지 수 / 분."""
    lat, miss, st_fa, st_n, idle_fa, idle_s = [], 0, 0, 0, 0, 0.0
    for tr, e, p in zip(trials, ends, preds):
        al = np.zeros(len(tr["y"]), bool)
        al[e] = alarms(p, tr["t"][e], thr, k, holdoff)
        t, y = tr["t"], tr["y"]
        for s0, s1, c in events(y):
            hit = np.flatnonzero(al[s0:s1 + 1])
            if c == SLIP:
                if len(hit):
                    lat.append(t[s0 + hit[0]] - t[s0])
                else:
                    miss += 1
            else:
                st_n += 1
                st_fa += bool(len(hit))
        idle = np.zeros(len(y), bool)
        idle[e] = y[e] == IDLE
        rise = al & ~np.concatenate([[False], al[:-1]])
        idle_fa += int((rise & idle).sum())
        idle_s += idle.sum() * np.median(np.diff(t))
    n = len(lat) + miss
    lat = np.array(lat) * 1000
    return dict(thr=thr, k=k, holdoff=holdoff, detect=len(lat) / max(n, 1), n_slip=n,
                lat_med=float(np.median(lat)) if len(lat) else np.nan,
                lat_p90=float(np.percentile(lat, 90)) if len(lat) else np.nan,
                stable_fa=st_fa / max(st_n, 1), n_stable=st_n, idle_fa_min=idle_fa / max(idle_s / 60, 1e-9))


def plot_trial(tr, e, p, path, fs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, y = tr["t"], tr["y"]
    col = {IGNORE: "0.6", STABLE: "tab:blue", SLIP: "tab:red"}
    fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 0.5, 2]))
    ax[0].plot(t, tr["dx"] / fs, lw=0.6)
    ax[0].set_ylabel("Δ / std (16 ch)")
    for k, a_ in ((y, ax[1]),):
        for c in (IGNORE, STABLE, SLIP):
            a_.fill_between(t, 0, 1, where=k == c, color=col[c], lw=0, step="mid")
    ax[1].set_yticks([]); ax[1].set_ylabel("true")
    for c, n in ((STABLE, "stable"), (SLIP, "slip")):
        ax[2].plot(t[e], p[:, c], lw=0.8, color=col[c], label=f"P({n})")
    ax[2].plot(t[e], p[:, IDLE], lw=0.6, color="k", alpha=0.5, label="P(idle)")
    ax[2].set_ylim(-0.05, 1.05); ax[2].legend(loc="upper right", ncol=3, fontsize=8)
    ax[2].set_xlabel("t [s]")
    acc = (p.argmax(1) == y[e]).mean()
    ax[0].set_title(f"{tr['name']}   window acc {acc:.3f}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- 학습
def run_fold(trials, test_names, a, tag):
    tr_set = [t for t in trials if t["name"] not in test_names]
    te_set = [t for t in trials if t["name"] in test_names]

    # 정규화 scale: 학습 trial 의 Δ / 차분 채널별 std (-1 제외)
    dx = np.concatenate([t["dx"][t["y"] >= 0] for t in tr_set])
    dd = np.concatenate([np.diff(t["dx"], axis=0)[t["y"][1:] >= 0] for t in tr_set])
    scale = (dx.std(0) + 1e-6, dd.std(0) + 1e-6)

    ftr, fte = features(tr_set, scale), features(te_set, scale)
    # train / val: 각 학습 trial 의 앞 80% / 뒤 20% (경계에서 win 만큼 띄움)
    tr_e, va_e = [], []
    for t in tr_set:
        cut = int(0.8 * len(t["y"]))
        tr_e.append(window_index(t["y"], a.win, a.stride, 0, cut))
        va_e.append(window_index(t["y"], a.win, 2, cut + a.win))
    te_e = [window_index(t["y"], a.win, 1) for t in te_set]
    ys_tr = [t["y"] for t in tr_set]
    dtr, dva = Windows(ftr, ys_tr, tr_e, a.win, scale), Windows(ftr, ys_tr, va_e, a.win, scale)
    dte = Windows(fte, [t["y"] for t in te_set], te_e, a.win, scale) if te_set else []

    torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    model = {"cnn": CNN, "gru": GRU, "logreg": LogReg}[a.model]()
    nparam = sum(p.numel() for p in model.parameters())
    cnt = np.bincount(dtr.Y[dtr.e].numpy(), minlength=3)
    w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    print(f"[{tag}] {a.model} {nparam} params | train {len(dtr)} win {dict(zip(NAMES, cnt.tolist()))} | val {len(dva)} | test {len(dte)}")
    print(f"[{tag}] test trials: {', '.join(t['name'] for t in te_set)}")

    best, best_state, bad, t0 = -1, None, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(dtr), generator=g)
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            press = None
            if a.press_aug:                                # 누르는 성분만 0.15~1.5 배 (log-uniform), 노이즈는 그대로
                press = torch.exp(torch.empty(len(idx)).uniform_(np.log(0.15), np.log(1.5), generator=g))
            x, yb = dtr.get(idx, press)
            x = augment(x, g)
            if a.amp_norm:
                x = amp_norm(x)
            loss = F.cross_entropy(model(x), yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(yb)
        pv = predict(model, dva, a)
        f1v, _ = macro_f1(confusion(dva.Y[dva.e].numpy(), pv.argmax(1)))
        if f1v > best:
            best, bad = f1v, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"  ep {ep:3d}  loss {tot / len(perm):.4f}  val macroF1 {f1v:.3f}{'  *' if bad == 0 else ''}")
        if bad >= a.patience:
            break
    model.load_state_dict(best_state)
    print(f"[{tag}] best val macroF1 {best:.3f}  ({time.time() - t0:.0f} s)")
    out = os.path.join(a.out, f"{a.model}{'_ampnorm' if a.amp_norm else ''}{'_press' if a.press_aug else ''}_{tag}")
    os.makedirs(out, exist_ok=True)
    torch.save(dict(state=model.state_dict(), model=a.model, win=a.win, amp_norm=a.amp_norm,
                    scale_dx=scale[0], scale_dd=scale[1], channels=CH,
                    fs=float(1 / np.median(np.concatenate([np.diff(t["t"]) for t in tr_set])))),
               os.path.join(out, "model.pt"))
    if not te_set:
        print(f"[{tag}] saved {os.path.join(out, 'model.pt')}")
        return dict(tag=tag, best_val_f1=best)

    # test
    P = predict(model, dte, a)
    yt = dte.Y[dte.e].numpy()
    cm = confusion(yt, P.argmax(1))
    f1, f1c = macro_f1(cm)
    preds = np.split(P, np.cumsum([len(e) for e in te_e])[:-1])
    ecm = event_eval(te_set, te_e, preds)
    print(f"[{tag}] TEST window  acc {np.trace(cm) / cm.sum():.3f}  macroF1 {f1:.3f}  "
          f"(F1 idle {f1c[0]:.3f} / stable {f1c[1]:.3f} / slip {f1c[2]:.3f})")
    print(fmt_cm(cm))
    print(f"[{tag}] TEST event (majority vote per contact)  acc {np.trace(ecm) / max(ecm.sum(), 1):.3f}")
    print(fmt_cm(ecm))

    for t, e, p in zip(te_set, te_e, preds):
        plot_trial(t, e, p, os.path.join(out, t["name"].replace("/", "_") + ".png"), scale[0])

    print(f"[{tag}] TEST online alarm (P(slip) >= thr for k frames, after holdoff from contact onset; "
          f"latency from labeled contact start)")
    print(f"{'thr':>6}{'k':>4}{'hold':>7}{'slip detect':>13}{'lat med':>10}{'lat p90':>10}{'stable FA':>11}{'idle FA/min':>13}")
    lat = []
    for thr in (0.7, 0.9):
        for k in (3,):
            for ho in (0.0, 0.1, 0.15, 0.2, 0.3):
                r = latency_eval(te_set, te_e, preds, thr, k, ho)
                lat.append(r)
                print(f"{thr:>6.1f}{k:>4d}{ho * 1000:>5.0f}ms{r['detect']:>12.1%} {r['lat_med']:>7.0f}ms "
                      f"{r['lat_p90']:>7.0f}ms{r['stable_fa']:>10.1%} {r['idle_fa_min']:>12.2f}")
    return dict(tag=tag, f1=f1, f1c=f1c.tolist(), acc=float(np.trace(cm) / cm.sum()),
                ev_acc=float(np.trace(ecm) / max(ecm.sum(), 1)), cm=cm.tolist(), ecm=ecm.tolist(), latency=lat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--model", choices=["cnn", "gru", "logreg"], default="cnn")
    ap.add_argument("--split", choices=["trial", "object", "all"], default="trial",
                    help="all = 모든 trial 로 학습 (배포용, test 없음)")
    ap.add_argument("--win", type=int, default=60, help="윈도우 길이 (샘플, 60 = 0.5 s)")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-press-aug", dest="press_aug", action="store_false",
                    help="press 증강 끄기 (기본은 켬: 약하게 누른 stable 을 slip 으로 보던 문제 대응)")
    ap.add_argument("--no-amp-norm", dest="amp_norm", action="store_false",
                    help="윈도우별 진폭 정규화 끄기 (기본은 켬: 누르는 세기 대신 모양으로 구분, seed 3개 모두 더 좋았음)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    trials = load_trials(a.data)
    print(f"{len(trials)} trials: " + ", ".join(t["name"] for t in trials))
    if a.split == "trial":
        folds = [("trial", TEST_TRIALS)]
    elif a.split == "all":
        folds = [("all", set())]
    else:
        folds = [(f"obj-{o}", {t["name"] for t in trials if t["obj"] == o})
                 for o in sorted({t["obj"] for t in trials})]
    res = [run_fold(trials, names, a, tag) for tag, names in folds]

    print("=" * 70)
    for r in (r for r in res if "acc" in r):
        print(f"{r['tag']:>14}  window acc {r['acc']:.3f}  macroF1 {r['f1']:.3f}  event acc {r['ev_acc']:.3f}")
    if len(res) > 1:
        print(f"{'mean':>14}  window acc {np.mean([r['acc'] for r in res]):.3f}  "
              f"macroF1 {np.mean([r['f1'] for r in res]):.3f}  event acc {np.mean([r['ev_acc'] for r in res]):.3f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.model}{'_ampnorm' if a.amp_norm else ''}{'_press' if a.press_aug else ''}_{a.split}.json"), "w") as f:
        json.dump(dict(args=vars(a), results=res), f, indent=1)


if __name__ == "__main__":
    main()
