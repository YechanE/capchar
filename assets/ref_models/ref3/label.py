# -*- coding: utf-8 -*-
"""수집 데이터 정렬 + slip 라벨링.

  python label.py data/261104_rubber                 세션 안의 모든 trial
  python label.py data/261104_rubber --trial 3       trial 하나만
  python label.py data/261104_rubber --show          그림 창 띄우기 (PNG 는 항상 저장)

처리 순서
  1. 타임스탬프 지터 제거  FT: 샘플 번호를 PC 도착 시각에 직선 맞춤 (FTDI 묶음 전송 지터 제거)
                          TAC: PC 도착 시각 그대로 (ESP32 USB 는 프레임마다 바로 도착, 지터 ~0.6 ms std 실측)
  2. 노크 싱크            노크 = 처음/마지막 --knock-win 초 안의 짧은 접촉(<= --knock-max s). 노크가 3개 이상인 쪽만
                          그 구간에서 두 센서의 충격 신호를 상호상관 -> FT 시간 보정
                          (양쪽: 상수 지연 + 드리프트, 한쪽: 상수 지연, 없음: 보정 없이 경고)
  3. 접촉 구간          |F - baseline| 이 --contact N 을 넘는 구간 (그 절반까지 앞뒤로 확장 = 피크 전체)
  4. slip 피크           Ft = sqrt(Fx^2+Fy^2) 의 피크 (prominence >= --prom N, 폭 >= --min-width s)
  5. 라벨 (접촉 구간 단위, trial mode 는 collect.py 가 log.csv 에 기록)
       접촉 구간 (전체)   -> trial mode 그대로 (slip trial = slip, stable trial = stable) — 조작자 의도가 정답
       접촉 아님          -> idle
       노크 (+- --knock-pad) -> ignore  (노크 사이 빈 구간은 idle)
     확인용 경고: "slip 피크 + Ft/Fn >= --mu" 여부가 mode 와 다른 접촉을 출력 (라벨은 바꾸지 않음)
         Ft/Fn = 접촉 내 95 백분위 (Fn 이 접촉 최대의 30% 이상인 구간만 — 떼는 순간 제외)
         실측: slip 1.46~1.98, stable(접선력을 버틴 경우 포함) 0.08~0.48
  6. FT 를 택타일 시각에 보간해서 저장

출력  trial_NNN_labeled.csv  t, r1c1..r4c4 (택타일 raw, 4x4 행 우선), Fx..Tz, Ft, Fn, label
        label: 0 = idle, 1 = stable, 2 = slip, -1 = ignore (노크 — 학습에서 제외)
      trial_NNN_labeled.png  확인용 그림
"""
import argparse, csv, glob, os, re, sys
import numpy as np
from scipy.signal import find_peaks, peak_widths

# ---- 택타일 4x4 배치 (ref tactile_gui.grid_pos 와 동일 — PCB 확인 후 여기만 고치면 됨) ----
CHIP_BLOCK = {0x34: (1, 1), 0x35: (1, 0), 0x36: (0, 1), 0x37: (0, 0)}   # 칩 -> 2x2 블록 (row, col)
CH_POS = {1: (0, 0), 2: (1, 0), 4: (0, 1), 5: (1, 1)}                   # 칩 내부 채널 -> (row, col)

FS = 1000.0        # 싱크 계산용 공통 격자 (Hz)
IGNORE, IDLE, STABLE, SLIP = -1, 0, 1, 2


def load(path):
    with open(path) as f:
        hdr = f.readline().strip().split(",")
    return hdr, np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def dejitter(x, t):
    """장치 시계 x (샘플 번호) 와 PC 도착 시각 t -> 지터 없는 PC 시각.
    RFT 는 FTDI 드라이버가 ~4KB(약 0.42 s) 씩 묶어 넘겨줌 (실측). 묶음의 마지막 샘플만 거의 지연 없이 도착하므로
    그 점들(도착 하한선)에 직선을 맞춘다. 한 묶음이 두 번에 나눠 읽히면 앞 조각 끝은 늦게 도착한 점이므로,
    직선 위로 떨어진 점을 반복해서 버린다 (하한선만 남김)."""
    k = np.flatnonzero(np.diff(t, append=np.inf) > 0)               # 다음 샘플과 도착 시각이 다르면 = 읽기 묶음의 끝
    if len(k) < 4:
        k = np.arange(len(t))
    for _ in range(6):
        b, a = np.polyfit(x[k], t[k], 1)
        r = t[k] - (a + b * x[k])
        if len(k) < 8:
            break
        k = k[r <= np.median(r)]
    b, a = np.polyfit(x[k], t[k], 1)
    return a + b * x + np.min(t - (a + b * x))


def smooth(x, n):
    """이동평균 (양 끝은 있는 샘플만으로 평균 -> 끝단 왜곡 없음)."""
    n = min(max(1, int(n)), len(x))
    if n == 1:
        return x
    k = np.ones(n)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones(len(x)), k, mode="same")


def impulse(t, X, grid):
    """채널별 |고역통과| 합 (z-score) — 노크 하나가 봉우리 하나로 보임.
    (미분을 쓰면 느린 택타일(~100Hz)에서 노크가 상승/하강 두 봉우리로 갈라져 상관 피크가 어긋남)"""
    Xi = np.column_stack([np.interp(grid, t, X[:, j]) for j in range(X.shape[1])])
    hp = Xi - np.column_stack([smooth(Xi[:, j], 0.2 * FS) for j in range(Xi.shape[1])])
    s = smooth(np.abs(hp).sum(1), 0.02 * FS)
    return (s - s.mean()) / (s.std() + 1e-12)


def knock_sync(t_ft, F, t_tac, T, t0, t1, max_lag):
    """[t0, t1] 구간에서 FT 를 얼마나 밀어야(+d) 택타일과 맞는지. -> (d, corr, grid, s_ft, s_tac)"""
    grid = np.arange(t0, t1, 1 / FS)
    g, h = impulse(t_ft, F, grid), impulse(t_tac, T, grid)
    c = np.correlate(h, g, "full") / len(grid)          # c[lag] = sum h[m] g[m-lag]
    lags = np.arange(-len(g) + 1, len(g))
    k = np.abs(lags) <= max_lag * FS
    i = np.argmax(c[k])
    return lags[k][i] / FS, c[k][i], grid, g, h


def slip_peaks(t, ft, a):
    """Ft 의 slip 피크 인덱스 (prominence >= --prom, 절반 높이 폭 >= --min-width)."""
    fs = 1 / np.median(np.diff(t))
    pk, pr = find_peaks(ft, prominence=a.prom, distance=max(1, int(a.min_gap * fs)))
    if not len(pk):
        return pk
    w = peak_widths(ft, pk, rel_height=0.5, prominence_data=(pr["prominences"], pr["left_bases"], pr["right_bases"]))
    return pk[w[0] / fs >= a.min_width]                             # 노이즈 스파이크(~10-40 ms) 제거


def runs(mask):
    """bool 배열의 True 구간들 -> [(i0, i1)] (i1 포함)."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def merge(iv, gap):
    out = []
    for s, e in sorted(iv):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def rest_level(x, bin_w=0.02):
    """정지 상태 값 = 히스토그램 최빈값. 정지 중엔 값이 좁게 몰리고 누르는 동안은 넓게 퍼지므로,
    누른 시간이 절반을 넘어도 맞게 찾는다 (중앙값은 실패: stable_pen 에서 Fz -3.68 N 로 잡힘, 실측)."""
    lo, hi = np.percentile(x, [0.5, 99.5])
    edges = np.arange(lo, hi + 2 * bin_w, bin_w)
    if len(edges) < 4:
        return np.median(x)
    h, e = np.histogram(x, edges)
    i = np.argmax(smooth(h.astype(float), 5))
    return (e[i] + e[i + 1]) / 2


def contacts(t, F, a):
    """접촉 구간 [(s, e)] 와 접촉 크기 |F - baseline| (smoothed).
    --contact 를 넘는 곳을 찾고, 그 절반 값까지 앞뒤로 넓힘 (피크 전체). baseline 은 비접촉 구간의 중앙값."""
    fs = 1 / np.median(np.diff(t))
    base = np.array([rest_level(F[:, j]) for j in range(F.shape[1])])
    for _ in range(2):
        # 축별로 먼저 평활 -> 크기 (크기를 먼저 구하면 노이즈가 항상 +로 쌓임). RFT 정지 노이즈: 50ms 평활 후 최대 ~0.23 N (실측)
        Fs = np.column_stack([smooth(F[:, j] - base[j], a.contact_smooth * fs) for j in range(F.shape[1])])
        mag = np.linalg.norm(Fs, axis=1)
        hi = mag > a.contact
        iv = [(i0, i1) for i0, i1 in runs(mag > a.contact / 2) if hi[i0:i1 + 1].any()]
        free = np.ones(len(t), bool)
        for i0, i1 in iv:
            free[i0:i1 + 1] = False
        if free.sum() > 0.1 * len(t):
            base = np.median(F[free], 0)
    iv = merge([(t[i0], t[i1]) for i0, i1 in iv], a.merge)
    return [(s, e) for s, e in iv if e - s >= a.min_width], mag, Fs


def friction_ratio(t, Fs, s, e):
    """접촉 [s, e] 의 Ft/Fn (95 백분위). 떼는 순간(Fn -> 0)에 비가 튀지 않게 Fn >= 접촉 내 최대의 30% 인 구간만."""
    m = (t >= s) & (t <= e)
    fn = np.abs(Fs[m, 2])
    ok = fn >= 0.3 * fn.max()
    if not ok.any() or fn.max() < 1e-6:
        return np.inf
    return np.percentile(np.hypot(Fs[m, 0], Fs[m, 1])[ok] / fn[ok], 95)


def read_modes(sess):
    """log.csv 의 trial -> mode. 옛 헤더(mode 열 없음)에 새 행이 이어 붙은 경우도 처리 (행의 2번째 값이 slip/stable)."""
    p = os.path.join(sess, "log.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, newline="") as f:
        r = csv.reader(f)
        h = next(r, [])
        for row in r:
            if not row:
                continue
            m = row[h.index("mode")] if "mode" in h and len(row) > h.index("mode") else (row[1] if len(row) > 1 else "")
            if m in ("slip", "stable"):                              # 빈 값(옛 행) 등은 넣지 않음 -> 기본값 + 안내
                out[int(row[0])] = m
    return out


def grid_order(names):
    """b1_34_ch1 ... -> 4x4 행 우선 순서의 열 인덱스, 이름 r1c1 ..."""
    pos = {}
    for j, nm in enumerate(names):
        m = re.match(r"b\d_([0-9A-F]{2})_ch(\d)", nm)
        br, bc = CHIP_BLOCK[int(m.group(1), 16)]
        r, c = CH_POS[int(m.group(2))]
        pos[(br * 2 + r, bc * 2 + c)] = j
    keys = sorted(pos)
    return [pos[k] for k in keys], ["r%dc%d" % (r + 1, c + 1) for r, c in keys]


def process(sess, trial, mode, a, plt):
    name = "trial_%03d" % trial
    fh, fd = load(os.path.join(sess, name + "_ft.csv"))
    th, td = load(os.path.join(sess, name + "_tac.csv"))
    if len(fd) < 50 or len(td) < 20:
        print("%s: 샘플이 너무 적음 — 건너뜀" % name)
        return

    # 1. 지터 제거
    t_ft = dejitter(fd[:, 0], fd[:, 1])
    t_tac = td[:, 0]
    F = fd[:, 2:8]                         # Fx Fy Fz Tx Ty Tz
    T = td[:, 2:]

    # 2. 노크 = 처음/끝 --knock-win 초 안의 짧은 접촉 (<= --knock-max s). 실측: 노크 82~170 ms, 실제 접촉 >= 372 ms
    tb, te = max(t_ft[0], t_tac[0]), min(t_ft[-1], t_tac[-1])
    W = min(a.knock_win, (te - tb) / 2)

    def find_knocks(t):
        short = [(s, e) for s, e in contacts(t, F[:, :3], a)[0] if e - s <= a.knock_max]
        return {"start": [(s, e) for s, e in short if s < tb + W], "end": [(s, e) for s, e in short if e > te - W]}

    # 3. 싱크: 노크가 --min-knocks 개 이상인 쪽만, 그 노크 구간(+-0.5 s)에서 상호상관
    notes = []
    kn = find_knocks(t_ft)
    sync = {}                               # side -> (d, r, grid, g, h, 사용 여부)
    for side, ks in kn.items():
        if len(ks) < a.min_knocks:
            notes.append("%s 노크 없음 (%d개 검출)" % ("시작" if side == "start" else "끝", len(ks)))
            continue
        w0, w1 = max(tb, ks[0][0] - 0.5), min(te, ks[-1][1] + 0.5)
        dd, rr, grid, g, h = knock_sync(t_ft, F[:, :3], t_tac, T, w0, w1, a.max_lag)
        sync[side] = (dd, rr, grid, g, h, rr >= a.min_corr, (w0 + w1) / 2)
        if rr < a.min_corr:
            notes.append("%s 노크 상관 낮음 r=%.2f -> 이 쪽 보정 안 씀" % (side, rr))
    used = {k: v for k, v in sync.items() if v[5]}
    if len(used) == 2:                      # 상수 지연 + 드리프트
        (d0, m0), (d1, m1) = [(used[k][0], used[k][6]) for k in ("start", "end")]   # (오프셋, 노크 구간 중심 시각)
        d = d0 + (d1 - d0) * (t_ft - m0) / (m1 - m0)
    elif len(used) == 1:                    # 한쪽만 -> 상수 지연
        d = next(iter(used.values()))[0]
        notes.append("한쪽 노크만으로 상수 오프셋 보정 (드리프트 보정 없음)")
    else:
        d = 0.0
        notes.append("싱크 보정 없음 — 같은 PC 시계 + 지터 제거만 적용")
    t_ft = t_ft + d

    # 노크 -> label -1 (노크 자체 +- --knock-pad 만. 노크 사이 빈 구간은 idle)
    kn = find_knocks(t_ft)
    knock_iv = kn["start"] + kn["end"]
    ign = [(s - a.knock_pad, e + a.knock_pad) for s, e in knock_iv]

    # 4-5. 접촉 구간 + slip 피크 (FT 원래 속도에서) -> 접촉 단위 라벨
    fs_ft = 1 / np.median(np.diff(t_ft))
    ft = smooth(np.hypot(F[:, 0], F[:, 1]), a.smooth * fs_ft)
    pk = slip_peaks(t_ft, ft, a)
    cont, mag, Fs = contacts(t_ft, F[:, :3], a)
    cont = [(s, e) for s, e in cont if not any(s < ie and e > is_ for is_, ie in ign)]   # 노크 제외
    pk = pk[[not any(s <= t_ft[p] <= e for s, e in ign) for p in pk]] if len(pk) else pk

    segs = []                               # (s, e, label, Ft/Fn)
    check = []                              # 라벨은 조작자 의도(mode)대로. 피크/Ft/Fn 은 확인용 경고에만 사용
    for s, e in cont:
        mu = friction_ratio(t_ft, Fs, s, e)
        looks_slip = any(s <= t_ft[p] <= e for p in pk) and mu >= a.mu
        segs.append((s, e, SLIP if mode == "slip" else STABLE, mu))
        if looks_slip != (mode == "slip"):
            check.append("%.1f(%.2f)" % (s - t_tac[0], mu))
    lab = np.full(len(t_tac), IDLE)
    for s, e, l, _ in segs:
        lab[(t_tac >= s) & (t_tac <= e)] = l
    for s, e in ign:
        lab[(t_tac >= s) & (t_tac <= e)] = IGNORE

    n_slip = sum(l == SLIP for _, _, l, _ in segs)
    n_stab = sum(l == STABLE for _, _, l, _ in segs)
    if check:
        notes.append("%s trial 인데 %s 처럼 보이는 접촉 %d개 (라벨은 %s 유지) @ t(Ft/Fn): %s — 그림 확인" % (
            mode, "stable" if mode == "slip" else "slip", len(check), mode, " ".join(check)))

    Fi = np.column_stack([np.interp(t_tac, t_ft, F[:, j]) for j in range(6)])
    Ft_i = np.interp(t_tac, t_ft, ft)
    order, cells = grid_order(th[2:])
    out = np.column_stack([t_tac - t_tac[0], T[:, order], Fi, Ft_i, np.abs(Fi[:, 2]), lab])
    hdr = ["t"] + cells + ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "Ft", "Fn", "label"]
    fmt = ["%.6f"] + ["%d"] * len(cells) + ["%.4f"] * 8 + ["%d"]
    np.savetxt(os.path.join(sess, name + "_labeled.csv"), out, delimiter=",", header=",".join(hdr), comments="", fmt=fmt)

    sy = "  ".join("%s %+.1f ms (r=%.2f)%s" % (k, v[0] * 1e3, v[1], "" if v[5] else " X") for k, v in sync.items()) or "none"
    print("%s [%s]: knocks %d/%d  sync: %s  접촉 %d = slip %d / stable %d"
          % (name, mode, len(kn["start"]), len(kn["end"]), sy, len(segs), n_slip, n_stab))
    print("    samples: " + "  ".join("%s %d" % (nm, (lab == v).sum()) for nm, v in
                                      (("idle", IDLE), ("stable", STABLE), ("slip", SLIP), ("ignore", IGNORE))))
    for n in notes:
        print("    !! " + n)

    # ---- 확인용 그림 ----
    t0 = t_tac[0]
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 2, 1.2])
    ax1 = fig.add_subplot(gs[0, :]); ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    color = {SLIP: "r", STABLE: "b"}
    for ax in (ax1, ax2):
        for s, e, l, mu in segs:
            ax.axvspan(s - t0, e - t0, color=color[l], alpha=0.2, lw=0)
        for s, e in ign:
            ax.axvspan(s - t0, e - t0, color="0.5", alpha=0.2, lw=0)
    for j, nm in enumerate(("Fx", "Fy", "Fz")):
        ax1.plot(t_ft - t0, F[:, j], lw=0.6, label=nm)
    ax1.plot(t_ft - t0, ft, "k", lw=1.2, label="Ft (xy)")
    ax1.plot(t_ft - t0, mag, "m:", lw=0.8, label="|F| contact")
    ax1.axhline(a.contact, color="m", lw=0.5, ls="--")
    ax1.plot(t_ft[pk] - t0, ft[pk], "rv", ms=4)
    for s, e, l, mu in segs:                # 접촉마다 Ft/Fn 표시 (--mu 조정용)
        ax1.text((s + e) / 2 - t0, 0.97, "%.2f" % mu, transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=7, color=color[l])
    for s, e in knock_iv:
        ax1.axvline((s + e) / 2 - t0, color="g", lw=0.5, alpha=0.6)
    ax1.set_ylabel("N"); ax1.legend(loc="lower right", ncol=5, fontsize=8)
    ax1.set_title("%s [%s]   red = slip, blue = stable, gray = knock, white = idle   (numbers = Ft/Fn, check only)" % (name, mode))
    ax2.plot(t_tac - t0, T[:, order] - np.median(T[:, order], 0), lw=0.6)
    ax2.set_ylabel("tactile raw - median"); ax2.set_xlabel("t (s)")
    for col, lbl in enumerate(("start", "end")):
        ax = fig.add_subplot(gs[2, col]); ax.set_yticks([])
        if lbl not in sync:
            ax.text(0.5, 0.5, "%s: no knocks (%d found)" % (lbl, len(kn[lbl])), ha="center", va="center",
                    transform=ax.transAxes, color="r")
            ax.set_xticks([])
            continue
        dd, cc, grid, g, h, ok, _ = sync[lbl]
        ax.plot(grid - t0, h, lw=0.8, label="tactile")
        ax.plot(grid + dd - t0, g, lw=0.8, label="FT (shifted)")
        ax.set_title("%s knocks: FT %+.1f ms, r=%.2f%s" % (lbl, dd * 1e3, cc, "" if ok else " (not used)"), fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(sess, name + "_labeled.png"), dpi=110)
    if not a.show:
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="세션 폴더 (data/<yymmdd>_<tag>)")
    ap.add_argument("--trial", type=int, help="trial 번호 하나만")
    ap.add_argument("--show", action="store_true", help="그림 창 띄우기")
    ap.add_argument("--mode", choices=("slip", "stable"), help="log.csv 의 trial mode 대신 강제 지정")
    g = ap.add_argument_group("접촉 / slip 검출")
    g.add_argument("--contact", type=float, default=0.6, help="접촉 판정 |F| [N] (기본 0.6, 절반 값까지 구간 확장)")
    g.add_argument("--contact-smooth", type=float, default=0.05, help="F 축별 이동평균 창 [s] (기본 0.05)")
    g.add_argument("--prom", type=float, default=0.5, help="Ft 피크 최소 prominence [N] (기본 0.5)")
    g.add_argument("--mu", type=float, default=0.8, help="확인용 경고 기준 Ft/Fn (기본 0.8; 라벨에는 영향 없음)")
    g.add_argument("--min-width", type=float, default=0.05, help="피크 절반 높이 폭 / 접촉 최소 길이 [s] (기본 0.05)")
    g.add_argument("--merge", type=float, default=0.05, help="이보다 가까운 접촉 구간은 합침 [s] (기본 0.05)")
    g.add_argument("--min-gap", type=float, default=0.02, help="피크 최소 간격 [s] (기본 0.02)")
    g.add_argument("--smooth", type=float, default=0.01, help="Ft 이동평균 창 [s] (기본 0.01)")
    g = ap.add_argument_group("노크 싱크")
    g.add_argument("--knock-win", type=float, default=10.0,
                   help="처음/끝 노크 탐색 구간 [s] (기본 10; 노크가 6~8 s 에 시작한 trial 있음, 실측)")
    g.add_argument("--knock-max", type=float, default=0.25, help="이보다 짧은 접촉 = 노크 [s] (기본 0.25; 실측 노크 0.08~0.17, 접촉 >= 0.37)")
    g.add_argument("--min-knocks", type=int, default=3, help="싱크에 쓰려면 한쪽에 노크가 몇 개 이상 (기본 3)")
    g.add_argument("--knock-pad", type=float, default=0.2, help="노크 앞뒤 제외 여유 [s] (기본 0.2)")
    g.add_argument("--max-lag", type=float, default=0.2, help="최대 싱크 보정 [s] (기본 0.2)")
    g.add_argument("--min-corr", type=float, default=0.3, help="이보다 상관이 낮으면 그 쪽 노크 보정 안 씀 (기본 0.3)")
    a = ap.parse_args()

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials = [a.trial] if a.trial else sorted(int(re.search(r"trial_(\d+)_ft", f).group(1))
                                             for f in glob.glob(os.path.join(a.session, "trial_*_ft.csv")))
    if not trials:
        sys.exit("trial 파일 없음: %s" % a.session)
    modes = read_modes(a.session)
    missing = [tr for tr in trials if tr not in modes]
    if missing and not a.mode:
        print("(log.csv 에 mode 없는 trial %s — slip 으로 처리. --mode 로 지정 가능)" % " ".join(map(str, missing)))
    for tr in trials:
        process(a.session, tr, a.mode or modes.get(tr, "slip"), a, plt)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
