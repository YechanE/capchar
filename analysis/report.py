"""P7 분석 (계획서 §12): 탁셀별 F–ΔC/C₀ 곡선, 감도·히스테리시스·반복성 표, 4×4 크로스토크 행렬.

    python -m analysis.report runs/2026-10-23_153012_mock16

summarize()의 유지 구간 표(summary.csv)를 읽어 run 폴더의 report/ 아래에 쓴다.
  characterization.csv   탁셀별 감도 · 직선성 · 히스테리시스 · 반복성 · 크로스토크
  crosstalk_matrix.csv   16×16: 행 = 누른 탁셀, 열 = 반응한 채널, 값 = ΔC/C₀(열) ÷ ΔC/C₀(행)
  curves.png             4×4 작은 그림: 가압(파랑 ●)·제하(주황 ▲ 점선), 회차마다 점, 가압 직선
  crosstalk.png          16×16 행렬(대각 제외) + 누른 탁셀마다 4×4 반응 지도
  report.html            위 그림과 표를 한 파일에 (이미지 내장)

정의 (FS = 그 탁셀의 최대 힘·가압 구간 평균 ΔC/C₀)
  감도 S        가압 구간 전체 점(모든 회차)의 ΔC/C₀ 대 F 직선 기울기 [%/N]
  직선성        그 직선에서 벗어난 최대 잔차 / FS [%FS]
  히스테리시스  회차마다 같은 목표 힘의 (제하 − 가압) ΔC/C₀를 힘 차이만큼 S로 보정한 값의 최댓값, 회차 평균 [%FS]
  반복성        (목표 힘, 가압/제하)마다 회차 사이 표준편차(힘 보정)의 최댓값 [%FS, 1σ]. 회차가 2회 이상일 때만
  크로스토크    최대 힘·가압 구간에서 다른 채널 반응 ÷ 누른 탁셀 반응. 상하좌우 이웃 평균과 전체 최댓값
가짜 장치 기록이면 meta.json의 mock_truth로 참값을 계산해 같이 적는다.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd

from analysis.summarize import summarize

N = 4
LOAD, UNLOAD = "#2a78d6", "#eb6834"          # 범주 1·2번 (dataviz 기본 팔레트)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ── 계산 ──────────────────────────────────────────────────────────
def neighbors(i: int, n: int = N):
    r, c = divmod(i, n)
    return [rr * n + cc for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= rr < n and 0 <= cc < n]


def characterize(summary: pd.DataFrame, n: int = N):
    s = summary.dropna(subset=["dC_rel"]).copy()
    if "branch" not in s:
        s["branch"] = "load"
    rows, mat = [], np.full((n * n, n * n), np.nan)
    for taxel, g in s.groupby("taxel"):
        ld = g[g["branch"] == "load"]
        if len(ld) < 2:
            continue
        S, b = np.polyfit(ld["F_mean"], ld["dC_rel"], 1)
        f_max = ld["target_N"].max()
        top = ld[np.isclose(ld["target_N"], f_max)]
        fs = float(top["dC_rel"].mean())
        resid = ld["dC_rel"] - (S * ld["F_mean"] + b)
        ss = ((ld["dC_rel"] - ld["dC_rel"].mean()) ** 2).sum()
        corr = g["dC_rel"] - S * (g["F_mean"] - g["target_N"])      # 목표 힘에서의 값으로 보정

        hyst = []
        for _, gc in g.assign(corr=corr).groupby("cycle"):
            lv = gc[gc["branch"] == "load"].groupby("target_N")["corr"].mean()
            uv = gc[gc["branch"] == "unload"].groupby("target_N")["corr"].mean()
            both = lv.index.intersection(uv.index)
            if len(both):
                hyst.append(float((uv[both] - lv[both]).abs().max()))
        rep = g.assign(corr=corr).groupby(["target_N", "branch"])["corr"].std(ddof=1).dropna()

        i = int(taxel) - 1
        d_cols = [f"d{k:02d}" for k in range(n * n)]
        if all(c in top for c in d_cols):
            row = top[d_cols].mean().to_numpy() / fs
            mat[i] = row
        nb = [mat[i, j] for j in neighbors(i, n)] if not np.isnan(mat[i]).all() else []
        off = np.delete(mat[i], i) if not np.isnan(mat[i]).all() else np.array([np.nan])
        rows.append(dict(
            taxel=int(taxel), C0_pF=float(g["C0_pF"].mean()),
            sens_pct_per_N=S * 100, intercept_pct=b * 100,
            r2=1 - (resid ** 2).sum() / ss if ss > 0 else np.nan,
            fs_pct=fs * 100, f_max_N=float(f_max),
            nonlin_pctFS=float(resid.abs().max() / fs * 100),
            hyst_pctFS=float(np.mean(hyst) / fs * 100) if hyst else np.nan,
            repeat_pctFS=float(rep.max() / fs * 100) if len(rep) else np.nan,
            xtalk_nb_mean_pct=float(np.nanmean(nb) * 100) if nb else np.nan,
            xtalk_max_pct=float(np.nanmax(off) * 100) if np.isfinite(off).any() else np.nan,
            cycles=int(g["cycle"].nunique()), n_holds=len(g)))
    return pd.DataFrame(rows), mat


def mock_truth(meta: dict, forces, n: int = N):
    """가짜 장치에 넣어 둔 참값 (sim/mock_cap.py 모델로 계산)."""
    mt = meta.get("mock_truth") or {}
    if "cap_sens_per_N" not in mt:
        return None
    sens = np.asarray(mt["cap_sens_per_N"], float)
    pitch, sigma = float(mt.get("pitch_m", 0.006)), float(mt.get("cap_sigma_m", 0.0025))
    eta = float(mt.get("cap_hysteresis", 0.0))
    rc = np.array([divmod(k, n) for k in range(n * n)], float)
    d2 = ((rc[:, None, :] - rc[None, :, :]) ** 2).sum(-1) * pitch ** 2
    mat = sens[None, :] / sens[:, None] * np.exp(-d2 / (2 * sigma ** 2))
    forces = sorted(set(forces))
    p = max(forces)
    unload_levels = [f for f in forces if f < p]
    hyst = max((eta * (p - f) * f / p ** 2 for f in unload_levels), default=0.0) * 100
    return {"sens_pct_per_N": sens * 100, "matrix": mat, "hyst_pctFS": hyst, "eta": eta}


# ── 그림 ──────────────────────────────────────────────────────────
KO_FONTS = ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP")   # Windows · Ubuntu (fonts-nanum · fonts-noto-cjk)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    ko = [f for f in KO_FONTS if f in have][:1]   # 없는 글꼴 이름을 넣으면 matplotlib가 경고를 낸다
    plt.rcParams.update({
        "font.family": ko + ["DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 9, "axes.edgecolor": "#b9b8b3", "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 160,
    })
    return plt


def plot_curves(summary: pd.DataFrame, ch: pd.DataFrame, path, n: int = N):
    plt = _mpl()
    s = summary.dropna(subset=["dC_rel"])
    fig, axes = plt.subplots(n, n, figsize=(11, 9.6), sharex=True, sharey=True)
    ymax = s["dC_rel"].max() * 100 * 1.08
    for k, ax in enumerate(axes.flat):
        taxel = k + 1
        g = s[s["taxel"] == taxel]
        for branch, col, mk, ls in (("load", LOAD, "o", "-"), ("unload", UNLOAD, "^", "--")):
            gb = g[g["branch"] == branch] if "branch" in g else g
            if not len(gb):
                continue
            ax.scatter(gb["F_mean"], gb["dC_rel"] * 100, s=16, marker=mk, color=col, zorder=3,
                       edgecolors="white", linewidths=0.6)
            m = gb.groupby("target_N")[["F_mean", "dC_rel"]].mean().sort_index()
            if branch == "unload" and "branch" in g:          # 제하 선은 최대 힘 점에서 시작해 고리를 닫는다
                ld = g[g["branch"] == "load"]
                top = ld[np.isclose(ld["target_N"], ld["target_N"].max())][["F_mean", "dC_rel"]].mean()
                m = pd.concat([m, top.to_frame().T])
            ax.plot(m["F_mean"], m["dC_rel"] * 100, ls=ls, color=col, lw=1.6, zorder=2)
        row = ch[ch["taxel"] == taxel]
        if len(row):
            r = row.iloc[0]
            ax.text(0.04, 0.95, f"{taxel}", transform=ax.transAxes, va="top", fontsize=10, fontweight="bold",
                    color=INK)
            txt = f"S {r.sens_pct_per_N:.2f} %/N"
            if np.isfinite(r.hyst_pctFS):
                txt += f"\nH {r.hyst_pctFS:.1f} %FS"
            ax.text(0.96, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, None)
    for ax in axes[-1]:
        ax.set_xlabel("누르는 힘 F [N]")
    for ax in axes[:, 0]:
        ax.set_ylabel("ΔC/C₀ [%]")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=LOAD, marker="o", lw=1.6), Line2D([], [], color=UNLOAD, marker="^", ls="--", lw=1.6)],
               ["가압 (load)", "제하 (unload)"], loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=2, frameon=False,
               fontsize=10)
    fig.suptitle("탁셀별 F–ΔC/C₀ (점 = 회차별 유지 구간 평균, 선 = 회차 평균)", y=0.995, fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(path)
    plt.close(fig)


def plot_crosstalk(mat: np.ndarray, path, n: int = N):
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    blues = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
    blues.set_bad("#efeeea")
    off = mat * 100
    np.fill_diagonal(off, np.nan)
    off = np.clip(off, 0, None)                  # 잡음으로 생긴 음수는 0 (먼 채널은 잡음 수준)
    vmax = float(np.nanmax(off)) if np.isfinite(off).any() else 1.0
    norm = Normalize(vmin=0, vmax=vmax)          # 선형: 0에 가까운 칸은 배경 쪽으로 옅어진다
    txt_on = lambda v: "white" if v > 0.55 * vmax else INK

    fig = plt.figure(figsize=(12.5, 5.8))
    ax = fig.add_axes([0.04, 0.1, 0.42, 0.8])
    im = ax.imshow(off, cmap=blues, norm=norm)
    for (r, c), v in np.ndenumerate(off):
        if np.isfinite(v) and v >= 1.0:
            ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6, color=txt_on(v))
    ax.set_xticks(range(n * n), [str(k + 1) for k in range(n * n)], fontsize=7)
    ax.set_yticks(range(n * n), [str(k + 1) for k in range(n * n)], fontsize=7)
    ax.set_xlabel("반응한 채널")
    ax.set_ylabel("누른 탁셀")
    ax.grid(False)
    for k in range(n * n):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="#b9b8b3", lw=0.6, hatch="////"))
    ax.set_title("16×16 크로스토크 [%] (대각 = 자기 자신, 빗금; 1% 이상만 숫자)", fontsize=10, color=INK)
    cax = fig.add_axes([0.47, 0.1, 0.012, 0.8])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("ΔC/C₀(채널) ÷ ΔC/C₀(누른 탁셀) [%]", color=INK2)

    gs = fig.add_gridspec(n, n, left=0.56, right=0.99, top=0.9, bottom=0.1, wspace=0.08, hspace=0.12)
    for i in range(n * n):
        a = fig.add_subplot(gs[i // n, i % n])
        grid = off[i].reshape(n, n)
        a.imshow(grid, cmap=blues, norm=norm)
        r, c = divmod(i, n)
        a.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=True, fc="#0b0b0b"))
        for (rr, cc), v in np.ndenumerate(grid):
            if np.isfinite(v) and v >= 1.0:
                a.text(cc, rr, f"{v:.0f}", ha="center", va="center", fontsize=6, color=txt_on(v))
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color("#d6d5d0")
        a.set_title(f"{i + 1}번 누름", fontsize=7, color=INK2, pad=2)
    fig.text(0.775, 0.955, "누른 탁셀마다 4×4 반응 지도 (검정 = 누른 자리)", ha="center", fontsize=10, color=INK)
    fig.savefig(path)
    plt.close(fig)


# ── 보고서 ────────────────────────────────────────────────────────
def _img(path) -> str:
    return "data:image/png;base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def _table(df: pd.DataFrame, fmt: dict) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            s = "–" if (isinstance(v, float) and not math.isfinite(v)) else (f.format(v) if f else str(v))
            tds.append(f"<td>{html.escape(s)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


COLS = {"taxel": "탁셀", "C0_pF": "C₀ [pF]", "sens_pct_per_N": "감도 [%/N]", "r2": "R²",
        "nonlin_pctFS": "직선성 [%FS]", "hyst_pctFS": "히스테리시스 [%FS]", "repeat_pctFS": "반복성 1σ [%FS]",
        "xtalk_nb_mean_pct": "이웃 크로스토크 평균 [%]", "xtalk_max_pct": "크로스토크 최대 [%]"}
FMT = {"C₀ [pF]": "{:.3f}", "감도 [%/N]": "{:.3f}", "R²": "{:.5f}", "직선성 [%FS]": "{:.2f}",
       "히스테리시스 [%FS]": "{:.2f}", "반복성 1σ [%FS]": "{:.3f}", "이웃 크로스토크 평균 [%]": "{:.2f}",
       "크로스토크 최대 [%]": "{:.2f}", "탁셀": "{:.0f}"}


def write_html(run: pathlib.Path, out: pathlib.Path, meta: dict, ch: pd.DataFrame, truth, checks: list):
    proto = meta.get("protocol", {})
    t = ch.rename(columns=COLS)[list(COLS.values())]
    agg = {
        "감도 [%/N]": (ch["sens_pct_per_N"].mean(), ch["sens_pct_per_N"].std() / ch["sens_pct_per_N"].mean() * 100),
    }
    tiles = [
        ("감도 평균", f"{agg['감도 [%/N]'][0]:.2f} %/N", f"탁셀 사이 편차 {agg['감도 [%/N]'][1]:.1f}% (CV)"),
        ("히스테리시스 최대", f"{ch['hyst_pctFS'].max():.2f} %FS" if ch["hyst_pctFS"].notna().any() else "–",
         "제하 단계가 있을 때만"),
        ("반복성 최대 (1σ)", f"{ch['repeat_pctFS'].max():.3f} %FS" if ch["repeat_pctFS"].notna().any() else "–",
         f"{int(ch['cycles'].max())}회 반복"),
        ("이웃 크로스토크", f"{ch['xtalk_nb_mean_pct'].mean():.2f} %", f"최대 {ch['xtalk_max_pct'].max():.2f} %"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                        for k, v, s in tiles)
    check_html = ""
    if checks:
        check_html = ("<h2>가짜 장치 참값과 비교</h2><p>가짜 Cap에 넣어 둔 값(meta.json의 mock_truth)과 분석 결과를 비교했습니다. "
                      "분석 코드가 맞게 계산하는지 확인하는 용도이며, 실제 센서 성능이 아닙니다.</p>"
                      + _table(pd.DataFrame(checks, columns=["항목", "참값", "분석값", "차이"]), {}))
    mode = meta.get("mode", "")
    doc = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cap 특성평가 결과</title>
<style>
:root {{ --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --tile:#f3f2ef; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#3a3a37; --tile:#242422; }} }}
:root[data-theme="dark"] {{ --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --line:#3a3a37; --tile:#242422; }}
body {{ margin:0; background:var(--surface); color:var(--ink); font:15px/1.6 "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", system-ui, sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:28px 16px 60px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} h2 {{ font-size:18px; margin:36px 0 10px; }}
.meta {{ color:var(--ink2); font-size:13px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:20px 0; }}
.tile {{ background:var(--tile); border-radius:8px; padding:14px 16px; }}
.tile .k {{ color:var(--ink2); font-size:13px; }} .tile .v {{ font-size:24px; font-weight:700; }} .tile .s {{ color:var(--ink2); font-size:12px; }}
img {{ width:100%; height:auto; background:#fcfcfb; border-radius:6px; }}
.scroll {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; width:100%; }}
th, td {{ padding:5px 8px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
th {{ color:var(--ink2); font-weight:600; }} th:first-child, td:first-child {{ text-align:left; }}
dl {{ display:grid; grid-template-columns:max-content 1fr; gap:4px 16px; font-size:14px; }} dt {{ color:var(--ink2); }} dd {{ margin:0; }}
.note {{ color:var(--ink2); font-size:13px; }}
</style></head><body><main>
<h1>Cap 센서 특성평가 결과</h1>
<div class="meta">{html.escape(run.name)} · {html.escape(meta.get('created', ''))} · {'가짜 장치' if mode == 'mock' else html.escape(mode)}
 · 힘 단계 {html.escape(str(proto.get('force_steps', '')))} N · 유지 {proto.get('hold_s', '')} s · {int(ch['cycles'].max())}회</div>
<div class="tiles">{tile_html}</div>
<h2>탁셀별 F–ΔC/C₀</h2>
<img src="{_img(out / 'curves.png')}" alt="16개 탁셀의 힘 대 ΔC/C0 곡선, 가압과 제하">
<h2>감도 · 직선성 · 히스테리시스 · 반복성</h2>
<div class="scroll">{_table(t, FMT)}</div>
<p class="note">CSV: report/characterization.csv</p>
<h2>4×4 크로스토크</h2>
<img src="{_img(out / 'crosstalk.png')}" alt="16×16 크로스토크 행렬과 누른 탁셀별 4×4 반응 지도">
<p class="note">선형 색 척도 (0 = 배경색). 최대 힘·가압 구간에서 각 채널의 ΔC/C₀를 누른 탁셀의 ΔC/C₀로 나눈 값입니다. 행렬 전체는 report/crosstalk_matrix.csv에 있습니다.</p>
{check_html}
<h2>정의</h2>
<dl>
<dt>FS</dt><dd>그 탁셀의 최대 힘·가압 구간 평균 ΔC/C₀</dd>
<dt>감도</dt><dd>가압 구간 모든 회차의 점으로 맞춘 ΔC/C₀ 대 F 직선의 기울기</dd>
<dt>직선성</dt><dd>그 직선에서 벗어난 최대 잔차 ÷ FS</dd>
<dt>히스테리시스</dt><dd>같은 목표 힘에서 (제하 − 가압)의 최댓값, 회차 평균 ÷ FS. 실제 힘이 목표와 조금 다른 만큼 감도로 보정</dd>
<dt>반복성</dt><dd>(목표 힘, 가압/제하)마다 회차 사이 표준편차의 최댓값 ÷ FS (1σ)</dd>
<dt>크로스토크</dt><dd>누른 탁셀 외 채널 반응 ÷ 누른 탁셀 반응. 이웃 = 상하좌우</dd>
<dt>유지 구간</dt><dd>각 HOLD 구간의 앞 20%는 버리고 평균. Cap 프레임은 구간 안에 다 들어온 것만 사용</dd>
</dl>
</main></body></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")


def report(run_dir, settle_frac: float = 0.2):
    run = pathlib.Path(run_dir)
    out = run / "report"
    out.mkdir(exist_ok=True)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    summary, _ = summarize(run, settle_frac)
    if summary.empty or "dC_rel" not in summary:
        raise ValueError("유지 구간과 Cap 기록이 있는 측정 폴더가 아님")
    ch, mat = characterize(summary)
    ch.to_csv(out / "characterization.csv", index=False)
    labels = [str(k + 1) for k in range(N * N)]
    pd.DataFrame(mat, index=pd.Index(labels, name="pressed"), columns=labels).to_csv(out / "crosstalk_matrix.csv")
    plot_curves(summary, ch, out / "curves.png")
    plot_crosstalk(mat, out / "crosstalk.png")

    checks = []
    truth = mock_truth(meta, summary["target_N"].unique())
    if truth is not None:
        ts = truth["sens_pct_per_N"][ch["taxel"].to_numpy() - 1]
        err = (ch["sens_pct_per_N"].to_numpy() / ts - 1) * 100
        checks.append(["감도 (16개)", f"{ts.mean():.3f} %/N 평균", f"{ch['sens_pct_per_N'].mean():.3f} %/N 평균",
                       f"오차 최대 {np.abs(err).max():.2f}%"])
        if ch["hyst_pctFS"].notna().any():
            checks.append([f"히스테리시스 (η = {truth['eta']:g})", f"{truth['hyst_pctFS']:.2f} %FS",
                           f"{ch['hyst_pctFS'].mean():.2f} %FS 평균",
                           f"탁셀 범위 {ch['hyst_pctFS'].min():.2f} … {ch['hyst_pctFS'].max():.2f}"])
        T = truth["matrix"]
        nb_true = np.mean([T[i, j] for i in range(N * N) for j in neighbors(i)]) * 100
        off = ~np.eye(N * N, dtype=bool) & np.isfinite(mat)
        checks.append(["이웃 크로스토크 평균", f"{nb_true:.2f} %", f"{ch['xtalk_nb_mean_pct'].mean():.2f} %",
                       f"행렬 전체 차이 최대 {np.nanmax(np.abs(mat - T)[off]) * 100:.2f} %p"])
    write_html(run, out, meta, ch, truth, checks)
    return ch, mat, checks


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="P7 특성평가 보고서")
    ap.add_argument("run_dir")
    ap.add_argument("--settle", type=float, default=0.2)
    args = ap.parse_args(argv)
    ch, mat, checks = report(args.run_dir, args.settle)
    pd.set_option("display.width", 160)
    print(ch.round(4).to_string(index=False))
    for c in checks:
        print(" · ".join(c))
    print(f"보고서: {pathlib.Path(args.run_dir) / 'report' / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
