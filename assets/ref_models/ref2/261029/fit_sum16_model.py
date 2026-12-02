"""Fit a 16-channel-sum cap-to-force model on 261022 and validate it on 261029.

All 16 cubics (48 coefficients) are fitted jointly on the 261022 single-taxel
presses so that the summed force of every channel matches the Instron force:

    force_N = sum_j (a_j * dcap_j**3 + b_j * dcap_j**2 + c_j * dcap_j)

dcap_j is channel j's T1_*_diff change in pF with the same baseline and
conversion as 261022 fit_cap_force.py. The model is then applied unchanged to
every 261029 multi-taxel trial; no 261029 data and no knowledge of which taxels
were pressed are used. Python standard library only.

Usage:
    python fit_sum16_model.py
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CALIBRATION_ROOT = ROOT.parent / "261022"
CAP_PER_COUNT = 2.1 / 2**20  # pF/count; same as 261022 fit_cap_force.py
# Sync aligns the last Instron sample to the sensor's release knee, so the final
# few tensile rows already see the sensor falling. Leave them out.
RELEASE_GUARD_S = 0.2
CHANNELS = [f"T1_r{r}c{c}_diff" for r in range(4) for c in range(4)]
N = len(CHANNELS)
TRAIN_STRIDE = 2  # use every 2nd 261022 tensile row to keep the joint fit fast


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_trial(path: Path, channels: list[str]):
    # Same row selection and baseline rule as 261022 fit_cap_force.py: original
    # tensile rows only, baseline = median of the first 10% of those rows.
    tensile = [row for row in read_csv(path) if row["row_source"] == "tensile"]
    end_time = float(tensile[-1]["time_s"]) - RELEASE_GUARD_S
    records = []
    for row in tensile:
        if float(row["time_s"]) > end_time:
            continue
        try:
            force = float(row["force_N"])
            counts = [float(row[c]) for c in channels]
        except (ValueError, TypeError):
            continue
        if math.isfinite(force) and all(math.isfinite(v) for v in counts):
            records.append((force, counts))
    if len(records) < 20:
        raise ValueError(f"Too few valid tensile rows in {path}")
    n_base = max(20, round(len(records) * 0.1))
    baselines = [median(r[1][i] for r in records[:n_base]) for i in range(len(channels))]
    return [(force, [(v - b) * CAP_PER_COUNT for v, b in zip(counts, baselines)])
            for force, counts in records]


def solve(matrix, vector):
    n = len(vector)
    work = [matrix[i][:] + [vector[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(work[row][column]))
        if abs(work[pivot][column]) < 1e-14:
            raise ValueError("Joint cubic fit is singular")
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(column + 1, n):
            factor = work[row][column] / work[column][column]
            if factor:
                for k in range(column, n + 1):
                    work[row][k] -= factor * work[column][k]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        solution[row] = (work[row][n] - math.fsum(work[row][k] * solution[k] for k in range(row + 1, n))) / work[row][row]
    return solution


def predict_one(coefficients, caps):
    return math.fsum(a * s ** 3 + b * s ** 2 + c * s for (a, b, c), s in zip(coefficients, caps))


def fit_joint(train):
    """Least-squares fit of 48 coefficients: force = sum_j cubic_j(dcap_j)."""
    scales = [max(abs(caps[j]) for _, caps in train) or 1.0 for j in range(N)]
    size = 3 * N
    normal = [[0.0] * size for _ in range(size)]
    target = [0.0] * size
    for force, caps in train:
        x = []
        for s, scale in zip(caps, scales):
            v = s / scale
            x.extend((v ** 3, v ** 2, v))
        for a in range(size):
            xa = x[a]
            row = normal[a]
            for b in range(a, size):
                row[b] += xa * x[b]
            target[a] += xa * force
    for a in range(size):
        for b in range(a):
            normal[a][b] = normal[b][a]
        normal[a][a] += 1e-9  # tiny ridge for numerical safety only
    solution = solve(normal, target)
    coefficients = [(solution[3 * j] / scales[j] ** 3, solution[3 * j + 1] / scales[j] ** 2,
                     solution[3 * j + 2] / scales[j]) for j in range(N)]
    squared = [(predict_one(coefficients, caps) - force) ** 2 for force, caps in train]
    return coefficients, math.sqrt(math.fsum(squared) / len(squared))


def evaluate(root: Path, calibration_root: Path, out: Path):
    sync_1022 = calibration_root / "sync_output"
    train = []
    for trial in read_csv(sync_1022 / "alignment_summary.csv"):
        train.extend(load_trial(sync_1022 / f"{trial['log']}_aligned.csv", CHANNELS)[::TRAIN_STRIDE])
    coefficients, train_rmse = fit_joint(train)
    print(f"261022 training rows: {len(train)}, training RMSE {train_rmse:.4f} N")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sum16_coefficients.csv", [
        {"channel": c, "a_N_per_pF3": f"{a:.12g}", "b_N_per_pF2": f"{b:.12g}", "c_N_per_pF": f"{cc:.12g}"}
        for c, (a, b, cc) in zip(CHANNELS, coefficients)])

    trials, curves = [], []
    for summary in read_csv(root / "sync_output" / "alignment_summary.csv"):
        log, indenter = summary["log"], summary["indenter"]
        samples = load_trial(root / "sync_output" / f"{log}_aligned.csv", CHANNELS)
        measured = [force for force, _ in samples]
        predicted = [predict_one(coefficients, caps) for _, caps in samples]
        errors = [p - m for p, m in zip(predicted, measured)]
        peak = max(range(len(measured)), key=measured.__getitem__)
        mean_m = sum(measured) / len(measured)
        ss_tot = math.fsum((m - mean_m) ** 2 for m in measured)
        row = {
            "log": log, "indenter": indenter, "n_samples": len(samples),
            "peak_force_N": f"{measured[peak]:.4f}",
            "predicted_at_peak_N": f"{predicted[peak]:.4f}",
            "peak_error_pct": f"{100 * (predicted[peak] - measured[peak]) / measured[peak]:+.2f}",
            "rmse_N": f"{math.sqrt(math.fsum(e * e for e in errors) / len(errors)):.4f}",
            "bias_N": f"{math.fsum(errors) / len(errors):+.4f}",
            "max_abs_error_N": f"{max(abs(e) for e in errors):.4f}",
            "r2": f"{1 - math.fsum(e * e for e in errors) / ss_tot:.4f}",
        }
        trials.append(row)
        curves.append((log, indenter, measured, predicted, errors, row))
        print(f"{log:5} {indenter}  peak error {row['peak_error_pct']}%  RMSE {row['rmse_N']} N  R2 {row['r2']}")
    write_csv(out / "sum16_trials.csv", trials)
    groups = []
    for indenter in ("2x2", "3x3", "4x4"):
        group = [c for c in curves if c[1] == indenter]
        errors = [e for c in group for e in c[4]]
        peaks = [float(c[5]["peak_error_pct"]) for c in group]
        groups.append({
            "indenter": indenter, "n_trials": len(group),
            "pooled_rmse_N": f"{math.sqrt(math.fsum(e * e for e in errors) / len(errors)):.4f}",
            "pooled_bias_N": f"{math.fsum(errors) / len(errors):+.4f}",
            "mean_peak_error_pct": f"{sum(peaks) / len(peaks):+.2f}",
            "min_peak_error_pct": f"{min(peaks):+.2f}",
            "max_peak_error_pct": f"{max(peaks):+.2f}",
        })
        print(groups[-1])
    write_csv(out / "sum16_by_indenter.csv", groups)
    write_csv(out / "sum16_parameters.csv", [
        {"parameter": "train_rows_261022", "value": len(train)},
        {"parameter": "train_stride", "value": TRAIN_STRIDE},
        {"parameter": "train_rmse_261022_N", "value": f"{train_rmse:.4f}"},
    ])
    write_plot(out / "sum16_pred_vs_meas.svg", curves)
    write_coefficient_plot(out / "sum16_coefficient_curves.svg", coefficients)
    print(f"Saved to {out}")


def write_coefficient_plot(path: Path, coefficients, cap_max: float = 0.45):
    """Each channel's cubic, laid out on the physical taxel grid of ../labeling.md."""
    def force(coef, s):
        a, b, c = coef
        return a * s ** 3 + b * s ** 2 + c * s

    probe = 0.4
    at_probe = [force(coef, probe) for coef in coefficients]
    mean_probe = sum(at_probe) / len(at_probe)
    f_max = max(force(coef, cap_max) for coef in coefficients)
    f_limit = math.ceil(f_max * 2) / 2
    panel_w, panel_h, gap = 240, 200, 18
    left, top = 90, 112
    width = left + 4 * panel_w + 3 * gap + 30
    height = top + 4 * (panel_h + gap) + 30
    samples = [cap_max * i / 60 for i in range(61)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#fcfcfb"/>',
        f'<text x="{left}" y="34" font-size="20" fill="#1a1a19">16-channel-sum model: force contribution per channel</text>',
        f'<text x="{left}" y="58" font-size="13" fill="#5f5e5a">x: Δcap (pF, 0–{cap_max:g}) · y: force contribution (N, 0–{f_limit:g}) · '
        f'blue: this channel · grey: the other 15 · panels placed by sensor position (labeling.md)</text>',
        f'<text x="{left}" y="80" font-size="13" fill="#5f5e5a">Value in each panel: force at Δcap = {probe:g} pF and its deviation '
        f'from the 16-channel mean ({mean_probe:.3f} N)</text>',
    ]
    for row in range(1, 5):          # labeling row 1..4 = x 21.75 .. 5.25 mm
        y_mm = (21.75, 16.25, 10.75, 5.25)[row - 1]
        py = top + (row - 1) * (panel_h + gap)
        parts.append(f'<text x="{left-12}" y="{py+panel_h/2:.1f}" font-size="12" text-anchor="end" fill="#5f5e5a">row {row}</text>')
        parts.append(f'<text x="{left-12}" y="{py+panel_h/2+16:.1f}" font-size="11" text-anchor="end" fill="#898781">x={y_mm:g}</text>')
        for col in range(1, 5):      # labeling col 1..4 = y 7.9 .. 24.4 mm
            index = CHANNELS.index(f"T1_r{4-col}c{row-1}_diff")
            px = left + (col - 1) * (panel_w + gap)
            if row == 1:
                parts.append(f'<text x="{px+panel_w/2:.1f}" y="{top-8}" font-size="12" text-anchor="middle" fill="#5f5e5a">'
                             f'col {col} (y={(7.9, 13.4, 18.9, 24.4)[col-1]:g})</text>')
            plot_x, plot_y, plot_w, plot_h = px + 30, py + 40, panel_w - 40, panel_h - 62

            def sx(v):
                return plot_x + plot_w * v / cap_max

            def sy(v):
                return plot_y + plot_h * (1 - v / f_limit)

            parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#e1e0d9"/>')
            parts.append(f'<text x="{px+8}" y="{py+17}" font-size="13" fill="#1a1a19">({row},{col}) · {CHANNELS[index][3:7]}</text>')
            deviation = 100 * (at_probe[index] - mean_probe) / mean_probe
            parts.append(f'<text x="{px+8}" y="{py+33}" font-size="12" fill="#5f5e5a">F({probe:g} pF) = {at_probe[index]:.3f} N '
                         f'({deviation:+.1f}%)</text>')
            for tick in range(0, int(f_limit) + 1):
                parts.append(f'<path d="M {plot_x} {sy(tick):.1f} H {plot_x+plot_w}" stroke="#e1e0d9" stroke-width="0.8"/>')
                parts.append(f'<text x="{plot_x-4}" y="{sy(tick)+3:.1f}" font-size="10" text-anchor="end" fill="#898781">{tick}</text>')
            for tick in (0, 0.1, 0.2, 0.3, 0.4):
                parts.append(f'<text x="{sx(tick):.1f}" y="{plot_y+plot_h+13}" font-size="10" text-anchor="middle" fill="#898781">{tick:g}</text>')
            parts.append(f'<path d="M {sx(probe):.1f} {plot_y} V {plot_y+plot_h}" stroke="#e1e0d9" stroke-dasharray="3 3"/>')
            for other, coef in enumerate(coefficients):
                if other == index:
                    continue
                points = " ".join(f"{sx(s):.1f},{sy(force(coef, s)):.1f}" for s in samples)
                parts.append(f'<polyline points="{points}" fill="none" stroke="#c9c8c1" stroke-width="1"/>')
            points = " ".join(f"{sx(s):.1f},{sy(force(coefficients[index], s)):.1f}" for s in samples)
            parts.append(f'<polyline points="{points}" fill="none" stroke="#2a78d6" stroke-width="2.2" stroke-linejoin="round"/>')
            parts.append(f'<circle cx="{sx(probe):.1f}" cy="{sy(at_probe[index]):.1f}" r="4" fill="#2a78d6" stroke="#fcfcfb" stroke-width="2"/>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def write_plot(path: Path, curves):
    """Small multiples: Instron force (x) vs 16-channel predicted force (y)."""
    cols, panel_w, panel_h, gap = 5, 250, 230, 22
    left, top = 40, 92
    rows = math.ceil(len(curves) / cols)
    width = left * 2 + cols * panel_w + (cols - 1) * gap
    height = top + rows * (panel_h + gap) + 40
    limits, steps = {}, {}
    for _, indenter, ms, ps, _, _ in curves:
        limits[indenter] = max(limits.get(indenter, 0), max(ms), max(ps))
    for indenter, value in limits.items():
        steps[indenter] = next(s for s in (1, 2, 5, 10, 20) if value / s <= 6)
        limits[indenter] = math.ceil(value / steps[indenter]) * steps[indenter]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#fcfcfb"/>',
        f'<text x="{left}" y="34" font-size="20" fill="#1a1a19">16-channel-sum model fitted on 261022, applied to 261029</text>',
        f'<text x="{left}" y="60" font-size="13" fill="#5f5e5a">x: Instron force (N) · y: sum of all 16 channels\' predicted force (N) · '
        f'dashed: ideal 1:1 · same scale within each indenter size · loading rows only</text>',
    ]
    for index, (log, indenter, measured, predicted, _, stats) in enumerate(curves):
        limit, step_n = limits[indenter], steps[indenter]
        row, col = divmod(index, cols)
        px = left + col * (panel_w + gap)
        py = top + row * (panel_h + gap)
        plot_x, plot_y, plot_w, plot_h = px + 34, py + 44, panel_w - 46, panel_h - 70

        def sx(v):
            return plot_x + plot_w * v / limit

        def sy(v):
            return plot_y + plot_h * (1 - v / limit)

        parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#e1e0d9"/>')
        parts.append(f'<text x="{px+8}" y="{py+18}" font-size="14" fill="#1a1a19">{log} · {indenter}</text>')
        parts.append(f'<text x="{px+8}" y="{py+35}" font-size="12" fill="#5f5e5a">peak {float(stats["peak_error_pct"]):+.1f}% · '
                     f'RMSE {float(stats["rmse_N"]):.3f} N</text>')
        for tick in range(0, int(limit) + 1, step_n):
            parts.append(f'<path d="M {sx(tick):.1f} {plot_y} V {plot_y+plot_h}" stroke="#e1e0d9" stroke-width="0.8"/>')
            parts.append(f'<path d="M {plot_x} {sy(tick):.1f} H {plot_x+plot_w}" stroke="#e1e0d9" stroke-width="0.8"/>')
            parts.append(f'<text x="{sx(tick):.1f}" y="{plot_y+plot_h+14}" font-size="10" text-anchor="middle" fill="#898781">{tick}</text>')
            parts.append(f'<text x="{plot_x-5}" y="{sy(tick)+3:.1f}" font-size="10" text-anchor="end" fill="#898781">{tick}</text>')
        parts.append(f'<path d="M {sx(0):.1f} {sy(0):.1f} L {sx(limit):.1f} {sy(limit):.1f}" '
                     f'stroke="#898781" stroke-width="1.2" stroke-dasharray="5 4"/>')
        step = max(1, len(measured) // 400)
        points = " ".join(f"{sx(m):.1f},{sy(min(max(p, 0), limit)):.1f}"
                          for m, p in list(zip(measured, predicted))[::step])
        parts.append(f'<polyline points="{points}" fill="none" stroke="#2a78d6" stroke-width="2" stroke-linejoin="round"/>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="261029 data directory")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_ROOT, help="261022 directory")
    parser.add_argument("--output", type=Path, default=None, help="output directory")
    args = parser.parse_args()
    root = args.root.resolve()
    evaluate(root, args.calibration.resolve(),
             args.output.resolve() if args.output else root / "sum16_model_eval")


if __name__ == "__main__":
    main()
