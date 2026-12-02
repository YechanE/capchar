"""Fit one cap-to-force cubic per T1 sensor channel, using sync_output.

The fit has exactly three coefficients per channel:
    force_N = a * delta_cap_pF**3 + b * delta_cap_pF**2 + c * delta_cap_pF

delta_cap_pF is the channel's T1_*_diff value minus its unloaded baseline,
converted with the same 2.1 / 2**20 pF/count factor used in plot_cap.py.
No third-party packages or virtual environment are required.

Usage:
    python fit_cap_force.py
    python fit_cap_force.py --input sync_output --output calibration_output/calibration_coefficients.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CAP_PER_COUNT = 2.1 / 2**20  # pF/count; same assumption as plot_cap.py
CHANNELS = [f"T1_r{row}c{col}_diff" for row in range(4) for col in range(4)]


def solve_3x3(matrix: list[list[float]], vector: list[float]) -> tuple[float, float, float]:
    """Solve a small least-squares normal equation with partial pivoting."""
    augmented = [matrix[i][:] + [vector[i]] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Cubic fit is singular; check the cap range")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        for row in range(column + 1, 3):
            factor = augmented[row][column] / augmented[column][column]
            for index in range(column, 4):
                augmented[row][index] -= factor * augmented[column][index]
    solution = [0.0, 0.0, 0.0]
    for row in range(2, -1, -1):
        solution[row] = (augmented[row][3] - sum(
            augmented[row][index] * solution[index] for index in range(row + 1, 3)
        )) / augmented[row][row]
    return tuple(solution)


def fit_cubic(samples: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    if len(samples) < 20:
        raise ValueError("At least 20 cap/force samples are required")
    scale = max(abs(cap) for cap, _ in samples)
    if scale == 0:
        raise ValueError("Cap change is zero for every sample")
    # Scale the predictor before forming powers, then convert back to pF units.
    columns = [[(cap / scale) ** power for cap, _ in samples] for power in (3, 2, 1)]
    matrix = [[math.fsum(x * y for x, y in zip(columns[i], columns[j]))
               for j in range(3)] for i in range(3)]
    target = [math.fsum(x * force for x, (_, force) in zip(columns[i], samples))
              for i in range(3)]
    a_scaled, b_scaled, c_scaled = solve_3x3(matrix, target)
    a = a_scaled / scale**3
    b = b_scaled / scale**2
    c = c_scaled / scale
    rmse = math.sqrt(math.fsum((a * cap**3 + b * cap**2 + c * cap - force) ** 2
                              for cap, force in samples) / len(samples))
    return a, b, c, rmse


def load_summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty alignment summary: {path}")
    channels = {row["main_channel"] for row in rows}
    if channels != set(CHANNELS):
        raise ValueError("Alignment summary must contain all 16 T1 diff channels")
    return rows


def load_trial(path: Path, channel: str) -> tuple[list[tuple[float, float]], float, int]:
    # Use only original tensile rows: force is measured rather than interpolated,
    # and merged sensor rows do not give the same observation extra weight.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"row_source", "force_N", channel}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path}")
        records = []
        for row in reader:
            if row["row_source"] != "tensile":
                continue
            try:
                cap_counts = float(row[channel])
                force = float(row["force_N"])
            except (ValueError, TypeError):
                continue
            if math.isfinite(cap_counts) and math.isfinite(force):
                records.append((cap_counts, force))
    if len(records) < 20:
        raise ValueError(f"Too few valid tensile rows in {path}")
    # The first 10% of this loading trial is before contact in these 261022 data.
    baseline_count = max(20, round(len(records) * 0.1))
    baseline_counts = median(cap for cap, _ in records[:baseline_count])
    samples = [((cap - baseline_counts) * CAP_PER_COUNT, force)
               for cap, force in records]
    return samples, baseline_counts, baseline_count


def calibrate(input_dir: Path, output: Path) -> list[dict[str, str]]:
    trials = load_summary(input_dir / "alignment_summary.csv")
    channel_samples: dict[str, list[tuple[float, float]]] = {channel: [] for channel in CHANNELS}
    channel_logs: dict[str, list[str]] = {channel: [] for channel in CHANNELS}
    baselines = []
    for trial in trials:
        log = trial["log"]
        channel = trial["main_channel"]
        samples, baseline, baseline_count = load_trial(input_dir / f"{log}_aligned.csv", channel)
        channel_samples[channel].extend(samples)
        channel_logs[channel].append(log)
        baselines.append({
            "log": log, "channel": channel, "baseline_diff_counts": f"{baseline:.10g}",
            "baseline_diff_pF": f"{baseline * CAP_PER_COUNT:.10g}",
            "baseline_samples": baseline_count, "fit_samples": len(samples),
        })
    results = []
    for channel in CHANNELS:
        a, b, c, rmse = fit_cubic(channel_samples[channel])
        result = {
            "channel": channel,
            "a_N_per_pF3": f"{a:.12g}",
            "b_N_per_pF2": f"{b:.12g}",
            "c_N_per_pF": f"{c:.12g}",
            "rmse_N": f"{rmse:.6f}",
            "n_samples": len(channel_samples[channel]),
            "logs": ";".join(channel_logs[channel]),
        }
        results.append(result)
        print(f"{channel:16} RMSE={rmse:.4f} N  n={len(channel_samples[channel])}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    baseline_output = output.with_name("calibration_baselines.csv")
    with baseline_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(baselines[0]))
        writer.writeheader()
        writer.writerows(baselines)
    print(f"Saved coefficients: {output}")
    print(f"Saved trial baselines: {baseline_output}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "sync_output")
    parser.add_argument("--output", type=Path, default=ROOT / "calibration_output" / "calibration_coefficients.csv")
    args = parser.parse_args()
    calibrate(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
