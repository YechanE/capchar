"""Synchronize 261029 tensile and tactile CSV files (Python standard library only).

Usage:
    python sync_instron_sensor.py
    python sync_instron_sensor.py --overrides offsets.csv

Optional offsets.csv columns: log,offset_seconds,channel
The offset means: sensor relative seconds = tensile Time + offset_seconds.
Leave channel blank to align on pressed_sum_diff, the sum of the taxels under
the indenter. Any single T1_*_diff channel may be given instead.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
from pathlib import Path
from statistics import median
import xml.sax.saxutils as xml


ROOT = Path(__file__).resolve().parent
CHANNELS = [f"T1_r{r}c{c}_{kind}" for kind in ("raw", "diff") for r in range(4) for c in range(4)]
DIFF_CHANNELS = [c for c in CHANNELS if c.endswith("_diff")]
SUM_CHANNEL = "pressed_sum_diff"
OUTPUT_CHANNELS = [*CHANNELS, SUM_CHANNEL]


def taxels(rows, cols):
    # labeling.md sensor index (row, col) -> logger channel, as confirmed on 261022.
    return [f"T1_r{4-col}c{row-1}_diff" for row in rows for col in cols]


# (log, Instron file number, indenter, center (x, y) mm from the press-order memo, pressed channels)
PAIRS = [
    ("4.1", 1, "2x2", (18.75, 10.4), taxels((1, 2), (1, 2))),
    ("4.2", 2, "2x2", (18.75, 15.9), taxels((1, 2), (2, 3))),
    ("4.3", 3, "2x2", (18.75, 21.4), taxels((1, 2), (3, 4))),
    ("4.4", 4, "2x2", (13.25, 21.4), taxels((2, 3), (3, 4))),
    ("4.5", 5, "2x2", (13.25, 15.9), taxels((2, 3), (2, 3))),
    ("4.6", 6, "2x2", (13.25, 10.4), taxels((2, 3), (1, 2))),
    ("4.7", 7, "2x2", (7.75, 10.4), taxels((3, 4), (1, 2))),
    ("4.8", 8, "2x2", (7.75, 15.9), taxels((3, 4), (2, 3))),
    ("4.9", 9, "2x2", (7.75, 21.4), taxels((3, 4), (3, 4))),
    ("9.1", 10, "3x3", (10.5, 18.65), taxels((2, 3, 4), (2, 3, 4))),
    ("9.2", 11, "3x3", (10.5, 13.15), taxels((2, 3, 4), (1, 2, 3))),
    ("9.3", 12, "3x3", (16.0, 13.15), taxels((1, 2, 3), (1, 2, 3))),
    ("9.4", 13, "3x3", (16.0, 18.65), taxels((1, 2, 3), (2, 3, 4))),
    ("16.1", 14, "4x4", (13.25, 15.9), taxels((1, 2, 3, 4), (1, 2, 3, 4))),
]


def add_pressed_sum(values: dict[str, list[float]], pressed: list[str]) -> None:
    values[SUM_CHANNEL] = [sum(column) if all(math.isfinite(v) for v in column) else math.nan
                           for column in zip(*(values[c] for c in pressed))]


def read_tensile(path: Path) -> list[tuple[float, float, float]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            try:
                rows.append((float(row["Time"]), float(row["Displacement"]), float(row["Force"])))
            except (ValueError, TypeError):
                # The second line contains units: (s),(mm),(N).
                continue
    if len(rows) < 10 or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Invalid tensile time series: {path}")
    return rows


def read_sensor(path: Path) -> tuple[list[float], dict[str, list[float]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        missing = set(CHANNELS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing sensor columns in {path}: {sorted(missing)}")
        times = []
        values = {c: [] for c in CHANNELS}
        for row in reader:
            try:
                t = float(row["t"])
            except (ValueError, TypeError):
                continue
            if times and t <= times[-1]:
                raise ValueError(f"Non-increasing sensor timestamps: {path}")
            times.append(t)
            for c in CHANNELS:
                try:
                    values[c].append(float(row[c]))
                except (ValueError, TypeError):
                    values[c].append(math.nan)
    if len(times) < 10:
        raise ValueError(f"Too few sensor samples: {path}")
    return times, values


def median_bins(times: list[float], values: list[float], width: float = 0.25) -> tuple[list[float], list[float]]:
    start = times[0]
    buckets: dict[int, list[float]] = {}
    for t, v in zip(times, values):
        if math.isfinite(v):
            buckets.setdefault(int((t - start) / width), []).append(v)
    centers = [start + (i + 0.5) * width for i in sorted(buckets)]
    signal = [median(buckets[i]) for i in sorted(buckets)]
    if len(signal) < 10:
        raise ValueError("Too few numeric sensor values")
    # Three-bin median suppresses isolated bus/read spikes.
    signal = [median(signal[max(0, i - 1):min(len(signal), i + 2)]) for i in range(len(signal))]
    return centers, signal


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[round((len(s) - 1) * q)]


def choose_channel(times: list[float], values: dict[str, list[float]], forced: str = ""):
    candidates = [forced] if forced else DIFF_CHANNELS
    best = None
    for channel in candidates:
        if channel not in DIFF_CHANNELS and channel != SUM_CHANNEL:
            raise ValueError(f"Unknown T1 diff channel: {channel}")
        bt, bv = median_bins(times, values[channel])
        base = median(bv[:max(6, int(len(bv) * 0.15))])
        up = quantile(bv, 0.95) - base
        down = base - quantile(bv, 0.05)
        sign = 1 if up >= down else -1
        strength = max(up, down)
        candidate = (strength, channel, bt, [(v - base) * sign for v in bv], sign)
        if best is None or candidate[0] > best[0]:
            best = candidate
    assert best is not None
    return best


def interpolate(times: list[float], values: list[float], t: float) -> float:
    if t < times[0] or t > times[-1]:
        return math.nan
    i = bisect.bisect_left(times, t)
    if i == 0:
        return values[0]
    if i == len(times):
        return values[-1]
    if times[i] == t:
        return values[i]
    v0, v1 = values[i - 1], values[i]
    if not (math.isfinite(v0) and math.isfinite(v1)):
        return math.nan
    fraction = (t - times[i - 1]) / (times[i] - times[i - 1])
    return v0 + fraction * (v1 - v0)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 20:
        return math.nan
    xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
    cross = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    xx = sum((x - xm) ** 2 for x in xs)
    yy = sum((y - ym) ** 2 for y in ys)
    return cross / math.sqrt(xx * yy) if xx and yy else math.nan


def alignment_correlation(test, sensor_times, bt, bv, offset):
    duration = test[-1][0] - test[0][0]
    sample_t = [test[0][0] + i * 0.5 for i in range(int(duration / 0.5) + 1)]
    t_times = [r[0] for r in test]
    force = [r[2] for r in test]
    baseline = median(force[:max(10, int(len(force) * 0.1))])
    pairs = []
    for t in sample_t:
        s = interpolate(bt, bv, sensor_times[0] + t + offset)
        if math.isfinite(s):
            pairs.append((max(0.0, interpolate(t_times, force, t) - baseline), s))
    if len(pairs) < len(sample_t) * 0.95:
        return math.nan
    return pearson([p[0] for p in pairs], [p[1] for p in pairs])


def release_time(times: list[float], raw: list[float], bt: list[float], bv: list[float],
                 strength: float, sign: int) -> float | None:
    peak = max(range(len(bv)), key=bv.__getitem__)
    if peak > len(bv) - 5:
        return None
    # Confirm a real unloading event in the median-filtered trace first.
    tail = median(bv[-min(8, len(bv) - peak - 1):])
    amplitude = bv[peak] - tail
    if amplitude < max(0.35 * strength, 3000):
        return None

    # Then locate its *onset* in the full-resolution, unsmoothed sensor trace.
    # The first sustained 5% fall marks the knee; use the preceding sample,
    # which is still near the maximum. A later 50% fall rejects stray spikes.
    signed = [sign * value if math.isfinite(value) else math.nan for value in raw]
    near_peak = [value for t, value in zip(times, signed)
                 if abs(t - bt[peak]) <= 0.25 and math.isfinite(value)]
    valid_tail = [value for t, value in zip(times, signed)
                  if t >= times[-1] - 2 and math.isfinite(value)]
    if not near_peak or not valid_tail:
        return None
    high = median(near_peak)
    low = median(valid_tail)
    drop = high - low
    if drop < max(0.35 * strength, 3000):
        return None
    knee_level = high - 0.05 * drop
    half_level = high - 0.5 * drop
    start = max(1, bisect.bisect_left(times, bt[peak] - 0.25))
    for i in range(start, len(times) - 2):
        if not all(math.isfinite(signed[j]) and signed[j] <= knee_level
                   for j in range(i, i + 3)):
            continue
        horizon = bisect.bisect_right(times, times[i] + 1.5)
        if any(math.isfinite(value) and value <= half_level
               for value in signed[i:horizon]):
            return times[i - 1]

    # Fall back to the last high quarter-second bin if raw samples are missing.
    for i in range(peak + 1, len(bv)):
        if bv[i - 1] - bv[i] >= 0.05 * amplitude:
            return bt[i - 1]
    return None


def fit_offset(test, sensor_times, bt, bv, release):
    duration = test[-1][0] - test[0][0]
    s_start = sensor_times[0]
    if release is not None:
        offset = release - s_start - test[-1][0]
        return offset, alignment_correlation(test, sensor_times, bt, bv, offset)
    lo = -3.0
    hi = sensor_times[-1] - sensor_times[0] - duration + 3.0
    lo = max(lo, -test[0][0])
    hi = min(hi, sensor_times[-1] - s_start - test[-1][0])
    if hi < lo:
        raise ValueError("No possible offset between the time ranges")
    best = (-math.inf, math.nan, math.nan)
    steps = max(1, math.ceil((hi - lo) / 0.05))
    for i in range(steps + 1):
        offset = lo + (hi - lo) * i / steps
        corr = alignment_correlation(test, sensor_times, bt, bv, offset)
        if not math.isfinite(corr):
            continue
        score = corr
        if score > best[0]:
            best = (score, offset, corr)
    if not math.isfinite(best[1]):
        raise ValueError("Unable to fit time offset")
    return best[1], best[2]


def read_overrides(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    known = {pair[0] for pair in PAIRS}
    for row in rows:
        name = row.get("log", "").strip()
        if name not in known or name in result:
            raise ValueError(f"Unknown or duplicate override log: {name}")
        result[name] = row
    return result


def write_aligned(path, test, times, values, offset):
    origin = times[0]
    test_times = [row[0] for row in test]
    displacements = [row[1] for row in test]
    forces = [row[2] for row in test]
    sensor_only = 0
    tensile_only = 0
    sensor_index = 0
    tensile_index = 0
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "displacement_mm", "force_N", "sensor_time_epoch",
                         "row_source", "sensor_relative_time_s", *OUTPUT_CHANNELS])
        # Merge both original time grids. Every sensor sample and every tensile
        # sample gets a row; the other instrument is interpolated only in range.
        while sensor_index < len(times) or tensile_index < len(test):
            next_sensor = times[sensor_index] if sensor_index < len(times) else math.inf
            next_tensile = (origin + test[tensile_index][0] + offset
                            if tensile_index < len(test) else math.inf)
            if next_sensor <= next_tensile:
                epoch = next_sensor
                aligned_t = epoch - origin - offset
                disp = interpolate(test_times, displacements, aligned_t)
                force = interpolate(test_times, forces, aligned_t)
                if not math.isfinite(force):
                    sensor_only += 1
                row = [f"{aligned_t:.4f}",
                       f"{disp:.6f}" if math.isfinite(disp) else "",
                       f"{force:.6f}" if math.isfinite(force) else "",
                       f"{epoch:.3f}", "sensor", f"{epoch-origin:.3f}"]
                row.extend(f"{values[channel][sensor_index]:g}"
                           if math.isfinite(values[channel][sensor_index]) else ""
                           for channel in OUTPUT_CHANNELS)
                sensor_index += 1
            else:
                t, disp, force = test[tensile_index]
                epoch = next_tensile
                row = [f"{t:.4f}", f"{disp:.6f}", f"{force:.6f}",
                       f"{epoch:.3f}", "tensile", f"{epoch-origin:.3f}"]
                for channel in OUTPUT_CHANNELS:
                    v = interpolate(times, values[channel], epoch)
                    row.append(f"{v:.3f}" if math.isfinite(v) else "")
                if epoch < times[0] or epoch > times[-1]:
                    tensile_only += 1
                tensile_index += 1
            writer.writerow(row)
    return sensor_only, tensile_only


def polyline(points, color, width=1.0):
    return (f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round"/>')


def write_plot(path, name, number, test, times, values, offset, release, channel, corr, indenter, pressed):
    """Show every original sensor sample over the full sensor recording."""
    width, height = 1360, 1170
    left, right = 72, 1288
    duration = times[-1] - times[0]
    start = test[0][0] + offset
    end = test[-1][0] + offset
    def x(t):
        return left + (right - left) * t / duration
    def scaled_y(value, low, high, top, chart_height):
        return top + chart_height * (1 - (value - low) / (high - low or 1))
    def points(ts, vs, low, high, top, chart_height):
        return " ".join(
            f"{x(t):.2f},{scaled_y(v, low, high, top, chart_height):.2f}"
            for t, v in zip(ts, vs) if math.isfinite(v)
        )
    def marker(t, top, chart_height, label=""):
        px = x(t)
        if not left <= px <= right:
            return ""
        line = (f'<path d="M {px:.2f} {top} V {top+chart_height}" '
                f'stroke="#777" stroke-width="1" stroke-dasharray="5 4"/>')
        if label:
            line += (f'<text x="{px+4:.2f}" y="{top+chart_height-8}" '
                     f'font-size="12" font-family="sans-serif">{label}</text>')
        return line
    main_top, main_height = 90, 295
    sensor_values = values[channel]
    finite_sensor = [v for v in sensor_values if math.isfinite(v)]
    smin, smax = min(finite_sensor), max(finite_sensor)
    force = [row[2] for row in test]
    fmin, fmax = min(force), max(force)
    sensor_t = [t - times[0] for t in times]
    force_t = [row[0] + offset for row in test]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="32" font-size="21" font-family="sans-serif">{xml.escape(name)} ↔ a1_{number} | {indenter} indenter | offset {offset:+.2f} s | r {corr:.3f}</text>',
             f'<text x="{left}" y="58" font-size="14" font-family="sans-serif">Full sensor record · every raw sample · no smoothing or downsampling in this SVG</text>',
             f'<rect x="{left}" y="{main_top}" width="{right-left}" height="{main_height}" fill="#fbfcff" stroke="#b9c3d0"/>',
             polyline(points(sensor_t, sensor_values, smin, smax, main_top, main_height), "#215caa", 1.1),
             polyline(points(force_t, force, fmin, fmax, main_top, main_height), "#d34e43", 1.4),
             marker(start, main_top, main_height, "test start"),
             marker(end, main_top, main_height,
                    "test end = release" if release is not None and abs(end - (release - times[0])) < 0.01 else "test end"),
             (marker(release - times[0], main_top, main_height, "release")
              if release is not None and abs(end - (release - times[0])) >= 0.01 else ""),
             f'<text x="{left+8}" y="{main_top+20}" fill="#215caa" font-size="13" font-family="sans-serif">{channel}: {smin:g} to {smax:g}</text>',
             f'<text x="{right-8}" y="{main_top+20}" fill="#d34e43" text-anchor="end" font-size="13" font-family="sans-serif">Force: {fmin:.3f} to {fmax:.3f} N</text>',
             f'<text x="{left}" y="433" font-size="16" font-family="sans-serif">All 16 T1 diff channels, original samples (each panel has its own full min–max scale; thick border = pressed taxel)</text>']
    mini_top, mini_width, mini_height, gap_x, gap_y = 463, 292, 137, 16, 30
    colors = ("#205eac", "#21856b", "#a25723", "#7d4ea1")
    for index, sensor_channel in enumerate(DIFF_CHANNELS):
        row, col = divmod(index, 4)
        px = left + col * (mini_width + gap_x)
        py = mini_top + row * (mini_height + gap_y)
        series = values[sensor_channel]
        finite = [v for v in series if math.isfinite(v)]
        if not finite:
            continue
        low, high = min(finite), max(finite)
        chart_top, chart_height = py + 30, mini_height - 39
        def mini_x(t):
            return px + 5 + (mini_width - 10) * t / duration
        miniature = " ".join(
            f"{mini_x(t):.2f},{scaled_y(v, low, high, chart_top, chart_height):.2f}"
            for t, v in zip(sensor_t, series) if math.isfinite(v)
        )
        parts.extend([
            (f'<rect x="{px}" y="{py}" width="{mini_width}" height="{mini_height}" fill="#fcfcfd" stroke="#333" stroke-width="2.5"/>'
             if sensor_channel in pressed else
             f'<rect x="{px}" y="{py}" width="{mini_width}" height="{mini_height}" fill="#fcfcfd" stroke="#c5cbd2"/>'),
            f'<text x="{px+6}" y="{py+18}" font-size="12" font-family="sans-serif">{sensor_channel}  [{low:g}, {high:g}]</text>',
            polyline(miniature, colors[row], 0.85),
        ])
    for i in range(6):
        tx = left + (right - left) * i / 5
        parts.append(f'<text x="{tx:.1f}" y="1142" text-anchor="middle" font-size="12" font-family="sans-serif">{duration*i/5:.1f}</text>')
    parts.append(f'<text x="{(left+right)/2}" y="1160" text-anchor="middle" font-size="13" font-family="sans-serif">Time since sensor log start (s)</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def process(root, out, checks, overrides):
    out.mkdir(parents=True, exist_ok=True)
    checks.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, number, indenter, center, pressed in PAIRS:
        test = read_tensile(root / "compress_machine_instron_data" / f"a1_{number}.csv")
        times, values = read_sensor(root / "sensor_data" / f"{name}.csv")
        add_pressed_sum(values, pressed)
        strongest = choose_channel(times, values)[1]
        override = overrides.get(name, {})
        strength, channel, bt, bv, sign = choose_channel(
            times, values, override.get("channel", "").strip() or SUM_CHANNEL)
        release = release_time(times, values[channel], bt, bv, strength, sign)
        offset, corr = fit_offset(test, times, bt, bv, release)
        manual = override.get("offset_seconds", "").strip()
        if manual:
            offset = float(manual)
            method = "manual"
            corr = alignment_correlation(test, times, bt, bv, offset)
        else:
            method = "auto"
        aligned_start = times[0] + test[0][0] + offset
        aligned_end = times[0] + test[-1][0] + offset
        release_delay = release - aligned_end if release is not None else math.nan
        peak_time = bt[max(range(len(bv)), key=bv.__getitem__)]
        peak_samples = [sign * value for t, value in zip(times, values[channel])
                        if abs(t - peak_time) <= 0.25 and math.isfinite(value)]
        tail_samples = [sign * value for t, value in zip(times, values[channel])
                        if t >= times[-1] - 2 and math.isfinite(value)]
        release_fraction = math.nan
        if release is not None and peak_samples and tail_samples:
            high, low = median(peak_samples), median(tail_samples)
            if high > low:
                release_value = sign * interpolate(times, values[channel], release)
                release_fraction = (release_value - low) / (high - low)
        status = ("review" if release is None or corr < 0.97
                  or abs(release_delay) > 0.05 or not math.isfinite(release_fraction)
                  or release_fraction < 0.90 else "ok")
        if aligned_start < times[0] or aligned_end > times[-1]:
            status = "review"
        sensor_only, tensile_only = write_aligned(out / f"{name}_aligned.csv", test, times, values, offset)
        write_plot(checks / f"{name}_check.svg", name, number, test, times, values, offset, release, channel, corr,
                   indenter, pressed)
        summary.append({
            "log": name, "tensile_file": f"a1_{number}.csv", "indenter": indenter,
            "center_x_mm": center[0], "center_y_mm": center[1],
            "pressed_channels": " ".join(pressed), "strongest_channel": strongest,
            "main_channel": channel,
            "signal_sign": sign, "offset_seconds": f"{offset:.3f}", "method": method,
            "correlation": f"{corr:.4f}", "sensor_record_seconds": f"{times[-1]-times[0]:.3f}",
            "tensile_record_seconds": f"{test[-1][0]-test[0][0]:.3f}",
            "sensor_start_epoch": f"{aligned_start:.3f}", "sensor_end_epoch": f"{aligned_end:.3f}",
            "release_delay_seconds": f"{release_delay:.3f}" if release is not None else "",
            "release_peak_fraction": f"{release_fraction:.3f}" if math.isfinite(release_fraction) else "",
            "sensor_samples": len(times), "tensile_samples": len(test),
            "sensor_only_samples": sensor_only, "tensile_only_samples": tensile_only,
            "status": status,
        })
        print(f"{name:6} a1_{number:<2} offset={offset:+6.2f}s  r={corr:.3f}  {status}")
    with (out / "alignment_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    template = root / "offsets_template.csv"
    if not template.exists():
        with template.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["log", "offset_seconds", "channel"])
            for pair in PAIRS:
                writer.writerow([pair[0], "", ""])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="261029 data directory")
    parser.add_argument("--output", type=Path, default=None, help="output directory")
    parser.add_argument("--checks", type=Path, default=None, help="check SVG directory")
    parser.add_argument("--overrides", type=Path, default=None, help="optional offset/channel overrides CSV")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "sync_output"
    checks = args.checks.resolve() if args.checks else root / "sync_checks"
    process(root, output, checks, read_overrides(args.overrides))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
