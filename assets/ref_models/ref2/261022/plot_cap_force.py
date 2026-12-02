"""Save a vector cap-force plot for the 16 synchronized trials.

Usage: python plot_cap_force.py
Output: cap_force_16.svg in this directory.
"""

from __future__ import annotations

import colorsys
import csv
import html
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sync_output"
FITS = ROOT / "calibration_output" / "calibration_coefficients.csv"
OUTPUT = ROOT / "cap_force_16.svg"
CAP_PER_COUNT = 2.1 / 2**20  # Same conversion as fit_cap_force.py.
WIDTH, HEIGHT = 1600, 1050
LEFT, TOP, RIGHT, BOTTOM = 130, 80, 1220, 930


def xy(cap: float, force: float, bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, xmax, ymin, ymax = bounds
    return (LEFT + (cap-xmin)/(xmax-xmin)*(RIGHT-LEFT),
            BOTTOM - (force-ymin)/(ymax-ymin)*(BOTTOM-TOP))


def cubic(cap: float, coefficients: tuple[float, float, float]) -> float:
    a, b, c = coefficients
    return a*cap**3 + b*cap**2 + c*cap


def fitted_path(start: float, end: float, coefficients, bounds) -> str:
    points = [xy(start + (end-start)*i/180, cubic(start + (end-start)*i/180, coefficients), bounds)
              for i in range(181)]
    return " ".join(("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}"
                    for i, (x, y) in enumerate(points))


def samples_for(log: str, channel: str) -> list[tuple[float, float]]:
    rows = []
    with (SOURCE / f"{log}_aligned.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["row_source"] != "tensile":
                continue  # Measured force; merged sensor rows would duplicate it.
            try:
                rows.append((float(row[channel]), float(row["force_N"])))
            except (TypeError, ValueError):
                continue
    if len(rows) < 20:
        raise ValueError(f"Too few paired samples in {log}")
    baseline = median(cap for cap, _ in rows[:max(20, round(.1*len(rows)))])
    return [((cap-baseline)*CAP_PER_COUNT, force) for cap, force in rows]


def median_trend(samples: list[tuple[float, float]]):
    bins: dict[int, list[float]] = {}
    for cap, force in samples:
        if 0 <= force <= 2.55:
            bins.setdefault(round(force/.025), []).append(cap)
    return [(median(bins[i]), i*.025) for i in sorted(bins) if len(bins[i]) >= 3]


def main() -> None:
    with (SOURCE / "alignment_summary.csv").open(newline="", encoding="utf-8-sig") as handle:
        trials = list(csv.DictReader(handle))
    if len(trials) != 16 or {r["log"] for r in trials} != {
        f"{a}.{b}" for a in range(1, 5) for b in range(1, 5)
    }:
        raise ValueError("Expected one synchronized trial for each of the 16 positions")
    with FITS.open(newline="", encoding="utf-8-sig") as handle:
        fitted = {row["channel"]: row for row in csv.DictReader(handle)}
    if {trial["main_channel"] for trial in trials} != set(fitted):
        raise ValueError("Fitted coefficients do not match the 16 selected sensor channels")
    data = []
    for trial in trials:
        samples = samples_for(trial["log"], trial["main_channel"])
        row = fitted[trial["main_channel"]]
        coefficients = tuple(float(row[key]) for key in ("a_N_per_pF3", "b_N_per_pF2", "c_N_per_pF"))
        data.append((trial, samples, coefficients, float(row["rmse_N"])))

    observed_min = min(cap for _, samples, _, _ in data for cap, _ in samples)
    observed_max = max(cap for _, samples, _, _ in data for cap, _ in samples)
    observed_span = observed_max - observed_min
    # Show the cubic beyond measured cap values, especially past the maximum.
    xmin = math.floor((observed_min - max(.04, .15*observed_span))/.05)*.05
    xmax = math.ceil((observed_max + max(.15, .35*observed_span))/.05)*.05
    fitted_forces = [cubic(xmin + (xmax-xmin)*i/300, coefficients)
                     for _, _, coefficients, _ in data for i in range(301)]
    ymin = math.floor(min(-.05, min(fitted_forces))/.25)*.25
    ymax = math.ceil(max(2.55, max(fitted_forces))/.5)*.5
    bounds = (xmin, xmax, ymin, ymax)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
             f'role="img" aria-label="Capacitance change versus force for 16 trials">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#1e2630} '
             '.tick{font-size:17px;fill:#505a64}.label{font-size:21px} '
             '.legend{font-size:17px}</style>',
             f'<text x="{LEFT}" y="43" font-size="27" font-weight="bold">Cap change vs force · 16 trials</text>',
             f'<text x="{LEFT}" y="69" font-size="16">Solid: measured median · dashed: cubic fit · faded dashed: beyond measured cap range</text>']
    for i in range(math.ceil(xmin/.1), math.floor(xmax/.1)+1):
        tick = i*.1
        x, _ = xy(tick, 0, bounds)
        parts.append(f'<path d="M{x:.1f} {TOP}V{BOTTOM}" stroke="#e2e7eb"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="954" text-anchor="middle">{tick:.1f}</text>')
    for i in range(math.ceil(ymin/.5), math.floor(ymax/.5)+1):
        tick = i*.5
        _, y = xy(0, tick, bounds)
        parts.append(f'<path d="M{LEFT} {y:.1f}H{RIGHT}" stroke="#e2e7eb"/>')
        parts.append(f'<text class="tick" x="113" y="{y+6:.1f}" text-anchor="end">{tick:.1f}</text>')
    parts.extend([f'<rect x="{LEFT}" y="{TOP}" width="{RIGHT-LEFT}" height="{BOTTOM-TOP}" '
                  'fill="none" stroke="#9aa4ae"/>',
                  f'<text class="label" x="{(LEFT+RIGHT)/2}" y="1008" '
                  'text-anchor="middle">Capacitance change (pF)</text>',
                  f'<text class="label" transform="translate(55 {(TOP+BOTTOM)/2}) rotate(-90)" '
                  'text-anchor="middle">Force (N)</text>',
                  '<text x="1248" y="106" font-size="18" font-weight="bold">Trial · selected sensor</text>',
                  f'<svg x="{LEFT}" y="{TOP}" width="{RIGHT-LEFT}" height="{BOTTOM-TOP}" '
                  f'viewBox="{LEFT} {TOP} {RIGHT-LEFT} {BOTTOM-TOP}" overflow="hidden">'])

    legend = []
    for index, (trial, samples, coefficients, rmse) in enumerate(data):
        hue = ((index*7) % 16)/16
        rgb = tuple(round(255*c) for c in colorsys.hsv_to_rgb(hue, .78, .78))
        color = "#%02x%02x%02x" % rgb
        for cap, force in samples[::3]:
            if xmin <= cap <= xmax and ymin <= force <= ymax:
                x, y = xy(cap, force, bounds)
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.2" fill="{color}" opacity=".23"/>')
        points = [xy(cap, force, bounds) for cap, force in median_trend(samples)]
        if len(points) >= 2:
            path = " ".join(("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}"
                            for i, (x, y) in enumerate(points))
            parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        fit_min = min(cap for cap, _ in samples)
        fit_max = max(cap for cap, _ in samples)
        for start, end, opacity in ((xmin, fit_min, .48), (fit_min, fit_max, .95),
                                    (fit_max, xmax, .48)):
            if end > start:
                parts.append(f'<path d="{fitted_path(start, end, coefficients, bounds)}" '
                             f'fill="none" stroke="{color}" stroke-width="2.1" '
                             f'stroke-dasharray="8 5" opacity="{opacity}"/>')
        sensor = trial["main_channel"].replace("T1_", "").replace("_diff", "")
        legend_y = 127 + index*47
        legend.append(f'<path d="M1248 {legend_y}H1265" stroke="{color}" stroke-width="3"/>')
        legend.append(f'<path d="M1269 {legend_y}H1286" stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>')
        legend.append(f'<text class="legend" x="1300" y="{legend_y+6}">'
                      f'{html.escape(trial["log"])}  {html.escape(sensor)}  RMSE {rmse:.3f} N</text>')
    parts.append("</svg>")
    parts.extend(legend)
    parts.append("</svg>")
    OUTPUT.write_text("\n".join(parts), encoding="utf-8")
    print(OUTPUT)
    print(f"Measured cap range: {observed_min:.4f} to {observed_max:.4f} pF")
    print(f"Displayed fit range: {xmin:.4f} to {xmax:.4f} pF")


if __name__ == "__main__":
    main()
