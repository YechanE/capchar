# 2026-10-29 Instron and tactile sensor data (multi-taxel indenters)

This directory contains 14 paired loading trials. In 261022 one taxel was pressed at a time. This time, 2×2, 3×3 and 4×4 indenters pressed 4, 9 and 16 taxels at once. The number before the dot in a log name is the number of pressed taxels, and the number after it is the press order. The press order and indenter center coordinates come from `KakaoTalk_20261028_103516291.jpg`.

## Directory layout

| Path | Contents |
| --- | --- |
| `compress_machine_instron_data/` | Original Instron CSV files `a1_1.csv`–`a1_14.csv` (originally `a1.is_comp_Exports/`) and the Instron project files `a1.is_comp`, `a1.id_comp` |
| `sensor_data/` | Original tactile CSV files `4.1`–`4.9`, `9.1`–`9.4`, `16.1` (originally `Log/`) |
| `sync_output/` | 14 `<trial>_aligned.csv` files and `alignment_summary.csv` |
| `sync_checks/` | One `<trial>_check.svg` per trial (pressed taxels have thick borders) |
| `offsets_template.csv` | Template for optional manual synchronization overrides |
| `sync_instron_sensor.py` | Synchronizes the two instruments |
| `fit_sum16_model.py` | Fits the 16-channel-sum model on 261022 and validates it on these trials (`sum16_model_eval/`) |

## Trial matching and pressed taxels

The Instron and sensor files are paired in acquisition order. Sensor indices `(row, col)` follow `../labeling.md`. Center coordinates are the values from the memo and sit about 0.25 mm from the midpoint of the taxel grid in both x and y.

| Instron | Log | Indenter | Center (x, y) mm | Pressed sensor indices (row × col) |
| --- | --- | --- | --- | --- |
| `a1_1` | `4.1` | 2×2 | (18.75, 10.4) | rows 1–2 × cols 1–2 |
| `a1_2` | `4.2` | 2×2 | (18.75, 15.9) | rows 1–2 × cols 2–3 |
| `a1_3` | `4.3` | 2×2 | (18.75, 21.4) | rows 1–2 × cols 3–4 |
| `a1_4` | `4.4` | 2×2 | (13.25, 21.4) | rows 2–3 × cols 3–4 |
| `a1_5` | `4.5` | 2×2 | (13.25, 15.9) | rows 2–3 × cols 2–3 |
| `a1_6` | `4.6` | 2×2 | (13.25, 10.4) | rows 2–3 × cols 1–2 |
| `a1_7` | `4.7` | 2×2 | (7.75, 10.4) | rows 3–4 × cols 1–2 |
| `a1_8` | `4.8` | 2×2 | (7.75, 15.9) | rows 3–4 × cols 2–3 |
| `a1_9` | `4.9` | 2×2 | (7.75, 21.4) | rows 3–4 × cols 3–4 |
| `a1_10` | `9.1` | 3×3 | (10.5, 18.65) | rows 2–4 × cols 2–4 |
| `a1_11` | `9.2` | 3×3 | (10.5, 13.15) | rows 2–4 × cols 1–3 |
| `a1_12` | `9.3` | 3×3 | (16, 13.15) | rows 1–3 × cols 1–3 |
| `a1_13` | `9.4` | 3×3 | (16, 18.65) | rows 1–3 × cols 2–4 |
| `a1_14` | `16.1` | 4×4 | (13.25, 15.9) | all |

Sensor index `(row, col)` corresponds to logger channel `T1_r{4-col}c{row-1}_diff`. This is the relationship found in the 261022 single-taxel results. In every 261029 log, the channels that responded match the pressed set exactly. The weakest pressed channel peaked at 136,384 counts or more, and every unpressed channel stayed at 34,296 or less.

## Recreate the outputs

```powershell
python sync_instron_sensor.py
python fit_sum16_model.py
```

Overrides work the same way as in 261022: copy `offsets_template.csv` to `offsets.csv`, fill it in, and run `python sync_instron_sensor.py --overrides offsets.csv`.

## Differences from 261022

- The reference signal for alignment is `pressed_sum_diff`, the sum of the pressed taxels' `diff` values, instead of the single strongest channel. A sample where any pressed channel is missing is left blank in the sum.
- Each aligned CSV has the original 32 channels plus a final `pressed_sum_diff` column.
- `alignment_summary.csv` adds `indenter`, `center_x_mm`, `center_y_mm`, `pressed_channels`, and `strongest_channel` (the strongest single channel, for reference).
- The release detection, the `status` criteria, and the time-axis definitions are unchanged from 261022.

## 16-channel-sum model (adopted)

`fit_sum16_model.py` refits the 261022 calibration so that the force of all 16 channels adds up to the Instron force:

```text
force_N = Σⱼ (aⱼ·Δcapⱼ³ + bⱼ·Δcapⱼ² + cⱼ·Δcapⱼ)    (j = all 16 channels)
```

- **Fit:** all 16 cubics (48 coefficients) are fitted jointly on the 16 single-taxel presses of 261022. Every 2nd tensile row is used (26,348 rows). Baseline and pF conversion are the same as in 261022. Training RMSE is 0.016 N.
- **Rows used:** only loading rows (original Instron rows). The last 0.2 s of each trial is excluded: synchronization aligns the last Instron sample to the sensor's release knee, so in the final 2–3 samples the sensor is already falling. "Peak" therefore means the last sample kept, about 99% of the target load.
- **Validation:** the model is applied unchanged to all 14 trials of 261029. No 261029 data and no knowledge of which taxels were pressed are used, so every trial here is independent validation.

| Indenter | Peak force | Peak error (mean, range) | Pooled RMSE | Pooled bias |
| --- | --- | --- | --- | --- |
| 2×2 | 8 N | −1.1% (−3.1 to +1.8%) | 0.109 N | −0.070 N |
| 3×3 | 18 N | +0.2% (−2.0 to +1.9%) | 0.254 N | −0.159 N |
| 4×4 | 32 N | +1.1% | 0.337 N | −0.198 N |

R² is 0.996 or higher in every trial.

- **Why it works:** the joint fit treats the signal a neighbor shows during a single-taxel press as load that neighbor actually carries. At the same Δcap, each refitted cubic gives about 10–40% less force than the original single-channel cubic. Corner taxels, which have fewer neighbors, change least. The original model overestimated multi-taxel force because it credited the whole force to the pressed taxel and ignored the neighbors' signal.
- All 16 refitted cubics are monotonically increasing over −0.05 to 0.5 pF.
- Limits: there is only one 4×4 trial. All trials were loaded under force control to 2 N per taxel. Other loads, other indenter shapes, and partial contact (indenter edges sitting between taxels) are untested.

Results are written to `sum16_model_eval/`:

| File | Contents |
| --- | --- |
| `sum16_coefficients.csv` | The 48 refitted coefficients (a, b, c for each channel) |
| `sum16_trials.csv` | Per trial: peak error, RMSE, bias, maximum absolute error, R² |
| `sum16_by_indenter.csv` | Pooled RMSE, bias and peak error range by indenter size |
| `sum16_parameters.csv` | Number of training rows, stride, training RMSE |
| `sum16_pred_vs_meas.svg` | Measured vs predicted force for each trial, against the 1:1 line |
| `sum16_coefficient_curves.svg` | Each channel's force-contribution curve on the physical taxel grid, with the other 15 in grey |

### Alternatives tried and not adopted

**Original 261022 single-taxel cubics.** Applying `../261022/calibration_output/calibration_coefficients.csv` to the pressed taxels and summing them overestimated force in every trial, with mean peak errors of +26% (2×2), +35% (3×3) and +39% (4×4). Each taxel carried about 2 N, inside the 0–2.5 N calibration range, so extrapolation was not the cause. Those cubics credit the whole single-press force to the pressed taxel and ignore the neighbors' signal.

**Crosstalk correction.** A crosstalk correction was also tried. The ratio at which each pressed taxel leaks into other channels was measured in the 261022 single-taxel presses: about 13.5% to an edge neighbor and 1.8% to a diagonal neighbor. This leakage was then removed from multi-taxel signals with a crosstalk matrix K scaled by a factor γ (γ = 0: no removal, γ = 1: all measured leakage removed). Findings:

- With the original 261022 cubics, removing all measured leakage (γ = 1) overcorrected by −9 to −15%. A γ fitted on the 261029 2×2 trials (about 0.66–0.70) matched well, but it needed 261029 data to set γ, and its error grew with indenter size when all 16 channels were summed.
- When the cubics were refitted on 261022 for a 16-channel sum at each γ, the 261029 error was lowest at γ = 0, that is, with no correction. The 261022 training error barely changed with γ, so single-taxel data alone cannot determine γ.
- The crosstalk correction was therefore unnecessary, and the model above with no correction was adopted.

## Synchronization results

All 14 trials have `status=ok`, correlation 0.997–0.998, and `release_peak_fraction` 0.951–0.994. Each log contains a single press. Trials 9.1 and 16.1 have larger offsets (+15.3 s and +22.1 s) because the sensor was idle longer before the Instron started. That waiting time is visible in the check SVGs.
