# 2026-10-22 Instron and tactile sensor data

This directory contains 16 paired loading trials. Each trial has an Instron force/displacement file and a tactile sensor file. The files named `a1_1.csv` and `1.1.csv` are the later repeat measurement that was originally named `a1_17.csv` and `1.1(1).csv`. The earlier pair was removed.

## Directory layout

| Path | Contents |
| --- | --- |
| `compress_machine_instron_data/` | Original Instron CSV files, `a1_1.csv` through `a1_16.csv` |
| `sensor_data/` | Original tactile CSV files, `1.1.csv` through `4.4.csv`, plus `slip1.csv` and `slip2.csv` |
| `sync_output/` | The 16 synchronized `<trial>_aligned.csv` files and `alignment_summary.csv` |
| `sync_checks/` | One `<trial>_check.svg` synchronization inspection plot per trial |
| `calibration_output/` | `calibration_coefficients.csv` and `calibration_baselines.csv` |
| `cap_force_16.svg` | Combined cap-change versus force plot for all 16 trials |
| `offsets_template.csv` | Template for optional manual synchronization overrides |
| `sync_instron_sensor.py` | Synchronizes the two instruments |
| `fit_cap_force.py` | Fits a cubic cap-to-force relation for each sensor channel |
| `plot_cap_force.py` | Recreates `cap_force_16.svg` |

## Trial matching

The Instron files follow the acquisition order. Their matching sensor files follow a serpentine order:

| Instron files | Sensor files, in order |
| --- | --- |
| `a1_1.csv`–`a1_4.csv` | `1.1.csv`, `1.2.csv`, `1.3.csv`, `1.4.csv` |
| `a1_5.csv`–`a1_8.csv` | `2.4.csv`, `2.3.csv`, `2.2.csv`, `2.1.csv` |
| `a1_9.csv`–`a1_12.csv` | `3.1.csv`, `3.2.csv`, `3.3.csv`, `3.4.csv` |
| `a1_13.csv`–`a1_16.csv` | `4.4.csv`, `4.3.csv`, `4.2.csv`, `4.1.csv` |

The two `slip` files are not included in this synchronization workflow.

## Recreate the outputs

Run these commands from the `261022` directory:

```powershell
python sync_instron_sensor.py
python fit_cap_force.py
python plot_cap_force.py
```

The first two scripts use only the Python standard library. The plot script also uses only the standard library and writes a vector SVG file in this directory.

`offsets_template.csv` lists all 16 trial names with blank `offset_seconds` and `channel` fields. It is only a starting form for manual corrections; ordinary runs use automatic estimates and do not need it. To override a time offset or selected sensor channel, copy it to `offsets.csv`, fill in the relevant rows, and run:

```powershell
python sync_instron_sensor.py --overrides offsets.csv
```

The offset is added to Instron `Time` to locate the matching sensor time relative to the sensor file's start. For example, `+1.5` matches Instron `Time=20 s` to sensor-relative time `21.5 s`.

## Output interpretation

Each synchronized CSV contains both original sensor rows and original Instron rows in time order. `row_source` identifies their origin; values from the other instrument are interpolated only over the overlapping time range. `time_s` uses the aligned Instron time axis. Sensor-only data before or after the Instron recording can therefore have empty `force_N` and `displacement_mm` cells. The summary reports offsets, selected `main_channel`, correlation, sample counts, and status.

The synchronizer selects the strongest of the 16 `T1_*_diff` channels after short-window median filtering. It confirms the release event in that filtered trace, then uses the original sensor samples to locate the first sustained 5% fall from the peak. The final Instron sample is aligned to the last high sensor sample immediately before that fall. `release_peak_fraction` in the summary shows how close this sample is to the peak after subtracting the post-release baseline; values near 1 indicate alignment near the peak. It reports `status=review` if the alignment fails its checks. Review the matching plot in `sync_checks/` when investigating a trial. A high correlation alone does not independently prove precise alignment because both force and capacitance generally rise during loading.

The combined plot uses each trial's selected `main_channel`, paired only with original Instron force rows. Its horizontal axis is capacitance change in pF: the selected `diff` count minus the median of the first 10% of paired rows, multiplied by `2.1 / 2^20` pF/count. The light points show sampled observations; each solid colored line shows the median capacitance within 0.025 N force bins. Dashed lines show the cubic calibration for the same channel. Faded dashed segments extend beyond that trial's measured cap range to show extrapolated behavior. All 16 trials have distinct colors and their training-sample RMSE appears in the legend.

Calibration uses the same baseline and conversion. For each sensor channel it fits

```text
force_N = a * delta_cap_pF^3 + b * delta_cap_pF^2 + c * delta_cap_pF
```

`calibration_coefficients.csv` contains the coefficients, training-sample RMSE, and sample counts. `calibration_baselines.csv` records each trial's baseline. The reported RMSE measures error on the fitting data; it is not independent validation error.
