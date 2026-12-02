# TIPA_Slip — data collection and slip labeling

RFT F/T sensor (slip label ground truth) + GW_Tactile 16 taxels (NN input). Both are collected at the same time and labeled afterwards.

```
pip install -r requirements.txt
python collect.py --list                              # check COM ports
python collect.py --ft COM5 --tac COM7 --tag rubber   # collect
python label.py data/261104_rubber                    # label (all trials in the session)
```

## Collection procedure (`collect.py`)
1. With nothing touching the sensor, press `b` (RFT bias)
2. Choose the trial type and start recording → **knock 5 times** → (pause 1–2 s) → experiment → (pause 1–2 s) → **knock 5 times** → `Space` to stop and save
   - `1` = **slip** trial: press and slide (by hand or with an indenter)
   - `2` = **stable** trial: press, then lift straight up without sliding
   - The mode is recorded in `log.csv`, and `label.py` reads it from there.
3. Repeat (trial numbers count up automatically; `d` cancels the current recording, `q` quits)

- Do the knocks within the first and last 10 s of the recording (`label.py --knock-win` changes this).
- The status line shows the measured Hz of each sensor. If RFT does not run at the intended rate, change `--ft-rate` (codes: see `--help`).
- The tactile board's bus (1/2) is detected automatically (the current board is on bus2). The tactile host must be the ESP32-C3 (streaming). The GUI (GW_Tactile_Monitor.exe) cannot use the same port at the same time.

## Sync
- Both sensors are read by two threads in one process, and every sample is stamped with the same PC clock.
- `label.py` first fits a line from the RFT sample count to its arrival time, removing the batched-transfer jitter of the FTDI USB link.
  Tactile frames arrive one by one over the ESP32 USB link, so their PC arrival time is used as is (measured jitter ~0.6 ms std, frame period 8.4 ms).
- **Knock** = a contact of `--knock-max` (0.25 s) or less within the first or last 10 s. Measured: knocks 82–170 ms, real contacts ≥ 372 ms.
- **Baseline (force at rest)** = the per-axis histogram mode. A median fails when pressing takes more than half the trial (stable_pen measured Fz −3.68 N).
- On each side with at least `--min-knocks` (3) knocks, only that knock interval (±0.5 s) is cross-correlated to correct the remaining delay. The result is printed and drawn at the bottom of the PNG.
  - Knocks at both ends → constant delay + drift corrected. One end only → constant offset. None → no correction (only the shared PC clock + jitter removal), with a warning.
  - Measured drift is ≤ 3 ms per minute, so **forgetting the end knocks leaves sync essentially intact** with the start knocks alone.
  - If r is low, it warns and does not apply that side's correction.
- Only the knocks themselves (±`--knock-pad` 0.2 s) are excluded from labels (-1). The gaps between knocks are idle.

## Labels (`label.py`)
| label | Meaning | Rule |
|---|---|---|
| 0 idle | Not touching | Not a contact interval |
| 1 stable | Pressed without sliding | A contact in a **stable trial** (the whole contact interval) |
| 2 slip | Slid | A contact in a **slip trial** (the whole contact interval) |
| -1 ignore | Exclude from training | The knocks themselves (±0.2 s) |

- Labels follow **the operator's intent (the trial mode)**. The rules below are used only for a check (warnings) and do not change labels.
- **Check warning**: whether "Ft peak + Ft/Fn ≥ `--mu`" holds is compared with the mode, and contacts where they differ are printed.
  - Ft/Fn: the 95th percentile within a contact, computed only where Fn ≥ 30% of that contact's maximum (excludes the release moment). Default `--mu 0.8`.
  - Measured (261104_synctest): slip 1.46–1.98 / stable 0.08–0.48 (including stable presses that held about 2 N of tangential force).
  - The ratio is printed above each contact in the plot.

- **Contact interval**: smooth F per axis (50 ms), then take |F − baseline|. A contact is where it exceeds `--contact` (default 0.6 N), extended forwards and backwards to half that value (= the whole peak).
  RFT noise at rest stays below 0.23 N after this smoothing (measured).
- **Slip peak**: a peak in Ft = √(Fx²+Fy²) with prominence ≥ `--prom` (default 0.5 N) and half-height width ≥ `--min-width` (default 0.05 s).
  - Measured on the 261104_synctest data: real slips were 1.0–2.8 N / 108–304 ms, noise spikes 0.3–0.45 N / 11–37 ms.
- If a contact does not look like its trial mode (e.g. a slip in a stable trial), a warning is printed but the label stays as the mode. If it was not intended, drop that trial.
- Output `trial_NNN_labeled.csv`: `t, r1c1..r4c4, Fx..Tz, Ft, Fn, label`. Rows are on the tactile timestamps, and FT is interpolated onto them.
- Always check by eye in `trial_NNN_labeled.png` (red = slip, blue = stable, gray = knock, white = idle; numbers = Ft/Fn).
- For an older session without a mode column (261104_synctest), trials without a mode are treated as slip. `--mode slip|stable` forces a mode.

## Things to check
- **Tactile 4×4 layout**: `CHIP_BLOCK`/`CH_POS` at the top of `label.py` match the ref GUI (marked "fix after checking PCB"). Raw files keep the chip/channel names (`b1_34_ch1`…), so after fixing the layout you only need to re-run `label.py`.

## NN classification (`train_nn.py`)
idle / stable / slip from the 16 taxels only (F/T is not an input). Small 1D CNN (3 dilated conv layers, ~37k params), 0.5 s window, label = last sample.

```
python train_nn.py                        # trial split (test = last trial of each object/mode), CNN
python train_nn.py --split object         # leave-one-object-out (finger / pen / papercup)
python train_nn.py --model gru|logreg     # comparison models
```
- Per-trial idle median is subtracted (Δ), then divided by the train-set channel std; first difference is added (32 ch).
- Each window is amplitude-normalized by default (`--no-amp-norm` turns it off): stable presses are 2–5× larger than slips, and without this the model leans on press force.
- Press augmentation is on by default (`--no-press-aug` turns it off): during training the low-frequency press component of each window is scaled by 0.15–1.5× while the noise is kept. Without it the model called light stable presses slip, because slip trials were pressed more lightly.
- Deploy: `python train_nn.py --split all --seed N` for N = 0..4, then copy each `results/cnn_ampnorm_press_all/model.pt` to `../Slip_detection_realtime/model/model_sN.pt` (5-model ensemble).
- Never split windows randomly: every trial holds only one contact class, so windows from the same trial leak.
- Output in `results/<model>_<split>/`: per-test-trial PNG (signal, true label, class probabilities), `model.pt`, and a summary JSON.
