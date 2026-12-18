# ML results

## Practice: public Zenodo ESP32 dataset (2026-12-18)

Run with `venv/bin/python ml/practice_zenodo.py`. **These results are on a public dataset, not our room,
and use its classes, not ours.** They only show that the feature, training and evaluation code works.

Setup: 49 features per 4 s window (4 subcarrier groups x (7 stats + 4 frequency bands), plus 5 whole-window
features). Evaluation is 5-fold StratifiedGroupKFold over blocks of 10 consecutive windows (40 s), so
neighbouring windows never sit on both sides of the split. The dataset's own random split is not used.

| Dataset | Classes | Random Forest | SVM (RBF) | KNN |
|---|---|---|---|---|
| DA_LOS (activity, line of sight) | none / walking / walking+arm-waving | 0.916 | **0.967** | 0.883 |
| DA_NLOS (activity, through wall) | same | **0.729** | 0.727 | 0.630 |
| DP_LOS (presence, which of 5 rooms) | 6 | 0.946 | **0.982** | 0.918 |
| DP_NLOS (presence, through wall) | 6 | **0.987** | 0.982 | 0.977 |

Values are accuracy over all out-of-fold predictions; per-fold values, macro-F1 and per-class scores
are in the `*_report.json` files, with confusion matrices in the `*_confusion.png` files.

### How to read these numbers
- **Each class is one continuous recording.** Grouped blocks stop neighbouring windows leaking, but
  the model can still learn things that are specific to that one recording (the room's baseline
  signal level on that day). This is likely for the presence (DP) sets, where `g0_mean`, a baseline
  amplitude feature, is among the most important features. The true accuracy on a new day would
  probably be lower.
- Through-wall activity (DA_NLOS) is clearly harder (about 73%). Expect a similar gap for weak signals in our room.
- For our own data (Phase J), each activity will have **several separate sessions**, and whole
  sessions are held out. That is the number to report.
