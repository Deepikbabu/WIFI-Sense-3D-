#!/usr/bin/env python3
"""PRACTICE run of the ML pipeline on the public Zenodo ESP32 dataset.

This proves the feature + training + evaluation code works end to end.
These numbers describe the PUBLIC dataset, not our room or our activity classes.

Dataset (Strohmayer & Kampel 2023, https://zenodo.org/records/8021099, non-commercial use):
each PNG is 52 subcarriers x 400 packets (4 s at 100 Hz) of normalised CSI amplitude.
Image numbers follow recording time and each class is one continuous recording, so we split
into blocks of consecutive images (BLOCK images = BLOCK*4 s) and keep each block entirely
in train or test. The dataset's own random 8:1:1 split is NOT used (it lets neighbouring,
nearly identical windows land in both train and test).

Limitation: one recording per class, so this cannot test generalisation to a NEW session.
"""
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))
import features  # noqa: E402
from train_eval import evaluate_and_save, print_summary  # noqa: E402

DATA = ROOT / "data/public/zenodo_esp32"
OUT = ROOT / "ml/results"
BLOCK = 10  # 10 images = 40 s of consecutive recording per group
DATASETS = {
    "DA_LOS": ["no_activity", "walking", "walking+arm_waving"],
    "DA_NLOS": ["no_activity", "walking", "walking+arm_waving"],
    "DP_LOS": ["no_presence", "room1", "room2", "room3", "room4", "room5"],
    "DP_NLOS": ["no_presence", "room1", "room2", "room3", "room4", "room5"],
}


def load(name: str):
    folder = DATA / name / name
    rows = []
    for split in ("train", "validation", "test"):
        rows += [tuple(map(int, line.split(","))) for line in
                 (folder / f"{split}Labels.csv").read_text().split()]
    rows.sort()
    idx = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    X = np.stack([features.extract(mpimg.imread(folder / f"{i}.png").T) for i in idx])
    # Group = block of consecutive images within one class run
    run_start = np.r_[0, np.flatnonzero(np.diff(y)) + 1]
    run_id = np.cumsum(np.isin(np.arange(len(y)), run_start)) - 1
    pos_in_run = np.arange(len(y)) - run_start[run_id]
    groups = run_id * 1000 + pos_in_run // BLOCK
    return X, y, groups


def main():
    names = sys.argv[1:] or list(DATASETS)
    for name in names:
        X, y, groups = load(name)
        report = evaluate_and_save(
            X, y, groups, DATASETS[name], features.feature_names(), f"zenodo_{name}", OUT,
            data_note="PUBLIC Zenodo dataset (practice), not our room",
            save_model=False)
        print_summary(report)


if __name__ == "__main__":
    main()
