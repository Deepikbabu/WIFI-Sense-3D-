#!/usr/bin/env python3
"""Train and evaluate the Wi-FiSense model on OUR OWN recordings (Phase J).

    venv/bin/python ml/train_own.py

Reads every session in data/raw/ (recorded with scripts/record_guide.py or backend/record.py),
cuts 2 s windows exactly like live inference does (processing.prepare_window), extracts
features, and evaluates Random Forest / SVM / KNN with whole sessions held out
(StratifiedGroupKFold, group = session). The best model is saved to models/own_model.pkl
together with the movement-intensity calibration, ready for:

    venv/bin/python backend/api.py --source serial --model models/own_model.pkl

Labelling:
- EMPTY/STANDING/SITTING/WALKING sessions: every window, except the first and last second.
- FALL sessions: only windows that contain the marked fall moment (Enter/button mark, or the
  "GO" cue + 0.5 s if nobody pressed). The standing/lying parts of fall sessions are not used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))
import features  # noqa: E402
from csi_parser import amplitude_matrix, load_session  # noqa: E402
from processing import FS, motion_score, prepare_window  # noqa: E402
from train_eval import evaluate_and_save, print_summary  # noqa: E402

CLASSES = ["EMPTY", "STANDING", "SITTING", "WALKING", "FALL"]


def fall_time(meta: dict) -> float | None:
    marks = [e["t"] for e in meta.get("events", []) if e["label"] == "FALL"]
    if marks:
        return marks[0]
    cues = [e["t"] for e in meta.get("events", []) if e["label"] == "FALL_CUE"]
    return cues[0] + 0.5 if cues else None


def session_windows(csv_path: Path, meta: dict, window_s: float, step_s: float, trim_s: float):
    """Yield (t_end, window, label) for one session."""
    times, packets = load_session(csv_path)
    if len(packets) < FS * window_s:
        return
    amp = amplitude_matrix(packets)
    label = meta["activity"].upper()
    if label == "FALL":
        tf = fall_time(meta)
        if tf is None:
            return
        # windows whose 2 s span contains the fall moment with some margin
        t_ends = np.arange(tf + 0.5, tf + window_s - 0.3 + 1e-9, step_s / 2)
    else:
        t_ends = np.arange(times[0] + window_s + trim_s, times[-1] - trim_s + 1e-9, step_s)
    for t_end in t_ends:
        w = prepare_window(times, amp, t_end, window_s)
        if w is not None:
            yield float(t_end), w, label


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(ROOT / "data/raw"))
    ap.add_argument("--processed-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--results-dir", default=str(ROOT / "ml/results"))
    ap.add_argument("--model-out", default=str(ROOT / "models/own_model.pkl"))
    ap.add_argument("--window", type=float, default=2.0, help="window length in seconds")
    ap.add_argument("--step", type=float, default=0.5, help="window step in seconds")
    ap.add_argument("--trim", type=float, default=1.0, help="seconds ignored at session start/end")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    metas = []
    for mp in sorted(raw.glob("*_session*.json")):
        meta = json.loads(mp.read_text())
        if meta.get("simulated"):
            continue
        csv = mp.with_suffix(".csv")
        if csv.exists():
            metas.append((csv, meta))
    if not metas:
        print(f"No sessions in {raw}. Record some with: venv/bin/python scripts/record_guide.py")
        return 1

    rows, X, y, groups, scores = [], [], [], [], {}
    skipped = []
    for csv, meta in metas:
        n_before = len(y)
        for t_end, w, label in session_windows(csv, meta, args.window, args.step, args.trim):
            f = features.extract(w)
            X.append(f); y.append(label); groups.append(csv.stem)
            scores.setdefault(label, []).append(motion_score(w))
            rows.append([csv.stem, label, round(t_end, 3)] + [round(float(v), 6) for v in f])
        if len(y) == n_before:
            skipped.append(csv.name)
    if skipped:
        print(f"Skipped (too short, no usable windows, or FALL without mark/cue): {skipped}")

    present = [c for c in CLASSES if c in set(y)]
    sessions_per_class = {c: len({g for g, l in zip(groups, y) if l == c}) for c in present}
    print(f"Windows per class: {dict(Counter(y))}")
    print(f"Sessions per class: {sessions_per_class}")

    # processed stream: one row per window
    proc = Path(args.processed_dir)
    proc.mkdir(parents=True, exist_ok=True)
    header = ["session", "activity", "t_end"] + features.feature_names()
    with open(proc / "own_windows.csv", "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")

    if len(present) < 2 or min(sessions_per_class.values()) < 2:
        print("\nNeed at least 2 classes and at least 2 sessions of every class to evaluate with "
              "held-out sessions. Record more sessions and run again.")
        return 1

    cal = {"empty_score": float(np.median(scores["EMPTY"])) if "EMPTY" in scores else 0.01,
           "busy_score": float(np.median(scores["WALKING"])) if "WALKING" in scores else 0.08}
    people = sorted({m.get("person", "?") for _, m in metas})
    dates = sorted({m.get("start", "")[:10] for _, m in metas})
    note = f"OWN recordings: {len(set(groups))} sessions, people {people}, dates {dates[0]}..{dates[-1]}"
    n_splits = max(2, min(5, min(sessions_per_class.values())))
    y_idx = np.array([present.index(l) for l in y])
    report = evaluate_and_save(
        np.array(X), y_idx, np.array(groups), present, features.feature_names(), "own",
        Path(args.results_dir), data_note=note, n_splits=n_splits, model_path=Path(args.model_out),
        bundle_extra={"window_s": args.window, "step_s": args.step, "fs": FS, "calibration": cal,
                      "sessions": sorted(set(groups)), "people": people})
    print_summary(report)
    print(f"\nCalibration (motion score): empty={cal['empty_score']:.5f}  walking={cal['busy_score']:.5f}")
    print(f"Model saved: {report['saved_model']}")
    print(f"Report: {Path(args.results_dir) / 'own_report.json'}  (confusion matrices next to it)")
    print(f"Features per window: {proc / 'own_windows.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
