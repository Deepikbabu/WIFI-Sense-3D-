"""Shared training + evaluation for Wi-FiSense models.

Used for both the public practice dataset and, later, our own recordings.
Evaluation is ALWAYS grouped: all windows from one group (a recording session, or a
block of consecutive time) are either all in training or all in testing, because
neighbouring CSI windows are almost identical and a random split would overstate accuracy.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402


def make_models(seed: int = 0) -> dict:
    return {
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                n_jobs=-1, random_state=seed),
        # SVC(probability=True) is deprecated in scikit-learn 1.9+: calibrate probabilities instead
        "svm_rbf": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=10, gamma="scale", class_weight="balanced", random_state=seed), ensemble=False, cv=3)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }


def grouped_cv(model, X, y, groups, n_splits: int = 5, seed: int = 0):
    """Out-of-fold predictions with StratifiedGroupKFold. Returns (y_pred, per-fold accuracy)."""
    from sklearn.base import clone
    n_splits = min(n_splits, len(np.unique(groups)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_pred = np.empty_like(y)
    fold_acc = []
    for train, test in cv.split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])  # no group leakage
        m = clone(model).fit(X[train], y[train])
        y_pred[test] = m.predict(X[test])
        fold_acc.append(accuracy_score(y[test], y_pred[test]))
    return y_pred, fold_acc


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path: Path):
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2.5, 1.0 * len(labels) + 2))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate_and_save(X, y, groups, labels: list[str], feature_names: list[str], name: str,
                      out_dir: Path, data_note: str, n_splits: int = 5, seed: int = 0,
                      save_model: bool = True, bundle_extra: dict | None = None,
                      model_path: Path | None = None) -> dict:
    """Grouped CV for every model, write report JSON + confusion matrices, save best model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    report = {
        "name": name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_note": data_note,
        "n_windows": int(len(y)),
        "n_groups": int(len(np.unique(groups))),
        "class_counts": {labels[c]: int((y == c).sum()) for c in np.unique(y)},
        "n_features": int(X.shape[1]),
        "cv": f"StratifiedGroupKFold(n_splits={min(n_splits, len(np.unique(groups)))})",
        "models": {},
    }
    for mname, model in make_models(seed).items():
        y_pred, fold_acc = grouped_cv(model, X, y, groups, n_splits, seed)
        cm = confusion_matrix(y, y_pred, labels=range(len(labels)))
        report["models"][mname] = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "macro_f1": round(float(f1_score(y, y_pred, average="macro")), 4),
            "fold_accuracy": [round(float(a), 4) for a in fold_acc],
            "confusion_matrix": cm.tolist(),
            "per_class": classification_report(y, y_pred, labels=range(len(labels)),
                                               target_names=labels, output_dict=True,
                                               zero_division=0),
        }
        acc = report["models"][mname]["accuracy"]
        plot_confusion(cm, labels, f"{name}: {mname}\n grouped CV accuracy {acc:.1%}\n{data_note}",
                       out_dir / f"{name}_{mname}_confusion.png")
    best = max(report["models"], key=lambda m: report["models"][m]["macro_f1"])
    report["best_model"] = best
    rf = make_models(seed)["random_forest"].fit(X, y)
    order = np.argsort(rf.feature_importances_)[::-1][:10]
    report["top_features_rf"] = {feature_names[i]: round(float(rf.feature_importances_[i]), 4)
                                 for i in order}
    if save_model:
        final = make_models(seed)[best].fit(X, y)
        model_path = Path(model_path or out_dir.parent.parent / "models" / f"{name}_{best}.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": final, "model_type": best, "labels": labels, "feature_names": feature_names,
                     "data_note": data_note, "report": f"{name}_report.json", **(bundle_extra or {})},
                    model_path)
        report["saved_model"] = str(model_path)
    (out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def print_summary(report: dict):
    print(f"\n=== {report['name']} ({report['data_note']})")
    print(f"windows={report['n_windows']} groups={report['n_groups']} classes={report['class_counts']}")
    for m, r in report["models"].items():
        print(f"  {m:14s} accuracy={r['accuracy']:.3f}  macro_f1={r['macro_f1']:.3f}  "
              f"folds={r['fold_accuracy']}")
    print(f"  best: {report['best_model']}  top features: {list(report['top_features_rf'])[:5]}")
