"""Tests for the shared window function, the recording guide and ml/train_own.py.

All CSI here is SYNTHETIC test data written in the esp-csi line format. It is built to be
easy to separate, so the accuracy checked below says nothing about real-world performance.
"""
import json
import os
import subprocess
import sys
import threading
import time
import tty
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import features  # noqa: E402
from csi_parser import BUFFER_TO_SUBCARRIER, VALID_SUBCARRIERS  # noqa: E402
from processing import FS, prepare_window  # noqa: E402
from record import HEADER  # noqa: E402
from test_capture import make_line  # noqa: E402

VALID_MASK = np.isin(BUFFER_TO_SUBCARRIER, VALID_SUBCARRIERS)
# per class: (static pattern seed, motion amplitude, motion frequency Hz)
CLASS_SIG = {"EMPTY": (1, 0.3, 0.0), "STANDING": (2, 1.5, 0.4), "SITTING": (3, 1.0, 0.3),
             "WALKING": (4, 6.0, 1.3), "FALL": (5, 0.5, 0.0)}


def synth_values(cls, t, rng, burst=0.0):
    seed, m, f = CLASS_SIG[cls]
    pattern = 30 + 8 * np.sin(np.arange(64) * 0.3 * seed)
    amp = pattern + m * np.sin(2 * np.pi * f * t + np.arange(64)) + burst + rng.normal(0, 0.5, 64)
    amp = np.clip(amp * VALID_MASK, 0, 120)
    vals = np.empty(128, dtype=int)
    vals[0::2] = 0                         # imaginary
    vals[1::2] = np.round(amp).astype(int)  # real
    return vals.tolist()


def write_session(raw_dir, cls, idx, seconds, rng, fall_at=None, t0=1_800_000_000.0):
    name = f"{cls.lower()}_session{idx:02d}"
    with open(raw_dir / f"{name}.csv", "w") as f:
        f.write(HEADER)
        for i in range(int(seconds * FS)):
            t = i / FS + rng.uniform(-0.002, 0.002)
            burst = 0.0
            if fall_at is not None and fall_at <= t < fall_at + 0.8:
                burst = 25 * np.sin(np.pi * (t - fall_at) / 0.8) * np.sin(2 * np.pi * 6 * t)
            f.write(f"{t0 + t:.6f},{make_line(i, values=synth_values(cls, t, rng, burst))}\n")
    events = []
    if fall_at is not None:
        events = [{"t": t0 + fall_at - 0.5, "label": "FALL_CUE", "source": "cue"},
                  {"t": t0 + fall_at, "label": "FALL", "source": "key"}]
    meta = {"activity": cls, "session_file": f"{name}.csv", "start": "2026-12-18T10:00:00+00:00",
            "person": "synthetic", "duration_s": seconds, "packets": int(seconds * FS), "events": events,
            "simulated": False}
    (raw_dir / f"{name}.json").write_text(json.dumps(meta))


def test_prepare_window_shape_and_gaps():
    t = np.arange(0, 5, 1 / FS)
    amp = np.ones((len(t), 52)) * 10
    w = prepare_window(t, amp, 4.0, 2.0)
    assert w.shape == (200, 52) and np.allclose(w, 10)
    gappy = t < 2.6  # only 0.6 s of the last 2 s present -> rejected
    assert prepare_window(t[gappy], amp[gappy], 4.0, 2.0) is None


def test_train_own_end_to_end(tmp_path):
    raw, proc, res = tmp_path / "raw", tmp_path / "processed", tmp_path / "results"
    raw.mkdir()
    rng = np.random.default_rng(0)
    for cls in ["EMPTY", "STANDING", "SITTING", "WALKING"]:
        for k in range(1, 4):
            write_session(raw, cls, k, 8, rng)
    for k in range(1, 4):
        write_session(raw, "FALL", k, 6, rng, fall_at=3.0)
    model = tmp_path / "own_model.pkl"
    res_run = subprocess.run(
        [sys.executable, str(ROOT / "ml/train_own.py"), "--raw-dir", str(raw), "--processed-dir", str(proc),
         "--results-dir", str(res), "--model-out", str(model)],
        capture_output=True, text=True, timeout=600)
    assert res_run.returncode == 0, res_run.stdout + res_run.stderr
    report = json.loads((res / "own_report.json").read_text())
    assert report["n_groups"] == 15
    assert set(report["class_counts"]) == {"EMPTY", "STANDING", "SITTING", "WALKING", "FALL"}
    assert report["models"][report["best_model"]]["accuracy"] > 0.8  # synthetic: easy on purpose
    bundle = joblib.load(model)
    assert bundle["window_s"] == 2.0 and bundle["labels"][0] == "EMPTY"
    assert bundle["calibration"]["empty_score"] < bundle["calibration"]["busy_score"]
    # FALL windows only around the marked moment: a few per session, not the whole session
    assert report["class_counts"]["FALL"] <= 3 * 6
    assert (proc / "own_windows.csv").read_text().count("\n") == report["n_windows"] + 1
    # the saved model recognises a fresh synthetic walking window built the live way
    t = np.arange(0, 3, 1 / FS)
    rng2 = np.random.default_rng(9)
    from csi_parser import amplitude_matrix, parse_line
    pk = [parse_line(make_line(i, values=synth_values("WALKING", ti, rng2))) for i, ti in enumerate(t)]
    w = prepare_window(t, amplitude_matrix(pk), 3.0, 2.0)
    proba = bundle["model"].predict_proba(features.extract(w)[None, :])[0]
    assert bundle["labels"][int(np.argmax(proba))] == "WALKING"


def test_train_own_needs_enough_sessions(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(1)
    write_session(raw, "EMPTY", 1, 6, rng)
    write_session(raw, "WALKING", 1, 6, rng)
    r = subprocess.run([sys.executable, str(ROOT / "ml/train_own.py"), "--raw-dir", str(raw),
                        "--processed-dir", str(tmp_path / "p"), "--results-dir", str(tmp_path / "r"),
                        "--model-out", str(tmp_path / "m.pkl")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 1 and "at least 2 sessions" in r.stdout


def test_guide_helpers():
    import record_guide as g
    prog = {a: {"sessions": 0, "minutes": 0} for a in g.PLAN}
    assert g.suggest_next(prog) == "empty"
    prog["empty"]["sessions"] = 1
    assert g.suggest_next(prog) == "standing"
    for a in g.PLAN:
        prog[a]["sessions"] = g.PLAN[a]["sessions"]
    assert g.suggest_next(prog) is None
    good = {"activity": "WALKING", "packets": 6000, "packets_per_s": 99.5, "corrupted_lines": 3,
            "channels_seen": [6], "events": []}
    assert g.check_session(good, 6) == []
    bad = dict(good, packets_per_s=40, channels_seen=[6, 11])
    issues = g.check_session(bad, 6)
    assert any("rate" in i for i in issues) and any("channel" in i for i in issues)
    fall = dict(good, activity="FALL", events=[{"label": "FALL_CUE", "t": 0}])
    assert any("fall mark" in i for i in g.check_session(fall, 6))


def test_guide_auto_records_with_fake_esp32(tmp_path):
    master, slave = os.openpty()
    tty.setraw(slave)
    os.set_blocking(master, False)
    stop = threading.Event()

    def feed():
        i = 0
        while not stop.is_set():
            data = (make_line(i, channel=6) + "\n").encode()
            while data and not stop.is_set():
                try:
                    data = data[os.write(master, data):]
                except BlockingIOError:
                    time.sleep(0.001)
                except OSError:
                    return
            i += 1
            time.sleep(0.01)

    th = threading.Thread(target=feed, daemon=True)
    th.start()
    try:
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts/record_guide.py"), "--auto", "2", "--duration-scale", "0.05",
             "--countdown", "0", "--person", "tester", "--channel", "6", "--raw-dir", str(tmp_path),
             "--port", os.ttyname(slave)], capture_output=True, text=True, timeout=120)
    finally:
        stop.set()
        th.join()
        os.close(master)
        os.close(slave)
    assert r.returncode == 0, r.stdout + r.stderr
    metas = sorted(tmp_path.glob("*_session*.json"))
    assert [m.name for m in metas] == ["empty_session01.json", "standing_session01.json"]
    meta = json.loads(metas[0].read_text())
    assert meta["person"] == "tester" and meta["wifi_channel"] == 6 and meta["guided"] is True
    assert meta["packets"] > 100
    assert json.loads((tmp_path / "guide_config.json").read_text())["person"] == "tester"
    status = subprocess.run([sys.executable, str(ROOT / "scripts/record_guide.py"), "--status",
                             "--raw-dir", str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert "empty" in status.stdout and " 1/5" in status.stdout
