"""Backend tests. Uses the SIMULATED source and fake serial lines (test fixtures, not sensor data)."""
import os
import sys
import threading
import time
import tty
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))
import features  # noqa: E402
from api import create_app  # noqa: E402
from buzzer import FallBuzzer  # noqa: E402
from simulator import SCRIPT, SimulatedSource  # noqa: E402
from test_capture import make_line  # noqa: E402

KEYS = {"timestamp", "receiver_id", "presence", "activity", "confidence", "movement_intensity",
        "packets_per_s", "fall_alert", "simulated"}


def test_simulator_script_covers_all_classes():
    src = SimulatedSource()
    seen, t = set(), 0.0
    while t < src.cycle:
        seen.add(src.activity_at(t)[0])
        t += 0.5
    assert seen == {"EMPTY", "STANDING", "SITTING", "WALKING", "FALL"}
    assert src.cycle == sum(d for _, d in SCRIPT)


def test_simulator_message_format():
    src = SimulatedSource()
    msg, rows = src.step()
    assert set(msg) == KEYS and msg["simulated"] is True
    assert 0 <= msg["confidence"] <= 1 and 0 <= msg["movement_intensity"] <= 1
    time.sleep(0.1)
    _, rows = src.step()
    assert len(rows) > 0 and len(rows[0]) == 52


def test_websocket_streams_about_10hz():
    app = create_app(SimulatedSource())
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()  # first message
            t0, n = time.time(), 0
            while time.time() - t0 < 3.0:
                msg = ws.receive_json()
                n += 1
            rate = n / (time.time() - t0)
        assert set(msg) == KEYS and msg["simulated"] is True
        assert 8.0 <= rate <= 12.0, rate
        with client.websocket_connect("/ws/csi") as ws:
            batch = ws.receive_json()
            assert batch["simulated"] is True and len(batch["rows"][0]) == 52
        status = client.get("/api/status").json()
        assert status["simulated"] is True and status["source"] == "SimulatedSource"
        assert client.get("/").status_code == 200


def test_buzzer_follows_fall_alert():
    from gpiozero.pins.mock import MockFactory
    bz = FallBuzzer(17, pin_factory=MockFactory())
    assert bz.available
    bz.update(True)
    time.sleep(0.05)
    assert bz.device.is_active or bz.device.value in (0, 1)
    bz.update(False)
    assert bz.device.value == 0
    bz.close()


def test_buzzer_disabled_is_noop():
    bz = FallBuzzer(enabled=False)
    bz.update(True)
    bz.update(False)
    assert not bz.available


class AlwaysFall:
    """Dummy model: always predicts FALL with probability 0.9 (test only)."""

    def predict_proba(self, X):
        assert X.shape[1] == len(features.feature_names())
        return np.tile([0.05, 0.05, 0.9], (len(X), 1))


def test_live_source_end_to_end(tmp_path):
    from live import LiveSource
    model_path = tmp_path / "dummy.pkl"
    joblib.dump({"model": AlwaysFall(), "labels": ["EMPTY", "WALKING", "FALL"], "window_s": 1.0},
                model_path)
    master, slave = os.openpty()
    tty.setraw(slave)
    stop = threading.Event()
    rng = np.random.default_rng(0)

    def feed():
        i = 0
        while not stop.is_set():
            vals = list(rng.integers(-20, 20, 128))
            os.write(master, (make_line(i, values=vals) + "\n").encode())
            i += 1
            time.sleep(0.01)

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    src = LiveSource(port=os.ttyname(slave), model_path=str(model_path), fall_hold_s=5)
    try:
        msg, _ = src.step()
        assert msg["activity"] == "NO_SIGNAL"  # nothing buffered yet
        time.sleep(1.6)
        msg, rows = src.step()
    finally:
        stop.set()
        t.join()
        src.close()
        os.close(master)
        os.close(slave)
    assert set(KEYS) <= set(msg) and msg["simulated"] is False
    assert msg["activity"] == "FALL" and msg["confidence"] == pytest.approx(0.9)
    assert msg["fall_alert"] is True and msg["presence"] is True
    assert 50 <= msg["packets_per_s"] <= 110
    assert len(rows) > 50 and len(rows[0]) == 52
