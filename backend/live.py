"""Live data source: ESP32 serial -> parser -> processing -> features -> model.

Model bundle (joblib .pkl) keys used here:
    model          fitted scikit-learn classifier with predict_proba
    labels         class names in model order, e.g. ["EMPTY", "STANDING", ...]
    window_s       window length in seconds used in training (default 2.0)
    calibration    optional {"empty_score": float, "busy_score": float} for movement intensity
Without a model the source still streams CSI and movement intensity, with activity "NO_MODEL".
"""
from __future__ import annotations

import threading
import time
from collections import deque

import joblib
import numpy as np
import serial

import features
from csi_parser import parse_line
from processing import FS, motion_score, movement_intensity, prepare_window
from record import read_lines

DEFAULT_CAL = {"empty_score": 0.01, "busy_score": 0.08}  # replaced by Phase I measurements


class LiveSource:
    simulated = False

    def __init__(self, port: str = "/dev/ttyUSB0", baud: int = 921600, model_path: str | None = None,
                 receiver_id: str = "esp32_rx_01", fall_threshold: float = 0.7,
                 fall_hold_s: float = 10.0, ser=None):
        self.receiver_id = receiver_id
        self.bundle = joblib.load(model_path) if model_path else None
        self.window_s = float(self.bundle.get("window_s", 2.0)) if self.bundle else 2.0
        self.cal = (self.bundle or {}).get("calibration") or DEFAULT_CAL
        self.fall_threshold = fall_threshold
        self.fall_hold_s = fall_hold_s
        self.fall_until = 0.0
        self.buf: deque = deque(maxlen=int(FS * (self.window_s + 2)))
        self.new_rows: list = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ser = ser or serial.serial_for_url(port, baud, timeout=0.5)
        self.error: str | None = None
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        try:
            for raw in read_lines(self.ser):
                if self.stop_event.is_set():
                    break
                if not raw:
                    continue
                pkt = parse_line(raw)
                if pkt is None:
                    continue
                amp = np.abs(pkt.ordered(valid_only=True)[1]).astype(float)
                with self.lock:
                    self.buf.append((time.time(), amp))
                    self.new_rows.append(amp)
        except Exception as e:  # serial unplugged etc.
            self.error = f"{type(e).__name__}: {e}"

    def step(self) -> tuple[dict, list[list[float]]]:
        now = time.time()
        with self.lock:
            items = [it for it in self.buf if it[0] >= now - self.window_s]
            rows, self.new_rows = self.new_rows, []
            pps = sum(1 for it in self.buf if it[0] >= now - 1.0)
        msg = {
            "timestamp": round(now, 3),
            "receiver_id": self.receiver_id,
            "presence": None,
            "activity": "NO_SIGNAL",
            "confidence": 0.0,
            "movement_intensity": 0.0,
            "packets_per_s": pps,
            "fall_alert": now < self.fall_until,
            "simulated": False,
        }
        if self.error:
            msg["error"] = self.error
        if len(items) < 0.5 * FS * self.window_s:  # too few packets for a reliable window
            return msg, _round_rows(rows)
        times = np.array([t for t, _ in items])
        amp = np.stack([a for _, a in items])
        window = prepare_window(times, amp, now, self.window_s)  # same as training
        if window is None:
            return msg, _round_rows(rows)
        msg["movement_intensity"] = round(movement_intensity(
            window, self.cal["empty_score"], self.cal["busy_score"]), 2)
        msg["motion_score"] = round(motion_score(window), 5)
        if self.bundle is None:
            msg["activity"] = "NO_MODEL"
            return msg, _round_rows(rows)
        proba = self.bundle["model"].predict_proba(features.extract(window)[None, :])[0]
        k = int(np.argmax(proba))
        activity = str(self.bundle["labels"][k]).upper()
        msg.update(activity=activity, confidence=round(float(proba[k]), 2),
                   presence=activity != "EMPTY")
        if activity == "FALL" and proba[k] >= self.fall_threshold:
            self.fall_until = now + self.fall_hold_s
        msg["fall_alert"] = now < self.fall_until
        return msg, _round_rows(rows)

    def close(self):
        self.stop_event.set()
        try:
            self.ser.close()
        except Exception:
            pass


def _round_rows(rows) -> list[list[float]]:
    return [np.round(r, 2).tolist() for r in rows]
