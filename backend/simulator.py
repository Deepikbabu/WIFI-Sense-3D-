"""SIMULATED data source for developing the backend and dashboard without an ESP32.

Everything this produces is made up and every message carries "simulated": true.
It follows a fixed script of activities so the dashboard can be checked against all poses.
"""
from __future__ import annotations

import time

import numpy as np

from processing import FS

# (activity, seconds) cycle; FALL raises the fall alert
SCRIPT = [("EMPTY", 8), ("WALKING", 10), ("STANDING", 6), ("SITTING", 8), ("WALKING", 6),
          ("FALL", 6), ("EMPTY", 4)]
MOTION = {"EMPTY": 0.03, "STANDING": 0.15, "SITTING": 0.1, "WALKING": 0.75, "FALL": 0.9}
CSI_MOTION = {"EMPTY": 0.2, "STANDING": 0.8, "SITTING": 0.6, "WALKING": 3.0, "FALL": 4.0}
N_SUB = 52


class SimulatedSource:
    """Produces one inference message per step() and CSI amplitude rows for the heat map."""

    simulated = True

    def __init__(self, receiver_id: str = "esp32_rx_01", seed: int = 0, speed: float = 1.0):
        self.receiver_id = receiver_id
        self.rng = np.random.default_rng(seed)
        self.speed = speed
        self.t0 = time.time()
        self.last_t = None
        self.base = 20 + 4 * np.sin(np.linspace(0, 3 * np.pi, N_SUB))
        self.phase = self.rng.uniform(0, 2 * np.pi, N_SUB)
        self.cycle = sum(d for _, d in SCRIPT)

    def activity_at(self, t: float) -> tuple[str, float]:
        """Scripted activity and seconds since it started, for elapsed time t."""
        t = (t * self.speed) % self.cycle
        for name, dur in SCRIPT:
            if t < dur:
                return name, t
            t -= dur
        return SCRIPT[-1][0], 0.0

    def csi_rows(self, t_from: float, t_to: float, activity: str) -> list[list[float]]:
        n = max(0, int((t_to - t_from) * FS))
        tt = t_from + np.arange(n) / FS
        m = CSI_MOTION[activity]
        rows = (self.base + m * np.sin(2 * np.pi * 1.3 * tt[:, None] + self.phase)
                + self.rng.normal(0, 0.4, (n, N_SUB)))
        return np.round(rows, 2).tolist()

    def step(self) -> tuple[dict, list[list[float]]]:
        now = time.time()
        elapsed = now - self.t0
        activity, since = self.activity_at(elapsed)
        prev = self.last_t if self.last_t is not None else now - 0.1
        self.last_t = now
        rows = self.csi_rows(prev - self.t0, elapsed, activity)
        conf = float(np.clip(0.88 + self.rng.normal(0, 0.05), 0.55, 0.99))
        if since < 1.0:  # less sure right after a change
            conf *= 0.75
        intensity = float(np.clip(MOTION[activity] + self.rng.normal(0, 0.04), 0, 1))
        msg = {
            "timestamp": round(now, 3),
            "receiver_id": self.receiver_id,
            "presence": activity != "EMPTY",
            "activity": activity,
            "confidence": round(conf, 2),
            "movement_intensity": round(intensity, 2),
            "packets_per_s": int(round(100 + self.rng.normal(0, 1.5))),
            "fall_alert": activity == "FALL",
            "simulated": True,
        }
        return msg, rows

    def close(self):
        pass
