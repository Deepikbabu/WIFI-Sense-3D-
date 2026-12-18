#!/usr/bin/env python3
"""Demo of the processing pipeline on SYNTHETIC CSI (not sensor data).

Makes docs/figures/synthetic_still_vs_moving.png: raw vs cleaned heat maps and
motion score for a made-up 'still' segment followed by a 'moving' segment.
Re-run in Phase I with real recordings (see ml/ notebooks) for the report.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from processing import FS, clean, motion_score, sliding_windows  # noqa: E402

rng = np.random.default_rng(1)
n_sub, seg = 52, 1000  # 10 s still + 10 s moving
t = np.sort(rng.uniform(0, 2 * seg / FS, 2 * seg - 60))  # irregular packet times
base = 20 + 3 * np.sin(np.linspace(0, 3 * np.pi, n_sub))
moving = (t > seg / FS)[:, None]
amp = (base + moving * 2.5 * np.sin(2 * np.pi * 1.2 * t[:, None] + rng.uniform(0, 6, n_sub))
       + rng.normal(0, 0.6, (len(t), n_sub)))
spikes = rng.choice(len(t), 40, replace=False)
amp[spikes, rng.integers(0, n_sub, 40)] += rng.choice([-15, 15], 40)

tc, ac = clean(t, amp)
win = sliding_windows(ac, 200, 20)
score_t = tc[100::20][:len(win)]
score = [motion_score(w) for w in win]

fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
fig.suptitle("SYNTHETIC DATA (pipeline demo, not a sensor recording)", color="crimson", weight="bold")
kw = dict(aspect="auto", origin="lower", cmap="viridis", extent=[0, t[-1], -26, 26])
ax[0].imshow(amp.T, **kw)
ax[0].set_title("Raw amplitude (with spikes, irregular timing)")
ax[1].imshow(ac.T, **kw)
ax[1].set_title("After resample + Hampel + 10 Hz low-pass")
for a in ax[:2]:
    a.set_ylabel("subcarrier")
ax[2].plot(score_t, score)
ax[2].axvline(seg / FS, color="grey", ls="--")
ax[2].text(seg / FS / 2, max(score) * 0.9, "still", ha="center")
ax[2].text(seg / FS * 1.5, max(score) * 0.9, "moving", ha="center")
ax[2].set_ylabel("motion score")
ax[2].set_xlabel("time (s)")
fig.tight_layout()
out = ROOT / "docs/figures/synthetic_still_vs_moving.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=110)
s, m = np.mean(score[:30]), np.mean(score[-30:])
print(f"Saved {out}\nmean motion score: still={s:.4f}  moving={m:.4f}  ratio={m / s:.1f}x")
