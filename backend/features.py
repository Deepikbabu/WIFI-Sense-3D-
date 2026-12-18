"""Feature extraction from cleaned CSI amplitude windows.

A window has shape (size, n_sub), e.g. 200 samples (2 s at 100 Hz) x 52 subcarriers.
Subcarriers are averaged into groups (neighbouring subcarriers are strongly correlated),
then statistical and frequency-band features are computed per group.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

from processing import FS

N_GROUPS = 4
# Frequency bands (Hz), all below the 10 Hz low-pass cutoff.
# Slow sway/breathing < 0.5, body motion 0.5-5, fast motion (e.g. falls) 5-10.
BANDS = [(0.1, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 10.0)]
STATS = ["mean", "std", "var", "range", "skew", "kurt", "mean_abs_diff"]


def feature_names(n_groups: int = N_GROUPS) -> list[str]:
    names = []
    for g in range(n_groups):
        names += [f"g{g}_{s}" for s in STATS]
        names += [f"g{g}_band_{lo:g}_{hi:g}Hz" for lo, hi in BANDS]
    names += ["all_std_mean", "all_std_max", "all_cv_mean", "subcarrier_corr_mean",
              "pc1_var_ratio"]
    return names


def group_subcarriers(window: np.ndarray, n_groups: int = N_GROUPS) -> np.ndarray:
    """Average neighbouring subcarriers into n_groups columns: (size, n_groups)."""
    return np.stack([g.mean(axis=1) for g in np.array_split(window, n_groups, axis=1)], axis=1)


def band_energy(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """Relative spectral energy of each column of x in each band: (n_bands, n_cols)."""
    x = x - x.mean(axis=0)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    total = spec[freqs > 0].sum(axis=0) + 1e-12
    return np.stack([spec[(freqs >= lo) & (freqs < hi)].sum(axis=0) / total for lo, hi in BANDS])


def extract(window: np.ndarray, fs: float = FS, n_groups: int = N_GROUPS) -> np.ndarray:
    """Feature vector for one window (size, n_sub)."""
    w = np.asarray(window, dtype=float)
    g = group_subcarriers(w, n_groups)
    bands = band_energy(g, fs)
    feats = []
    for k in range(n_groups):
        x = g[:, k]
        flat = np.ptp(x) < 1e-9
        feats += [x.mean(), x.std(), x.var(), np.ptp(x),
                  0.0 if flat else skew(x), 0.0 if flat else kurtosis(x),
                  np.mean(np.abs(np.diff(x)))]
        feats += list(bands[:, k])
    std = w.std(axis=0)
    centred = w - w.mean(axis=0)
    if np.all(std < 1e-9):
        corr_mean, pc1 = 1.0, 1.0
    else:
        live = std > 1e-9
        c = np.corrcoef(centred[:, live].T) if live.sum() > 1 else np.ones((1, 1))
        corr_mean = float(np.mean(c[np.triu_indices_from(c, k=1)])) if c.shape[0] > 1 else 1.0
        sv = np.linalg.svd(centred, compute_uv=False) ** 2
        pc1 = float(sv[0] / sv.sum())
    feats += [std.mean(), std.max(), np.mean(std / np.maximum(w.mean(axis=0), 1e-6)),
              corr_mean, pc1]
    return np.asarray(feats, dtype=float)


def extract_windows(windows: np.ndarray, fs: float = FS, n_groups: int = N_GROUPS) -> np.ndarray:
    """Feature matrix (n_windows, n_features) for windows of shape (n_windows, size, n_sub)."""
    if len(windows) == 0:
        return np.empty((0, len(feature_names(n_groups))))
    return np.stack([extract(w, fs, n_groups) for w in windows])
