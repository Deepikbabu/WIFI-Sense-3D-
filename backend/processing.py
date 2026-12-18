"""Signal processing for CSI amplitude matrices of shape (n_packets, n_subcarriers).

Pipeline used for training and live inference:
    resample_uniform -> hampel -> lowpass -> sliding windows -> features (features.py)
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

FS = 100.0  # target packet rate (Hz): the firmware pings the router 100 times/s


def resample_uniform(times: np.ndarray, amp: np.ndarray, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate irregular packets onto a uniform time grid at `fs` Hz.

    Wi-Fi packets do not arrive at perfectly even intervals; filters and FFTs need a fixed rate.
    """
    times = np.asarray(times, dtype=float)
    if len(times) < 2:
        return times, amp
    order = np.argsort(times)
    times, amp = times[order], amp[order]
    grid = np.arange(times[0], times[-1], 1.0 / fs)
    out = np.empty((len(grid), amp.shape[1]), dtype=float)
    for k in range(amp.shape[1]):
        out[:, k] = np.interp(grid, times, amp[:, k])
    return grid, out


def hampel(x: np.ndarray, half_window: int = 5, n_sigmas: float = 3.0) -> np.ndarray:
    """Hampel filter along time (axis 0): replace outliers with the rolling median.

    A sample is an outlier if it is more than n_sigmas * 1.4826 * MAD from the median
    of the surrounding 2*half_window+1 samples. Removes single-packet spikes.
    """
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    w = 2 * half_window + 1
    if len(x) < w:
        return x[:, 0].copy() if squeeze else x.copy()
    padded = np.pad(x, ((half_window, half_window), (0, 0)), mode="edge")
    win = sliding_window_view(padded, w, axis=0)  # (n, n_sub, w)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    out = x.copy()
    mask = np.abs(x - med) > n_sigmas * mad
    out[mask] = med[mask]
    return out[:, 0] if squeeze else out


def _lowpass_sos(cutoff: float, fs: float, order: int):
    return butter(order, cutoff, btype="low", fs=fs, output="sos")


def lowpass(x: np.ndarray, cutoff: float = 10.0, fs: float = FS, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass along time (offline use: training, plots).

    Human movement shows up below ~10 Hz; higher frequencies are mostly noise.
    """
    x = np.asarray(x, dtype=float)
    sos = _lowpass_sos(cutoff, fs, order)
    padlen = 3 * (2 * len(sos) + 1)
    if len(x) <= padlen:
        return x.copy()
    return sosfiltfilt(sos, x, axis=0)


class LiveLowpass:
    """Causal Butterworth low-pass that keeps its state between chunks (live inference)."""

    def __init__(self, n_sub: int, cutoff: float = 10.0, fs: float = FS, order: int = 4):
        self.sos = _lowpass_sos(cutoff, fs, order)
        self._zi0 = sosfilt_zi(self.sos)  # (n_sections, 2)
        self.zi = None
        self.n_sub = n_sub

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=float)
        if self.zi is None:  # start from steady state at the first sample to avoid a jump
            self.zi = self._zi0[:, :, None] * chunk[0][None, None, :]
        out, self.zi = sosfilt(self.sos, chunk, axis=0, zi=self.zi)
        return out


def sliding_windows(x: np.ndarray, size: int, step: int) -> np.ndarray:
    """Cut (n, n_sub) into overlapping windows of shape (n_windows, size, n_sub)."""
    if len(x) < size:
        return np.empty((0, size) + x.shape[1:])
    win = sliding_window_view(x, size, axis=0)[::step]  # (n_windows, n_sub, size)
    return np.moveaxis(win, -1, 1)


def clean(times: np.ndarray, amp: np.ndarray, fs: float = FS, cutoff: float = 10.0):
    """Full offline cleaning: uniform resample, Hampel, low-pass. Returns (times, amp)."""
    t, a = resample_uniform(times, amp, fs)
    return t, lowpass(hampel(a), cutoff=cutoff, fs=fs)


def prepare_window(times: np.ndarray, amp: np.ndarray, t_end: float, window_s: float = 2.0,
                   fs: float = FS, min_fill: float = 0.5, cutoff: float = 10.0) -> np.ndarray | None:
    """The ONE way a window is built, used by both training (ml/train_own.py) and live
    inference (backend/live.py), so the model sees the same kind of data in both.

    Takes the packets in (t_end - window_s, t_end], interpolates them onto exactly
    window_s * fs uniform samples, then Hampel + low-pass. Returns (n, n_sub), or None if
    fewer than min_fill of the expected packets arrived (gap in the stream).
    """
    n = int(round(window_s * fs))
    t0 = t_end - window_s
    sel = (times > t0) & (times <= t_end)
    if sel.sum() < min_fill * n:
        return None
    ts, a = times[sel], amp[sel]
    grid = t0 + (np.arange(n) + 1) / fs
    out = np.empty((n, a.shape[1]), dtype=float)
    for k in range(a.shape[1]):
        out[:, k] = np.interp(grid, ts, a[:, k])
    return lowpass(hampel(out), cutoff=cutoff, fs=fs)


def motion_score(window: np.ndarray) -> float:
    """Raw motion level of one window (size, n_sub): mean over subcarriers of the
    standard deviation over time, relative to the mean amplitude."""
    mean = np.mean(window, axis=0)
    std = np.std(window, axis=0)
    return float(np.mean(std / np.maximum(mean, 1e-6)))


def movement_intensity(window: np.ndarray, empty_score: float, busy_score: float) -> float:
    """Map motion_score to 0..1 using calibration scores from an empty room and from
    walking (measured in Phase I). 0 = like the empty room, 1 = like walking or more."""
    span = max(busy_score - empty_score, 1e-9)
    return float(np.clip((motion_score(window) - empty_score) / span, 0.0, 1.0))
