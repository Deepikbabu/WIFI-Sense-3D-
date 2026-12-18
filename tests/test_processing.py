"""Tests for processing.py and features.py using SYNTHETIC signals (not sensor data)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import features  # noqa: E402
from processing import (FS, LiveLowpass, clean, hampel, lowpass, motion_score,  # noqa: E402
                        movement_intensity, resample_uniform, sliding_windows)

rng = np.random.default_rng(0)


def synthetic(n=1000, n_sub=52, motion=0.0, freq=1.5, noise=0.2):
    """Amplitudes around 20 with optional sinusoidal 'body motion' + noise."""
    t = np.arange(n) / FS
    base = 20 + rng.normal(0, 1, n_sub)
    phase = rng.uniform(0, 2 * np.pi, n_sub)
    sig = base + motion * np.sin(2 * np.pi * freq * t[:, None] + phase)
    return t, sig + rng.normal(0, noise, (n, n_sub))


def test_resample_uniform_rate():
    t = np.sort(rng.uniform(0, 10, 900))
    amp = np.tile(t[:, None], (1, 3))
    grid, out = resample_uniform(t, amp)
    assert np.allclose(np.diff(grid), 1 / FS)
    assert np.allclose(out[:, 0], grid, atol=1e-9)  # linear signal survives interpolation


def test_hampel_removes_spikes_keeps_signal():
    _, x = synthetic(n=500, n_sub=4, motion=2.0)
    spiky = x.copy()
    spiky[[50, 200, 333], 1] += 40
    out = hampel(spiky)
    assert np.max(np.abs(out[[50, 200, 333], 1] - x[[50, 200, 333], 1])) < 3
    assert np.mean(np.abs(out - x)) < 0.1  # almost everything untouched


def test_lowpass_attenuates_high_frequency():
    t = np.arange(2000) / FS
    slow, fast = np.sin(2 * np.pi * 1 * t), np.sin(2 * np.pi * 30 * t)
    out = lowpass((slow + fast)[:, None], cutoff=10)[:, 0]
    assert np.std(out[200:-200] - slow[200:-200]) < 0.05


def test_live_lowpass_matches_in_chunks():
    _, x = synthetic(n=600, n_sub=5, motion=1.0)
    whole = LiveLowpass(5)(x)
    f = LiveLowpass(5)
    chunked = np.concatenate([f(x[i:i + 37]) for i in range(0, 600, 37)])
    assert np.allclose(whole, chunked)


def test_sliding_windows_shape():
    x = np.arange(1000 * 3).reshape(1000, 3)
    w = sliding_windows(x, 200, 50)
    assert w.shape == (17, 200, 3)
    assert np.array_equal(w[1], x[50:250])


def test_motion_score_and_intensity_order():
    _, still = synthetic(motion=0.0)
    _, moving = synthetic(motion=3.0)
    s, m = motion_score(still[:200]), motion_score(moving[:200])
    assert m > 3 * s
    assert movement_intensity(still[:200], s, m) == pytest.approx(0.0, abs=0.05)
    assert movement_intensity(moving[:200], s, m) == pytest.approx(1.0, abs=0.05)


def test_clean_pipeline_runs():
    t = np.sort(rng.uniform(0, 10, 950))
    amp = 20 + rng.normal(0, 0.5, (950, 52))
    tt, out = clean(t, amp)
    assert out.shape[1] == 52 and len(tt) == len(out)
    assert np.all(np.isfinite(out))


def test_features_shape_and_names():
    _, x = synthetic(n=200)
    f = features.extract(x)
    assert f.shape == (len(features.feature_names()),)
    assert np.all(np.isfinite(f))


def test_features_separate_still_and_moving():
    names = features.feature_names()
    _, still = synthetic(n=200, motion=0.0)
    _, moving = synthetic(n=200, motion=3.0, freq=1.5)
    fs, fm = features.extract(lowpass(still)), features.extract(lowpass(moving))
    i = names.index("all_std_mean")
    assert fm[i] > 5 * fs[i]
    bands = [n for n in names if n.startswith("g0_band_")]
    energies = [fm[names.index(n)] for n in bands]
    assert bands[int(np.argmax(energies))] == "g0_band_0.5_2Hz"  # 1.5 Hz motion
    assert max(energies) > 0.5


def test_features_constant_window_is_finite():
    f = features.extract(np.full((200, 52), 10.0))
    assert np.all(np.isfinite(f))


def test_extract_windows():
    _, x = synthetic(n=1000)
    F = features.extract_windows(sliding_windows(x, 200, 100))
    assert F.shape == (9, len(features.feature_names()))
