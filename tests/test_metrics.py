import numpy as np

from phonos import metrics
from phonos.experiments import end_guard, calibration_seconds


def test_lockin_irregular_windows():
    rng = np.random.default_rng(0)
    t = np.arange(0, 120, 0.02)
    on = [(5, 11), (17, 23), (45, 51), (57, 63), (90, 96)]   # irregular (recalibration gaps)
    s = np.zeros_like(t)
    for a, b in on:
        s[(t >= a) & (t < b)] = 1
    y = 0.3 * s + 0.05 * rng.standard_normal(len(t))
    r = metrics.lockin(y, t, period=12, on_windows=on)
    assert abs(r["amplitude"] - 0.3) < 0.01 and r["z"] > 50
    r0 = metrics.lockin(0.05 * rng.standard_normal(len(t)), t, period=12, on_windows=on)
    assert abs(r0["z"]) < 4


def test_noise_summary_nev_is_allan_at_1s():
    rng = np.random.default_rng(1)
    rate = 50.0
    y = 0.01 * rng.standard_normal(int(200 * rate))
    ns = metrics.noise_summary(y, rate)
    # white noise: Allan deviation at tau equals sigma / sqrt(tau * rate)
    assert abs(ns["nev_1s_mps"] / (0.01 / np.sqrt(rate)) - 1) < 0.15


def test_window_guards():
    assert end_guard(10) == 0.5 and end_guard(2) == 0.2
    assert calibration_seconds(10) == 8 and calibration_seconds(1) >= 0.3
