import numpy as np

from phonos.dsp import CoherentDemodulator, allan_deviation
from phonos.phase import fit_delay, repair_ambiguity, PhaseTracker
from phonos.signals import exact_phase


def _tone(f, a, ph, n0, N, fs=48000):
    n = np.arange(n0, n0 + N)
    return a * np.cos(2 * np.pi * f * n / fs + ph)


def test_demodulator_amplitude_phase_accuracy_and_rejection():
    fs = 48000
    d = CoherentDemodulator([3000, 3300], fs, 1)
    n0, N = 123456, 4 * fs
    # wanted tones + a strong interferer that would alias onto 3000 Hz
    # after naive decimation by 48 (3000 + 1000 Hz) and one 30 Hz away
    x = (_tone(3000, 0.05, 0.7, n0, N) + _tone(3300, 0.02, -1.2, n0, N)
         + _tone(4000, 0.5, 0.0, n0, N) + _tone(3060, 0.05, 0.3, n0, N))
    zs, idx = [], []
    for k in range(0, N, 480):
        z, i = d.process(x[k:k + 480, None], n0 + k)
        zs.append(z)
    z = np.concatenate(zs)[d.warmup_outputs:, 0, :]
    z0, z1 = z[:, 0], z[:, 1]
    assert np.allclose(np.abs(z0), 0.05, rtol=1.5e-3)
    assert np.allclose(np.angle(z0), 0.7, atol=1.5e-3)
    assert np.allclose(np.abs(z1), 0.02, rtol=1.5e-3)
    assert np.allclose(np.angle(z1), -1.2, atol=1.5e-3)


def test_exact_phase_is_index_based():
    a = exact_phase([3000], 10_000_000, 5, 48000)
    n = np.arange(10_000_000, 10_000_005)
    ref = 2 * np.pi * ((3000 * n) % 48000) / 48000
    assert np.allclose(np.angle(np.exp(1j * (a[:, 0] - ref))), 0, atol=1e-9)


def test_allan_white_noise_slope():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200000)
    t, a = allan_deviation(y, 100.0)
    k = (t > 0.05) & (t < 50)
    slope = np.polyfit(np.log(t[k]), np.log(a[k]), 1)[0]
    assert -0.55 < slope < -0.45


def test_fit_delay_recovers_tau_and_flags_inconsistency():
    f = np.array([2600.0, 3200.0, 4100.0])
    tau = 2.5e-6
    phi = -2 * np.pi * f * tau
    fit = fit_delay(f, phi, np.full(3, 1e-3))
    assert abs(fit.tau - tau) < 1e-10
    assert fit.p_value > 0.1
    bad = phi + np.array([0.0, 0.3, 0.0])
    assert fit_delay(f, bad, np.full(3, 1e-3)).p_value < 1e-6


def test_repair_ambiguity_restores_cycle_count():
    f = np.array([2600.0, 3200.0, 4100.0])
    tau = 1e-6
    phi = -2 * np.pi * f * tau
    slipped = phi.copy()
    slipped[1] += 2 * np.pi
    need = np.array([False, True, False])
    fixed, rep = repair_ambiguity(f, slipped, need, np.ones(3, bool), np.full(3, 1e-3))
    assert rep[1] and np.allclose(fixed, phi, atol=1e-9)


def test_phase_tracker_unwraps_beyond_pi():
    H0 = np.ones(1, complex)
    tr = PhaseTracker(H0)
    ph = np.linspace(0, 12 * np.pi, 400)
    for p in ph:
        out, amp, valid = tr.update(np.exp(1j * p) * np.ones(1))
    assert abs(out[0] - ph[-1]) < 1e-9
