"""Performance metrics computed from recorded measurement series."""
from __future__ import annotations

import numpy as np
from scipy import stats, signal

from .dsp import allan_deviation


def finite(x):
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def noise_summary(u, rate):
    """Stationary-noise metrics for a velocity series (m/s)."""
    y = finite(u)
    if len(y) < 10:
        return {}
    taus, ad = allan_deviation(y, rate)
    # Allan deviation exactly at tau = 1 s (needs > 2 s of data; no nearest-tau substitute)
    t1, a1 = allan_deviation(y, rate, taus=[1.0])
    nev1 = float(a1[0]) if len(a1) and abs(t1[0] - 1.0) < 0.05 else np.nan
    imin = int(np.argmin(ad)) if len(ad) else None
    t = np.arange(len(y)) / rate
    # a drift rate from a short window is dominated by transients: require 10 s
    slope = np.polyfit(t, y, 1)[0] if len(y) / rate >= 10.0 else np.nan
    return {
        "n": int(len(y)), "duration_s": float(len(y) / rate),
        "mean_mps": float(np.mean(y)), "std_mps": float(np.std(y)),
        "nev_1s_mps": nev1,
        "mdv_1s_mps": 3 * nev1,
        "allan_min_mps": float(ad[imin]) if imin is not None else np.nan,
        "allan_min_tau_s": float(taus[imin]) if imin is not None else np.nan,
        "drift_mps_per_h": float(slope * 3600),
        "allan_tau_s": taus.tolist(), "allan_dev_mps": ad.tolist(),
    }


def lockin(y, t, period, duty=0.5, t0=0.0, on_windows=None):
    """Amplitude of the response of y to an on/off square stimulus.

    Regresses y on [1, t, s(t)] where s = 1 during 'on', 0 otherwise (with the
    same phase as the protocol).  If `on_windows` [(t_on, t_off), ...] is
    given, s is built from the recorded step times instead of a strict
    period, so irregular protocols (e.g. with recalibrations) are handled.  Returns step amplitude, its standard error
    (Newey-West corrected for autocorrelated samples), and the t-score.
    """
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    m = np.isfinite(y)
    y, t = y[m], t[m]
    if len(y) < 20:
        return {"amplitude": np.nan, "se": np.nan, "z": np.nan}
    if on_windows:
        s = np.zeros_like(t)
        for a0, a1 in on_windows:
            s[(t >= a0) & (t < a1)] = 1.0
    else:
        s = (((t - t0) % period) < duty * period).astype(float)
    X = np.column_stack([np.ones_like(t), t - t.mean(), s])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    se = newey_west_se(X, r, lag=int(len(y) / max((t[-1] - t[0]) / period, 1) / 4) + 1)[2]
    return {"amplitude": float(beta[2]), "se": float(se), "z": float(beta[2] / se) if se > 0 else np.nan}


def newey_west_se(X, r, lag):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * r[:, None]).T @ (X * r[:, None])
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1)
        G = (X[l:] * r[l:, None]).T @ (X[:-l] * r[:-l, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return np.sqrt(np.clip(np.diag(V), 0, None))


def step_response(y, t, t_step, pre=3.0, post=8.0):
    """10-90 % rise time of y after a step at t_step."""
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    b = (t >= t_step - pre) & (t < t_step) & np.isfinite(y)
    a = (t >= t_step + post * 0.6) & (t < t_step + post) & np.isfinite(y)
    if b.sum() < 3 or a.sum() < 3:
        return {}
    y0, y1 = np.mean(y[b]), np.mean(y[a])
    amp = y1 - y0
    w = (t >= t_step) & (t < t_step + post)
    if abs(amp) < 1e-12:
        return {"amplitude": 0.0}
    frac = (y[w] - y0) / amp
    tt = t[w]
    try:
        t10 = tt[np.argmax(frac >= 0.1)]
        t90 = tt[np.argmax(frac >= 0.9)]
    except ValueError:
        return {"amplitude": float(amp)}
    return {"amplitude": float(amp), "t10_s": float(t10 - t_step),
            "t90_s": float(t90 - t_step), "rise_10_90_s": float(t90 - t10)}


def reference_regression(u_ref, u_meas, u_meas_sigma=None):
    """u_meas = offset + gain * u_ref, OLS (or WLS), with 95 % intervals."""
    x = np.asarray(u_ref, float)
    y = np.asarray(u_meas, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return {}
    w = None if u_meas_sigma is None else 1 / np.asarray(u_meas_sigma, float)[m] ** 2
    X = np.column_stack([np.ones_like(x), x])
    W = np.eye(len(x)) if w is None else np.diag(w)
    C = np.linalg.inv(X.T @ W @ X)
    b = C @ X.T @ W @ y
    r = y - X @ b
    dof = len(x) - 2
    s2 = (r @ W @ r) / dof if dof > 0 else np.nan
    cov = C * s2 if w is None else C * max(s2, 1.0)
    se = np.sqrt(np.diag(cov))
    tq = stats.t.ppf(0.975, max(dof, 1))
    return {"offset_mps": float(b[0]), "gain": float(b[1]),
            "offset_ci95": [float(b[0] - tq * se[0]), float(b[0] + tq * se[0])],
            "gain_ci95": [float(b[1] - tq * se[1]), float(b[1] + tq * se[1])],
            "rms_residual_mps": float(np.sqrt(np.mean(r ** 2))), "n": int(len(x)),
            "correction_factor": float(1 / b[1]) if b[1] != 0 else np.nan}


def sign_confidence(u, sigma):
    """Probability that the sign (direction along the lateral axis) is right."""
    return float(stats.norm.cdf(abs(u) / sigma)) if sigma > 0 else np.nan


def two_group_test(a, b):
    a, b = finite(a), finite(b)
    if len(a) < 3 or len(b) < 3:
        return {}
    # effective-sample-size correction for autocorrelation (lag-1)
    def neff(x):
        if len(x) < 4:
            return len(x)
        r1 = np.corrcoef(x[:-1], x[1:])[0, 1]
        r1 = np.clip(r1, 0, 0.99)
        return len(x) * (1 - r1) / (1 + r1)
    na, nb = neff(a), neff(b)
    d = np.mean(a) - np.mean(b)
    se = np.sqrt(np.var(a, ddof=1) / na + np.var(b, ddof=1) / nb)
    return {"diff": float(d), "se": float(se), "z": float(d / se) if se > 0 else np.nan,
            "n_eff": [float(na), float(nb)]}


def receiver_bandwidth(demod) -> float:
    """-3 dB bandwidth (Hz) of the complete baseband chain (FIR x FIR x IIR)."""
    f = np.linspace(0.01, demod.out_fs / 2, 2000)
    fs1 = demod.fs / demod.d1
    _, h1 = signal.freqz(demod.s1.h, worN=f, fs=demod.fs)
    _, h2 = signal.freqz(demod.s2.h, worN=f, fs=fs1)
    H = np.abs(h1 * h2)
    if demod.post.enabled:
        _, h3 = signal.sosfreqz(demod.post.sos, worN=f, fs=demod.out_fs)
        H = H * np.abs(h3)
    i = np.argmax(H < 1 / np.sqrt(2))
    return float(f[i]) if i > 0 else float(f[-1])


def scalar_vector(dtau, t, b_geom, block_s=10.0, min_snr=10.0):
    """Empirical response of the four path delays to a slow scalar change.

    Uses slow block means of dtau over a window where the air is still and
    the dominant slow variation is a (roughly uniform) scalar change: room or
    laptop temperature drift, a slow warming step.  Regresses each path on
    the common mode SIGMA: beta_i = cov(dtau_i, SIGMA)/var(SIGMA) (mean beta
    = 1).  The vector is then scaled so that its common mode equals the
    geometric -L/c^2 dc/dT, i.e. the result is in s per K-equivalent.

    Assumptions (validate them!): the slow variation is dominated by one
    scalar mode; DAC->ADC latency is constant (a latency drift contributes
    equally to all paths and biases beta toward 1); no airflow.
    """
    dtau = np.asarray(dtau, float)
    t = np.asarray(t, float)
    ok = np.all(np.isfinite(dtau), axis=1)
    dtau, t = dtau[ok], t[ok]
    if len(t) < 10:
        return {"ok": False, "reason": "not enough data"}
    k = np.floor((t - t[0]) / block_s).astype(int)
    nb = int(k.max()) + 1
    if nb < 4:
        return {"ok": False, "reason": f"need >= 4 blocks of {block_s} s"}
    B = np.array([dtau[k == i].mean(axis=0) for i in range(nb) if np.any(k == i)])
    N = np.array([dtau[k == i].std(axis=0) / np.sqrt(max((k == i).sum() / 25, 1))
                  for i in range(nb) if np.any(k == i)])
    sig = B.mean(axis=1)
    sig_c = sig - sig.mean()
    Bc = B - B.mean(axis=0)
    var = float(sig_c @ sig_c)
    noise = float(np.mean(N)) * np.sqrt(len(sig))
    snr = np.sqrt(var) / max(noise, 1e-15)
    if snr < min_snr:
        return {"ok": False, "reason": f"scalar variation too small (snr {snr:.1f} < {min_snr})",
                "snr": float(snr)}
    beta = Bc.T @ sig_c / var
    resid = Bc - np.outer(sig_c, beta)
    r2 = 1 - np.sum(resid ** 2, axis=0) / np.maximum(np.sum(Bc ** 2, axis=0), 1e-30)
    b_geom = np.asarray(b_geom, float)
    vec = beta * float(np.mean(b_geom))
    return {"ok": True, "beta": beta.tolist(), "vector_s_per_K": vec.tolist(),
            "r2_per_path": r2.tolist(), "snr": float(snr), "n_blocks": int(len(B)),
            "span_common_s": float(sig.max() - sig.min())}
