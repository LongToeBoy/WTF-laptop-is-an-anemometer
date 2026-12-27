"""Phase tracking, unwrapping, ambiguity repair and multicarrier delay fits.

Conventions: received complex transfer H = |H| exp(j phi), phi = -2 pi f tau
+ const.  A delay *increase* dtau gives dphi = -2 pi f dtau.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .dsp import wrap

TWO_PI = 2 * np.pi


class PhaseTracker:
    """Temporal unwrapping of phase relative to a calibration reference.

    Works on an array of channels (any shape).  A channel sample is unusable
    when its amplitude ratio |H|/|H0| or its SNR is too low; while unusable
    the unwrapped phase is held.  When it becomes usable again the integer
    cycle count is unknown -> `needs_anchor` is set until repaired by a
    multicarrier consensus (see repair_ambiguity) or by recalibration.
    """

    def __init__(self, H0, min_amp_ratio=0.3, max_step=1.0, max_gap=5):
        self.H0 = np.asarray(H0, complex)
        self.ref_amp = np.abs(self.H0)
        self.unwrapped = np.zeros(self.H0.shape)
        self.prev = np.zeros(self.H0.shape)
        self.min_amp_ratio = min_amp_ratio
        self.max_step = max_step
        self.max_gap = max_gap
        self.gap = np.zeros(self.H0.shape, int)
        self.needs_anchor = np.zeros(self.H0.shape, bool)
        self.slips = 0

    def update(self, H, snr_ok=None):
        H = np.asarray(H, complex)
        rel = H * np.conj(self.H0)
        ph = np.angle(rel)
        amp_ratio = np.abs(H) / np.maximum(self.ref_amp, 1e-30)
        usable = amp_ratio >= self.min_amp_ratio
        if snr_ok is not None:
            usable &= snr_ok
        step = wrap(ph - self.prev)
        big = np.abs(step) > self.max_step
        # A huge step on a usable channel: phase slip / glitch. Treat as unusable.
        self.slips += int(np.sum(big & usable))
        good = usable & ~big
        recovering = good & (self.gap > self.max_gap)
        self.needs_anchor |= recovering
        cont = good & ~recovering
        self.unwrapped = np.where(cont, self.unwrapped + step, self.unwrapped)
        # on recovery start a fresh unwrap from the wrapped value
        self.unwrapped = np.where(recovering, ph, self.unwrapped)
        self.prev = np.where(good, ph, self.prev)
        self.gap = np.where(good, 0, self.gap + 1)
        valid = good & ~self.needs_anchor
        return self.unwrapped.copy(), amp_ratio, valid


@dataclass
class DelayFit:
    tau: float            # phase-delay change (s), pure-delay model
    sigma: float          # 1-sigma (s)
    chi2: float           # of pure-delay model
    dof: int
    p_value: float
    tau_group: float      # slope-only model delay (s)
    phi0: float           # intercept of slope model (rad)
    sigma_group: float
    n_used: int
    weights: np.ndarray
    resid_rms_s: float = np.nan   # rms carrier disagreement, as delay (s)


def fit_delay(freqs, phi, sigma_phi, valid=None, huber_k=2.0, iters=5):
    """WLS (Huber-robust) fit of phi_k = -2 pi f_k tau to unwrapped phases.

    Also fits phi_k = phi0 - 2 pi f_k tau_g (needs >= 2 carriers).  For a
    pure propagation-delay change phi0 ~ 0 and tau_g ~ tau; a change of
    frequency-dependent interference (moving reflector, multipath) generally
    violates both.
    """
    f = np.asarray(freqs, float)
    y = np.asarray(phi, float)
    s = np.maximum(np.asarray(sigma_phi, float), 1e-9)
    m = np.ones(len(f), bool) if valid is None else np.asarray(valid, bool)
    m &= np.isfinite(y) & np.isfinite(s)
    n = int(m.sum())
    if n == 0:
        return None
    a = -TWO_PI * f[m]
    yy, ss = y[m], s[m]
    w = 1.0 / ss**2
    rw = np.ones(n)
    for _ in range(iters if n > 2 else 1):
        ww = w * rw
        tau = np.sum(ww * a * yy) / np.sum(ww * a * a)
        r = (yy - a * tau) / ss
        new = np.where(np.abs(r) <= huber_k, 1.0, huber_k / np.maximum(np.abs(r), 1e-12))
        if np.allclose(new, rw):
            break
        rw = new
    ww = w * rw
    var = 1.0 / np.sum(ww * a * a)
    r = (yy - a * tau) / ss
    chi2 = float(np.sum(r**2))
    dof = n - 1
    p = float(stats.chi2.sf(chi2, dof)) if dof > 0 else 1.0
    tg, p0, sg = np.nan, np.nan, np.nan
    if n >= 2:
        X = np.column_stack([np.ones(n), a])
        W = np.diag(w)
        try:
            C = np.linalg.inv(X.T @ W @ X)
            b = C @ X.T @ W @ yy
            p0, tg = b
            sg = np.sqrt(C[1, 1])
        except np.linalg.LinAlgError:
            pass
    weights = np.zeros(len(f))
    weights[m] = rw
    resid_s = (yy - a * tau) / (TWO_PI * f[m])
    rr = float(np.sqrt(np.mean(resid_s ** 2))) if n > 1 else 0.0
    return DelayFit(float(tau), float(np.sqrt(var)), chi2, dof, p, float(tg),
                    float(p0), float(sg), n, weights, rr)


def repair_ambiguity(freqs, phi, needs_anchor, valid, sigma_phi, max_sigma_cycles=0.15):
    """Re-anchor carriers that lost cycle count using the consensus delay of
    the carriers that kept it.  Returns (phi_fixed, repaired_mask).

    Safe only if the consensus delay is known to much better than one period
    of the repaired carrier: sigma_tau * f < max_sigma_cycles.
    """
    phi = np.array(phi, float)
    repaired = np.zeros(len(phi), bool)
    ok = np.asarray(valid, bool) & ~np.asarray(needs_anchor, bool)
    if ok.sum() < 1 or not np.any(needs_anchor):
        return phi, repaired
    fit = fit_delay(np.asarray(freqs)[ok], phi[ok], np.asarray(sigma_phi)[ok])
    if fit is None:
        return phi, repaired
    for k in np.where(needs_anchor)[0]:
        if fit.sigma * freqs[k] > max_sigma_cycles:
            continue
        pred = -TWO_PI * freqs[k] * fit.tau
        nwrap = np.round((pred - phi[k]) / TWO_PI)
        phi[k] += TWO_PI * nwrap
        repaired[k] = True
    return phi, repaired


def synthetic_ambiguity(freqs):
    """Unambiguous delay range (s) given by the smallest carrier spacing
    (synthetic wavelength), and by the GCD of the carrier set."""
    f = np.sort(np.asarray(freqs, int))
    g = int(np.gcd.reduce(f))
    return {"gcd_hz": g, "unambiguous_delay_s": 1.0 / g,
            "min_spacing_hz": int(np.min(np.diff(f))) if len(f) > 1 else None}


def apply_repair(tracker: PhaseTracker, flat_index, value):
    """Write a repaired unwrapped phase into the tracker and clear the flag."""
    idx = np.unravel_index(flat_index, tracker.unwrapped.shape)
    tracker.unwrapped[idx] = value
    tracker.needs_anchor[idx] = False
