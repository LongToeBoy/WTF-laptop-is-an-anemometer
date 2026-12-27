"""Statistical velocity estimation from per-path delay changes.

Measured quantities  : complex transfer functions, relative phases, per-path
                       delay changes dtau_i and their four contrasts.
Inferred quantities  : lateral velocity estimates (require the model and
                       the assumption of stable DAC/ADC channel skew and a
                       spatially uniform flow/scalar field).

The along-path ("inclined axis") velocity component is NOT estimated: for
this geometry it enters only the common mode together with sound-speed
(temperature, humidity, CO2) and DAC->ADC latency changes, which are
indistinguishable with one-way propagation.  See docs/THEORY.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .geometry import CONTRASTS, Geometry
from . import physics


@dataclass
class Estimate:
    t: float
    # ---- measured ----
    dtau: np.ndarray                       # (4,) s
    dtau_sigma: np.ndarray                 # (4,) s
    contrasts: dict                        # name -> (value s, sigma s)
    # ---- inferred ----
    u_S: float = np.nan                    # m/s from speaker baseline
    u_S_sigma: float = np.nan
    u_M: float = np.nan                    # m/s from microphone baseline
    u_M_sigma: float = np.nan
    u: float = np.nan                      # combined GLS lateral velocity
    u_sigma: float = np.nan
    common: float = np.nan                 # s, unseparable common-mode delay
    common_sigma: float = np.nan
    dT_if_thermal: float = np.nan          # K, if the scalar signal were purely thermal
    dT_sigma: float = np.nan
    model: str = ""
    chi2: float = np.nan
    dof: int = 0
    p_value: float = np.nan
    sm_z: float = np.nan                   # (u_S - u_M)/sigma
    x_z: float = np.nan                    # X null-channel z-score
    valid: bool = False
    reasons: list = field(default_factory=list)
    n_paths: int = 0

    def ci95(self):
        return (self.u - 1.96 * self.u_sigma, self.u + 1.96 * self.u_sigma)


# Validity reason categories (bit flags stored in the history as "flags")
REASON_FLAGS = {
    "warmup": (1, ("receiver warm-up",)),
    "glitch": (2, ("recent audio glitch", "resolving timing")),
    "clipping": (4, ("input clipping",)),
    "interference": (8, ("interference/noise rise",)),
    "multicarrier": (16, ("multicarrier inconsistency",)),
    "ambiguity": (32, ("cycle ambiguity",)),
    "model": (64, ("model mismatch",)),
    "uncertainty": (128, ("uncertainty too large",)),
    "paths": (256, ("only ", "too few paths", "singular", "degraded", "not calibrated")),
}


def reason_flags(reasons) -> int:
    v = 0
    for r in reasons:
        for bit, prefixes in REASON_FLAGS.values():
            if r.startswith(prefixes):
                v |= bit
    return v


class VelocityEstimator:
    """GLS estimator with explicit diagnostics.

    Model "lateral+common+soundspeed" (default):
        dtau = a_lat * u + b * dT + 1 * kappa + e
      b_i = -(L_i/c^2) dc/dT uses the path-length asymmetry (L1+R2 != L2+R1)
      which makes a UNIFORM sound-speed change visible in the X contrast.
      It then consumes X; one residual degree of freedom remains (S vs M).
      dT is "temperature change if the scalar change were purely thermal";
      humidity/CO2 changes are indistinguishable from it.

    Model "lateral+common":  dtau = a_lat * u + 1 * kappa + e,  e ~ N(0, R)
      a_lat_i = -(p_i . e_lat)/c^2 ;  kappa absorbs common latency, mean
      sound-speed change and along-axis flow.
    Two residual degrees of freedom remain (for 4 paths): they are the
    speaker/microphone-baseline disagreement and the X null channel.
    """

    def __init__(self, geom: Geometry, chi2_p_min=1e-2, max_sigma=2.0,
                 temp_c=22.0, rh=0.4, gain_uncertainty=0.10, gain_S=1.0, gain_M=1.0,
                 model="lateral+common+soundspeed", scalar_vector=None):
        self.geom = geom
        self.chi2_p_min = chi2_p_min
        self.max_sigma = max_sigma
        self.gain_uncertainty = gain_uncertainty
        self.e_lat = geom.lateral_axis()
        a = geom.flow_matrix() @ self.e_lat
        # decompose into orthogonal contrasts and apply empirical S/M gains
        parts = {n: (CONTRASTS[n] @ a) / (CONTRASTS[n] @ CONTRASTS[n]) * CONTRASTS[n]
                 for n in CONTRASTS}
        self.a_lat = (parts["SIGMA"] + parts["X"] + gain_S * parts["S"]
                      + gain_M * parts["M"])
        self.L = geom.lengths()
        sens = physics.sound_speed_sensitivities(temp_c, rh)
        self.dc_dT = sens["dc_dT"]
        self.g = {n: float(CONTRASTS[n] @ self.a_lat) for n in CONTRASTS}
        self.b = -self.L / geom.c ** 2 * self.dc_dT              # s per K
        self.b_geom = self.b.copy()
        self.notes = []
        self.model = model
        self.scalar_source = "geometric"
        if scalar_vector is not None:
            self.b = np.asarray(scalar_vector, float)
            self.scalar_source = "empirical"
        if model == "lateral+common+soundspeed" and self.scalar_source == "empirical":
            pass
        elif model == "lateral+common+soundspeed":
            xb = abs(CONTRASTS["X"] @ self.b)
            if xb < 1e-3 * abs(CONTRASTS["SIGMA"] @ self.b):
                self.notes.append("path lengths too symmetric for the sound-speed term; "
                                  "using lateral+common")
                self.model = "lateral+common"
        elif model != "lateral+common":
            raise ValueError(f"unknown estimator model {model!r}")
        cols = [self.a_lat] + ([self.b] if self.model.endswith("soundspeed") else []) + [np.ones(4)]
        self.A = np.column_stack(cols)

    def estimate(self, t, dtau, R, path_valid, extra_reasons=()):
        dtau = np.asarray(dtau, float)
        R = np.asarray(R, float)
        pv = np.asarray(path_valid, bool) & np.isfinite(dtau)
        reasons = list(extra_reasons)
        if self.gain_uncertainty > 0 and pv.all():
            # model (sensitivity) error grows with the flow itself
            u0 = (CONTRASTS["S"] @ dtau) / self.g["S"]
            R = R + np.diag((self.gain_uncertainty * self.a_lat * u0) ** 2)
        sig = np.sqrt(np.clip(np.diag(R), 0, None))
        contrasts = {}
        for n, w in CONTRASTS.items():
            if pv.all():
                contrasts[n] = (float(w @ dtau), float(np.sqrt(w @ R @ w)))
            else:
                contrasts[n] = (np.nan, np.nan)
        est = Estimate(t=t, dtau=dtau, dtau_sigma=sig, contrasts=contrasts,
                       n_paths=int(pv.sum()), model=self.model)
        if pv.sum() < 3:
            reasons.append(f"only {pv.sum()} usable paths (need >= 3)")
            est.reasons = reasons
            return est
        if not pv.all():
            reasons.append("degraded: one path unusable")
        # single-baseline estimators (need all 4 paths)
        if pv.all():
            for n in ("S", "M"):
                v, s = contrasts[n]
                g = self.g[n]
                setattr(est, f"u_{n}", v / g)
                setattr(est, f"u_{n}_sigma", s / abs(g))
            wS, wM = CONTRASTS["S"] / self.g["S"], CONTRASTS["M"] / self.g["M"]
            d = wS - wM
            sd = np.sqrt(d @ R @ d)
            est.sm_z = float((est.u_S - est.u_M) / sd) if sd > 0 else np.nan
            vx, sx = contrasts["X"]
            est.x_z = float(vx / sx) if sx > 0 else np.nan
        # GLS
        idx = np.where(pv)[0]
        A = self.A[idx]
        if len(idx) < A.shape[1]:
            reasons.append("too few paths for the model")
            est.reasons = reasons
            return est
        Rs = R[np.ix_(idx, idx)]
        try:
            Ri = np.linalg.inv(Rs)
        except np.linalg.LinAlgError:
            reasons.append("singular covariance")
            est.reasons = reasons
            return est
        F = A.T @ Ri @ A
        C = np.linalg.inv(F)
        th = C @ A.T @ Ri @ dtau[idx]
        r = dtau[idx] - A @ th
        est.u, est.common = float(th[0]), float(th[-1])
        est.u_sigma = float(np.sqrt(C[0, 0]))
        est.common_sigma = float(np.sqrt(C[-1, -1]))
        est.chi2 = float(r @ Ri @ r)
        est.dof = len(idx) - A.shape[1]
        est.p_value = float(stats.chi2.sf(est.chi2, est.dof)) if est.dof > 0 else np.nan
        if A.shape[1] == 3:
            est.dT_if_thermal = float(th[1])
            est.dT_sigma = float(np.sqrt(C[1, 1]))
        else:
            Lbar = float(np.mean(self.L[idx]))
            c = self.geom.c
            est.dT_if_thermal = float(-est.common * c**2 / Lbar / self.dc_dT)
            est.dT_sigma = float(est.common_sigma * c**2 / Lbar / abs(self.dc_dT))
        if est.dof > 0 and est.p_value < self.chi2_p_min:
            reasons.append(f"model mismatch (chi2={est.chi2:.1f}, p={est.p_value:.1e}): "
                           "non-uniform flow/temperature, multipath change or skew drift")
        if est.u_sigma > self.max_sigma:
            reasons.append(f"uncertainty too large ({est.u_sigma:.2f} m/s)")
        est.valid = len([r for r in reasons if not r.startswith("degraded")]) == 0
        est.reasons = reasons
        return est


class KalmanSmoother:
    """Random-walk Kalman filter on [u_lat, kappa] using the same measurement
    model and R.  Justified only when the flow varies slowly compared with
    the output rate; q sets the trade-off between noise and response time.
    Innovation chi2 gating rejects outliers (measurement not used)."""

    def __init__(self, A, q_u=1.0, q_k=1e-10, q_T=1e-3, gate_p=1e-4):
        A = np.asarray(A, float)
        self.A = A[:, None] if A.ndim == 1 else A
        if self.A.shape[1] == 1:                       # legacy: a_lat only
            self.A = np.column_stack([self.A[:, 0], np.ones(len(self.A))])
        k = self.A.shape[1]
        self.q = np.array([q_u] + ([q_T] if k == 3 else []) + [q_k])
        self.x = None
        self.P = None
        self.gate = stats.chi2.isf(gate_p, 4)
        self.rejected = 0

    def reset(self):
        self.x = None

    def update(self, dtau, R, dt):
        A = self.A
        if self.x is None:
            Ri = np.linalg.inv(R)
            C = np.linalg.inv(A.T @ Ri @ A)
            self.x = C @ A.T @ Ri @ dtau
            self.P = C
            return self.x.copy(), self.P.copy(), True
        P = self.P + np.diag(self.q * dt)
        S = A @ P @ A.T + R
        v = dtau - A @ self.x
        Si = np.linalg.inv(S)
        if v @ Si @ v > self.gate:
            self.rejected += 1
            self.P = P
            return self.x.copy(), self.P.copy(), False
        K = P @ A.T @ Si
        self.x = self.x + K @ v
        self.P = (np.eye(A.shape[1]) - K @ A) @ P
        return self.x.copy(), self.P.copy(), True


def predicted_nev(geom: Geometry, freqs_per_speaker, snr_db, bandwidth_hz,
                  out_rate=50.0):
    """Theoretical noise-equivalent lateral velocity (1 sigma, m/s) from
    additive noise only, for carriers with the given per-sample SNR
    (amplitude^2 / complex noise power in the receiver bandwidth).

    Returns dict with per-estimator values; ignores drift and model error.
    """
    snr = 10 ** (np.asarray(snr_db) / 10.0)
    sig_phi = np.sqrt(1.0 / (2 * snr))
    f = np.asarray(freqs_per_speaker, float)
    # delay variance per path from K carriers (WLS)
    var_tau = 1.0 / np.sum((2 * np.pi * f) ** 2 / sig_phi**2)
    R = np.eye(4) * var_tau
    est = VelocityEstimator(geom)
    out = {}
    for n in ("S", "M"):
        w = CONTRASTS[n]
        out[n] = float(np.sqrt(w @ R @ w) / abs(est.g[n]))
    A = np.column_stack([est.a_lat, np.ones(4)])
    C = np.linalg.inv(A.T @ np.linalg.inv(R) @ A)
    out["GLS"] = float(np.sqrt(C[0, 0]))
    out["per_sample_delay_sigma_s"] = float(np.sqrt(var_tau))
    return out
