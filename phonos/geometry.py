"""Transducer geometry, path model and observability analysis.

Coordinate frame (SI, metres), origin at the centre of the front edge of
the keyboard deck, unless the user configures otherwise:
    x : to the operator's right
    y : toward the hinge / rear of the laptop
    z : upward from the deck

Path order is speaker-major: (L,M1), (L,M2), (R,M1), (R,M2).

The linearised model for a change in propagation delay on path i
(speaker j -> microphone m) is

    dtau_i = -(p_i . u)/c^2 - (L_i/c^2) dc + tau_sys + s_j + m_m + e_i

p_i = r_mic - r_spk, L_i its length (or the effective acoustic length),
u uniform air velocity, dc uniform sound-speed change, tau_sys common
DAC->ADC latency change, s_j a per-DAC-channel skew change, m_m a
per-ADC-channel skew change and e_i noise.

For a 2x2 array four orthogonal contrasts exist:
    SIGMA = mean of all four                 (common mode)
    S = [(L1+L2) - (R1+R2)] / 2              (speaker baseline)
    M = [(L2+R2) - (L1+R1)] / 2              (microphone baseline)
    X = [(L1+R2) - (L2+R1)] / 2              (cross / null channel)
X is identically insensitive to uniform flow, to common latency and to
any per-channel DAC or ADC skew, for any geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

PATH_NAMES = ["L->M1", "L->M2", "R->M1", "R->M2"]

CONTRASTS = {
    "SIGMA": np.array([1, 1, 1, 1]) / 4.0,
    "S": np.array([1, 1, -1, -1]) / 2.0,
    "M": np.array([-1, 1, -1, 1]) / 2.0,
    "X": np.array([1, -1, -1, 1]) / 2.0,
}


@dataclass
class Geometry:
    speakers: list = field(default_factory=lambda: [[-0.100, 0.000, 0.000],
                                                    [0.100, 0.000, 0.000]])
    microphones: list = field(default_factory=lambda: [[-0.01905, 0.195, 0.210],
                                                       [0.01905, 0.195, 0.210]])
    c: float = 343.2
    # Optional override of effective acoustic path lengths (m).  When the
    # direct path is blocked (bottom-firing speakers), the acoustic path is
    # longer than |p|.  The flow term still depends only on end points.
    effective_lengths: list | None = None

    # ---------------------------------------------------------------
    @property
    def S(self):
        return np.asarray(self.speakers, float)

    @property
    def Mi(self):
        return np.asarray(self.microphones, float)

    def paths(self) -> np.ndarray:
        return np.array([m - s for s in self.S for m in self.Mi])

    def lengths(self) -> np.ndarray:
        if self.effective_lengths is not None:
            return np.asarray(self.effective_lengths, float)
        return np.linalg.norm(self.paths(), axis=1)

    def speaker_baseline(self):
        return self.S[1] - self.S[0]

    def mic_baseline(self):
        return self.Mi[1] - self.Mi[0]

    def lateral_axis(self):
        b = self.speaker_baseline()
        return b / np.linalg.norm(b)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Geometry(**d)

    # ---------------------------------------------------------------
    # Model matrices (units: seconds per parameter unit)
    # ---------------------------------------------------------------
    PARAMS = ["u_x", "u_y", "u_z", "dc", "tau_sys", "dac_skew", "adc_skew"]

    def full_model(self) -> np.ndarray:
        """Columns: u_x,u_y,u_z [m/s], dc [m/s], tau_sys [s],
        dac_skew = s_L - s_R (split +/-1/2) [s], adc_skew = m_2 - m_1 [s]."""
        p = self.paths()
        L = self.lengths()
        c2 = self.c ** 2
        A = np.zeros((4, 7))
        A[:, 0:3] = -p / c2
        A[:, 3] = -L / c2
        A[:, 4] = 1.0
        A[:, 5] = np.array([0.5, 0.5, -0.5, -0.5])
        A[:, 6] = np.array([-0.5, 0.5, -0.5, 0.5])
        return A

    def flow_matrix(self) -> np.ndarray:
        """d(dtau)/du, shape (4,3)."""
        return -self.paths() / self.c ** 2

    # ---------------------------------------------------------------
    def contrast_sensitivity(self, name: str) -> dict:
        """Sensitivity of one contrast to each physical parameter."""
        w = CONTRASTS[name]
        A = self.full_model()
        g = w @ A
        return dict(zip(self.PARAMS, g))

    def lateral_gain(self, name: str) -> float:
        """Seconds of contrast per m/s of flow along the lateral axis."""
        w = CONTRASTS[name]
        return float(w @ self.flow_matrix() @ self.lateral_axis())

    def observability_report(self, dc_dT: float = 0.6) -> dict:
        A = self.full_model()
        out = {}
        for subset_name, cols in {
            "flow_only(u_x,u_y,u_z)": [0, 1, 2],
            "flow+dc+tau": [0, 1, 2, 3, 4],
            "all": list(range(7)),
        }.items():
            As = A[:, cols]
            # column scaling to typical magnitudes before SVD
            scale = np.array([1.0, 1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6])[cols]
            sv = np.linalg.svd(As * scale, compute_uv=False)
            rank = int(np.linalg.matrix_rank(As * scale, tol=sv[0] * 1e-9))
            est = {self.PARAMS[c]: bool(is_estimable(As, k))
                   for k, c in enumerate(cols)}
            out[subset_name] = {"rank": rank, "n_params": len(cols),
                                "singular_values": sv.tolist(),
                                "estimable": est}
        out["contrasts"] = {n: self.contrast_sensitivity(n) for n in CONTRASTS}
        out["lateral_gain_s_per_mps"] = {n: self.lateral_gain(n)
                                         for n in ("S", "M")}
        # spurious lateral velocity produced by a uniform 1 K temperature step
        leak = {}
        for n in ("S", "M"):
            g = self.contrast_sensitivity(n)["dc"] * dc_dT
            leak[n] = g / self.lateral_gain(n)
        out["thermal_leak_mps_per_K"] = leak
        return out


def is_estimable(A: np.ndarray, k: int, tol: float = 1e-9) -> bool:
    """Parameter k is estimable iff e_k lies in the row space of A."""
    A = np.asarray(A, float)
    # estimability is invariant to column scaling; normalise so the
    # tolerance does not depend on units (s per m/s vs s per s)
    norms = np.linalg.norm(A, axis=0)
    A = A / np.where(norms > 0, norms, 1.0)
    if norms[k] == 0:
        return False
    e = np.zeros(A.shape[1])
    e[k] = 1.0
    # project e onto row space
    Q, s, Vt = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(s > s[0] * tol)) if s.size and s[0] > 0 else 0
    V = Vt[:r].T
    proj = V @ (V.T @ e)
    return bool(np.linalg.norm(proj - e) < 1e-6)


def phase_sensitivity_table(geom: Geometry, freqs) -> np.ndarray:
    """deg of phase per m/s of lateral flow for each path x frequency."""
    a = geom.flow_matrix() @ geom.lateral_axis()   # s per m/s per path
    f = np.asarray(freqs, float)
    return np.degrees(-2 * np.pi * f[None, :] * a[:, None])
