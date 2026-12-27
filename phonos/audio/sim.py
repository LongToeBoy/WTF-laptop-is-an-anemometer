"""Simulated acoustic laboratory with known ground truth.

Physical model per speaker j -> microphone m:

  rx_m(t) = mic_m * sum_j sum_c g_c * spk_j(tx_j)(t - T_lat(t) - T_c(t)) + noise

T_c is the propagation time of component c (direct, reflections via fixed
points, structure-borne).  Air-borne components use the exact moving-medium
travel time per straight segment with the instantaneous uniform flow u(t)
and sound speed c(t); localised "jets" add first-order path-integral
perturbations on chosen paths.  T_lat(t) models DAC->ADC latency, clock
drift (ppm) and xrun jumps.  Speaker and microphone responses are static
IIR filters (frequency-dependent phase).  Fractional, time-varying delays
use a 32-tap Kaiser-windowed sinc interpolator on the transmit history.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .base import AudioBackend
from ..geometry import Geometry
from .. import physics

PATHS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def _const(v):
    return lambda t: v


class Controlled:
    """Mutable time function: returns the current value (set by GUI/runner),
    optionally with a first-order lag to mimic a fan spinning up."""

    def __init__(self, value, tau_s=0.0):
        self.target = np.array(value, float)
        self.value = np.array(value, float)
        self.tau = tau_s
        self._t = None

    def set(self, value):
        self.target = np.array(value, float)

    def __call__(self, t):
        if self.tau > 0 and self._t is not None and t > self._t:
            a = 1 - np.exp(-(t - self._t) / self.tau)
            self.value = self.value + a * (self.target - self.value)
        elif self.tau <= 0:
            self.value = self.target
        self._t = t
        return self.value if self.value.ndim else float(self.value)


def controlled_scenario(fan_tau_s=0.3):
    """Scenario whose uniform flow, temperature and a 'breath' jet are live
    controls (used by the GUI simulator panel and the experiment runner)."""
    sc = Scenario(u=Controlled(np.zeros(3), fan_tau_s), dT=Controlled(0.0, 2.0))
    sc.jets = [Jet(weights=(0.6, 0.3, 0.3, 0.1), u=Controlled(np.zeros(3), 0.2),
                   dT=Controlled(0.0, 0.5))]
    sc.reflectors = [MovingReflector(gain=0.0, dL=Controlled(0.0, 0.5))]
    return sc


@dataclass
class Jet:
    """Localised disturbance: fraction w_i of path i lies inside the jet."""
    weights: tuple = (0.0, 0.0, 0.0, 0.0)
    u: object = field(default_factory=lambda: _const(np.zeros(3)))   # t -> m/s
    dT: object = field(default_factory=lambda: _const(0.0))          # t -> K


@dataclass
class MovingReflector:
    paths: tuple = (0, 1, 2, 3)
    gain: float = 0.3
    base_length: float = 0.6                  # m, total extra path
    dL: object = field(default_factory=lambda: _const(0.0))  # t -> m


@dataclass
class Scenario:
    u: object = field(default_factory=lambda: _const(np.zeros(3)))   # uniform flow
    dT: object = field(default_factory=lambda: _const(0.0))          # uniform temp change
    jets: list = field(default_factory=list)
    reflectors: list = field(default_factory=list)
    tones: list = field(default_factory=list)       # (freq, amp, t0, t1)
    xruns: list = field(default_factory=list)       # (t, samples)
    wind_noise_k: float = 2e-4                      # LF rms per (m/s)^2
    vibration: object = None                        # t -> relative gain modulation


@dataclass
class SimParams:
    geometry: Geometry = field(default_factory=Geometry)
    latency_s: float = 0.0213
    drift_ppm: float = 0.0
    noise_rms: float = 2e-4
    gains: tuple = (1.0, 0.8, 0.7, 1.0)             # direct-path gains
    reflections: list = field(default_factory=lambda: [
        # (path index, via point, gain)
        (0, [-0.05, 0.10, 0.35], 0.35), (1, [0.0, 0.12, 0.36], 0.30),
        (2, [0.0, 0.12, 0.36], 0.30), (3, [0.05, 0.10, 0.35], 0.35),
        (0, [-0.30, 0.50, 0.20], 0.15), (1, [-0.30, 0.50, 0.20], 0.15),
        (2, [0.30, 0.50, 0.20], 0.15), (3, [0.30, 0.50, 0.20], 0.15),
    ])
    structure_gain: float = 0.03
    structure_delay_s: float = 8e-5
    temp_c: float = 22.0
    rh: float = 0.4
    dac_skew_s: object = field(default_factory=lambda: _const(0.0))   # t -> s (s_L - s_R)
    adc_skew_s: object = field(default_factory=lambda: _const(0.0))   # t -> s (m2 - m1)
    seed: int = 1


class FracDelay:
    """Kaiser-windowed sinc fractional delay with a tabulated kernel.

    The kernel is tabulated at Q fractional offsets and linearly interpolated
    between entries, so the residual interpolation error is O(1/Q^2) and the
    per-sample cost is a gather plus a 32-tap dot product.
    """

    def __init__(self, taps=32, beta=8.0, Q=4096):
        self.T = taps
        self.k = np.arange(-taps // 2 + 1, taps // 2 + 1)   # -15..16
        self.Q = Q
        fr = np.arange(Q + 1) / Q
        t = fr[:, None] - self.k[None, :]
        arg = np.clip(1 - (t / (taps / 2)) ** 2, 0, None)
        self.table = np.sinc(t) * np.i0(beta * np.sqrt(arg)) / np.i0(beta)

    def __call__(self, buf, pos):
        ip = np.floor(pos).astype(np.int64)
        x = (pos - ip) * self.Q
        q = np.minimum(x.astype(np.int64), self.Q - 1)
        r = (x - q)[:, None]
        w = self.table[q] * (1 - r) + self.table[q + 1] * r
        return np.einsum("ij,ij->i", buf[ip[:, None] + self.k[None, :]], w)


class AcousticSimulator:
    """Pure function of (tx block, absolute index) -> rx block, stateful."""

    def __init__(self, params: SimParams | None = None, scenario: Scenario | None = None,
                 fs=48000):
        self.p = params or SimParams()
        self.sc = scenario or Scenario()
        self.fs = fs
        self.rng = np.random.default_rng(self.p.seed)
        self.fd = FracDelay()
        g = self.p.geometry
        self.S, self.M = g.S, g.Mi
        self.c0 = physics.speed_of_sound_cramer(self.p.temp_c, self.p.rh)
        self.dc_dT = physics.sound_speed_sensitivities(self.p.temp_c, self.p.rh)["dc_dT"]
        # components: (path, polyline points, gain, airborne)
        comps = []
        for i, (j, m) in enumerate(PATHS):
            comps.append((i, [self.S[j], self.M[m]], self.p.gains[i], True))
        for i, via, gain in self.p.reflections:
            j, m = PATHS[i]
            comps.append((i, [self.S[j], np.asarray(via, float), self.M[m]],
                          gain * self.p.gains[i], True))
        for i, (j, m) in enumerate(PATHS):
            comps.append((i, None, self.p.structure_gain, False))
        self.comps = comps
        # transducer responses (static, distinct per channel)
        self.spk_sos = [signal.butter(2, [350, 9000], "band", fs=fs, output="sos"),
                        signal.butter(2, [420, 8500], "band", fs=fs, output="sos")]
        pk1 = signal.tf2sos(*signal.iirpeak(3800, 3, fs=fs))
        self.spk_sos[0] = np.vstack([self.spk_sos[0], pk1])
        self.mic_sos = [signal.butter(1, [80, 12000], "band", fs=fs, output="sos"),
                        signal.butter(1, [100, 11000], "band", fs=fs, output="sos")]
        self.spk_zi = [np.zeros((s.shape[0], 2)) for s in self.spk_sos]
        self.mic_zi = [np.zeros((s.shape[0], 2)) for s in self.mic_sos]
        self.wind_sos = signal.butter(2, [20, 300], "band", fs=fs, output="sos")
        self.wind_zi = np.zeros((self.wind_sos.shape[0], 2, 2))
        self.hist_len = int(0.25 * fs)
        self.hist = np.zeros((self.hist_len, 2))
        self.hist_n0 = -self.hist_len           # absolute index of hist[0]
        self.xrun_offset = 0.0
        self._xr = sorted(self.sc.xruns)

    # ----------------------------------------------------------------
    def latency(self, t):
        return self.p.latency_s * (1 + 0) + self.p.drift_ppm * 1e-6 * t + self.xrun_offset

    def component_delay(self, comp, t):
        i, pts, gain, air = comp
        j, m = PATHS[i]
        lat = self.latency(t)
        skew = (0.5 if j == 0 else -0.5) * self.p.dac_skew_s(t) \
            + (0.5 if m == 1 else -0.5) * self.p.adc_skew_s(t)
        if not air:
            return lat + skew + self.p.structure_delay_s
        c = self.c0 + self.dc_dT * self.sc.dT(t)
        u = np.asarray(self.sc.u(t), float)
        T = physics.travel_time_polyline(pts, u, c)
        p = np.asarray(pts[-1]) - np.asarray(pts[0])
        L = float(np.sum(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1)))
        for jet in self.sc.jets:
            w = jet.weights[i]
            if w:
                uj = np.asarray(jet.u(t), float)
                dcj = self.dc_dT * jet.dT(t)
                T += w * (-(p @ uj) / c**2 - L * dcj / c**2)
        return lat + skew + T

    def true_path_delays(self, t):
        """Ground-truth direct-path delays (s) incl. latency, for tests."""
        return np.array([self.component_delay(self.comps[i], t) for i in range(4)])

    # ----------------------------------------------------------------
    def process(self, n0, tx):
        fs = self.fs
        frames = len(tx)
        t0, t1 = n0 / fs, (n0 + frames) / fs
        while self._xr and self._xr[0][0] <= t0:
            self.xrun_offset += self._xr.pop(0)[1] / fs
        # speaker responses
        txf = np.zeros((frames, 2))
        for j in range(2):
            y, self.spk_zi[j] = signal.sosfilt(self.spk_sos[j], tx[:, j].astype(float),
                                               zi=self.spk_zi[j])
            txf[:, j] = y
        # append to history
        self.hist = np.concatenate([self.hist[frames:], txf])
        self.hist_n0 += frames
        n = n0 + np.arange(frames)
        rx = np.zeros((frames, 2))
        vib = 1.0 if self.sc.vibration is None else 1.0 + self.sc.vibration(t0)
        for comp in self.comps:
            i, pts, gain, air = comp
            j, m = PATHS[i]
            d0 = self.component_delay(comp, t0) * fs
            d1 = self.component_delay(comp, t1) * fs
            d = d0 + (d1 - d0) * np.arange(frames) / frames
            pos = n - d - self.hist_n0
            g = gain * (vib if not air else 1.0)
            rx[:, m] += g * self.fd(self.hist[:, j], pos)
        for ref in self.sc.reflectors:
            for i in ref.paths:
                j, m = PATHS[i]
                base = self.component_delay(self.comps[i], t0)
                d0 = (base + (ref.base_length + ref.dL(t0)) / self.c0) * fs
                d1 = (base + (ref.base_length + ref.dL(t1)) / self.c0) * fs
                d = d0 + (d1 - d0) * np.arange(frames) / frames
                rx[:, m] += ref.gain * self.fd(self.hist[:, j], n - d - self.hist_n0)
        for m in range(2):
            y, self.mic_zi[m] = signal.sosfilt(self.mic_sos[m], rx[:, m], zi=self.mic_zi[m])
            rx[:, m] = y
        rx += self.p.noise_rms * self.rng.standard_normal((frames, 2))
        utot = np.linalg.norm(self.sc.u(t0)) + sum(np.linalg.norm(j.u(t0)) for j in self.sc.jets)
        if utot > 0 and self.sc.wind_noise_k > 0:
            wn, self.wind_zi = signal.sosfilt(self.wind_sos, self.rng.standard_normal((frames, 2)),
                                              axis=0, zi=self.wind_zi)
            rx += self.sc.wind_noise_k * utot**2 * wn * 3.0
        for f, a, ta, tb in self.sc.tones:
            if ta <= t0 < tb:
                rx += a * np.cos(2 * np.pi * f * n / fs)[:, None]
        return np.clip(rx, -1, 1).astype(np.float32)


class SimBackend(AudioBackend):
    """Runs the simulator either in real time (thread) or offline (step)."""
    name = "sim"

    def __init__(self, fs=48000, block=480, params=None, scenario=None, realtime=True):
        super().__init__(fs, block)
        self.sim = AcousticSimulator(params, scenario, fs)
        self.realtime = realtime
        self._thread = None

    def step(self, n_blocks=1):
        for _ in range(n_blocks):
            n0, tx = self._next_tx(self.block)
            rx = self.sim.process(n0, tx)
            st = ""
            for (t, s) in self.sim.sc.xruns:
                if n0 / self.fs <= t < (n0 + self.block) / self.fs:
                    st = "input overflow (simulated)"
                    self.xruns += 1
            self._deliver(n0, rx, tx, st)

    def _run(self):
        period = self.block / self.fs
        t_next = time.perf_counter()
        while self.running:
            self.step(1)
            t_next += period
            dt = t_next - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            elif dt < -0.5:
                t_next = time.perf_counter()

    def start(self):
        self.running = True
        if self.realtime:
            self._thread = threading.Thread(target=self._run, daemon=True, name="sim-audio")
            self._thread.start()

    def stop(self):
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def describe(self):
        d = super().describe()
        p = self.sim.p
        d.update({"latency_s": p.latency_s, "drift_ppm": p.drift_ppm,
                  "noise_rms": p.noise_rms, "c0": self.sim.c0})
        return d
