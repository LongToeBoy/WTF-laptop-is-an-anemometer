"""Excitation signal generation.

All tonal sources use the exact convention

    x[n] = a * cos(2 pi f n / fs),  f integer Hz, n absolute int64 sample index

so the phase is computed from (f*n mod fs) in integer arithmetic and never
accumulates floating-point drift, regardless of run length.  The receiver
uses the identical convention for its local oscillators.
"""
from __future__ import annotations

import threading

import numpy as np


def exact_phase(freqs, n0: int, frames: int, fs: int) -> np.ndarray:
    """2 pi (f n mod fs)/fs for n = n0..n0+frames-1, shape (frames, len(freqs))."""
    f = np.asarray(freqs, dtype=np.int64)
    n = np.int64(n0) + np.arange(frames, dtype=np.int64)
    frac = np.mod(n[:, None] * f[None, :], np.int64(fs))
    return (2.0 * np.pi / fs) * frac.astype(np.float64)


class Source:
    """Base class: render(n0, frames) -> float32 (frames, 2)."""
    fs: int = 48000
    name = "source"

    def render(self, n0: int, frames: int) -> np.ndarray:
        raise NotImplementedError

    def tx_tones(self):
        """List of (channel, freq, amplitude) currently transmitted."""
        return []


class Silence(Source):
    name = "silence"

    def __init__(self, fs=48000):
        self.fs = fs

    def render(self, n0, frames):
        return np.zeros((frames, 2), np.float32)


class MultiTone(Source):
    """Continuous phase-coherent tones per channel, with click-free level ramps."""
    name = "multitone"

    def __init__(self, left, right, level=0.05, fs=48000, ramp_s=0.05):
        self.fs = int(fs)
        self.left = [int(f) for f in left]
        self.right = [int(f) for f in right]
        self._target = float(level)
        self._level = 0.0
        self._ramp = 1.0 / max(ramp_s * fs, 1)
        self._lock = threading.Lock()

    @property
    def level(self):
        return self._target

    def set_level(self, level):
        with self._lock:
            self._target = float(np.clip(level, 0.0, 0.9))

    def per_tone_amplitude(self, ch):
        n = len(self.left if ch == 0 else self.right)
        return self._target / max(n, 1)

    def tx_tones(self):
        out = []
        for ch, fl in ((0, self.left), (1, self.right)):
            a = self.per_tone_amplitude(ch)
            out += [(ch, f, a) for f in fl]
        return out

    def render(self, n0, frames):
        out = np.zeros((frames, 2), np.float64)
        with self._lock:
            tgt = self._target
        # linear ramp toward target level (avoids clicks on volume changes)
        steps = np.arange(1, frames + 1) * self._ramp
        lev = np.where(tgt > self._level,
                       np.minimum(self._level + steps, tgt),
                       np.maximum(self._level - steps, tgt))
        self._level = float(lev[-1])
        for ch, fl in ((0, self.left), (1, self.right)):
            if not fl:
                continue
            th = exact_phase(fl, n0, frames, self.fs)
            out[:, ch] = np.cos(th).sum(axis=1) / len(fl)
        out *= lev[:, None]
        return out.astype(np.float32)

    def amplitude_at(self, n_index_level=None):
        return self._level


class SteppedSine(Source):
    """Sequence of single tones on one channel at a time (characterisation).

    schedule: list of (channel, freq_hz, n_samples).  Each step begins and
    ends with a raised-cosine ramp; the receiver discards settle time.
    """
    name = "stepped-sine"

    def __init__(self, schedule, level=0.1, fs=48000, ramp_s=0.01, start_index=0):
        self.fs = int(fs)
        self.level = float(level)
        self.schedule = [(int(c), int(f), int(n)) for c, f, n in schedule]
        self.bounds = np.cumsum([0] + [s[2] for s in self.schedule]) + start_index
        self.start = start_index
        self.ramp = int(ramp_s * fs)
        self.done = False

    def step_at(self, n):
        k = int(np.searchsorted(self.bounds, n, side="right") - 1)
        if 0 <= k < len(self.schedule):
            return k
        return None

    def render(self, n0, frames):
        out = np.zeros((frames, 2), np.float64)
        n = n0 + np.arange(frames)
        ks = np.searchsorted(self.bounds, n, side="right") - 1
        for k in np.unique(ks):
            if k < 0 or k >= len(self.schedule):
                continue
            m = ks == k
            ch, f, ln = self.schedule[k]
            nn = n[m]
            rel = nn - self.bounds[k]
            env = np.ones(len(nn))
            if self.ramp > 0:
                up = rel < self.ramp
                env[up] = 0.5 - 0.5 * np.cos(np.pi * rel[up] / self.ramp)
                dn = rel > ln - self.ramp
                env[dn] = 0.5 - 0.5 * np.cos(np.pi * (ln - rel[dn]) / self.ramp)
            th = exact_phase([f], nn[0], len(nn), self.fs)[:, 0]
            out[m, ch] = self.level * env * np.cos(th)
        if n[-1] >= self.bounds[-1]:
            self.done = True
        return out.astype(np.float32)


def exp_sweep(f1, f2, duration, fs=48000, fade_s=0.02):
    """Farina exponential sine sweep and its inverse filter."""
    T = duration
    n = int(T * fs)
    t = np.arange(n) / fs
    R = np.log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * T / R * (np.exp(t * R / T) - 1.0))
    fade = int(fade_s * fs)
    w = np.ones(n)
    w[:fade] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    w[-fade:] = w[:fade][::-1]
    x *= w
    # inverse: time-reversed, amplitude-compensated by -6 dB/oct
    inv = x[::-1] * np.exp(-t * R / T)
    # normalise so that x * inv has unit peak in band
    X = np.fft.rfft(x, 2 * n)
    I = np.fft.rfft(inv, 2 * n)
    f = np.fft.rfftfreq(2 * n, 1 / fs)
    band = (f > f1 * 1.5) & (f < f2 / 1.5)
    g = np.median(np.abs(X * I)[band])
    return x, inv / g


def linear_chirp(f1, f2, duration, fs=48000):
    t = np.arange(int(duration * fs)) / fs
    k = (f2 - f1) / duration
    return np.cos(2 * np.pi * (f1 * t + 0.5 * k * t**2))


def mls(order: int = 14, seed: int = 1) -> np.ndarray:
    """Maximum-length sequence (+/-1) via scipy if available."""
    from scipy.signal import max_len_seq
    seq, _ = max_len_seq(order, state=np.ones(order, int) * seed % 2 | 1)
    return 2.0 * seq - 1.0


class BufferSource(Source):
    """Plays a precomputed (n, 2) buffer once, then silence."""
    name = "buffer"

    def __init__(self, buffer, fs=48000, start_index=0):
        self.buf = np.asarray(buffer, np.float32)
        if self.buf.ndim == 1:
            self.buf = np.column_stack([self.buf, np.zeros_like(self.buf)])
        self.fs = fs
        self.start = start_index
        self.done = False

    def render(self, n0, frames):
        out = np.zeros((frames, 2), np.float32)
        a = n0 - self.start
        lo = max(a, 0)
        hi = min(a + frames, len(self.buf))
        if hi > lo:
            out[lo - a:hi - a] = self.buf[lo:hi]
        if a + frames >= len(self.buf):
            self.done = True
        return out
