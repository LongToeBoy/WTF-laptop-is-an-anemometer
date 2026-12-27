"""Coherent multi-carrier receiver DSP.

Signal chain per microphone and per demodulated frequency (carriers and
silent noise probes):

  x[n] (48 kHz real)
   -> complex mix with exact LO exp(-j 2 pi f n / fs), x2 gain
   -> stage-1 decimating FIR (Kaiser), 48 kHz -> 1 kHz
   -> stage-2 decimating FIR (Kaiser), 1 kHz -> 50 Hz
   -> optional complex IIR (Butterworth) for extra smoothing
   -> complex amplitude z = A exp(j phi)

The FIR stages are real anti-aliasing low-pass filters applied to the
complex baseband; they suppress the 2f mixing image, all other carriers and
out-of-band noise before each decimation (no FFT in the real-time path).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .signals import exact_phase


def kaiser_lowpass(fs, f_pass, f_stop, atten_db=90.0):
    width = (f_stop - f_pass) / (fs / 2)
    n, beta = signal.kaiserord(atten_db, width)
    n |= 1  # odd length -> integer group delay
    h = signal.firwin(n, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=fs)
    return h / h.sum()


class StreamingDecimatingFIR:
    """Multichannel FIR + downsample with persistent state.

    Input (n, C) arbitrary block sizes; output samples are produced at a
    fixed phase of the global input index so the stream is seamless.
    """

    def __init__(self, h, decim, n_channels, dtype=np.complex128):
        self.h = np.asarray(h, float)
        self.hr = self.h[::-1].copy()
        self.L = len(self.h)
        self.D = int(decim)
        self.buf = np.zeros((self.L - 1, n_channels), dtype)
        self.delay = (self.L - 1) / 2  # in input samples

    def process(self, x):
        buf = np.concatenate([self.buf, x], axis=0)
        n_out = (len(buf) - self.L) // self.D + 1
        if n_out <= 0:
            self.buf = buf
            return np.zeros((0, buf.shape[1]), buf.dtype)
        win = sliding_window_view(buf, self.L, axis=0)[: n_out * self.D: self.D]
        y = win @ self.hr          # (n_out, C)
        self.buf = buf[n_out * self.D:]
        return y


class ComplexIIR:
    def __init__(self, fs, cutoff, order, n_channels):
        self.enabled = cutoff and cutoff > 0
        if self.enabled:
            self.sos = signal.butter(order, cutoff, fs=fs, output="sos")
            self.zi = np.zeros((self.sos.shape[0], 2, n_channels), complex)
            # group delay at DC (s), for timestamp bookkeeping
            w, gd = signal.group_delay(signal.sos2tf(self.sos), w=[1e-3], fs=fs)
            self.delay_s = float(gd[0]) / fs
        else:
            self.delay_s = 0.0
        self.primed = False

    def process(self, z):
        if not self.enabled or len(z) == 0:
            return z
        if not self.primed:
            # initialise in steady state at the first value (no start-up transient)
            zi0 = signal.sosfilt_zi(self.sos)
            self.zi = zi0[:, :, None] * z[0][None, None, :]
            self.primed = True
        y, self.zi = signal.sosfilt(self.sos, z, axis=0, zi=self.zi)
        return y

    def reset(self):
        self.primed = False


class CoherentDemodulator:
    """Demodulates `freqs` (integer Hz) on every microphone channel.

    process(x, n0) with x (frames, n_mics) real, n0 the absolute sample index
    of x[0] in the *transmit* index space.  Returns (z, idx) where z has
    shape (n_out, n_mics, n_freqs) and idx the absolute input index each
    output corresponds to (corrected for FIR group delay).
    """

    def __init__(self, freqs, fs=48000, n_mics=2, d1=48, d2=20,
                 pass_hz=10.0, stop_hz=40.0, atten_db=90.0,
                 post_hz=2.0, post_order=4):
        self.freqs = [int(f) for f in freqs]
        self.fs = int(fs)
        self.n_mics = n_mics
        self.K = len(self.freqs)
        C = n_mics * self.K
        fs1 = fs / d1
        self.out_fs = fs1 / d2
        # stage 1 must keep [-pass, pass] and kill bands folding onto it
        h1 = kaiser_lowpass(fs, pass_hz, fs1 - stop_hz, atten_db)
        h2 = kaiser_lowpass(fs1, pass_hz, stop_hz, atten_db)
        self.s1 = StreamingDecimatingFIR(h1, d1, C)
        self.s2 = StreamingDecimatingFIR(h2, d2, C)
        self.post = ComplexIIR(self.out_fs, post_hz, post_order, C)
        self.d1, self.d2 = d1, d2
        self.n_in = None
        self.delay_samples = self.s1.delay + self.s2.delay * d1 + self.post.delay_s * fs
        self.n_out_total = 0
        self.taps = (len(h1), len(h2))
        # outputs before this count contain start-up (zero-history) transients
        j1 = int(np.ceil((len(h1) - 1) / d1))
        # 4th-order IIR: ~3/f_c to settle within 1e-3 of the final value
        settle_post = int(np.ceil(3.0 * self.out_fs / post_hz)) if post_hz else 0
        self.warmup_outputs = int(np.ceil((j1 + len(h2) - 1) / d2)) + settle_post

    def process(self, x, n0):
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[:, None]
        frames = x.shape[0]
        if self.n_in is None:
            self.n_in = n0
            self.first_index = n0
        lo = np.exp(-1j * exact_phase(self.freqs, n0, frames, self.fs))
        mixed = 2.0 * x[:, :, None] * lo[:, None, :]
        mixed = mixed.reshape(frames, -1)
        y1 = self.s1.process(mixed)
        y2 = self.s2.process(y1)
        y = self.post.process(y2)
        n = len(y)
        m = np.arange(self.n_out_total, self.n_out_total + n)
        idx = self.first_index + m * self.d2 * self.d1 - self.delay_samples
        self.n_out_total += n
        return y.reshape(n, self.n_mics, self.K), idx


class BlockFeatures:
    """Cheap per-block raw-signal diagnostics (worker thread, not callback)."""

    def __init__(self, fs=48000, n_mics=2, lf_band=(20.0, 400.0)):
        self.sos = signal.butter(2, lf_band, btype="band", fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2, n_mics))

    def process(self, x):
        lf, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return {
            "rms": np.sqrt(np.mean(x**2, axis=0)),
            "peak": np.max(np.abs(x), axis=0),
            "lf_rms": np.sqrt(np.mean(lf**2, axis=0)),
        }


def wrap(phi):
    return (np.asarray(phi) + np.pi) % (2 * np.pi) - np.pi


def allan_deviation(y, rate, taus=None):
    """Overlapping Allan deviation of a rate-sampled series y."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    N = len(y)
    if N < 4:
        return np.array([]), np.array([])
    if taus is None:
        m = np.unique(np.logspace(0, np.log10(max(N // 3, 1)), 40).astype(int))
    else:
        m = np.unique(np.maximum((np.asarray(taus) * rate).astype(int), 1))
    x = np.concatenate([[0], np.cumsum(y)]) / rate   # integral (phase-like)
    out_t, out_d = [], []
    for mm in m:
        if 2 * mm >= N:
            break
        tau = mm / rate
        d = x[2 * mm:] - 2 * x[mm:-mm] + x[:-2 * mm]
        avar = np.mean(d**2) / (2 * tau**2)
        out_t.append(tau)
        out_d.append(np.sqrt(avar))
    return np.array(out_t), np.array(out_d)


def spectral_density(y, rate, nperseg=None):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if nperseg is None:
        nperseg = min(len(y), 1024)
    f, p = signal.welch(y - np.mean(y), fs=rate, nperseg=nperseg)
    return f, p
