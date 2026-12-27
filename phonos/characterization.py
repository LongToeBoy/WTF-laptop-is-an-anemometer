"""Automated acoustic channel characterisation.

Stages (one speaker at a time unless noted):
  1. Exponential sine sweep (Farina) per speaker -> impulse responses for
     both microphones, bulk DAC->ADC latency, arrival structure
     (structure-borne vs air-borne), TDOA geometry check, harmonic distortion.
  2. Stepped sine per speaker on a frequency grid -> complex H(f) for both
     mics, SNR (from adjacent silent probe bins), short-term phase stability,
     coherence, THD, group delay (after bulk-latency removal), notches.
  3. Superposition test at a few frequencies: both speakers at once must give
     H_L + H_R (detects channel mixing by audio "enhancements", crosstalk,
     nonlinearity).
  4. Stability run: candidate carriers transmitted simultaneously for T s;
     phase time series -> drift and Allan deviation of delay.
  5. Carrier selection scoring.

The whole TX sequence of stages 1-3 is one precomputed buffer whose sample
indices are absolute, so the analysis is deterministic and can be re-run
offline from a recording.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .signals import exact_phase, exp_sweep
from .dsp import allan_deviation
from .config import CarrierPlan


@dataclass
class CharPlan:
    fs: int = 48000
    f_min: float = 300.0
    f_max: float = 9000.0
    step_hz: float = 100.0
    dwell_s: float = 0.40
    settle_s: float = 0.15
    level: float = 0.10
    sweep_s: float = 2.0
    sweep_f1: float = 100.0
    sweep_f2: float = 16000.0
    sweep_gap_s: float = 0.6
    superpos_freqs: tuple = (1000, 2500, 4000, 6000)
    stability_s: float = 30.0
    n_candidates: int = 6

    def grid(self):
        return np.arange(self.f_min, self.f_max + 0.5, self.step_hz).astype(int)


@dataclass
class Segment:
    kind: str           # "sweep" | "sine" | "superpos" | "gap"
    start: int          # absolute index
    length: int
    channel: int = -1   # 0 L, 1 R, 2 both
    freq: int = 0


def build_sequence(plan: CharPlan, start_index: int):
    """Return (tx buffer (n,2), list[Segment], sweep inverse filter)."""
    fs = plan.fs
    segs = []
    chunks = []
    n = start_index

    def add(kind, buf, ch=-1, f=0):
        nonlocal n
        segs.append(Segment(kind, n, len(buf), ch, f))
        chunks.append(buf)
        n += len(buf)

    gap = np.zeros((int(plan.sweep_gap_s * fs), 2), np.float32)
    add("gap", gap)
    x, inv = exp_sweep(plan.sweep_f1, plan.sweep_f2, plan.sweep_s, fs)
    for ch in (0, 1):
        b = np.zeros((len(x), 2), np.float32)
        b[:, ch] = plan.level * x
        add("sweep", b, ch)
        add("gap", gap)
    nd = int(plan.dwell_s * fs)
    ramp = int(0.01 * fs)
    env = np.ones(nd)
    env[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    env[-ramp:] = env[:ramp][::-1]
    for ch in (0, 1):
        for f in plan.grid():
            th = exact_phase([f], n, nd, fs)[:, 0]
            b = np.zeros((nd, 2), np.float32)
            b[:, ch] = plan.level * env * np.cos(th)
            add("sine", b, ch, int(f))
    for f in plan.superpos_freqs:
        for ch in (0, 1, 2):
            th = exact_phase([f], n, nd, fs)[:, 0]
            b = np.zeros((nd, 2), np.float32)
            s = plan.level * env * np.cos(th)
            if ch in (0, 2):
                b[:, 0] = s
            if ch in (1, 2):
                b[:, 1] = s
            add("superpos", b, ch, int(f))
    add("gap", gap)
    return np.concatenate(chunks), segs, inv


# -------------------------------------------------------------- analysis
def _bh4(n):
    return signal.windows.blackmanharris(n, sym=False)


def tone_estimate(x, n0, f, fs, nsub=8):
    """Windowed coherent estimate of a tone in x (n, mics) at absolute index n0.

    Returns H (mics,) complex amplitude, per-subsegment H (nsub, mics).
    """
    n = len(x)
    lo = np.exp(-1j * exact_phase([int(f)], n0, n, fs)[:, 0])
    w = _bh4(n)
    H = 2 * (w[:, None] * x * lo[:, None]).sum(0) / w.sum()
    m = n // nsub
    subs = []
    ws = _bh4(m)
    for k in range(nsub):
        seg = slice(k * m, (k + 1) * m)
        subs.append(2 * (ws[:, None] * x[seg] * lo[seg, None]).sum(0) / ws.sum())
    return H, np.array(subs)


def noise_estimate(x, n0, f, fs, offsets=(-45, -35, 35, 45)):
    """Mean complex-amplitude power at silent bins near f, same window."""
    p = []
    for o in offsets:
        H, _ = tone_estimate(x, n0, f + o, fs, nsub=1)
        p.append(np.abs(H) ** 2)
    return np.mean(p, axis=0)


@dataclass
class CharResult:
    freqs: np.ndarray = None                 # (F,)
    H: np.ndarray = None                     # (2 spk, F, 2 mic) complex, latency removed
    H_raw: np.ndarray = None                 # with latency
    snr_db: np.ndarray = None                # (2, F, 2)
    phase_std: np.ndarray = None             # rad (2, F, 2)
    coherence: np.ndarray = None             # (2, F, 2)
    thd_db: np.ndarray = None                # (2, F, 2)
    group_delay: np.ndarray = None           # s (2, F, 2), bulk removed
    noise_psd: np.ndarray = None             # complex-amplitude noise power (2,F,2)
    notch: np.ndarray = None                 # bool (2, F, 2)
    bulk_latency_s: float = np.nan
    ir: np.ndarray = None                    # (2 spk, n, 2 mic)
    ir_fs: int = 48000
    ir_t0_index: int = 0
    arrivals: dict = field(default_factory=dict)
    superposition: list = field(default_factory=list)
    stability: dict = field(default_factory=dict)
    recommended: CarrierPlan | None = None
    scores: np.ndarray = None
    notes: list = field(default_factory=list)


def analyze_sweeps(rx_get, segs, inv, plan: CharPlan, res: CharResult, geom=None):
    fs = plan.fs
    sweeps = [s for s in segs if s.kind == "sweep"]
    irs = []
    for s in sweeps:
        tail = int(0.5 * fs)
        y = rx_get(s.start, s.length + tail)           # (n, 2)
        nfft = 1 << int(np.ceil(np.log2(len(y) + len(inv))))
        Y = np.fft.rfft(y, nfft, axis=0)
        I = np.fft.rfft(inv, nfft)
        h = np.fft.irfft(Y * I[:, None], nfft, axis=0)
        # linear IR starts at lag len(inv)-1
        h = h[len(inv) - 1: len(inv) - 1 + tail]
        irs.append(h)
    ir = np.stack(irs)                                  # (2, n, 2)
    res.ir = ir
    res.ir_fs = fs
    env = np.abs(signal.hilbert(ir, axis=1))
    pk = env.argmax(axis=1)                              # (2, 2)
    # sub-sample peak (parabolic on envelope)
    sub = np.zeros_like(pk, dtype=float)
    for j in range(2):
        for m in range(2):
            k = pk[j, m]
            if 0 < k < env.shape[1] - 1:
                a, b, c = env[j, k - 1, m], env[j, k, m], env[j, k + 1, m]
                d = (a - 2 * b + c)
                sub[j, m] = k + (0.5 * (a - c) / d if d != 0 else 0)
            else:
                sub[j, m] = k
    t_pk = sub / fs
    res.bulk_latency_s = float(np.min(t_pk))
    arr = {"peak_s": t_pk.tolist()}
    # earliest significant arrival (-20 dB of peak) - structure-borne candidate
    first = np.zeros((2, 2))
    for j in range(2):
        for m in range(2):
            e = env[j, :, m]
            thr = 0.1 * e.max()
            first[j, m] = np.argmax(e > thr) / fs
    arr["first_arrival_s"] = first.tolist()
    arr["tdoa_mic_s"] = (t_pk[:, 1] - t_pk[:, 0]).tolist()          # per speaker: M2 - M1
    arr["tdoa_spk_s"] = (t_pk[1, :] - t_pk[0, :]).tolist()          # per mic: R - L
    if geom is not None:
        S, M = geom.S, geom.Mi
        c = geom.c
        d = np.array([[np.linalg.norm(M[m] - S[j]) for m in range(2)] for j in range(2)])
        arr["pred_tdoa_mic_s"] = ((d[:, 1] - d[:, 0]) / c).tolist()
        arr["pred_tdoa_spk_s"] = ((d[1, :] - d[0, :]) / c).tolist()
        arr["pred_direct_s"] = (d / c).tolist()
    res.arrivals = arr


def analyze_sines(rx_get, segs, plan: CharPlan, res: CharResult):
    fs = plan.fs
    freqs = plan.grid()
    F = len(freqs)
    shape = (2, F, 2)
    H = np.zeros(shape, complex)
    snr = np.zeros(shape)
    pstd = np.zeros(shape)
    coh = np.zeros(shape)
    thd = np.zeros(shape)
    npsd = np.zeros(shape)
    settle = int(plan.settle_s * fs)
    tail = int(0.02 * fs)
    fidx = {int(f): i for i, f in enumerate(freqs)}
    for s in segs:
        if s.kind != "sine":
            continue
        a = s.start + settle
        n = s.length - settle - tail
        x = rx_get(a, n)
        Hs, subs = tone_estimate(x, a, s.freq, fs)
        nz = noise_estimate(x, a, s.freq, fs)
        i = fidx[s.freq]
        j = s.channel
        H[j, i] = Hs / plan.level
        npsd[j, i] = nz / plan.level**2
        snr[j, i] = 10 * np.log10(np.abs(Hs) ** 2 / np.maximum(nz, 1e-30))
        rel = subs / Hs[None, :]
        pstd[j, i] = np.std(np.angle(rel), axis=0)
        coh[j, i] = np.abs(subs.mean(0)) ** 2 / np.mean(np.abs(subs) ** 2, axis=0)
        hp = 0
        for h in (2, 3, 4, 5):
            if h * s.freq < fs / 2 - 500:
                Hh, _ = tone_estimate(x, a, h * s.freq, fs, nsub=1)
                hp = hp + np.abs(Hh) ** 2
        thd[j, i] = 10 * np.log10(np.maximum(hp, 1e-30) / np.abs(Hs) ** 2)
    res.freqs = freqs
    res.H_raw = H
    lat = res.bulk_latency_s if np.isfinite(res.bulk_latency_s) else 0.0
    Hc = H * np.exp(2j * np.pi * freqs[None, :, None] * lat)
    res.H = Hc
    ph = np.unwrap(np.angle(Hc), axis=1)
    gd = -np.gradient(ph, 2 * np.pi * freqs, axis=1)
    res.group_delay = gd
    res.snr_db, res.phase_std, res.coherence, res.thd_db, res.noise_psd = snr, pstd, coh, thd, npsd
    # notches: magnitude below 0.4 x local median (+-5 points)
    mag = np.abs(Hc)
    med = np.zeros_like(mag)
    for i in range(F):
        lo, hi = max(0, i - 5), min(F, i + 6)
        med[:, i] = np.median(mag[:, lo:hi], axis=1)
    res.notch = mag < 0.4 * med
    if lat == 0.0:
        res.notes.append("bulk latency unknown: group delay includes it")


def analyze_superposition(rx_get, segs, plan: CharPlan, res: CharResult):
    fs = plan.fs
    settle = int(plan.settle_s * fs)
    tail = int(0.02 * fs)
    by_f = {}
    for s in segs:
        if s.kind != "superpos":
            continue
        a = s.start + settle
        x = rx_get(a, s.length - settle - tail)
        Hs, _ = tone_estimate(x, a, s.freq, fs)
        by_f.setdefault(s.freq, {})[s.channel] = Hs / plan.level
    out = []
    for f, d in sorted(by_f.items()):
        if all(k in d for k in (0, 1, 2)):
            pred = d[0] + d[1]
            err = np.abs(d[2] - pred) / np.maximum(np.abs(pred), 1e-12)
            out.append({"freq": f, "rel_error": err.tolist(),
                        "H_L": d[0].tolist(), "H_R": d[1].tolist()})
    res.superposition = out
    bad = [o for o in out if max(o["rel_error"]) > 0.05]
    if bad:
        res.notes.append("superposition violated (>5 %) at "
                         + ", ".join(str(o["freq"]) for o in bad)
                         + " Hz: check that audio enhancements / spatial sound are off")


def score_frequencies(res: CharResult, f_lo=1500.0, f_hi=8000.0, min_snr_db=25.0):
    """Expected delay noise (s) per speaker and frequency, worst mic, with
    penalties.  Lower is better; inf = unusable."""
    f = res.freqs.astype(float)
    snr_lin = 10 ** (res.snr_db / 10)
    sig_phi_noise = np.sqrt(1 / (2 * np.maximum(snr_lin, 1e-12)))
    sig_phi = np.maximum(sig_phi_noise, res.phase_std)       # includes jitter/drift
    sig_tau = sig_phi / (2 * np.pi * f[None, :, None])
    pen = np.ones_like(sig_tau)
    pen[res.notch] *= 10.0
    gd = res.group_delay
    med_gd = np.nanmedian(gd, axis=1, keepdims=True)
    # strong group-delay anomaly = steep phase slope = near interference null
    pen *= 1.0 + np.clip(np.abs(gd - med_gd) / 2e-4, 0, 20)
    pen[res.coherence < 0.98] *= 5.0
    pen[res.thd_db > -30] *= 3.0
    s = sig_tau * pen
    s[res.snr_db < min_snr_db] = np.inf
    worst = s.max(axis=2)                                     # (2, F)
    band = (f >= f_lo) & (f <= f_hi)
    worst[:, ~band] = np.inf
    return worst


def select_carriers(res: CharResult, k=3, min_sep=300.0, plan_fs=48000,
                    f_lo=1500.0, f_hi=8000.0, pair_max_sep=600.0):
    """Greedy selection of k carriers per speaker, then silent probes.

    Speaker carriers are chosen in pairs (L f_a, R f_b) with |f_a-f_b| <=
    pair_max_sep so that frequency-dependent transducer drift affects the
    speaker-baseline contrast similarly on both sides.
    """
    score = score_frequencies(res, f_lo, f_hi)
    res.scores = score
    f = res.freqs.astype(int)
    used = []
    left, right = [], []
    cand = []
    for a in range(len(f)):
        for b in range(len(f)):
            if a != b and abs(f[a] - f[b]) <= pair_max_sep and abs(f[a] - f[b]) >= 50:
                c = max(score[0, a], score[1, b])
                if np.isfinite(c):
                    cand.append((c, f[a], f[b]))
    cand.sort()
    for c, fa, fb in cand:
        if len(left) >= k:
            break
        if all(abs(fa - u) >= min_sep and abs(fb - u) >= min_sep for u in used):
            trial = CarrierPlan(left + [int(fa)], right + [int(fb)], [], 0.05)
            try:
                trial.validate(plan_fs)
            except ValueError:
                continue
            left.append(int(fa))
            right.append(int(fb))
            used += [fa, fb]
    if len(left) < 1:
        res.notes.append("no usable carrier pair found")
        return None
    # probes: silent frequencies near each carrier pair, not on any product
    probes = []
    for fa, fb in zip(left, right):
        for off in (150, -150, 200, -200, 250, -250, 120, -120):
            p = int(round((min(fa, fb) + max(fa, fb)) / 2 + off))
            trial = CarrierPlan(left, right, probes + [p], 0.05)
            try:
                trial.validate(plan_fs)
                probes.append(p)
                break
            except ValueError:
                continue
    rec = CarrierPlan(sorted(left), [r for _, r in sorted(zip(left, right))], sorted(probes), 0.05)
    rec.validate(plan_fs)
    res.recommended = rec
    return rec


def analyze_stability(z_series, freqs, rate, long_tau=None):
    """z_series: (T, ...) complex; returns per-channel drift (s/s), detrended
    delay std (s) and two-sample deviation of delay at 1 s and long_tau."""
    ph = np.unwrap(np.angle(z_series / z_series[:1]), axis=0)
    f = np.asarray(freqs, float)
    tau = -ph / (2 * np.pi * f[None, ...])
    t = np.arange(len(tau)) / rate
    if long_tau is None:
        long_tau = max(1.0, t[-1] / 4) if len(t) else 1.0
    out = {"drift_s_per_s": [], "std_s": [], "adev_1s": [], "adev_long": [],
           "long_tau_s": []}
    for idx in np.ndindex(tau.shape[1:]):
        y = tau[(slice(None),) + idx]
        p = np.polyfit(t, y, 1)
        out["drift_s_per_s"].append(float(p[0]))
        out["std_s"].append(float(np.std(y - np.polyval(p, t))))
        # two-sample (Allan-type) deviation of block-averaged delay
        out["adev_1s"].append(float(two_sample_dev(y, rate, 1.0)))
        out["adev_long"].append(float(two_sample_dev(y, rate, long_tau)))
        out["long_tau_s"].append(float(long_tau))
    return out


def two_sample_dev(y, rate, tau):
    """sqrt(0.5 <(ybar_{k+1} - ybar_k)^2>) of block means of length tau."""
    m = int(round(tau * rate))
    if m < 1 or len(y) < 2 * m:
        return np.nan
    n = len(y) // m
    yb = np.asarray(y[: n * m]).reshape(n, m).mean(1)
    return np.sqrt(0.5 * np.mean(np.diff(yb) ** 2))


class Characterizer:
    """Runs the characterisation through an Engine (raw-block consumer).

    Usage: ch = Characterizer(engine, plan); ch.start(); ... ch.done -> ch.result
    """

    def __init__(self, engine, plan: CharPlan | None = None):
        self.engine = engine
        self.plan = plan or CharPlan(fs=engine.fs)
        self.result = None
        self.done = False
        self.progress = 0.0
        self.stage = "idle"
        self._cap = None

    def start(self):
        from .signals import BufferSource
        be = self.engine.backend
        start = be.n + 2 * be.block                 # next block boundary + margin
        start -= start % be.block
        tx, segs, inv = build_sequence(self.plan, start)
        self.tx, self.segs, self.inv = tx, segs, inv
        self.start_index = start
        self.end_index = start + len(tx) + int(0.6 * self.plan.fs)
        self.rx = np.zeros((self.end_index - start, 2), np.float32)
        self.prev_mode = self.engine.mode
        self.engine.mode = "characterize"
        self.engine.raw_consumers.append(self._consume)
        be.set_source(BufferSource(tx, self.plan.fs, start))
        self.stage = "sweep+stepped sine"
        self.engine.log(f"characterisation started: {len(tx) / self.plan.fs:.0f} s of excitation")

    def _consume(self, n0, rx, tx, status):
        a = max(n0, self.start_index)
        b = min(n0 + len(rx), self.end_index)
        if b > a:
            self.rx[a - self.start_index:b - self.start_index] = rx[a - n0:b - n0]
        self.progress = float(np.clip((n0 - self.start_index) / (self.end_index - self.start_index), 0, 1))
        if status:
            self.engine.log(f"characterisation: audio glitch at {n0} ({status}); results near it are suspect")
        if n0 + len(rx) >= self.end_index:
            self.engine.raw_consumers.remove(self._consume)
            self._finish()

    def rx_get(self, a, n):
        i = a - self.start_index
        return self.rx[i:i + n].astype(float)

    def _finish(self):
        res = CharResult()
        geom = self.engine.cfg.geometry
        analyze_sweeps(self.rx_get, self.segs, self.inv, self.plan, res, geom)
        analyze_sines(self.rx_get, self.segs, self.plan, res)
        analyze_superposition(self.rx_get, self.segs, self.plan, res)
        self.result = res
        if self.plan.stability_s > 0:
            self._start_stability(res)
        else:
            self._complete()

    # ---- stage 4: simultaneous candidate tones, long(er)-term stability
    def _start_stability(self, res):
        from .signals import MultiTone
        score = score_frequencies(res)
        f = res.freqs.astype(int)
        cands = []
        for j in (0, 1):
            order = np.argsort(score[j])
            chosen = []
            for i in order:
                if not np.isfinite(score[j, i]) or len(chosen) >= self.plan.n_candidates:
                    break
                if all(abs(f[i] - c) >= 150 for c in chosen + [x for l in cands for x in l]):
                    chosen.append(int(f[i]))
            cands.append(sorted(chosen))
        if not cands[0] or not cands[1]:
            res.notes.append("stability stage skipped: no candidates")
            self._complete()
            return
        self.cands = cands
        be = self.engine.backend
        start = be.n + 2 * be.block
        start -= start % be.block
        self.st_start = start
        self.st_settle = int(1.0 * self.plan.fs)
        self.st_end = start + self.st_settle + int(self.plan.stability_s * self.plan.fs)
        freqs = cands[0] + cands[1]
        self.st_demod = __import__("phonos.dsp", fromlist=["CoherentDemodulator"]).CoherentDemodulator(
            freqs, self.plan.fs, 2, post_hz=0.0)
        self.st_z = []
        self.st_src = MultiTone(cands[0], cands[1], self.plan.level, self.plan.fs)
        be.set_source(self.st_src)
        self.stage = "stability"
        self.engine.raw_consumers.append(self._consume_stability)
        self.engine.log(f"characterisation stability run: L={cands[0]} R={cands[1]}, "
                        f"{self.plan.stability_s:.0f} s - keep air and surroundings still")

    def _consume_stability(self, n0, rx, tx, status):
        if n0 < self.st_start:
            return
        z, idx = self.st_demod.process(rx.astype(float), n0)
        keep = idx >= self.st_start + self.st_settle
        if keep.any():
            self.st_z.append(z[keep])
        self.progress = float(np.clip((n0 - self.st_start) / (self.st_end - self.st_start), 0, 1))
        if n0 + len(rx) >= self.st_end:
            self.engine.raw_consumers.remove(self._consume_stability)
            res = self.result
            z = np.concatenate(self.st_z)                       # (T, mics, F)
            nL = len(self.cands[0])
            # arrange to (T, speaker, freq-in-speaker, mic) using each speaker's own tones
            out = {}
            for j, fl in enumerate(self.cands):
                cols = list(range(nL)) if j == 0 else list(range(nL, nL + len(fl)))
                zz = np.transpose(z[:, :, cols], (0, 2, 1))       # (T, F, mics)
                st = analyze_stability(zz, np.array(fl)[:, None] * np.ones((1, 2)),
                                       self.st_demod.out_fs)
                out[["L", "R"][j]] = {"freqs": fl, **{k: np.array(v).reshape(len(fl), 2).tolist()
                                                     for k, v in st.items()}}
            res.stability = out
            # fold long-term stability into the short-term phase std used by scoring
            for j, key in enumerate(("L", "R")):
                for q, fq in enumerate(out[key]["freqs"]):
                    i = int(np.where(res.freqs == fq)[0][0])
                    std_tau = np.fmax(np.array(out[key]["adev_1s"][q]),
                                      np.array(out[key]["adev_long"][q]))
                    res.phase_std[j, i] = np.maximum(res.phase_std[j, i],
                                                     2 * np.pi * fq * np.nan_to_num(std_tau))
            self._complete()

    def _complete(self):
        res = self.result
        select_carriers(res, k=len(self.engine.left))
        self.engine.mode = "measure"
        self.engine.backend.set_source(self.engine.source)
        from .engine import Calibration
        self.engine.cal = Calibration()
        self.engine.tracker = None
        self.engine.log("characterisation finished; zero calibration cleared"
                        + (f"; recommended L={res.recommended.left} R={res.recommended.right} "
                           f"probes={res.recommended.probes}" if res.recommended else ""))
        self.stage = "done"
        self.progress = 1.0
        self.done = True


def save_result(res: CharResult, path):
    d = {}
    for k, v in res.__dict__.items():
        if isinstance(v, np.ndarray):
            if np.iscomplexobj(v):
                d[k + "__re"] = v.real
                d[k + "__im"] = v.imag
            else:
                d[k] = v
    import json
    meta = {"bulk_latency_s": res.bulk_latency_s, "arrivals": res.arrivals,
            "superposition": res.superposition, "notes": res.notes,
            "stability": res.stability, "ir_fs": int(res.ir_fs), "ir_t0_index": int(res.ir_t0_index),
            "recommended": None if res.recommended is None else res.recommended.__dict__}
    np.savez_compressed(path, meta=json.dumps(
        meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), **d)


def load_result(path) -> CharResult:
    """Inverse of save_result."""
    import json
    z = np.load(path, allow_pickle=False)
    res = CharResult()
    for k in z.files:
        if k == "meta" or k.endswith("__im"):
            continue
        if k.endswith("__re"):
            b = k[:-4]
            setattr(res, b, z[k] + 1j * z[b + "__im"])
        else:
            v = z[k]
            setattr(res, k, v.item() if v.ndim == 0 else v)
    meta = json.loads(str(z["meta"]))
    res.bulk_latency_s = meta["bulk_latency_s"]
    res.arrivals = meta["arrivals"]
    res.superposition = meta["superposition"]
    res.notes = meta["notes"]
    res.stability = meta.get("stability", {})
    res.ir_fs = meta.get("ir_fs", res.ir_fs)
    res.ir_t0_index = meta.get("ir_t0_index", res.ir_t0_index)
    if meta["recommended"] is not None:
        res.recommended = CarrierPlan(**meta["recommended"])
    return res
