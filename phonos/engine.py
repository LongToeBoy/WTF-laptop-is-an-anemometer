"""Measurement engine: audio backend -> coherent receiver -> phase tracking
-> multicarrier delay fits -> statistical estimator -> history.

Threading model
  audio thread : backend callback -> BlockQueue.push (deque append, O(1))
  worker thread: Engine._worker pops blocks and runs all DSP
  GUI thread   : reads Engine.history snapshots (lock-protected copies)
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np

from .config import AppConfig
from .dsp import CoherentDemodulator, BlockFeatures, wrap
from .estimation import VelocityEstimator, KalmanSmoother, reason_flags
from .history import History
from .phase import PhaseTracker, fit_delay, repair_ambiguity, apply_repair
from .signals import MultiTone
from . import physics

PATHS = [(0, 0), (0, 1), (1, 0), (1, 1)]


class BlockQueue:
    def __init__(self, maxlen=2000):
        self.q = collections.deque(maxlen=maxlen)
        self.dropped = 0

    def push(self, n0, rx, tx, status):
        if len(self.q) == self.q.maxlen:
            self.dropped += 1
        self.q.append((n0, rx, tx, status))

    def pop(self):
        try:
            return self.q.popleft()
        except IndexError:
            return None


def _grid_hz(f):
    """Largest common frequency grid (Hz) of integer-valued carriers, or 0."""
    fi = np.round(np.asarray(f, float).ravel()).astype(np.int64)
    if not np.allclose(fi, np.asarray(f, float).ravel()):
        return 0
    return int(np.gcd.reduce(fi))


class Calibration:
    """Zero-flow reference: H0 per (path, carrier), measured delay covariance."""

    def __init__(self):
        self.H0 = None
        self.R = None                   # 4x4 measured covariance of dtau (s^2)
        self.sigma_theory = None        # per-path theoretical sigma at calibration
        self.noise0 = None              # probe noise power per mic/probe
        self.n = 0
        self.t = None
        self.mean_dtau_drift = None     # s/s during calibration (linear trend)

    @property
    def done(self):
        return self.H0 is not None

    def to_dict(self):
        if not self.done:
            return {}
        return {"H0_re": self.H0.real.tolist(), "H0_im": self.H0.imag.tolist(),
                "R": None if self.R is None else self.R.tolist(),
                "sigma_theory": None if self.sigma_theory is None else self.sigma_theory.tolist(),
                "n": self.n, "t": self.t}


class Engine:
    def __init__(self, cfg: AppConfig, backend, autostart_worker=True):
        self.cfg = cfg
        self.backend = backend
        self.fs = cfg.audio.fs
        self.queue = BlockQueue()
        backend.on_block = self.queue.push
        self.raw_consumers = []         # callables(n0, rx, tx, status) in worker thread
        self.history = History(capacity=50 * 3600)
        self.events = []                # (t, text)
        self.lock = threading.RLock()     # guards pipeline state vs. reconfiguration
        self.latest_block = None
        self.mode = "measure"
        self._cal_request = None
        self._stop = threading.Event()
        self._thread = None
        self.autostart_worker = autostart_worker
        self.set_carriers(cfg.carriers)

    # ------------------------------------------------------------------ setup
    def set_carriers(self, plan):
        with self.lock:
            self._set_carriers(plan)

    def _set_carriers(self, plan):
        warnings = plan.validate(self.fs)
        for w in warnings:
            self.log(f"carrier plan warning: {w}")
        self.cfg.carriers = plan
        rc = self.cfg.receiver
        self.left = [int(f) for f in plan.left]
        self.right = [int(f) for f in plan.right]
        self.probes = [int(f) for f in plan.probes]
        self.freqs = self.left + self.right + self.probes
        self.source = MultiTone(self.left, self.right, plan.level, self.fs)
        self.demod = CoherentDemodulator(self.freqs, self.fs, 2, rc.stage1_decim,
                                         rc.stage2_decim, rc.stage2_pass_hz,
                                         rc.stage2_stop_hz, rc.stopband_db,
                                         rc.post_filter_hz, rc.post_filter_order)
        self.out_fs = self.demod.out_fs
        self.features = BlockFeatures(self.fs)
        # channel map: path i -> list of (mic, column, freq, tone amplitude)
        self.K = max(len(self.left), len(self.right))
        if len(self.left) != len(self.right):
            raise ValueError("use the same number of carriers on each speaker")
        self.path_freqs = np.array([self.left if j == 0 else self.right for j, m in PATHS], float)
        nL = len(self.left)
        self.cols = np.array([[(j * nL + k) for k in range(self.K)] for j, m in PATHS])
        self.mics = np.array([m for j, m in PATHS])
        self.probe_cols = np.arange(2 * nL, len(self.freqs))
        self._build_estimator()
        self.cal = Calibration()
        self.tracker = None
        self.noise_pow = None
        self.n_out = 0
        self.last_status_t = -1e9
        self.timing_event = None
        self.latency_jump_samples = 0
        # history is kept across carrier changes (recordings/protocols span them)
        self.log(f"carriers: L {self.left} R {self.right} probes {self.probes}")
        if hasattr(self, "backend") and self.backend is not None and self.mode == "measure":
            self.backend.set_source(self.source)

    def _build_estimator(self):
        ec = self.cfg.estimator
        # sound speed for the sensitivity model from the configured air state
        self.cfg.geometry.c = physics.speed_of_sound_cramer(ec.temp_c, ec.rh)
        self.estimator = VelocityEstimator(self.cfg.geometry, ec.chi2_p_min, ec.max_sigma_mps,
                                           ec.temp_c, ec.rh, ec.gain_uncertainty,
                                           ec.gain_S, ec.gain_M, ec.model,
                                           ec.scalar_vector_s_per_K)
        for n in self.estimator.notes:
            self.log("estimator: " + n)
        self.kalman = KalmanSmoother(self.estimator.A, ec.kalman_q_mps2_per_s)

    def set_geometry(self, geom):
        with self.lock:
            self.cfg.geometry = geom
            self._build_estimator()
        self.log("geometry updated (calibration kept: geometry does not affect phases)")

    def tone_amplitudes(self):
        return np.array([[self.source.per_tone_amplitude(j)] * self.K for j, m in PATHS])

    def log(self, text):
        t = self.backend.n / self.fs if self.backend is not None else 0.0
        self.events.append((t, text))

    # ------------------------------------------------------------- lifecycle
    def start(self):
        self.backend.set_source(self.source)
        self.backend.start()
        if self.autostart_worker:
            self._stop.clear()
            self._thread = threading.Thread(target=self._worker, daemon=True, name="phonos-dsp")
            self._thread.start()

    def stop(self):
        self.backend.stop()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _worker(self):
        while not self._stop.is_set():
            if not self.process_pending():
                time.sleep(0.002)

    def process_pending(self, max_blocks=200):
        did = False
        for _ in range(max_blocks):
            item = self.queue.pop()
            if item is None:
                break
            with self.lock:
                self._process_block(*item)
            did = True
        return did

    def request_calibration(self, seconds=5.0):
        self._cal_request = {"n": int(seconds * self.out_fs), "H": [], "noise": []}
        self.log(f"calibration requested ({seconds:.1f} s) - keep air still")

    # -------------------------------------------------------------- pipeline
    def _process_block(self, n0, rx, tx, status):
        for c in list(self.raw_consumers):
            try:
                c(n0, rx, tx, status)
            except Exception as e:  # never let a consumer kill the worker
                self.log(f"consumer error: {e!r}")
                self.raw_consumers.remove(c)
        feats = self.features.process(rx.astype(float))
        self.latest_block = (n0, tx, rx, status, feats)
        t = n0 / self.fs
        if status:
            self.last_status_t = t
            self.log(f"audio status: {status}")
            if self.cal.done:
                self._begin_timing_event()
            if self._cal_request is not None and self._cal_request["H"]:
                # a latency jump inside the window would mix two phase states into H0
                self._cal_request["H"].clear()
                self._cal_request["noise"].clear()
                self._cal_request.pop("sigma", None)
                self.log("calibration restarted: audio glitch during the window")
        if self.mode != "measure":
            return
        z, idx = self.demod.process(rx, n0)
        for r in range(len(z)):
            self._process_sample(z[r], idx[r] / self.fs, feats)

    def _begin_timing_event(self):
        """Start (or restart) the hold-off before resolving a latency jump.
        The hold-off must exceed the receiver's settling time so the
        resolution uses H free of the filter transient; a further glitch
        restarts it but keeps the pre-glitch phase."""
        if self.tracker is None:
            return
        n = max(int(1.5 * self.out_fs), self.demod.warmup_outputs + int(0.2 * self.out_fs))
        if self.timing_event is None:
            self.timing_event = {"before": self.tracker.unwrapped.copy(),
                                 "before_raw": None, "countdown": n}
        else:
            self.timing_event["countdown"] = n

    def _resolve_timing_event(self, H):
        """After a buffer glitch the DAC->ADC latency may have jumped by an
        integer number of samples s.  Find the s that best explains the phase
        jumps across *all* carriers and paths, then restore unwrapped phase
        continuity.

        The jump is removed from the tracked phase by rotating the
        calibration reference H0 (it is a converter artefact, not an
        acoustic change) and accumulated in `latency_jump_samples`.  With
        carriers on a common grid of g Hz the shift is only determined
        modulo fs/g samples; the smallest |s| is reported.  That ambiguity
        is harmless for flow because every carrier sees the same phase."""
        ev = self.timing_event
        before = ev["before"]
        raw = np.angle(H * np.conj(self.cal.H0))
        dphi = wrap(raw - before)
        f = self.path_freqs
        s_range = np.arange(-4 * self.cfg.audio.block, 4 * self.cfg.audio.block + 1)
        # cost over integer sample shifts
        pred = -2 * np.pi * f[None] * s_range[:, None, None] / self.fs
        cost = np.sum(wrap(dphi[None] - pred) ** 2, axis=(1, 2))
        cmin = float(np.min(cost))
        tol = cmin + 0.05 * f.size + 1e-9          # equivalent within noise
        cand = s_range[cost <= tol]
        s = int(cand[np.argmin(np.abs(cand))])
        resid = np.sqrt(cmin / f.size)
        if resid < 0.3:
            rot = np.exp(-2j * np.pi * f * s / self.fs)
            H0 = self.cal.H0 * rot
            self.cal.H0 = H0
            self.tracker.H0 = H0
            self.tracker.unwrapped = before + wrap(dphi + 2 * np.pi * f * s / self.fs)
            self.tracker.prev = np.angle(H * np.conj(H0))
            self.tracker.needs_anchor[:] = False
            self.tracker.gap[:] = 0
            self.latency_jump_samples += s
            g = _grid_hz(f)
            amb = f" (ambiguous modulo {self.fs / g:.0f} samples)" if g and len(cand) > 1 else ""
            self.log(f"timing discontinuity resolved: {s} samples ({s / self.fs * 1e3:.3f} ms)"
                     f"{amb}, rms residual {resid:.3f} rad")
        else:
            self.log(f"timing discontinuity NOT resolved (residual {resid:.2f} rad); recalibrate")
            self.tracker.needs_anchor[:] = True
        self.timing_event = None

    def _process_sample(self, zs, t, feats):
        self.n_out += 1
        warm = self.n_out <= self.demod.warmup_outputs
        amps = self.tone_amplitudes()
        # transfer functions H[path, carrier]
        H = zs[self.mics[:, None], self.cols] / np.maximum(amps, 1e-12)
        probe = zs[:, self.probe_cols]                                # (mics, P)
        pw = np.abs(probe) ** 2
        a = 1.0 / (self.cfg.receiver.noise_window_s * self.out_fs)
        if self.noise_pow is None or warm:
            self.noise_pow = pw.copy()
        else:
            # clipped EMA: a single transient (buffer glitch, click) adds at
            # most 30a of the floor, so it cannot hold the interference flag
            # for many windows.  Sustained interference still raises the
            # floor; its response time is set by noise_window_s (about 0.4 s
            # for a strong interferer, a few seconds near the 10x threshold).
            # The floor guards against a zero latch after digital silence.
            pw_c = np.minimum(pw, 30.0 * np.maximum(self.noise_pow, 1e-20))
            self.noise_pow = (1 - a) * self.noise_pow + a * pw_c
        # noise at each carrier: nearest probe in frequency, same mic
        pf = np.array(self.probes, float)
        near = np.abs(self.path_freqs[:, :, None] - pf[None, None, :]).argmin(axis=2)
        noise_c = self.noise_pow[self.mics[:, None], near]            # complex-amplitude power
        sig_amp = np.abs(H) * amps
        snr = sig_amp ** 2 / np.maximum(noise_c, 1e-30)
        sigma_phi = np.sqrt(1.0 / (2 * np.maximum(snr, 1e-12)))
        snr_db = 10 * np.log10(np.maximum(snr, 1e-30))
        rec = {"t": t, "H": H, "snr_db": snr_db, "noise_pow": self.noise_pow.copy(),
               "lf_rms": feats["lf_rms"], "peak": feats["peak"]}
        # calibration accumulation
        if self._cal_request is not None and not warm:
            cr = self._cal_request
            cr["H"].append(H.copy())
            cr["noise"].append(sig_amp.copy())
            cr.setdefault("sigma", []).append(sigma_phi.copy())
            if len(cr["H"]) >= cr["n"]:
                self._finish_calibration(t)
        if not self.cal.done or self.tracker is None:
            rec.update(self._empty_estimate())
            self.history.append(rec)
            return
        reasons = []
        if warm:
            reasons.append("receiver warm-up")
        if t - self.last_status_t < 2.0:
            reasons.append("recent audio glitch")
        if np.any(feats["peak"] > 0.98):
            reasons.append("input clipping")
        noise_ratio = self.noise_pow / np.maximum(self.cal.noise0, 1e-30)
        if np.any(noise_ratio > 10.0):
            reasons.append(f"interference/noise rise {10 * np.log10(noise_ratio.max()):.0f} dB")
        snr_ok = snr_db >= self.cfg.receiver.min_snr_db
        if self.timing_event is not None:
            self.timing_event["countdown"] -= 1
            reasons.append("resolving timing discontinuity")
            if self.timing_event["countdown"] <= 0:
                self._resolve_timing_event(H)
            phi, amp_ratio, valid = self.tracker.unwrapped.copy(), np.abs(H) / np.abs(self.cal.H0), \
                np.zeros(H.shape, bool)
        else:
            phi, amp_ratio, valid = self.tracker.update(H, snr_ok)
        # ambiguity repair from multicarrier consensus
        if np.any(self.tracker.needs_anchor) and self.timing_event is None:
            for i in range(4):
                na = self.tracker.needs_anchor[i]
                if na.any():
                    usable = (amp_ratio[i] >= self.cfg.receiver.min_amp_ratio) & snr_ok[i]
                    fixed, rep = repair_ambiguity(self.path_freqs[i], phi[i], na, usable,
                                                  sigma_phi[i])
                    for k in np.where(rep)[0]:
                        apply_repair(self.tracker, i * self.K + k, fixed[k])
                        phi[i, k] = fixed[k]
                        valid[i, k] = usable[k]
                        self.log(f"cycle ambiguity repaired on path {i} carrier {self.path_freqs[i, k]:.0f} Hz")
        # per-path multicarrier delay fit
        dtau = np.full(4, np.nan)
        dsig = np.full(4, np.nan)
        pchi = np.full(4, np.nan)
        tg = np.full(4, np.nan)
        phi0 = np.full(4, np.nan)
        pv = np.zeros(4, bool)
        rres = np.full(4, np.nan)
        eps = self.cfg.estimator.gain_uncertainty
        sig_fit = np.sqrt(sigma_phi ** 2 + (eps * np.where(np.isfinite(phi), phi, 0.0)) ** 2)
        for i in range(4):
            fit = fit_delay(self.path_freqs[i], phi[i], sig_fit[i], valid[i],
                            self.cfg.estimator.huber_k)
            if fit is None:
                continue
            dtau[i], dsig[i], pchi[i], tg[i], phi0[i] = fit.tau, fit.sigma, fit.p_value, \
                fit.tau_group, fit.phi0
            rres[i] = fit.resid_rms_s
            pv[i] = True
        tol = self.cfg.estimator.multicarrier_tol_s
        rel = self.cfg.estimator.multicarrier_rel_tol
        bad = [i for i in range(4) if pv[i] and pchi[i] < self.cfg.estimator.chi2_p_min
               and rres[i] > tol + rel * abs(dtau[i])]
        if bad:
            reasons.append("multicarrier inconsistency on path(s) "
                           + ",".join(str(b) for b in bad) + " (interference/multipath change)")
        if np.any(self.tracker.needs_anchor):
            reasons.append("cycle ambiguity unresolved on some carriers")
        R = self._covariance(dsig)
        est = self.estimator.estimate(t, dtau, R, pv, reasons)
        rec.update({"phi": phi, "amp_ratio": amp_ratio, "valid_ch": valid, "dtau": dtau,
                    "dtau_sigma": dsig, "fit_p": pchi, "fit_resid_s": rres, "tau_group": tg, "phi0": phi0,
                    "u_S": est.u_S, "u_S_sigma": est.u_S_sigma, "u_M": est.u_M,
                    "u_M_sigma": est.u_M_sigma, "u": est.u, "u_sigma": est.u_sigma,
                    "common": est.common, "common_sigma": est.common_sigma,
                    "dT_if_thermal": est.dT_if_thermal, "dT_sigma": est.dT_sigma,
                    "chi2": est.chi2,
                    "p_value": est.p_value, "sm_z": est.sm_z, "x_z": est.x_z,
                    "valid": est.valid, "flags": reason_flags(est.reasons),
                    "c_SIGMA": est.contrasts["SIGMA"][0], "c_S": est.contrasts["S"][0],
                    "c_M": est.contrasts["M"][0], "c_X": est.contrasts["X"][0]})
        if self.cfg.estimator.kalman and pv.all():
            x, P, used = self.kalman.update(dtau, R, 1.0 / self.out_fs)
            rec["u_kf"], rec["u_kf_sigma"] = x[0], np.sqrt(P[0, 0])
        self.last_estimate = est
        self.history.append(rec)

    def _empty_estimate(self):
        nan4 = np.full(4, np.nan)
        return {"phi": np.full((4, self.K), np.nan), "amp_ratio": np.full((4, self.K), np.nan),
                "valid_ch": np.zeros((4, self.K), bool), "dtau": nan4, "dtau_sigma": nan4,
                "fit_p": nan4, "fit_resid_s": nan4, "tau_group": nan4, "phi0": nan4,
                "u_S": np.nan, "u_S_sigma": np.nan, "u_M": np.nan, "u_M_sigma": np.nan,
                "u": np.nan, "u_sigma": np.nan, "common": np.nan, "common_sigma": np.nan,
                "dT_if_thermal": np.nan, "dT_sigma": np.nan, "chi2": np.nan, "p_value": np.nan, "sm_z": np.nan,
                "x_z": np.nan, "valid": False, "flags": 256, "c_SIGMA": np.nan, "c_S": np.nan,
                "c_M": np.nan, "c_X": np.nan}

    def _covariance(self, dsig):
        dsig = np.where(np.isfinite(dsig), dsig, 1.0)
        if (self.cfg.estimator.use_measured_covariance and self.cal.R is not None
                and self.cal.sigma_theory is not None):
            D = np.diag(dsig / np.maximum(self.cal.sigma_theory, 1e-15))
            R = D @ self.cal.R @ D
        else:
            R = np.diag(dsig ** 2)
        return R + np.eye(4) * 1e-18          # 1 ns floor (numerical)

    def _finish_calibration(self, t):
        cr = self._cal_request
        self._cal_request = None
        Hs = np.array(cr["H"])                     # (N, 4, K)
        sig = np.array(cr["sigma"])
        H0 = Hs.mean(axis=0)
        self.cal = Calibration()
        self.timing_event = None          # any pending event refers to the old reference
        self.cal.H0 = H0
        self.cal.noise0 = self.noise_pow.copy()
        self.cal.n = len(Hs)
        self.cal.t = t
        # replay window through a fresh tracker to get the delay covariance
        tr = PhaseTracker(H0, self.cfg.receiver.min_amp_ratio, self.cfg.receiver.max_phase_step_rad)
        D, S = [], []
        for Hk, sk in zip(Hs, sig):
            ph, ar, v = tr.update(Hk)
            row, srow = [], []
            for i in range(4):
                fit = fit_delay(self.path_freqs[i], ph[i], sk[i], v[i])
                row.append(fit.tau if fit else np.nan)
                srow.append(fit.sigma if fit else np.nan)
            D.append(row)
            S.append(srow)
        D = np.array(D)
        S = np.array(S)
        ok = np.all(np.isfinite(D), axis=1)
        if ok.sum() > 10:
            Dk = D[ok]
            tt = np.arange(len(Dk)) / self.out_fs
            X = np.column_stack([np.ones_like(tt), tt])
            beta, *_ = np.linalg.lstsq(X, Dk, rcond=None)
            res = Dk - X @ beta
            self.cal.R = np.cov(res.T)
            self.cal.mean_dtau_drift = beta[1]
            self.cal.sigma_theory = np.nanmedian(S[ok], axis=0)
        self.tracker = PhaseTracker(H0, self.cfg.receiver.min_amp_ratio,
                                    self.cfg.receiver.max_phase_step_rad)
        self.kalman.reset()
        amp = np.abs(H0)
        self.log("calibrated: |H0| per path (mean over carriers) = "
                 + ", ".join(f"{x:.3g}" for x in amp.mean(axis=1)))

    # ---------------------------------------------------------- utilities
    def set_estimator_config(self, ec):
        """Change estimator settings live (calibration is kept)."""
        with self.lock:
            self.cfg.estimator = ec
            self._build_estimator()
            self.log(f"estimator: model={self.estimator.model}, kalman={ec.kalman}, "
                     f"gain_S={ec.gain_S}, gain_M={ec.gain_M}")

    def set_level(self, level):
        self.source.set_level(level)

    def snapshot(self, seconds=20.0):
        return self.history.last(int(seconds * self.out_fs))
