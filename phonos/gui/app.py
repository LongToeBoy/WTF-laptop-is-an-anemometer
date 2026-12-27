"""PHONOS scientific GUI (PyQtGraph / Qt).

The GUI never touches audio buffers in the audio callback: the backend
pushes blocks into the engine queue, the engine's worker thread runs the DSP,
and a 10 Hz QTimer here reads thread-safe snapshots (History.last, RawTap).

Every view labels the data origin (SIMULATED / PLAYBACK / HARDWARE) so that
simulated performance can never be mistaken for a hardware result.
"""
from __future__ import annotations

import collections
import copy
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..config import AppConfig, CarrierPlan, EstimatorConfig
from ..geometry import Geometry, PATH_NAMES, CONTRASTS
from ..estimation import REASON_FLAGS
from ..experiments import calibration_seconds
from .session import Session

PATH_COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
MIC_COLORS = [(31, 119, 180), (214, 39, 40)]
ORIGIN_STYLE = {"sim": ("SIMULATED DATA", "#7a5af8"), "file": ("PLAYBACK OF RECORDING", "#b54708"),
                "wasapi": ("HARDWARE (live)", "#067647")}

pg.setConfigOptions(antialias=False, background="w", foreground="k")


def _pen(c, w=1, style=None):
    p = pg.mkPen(color=c, width=w)
    if style is not None:
        p.setStyle(style)
    return p


def _plot(title, ylabel, yunit=None, xlabel="time", xunit="s"):
    w = pg.PlotWidget(title=title)
    w.setLabel("left", ylabel, units=yunit)
    w.setLabel("bottom", xlabel, units=xunit)
    w.showGrid(x=True, y=True, alpha=0.3)
    w.addLegend(offset=(5, 5))
    return w


def _nan_safe(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, np.nan)


def decode_flags(flags):
    """Fraction of records carrying each reason bit."""
    f = np.asarray(flags, float)
    f = f[np.isfinite(f)].astype(int)
    if len(f) == 0:
        return {}
    return {name: float(np.mean((f & bit) != 0)) for name, (bit, _) in REASON_FLAGS.items()}


class RawTap:
    """Raw-block consumer: keeps the last `n` TX/RX samples (worker thread)."""

    def __init__(self, engine, n=16384):
        self.n = n
        self.rx = np.zeros((n, 2), np.float32)
        self.tx = np.zeros((n, 2), np.float32)
        self.n0 = 0
        self.lock = threading.Lock()
        self.engine = engine
        engine.raw_consumers.append(self)

    def __call__(self, n0, rx, tx, status):
        k = len(rx)
        with self.lock:
            self.rx = np.roll(self.rx, -k, axis=0)
            self.tx = np.roll(self.tx, -k, axis=0)
            self.rx[-k:] = rx
            self.tx[-k:] = tx
            self.n0 = n0 + k

    def get(self):
        with self.lock:
            return self.n0, self.tx.copy(), self.rx.copy()

    def detach(self):
        try:
            self.engine.raw_consumers.remove(self)
        except ValueError:
            pass


# --------------------------------------------------------------------------- live signals
class LiveTab(QtWidgets.QWidget):
    """Raw TX/RX, spectrum, I/Q constellation, phase, amplitude, SNR."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        g = QtWidgets.QGridLayout(self)
        self.p_tx = _plot("transmitted (last 20 ms)", "amplitude", None, "time", "s")
        self.p_rx = _plot("received (last 20 ms)", "amplitude", None, "time", "s")
        self.p_sp = _plot("received spectrum (Welch, last 0.34 s)", "PSD", "dBFS/Hz", "frequency", "Hz")
        self.p_iq = _plot("I/Q of H/H0 per path (normalised)", "Q", None, "I", None)
        self.p_iq.setAspectLocked(True)
        self.p_ph = _plot("unwrapped phase change per carrier", "phase", "rad")
        self.p_am = _plot("amplitude ratio |H|/|H0|", "ratio")
        self.p_snr = _plot("carrier SNR (vs silent probe bins)", "SNR", "dB")
        g.addWidget(self.p_tx, 0, 0)
        g.addWidget(self.p_rx, 0, 1)
        g.addWidget(self.p_sp, 1, 0, 1, 2)
        g.addWidget(self.p_iq, 0, 2)
        g.addWidget(self.p_ph, 2, 0)
        g.addWidget(self.p_am, 2, 1)
        g.addWidget(self.p_snr, 1, 2, 2, 1)
        self.c_tx = [self.p_tx.plot(pen=_pen(MIC_COLORS[i]), name=n) for i, n in enumerate(("L", "R"))]
        self.c_rx = [self.p_rx.plot(pen=_pen(MIC_COLORS[i]), name=n) for i, n in enumerate(("M1", "M2"))]
        self.c_sp = [self.p_sp.plot(pen=_pen(MIC_COLORS[i]), name=n) for i, n in enumerate(("M1", "M2"))]
        self.c_iq = [pg.ScatterPlotItem(size=3, pen=None, brush=pg.mkBrush(*PATH_COLORS[i], 120), name=PATH_NAMES[i])
                     for i in range(4)]
        for c in self.c_iq:
            self.p_iq.addItem(c)
        self.p_ph_curves, self.p_am_curves, self.p_snr_curves = {}, {}, {}
        self.carrier_lines = []

    def _curves(self, plot, store, K):
        if len(store) != 4 * K:
            plot.clear()
            store.clear()
            styles = [QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DotLine,
                      QtCore.Qt.PenStyle.DashDotLine]
            for i in range(4):
                for k in range(K):
                    store[(i, k)] = plot.plot(pen=_pen(PATH_COLORS[i], 1, styles[k % 4]),
                                              name=f"{PATH_NAMES[i]} {self.win.engine.path_freqs[i, k]:.0f}")
        return store

    def refresh(self, h, t_now):
        eng = self.win.engine
        n0, tx, rx = self.win.tap.get()
        fs = eng.fs
        m = int(0.02 * fs)
        tt = (n0 - m + np.arange(m)) / fs
        for i in range(2):
            self.c_tx[i].setData(tt, tx[-m:, i])
            self.c_rx[i].setData(tt, rx[-m:, i])
        from scipy import signal
        f, P = signal.welch(rx.astype(float), fs, nperseg=4096, axis=0)
        P = 10 * np.log10(np.maximum(P, 1e-20))
        for i in range(2):
            self.c_sp[i].setData(f, P[:, i])
        want = list(eng.left) + list(eng.right)
        if [ln.value() for ln in self.carrier_lines] != want:
            for ln in self.carrier_lines:
                self.p_sp.removeItem(ln)
            self.carrier_lines = []
            for j, ff in enumerate(want):
                ln = pg.InfiniteLine(ff, angle=90, pen=_pen((150, 150, 150), 1, QtCore.Qt.PenStyle.DotLine))
                self.p_sp.addItem(ln)
                self.carrier_lines.append(ln)
            for ff in eng.probes:
                ln = pg.InfiniteLine(ff, angle=90, pen=_pen((230, 180, 180), 1, QtCore.Qt.PenStyle.DotLine))
                self.p_sp.addItem(ln)
                self.carrier_lines.append(ln)
        self.p_sp.setXRange(0, min(12000, fs / 2))
        if not h or "H" not in h:
            return
        t = h["t"]
        H = h["H"]
        K = H.shape[2]
        if eng.cal.done and eng.cal.H0 is not None and eng.cal.H0.shape == H.shape[1:]:
            Z = H[-300:] / eng.cal.H0[None]
        else:
            Z = H[-300:] / np.maximum(np.abs(H[-1:]), 1e-12)
        for i in range(4):
            z = Z[:, i, :].ravel()
            z = z[np.isfinite(z)]
            self.c_iq[i].setData(z.real, z.imag)
        ph = self._curves(self.p_ph, self.p_ph_curves, K)
        am = self._curves(self.p_am, self.p_am_curves, K)
        sn = self._curves(self.p_snr, self.p_snr_curves, K)
        for i in range(4):
            for k in range(K):
                if "phi" in h:
                    ph[(i, k)].setData(t, _nan_safe(h["phi"][:, i, k]), connect="finite")
                if "amp_ratio" in h:
                    am[(i, k)].setData(t, _nan_safe(h["amp_ratio"][:, i, k]), connect="finite")
                sn[(i, k)].setData(t, _nan_safe(h["snr_db"][:, i, k]), connect="finite")


# --------------------------------------------------------------------------- airflow vector
class VectorWidget(QtWidgets.QWidget):
    """Top view of the laptop with the single observable (lateral) flow
    component drawn along the speaker baseline, with its 95 % interval."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 260)
        self.u = np.nan
        self.sig = np.nan
        self.valid = False
        self.geom = Geometry()
        self.full_scale = 2.0
        self.text = ""

    def set_state(self, u, sig, valid, geom, text=""):
        self.u, self.sig, self.valid, self.geom, self.text = u, sig, valid, geom, text
        if np.isfinite(u):
            self.full_scale = max(0.5, min(20.0, 1.25 * (abs(u) + 2 * (sig if np.isfinite(sig) else 0))),
                                  0.9 * self.full_scale)
        self.update()

    def paintEvent(self, ev):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        W, Hh = self.width(), self.height()
        qp.fillRect(0, 0, W, Hh, QtGui.QColor("white"))
        # chassis 318.6 x 224.35 mm in x/y
        scale = min((W - 40) / 0.3186, (Hh - 80) / 0.2244)
        cx, cy = W / 2, Hh - 30

        def P(x, y):
            return QtCore.QPointF(cx + x * scale, cy - y * scale)
        qp.setPen(QtGui.QPen(QtGui.QColor("#888"), 1))
        qp.drawRect(QtCore.QRectF(P(-0.1593, 0.2244), P(0.1593, 0.0)))
        for s in self.geom.S:
            qp.setBrush(QtGui.QColor("#444"))
            qp.drawEllipse(P(s[0], s[1]), 5, 5)
        for m in self.geom.Mi:
            qp.setBrush(QtGui.QColor("#1f77b4"))
            qp.drawEllipse(P(m[0], m[1]), 4, 4)
        ax = self.geom.lateral_axis()
        o = 0.5 * (self.geom.S[0] + self.geom.S[1]) + np.array([0, 0.09, 0])
        qp.setPen(QtGui.QPen(QtGui.QColor("#bbb"), 1, QtCore.Qt.PenStyle.DashLine))
        qp.drawLine(P(*(o - 0.15 * ax)[:2]), P(*(o + 0.15 * ax)[:2]))
        if np.isfinite(self.u):
            L = 0.15 * self.u / self.full_scale
            col = QtGui.QColor("#067647" if self.valid else "#999999")
            if np.isfinite(self.sig):
                lo, hi = (self.u - 1.96 * self.sig) / self.full_scale, (self.u + 1.96 * self.sig) / self.full_scale
                lo, hi = np.clip([lo, hi], -1, 1) * 0.15
                qp.setPen(QtGui.QPen(QtGui.QColor(6, 118, 71, 60) if self.valid else QtGui.QColor(150, 150, 150, 60), 14))
                qp.drawLine(P(*(o + lo * ax)[:2]), P(*(o + hi * ax)[:2]))
            qp.setPen(QtGui.QPen(col, 4))
            tip = o + L * ax
            qp.drawLine(P(*o[:2]), P(*tip[:2]))
            d = np.sign(L) * 0.012
            qp.drawLine(P(*tip[:2]), P(tip[0] - d, tip[1] + 0.008))
            qp.drawLine(P(*tip[:2]), P(tip[0] - d, tip[1] - 0.008))
        qp.setPen(QtGui.QColor("black"))
        f = qp.font()
        f.setPointSize(10)
        qp.setFont(f)
        head = (f"u_lateral = {self.u:+.3f} +/- {1.96 * self.sig:.3f} m/s (95 %)"
                if np.isfinite(self.u) else "u_lateral: no estimate")
        qp.drawText(10, 18, head + ("" if self.valid else "   [NOT VALID]"))
        qp.drawText(10, 36, f"full scale +/-{self.full_scale:.2f} m/s along speaker baseline (+x = toward R)")
        qp.drawText(10, 54, "only this component is observable; y/z flow is not measured")
        if self.text:
            qp.drawText(10, 72, self.text)
        qp.end()


# --------------------------------------------------------------------------- estimates
class EstimateTab(QtWidgets.QWidget):
    """Velocity estimates with uncertainty, S/M diagnostic, contrasts and residuals."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QGridLayout()
        lay.addLayout(left, 3)
        self.p_u = _plot("lateral velocity (inferred; assumes uniform flow)", "u", "m/s")
        self.p_c = _plot("delay contrasts (measured)", "delay", "s")
        self.p_d = _plot("per-path delay change dtau (measured)", "delay", "s")
        self.p_cm = _plot("common mode SIGMA (flow + sound speed + latency; not separable)", "delay", "s")
        self.p_T = _plot("scalar term: dT if the scalar change were uniform & thermal (inferred)", "dT", "K")
        self.p_z = _plot("model diagnostics", "z / -log10 p")
        self.p_r = _plot("multicarrier fit residual per path", "rms", "s")
        left.addWidget(self.p_u, 0, 0, 1, 2)
        left.addWidget(self.p_c, 1, 0)
        left.addWidget(self.p_d, 1, 1)
        left.addWidget(self.p_cm, 2, 0)
        left.addWidget(self.p_T, 2, 1)
        left.addWidget(self.p_z, 3, 0)
        left.addWidget(self.p_r, 3, 1)
        for p in (self.p_c, self.p_d, self.p_cm, self.p_T, self.p_z, self.p_r):
            p.setXLink(self.p_u)
        self.c_hi = self.p_u.plot(pen=_pen((6, 118, 71, 80)))
        self.c_lo = self.p_u.plot(pen=_pen((6, 118, 71, 80)))
        self.band = pg.FillBetweenItem(self.c_lo, self.c_hi, brush=pg.mkBrush(6, 118, 71, 40))
        self.p_u.addItem(self.band)
        self.c_all = self.p_u.plot(pen=_pen((170, 170, 170)), name="u (all, incl. rejected)")
        self.c_u = self.p_u.plot(pen=_pen((6, 118, 71), 2), name="u valid (GLS) +/-95 %")
        self.c_S = self.p_u.plot(pen=_pen((31, 119, 180), 1, QtCore.Qt.PenStyle.DashLine), name="u_S speaker baseline")
        self.c_M = self.p_u.plot(pen=_pen((214, 39, 40), 1, QtCore.Qt.PenStyle.DashLine), name="u_M mic baseline")
        self.c_kf = self.p_u.plot(pen=_pen((0, 0, 0), 1), name="Kalman (optional)")
        self.c_truth = self.p_u.plot(pen=_pen((122, 90, 248), 2, QtCore.Qt.PenStyle.DotLine), name="SIM truth (lateral)")
        self.c_con = {n: self.p_c.plot(pen=_pen(c), name=n) for n, c in
                      zip(("S", "M", "X"), [(31, 119, 180), (214, 39, 40), (0, 0, 0)])}
        self.c_d = [self.p_d.plot(pen=_pen(PATH_COLORS[i]), name=PATH_NAMES[i]) for i in range(4)]
        self.c_cm = self.p_cm.plot(pen=_pen((90, 90, 90)), name="SIGMA")
        self.c_T = self.p_T.plot(pen=_pen((181, 71, 8)), name="dT")
        self.c_smz = self.p_z.plot(pen=_pen((31, 119, 180)), name="(u_S-u_M)/sigma")
        self.c_xz = self.p_z.plot(pen=_pen((0, 0, 0)), name="X null z")
        self.c_lp = self.p_z.plot(pen=_pen((214, 39, 40)), name="-log10 p(chi2)")
        self.c_r = [self.p_r.plot(pen=_pen(PATH_COLORS[i]), name=PATH_NAMES[i]) for i in range(4)]
        right = QtWidgets.QVBoxLayout()
        lay.addLayout(right, 1)
        self.vec = VectorWidget()
        right.addWidget(self.vec)
        self.status = QtWidgets.QPlainTextEdit()
        self.status.setReadOnly(True)
        self.status.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        right.addWidget(self.status, 1)
        self.truth = collections.deque(maxlen=20000)

    def record_truth(self, t, value):
        self.truth.append((t, value))

    def refresh(self, h, t_now):
        eng = self.win.engine
        if not h or "u" not in h:
            return
        t = h["t"]
        u = _nan_safe(h["u"])
        v = h["valid"].astype(bool)
        s = _nan_safe(h["u_sigma"])
        uv = np.where(v, u, np.nan)
        self.c_all.setData(t, u, connect="finite")
        self.c_u.setData(t, uv, connect="finite")
        self.c_hi.setData(t, np.where(v, u + 1.96 * s, np.nan), connect="finite")
        self.c_lo.setData(t, np.where(v, u - 1.96 * s, np.nan), connect="finite")
        self.c_S.setData(t, _nan_safe(h["u_S"]), connect="finite")
        self.c_M.setData(t, _nan_safe(h["u_M"]), connect="finite")
        if "u_kf" in h:
            self.c_kf.setData(t, _nan_safe(h["u_kf"]), connect="finite")
        if self.truth:
            tr = np.array(self.truth)
            k = tr[:, 0] >= t[0]
            self.c_truth.setData(tr[k, 0], tr[k, 1])
        for n, c in self.c_con.items():
            c.setData(t, _nan_safe(h["c_" + n]), connect="finite")
        for i in range(4):
            self.c_d[i].setData(t, _nan_safe(h["dtau"][:, i]), connect="finite")
            self.c_r[i].setData(t, _nan_safe(h["fit_resid_s"][:, i]), connect="finite")
        self.c_cm.setData(t, _nan_safe(h["common"]), connect="finite")
        self.c_T.setData(t, _nan_safe(h["dT_if_thermal"]), connect="finite")
        self.c_smz.setData(t, _nan_safe(h["sm_z"]), connect="finite")
        self.c_xz.setData(t, _nan_safe(h["x_z"]), connect="finite")
        p = _nan_safe(h["p_value"])
        self.c_lp.setData(t, -np.log10(np.maximum(p, 1e-12)), connect="finite")
        est = getattr(eng, "last_estimate", None)
        self.vec.set_state(float(u[-1]), float(s[-1]), bool(v[-1]), eng.cfg.geometry,
                           f"valid fraction (window): {v.mean() * 100:.0f} %")
        self.status.setPlainText(self.status_text(h, est))

    def status_text(self, h, est):
        eng = self.win.engine
        L = []
        L.append(f"DATA ORIGIN: {ORIGIN_STYLE[self.win.session.kind][0]}")
        L.append(f"calibrated: {'yes' if eng.cal.done else 'NO (press Calibrate with still air)'}")
        L.append(f"model: {eng.estimator.model}")
        L.append("")
        if est is not None:
            L.append("MEASURED (per-path delay change since calibration):")
            for i in range(4):
                L.append(f"  {PATH_NAMES[i]:6s} {est.dtau[i] * 1e9:+9.2f} +/- {est.dtau_sigma[i] * 1e9:6.2f} ns")
            for n in ("SIGMA", "S", "M", "X"):
                val, sg = est.contrasts[n]
                L.append(f"  {n:5s}  {val * 1e9:+9.2f} +/- {sg * 1e9:6.2f} ns")
            L.append("")
            L.append("INFERRED (model-dependent):")
            lo, hi = est.ci95()
            L.append(f"  u lateral  {est.u:+.4f} m/s  95 % CI [{lo:+.4f}, {hi:+.4f}]")
            L.append(f"  u_S        {est.u_S:+.4f} +/- {est.u_S_sigma:.4f} m/s")
            L.append(f"  u_M        {est.u_M:+.4f} +/- {est.u_M_sigma:.4f} m/s")
            L.append(f"  S-M z      {est.sm_z:+.2f}   (|z|>3: non-uniform flow or local scalar)")
            L.append(f"  X null z   {est.x_z:+.2f}")
            L.append(f"  dT (if uniform thermal) {est.dT_if_thermal:+.3f} +/- {est.dT_sigma:.3f} K")
            L.append(f"  chi2 p     {est.p_value:.3g}")
            L.append("")
            L.append(f"STATUS: {'VALID' if est.valid else 'NOT VALID'}")
            for r in est.reasons:
                L.append(f"  - {r}")
        fr = decode_flags(h.get("flags", []))
        if fr:
            L.append("")
            L.append("rejection reasons over the plotted window:")
            for k, x in fr.items():
                if x > 0:
                    L.append(f"  {k:13s} {x * 100:5.1f} %")
        uv = np.where(h["valid"].astype(bool), h["u"], np.nan)
        uv = uv[np.isfinite(uv)]
        if len(uv) > 5:
            L.append("")
            L.append(f"window stats (valid): mean {uv.mean():+.4f} m/s, sd {uv.std():.4f} m/s, n={len(uv)}")
            L.append("  (samples are correlated; sd is not the uncertainty of the mean)")
        return "\n".join(L)


# --------------------------------------------------------------------------- characterisation
class CharTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.ch = None
        self.result = None
        self.shown = False
        lay = QtWidgets.QHBoxLayout(self)
        ctl = QtWidgets.QFormLayout()
        box = QtWidgets.QWidget()
        box.setLayout(ctl)
        box.setMaximumWidth(330)
        lay.addWidget(box)
        self.level = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=0.5, singleStep=0.01, value=0.10)
        self.fmin = QtWidgets.QSpinBox(minimum=100, maximum=20000, value=300, singleStep=100)
        self.fmax = QtWidgets.QSpinBox(minimum=200, maximum=22000, value=9000, singleStep=100)
        self.fstep = QtWidgets.QSpinBox(minimum=20, maximum=1000, value=100, singleStep=10)
        self.stab = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=3600, value=30, suffix=" s")
        self.ncar = QtWidgets.QSpinBox(minimum=1, maximum=6, value=3)
        ctl.addRow("TX level (peak, FS)", self.level)
        ctl.addRow("grid f_min (Hz)", self.fmin)
        ctl.addRow("grid f_max (Hz)", self.fmax)
        ctl.addRow("grid step (Hz)", self.fstep)
        ctl.addRow("stability run", self.stab)
        ctl.addRow("carriers per speaker", self.ncar)
        self.b_run = QtWidgets.QPushButton("Run characterisation")
        self.b_load = QtWidgets.QPushButton("Load result...")
        self.b_apply = QtWidgets.QPushButton("Apply recommended carriers")
        self.b_apply.setEnabled(False)
        self.prog = QtWidgets.QProgressBar()
        self.stage = QtWidgets.QLabel("idle")
        for w in (self.b_run, self.b_load, self.prog, self.stage, self.b_apply):
            ctl.addRow(w)
        self.text = QtWidgets.QPlainTextEdit(readOnly=True)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        ctl.addRow(self.text)
        self.b_run.clicked.connect(self.run)
        self.b_load.clicked.connect(self.load)
        self.b_apply.clicked.connect(self.apply)
        g = QtWidgets.QGridLayout()
        lay.addLayout(g, 1)
        self.p_mag = _plot("|H(f)| (stepped sine)", "|H|", "dB", "frequency", "Hz")
        self.p_ph = _plot("arg H(f), bulk latency removed (unwrapped)", "phase", "rad", "frequency", "Hz")
        self.p_snr = _plot("SNR", "SNR", "dB", "frequency", "Hz")
        self.p_std = _plot("phase instability (short-term + stability run)", "std", "rad", "frequency", "Hz")
        self.p_ir = _plot("impulse response (sweep)", "h", None, "time after bulk latency", "s")
        self.p_sc = _plot("carrier score (lower is better) and selection", "score", None, "frequency", "Hz")
        for i, p in enumerate((self.p_mag, self.p_ph, self.p_snr, self.p_std, self.p_ir, self.p_sc)):
            g.addWidget(p, i // 2, i % 2)
        for p in (self.p_ph, self.p_snr, self.p_std, self.p_sc):
            p.setXLink(self.p_mag)
        self.p_std.setLogMode(y=True)

    def run(self):
        from ..characterization import Characterizer, CharPlan
        eng = self.win.engine
        if self.ch is not None and not self.ch.done:
            return
        plan = CharPlan(fs=eng.fs, level=self.level.value(), f_min=self.fmin.value(), f_max=self.fmax.value(),
                        step_hz=self.fstep.value(), stability_s=self.stab.value())
        if self.win.session.kind == "wasapi":
            r = QtWidgets.QMessageBox.question(
                self, "Characterisation",
                f"The speakers will play sweeps and tones at level {plan.level:.2f} FS for about "
                f"{self._duration(plan):.0f} s.\nKeep the room quiet and the air still. Continue?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.ch = Characterizer(eng, plan)
        self.ch.start()
        self.shown = False
        self.b_apply.setEnabled(False)

    @staticmethod
    def _duration(plan):
        from ..characterization import build_sequence
        tx, segs, inv = build_sequence(plan, 0)
        return len(tx) / plan.fs + plan.stability_s

    def load(self):
        from ..characterization import load_result
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Characterisation result",
                                                      str(Path(self.win.cfg.data_dir)), "*.npz")
        if fn:
            self.show_result(load_result(fn), fn)

    def apply(self):
        if self.result is None or self.result.recommended is None:
            return
        from ..characterization import select_carriers
        k = self.ncar.value()
        if len(self.result.recommended.left) != k:
            select_carriers(self.result, k=k)
            self.show_result(self.result, None)
        if self.result.recommended is None:
            return
        rec = copy.deepcopy(self.result.recommended)
        rec.level = self.win.cfg.carriers.level
        try:
            self.win.engine.set_carriers(rec)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "carrier plan rejected", str(e))
            return
        self.win.config_tab.load_from(self.win.cfg)
        self.win.request_calibration()

    def refresh(self, h, t_now):
        if self.ch is None:
            return
        self.prog.setValue(int(100 * self.ch.progress))
        self.stage.setText(self.ch.stage)
        if self.ch.done and not self.shown:
            self.shown = True
            from ..characterization import save_result
            d = Path(self.win.cfg.data_dir)
            d.mkdir(parents=True, exist_ok=True)
            fn = d / f"char_{time.strftime('%Y%m%d-%H%M%S')}_{self.win.session.kind}.npz"
            try:
                save_result(self.ch.result, fn)
            except Exception as e:      # keep the result on screen even if saving fails
                self.win.engine.log(f"could not save characterisation: {e!r}")
                fn = None
            self.show_result(self.ch.result, fn)

    def show_result(self, res, fn):
        self.result = res
        for p in (self.p_mag, self.p_ph, self.p_snr, self.p_std, self.p_ir, self.p_sc):
            p.clear()
        f = np.asarray(res.freqs, float)
        for j in range(2):
            for m in range(2):
                i = 2 * j + m
                pen = _pen(PATH_COLORS[i])
                H = res.H[j, :, m]
                self.p_mag.plot(f, 20 * np.log10(np.maximum(np.abs(H), 1e-12)), pen=pen, name=PATH_NAMES[i])
                self.p_ph.plot(f, np.unwrap(np.angle(H)), pen=pen, name=PATH_NAMES[i])
                if res.snr_db is not None:
                    self.p_snr.plot(f, res.snr_db[j, :, m], pen=pen, name=PATH_NAMES[i])
                if res.phase_std is not None:
                    self.p_std.plot(f, np.maximum(res.phase_std[j, :, m], 1e-7), pen=pen, name=PATH_NAMES[i])
                if res.notch is not None and np.any(res.notch[j, :, m]):
                    k = res.notch[j, :, m].astype(bool)
                    self.p_mag.plot(f[k], 20 * np.log10(np.maximum(np.abs(H[k]), 1e-12)), pen=None,
                                    symbol="x", symbolSize=6, symbolPen=pen)
                if res.ir is not None:
                    ir = res.ir[j, :, m]
                    t = np.arange(len(ir)) / res.ir_fs
                    self.p_ir.plot(t, ir, pen=pen, name=PATH_NAMES[i])
        if res.ir is not None and np.isfinite(res.bulk_latency_s):
            self.p_ir.setXRange(res.bulk_latency_s - 0.002, res.bulk_latency_s + 0.015)
            self.p_ir.setLabel("bottom", "lag after TX sample", units="s")
        if res.scores is not None:
            for j, nm in enumerate(("L", "R")):
                sc = np.where(np.isfinite(res.scores[j]), res.scores[j], np.nan)
                self.p_sc.plot(f, sc, pen=_pen(MIC_COLORS[j], 2), name=f"{nm} speaker (s rms)",
                               connect="finite")
            self.p_sc.setLogMode(y=True)
        rec = res.recommended
        if rec is not None:
            for ff in rec.left:
                self.p_sc.addItem(pg.InfiniteLine(ff, angle=90, pen=_pen(MIC_COLORS[0], 1, QtCore.Qt.PenStyle.DashLine)))
            for ff in rec.right:
                self.p_sc.addItem(pg.InfiniteLine(ff, angle=90, pen=_pen(MIC_COLORS[1], 1, QtCore.Qt.PenStyle.DashLine)))
            for ff in rec.probes:
                self.p_sc.addItem(pg.InfiniteLine(ff, angle=90, pen=_pen((150, 150, 150), 1, QtCore.Qt.PenStyle.DotLine)))
        self.b_apply.setEnabled(rec is not None)
        L = [f"data origin: {ORIGIN_STYLE[self.win.session.kind][0]}"]
        if fn:
            L.append(f"saved: {fn}")
        L.append(f"bulk DAC->ADC latency: {res.bulk_latency_s * 1e3:.3f} ms")
        a = res.arrivals or {}
        if "peak_s" in a:
            pk = np.array(a["peak_s"]) * 1e3
            L.append("IR peak (ms)  M1      M2")
            L.append(f"  L         {pk[0, 0]:7.3f} {pk[0, 1]:7.3f}")
            L.append(f"  R         {pk[1, 0]:7.3f} {pk[1, 1]:7.3f}")
        if "pred_tdoa_mic_s" in a:
            L.append("mic TDOA M2-M1 per speaker (us): measured "
                     + ", ".join(f"{x * 1e6:+.1f}" for x in a["tdoa_mic_s"])
                     + " | geometry " + ", ".join(f"{x * 1e6:+.1f}" for x in a["pred_tdoa_mic_s"]))
            L.append("spk TDOA R-L per mic (us): measured "
                     + ", ".join(f"{x * 1e6:+.1f}" for x in a["tdoa_spk_s"])
                     + " | geometry " + ", ".join(f"{x * 1e6:+.1f}" for x in a["pred_tdoa_spk_s"]))
            L.append("  (a mismatch means the configured coordinates or the direct-path assumption are wrong)")
        for o in res.superposition or []:
            L.append(f"superposition {o['freq']} Hz: rel. error M1 {o['rel_error'][0] * 100:.2f} %, "
                     f"M2 {o['rel_error'][1] * 100:.2f} %")
        for key, st in (res.stability or {}).items():
            if "adev_1s" in st:
                ad = np.array(st["adev_1s"], float) * 1e9
                L.append(f"stability {key}: f={st['freqs']} ADEV(1 s) ns per mic: "
                         + "; ".join(", ".join(f"{x:.2f}" for x in row) for row in ad))
        if rec is not None:
            L.append(f"RECOMMENDED: L={rec.left} R={rec.right} probes={rec.probes}")
        for n in res.notes:
            L.append("note: " + n)
        self.text.setPlainText("\n".join(L))


# --------------------------------------------------------------------------- geometry
class GeometryTab(QtWidgets.QWidget):
    ROWS = ["speaker L", "speaker R", "mic M1", "mic M2"]

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QtWidgets.QHBoxLayout(self)
        col = QtWidgets.QVBoxLayout()
        lay.addLayout(col, 1)
        col.addWidget(QtWidgets.QLabel(
            "Transducer coordinates (mm). Origin: centre of the keyboard-deck front edge; "
            "x to the right, y toward the hinge, z up.\nDefault values are estimates, not measurements."))
        self.tab = QtWidgets.QTableWidget(4, 3)
        self.tab.setHorizontalHeaderLabels(["x (mm)", "y (mm)", "z (mm)"])
        self.tab.setVerticalHeaderLabels(self.ROWS)
        col.addWidget(self.tab)
        col.addWidget(QtWidgets.QLabel("Effective acoustic path lengths (mm), blank = straight line"))
        self.eff = QtWidgets.QTableWidget(1, 4)
        self.eff.setHorizontalHeaderLabels(PATH_NAMES)
        self.eff.setMaximumHeight(70)
        col.addWidget(self.eff)
        row = QtWidgets.QHBoxLayout()
        for name, fn in (("Apply", self.apply), ("Reset defaults", self.reset), ("Load...", self.load),
                         ("Save...", self.save)):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(fn)
            row.addWidget(b)
        col.addLayout(row)
        col.addStretch()
        self.obs = QtWidgets.QPlainTextEdit(readOnly=True)
        self.obs.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.obs.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        lay.addWidget(self.obs, 2)
        self.load_geom(win.cfg.geometry)

    def load_geom(self, g):
        pts = list(g.speakers) + list(g.microphones)
        for r, p in enumerate(pts):
            for c in range(3):
                self.tab.setItem(r, c, QtWidgets.QTableWidgetItem(f"{p[c] * 1e3:.2f}"))
        for i in range(4):
            v = "" if g.effective_lengths is None else f"{g.effective_lengths[i] * 1e3:.2f}"
            self.eff.setItem(0, i, QtWidgets.QTableWidgetItem(v))
        self.update_text(g)

    def read_geom(self):
        pts = [[float(self.tab.item(r, c).text()) * 1e-3 for c in range(3)] for r in range(4)]
        eff = [self.eff.item(0, i).text().strip() if self.eff.item(0, i) else "" for i in range(4)]
        if all(eff):
            eff = [float(x) * 1e-3 for x in eff]
        elif any(eff):
            raise ValueError("give all four effective lengths or none")
        else:
            eff = None
        return Geometry(speakers=pts[:2], microphones=pts[2:], c=self.win.cfg.geometry.c,
                        effective_lengths=eff)

    def update_text(self, g):
        from ..theory import observability_text
        ec = self.win.cfg.estimator
        freqs = sorted(set(self.win.engine.left + self.win.engine.right)) if hasattr(self.win, "engine") else (3000, 4000)
        try:
            self.obs.setPlainText(observability_text(g, freqs, ec.temp_c, ec.rh))
        except Exception as e:
            self.obs.setPlainText(f"observability analysis failed: {e!r}")

    def apply(self):
        try:
            g = self.read_geom()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "geometry", str(e))
            return
        self.win.engine.set_geometry(g)
        self.update_text(g)

    def reset(self):
        self.load_geom(Geometry())

    def load(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load geometry", "", "*.json")
        if fn:
            self.load_geom(Geometry.from_dict(json.loads(Path(fn).read_text())))

    def save(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save geometry", "geometry.json", "*.json")
        if fn:
            Path(fn).write_text(json.dumps(self.read_geom().to_dict(), indent=2))


# --------------------------------------------------------------------------- configuration
def _parse_list(text, typ=float):
    text = text.strip()
    if not text:
        return []
    return [typ(x) for x in text.replace(";", ",").split(",") if x.strip()]


class ConfigTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QtWidgets.QHBoxLayout(self)
        gc = QtWidgets.QGroupBox("Carrier plan (integer Hz)")
        fc = QtWidgets.QFormLayout(gc)
        self.left = QtWidgets.QLineEdit()
        self.right = QtWidgets.QLineEdit()
        self.probes = QtWidgets.QLineEdit()
        self.level = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=0.5, singleStep=0.01)
        fc.addRow("left speaker", self.left)
        fc.addRow("right speaker", self.right)
        fc.addRow("silent noise probes", self.probes)
        fc.addRow("peak level per channel (FS)", self.level)
        b = QtWidgets.QPushButton("Apply carriers (clears calibration)")
        b.clicked.connect(self.apply_carriers)
        fc.addRow(b)
        self.cmsg = QtWidgets.QLabel("")
        self.cmsg.setWordWrap(True)
        fc.addRow(self.cmsg)
        lay.addWidget(gc)
        ge = QtWidgets.QGroupBox("Estimator")
        fe = QtWidgets.QFormLayout(ge)
        self.model = QtWidgets.QComboBox()
        self.model.addItems(["lateral+common+soundspeed", "lateral+common"])
        self.p_min = QtWidgets.QDoubleSpinBox(decimals=5, minimum=1e-6, maximum=0.5, singleStep=0.001)
        self.max_sig = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.001, maximum=100, suffix=" m/s")
        self.meas_cov = QtWidgets.QCheckBox("use measured zero-flow covariance")
        self.kalman = QtWidgets.QCheckBox("Kalman smoother (random-walk u)")
        self.kq = QtWidgets.QDoubleSpinBox(decimals=4, minimum=1e-5, maximum=1e3, suffix=" m^2/s^3")
        self.huber = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.5, maximum=100)
        self.mc_tol = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0, maximum=1e5, suffix=" ns")
        self.mc_rel = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0, maximum=10)
        self.gain_unc = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0, maximum=1)
        self.gS = QtWidgets.QDoubleSpinBox(decimals=4, minimum=0.01, maximum=100)
        self.gM = QtWidgets.QDoubleSpinBox(decimals=4, minimum=0.01, maximum=100)
        self.temp = QtWidgets.QDoubleSpinBox(decimals=1, minimum=-20, maximum=60, suffix=" C")
        self.rh = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0, maximum=100, suffix=" %")
        self.svec = QtWidgets.QLineEdit()
        self.svec.setPlaceholderText("blank = geometric -L/c^2 dc/dT")
        for lab, w in (("model", self.model), ("chi2 p threshold", self.p_min), ("max sigma(u)", self.max_sig),
                       ("", self.meas_cov), ("", self.kalman), ("Kalman q", self.kq), ("Huber k", self.huber),
                       ("multicarrier tol", self.mc_tol), ("multicarrier rel tol", self.mc_rel),
                       ("path gain uncertainty (rel)", self.gain_unc), ("gain_S (ref. calibration)", self.gS),
                       ("gain_M (ref. calibration)", self.gM), ("air temperature", self.temp),
                       ("relative humidity", self.rh), ("scalar vector (ns/K, 4 paths)", self.svec)):
            fe.addRow(lab, w)
        b2 = QtWidgets.QPushButton("Apply estimator (keeps calibration)")
        b2.clicked.connect(self.apply_estimator)
        fe.addRow(b2)
        lay.addWidget(ge)
        gf = QtWidgets.QGroupBox("Configuration file")
        ff = QtWidgets.QVBoxLayout(gf)
        for name, fn in (("Save configuration...", self.save), ("Load configuration...", self.load)):
            bb = QtWidgets.QPushButton(name)
            bb.clicked.connect(fn)
            ff.addWidget(bb)
        self.cfg_text = QtWidgets.QPlainTextEdit(readOnly=True)
        self.cfg_text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        ff.addWidget(self.cfg_text)
        lay.addWidget(gf, 1)
        self.load_from(win.cfg)

    def load_from(self, cfg):
        c = cfg.carriers
        self.left.setText(", ".join(str(x) for x in c.left))
        self.right.setText(", ".join(str(x) for x in c.right))
        self.probes.setText(", ".join(str(x) for x in c.probes))
        self.level.setValue(c.level)
        e = cfg.estimator
        self.model.setCurrentText(e.model)
        self.p_min.setValue(e.chi2_p_min)
        self.max_sig.setValue(e.max_sigma_mps)
        self.meas_cov.setChecked(e.use_measured_covariance)
        self.kalman.setChecked(e.kalman)
        self.kq.setValue(e.kalman_q_mps2_per_s)
        self.huber.setValue(e.huber_k)
        self.mc_tol.setValue(e.multicarrier_tol_s * 1e9)
        self.mc_rel.setValue(e.multicarrier_rel_tol)
        self.gain_unc.setValue(e.gain_uncertainty)
        self.gS.setValue(e.gain_S)
        self.gM.setValue(e.gain_M)
        self.temp.setValue(e.temp_c)
        self.rh.setValue(e.rh * 100)
        self.svec.setText("" if e.scalar_vector_s_per_K is None else
                          ", ".join(f"{x * 1e9:.2f}" for x in e.scalar_vector_s_per_K))
        self.cfg_text.setPlainText(json.dumps(cfg.to_dict(), indent=1))

    def apply_carriers(self):
        try:
            plan = CarrierPlan([int(x) for x in _parse_list(self.left.text())],
                               [int(x) for x in _parse_list(self.right.text())],
                               [int(x) for x in _parse_list(self.probes.text())], self.level.value())
            warn = plan.validate(self.win.engine.fs)
            self.win.engine.set_carriers(plan)
        except ValueError as e:
            self.cmsg.setText(f"rejected: {e}")
            return
        self.cmsg.setText("applied" + ("; warnings: " + "; ".join(warn) if warn else ""))
        self.win.request_calibration()
        self.load_from(self.win.cfg)

    def read_estimator(self):
        sv = _parse_list(self.svec.text())
        if sv and len(sv) != 4:
            raise ValueError("scalar vector needs 4 values (ns/K)")
        e = copy.deepcopy(self.win.cfg.estimator)
        e.model = self.model.currentText()
        e.chi2_p_min = self.p_min.value()
        e.max_sigma_mps = self.max_sig.value()
        e.use_measured_covariance = self.meas_cov.isChecked()
        e.kalman = self.kalman.isChecked()
        e.kalman_q_mps2_per_s = self.kq.value()
        e.huber_k = self.huber.value()
        e.multicarrier_tol_s = self.mc_tol.value() * 1e-9
        e.multicarrier_rel_tol = self.mc_rel.value()
        e.gain_uncertainty = self.gain_unc.value()
        e.gain_S, e.gain_M = self.gS.value(), self.gM.value()
        e.temp_c, e.rh = self.temp.value(), self.rh.value() / 100.0
        e.scalar_vector_s_per_K = [x * 1e-9 for x in sv] if sv else None
        return e

    def apply_estimator(self):
        try:
            e = self.read_estimator()
        except ValueError as ex:
            QtWidgets.QMessageBox.warning(self, "estimator", str(ex))
            return
        self.win.engine.set_estimator_config(e)
        self.load_from(self.win.cfg)

    def save(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save configuration", "phonos_config.json", "*.json")
        if fn:
            self.win.cfg.save(fn)

    def load(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load configuration", "", "*.json")
        if fn:
            cfg = AppConfig.load(fn)
            self.win.engine.set_geometry(cfg.geometry)
            self.win.engine.set_estimator_config(cfg.estimator)
            self.win.engine.set_carriers(cfg.carriers)
            self.win.geometry_tab.load_geom(cfg.geometry)
            self.load_from(self.win.cfg)
            self.win.request_calibration()


# --------------------------------------------------------------------------- experiments
class ExperimentTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.runner = None
        lay = QtWidgets.QHBoxLayout(self)
        col = QtWidgets.QVBoxLayout()
        lay.addLayout(col, 1)
        self.list = QtWidgets.QListWidget()
        col.addWidget(QtWidgets.QLabel("Protocols"))
        col.addWidget(self.list, 1)
        form = QtWidgets.QFormLayout()
        self.scale = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=5, value=1.0, singleStep=0.1)
        self.raw = QtWidgets.QCheckBox("save raw audio (enables offline reprocessing)")
        self.raw.setChecked(True)
        form.addRow("duration scale", self.scale)
        form.addRow(self.raw)
        col.addLayout(form)
        self.b_start = QtWidgets.QPushButton("Start")
        self.b_abort = QtWidgets.QPushButton("Abort")
        self.b_abort.setEnabled(False)
        col.addWidget(self.b_start)
        col.addWidget(self.b_abort)
        self.b_start.clicked.connect(self.start)
        self.b_abort.clicked.connect(self.abort)
        self.scale.valueChanged.connect(self.populate)
        self.list.currentRowChanged.connect(self.describe)
        right = QtWidgets.QVBoxLayout()
        lay.addLayout(right, 3)
        self.step = QtWidgets.QLabel("no experiment running")
        f = self.step.font()
        f.setPointSize(13)
        f.setBold(True)
        self.step.setFont(f)
        self.instr = QtWidgets.QLabel("")
        self.instr.setWordWrap(True)
        f2 = self.instr.font()
        f2.setPointSize(16)
        self.instr.setFont(f2)
        self.instr.setMinimumHeight(70)
        self.count = QtWidgets.QLabel("")
        self.prog = QtWidgets.QProgressBar()
        for w in (self.step, self.instr, self.count, self.prog):
            right.addWidget(w)
        self.report = QtWidgets.QTextBrowser()
        right.addWidget(self.report, 1)
        self.populate()

    def available(self):
        from ..experiments import protocols, carrier_comparison_protocol
        P = dict(protocols(self.scale.value()))
        res = getattr(self.win.char_tab, "result", None)
        if res is not None and res.recommended is not None:
            cur = self.win.cfg.carriers
            rec = res.recommended
            P["carriers"] = carrier_comparison_protocol(
                [dict(left=cur.left, right=cur.right, probes=cur.probes, level=cur.level),
                 dict(left=rec.left, right=rec.right, probes=rec.probes, level=cur.level)],
                self.scale.value())
        return P

    def populate(self):
        row = max(self.list.currentRow(), 0)
        self.protos = self.available()
        self.list.clear()
        for k, p in self.protos.items():
            self.list.addItem(f"{k}: {p.title} ({p.duration_s / 60:.1f} min)")
        self.list.setCurrentRow(min(row, self.list.count() - 1))

    def describe(self, row):
        if self.runner is not None and not self.runner.done:
            return
        if row < 0:
            return
        p = list(self.protos.values())[row]
        lines = [f"# {p.title}", "", f"**Purpose.** {p.purpose}", "", f"**Setup.** {p.setup}", "",
                 "| # | step | s | instruction |", "|---|---|---|---|"]
        for i, s in enumerate(p.steps):
            lines.append(f"| {i + 1} | {s.label} | {s.duration_s:.0f} | {s.instruction} |")
        self.report.setMarkdown("\n".join(lines))

    def _reference(self, step):
        v, ok = QtWidgets.QInputDialog.getDouble(
            self, "Reference anemometer",
            f"Step '{step.label}': mean reference air speed along +x (toward the R speaker), m/s.\n"
            "Cancel if no reading is available.", 0.0, -50, 50, 3)
        return v if ok else None

    def start(self):
        from ..experiments import ExperimentRunner
        if self.runner is not None and not self.runner.done:
            return
        row = self.list.currentRow()
        if row < 0:
            return
        self.populate()
        p = list(self.protos.values())[row]
        sim = self.win.session.scenario
        ref = None if self.win.session.kind == "sim" else self._reference
        self.runner = ExperimentRunner(self.win.engine, p, Path(self.win.cfg.data_dir) / "runs",
                                       sim_scenario=sim, reference_callback=ref,
                                       save_raw=self.raw.isChecked())
        self.b_start.setEnabled(False)
        self.b_abort.setEnabled(True)
        self.report.setMarkdown(f"running **{p.title}** ... results go to `{self.runner.out}`")

    def abort(self):
        if self.runner is not None:
            self.runner.abort()

    def refresh(self, h, t_now):
        r = self.runner
        if r is None:
            return
        if not r.done:
            r.update()
        if r.done:
            if not self.b_start.isEnabled():
                self.b_start.setEnabled(True)
                self.b_abort.setEnabled(False)
                self.step.setText(f"finished: {r.p.title}" + (" (aborted)" if r.results.get("aborted") else ""))
                self.instr.setText("")
                self.count.setText("")
                self.prog.setValue(100)
                try:
                    self.report.setMarkdown((r.out / "report.md").read_text(encoding="utf-8"))
                except OSError as e:
                    self.report.setPlainText(f"report not readable: {e!r}")
                if self.win.session.scenario is not None:
                    self.win.sim_tab.sync_from_scenario()
            return
        st = r.step
        if st is None:
            self.step.setText("analysing (waiting for the pipeline)...")
            return
        self.step.setText(f"{r.p.name}: step {r.i + 1}/{len(r.p.steps)} - {st.label} [{st.kind}]")
        self.instr.setText(st.instruction)
        self.count.setText(f"{r.remaining():.1f} s left in step; total elapsed {r.elapsed():.0f} / "
                           f"{r.p.duration_s:.0f} s")
        self.prog.setValue(int(100 * min(1.0, r.elapsed() / max(r.p.duration_s, 1e-9))))


# --------------------------------------------------------------------------- record / playback
class RecordTab(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.rec = None
        self.job = None
        lay = QtWidgets.QHBoxLayout(self)
        g1 = QtWidgets.QGroupBox("Record")
        f1 = QtWidgets.QFormLayout(g1)
        self.note = QtWidgets.QLineEdit()
        self.raw = QtWidgets.QCheckBox("save raw TX/RX audio")
        self.raw.setChecked(True)
        self.b_rec = QtWidgets.QPushButton("Start recording")
        self.b_rec.clicked.connect(self.toggle)
        self.mark_label = QtWidgets.QLineEdit()
        self.mark_kind = QtWidgets.QComboBox()
        self.mark_kind.addItems(["quiet", "flow", "flow_left", "flow_right", "disturbance", "scalar_uniform"])
        self.b_mark = QtWidgets.QPushButton("Add marker (starts a new analysis window)")
        self.b_mark.clicked.connect(self.mark)
        self.b_mark.setEnabled(False)
        self.rec_state = QtWidgets.QLabel("not recording")
        for lab, w in (("note", self.note), ("", self.raw), ("", self.b_rec), ("marker label", self.mark_label),
                       ("marker kind", self.mark_kind), ("", self.b_mark), ("", self.rec_state)):
            f1.addRow(lab, w)
        lay.addWidget(g1)
        g2 = QtWidgets.QGroupBox("Playback and offline analysis")
        f2 = QtWidgets.QVBoxLayout(g2)
        for name, fn in (("Play back a recording in the GUI...", self.play),
                         ("Analyse recording (stored measurements)...", lambda: self.offline(False)),
                         ("Reprocess raw audio + analyse (current DSP code)...", lambda: self.offline(True))):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(fn)
            f2.addWidget(b)
        self.job_state = QtWidgets.QLabel("")
        f2.addWidget(self.job_state)
        f2.addStretch()
        lay.addWidget(g2)
        self.report = QtWidgets.QTextBrowser()
        lay.addWidget(self.report, 2)

    def toggle(self):
        from ..datalog import Recorder
        if self.rec is None:
            d = Path(self.win.cfg.data_dir) / "recordings" / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.win.session.kind}"
            self.rec = Recorder(self.win.engine, d, save_raw=self.raw.isChecked(), note=self.note.text())
            self.rec.mark("start", kind=self.mark_kind.currentText())
            self.b_rec.setText("Stop recording")
            self.b_mark.setEnabled(True)
        else:
            d = self.rec.stop()
            self.rec = None
            self.b_rec.setText("Start recording")
            self.b_mark.setEnabled(False)
            self.rec_state.setText(f"saved: {d}")

    def mark(self):
        if self.rec is not None:
            self.rec.mark(self.mark_label.text() or f"mark {len(self.rec.markers)}",
                          kind=self.mark_kind.currentText())

    def _pick(self):
        base = Path(self.win.cfg.data_dir)
        return QtWidgets.QFileDialog.getExistingDirectory(self, "Recording directory", str(base))

    def play(self):
        d = self._pick()
        if d:
            self.win.restart("file", d)

    def offline(self, reprocess):
        d = self._pick()
        if not d or (self.job is not None and self.job.is_alive()):
            return
        self.result = None

        def work():
            from .. import analysis
            try:
                h = None
                if reprocess:
                    eng, h = analysis.reprocess(d)
                p, res = analysis.analyze_recording(d, hist=h, tag="reprocessed" if reprocess else "offline")
                analysis.plot_recording(d, hist=h)
                tag = "reprocessed" if reprocess else "offline"
                self.result = (Path(d) / f"{tag}_report.md").read_text(encoding="utf-8")
            except Exception as e:
                self.result = f"offline analysis failed: {e!r}"
        self.job = threading.Thread(target=work, daemon=True)
        self.job.start()
        self.job_state.setText(f"working on {d} ...")

    def refresh(self, h, t_now):
        if self.rec is not None:
            self.rec_state.setText(f"recording {self.rec.n / self.win.engine.fs:.1f} s, "
                                   f"{len(self.rec.markers)} markers -> {self.rec.dir}")
        if self.job is not None and not self.job.is_alive() and self.result is not None:
            self.report.setMarkdown(self.result)
            self.job_state.setText("done")
            self.result = None


# --------------------------------------------------------------------------- simulator
class SimTab(QtWidgets.QWidget):
    """Live ground-truth controls for the simulated backend."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._sync = True                  # no scenario writes while building widgets
        lay = QtWidgets.QHBoxLayout(self)
        g = QtWidgets.QGroupBox("Simulated air and disturbances (ground truth)")
        f = QtWidgets.QFormLayout(g)
        lay.addWidget(g)

        def spin(lo, hi, step, dec, suffix):
            s = QtWidgets.QDoubleSpinBox(decimals=dec, minimum=lo, maximum=hi, singleStep=step, suffix=suffix)
            s.valueChanged.connect(self.apply)
            return s
        self.ux, self.uy, self.uz = (spin(-20, 20, 0.1, 2, " m/s") for _ in range(3))
        self.dT = spin(-10, 10, 0.1, 2, " K")
        self.jet_u = spin(-20, 20, 0.1, 2, " m/s")
        self.jet_dT = spin(-20, 20, 0.5, 2, " K")
        self.refl_g = spin(0, 2, 0.05, 2, "")
        self.refl_dL = spin(0, 200, 1, 1, " mm")
        self.tone_f = spin(100, 20000, 10, 0, " Hz")
        self.tone_f.setValue(3000)
        self.tone_a = spin(0, 1, 0.01, 3, " FS")
        self.vib = spin(0, 0.5, 0.01, 3, "")
        for lab, w in (("uniform u_x (lateral)", self.ux), ("uniform u_y", self.uy), ("uniform u_z", self.uz),
                       ("uniform temperature change", self.dT), ("local jet u_x (breath/fan nozzle)", self.jet_u),
                       ("local jet temperature", self.jet_dT), ("moving reflector gain", self.refl_g),
                       ("reflector motion amplitude (0.25 Hz)", self.refl_dL), ("interfering tone frequency", self.tone_f),
                       ("interfering tone amplitude", self.tone_a), ("vibration gain modulation (7 Hz)", self.vib)):
            f.addRow(lab, w)
        b = QtWidgets.QPushButton("Inject audio glitch (+37 samples latency jump)")
        b.clicked.connect(self.glitch)
        f.addRow(b)
        b0 = QtWidgets.QPushButton("All zero")
        b0.clicked.connect(self.zero)
        f.addRow(b0)
        self.truth = QtWidgets.QPlainTextEdit(readOnly=True)
        self.truth.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.truth, 1)
        self._sync = False

    @property
    def sc(self):
        return self.win.session.scenario

    def zero(self):
        self._sync = True
        for w in (self.ux, self.uy, self.uz, self.dT, self.jet_u, self.jet_dT, self.refl_g, self.refl_dL,
                  self.tone_a, self.vib):
            w.setValue(0.0)
        self._sync = False
        self.apply()

    def apply(self):
        sc = self.sc
        if sc is None or self._sync:
            return
        sc.u.set([self.ux.value(), self.uy.value(), self.uz.value()])
        sc.dT.set(self.dT.value())
        sc.jets[0].u.set([self.jet_u.value(), 0.0, 0.0])
        sc.jets[0].dT.set(self.jet_dT.value())
        sc.reflectors[0].gain = self.refl_g.value()
        a = self.refl_dL.value() * 1e-3
        sc.reflectors[0].dL = (lambda t, a=a: a * np.sin(2 * np.pi * 0.25 * t)) if a else Controlled0()
        sc.tones = [(self.tone_f.value(), self.tone_a.value(), 0.0, 1e9)] if self.tone_a.value() > 0 else []
        v = self.vib.value()
        sc.vibration = None if v == 0 else (lambda t, v=v: v * np.sin(2 * np.pi * 7.0 * t))

    def sync_from_scenario(self):
        sc = self.sc
        if sc is None:
            return
        self._sync = True
        u = np.atleast_1d(sc.u.target)
        self.ux.setValue(float(u[0]))
        self.uy.setValue(float(u[1]))
        self.uz.setValue(float(u[2]))
        self.dT.setValue(float(sc.dT.target))
        self.jet_u.setValue(float(np.atleast_1d(sc.jets[0].u.target)[0]))
        self.jet_dT.setValue(float(sc.jets[0].dT.target))
        self.refl_g.setValue(float(sc.reflectors[0].gain))
        self.tone_a.setValue(float(sc.tones[0][1]) if sc.tones else 0.0)
        self._sync = False

    def glitch(self):
        be = self.win.session.backend
        if not hasattr(be, "sim"):
            return
        t = be.n / be.fs + 0.05
        be.sim._xr.append((t, 37))
        be.sim._xr.sort()
        be.sim.sc.xruns.append((t, 37))

    def true_lateral(self):
        """Ground-truth lateral component of the uniform flow (true sim geometry)."""
        be = self.win.session.backend
        if not hasattr(be, "sim") or self.sc is None:
            return np.nan
        ax = be.sim.p.geometry.lateral_axis()
        return float(np.asarray(self.sc.u.value, float) @ ax)

    def refresh(self, h, t_now):
        be = self.win.session.backend
        if not hasattr(be, "sim"):
            self.truth.setPlainText("Simulator controls are only active with the simulated backend.")
            return
        eng = self.win.engine
        t = be.n / be.fs
        L = ["GROUND TRUTH (simulator only)", f"t = {t:.2f} s",
             f"uniform u (lagged) = {np.round(np.asarray(self.sc.u.value, float), 3)} m/s",
             f"lateral component = {self.true_lateral():+.4f} m/s",
             f"uniform dT (lagged) = {float(self.sc.dT.value):+.3f} K",
             f"latency offset from glitches = {be.sim.xrun_offset * 1e3:.3f} ms", ""]
        est = getattr(eng, "last_estimate", None)
        if est is not None and np.isfinite(est.u):
            L.append(f"estimate u = {est.u:+.4f} +/- {est.u_sigma:.4f} m/s  valid={est.valid}")
            L.append(f"error = {est.u - self.true_lateral():+.4f} m/s")
        L.append("")
        L.append("The configured geometry (Geometry tab) is what the estimator assumes;")
        L.append("the simulator keeps its own true geometry, so geometry errors can be studied.")
        self.truth.setPlainText("\n".join(L))


def Controlled0():
    return lambda t: 0.0


# --------------------------------------------------------------------------- main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, cfg: AppConfig, kind="sim", playback_dir=None, realtime=True):
        super().__init__()
        self.cfg = cfg
        self.realtime = realtime
        self.setWindowTitle("PHONOS - acoustic anemometry laboratory")
        self.resize(1500, 950)
        self.session = None
        self.tap = None
        self._start_session(kind, playback_dir)
        self._build_toolbar()
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self.live_tab = LiveTab(self)
        self.est_tab = EstimateTab(self)
        self.char_tab = CharTab(self)
        self.geometry_tab = GeometryTab(self)
        self.config_tab = ConfigTab(self)
        self.exp_tab = ExperimentTab(self)
        self.rec_tab = RecordTab(self)
        self.sim_tab = SimTab(self)
        for w, n in ((self.est_tab, "Airflow estimate"), (self.live_tab, "Signals"),
                     (self.char_tab, "Channel characterisation"), (self.exp_tab, "Experiments"),
                     (self.rec_tab, "Record / playback"), (self.geometry_tab, "Geometry"),
                     (self.config_tab, "Configuration"), (self.sim_tab, "Simulator")):
            self.tabs.addTab(w, n)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        dock = QtWidgets.QDockWidget("Event log", self)
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.n_events = 0
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)
        self._update_origin()

    # ---------------------------------------------------------------- session
    def _start_session(self, kind, playback_dir=None):
        try:
            self.session = Session(self.cfg, kind, playback_dir, realtime=self.realtime)
            self.session.start()
        except Exception as e:
            if kind == "sim":
                raise
            QtWidgets.QMessageBox.critical(None, "PHONOS", f"could not start {kind} backend:\n{e}\n\n"
                                           "Falling back to the simulator.")
            self.session = Session(self.cfg, "sim", realtime=self.realtime)
            self.session.start()
        self.cfg = self.session.cfg
        self.engine = self.session.engine
        self.tap = RawTap(self.engine)
        self.t_started = time.time()
        self.auto_cal_done = False
        self.pending_markers = []
        if self.session.kind == "file":
            self.pending_markers = sorted(getattr(self.session.backend, "markers", []), key=lambda m: m["t"])

    def restart(self, kind=None, playback_dir=None):
        kind = kind or self.session.kind
        if hasattr(self, "exp_tab") and self.exp_tab.runner is not None and not self.exp_tab.runner.done:
            self.exp_tab.runner.abort()
        if hasattr(self, "rec_tab") and self.rec_tab.rec is not None:
            self.rec_tab.toggle()
        self.tap.detach()
        self.session.stop()
        self.cfg = copy.deepcopy(self.cfg)
        if kind == "file" and playback_dir is None:
            playback_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Recording", self.cfg.data_dir)
            if not playback_dir:
                kind = "sim"
        if kind == "wasapi":
            r = QtWidgets.QMessageBox.question(
                self, "Hardware", "The internal speakers will emit continuous tones "
                f"(level {self.cfg.carriers.level:.2f} FS). Disable Windows audio enhancements and "
                "spatial sound first. Continue?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                kind = "sim"
        self._start_session(kind, playback_dir)
        self.est_tab.truth.clear()
        self.char_tab.ch = None
        self.geometry_tab.load_geom(self.cfg.geometry)
        self.config_tab.load_from(self.cfg)
        self.sim_tab.sync_from_scenario()
        self.n_events = 0
        self.log.appendPlainText(f"---- session restarted: {kind} ----")
        self._update_origin()

    def request_calibration(self):
        self.engine.request_calibration(self.cal_s.value())

    # ---------------------------------------------------------------- toolbar
    def _build_toolbar(self):
        tb = self.addToolBar("main")
        tb.setMovable(False)
        self.origin = QtWidgets.QLabel()
        f = self.origin.font()
        f.setBold(True)
        self.origin.setFont(f)
        tb.addWidget(self.origin)
        tb.addSeparator()
        self.kind_box = QtWidgets.QComboBox()
        self.kind_box.addItems(["Simulator", "Hardware (WASAPI)", "Playback..."])
        tb.addWidget(self.kind_box)
        b = QtWidgets.QPushButton("Restart backend")
        b.clicked.connect(lambda: self.restart(["sim", "wasapi", "file"][self.kind_box.currentIndex()]))
        tb.addWidget(b)
        tb.addSeparator()
        self.cal_s = QtWidgets.QDoubleSpinBox(decimals=1, minimum=1, maximum=120, value=5, suffix=" s")
        bc = QtWidgets.QPushButton("Calibrate zero (still air)")
        bc.clicked.connect(self.request_calibration)
        tb.addWidget(bc)
        tb.addWidget(self.cal_s)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" window "))
        self.win_s = QtWidgets.QDoubleSpinBox(decimals=0, minimum=2, maximum=3600, value=30, suffix=" s")
        tb.addWidget(self.win_s)
        self.freeze = QtWidgets.QCheckBox("freeze plots")
        tb.addWidget(self.freeze)
        self.stat = QtWidgets.QLabel()
        self.statusBar().addPermanentWidget(self.stat)

    def _update_origin(self):
        text, col = ORIGIN_STYLE[self.session.kind]
        self.origin.setText(f"  {text}  ")
        self.origin.setStyleSheet(f"background:{col}; color:white; padding:3px; border-radius:3px")
        self.kind_box.setCurrentIndex({"sim": 0, "wasapi": 1, "file": 2}[self.session.kind])

    # ---------------------------------------------------------------- timer
    def tick(self):
        eng = self.engine
        be = self.session.backend
        t_now = be.n / be.fs
        # replay protocol markers during playback (calibration, carrier changes)
        while self.pending_markers and self.pending_markers[0]["t"] <= t_now:
            m = self.pending_markers.pop(0)
            if m.get("plan"):
                eng.set_carriers(CarrierPlan(**m["plan"]))
            if m.get("calibrate"):
                eng.request_calibration(calibration_seconds(m.get("duration_s", 7.0)))
                self.auto_cal_done = True
        if (not self.auto_cal_done and not eng.cal.done and eng._cal_request is None
                and time.time() - self.t_started > 3.0 and eng.mode == "measure"
                and self.exp_tab.runner is None and not self.pending_markers_had_cal()):
            self.auto_cal_done = True
            eng.request_calibration(self.cal_s.value())
            eng.log("automatic zero calibration started (keep air still)")
        if self.session.scenario is not None:
            self.est_tab.record_truth(t_now, self.sim_tab.true_lateral())
        # experiment runner and characterisation progress always advance
        self.exp_tab.refresh(None, t_now)
        self.char_tab.refresh(None, t_now)
        self.rec_tab.refresh(None, t_now)
        ev = eng.events
        if len(ev) > self.n_events:
            for t, txt in ev[self.n_events:]:
                self.log.appendPlainText(f"{t:9.2f} s  {txt}")
            self.n_events = len(ev)
        q = eng.queue
        self.stat.setText(f"t={t_now:.1f} s  queue={len(q.q)}  dropped={q.dropped}  "
                          f"mode={eng.mode}  cal={'yes' if eng.cal.done else 'no'}  "
                          f"carriers L{eng.left} R{eng.right}")
        if self.freeze.isChecked():
            return
        w = self.tabs.currentWidget()
        if w in (self.live_tab, self.est_tab):
            h = eng.history.last(int(self.win_s.value() * eng.out_fs))
            w.refresh(h, t_now)
        elif w is self.sim_tab:
            w.refresh(None, t_now)

    def pending_markers_had_cal(self):
        return self.session.kind == "file" and any(
            m.get("calibrate") for m in getattr(self.session.backend, "markers", []))

    def closeEvent(self, ev):
        self.timer.stop()
        if self.exp_tab.runner is not None and not self.exp_tab.runner.done:
            self.exp_tab.runner.abort()
        if self.rec_tab.rec is not None:
            self.rec_tab.toggle()
        self.session.stop()
        super().closeEvent(ev)


def main(argv=None, kind="sim", cfg_path=None, playback_dir=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv or sys.argv)
    cfg = AppConfig.load(cfg_path) if cfg_path else AppConfig()
    if kind == "wasapi":
        r = QtWidgets.QMessageBox.question(
            None, "PHONOS hardware mode",
            "The internal speakers will emit continuous tones. Disable Windows audio enhancements "
            "and spatial sound for the internal speakers and microphone array first. Continue?")
        if r != QtWidgets.QMessageBox.StandardButton.Yes:
            kind = "sim"
    win = MainWindow(cfg, kind, playback_dir)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
