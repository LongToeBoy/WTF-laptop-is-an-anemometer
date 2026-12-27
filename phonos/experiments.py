"""Automated experimental protocols with operator instructions.

A Protocol is a list of Steps.  The ExperimentRunner walks through them on
the engine's sample clock, records raw audio + measurements with step
markers, and runs the protocol's analysis at the end.  When the backend is
the simulator, each step may also set the ground truth (`sim`), which lets
the complete experiment+analysis chain be tested end-to-end.

Hardware results are only ever produced by running these protocols on the
laptop; nothing here fabricates data.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import metrics
from .datalog import Recorder, _jsonable
from .estimation import REASON_FLAGS

SERIES = ["u", "u_S", "u_M", "common", "c_X", "lf_rms_mean", "amp_mean", "valid"]


@dataclass
class Step:
    label: str
    duration_s: float
    instruction: str
    kind: str = "quiet"            # quiet | flow | flow_left | flow_right | disturbance | ...
    calibrate: bool = False
    plan: dict | None = None       # carrier plan to switch to at step start
    sim: dict = field(default_factory=dict)   # ground truth for the simulator
    ask_reference: bool = False    # prompt operator for a reference anemometer value
    settle_s: float = 1.5


@dataclass
class Protocol:
    name: str
    title: str
    purpose: str
    setup: str
    steps: list
    analysis: str = "generic"

    @property
    def duration_s(self):
        return float(sum(s.duration_s for s in self.steps))


CAL = "Calibrating zero. Keep the air still, do not touch the laptop or move nearby."
QUIET = "Do nothing. Keep air still, stay ~1 m away, do not type or touch the desk."


def _cycle(n, on_s, off_s, on_label, on_text, kind, sim_on, sim_off=None):
    out = []
    for i in range(n):
        out.append(Step(f"{on_label} {i + 1}", on_s, on_text, kind, sim=sim_on))
        out.append(Step(f"off {i + 1}", off_s, "Stop. Remove the airflow and stay still.", "quiet",
                        sim=sim_off or {"u": [0, 0, 0], "jet_u": [0, 0, 0], "jet_dT": 0}))
    return out


FAN_L = ("Point the fan (or blow steadily through a straw from >30 cm) so the airflow "
         "crosses the keyboard FROM THE LEFT TOWARD THE RIGHT (+x), level with the deck.")
FAN_R = ("Point the fan so the airflow crosses the keyboard FROM THE RIGHT TOWARD THE LEFT (-x).")


def protocols(duration_scale=1.0):
    s = duration_scale

    def S(**kw):
        kw["duration_s"] = kw["duration_s"] * s
        return Step(**kw)

    P = {}
    P["baseline"] = Protocol(
        "baseline", "Stationary baseline noise",
        "Noise-equivalent velocity, Allan deviation and minimum detectable velocity at zero flow.",
        "Laptop on a desk, lid at 90 deg, room quiet, no fans/AC blowing on it, operator 1 m away.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet", duration_s=120, instruction=QUIET)], "baseline")
    P["drift"] = Protocol(
        "drift", "Long-term zero drift",
        "Zero stability over tens of minutes (thermal drift of hardware and room).",
        "As baseline. Optionally log room temperature at start and end in the notes.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet", duration_s=1800, instruction=QUIET)], "baseline")
    P["periodic"] = Protocol(
        "periodic", "Periodic airflow detection",
        "Detect a known on/off airflow pattern (lock-in) in each measured channel.",
        "Small USB/desk fan ~50 cm to the LEFT of the laptop, aimed across the keyboard toward "
        "the right, at deck height. Switch it by hand or unplug it. Avoid warm breath.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet", duration_s=10, instruction=QUIET)]
        + _cycle(8, 5 * s, 5 * s, "fan on", "Fan ON. " + FAN_L, "flow", {"u": [1.5, 0, 0]}),
        "periodic")
    P["reversal"] = Protocol(
        "reversal", "Airflow reversal",
        "The sign of the lateral estimate must follow the direction of the flow.",
        "Same fan, alternately placed left (blowing +x) and right (blowing -x) at the same distance.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0)]
        + sum([[S(label=f"left {i + 1}", duration_s=10, instruction="Fan ON at LEFT. " + FAN_L,
                  kind="flow_left", sim={"u": [1.5, 0, 0]}),
                S(label=f"off a{i + 1}", duration_s=8, instruction="Fan off; move it to the RIGHT side.",
                  sim={"u": [0, 0, 0]}),
                S(label=f"right {i + 1}", duration_s=10, instruction="Fan ON at RIGHT. " + FAN_R,
                  kind="flow_right", sim={"u": [-1.5, 0, 0]}),
                S(label=f"off b{i + 1}", duration_s=8, instruction="Fan off; move it to the LEFT side.",
                  sim={"u": [0, 0, 0]})] for i in range(3)], []),
        "reversal")
    P["interference"] = Protocol(
        "interference", "Acoustic interference rejection",
        "False velocity and quality flags while external sound is present.",
        "A phone ~40 cm from the laptop. Prepare (a) speech/music, (b) a 1-10 kHz sweep or white noise.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet 1", duration_s=20, instruction=QUIET),
         S(label="music", duration_s=30, instruction="Play speech or music on the phone at normal level.",
           kind="disturbance", sim={"tone": [3300, 0.02]}),
         S(label="quiet 2", duration_s=20, instruction="Stop playback. " + QUIET, sim={"tone": None}),
         S(label="noise", duration_s=30, instruction="Play white/pink noise or a tone sweep on the phone.",
           kind="disturbance", sim={"tone": [4150, 0.05]}),
         S(label="quiet 3", duration_s=20, instruction="Stop playback. " + QUIET, sim={"tone": None})],
        "disturbance")
    P["thermal"] = Protocol(
        "thermal", "Thermal disturbance without flow",
        "Response to a warm body with no deliberate airflow (buoyant plume only).",
        "A mug of hot water (or your hand) that can be held still ~5 cm above the keyboard centre.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet 1", duration_s=20, instruction=QUIET),
         S(label="warm left", duration_s=30, instruction="Hold the warm object still above the LEFT half "
           "of the keyboard, between left speaker and microphones. Do not blow.", kind="disturbance",
           sim={"jet_dT": 3.0}),
         S(label="quiet 2", duration_s=30, instruction="Remove it. " + QUIET, sim={"jet_dT": 0.0}),
         S(label="room warming", duration_s=60, instruction="Warm the air around the laptop slowly and "
           "UNIFORMLY without any draft: e.g. a fan heater on LOW at >= 1.5 m pointing AWAY from the laptop "
           "(toward a wall), or close the door of a small room with a heater. No direct air jet.",
           kind="scalar_uniform", sim={"dT": 0.5}),
         S(label="quiet 3", duration_s=60, instruction="Switch the heat off. " + QUIET, sim={"dT": 0.0})],
        "disturbance")
    P["vibration"] = Protocol(
        "vibration", "Mechanical vibration",
        "False velocity from structure-borne disturbances.",
        "None.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet 1", duration_s=15, instruction=QUIET),
         S(label="tap desk", duration_s=20, instruction="Tap the desk with a finger ~2x per second, 30 cm from the laptop.",
           kind="disturbance", sim={"vib": 0.02}),
         S(label="quiet 2", duration_s=15, instruction=QUIET, sim={"vib": 0.0}),
         S(label="typing", duration_s=20, instruction="Type continuously on the keyboard (no breathing on it).",
           kind="disturbance", sim={"vib": 0.05}),
         S(label="quiet 3", duration_s=15, instruction=QUIET, sim={"vib": 0.0})], "disturbance")
    P["multipath"] = Protocol(
        "multipath", "Multipath / moving reflector sensitivity",
        "False velocity and multicarrier inconsistency when reflectors move without airflow.",
        "A large book or board. Move SLOWLY (no fanning) to avoid creating airflow.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet 1", duration_s=15, instruction=QUIET),
         S(label="reflector behind", duration_s=20, instruction="Slowly move the book back and forth "
           "30-50 cm BEHIND the screen.", kind="disturbance", sim={"refl_gain": 0.3, "refl_dL": 0.05}),
         S(label="quiet 2", duration_s=15, instruction="Put it down. " + QUIET, sim={"refl_gain": 0.0}),
         S(label="reflector side", duration_s=20, instruction="Slowly move it 20-40 cm to the RIGHT of the laptop.",
           kind="disturbance", sim={"refl_gain": 0.4, "refl_dL": -0.08}),
         S(label="quiet 3", duration_s=15, instruction=QUIET, sim={"refl_gain": 0.0}),
         S(label="hand over", duration_s=20, instruction="Slowly move a hand 10 cm above the keyboard (no fanning).",
           kind="disturbance", sim={"refl_gain": 0.2, "refl_dL": 0.02}),
         S(label="quiet 4", duration_s=15, instruction=QUIET, sim={"refl_gain": 0.0})], "disturbance")
    P["breath"] = Protocol(
        "breath", "Breath vs. airflow discrimination",
        "Separate warm/humid breath (scalar change) from momentum (flow) signatures.",
        "Fan as in 'periodic'. Sit in front of the laptop.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0),
         S(label="quiet 1", duration_s=10, instruction=QUIET),
         S(label="warm exhale", duration_s=10, instruction="Exhale SLOWLY with open mouth ('haaa') toward the "
           "keyboard from 20 cm: warm, humid, little momentum.", kind="disturbance",
           sim={"jet_dT": 6.0, "jet_u": [0.2, 0, 0]}),
         S(label="quiet 2", duration_s=15, instruction=QUIET, sim={"jet_dT": 0.0, "jet_u": [0, 0, 0]}),
         S(label="cool jet", duration_s=10, instruction="Blow FAST through pursed lips ('fff') across the keyboard "
           "from the LEFT: fast, cooler jet.", kind="flow", sim={"jet_dT": 1.0, "jet_u": [4.0, 0, 0]}),
         S(label="quiet 3", duration_s=15, instruction=QUIET, sim={"jet_dT": 0.0, "jet_u": [0, 0, 0]}),
         S(label="fan", duration_s=10, instruction="Fan ON. " + FAN_L, kind="flow", sim={"u": [1.5, 0, 0]}),
         S(label="quiet 4", duration_s=15, instruction="Fan off. " + QUIET, sim={"u": [0, 0, 0]})],
        "disturbance")
    P["repeatability"] = Protocol(
        "repeatability", "Repeatability and reproducibility",
        "Spread of the measured response to the same stimulus across recalibrated repeats. "
        "Run on different days / positions for reproducibility and compare reports.",
        "Fan fixed in position (mark it with tape), as in 'periodic'.",
        sum([[S(label=f"calibrate {r + 1}", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0)]
             + _cycle(4, 6 * s, 6 * s, f"fan on r{r + 1}", "Fan ON (same position). " + FAN_L, "flow",
                      {"u": [1.5, 0, 0]}) for r in range(3)], []), "repeatability")
    levels = [0.5, 1.0, 1.5, 2.5, 4.0]
    P["reference"] = Protocol(
        "reference", "Calibration against a reference anemometer",
        "Gain and offset of the lateral estimate versus an independent anemometer.",
        "Reference (hot-wire or vane) anemometer probe at the keyboard centre, deck height + 3 cm, "
        "sensing the +x component. Fan on the LEFT at several speeds (or distances). After each "
        "flow step type the reference reading (m/s, averaged over the step) when prompted.",
        [S(label="calibrate", duration_s=10, instruction=CAL, calibrate=True, settle_s=0.0)]
        + sum([[S(label=f"level {k + 1}", duration_s=20, instruction=f"Fan setting {k + 1} (increasing). "
                  + FAN_L + " Note the mean reference reading.", kind="flow", ask_reference=True,
                  sim={"u": [v, 0, 0], "ref": v}),
                S(label=f"zero {k + 1}", duration_s=10, instruction="Fan off.", sim={"u": [0, 0, 0]})]
               for k, v in enumerate(levels)], []), "reference")
    return P


def carrier_comparison_protocol(plans, duration_scale=1.0):
    steps = []
    for i, pl in enumerate(plans):
        steps += [Step(f"plan {i + 1} calibrate", 10 * duration_scale, CAL, calibrate=True,
                       plan=pl, settle_s=2.0),
                  Step(f"plan {i + 1} quiet", 30 * duration_scale, QUIET)]
        steps += _cycle(3, 5 * duration_scale, 5 * duration_scale, f"plan {i + 1} fan on",
                        "Fan ON. " + FAN_L, "flow", {"u": [1.5, 0, 0]})
    return Protocol("carriers", "Carrier frequency comparison",
                    "NEV and response for different carrier sets under identical conditions.",
                    "Fan as in 'periodic'.", steps, "carriers")


# ======================================================================
# The receiver output is time-aligned by its DC group delay, so the smoothed
# response to the *next* step starts slightly before that step's marker.
# Excluding the last END_GUARD_S of every window keeps it out of the stats.
END_GUARD_S = 0.5


def end_guard(duration_s):
    return min(END_GUARD_S, 0.1 * duration_s)


def calibration_seconds(step_duration_s):
    """Zero-calibration length for a calibrate step: it must finish inside the
    step (the next step may switch the flow on), leaving ~2 s of margin for
    filter warm-up and pipeline latency."""
    d = float(step_duration_s)
    return d - 2.0 if d >= 5.0 else max(0.6 * d, 0.3)


class ExperimentRunner:
    """Walks a Protocol on the engine's sample clock (call update() often)."""

    def __init__(self, engine, protocol: Protocol, out_dir, sim_scenario=None,
                 reference_callback=None, save_raw=True):
        self.engine = engine
        self.p = protocol
        self.out = Path(out_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{protocol.name}"
        self.sim = sim_scenario
        self.reference_callback = reference_callback
        self.i = -1
        self.t_step = None
        self._t_end = None
        self.windows = []          # (label, kind, t0, t1, step)
        self.step_starts = []      # backend time at which each step began
        self.references = {}
        self.done = False
        self.results = None
        self.recorder = Recorder(engine, self.out, save_raw=save_raw, note=protocol.title)
        self.t0 = self.now()
        self._advance()

    def now(self):
        return self.engine.backend.n / self.engine.fs

    @property
    def step(self):
        return self.p.steps[self.i] if 0 <= self.i < len(self.p.steps) else None

    def remaining(self):
        st = self.step
        return 0.0 if st is None else max(0.0, self.t_step + st.duration_s - self.now())

    def elapsed(self):
        return self.now() - self.t0

    def _apply_sim(self, d):
        sc = self.sim
        if sc is None or not d:
            return
        if "u" in d:
            sc.u.set(d["u"])
        if "dT" in d:
            sc.dT.set(d["dT"])
        if sc.jets:
            if "jet_u" in d:
                sc.jets[0].u.set(d["jet_u"])
            if "jet_dT" in d:
                sc.jets[0].dT.set(d["jet_dT"])
        if sc.reflectors:
            if "refl_gain" in d:
                sc.reflectors[0].gain = d["refl_gain"]
            if "refl_dL" in d:
                amp = d["refl_dL"]
                t0 = self.now()
                sc.reflectors[0].dL = lambda t, a=amp, t0=t0: a * np.sin(2 * np.pi * 0.25 * (t - t0))
        if "tone" in d:
            sc.tones = [] if d["tone"] is None else [(d["tone"][0], d["tone"][1], self.now(), 1e9)]
        if "vib" in d:
            a = float(d["vib"])
            sc.vibration = None if a == 0 else (lambda t, a=a: a * np.sin(2 * np.pi * 7.0 * t))

    def _close_step(self, now):
        st = self.step
        settle = min(st.settle_s, 0.4 * st.duration_s)
        self.windows.append((st.label, st.kind, self.t_step + settle,
                             now - end_guard(now - self.t_step), st, self.t_step))
        if st.ask_reference:
            v = None
            if self.reference_callback is not None:
                v = self.reference_callback(st)
            elif "ref" in st.sim and self.sim is not None:
                v = st.sim["ref"]          # simulator ground truth stands in for the operator
            if v is not None:
                self.references[st.label] = float(v)

    def _advance(self):
        now = self.now()
        if self.step is not None:
            self._close_step(now)
        self.i += 1
        if self.i >= len(self.p.steps):
            self._t_end = now      # wait in update() for the pipeline to catch up
            return
        st = self.step
        self.t_step = now
        if st.plan is not None:
            from .config import CarrierPlan
            self.engine.set_carriers(CarrierPlan(**st.plan))
        self._apply_sim(st.sim)
        if st.calibrate:
            self.engine.request_calibration(calibration_seconds(st.duration_s))
        self.recorder.mark(st.label, kind=st.kind, instruction=st.instruction,
                           duration_s=st.duration_s, settle_s=st.settle_s,
                           calibrate=st.calibrate, plan=st.plan, protocol=self.p.name)
        self.engine.log(f"[{self.p.name}] step {self.i + 1}/{len(self.p.steps)}: "
                        f"{st.label} - {st.instruction}")

    def update(self):
        if self.done:
            return
        if self.step is None:
            h = self.engine.history.last(1, keys=["t"])
            t_last = float(h["t"][-1]) if h else -np.inf
            if t_last >= self._t_end - 0.05 or self.now() - self._t_end > 5.0:
                self._finish()
            return
        if self.now() - self.t_step >= self.step.duration_s:
            self._advance()

    def abort(self):
        if not self.done:
            self.engine.log(f"[{self.p.name}] aborted")
            if self.step is not None:
                self._close_step(self.now())
            self._finish(aborted=True)

    def _finish(self, aborted=False):
        self.done = True
        self.recorder.stop()
        n_new = self.engine.history.n - self.recorder.hist_start
        h = self.engine.history.last(n_new) if n_new > 0 else {}
        self.results = analyze(self.p, h, self.windows, self.engine.out_fs, self.references,
                               data_kind=data_kind_of(self.engine.backend),
                               b_geom=self.engine.estimator.b_geom)
        self.results["aborted"] = aborted
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1, default=_jsonable))
        (self.out / "windows.json").write_text(json.dumps(
            [{"label": w[0], "kind": w[1], "t0": w[2], "t1": w[3], "t_start": w[5]}
             for w in self.windows], indent=1))
        (self.out / "report.md").write_text(report_text(self.p, self.results), encoding="utf-8")
        self.engine.log(f"[{self.p.name}] finished; report: {self.out / 'report.md'}")


def data_kind_of(backend):
    name = getattr(backend, "name", "")
    return {"sim": "sim", "file": "playback"}.get(name, "hardware")


# ======================================================================
def _derived(h):
    d = dict(h)
    if "lf_rms" in h:
        x = np.asarray(h["lf_rms"], float)
        d["lf_rms_mean"] = np.nanmean(x.reshape(len(x), -1), axis=1) if x.ndim > 1 else x
    if "amp_ratio" in h:
        x = np.asarray(h["amp_ratio"], float)
        x = x.reshape(len(x), -1) if x.ndim > 1 else x[:, None]
        with np.errstate(all="ignore"):
            ok = np.isfinite(x).any(axis=1)
            out = np.full(len(x), np.nan)
            out[ok] = np.nanmean(x[ok], axis=1)
        d["amp_mean"] = out
    return d


STAT_KEYS = ["u", "u_S", "u_M", "common", "c_X", "c_S", "c_M", "dT_if_thermal", "lf_rms_mean",
             "amp_mean", "u_sigma", "sm_z", "x_z"]


def window_stats(h, t0, t1):
    t = h["t"]
    m = (t >= t0) & (t < t1)
    out = {"n": int(m.sum()), "t0": float(t0), "t1": float(t1)}
    if m.sum() == 0:
        return out
    v = np.asarray(h["valid"][m]).astype(bool) if "valid" in h else np.ones(m.sum(), bool)
    out["valid_fraction"] = float(np.mean(v))
    if "flags" in h:
        fl = np.nan_to_num(np.asarray(h["flags"][m], float)).astype(np.int64)
        out["flag_fraction"] = {k: float(np.mean((fl & bit) != 0))
                                for k, (bit, _) in REASON_FLAGS.items()}
    for k in STAT_KEYS:
        if k in h:
            x = np.asarray(h[k][m], float)
            fin = np.isfinite(x)
            out[k + "_mean"] = float(np.mean(x[fin])) if fin.any() else np.nan
            out[k + "_std"] = float(np.std(x[fin])) if fin.any() else np.nan
            if k == "u":
                xv = x[v & fin]
                out["u_valid_mean"] = float(np.mean(xv)) if len(xv) else np.nan
                out["u_sem"] = (float(np.std(x[fin]) / np.sqrt(max(_neff(x[fin]), 1)))
                                if fin.sum() > 3 else np.nan)
    return out


def _neff(x):
    if len(x) < 4:
        return len(x)
    r1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    r1 = float(np.clip(np.nan_to_num(r1), 0, 0.995))
    return len(x) * (1 - r1) / (1 + r1)


def _w_start(w):
    return w[5] if len(w) > 5 else w[2]


def analyze(p: Protocol, h, windows, rate, references=None, data_kind="unknown", b_geom=None):
    res = {"protocol": p.name, "title": p.title, "data_kind": data_kind,
           "steps": [], "summary": {}}
    if not h or "t" not in h or len(h["t"]) == 0:
        res["summary"]["error"] = "no data"
        return res
    h = _derived(h)
    for w in windows:
        label, kind, t0, t1 = w[:4]
        ws = window_stats(h, t0, t1)
        ws.update({"label": label, "kind": kind})
        res["steps"].append(ws)
    t = h["t"]
    summ = res["summary"]
    quiet = [w for w in windows if w[1] == "quiet" and not w[4].calibrate]
    if quiet:
        w = max(quiet, key=lambda w: w[3] - w[2])     # longest quiet window -> noise
        m = (t >= w[2]) & (t < w[3])
        for k, name in [("u", "noise_u"), ("u_S", "noise_u_S"), ("u_M", "noise_u_M")]:
            if k in h:
                summ[name] = metrics.noise_summary(h[k][m], rate)
        if "common" in h:
            summ["noise_common_s"] = metrics.noise_summary(h["common"][m], rate)
        summ["quiet_valid_fraction"] = float(np.mean(h["valid"][m])) if m.any() else np.nan
        summ["noise_window"] = w[0]
    if p.analysis in ("periodic", "repeatability", "carriers"):
        on = [w for w in windows if w[1] == "flow"]
        if on:
            period = (_w_start(on[1]) - _w_start(on[0])) if len(on) > 1 else 2 * (on[0][3] - _w_start(on[0]))
            tstart = _w_start(on[0])
            tend = on[-1][3] + period / 2
            m = (t >= tstart) & (t < tend)
            # stimulus = recorded flow-step intervals (exact even if irregular)
            onw = [(w[5], w[5] + w[4].duration_s) for w in on]
            li = {}
            for k in ["u", "u_S", "u_M", "common", "c_X", "lf_rms_mean", "amp_mean"]:
                if k in h:
                    li[k] = metrics.lockin(h[k][m], t[m], period, 0.5, tstart, on_windows=onw)
            summ["lockin"] = li
            summ["period_s"] = float(period)
            sr = [metrics.step_response(h["u"], t, _w_start(w), pre=min(3.0, period / 2 - 0.1),
                                        post=w[3] - _w_start(w)) for w in on]
            sr = [x for x in sr if "rise_10_90_s" in x]
            if sr:
                summ["rise_10_90_s_median"] = float(np.median([x["rise_10_90_s"] for x in sr]))
                summ["t90_s_median"] = float(np.median([x["t90_s"] for x in sr]))
            on_means = [s.get("u_mean", np.nan) for s in res["steps"] if s["kind"] == "flow"]
            summ["flow_step_mean_u"] = float(np.nanmean(on_means)) if np.isfinite(on_means).any() else np.nan
            summ["flow_step_std_u"] = float(np.nanstd(on_means)) if np.isfinite(on_means).any() else np.nan
    if p.analysis == "repeatability":
        reps = {}
        for s in res["steps"]:
            if s["kind"] == "flow":
                r = s["label"].split(" ")[2] if len(s["label"].split(" ")) > 2 else "r?"
                reps.setdefault(r, []).append(s.get("u_mean", np.nan))
        means = [float(np.nanmean(v)) for v in reps.values()]
        summ["repeat_means"] = means
        summ["repeatability_std_mps"] = float(np.nanstd(means, ddof=1)) if len(means) > 1 else np.nan
    if p.analysis == "carriers":
        plans = {}
        for s in res["steps"]:
            key = s["label"].split(" ")[1]
            plans.setdefault(key, []).append(s)
        comp = {}
        for k, ss in plans.items():
            q = [x for x in ss if x["kind"] == "quiet" and "quiet" in x["label"]]
            f = [x for x in ss if x["kind"] == "flow"]
            comp[k] = {"quiet_u_std": q[0].get("u_std", np.nan) if q else np.nan,
                       "flow_u_mean": float(np.nanmean([x.get("u_mean", np.nan) for x in f])) if f else np.nan,
                       "valid_fraction_quiet": q[0].get("valid_fraction", np.nan) if q else np.nan}
        summ["carriers"] = comp
    if p.analysis == "reversal":
        def collect(kind):
            xs = [h["u"][(t >= w[2]) & (t < w[3])] for w in windows if w[1] == kind]
            return np.concatenate(xs) if xs else np.array([])
        a, b = collect("flow_left"), collect("flow_right")
        if len(a) and len(b):
            summ["left_mean_u"] = float(np.nanmean(a))
            summ["right_mean_u"] = float(np.nanmean(b))
            summ["left_minus_right"] = metrics.two_group_test(a, b)
            summ["sign_correct"] = bool(np.nanmean(a) > 0 > np.nanmean(b))
            summ["asymmetry"] = float((np.nanmean(a) + np.nanmean(b)) /
                                      max(abs(np.nanmean(a) - np.nanmean(b)) / 2, 1e-12))
    if p.analysis == "disturbance":
        q = [s for s in res["steps"] if s["kind"] == "quiet" and s.get("n", 0) > 0
             and "calibrate" not in s["label"]]
        if q:
            base_std = float(np.nanmean([s.get("u_std", np.nan) for s in q]))
            base_mean = float(np.nanmean([s.get("u_mean", np.nan) for s in q]))
            base_vf = float(np.nanmean([s.get("valid_fraction", np.nan) for s in q]))
            summ["quiet_u_mean"], summ["quiet_u_std"], summ["quiet_valid_fraction"] = base_mean, base_std, base_vf
            sig = []
            for s in res["steps"]:
                if s["kind"] in ("quiet",) or s.get("n", 0) == 0:
                    continue
                d = s.get("u_mean", np.nan) - base_mean
                sig.append({
                    "label": s["label"], "kind": s["kind"],
                    "false_u_mps": d,
                    "false_u_z": d / base_std if base_std > 0 else np.nan,
                    "u_std_ratio": s.get("u_std", np.nan) / base_std if base_std > 0 else np.nan,
                    "valid_fraction": s.get("valid_fraction"),
                    "common_s": s.get("common_mean"), "x_s": s.get("c_X_mean"),
                    "u_S": s.get("u_S_mean"), "u_M": s.get("u_M_mean"),
                    "dT_if_thermal_K": s.get("dT_if_thermal_mean"),
                    "lf_rms": s.get("lf_rms_mean_mean"), "amp_ratio": s.get("amp_mean_mean"),
                    "sm_z": s.get("sm_z_mean"), "x_z": s.get("x_z_mean"),
                    "flags": {k: v for k, v in s.get("flag_fraction", {}).items() if v >= 0.05},
                    "class": classify_signature(s, base_mean, base_std),
                })
            summ["signatures"] = sig
    # empirical scalar-response vector (drift / uniform warming)
    if b_geom is not None and "dtau" in h:
        seg = None
        uni = [i for i, w in enumerate(windows) if w[1] == "scalar_uniform"]
        if uni:
            i = uni[0]
            a = windows[i - 1][2] if i > 0 and windows[i - 1][1] == "quiet" else _w_start(windows[i])
            b = windows[i + 1][3] if i + 1 < len(windows) else windows[i][3]
            seg = (a, b, "uniform warming step")
        elif p.analysis == "baseline" and quiet:
            w = max(quiet, key=lambda w: w[3] - w[2])
            if w[3] - w[2] >= 300:
                seg = (w[2], w[3], "slow drift during quiet window")
        if seg is not None:
            m = (t >= seg[0]) & (t < seg[1])
            if "flags" in h:   # drop warm-up, glitch, clipping, interference, multicarrier
                fl = np.nan_to_num(np.asarray(h["flags"], float)).astype(np.int64)
                m &= (fl & (1 | 2 | 4 | 8 | 16)) == 0
            sv = metrics.scalar_vector(h["dtau"][m], t[m], b_geom)
            sv["source"] = seg[2]
            summ["scalar_vector"] = sv
    if p.analysis == "reference" and references:
        xs, ys, ss = [], [], []
        for s in res["steps"]:
            if s["label"] in references:
                xs.append(references[s["label"]])
                ys.append(s.get("u_mean", np.nan))
                ss.append(max(s.get("u_sem", np.nan), 1e-6))
        summ["reference_pairs"] = [[float(a), float(b)] for a, b in zip(xs, ys)]
        summ["regression"] = metrics.reference_regression(xs, ys)
    return res


def classify_signature(s, base_mean=0.0, base_std=np.nan):
    """Heuristic label for a disturbance window (documented in docs/THEORY.md).

    Evidence used, in order:
      acoustic interference : noise rise at the silent probe tones / clipping
      multipath / reflector : multicarrier phase inconsistency on a path (a
                              change of path *delay* is frequency-independent;
                              a change of *interference between paths* is not)
      scalar (thermal/humid): large fitted dT (or common mode), no lateral u
      non-uniform           : S and M baselines disagree (|S-M z| >= 3)
      flow-like             : significant lateral u, S and M agree, no flags
    Rejected (invalid) estimates are labelled as such; the label is about
    which physical mechanism best matches, not proof of it.
    """
    ff = s.get("flag_fraction", {})
    z = abs((s.get("u_mean", np.nan) - base_mean) / base_std) if base_std and base_std > 0 else np.nan
    smz = abs(s.get("sm_z_mean", np.nan))
    dT = abs(s.get("dT_if_thermal_mean", np.nan))
    vf = s.get("valid_fraction", 1.0) or 0.0
    tag = "" if vf >= 0.5 else " [estimates rejected]"
    if ff.get("interference", 0) >= 0.2 or ff.get("clipping", 0) >= 0.2:
        return "acoustic interference" + tag
    if ff.get("multicarrier", 0) >= 0.2 or ff.get("ambiguity", 0) >= 0.2:
        return "multipath / reflector change" + tag
    if ff.get("glitch", 0) >= 0.2:
        return "audio timing glitch" + tag
    sig_u = np.isfinite(z) and z >= 5
    if np.isfinite(smz) and smz >= 3:
        if np.isfinite(dT) and dT > 0.2:
            return "local scalar (warm/humid air) with non-uniform field" + tag
        return "non-uniform flow or scalar field (S vs M disagree)" + tag
    if sig_u:
        return ("flow-like" + tag) if vf >= 0.5 else "flow-like but inconsistent" + tag
    if np.isfinite(dT) and dT > 0.2:
        return "uniform scalar change (temperature/humidity-like)" + tag
    if ff.get("model", 0) >= 0.2:
        return "model mismatch (unexplained)" + tag
    return "none detected" + tag


# ======================================================================
DATA_LABEL = {"sim": "SIMULATED DATA (synthetic ground truth, not a hardware result)",
              "playback": "OFFLINE RE-PROCESSING of a recording (origin: see meta.json)",
              "hardware": "HARDWARE MEASUREMENT on the physical device"}


def _fmt(v, unit="", digits=3):
    if v is None:
        return "n/a"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.floating, np.integer)):
        v = float(v)
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.{digits}g} {unit}".strip()
    return f"{v} {unit}".strip()


def report_text(p: Protocol, res) -> str:
    kind = res.get("data_kind", "unknown")
    L = [f"# {p.title}", "", f"**Data origin: {DATA_LABEL.get(kind, kind)}**", "",
         f"Protocol `{p.name}`. Purpose: {p.purpose}", "", f"Setup: {p.setup}", ""]
    if res.get("aborted"):
        L += ["**Run was aborted; results cover the completed part only.**", ""]
    s = res.get("summary", {})
    if "error" in s:
        return "\n".join(L + [f"Error: {s['error']}"])
    L += ["## Steps", "", "| step | kind | n | valid | u mean (m/s) | u std (m/s) | u_S (m/s) | u_M (m/s) | X z | S-M z |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for st in res["steps"]:
        L.append(f"| {st['label']} | {st['kind']} | {st['n']} | {_fmt(st.get('valid_fraction'), '', 2)} | "
                 f"{_fmt(st.get('u_mean'))} | {_fmt(st.get('u_std'))} | {_fmt(st.get('u_S_mean'))} | "
                 f"{_fmt(st.get('u_M_mean'))} | {_fmt(st.get('x_z_mean'), '', 2)} | {_fmt(st.get('sm_z_mean'), '', 2)} |")
    L.append("")
    if "noise_u" in s and s["noise_u"]:
        n = s["noise_u"]
        L += [f"## Zero-flow noise (window '{s.get('noise_window')}', {_fmt(n.get('duration_s'), 's')})", "",
              f"- mean offset: {_fmt(n.get('mean_mps'), 'm/s')}; std: {_fmt(n.get('std_mps'), 'm/s')}",
              f"- noise-equivalent velocity (Allan dev. at 1 s): {_fmt(n.get('nev_1s_mps'), 'm/s')}",
              f"- minimum detectable velocity (3 x NEV, 1 s): {_fmt(n.get('mdv_1s_mps'), 'm/s')}",
              f"- Allan minimum: {_fmt(n.get('allan_min_mps'), 'm/s')} at tau = {_fmt(n.get('allan_min_tau_s'), 's')}",
              f"- linear drift: {_fmt(n.get('drift_mps_per_h'), 'm/s per h')}",
              f"- valid fraction: {_fmt(s.get('quiet_valid_fraction'), '', 3)}"]
        for k, lab in [("noise_u_S", "speaker-baseline u_S"), ("noise_u_M", "mic-baseline u_M")]:
            if s.get(k):
                L.append(f"- {lab}: NEV(1 s) {_fmt(s[k].get('nev_1s_mps'), 'm/s')}, "
                         f"std {_fmt(s[k].get('std_mps'), 'm/s')}")
        L.append("")
    if "lockin" in s:
        L += [f"## Lock-in detection (period {_fmt(s.get('period_s'), 's')})", "",
              "| series | step amplitude | std. error | z |", "|---|---|---|---|"]
        for k, v in s["lockin"].items():
            L.append(f"| {k} | {_fmt(v.get('amplitude'))} | {_fmt(v.get('se'))} | {_fmt(v.get('z'), '', 3)} |")
        L += ["", f"- mean u over flow steps: {_fmt(s.get('flow_step_mean_u'), 'm/s')} "
                  f"(step-to-step std {_fmt(s.get('flow_step_std_u'), 'm/s')})",
              f"- median 10-90 % rise time: {_fmt(s.get('rise_10_90_s_median'), 's')}; "
              f"median t90: {_fmt(s.get('t90_s_median'), 's')}",
              "- |z| > 5 on `u` is required to call the airflow pattern detected.", ""]
    if "repeatability_std_mps" in s:
        L += ["## Repeatability", "",
              f"- per-repeat mean u: {', '.join(_fmt(x) for x in s['repeat_means'])} m/s",
              f"- repeatability (std between recalibrated repeats): {_fmt(s['repeatability_std_mps'], 'm/s')}", ""]
    if "carriers" in s:
        L += ["## Carrier plan comparison", "", "| plan | quiet u std (m/s) | flow u mean (m/s) | valid (quiet) |",
              "|---|---|---|---|"]
        for k, v in s["carriers"].items():
            L.append(f"| {k} | {_fmt(v['quiet_u_std'])} | {_fmt(v['flow_u_mean'])} | {_fmt(v['valid_fraction_quiet'], '', 2)} |")
        L.append("")
    if "sign_correct" in s:
        d = s.get("left_minus_right", {})
        L += ["## Reversal", "",
              f"- mean u, fan left (+x expected): {_fmt(s['left_mean_u'], 'm/s')}",
              f"- mean u, fan right (-x expected): {_fmt(s['right_mean_u'], 'm/s')}",
              f"- difference: {_fmt(d.get('diff'), 'm/s')} +/- {_fmt(d.get('se'), 'm/s')} (z = {_fmt(d.get('z'), '', 3)})",
              f"- sign follows direction: **{s['sign_correct']}**; asymmetry (sum/half-difference): {_fmt(s.get('asymmetry'))}", ""]
    if "signatures" in s:
        L += ["## Disturbance signatures (relative to quiet steps)", "",
              f"Quiet reference: u = {_fmt(s.get('quiet_u_mean'), 'm/s')} +/- {_fmt(s.get('quiet_u_std'), 'm/s')}", "",
              "| step | false u (m/s) | z | std ratio | valid | dT if thermal (K) | X z | S-M z | classification |",
              "|---|---|---|---|---|---|---|---|---|"]
        for g in s["signatures"]:
            L.append(f"| {g['label']} | {_fmt(g['false_u_mps'])} | {_fmt(g['false_u_z'], '', 3)} | "
                     f"{_fmt(g['u_std_ratio'], '', 3)} | {_fmt(g['valid_fraction'], '', 2)} | "
                     f"{_fmt(g['dT_if_thermal_K'])} | {_fmt(g['x_z'], '', 2)} | {_fmt(g['sm_z'], '', 2)} | {g['class']} |")
        L += ["", "Classification is heuristic (see docs/THEORY.md, 'Distinguishing disturbances').", ""]
    if "scalar_vector" in s:
        v = s["scalar_vector"]
        L += ["## Empirical scalar-response vector", ""]
        if v.get("ok"):
            L += [f"Source: {v['source']}; {v['n_blocks']} blocks; common-mode span "
                  f"{_fmt(v['span_common_s'] * 1e9, 'ns')}; SNR {_fmt(v['snr'])}", "",
                  "| path | beta (rel. to common) | s per K-equiv. (ns/K) | r^2 |", "|---|---|---|---|"]
            for n, b_, x, r2 in zip(["L->M1", "L->M2", "R->M1", "R->M2"], v["beta"],
                                    v["vector_s_per_K"], v["r2_per_path"]):
                L.append(f"| {n} | {_fmt(b_, '', 4)} | {_fmt(x * 1e9, '', 5)} | {_fmt(r2, '', 3)} |")
            L += ["", "Apply it as `estimator.scalar_vector_s_per_K` (GUI: Configuration tab) only if every "
                  "r^2 is close to 1 and no airflow was present. With it, a uniform temperature/humidity change "
                  "is fitted instead of being rejected as a model mismatch.", ""]
        else:
            L += [f"Not estimated: {v.get('reason')}", ""]
    if "regression" in s and s["regression"]:
        r = s["regression"]
        L += ["## Reference anemometer comparison", "",
              "| reference (m/s) | PHONOS u (m/s) |", "|---|---|"]
        L += [f"| {_fmt(a)} | {_fmt(b)} |" for a, b in s["reference_pairs"]]
        L += ["", f"- gain: {_fmt(r['gain'], '', 4)} (95 % CI {_fmt(r['gain_ci95'][0], '', 4)} to {_fmt(r['gain_ci95'][1], '', 4)})",
              f"- offset: {_fmt(r['offset_mps'], 'm/s')} (95 % CI {_fmt(r['offset_ci95'][0])} to {_fmt(r['offset_ci95'][1])})",
              f"- rms residual: {_fmt(r['rms_residual_mps'], 'm/s')}; correction factor 1/gain = {_fmt(r['correction_factor'], '', 4)}",
              "- Note: PHONOS senses a path-averaged lateral component; a point reference measures a local value. "
              "The gain therefore includes the flow-profile factor and is valid only for this setup.", ""]
    if kind == "sim":
        L += ["---", "These numbers come from the acoustic simulator. They validate the software chain and "
              "show the performance possible under the simulated noise model; they are NOT measurements of the laptop."]
    return "\n".join(L) + "\n"
