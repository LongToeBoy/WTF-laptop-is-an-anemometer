"""Offline analysis of recordings.

* `reprocess(dir)`   re-runs the complete receiver/estimator chain on the raw
  rx/tx streams of a recording (optionally with a modified configuration),
  replaying calibrations and carrier-plan changes at the recorded markers.
  This makes every hardware experiment re-analysable with improved
  algorithms, and is how algorithm changes are compared on identical data.
* `analyze_recording(dir)` evaluates the protocol windows of a recording
  (using stored measurements, or a reprocessed history).
* `plot_recording(dir)` writes overview PNGs with matplotlib.

The data origin (hardware / simulated) stored in meta.json is propagated to
every output so simulated and measured results cannot be confused.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .config import AppConfig, CarrierPlan
from .datalog import FileBackend, load_recording, _jsonable
from .engine import Engine
from . import experiments as ex
from . import metrics


def _origin(meta):
    k = meta.get("data_kind", "unknown")
    return {"simulated": "sim", "sim": "sim", "hardware": "hardware",
            "playback": "playback"}.get(k, k)


def reprocess(directory, cfg: AppConfig | None = None, modify=None, progress=None):
    """Re-run the DSP chain on a recording. Returns (engine, history dict).

    cfg     configuration to use (default: the one stored in the recording)
    modify  optional callable(cfg) that edits the configuration in place
    """
    rec = load_recording(directory)
    meta = rec["meta"]
    if "rx" not in rec:
        raise ValueError("recording has no raw audio (saved with save_raw=False)")
    cfg = copy.deepcopy(cfg) if cfg is not None else AppConfig.from_dict(meta["config"])
    markers = sorted(rec.get("markers", []), key=lambda m: m["t"])
    first_plan = next((m["plan"] for m in markers if m.get("plan")), None)
    if first_plan:
        cfg.carriers = CarrierPlan(**first_plan)
    if modify is not None:
        modify(cfg)
    be = FileBackend(directory)
    eng = Engine(cfg, be, autostart_worker=False)
    pending = list(markers)
    total = len(be.rx)
    k = 0
    while True:
        t_now = be.n / be.fs
        while pending and pending[0]["t"] <= t_now + 1e-9:
            m = pending.pop(0)
            if m.get("plan") and m is not markers[0]:
                eng.set_carriers(CarrierPlan(**m["plan"]))
            if m.get("calibrate"):
                eng.request_calibration(ex.calibration_seconds(m.get("duration_s", 7.0)))
        if not be.step(10):
            break
        eng.process_pending(100000)
        k += 1
        if progress is not None and k % 100 == 0:
            progress((be.n - be.first) / total)
    eng.process_pending(100000)
    return eng, eng.history.all()


def windows_from_markers(markers, t_end):
    """Rebuild the protocol analysis windows from recorded step markers."""
    ms = sorted(markers, key=lambda m: m["t"])
    out = []
    for i, m in enumerate(ms):
        t0 = m["t"]
        t1 = ms[i + 1]["t"] if i + 1 < len(ms) else t_end
        dur = t1 - t0
        settle = min(m.get("settle_s", 1.5), 0.4 * dur)
        st = ex.Step(m["label"], dur, m.get("instruction", ""), m.get("kind", "quiet"),
                     calibrate=bool(m.get("calibrate")), plan=m.get("plan"),
                     settle_s=m.get("settle_s", 1.5))
        out.append((m["label"], m.get("kind", "quiet"), t0 + settle, t1 - ex.end_guard(dur), st, t0))
    return out


def find_protocol(name):
    if not name:
        return None
    P = ex.protocols()
    if name in P:
        return P[name]
    if name == "carriers":
        return ex.carrier_comparison_protocol([])
    return None


def analyze_recording(directory, hist=None, write=True, tag="offline"):
    """Protocol analysis of a recording; writes <dir>/<tag>_results.json + report."""
    rec = load_recording(directory)
    meta = rec["meta"]
    h = hist if hist is not None else rec.get("hist", {})
    markers = rec.get("markers", [])
    name = next((m.get("protocol") for m in markers if m.get("protocol")), None)
    p = find_protocol(name) or ex.Protocol("recording", "Free recording", "Manual recording.",
                                           "-", [], "generic")
    t_end = float(np.nanmax(h["t"])) if h and len(h.get("t", [])) else 0.0
    if markers:
        windows = windows_from_markers(markers, t_end)
    elif h and len(h.get("t", [])):
        t = h["t"]
        windows = [("all", "quiet", float(t[0]), t_end + 1e-9,
                    ex.Step("all", t_end - t[0], ""), float(t[0]))]
    else:
        windows = []
    kind = _origin(meta)
    if hist is not None and kind != "sim":
        kind = f"{kind} (reprocessed offline)"
    res = ex.analyze(p, h, windows, meta.get("out_fs", 50.0), data_kind=kind)
    if write:
        d = Path(directory)
        (d / f"{tag}_results.json").write_text(json.dumps(res, indent=1, default=_jsonable))
        (d / f"{tag}_report.md").write_text(ex.report_text(p, res), encoding="utf-8")
    return p, res


def compare_configs(directory, variants: dict):
    """Reprocess one recording under several configurations.

    variants: {name: modify(cfg)}.  Returns {name: zero-flow noise summary of u
    over the longest quiet window, plus valid fraction}.  Identical raw data,
    so differences are due to the algorithm/configuration only.
    """
    out = {}
    for name, mod in variants.items():
        eng, h = reprocess(directory, modify=mod)
        p, res = analyze_recording(directory, hist=h, write=False)
        out[name] = {"noise_u": res["summary"].get("noise_u", {}),
                     "steps": [(s["label"], s.get("u_mean"), s.get("u_std"), s.get("valid_fraction"))
                               for s in res["steps"]]}
    return out


def plot_recording(directory, hist=None, out=None):
    """Overview figure: velocity estimates, contrasts, quality, Allan deviation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rec = load_recording(directory)
    h = hist if hist is not None else rec.get("hist", {})
    meta = rec["meta"]
    if not h or "t" not in h:
        raise ValueError("no measurements")
    t = h["t"]
    v = np.asarray(h.get("valid", np.ones_like(t)), bool)
    fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    kind = _origin(meta)
    fig.suptitle(f"{Path(directory).name}  [{ex.DATA_LABEL.get(kind, kind)}]", fontsize=10)
    a = ax[0]
    a.plot(t, h["u_S"], lw=0.7, label="u_S (speaker baseline)")
    a.plot(t, h["u_M"], lw=0.7, label="u_M (mic baseline)")
    u = np.where(v, h["u"], np.nan)
    a.plot(t, u, "k", lw=1, label="u (GLS, valid only)")
    if "u_sigma" in h:
        a.fill_between(t, u - 1.96 * h["u_sigma"], u + 1.96 * h["u_sigma"], color="k", alpha=0.15,
                       label="95 % interval")
    a.set_ylabel("lateral u (m/s)")
    a.legend(fontsize=7, loc="upper right")
    a = ax[1]
    for k in ["c_S", "c_M", "c_X"]:
        if k in h:
            a.plot(t, np.asarray(h[k]) * 1e9, lw=0.7, label=k)
    a.set_ylabel("contrast (ns)")
    a.legend(fontsize=7)
    a = ax[2]
    a.plot(t, np.asarray(h["common"]) * 1e6, lw=0.7, label="common mode")
    a.set_ylabel("common (us)")
    if "dT_if_thermal" in h:
        b = a.twinx()
        b.plot(t, h["dT_if_thermal"], "r", lw=0.5, alpha=0.6)
        b.set_ylabel("dT if thermal (K)", color="r")
    a = ax[3]
    if "snr_db" in h:
        s = np.asarray(h["snr_db"])
        s = s.reshape(len(s), -1)
        a.plot(t, np.nanmin(s, axis=1), lw=0.7, label="min carrier SNR")
        a.plot(t, np.nanmedian(s, axis=1), lw=0.7, label="median carrier SNR")
    a.set_ylabel("SNR (dB)")
    b = a.twinx()
    b.plot(t, v.astype(float), "g", lw=0.6)
    b.set_ylabel("valid", color="g")
    a.legend(fontsize=7)
    a = ax[4]
    for k in ["sm_z", "x_z"]:
        if k in h:
            a.plot(t, h[k], lw=0.7, label=k)
    a.axhline(3, color="r", lw=0.5)
    a.axhline(-3, color="r", lw=0.5)
    a.set_ylabel("diagnostic z")
    a.set_xlabel("time (s)")
    a.legend(fontsize=7)
    for m in rec.get("markers", []):
        for x in ax:
            x.axvline(m["t"], color="0.6", lw=0.5, ls=":")
        ax[0].text(m["t"], ax[0].get_ylim()[1], m["label"], fontsize=6, rotation=90, va="top")
    out = Path(out) if out else Path(directory) / "overview.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    # Allan deviation of the longest quiet window
    try:
        p, res = analyze_recording(directory, hist=h, write=False)
        n = res["summary"].get("noise_u")
        if n and n.get("allan_tau_s"):
            fig, a = plt.subplots(figsize=(6, 4))
            a.loglog(n["allan_tau_s"], n["allan_dev_mps"], "o-", label="u")
            for k, lab in [("noise_u_S", "u_S"), ("noise_u_M", "u_M")]:
                m = res["summary"].get(k)
                if m and m.get("allan_tau_s"):
                    a.loglog(m["allan_tau_s"], m["allan_dev_mps"], ".-", label=lab)
            a.set_xlabel("averaging time tau (s)")
            a.set_ylabel("Allan deviation (m/s)")
            a.grid(True, which="both", alpha=0.3)
            a.legend()
            a.set_title(f"zero-flow Allan deviation [{kind}]", fontsize=9)
            fig.tight_layout()
            fig.savefig(out.with_name("allan.png"), dpi=110)
            plt.close(fig)
    except Exception:
        pass
    return out
