"""PHONOS command line.

    python -m phonos gui [--sim | --hw | --play DIR] [--config FILE]
    python -m phonos devices
    python -m phonos theory [--config FILE]
    python -m phonos characterize [--sim | --hw] [--stability S] [--config FILE]
    python -m phonos run PROTOCOL [--sim | --hw] [--scale X] [--no-raw] [--config FILE]
    python -m phonos analyze DIR [--reprocess] [--no-plot]
    python -m phonos selftest

Simulated runs are stepped as fast as the CPU allows; hardware runs are real
time.  Every output states its data origin.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

from .config import AppConfig


def _cfg(args):
    return AppConfig.load(args.config) if getattr(args, "config", None) else AppConfig()


def _engine(cfg, hw):
    from .engine import Engine
    if hw:
        from .audio.wasapi import WasapiBackend
        be = WasapiBackend(cfg.audio)
        eng = Engine(cfg, be)
        eng.start()
        return eng, be, None
    from .audio.sim import SimBackend, SimParams, controlled_scenario
    sc = controlled_scenario()
    be = SimBackend(cfg.audio.fs, cfg.audio.block, SimParams(geometry=copy.deepcopy(cfg.geometry)), sc,
                    realtime=False)
    eng = Engine(cfg, be, autostart_worker=False)
    be.set_source(eng.source)
    return eng, be, sc


def _advance(eng, be, hw, seconds=None):
    """Advance audio by one chunk: real time on hardware, stepped in simulation."""
    if hw:
        time.sleep(0.05)
    else:
        be.step(10)
        eng.process_pending(100000)


def cmd_gui(args):
    from .gui.app import main
    kind = "wasapi" if args.hw else ("file" if args.play else "sim")
    return main(sys.argv[:1], kind, args.config, args.play)


def cmd_devices(args):
    from .audio.wasapi import list_devices, find_internal_devices
    for d in list_devices():
        print(f"{d['index']:3d}  {d['api']:22s} in={d['in']} out={d['out']} fs={d['fs']:.0f}  {d['name']}")
    try:
        print("selected internal devices:", find_internal_devices(_cfg(args).audio))
    except Exception as e:
        print("automatic selection failed:", e)


def cmd_theory(args):
    from .theory import observability_text
    cfg = _cfg(args)
    freqs = sorted(set(cfg.carriers.left + cfg.carriers.right))
    print(observability_text(cfg.geometry, freqs, cfg.estimator.temp_c, cfg.estimator.rh))


def cmd_characterize(args):
    from .characterization import Characterizer, CharPlan, save_result
    cfg = _cfg(args)
    hw = args.hw
    if hw and not args.yes:
        input("The speakers will play sweeps and tones. Quiet room, still air. Enter to start, Ctrl-C to abort.")
    eng, be, sc = _engine(cfg, hw)
    for _ in range(100 if not hw else 20):
        _advance(eng, be, hw)
    ch = Characterizer(eng, CharPlan(fs=eng.fs, stability_s=args.stability))
    ch.start()
    last = -1
    while not ch.done:
        _advance(eng, be, hw)
        p = int(ch.progress * 20)
        if p != last:
            print(f"  {ch.stage}: {ch.progress * 100:.0f} %", flush=True)
            last = p
    if hw:
        eng.stop()
    out = Path(cfg.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"char_{time.strftime('%Y%m%d-%H%M%S')}_{'hardware' if hw else 'sim'}.npz"
    save_result(ch.result, fn)
    r = ch.result
    print(f"data origin: {'HARDWARE' if hw else 'SIMULATED'}")
    print(f"saved {fn}")
    print(f"bulk latency {r.bulk_latency_s * 1e3:.3f} ms")
    print("recommended:", r.recommended)
    for n in r.notes:
        print("note:", n)


def cmd_run(args):
    from .experiments import protocols, ExperimentRunner, report_text
    cfg = _cfg(args)
    P = protocols(args.scale)
    if args.protocol not in P:
        print("protocols:", ", ".join(P))
        return 2
    hw = args.hw
    eng, be, sc = _engine(cfg, hw)

    def ref(step):
        s = input(f"[{step.label}] reference anemometer mean along +x (m/s), blank = none: ").strip()
        return float(s) if s else None
    for _ in range(100 if not hw else 20):
        _advance(eng, be, hw)
    r = ExperimentRunner(eng, P[args.protocol], Path(cfg.data_dir) / "runs", sim_scenario=sc,
                         reference_callback=ref if hw else None, save_raw=not args.no_raw)
    shown = -1
    try:
        while not r.done:
            _advance(eng, be, hw)
            r.update()
            if r.i != shown and r.step is not None:
                shown = r.i
                print(f"step {r.i + 1}/{len(r.p.steps)} [{r.step.duration_s:.0f} s] {r.step.label}: "
                      f"{r.step.instruction}", flush=True)
    except KeyboardInterrupt:
        r.abort()
    if hw:
        eng.stop()
    print(report_text(r.p, r.results))
    print(f"results: {r.out}")


def cmd_analyze(args):
    from . import analysis
    h = None
    tag = "offline"
    if args.reprocess:
        eng, h = analysis.reprocess(args.dir, progress=lambda f: print(f"  reprocess {f * 100:.0f} %", flush=True))
        tag = "reprocessed"
    p, res = analysis.analyze_recording(args.dir, hist=h, tag=tag)
    if not args.no_plot:
        analysis.plot_recording(args.dir, hist=h)
    print((Path(args.dir) / f"{tag}_report.md").read_text(encoding="utf-8"))


def cmd_selftest(args):
    """End-to-end check on synthetic data with known truth (no hardware)."""
    cfg = AppConfig()
    eng, be, sc = _engine(cfg, False)
    be.step(300)
    eng.process_pending(10 ** 6)
    eng.request_calibration(5.0)
    be.step(800)
    eng.process_pending(10 ** 6)
    ok = True
    for u_true in (0.0, 1.0, -2.0):
        sc.u.set([u_true, 0.0, 0.0])
        be.step(500)
        eng.process_pending(10 ** 6)
        h = eng.history.last(200)
        v = h["valid"].astype(bool)
        u = h["u"][v]
        err = abs(np.mean(u) - u_true) if len(u) else np.inf
        tol = 0.02 + 0.03 * abs(u_true)
        good = v.mean() > 0.9 and err < tol
        ok &= good
        print(f"SIM u_true={u_true:+.2f}  u_mean={np.mean(u) if len(u) else np.nan:+.4f}  "
              f"sd={np.std(u) if len(u) else np.nan:.4f}  valid={v.mean():.2f}  {'PASS' if good else 'FAIL'}")
    print("selftest (simulated data only):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="phonos", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def backend(p):
        g = p.add_mutually_exclusive_group()
        g.add_argument("--sim", action="store_true", help="simulated backend (default)")
        g.add_argument("--hw", action="store_true", help="internal WASAPI speakers + microphones")
        p.add_argument("--config")
    p = sub.add_parser("gui")
    backend(p)
    p.add_argument("--play", metavar="DIR")
    p.set_defaults(fn=cmd_gui)
    p = sub.add_parser("devices")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_devices)
    p = sub.add_parser("theory")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_theory)
    p = sub.add_parser("characterize")
    backend(p)
    p.add_argument("--stability", type=float, default=30.0)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_characterize)
    p = sub.add_parser("run")
    backend(p)
    p.add_argument("protocol")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--no-raw", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("analyze")
    p.add_argument("dir")
    p.add_argument("--reprocess", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
