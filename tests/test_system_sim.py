"""End-to-end tests on the acoustic simulator (synthetic ground truth).

These validate the software chain, not the laptop: passing them says nothing
about hardware performance.
"""
import numpy as np
import pytest

from phonos.config import CarrierPlan
from phonos.datalog import Recorder
from phonos import analysis
from conftest import SimRig


def _valid_u(h):
    v = h["valid"].astype(bool)
    return h["u"][v], v


def test_zero_flow_and_uniform_flow_recovery(calibrated_rig):
    r = calibrated_rig
    r.run(4)
    u, v = _valid_u(r.last(3))
    assert v.mean() > 0.95
    assert abs(u.mean()) < 0.01 and u.std() < 0.02
    r.sc.u.set([2.0, 0.0, 0.0])
    r.run(5)
    u, v = _valid_u(r.last(3))
    assert v.mean() > 0.95
    assert abs(u.mean() - 2.0) < 0.05


@pytest.mark.parametrize("multipath", [False, True])
def test_flow_along_unobservable_axes_does_not_leak(multipath):
    """y/z flow must not appear as lateral flow.  On direct paths alone X is
    null (exact moving-medium travel times, not only the linear model).
    With reflections, each echo has its own flow sensitivity, so the
    composite carrier phase is no longer a pure direct-path delay and X
    picks up a small residue: that is a multipath signature, not a bug."""
    from phonos.audio.sim import SimParams
    import copy
    from phonos.config import AppConfig
    cfg = AppConfig()
    params = SimParams(geometry=copy.deepcopy(cfg.geometry))
    if not multipath:
        params.reflections = []
        params.structure_gain = 0.0
    r = SimRig(cfg, params)
    r.calibrate()
    r.sc.u.set([0.0, 2.0, 1.0])            # toward the hinge and upward
    r.run(5)
    h = r.last(3)
    assert abs(np.nanmean(h["u"])) < 0.05  # lateral estimate stays ~0
    x = abs(np.nanmean(h["c_X"]))
    if multipath:
        assert x < 1e-7                    # residue bounded (sim: ~50 ns)
    else:
        assert x < 5e-9


def test_uniform_flow_leaves_x_null(calibrated_rig):
    r = calibrated_rig
    r.sc.u.set([2.0, 0.0, 0.0])
    r.run(5)
    h = r.last(3)
    assert np.all(np.abs(h["x_z"][np.isfinite(h["x_z"])]) < 4)


def test_timing_discontinuity_is_resolved(calibrated_rig):
    r = calibrated_rig
    t = r.be.n / r.be.fs + 0.5
    r.be.sim._xr.append((t, 37))
    r.be.sim.sc.xruns.append((t, 37))
    r.run(6)
    assert any("timing discontinuity resolved: 37 samples" in e[1] for e in r.eng.events)
    u, v = _valid_u(r.last(2))
    assert v.mean() > 0.9 and abs(u.mean()) < 0.02


@pytest.mark.parametrize("case,expect_flag", [
    ("carrier+20Hz", None),          # outside the post-demodulation band: filtered out
    ("carrier+3Hz", "multicarrier"),  # in band: corrupts one carrier -> inconsistency
    ("probe+10Hz", "interference"),   # raises the measured noise floor
])
def test_interfering_tone(calibrated_rig, case, expect_flag):
    """Invariant: no valid estimate is wrong.  Either the tone is rejected by
    the receiver filters, or the affected samples are flagged invalid."""
    from phonos.estimation import REASON_FLAGS
    r = calibrated_rig
    f = {"carrier+20Hz": r.eng.left[1] + 20, "carrier+3Hz": r.eng.left[1] + 3,
         "probe+10Hz": r.eng.probes[1] + 10}[case]
    r.sc.tones = [(f, 0.02, 0.0, 1e9)]
    r.run(4)
    h = r.last(2)
    u, v = _valid_u(h)
    assert np.all(np.abs(u) < 0.02)
    if expect_flag is None:
        assert v.mean() > 0.9
    else:
        bit = REASON_FLAGS[expect_flag][0]
        assert v.mean() < 0.2
        assert np.mean((h["flags"].astype(int) & bit) != 0) > 0.8


def test_carrier_change_keeps_history_and_requires_recalibration(calibrated_rig):
    r = calibrated_rig
    n_before = r.eng.history.n
    r.eng.set_carriers(CarrierPlan([2650, 3450, 4350], [2780, 3580, 4480], [3050, 3950, 4950]))
    assert not r.eng.cal.done
    r.run(1)
    assert r.eng.history.n > n_before
    r.eng.request_calibration(3)
    r.run(5)
    assert r.eng.cal.done
    r.sc.u.set([1.0, 0, 0])
    r.run(4)
    u, v = _valid_u(r.last(2))
    assert abs(u.mean() - 1.0) < 0.05


def test_record_and_reprocess_are_equivalent(tmp_path):
    r = SimRig()
    rec = Recorder(r.eng, tmp_path / "rec", save_raw=True)
    rec.mark("cal", kind="quiet", calibrate=True, duration_s=6.0, settle_s=1.0)
    r.run(1)
    r.eng.request_calibration(4.0)          # calibration_seconds(6.0) = 4.0
    r.run(5)
    rec.mark("flow", kind="flow", duration_s=5.0, settle_s=1.0)
    r.sc.u.set([1.5, 0, 0])
    r.run(5)
    rec.stop()
    eng2, h2 = analysis.reprocess(tmp_path / "rec")
    h1 = r.eng.history.all()
    v1 = h1["valid"].astype(bool)
    v2 = h2["valid"].astype(bool)
    u1 = h1["u"][v1][-100:]
    u2 = h2["u"][v2][-100:]
    assert len(u2) == 100
    assert abs(u1.mean() - u2.mean()) < 0.01
    p, res = analysis.analyze_recording(tmp_path / "rec", hist=h2, write=True)
    assert (tmp_path / "rec" / "offline_report.md").exists()


@pytest.mark.slow
def test_protocol_classifies_disturbances(tmp_path):
    from phonos.experiments import protocols, ExperimentRunner
    out = {}
    for name in ("interference", "breath"):
        r = SimRig()
        r.run(3)
        run = ExperimentRunner(r.eng, protocols(0.3)[name], tmp_path, sim_scenario=r.sc, save_raw=False)
        while not run.done:
            r.be.step(10)
            r.eng.process_pending(100000)
            run.update()
        out[name] = run.results
    sig = {g["label"]: g["class"] for g in out["interference"]["summary"]["signatures"]}
    assert any("interference" in c for c in sig.values())
    br = {g["label"]: g["class"] for g in out["breath"]["summary"]["signatures"]}
    assert any("flow" in c for c in br.values())
    assert any("scalar" in c for c in br.values())
