import numpy as np

from phonos.config import CarrierPlan
from phonos.estimation import VelocityEstimator
from phonos.geometry import Geometry
from phonos.metrics import scalar_vector, reference_regression, lockin
import pytest


def _est(**kw):
    return VelocityEstimator(Geometry(), **kw)


def test_estimator_recovers_u_and_ci_coverage():
    e = _est(gain_uncertainty=0.0, model="lateral+common")
    rng = np.random.default_rng(3)
    sig = 2e-9
    R = np.eye(4) * sig ** 2
    hits, n = 0, 2000
    for _ in range(n):
        u = rng.uniform(-3, 3)
        d = e.A @ np.array([u, rng.normal() * 1e-6]) + rng.normal(size=4) * sig
        est = e.estimate(0.0, d, R, np.ones(4, bool))
        lo, hi = est.ci95()
        hits += lo <= u <= hi
    assert 0.93 < hits / n < 0.97


def test_soundspeed_model_separates_uniform_dT():
    e = _est(gain_uncertainty=0.0)
    d = 1.0 * e.A[:, 0] + 0.7 * e.b + 3e-6
    est = e.estimate(0.0, d, np.eye(4) * 1e-18, np.ones(4, bool))
    assert est.valid
    assert est.u == pytest.approx(1.0, abs=1e-3)
    assert est.dT_if_thermal == pytest.approx(0.7, abs=1e-2)


def test_local_scalar_is_not_reported_as_valid_flow():
    # warm breath affecting mostly the L->M1 path: not a uniform-flow pattern
    e = _est()
    d = np.array([-400e-9, -50e-9, -40e-9, -5e-9])
    est = e.estimate(0.0, d, np.eye(4) * (2e-9) ** 2, np.ones(4, bool))
    assert not est.valid
    assert any("model" in r for r in est.reasons)


def test_missing_paths_degrade_honestly():
    e = _est()
    d = e.A[:, 0] * 1.0
    est = e.estimate(0.0, d, np.eye(4) * 1e-18, np.array([True, True, False, False]))
    assert not est.valid


def test_carrier_plan_rejects_harmonics_and_imd():
    with pytest.raises(ValueError):
        CarrierPlan([2000, 3100], [4000], [5000]).validate(48000)        # 2 x 2000 = 4000
    with pytest.raises(ValueError):
        CarrierPlan([3000, 3300], [2700], [3600]).validate(48000)        # 2*3300-3000 = 3600
    CarrierPlan().validate(48000)


def test_scalar_vector_recovers_known_response():
    rng = np.random.default_rng(1)
    t = np.arange(0, 300, 0.02)
    T = 0.5 * np.sin(2 * np.pi * t / 120)
    vec = np.array([-1.7e-6, -1.2e-6, -1.35e-6, -1.2e-6])
    d = np.outer(T, vec) + rng.normal(size=(len(t), 4)) * 2e-9
    out = scalar_vector(d, t, b_geom=vec * 1.1, block_s=10)
    assert out["ok"]
    beta = np.array(out["beta"])
    assert np.allclose(beta, vec / vec.mean(), rtol=1e-2)


def test_reference_regression_and_lockin():
    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    r = reference_regression(x, 0.02 + 0.9 * x)
    assert r["gain"] == pytest.approx(0.9, abs=1e-9)
    t = np.arange(0, 100, 0.02)
    s = ((t % 10) < 5).astype(float)
    y = 0.01 * s + np.random.default_rng(0).normal(size=len(t)) * 0.01
    li = lockin(y, t, 10.0)
    assert abs(li["amplitude"] - 0.01) < 4 * li["se"]
    assert li["z"] > 5
