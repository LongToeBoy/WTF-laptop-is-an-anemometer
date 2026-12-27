import numpy as np
import pytest

from phonos import physics
from phonos.geometry import Geometry, CONTRASTS, is_estimable


def test_speed_of_sound_reference_values():
    c = physics.speed_of_sound_cramer(20.0, 0.0)
    assert 343.0 < c < 343.6                     # Cramer 1993, dry air, 20 C
    assert physics.speed_of_sound_cramer(20.0, 0.8) > c   # humidity raises c
    s = physics.sound_speed_sensitivities(20.0, 0.5)
    assert 0.55 < s["dc_dT"] < 0.65


def test_travel_time_expansions():
    d = np.array([0.1, 0.2, 0.2])
    u = np.array([1.5, -0.5, 0.3])
    c = 343.0
    exact = physics.travel_time_exact(d, u, c)
    L = np.linalg.norm(d)
    mach2 = (u @ u) / c ** 2
    # first order is exact up to O(Mach^2) L/c; second order much better
    assert abs(physics.travel_time_first_order(d, u, c) - exact) < 2 * mach2 * L / c
    assert abs(physics.travel_time_second_order(d, u, c) - exact) < 0.02 * mach2 * L / c   # residual is O(Mach^3)
    # downwind is faster
    assert physics.travel_time_exact(d, d / np.linalg.norm(d), c) < np.linalg.norm(d) / c


def test_phase_sign_convention():
    # a delay increase gives a negative phase change: dphi = -2 pi f dt
    assert physics.phase_from_delay(1000.0, 1e-6) == pytest.approx(-2 * np.pi * 1e-3)
    assert physics.delay_from_phase(1000.0, physics.phase_from_delay(1000.0, 3e-7)) == pytest.approx(3e-7)


def test_x_contrast_is_null_for_flow_latency_and_skews():
    g = Geometry()
    A = g.full_model()
    x = CONTRASTS["X"] @ A
    names = g.PARAMS
    for k, n in enumerate(names):
        if n != "dc":
            assert abs(x[k]) < 1e-15 * max(1, np.abs(A[:, k]).max()), n


def test_only_lateral_flow_is_estimable():
    g = Geometry()
    F = g.flow_matrix()
    assert is_estimable(F, 0)
    assert not is_estimable(F, 1)
    assert not is_estimable(F, 2)
    A = g.full_model()
    # with per-channel skews the flow is not separable from skews at all
    assert not is_estimable(A, 0)
