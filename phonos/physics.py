"""Acoustic propagation physics in moving, inhomogeneous air.

All quantities SI: metres, seconds, m/s, kelvin (or degC where named *_c),
pascal, mole fractions.

Key results (derived in docs/THEORY.md):

* Exact travel time along a straight segment d through a uniform medium
  moving with velocity u (sound speed c relative to the air):
      |d - u t| = c t   =>  t = (-d.u + sqrt((d.u)^2 + (c^2-|u|^2)|d|^2)) / (c^2-|u|^2)
* First-order (Mach) expansion along an arbitrary ray l:
      t ~= integral dl / c(l)  -  integral u(l).dl / c^2
  For uniform u the flow term depends only on the end points: -u.(r_rx - r_tx)/c^2.
  It is therefore identical for every multipath component between the same
  transducers.  The sound-speed term is proportional to path length and is NOT.
* Received carrier phase (convention H ~ exp(-j 2 pi f t)):
      dphi = -2 pi f dt.
"""
from __future__ import annotations

import numpy as np

R_GAS = 8.314462618          # J/(mol K)
T0_K = 273.15
P_STD = 101325.0

# --------------------------------------------------------------------------
# Speed of sound
# --------------------------------------------------------------------------

_CRAMER = (331.5024, 0.603055, -0.000528, 51.471935, 0.1495874, -0.000782,
           -1.82e-7, 3.73e-8, -2.93e-10, -85.20931, -0.228525, 5.91e-5,
           -2.835149, -2.15e-13, 29.179762, 0.000486)


def saturation_vapour_pressure(temp_c: float) -> float:
    """Saturation vapour pressure over water, Pa (Davis 1992 / Giacomo)."""
    T = temp_c + T0_K
    return float(np.exp(1.2378847e-5 * T**2 - 1.9121316e-2 * T
                        + 33.93711047 - 6.3431645e3 / T))


def water_mole_fraction(temp_c: float, rh: float, pressure: float = P_STD) -> float:
    """Mole fraction of water vapour. rh is relative humidity in [0, 1]."""
    f_enh = 1.00062 + 3.14e-8 * pressure + 5.6e-7 * temp_c**2
    return float(rh * f_enh * saturation_vapour_pressure(temp_c) / pressure)


def speed_of_sound_cramer(temp_c: float = 20.0, rh: float = 0.5,
                          pressure: float = P_STD, co2: float = 400e-6) -> float:
    """Zero-frequency speed of sound in humid air, Cramer (1993).

    Valid roughly 0..30 degC, 75..102 kPa, x_w < 0.06, x_c < 0.01.
    Breath (about 35 degC, ~4 % CO2) is slightly outside that range; use
    `speed_of_sound_ideal` there as an order-of-magnitude check.
    """
    a = _CRAMER
    t = temp_c
    xw = water_mole_fraction(temp_c, rh, pressure)
    xc = co2
    p = pressure
    return float(a[0] + a[1]*t + a[2]*t**2
                 + (a[3] + a[4]*t + a[5]*t**2) * xw
                 + (a[6] + a[7]*t + a[8]*t**2) * p
                 + (a[9] + a[10]*t + a[11]*t**2) * xc
                 + a[12]*xw**2 + a[13]*p**2 + a[14]*xc**2 + a[15]*xw*p*xc)


# Molar mass kg/mol, heat-capacity ratio of constituents (ideal gas, ~300 K)
_GAS = {
    "dry": (0.0289647, 1.4005),
    "h2o": (0.01801528, 1.330),
    "co2": (0.0440095, 1.289),
}


def speed_of_sound_ideal(temp_c: float = 20.0, rh: float = 0.5,
                         pressure: float = P_STD, co2: float = 400e-6) -> float:
    """Ideal-gas mixture estimate c = sqrt(gamma R T / M).

    Less accurate than Cramer (~0.1 %) but valid for breath-like mixtures.
    """
    xw = water_mole_fraction(temp_c, rh, pressure)
    xc = co2
    xd = 1.0 - xw - xc
    fr = {"dry": xd, "h2o": xw, "co2": xc}
    M = sum(fr[k] * _GAS[k][0] for k in fr)
    # mixture gamma from molar heat capacities
    cp = 0.0
    cv = 0.0
    for k, x in fr.items():
        g = _GAS[k][1]
        cv_k = R_GAS / (g - 1.0)
        cv += x * cv_k
        cp += x * (cv_k + R_GAS)
    gamma = cp / cv
    return float(np.sqrt(gamma * R_GAS * (temp_c + T0_K) / M))


def sound_speed_sensitivities(temp_c=20.0, rh=0.5, pressure=P_STD, co2=400e-6):
    """Numerical partial derivatives of c (Cramer) with respect to state."""
    c0 = speed_of_sound_cramer(temp_c, rh, pressure, co2)
    dT = (speed_of_sound_cramer(temp_c + 0.05, rh, pressure, co2)
          - speed_of_sound_cramer(temp_c - 0.05, rh, pressure, co2)) / 0.1
    dRH = (speed_of_sound_cramer(temp_c, min(rh + 0.01, 1), pressure, co2)
           - speed_of_sound_cramer(temp_c, max(rh - 0.01, 0), pressure, co2)) / 0.02
    dCO2 = (speed_of_sound_cramer(temp_c, rh, pressure, co2 + 1e-4)
            - speed_of_sound_cramer(temp_c, rh, pressure, max(co2 - 1e-4, 0))) / 2e-4
    dP = (speed_of_sound_cramer(temp_c, rh, pressure + 100, co2)
          - speed_of_sound_cramer(temp_c, rh, pressure - 100, co2)) / 200
    return {"c": c0, "dc_dT": dT, "dc_dRH": dRH, "dc_dCO2": dCO2, "dc_dP": dP}


# --------------------------------------------------------------------------
# Propagation in moving media
# --------------------------------------------------------------------------

def travel_time_exact(d, u, c: float) -> float:
    """Exact time for sound to traverse displacement d (m) in a uniform
    medium moving at u (m/s), sound speed c relative to the medium.

    Solves |d - u t| = c t for the positive root (requires |u| < c).
    """
    d = np.asarray(d, float)
    u = np.asarray(u, float)
    uu = float(u @ u)
    if uu >= c * c:
        raise ValueError("supersonic flow")
    du = float(d @ u)
    dd = float(d @ d)
    a = c * c - uu
    return (-du + np.sqrt(du * du + a * dd)) / a


def travel_time_polyline(points, u, c: float) -> float:
    """Exact-per-segment time along a polyline (e.g. an image-source path).

    The reflection points are held fixed; the true reflection point shifts
    by O(Mach) which changes the time only at O(Mach^2).
    """
    pts = np.asarray(points, float)
    return float(sum(travel_time_exact(pts[i + 1] - pts[i], u, c)
                     for i in range(len(pts) - 1)))


def travel_time_first_order(d, u, c: float) -> float:
    """t ~= |d|/c - u.d/c^2  (valid for |u| << c)."""
    d = np.asarray(d, float)
    return float(np.linalg.norm(d) / c - np.asarray(u, float) @ d / c**2)


def travel_time_second_order(d, u, c: float) -> float:
    """Expansion to O(Mach^2): t = L/c - u.d/c^2 + (L/(2c^3)) (|u|^2 + (u.n)^2).

    Derived from the exact root; the crosswind term is always positive so a
    pure crosswind *increases* travel time (common-mode, quadratic).
    """
    d = np.asarray(d, float)
    u = np.asarray(u, float)
    L = np.linalg.norm(d)
    n = d / L
    un = u @ n
    return float(L / c - u @ d / c**2 + L / (2 * c**3) * (u @ u + un**2))


def ray_integral_time(points, c_func, u_func, n_steps: int = 400) -> float:
    """First-order travel time along a polyline through a non-uniform field.

    c_func(r)->scalar sound speed, u_func(r)->3-vector flow velocity.
    t = sum over segments of integral [1/c - u.t_hat / c^2] dl.
    """
    pts = np.asarray(points, float)
    total = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        seg = b - a
        L = np.linalg.norm(seg)
        th = seg / L
        s = (np.arange(n_steps) + 0.5) / n_steps
        r = a[None, :] + s[:, None] * seg[None, :]
        c = np.array([c_func(x) for x in r])
        u = np.array([u_func(x) for x in r])
        total += float(np.sum(1.0 / c - (u @ th) / c**2) * L / n_steps)
    return total


def phase_from_delay(f, dt):
    """Carrier phase change (rad) for a delay change dt (s): -2 pi f dt."""
    return -2.0 * np.pi * np.asarray(f) * np.asarray(dt)


def delay_from_phase(f, dphi):
    return -np.asarray(dphi) / (2.0 * np.pi * np.asarray(f))


def humidity_absorption_note() -> str:
    return ("Atmospheric absorption at 2-8 kHz over 0.3 m is < 0.01 dB and is "
            "negligible; dispersion of c in this band is < 1e-5 relative.")
