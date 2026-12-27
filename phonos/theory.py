"""Human-readable observability analysis for a configured geometry."""
from __future__ import annotations

import numpy as np

from .geometry import Geometry, CONTRASTS, PATH_NAMES, phase_sensitivity_table
from . import physics


def observability_text(geom: Geometry, freqs=(3000, 4000, 5000), temp_c=22.0, rh=0.4,
                       sigma_phi_deg=0.05) -> str:
    c = physics.speed_of_sound_cramer(temp_c, rh)
    g = Geometry(**{**geom.to_dict(), "c": c})
    sens = physics.sound_speed_sensitivities(temp_c, rh)
    rep = g.observability_report(dc_dT=sens["dc_dT"])
    L = []
    L.append("PHONOS observability analysis (theory; computed from the configured geometry)")
    L.append(f"sound speed c = {c:.2f} m/s at {temp_c:.1f} C, {rh * 100:.0f} % RH "
             f"(dc/dT = {sens['dc_dT']:.3f} m/s/K)")
    L.append("")
    L.append("Paths (speaker -> microphone), straight-line vector p = r_mic - r_spk:")
    for n, p, l in zip(PATH_NAMES, g.paths(), g.lengths()):
        L.append(f"  {n:6s}  p = ({p[0]*1e3:7.1f}, {p[1]*1e3:7.1f}, {p[2]*1e3:7.1f}) mm   "
                 f"|p| = {np.linalg.norm(p)*1e3:6.1f} mm   L_eff = {l*1e3:6.1f} mm")
    L.append("")
    L.append("Model per path: dtau = -(p.u)/c^2 - (L/c^2) dc + tau_sys + s_dac(j) + m_adc(m) + noise")
    L.append("")
    for k, v in rep.items():
        if isinstance(v, dict) and "rank" in v:
            est = ", ".join(f"{p}={'yes' if e else 'NO'}" for p, e in v["estimable"].items())
            L.append(f"  parameter set {k}: rank {v['rank']} of {v['n_params']}; individually estimable: {est}")
    L.append("")
    L.append("Contrasts of the four path delays and their sensitivities:")
    hdr = "  contrast  " + "".join(f"{p:>12s}" for p in g.PARAMS)
    L.append(hdr)
    units = [1e-9, 1e-9, 1e-9, 1e-9, 1, 1, 1]
    for n in CONTRASTS:
        s = rep["contrasts"][n]
        L.append(f"  {n:8s}  " + "".join(f"{s[p] / 1e-9 if i < 4 else s[p]:12.4g}"
                                          for i, p in enumerate(g.PARAMS)))
    L.append("  (u and dc columns in ns per m/s; latency/skew columns dimensionless)")
    L.append("")
    gs = rep["lateral_gain_s_per_mps"]
    L.append("Lateral-flow gain (along the speaker axis):")
    for n in ("S", "M"):
        L.append(f"  {n}: {gs[n]*1e9:8.3f} ns per m/s")
    L.append("Spurious lateral velocity from a UNIFORM 1 K change (path-length asymmetry):")
    for n, v in rep["thermal_leak_mps_per_K"].items():
        L.append(f"  {n}: {v:9.4f} m/s per K")
    L.append("")
    L.append("Phase sensitivity to lateral flow (deg per m/s):")
    tab = phase_sensitivity_table(g, freqs)
    L.append("  path    " + "".join(f"{f:>9.0f}Hz" for f in freqs))
    for n, row in zip(PATH_NAMES, tab):
        L.append(f"  {n:6s}  " + "".join(f"{x:11.4f}" for x in row))
    L.append("")
    # noise-limited velocity per 1 s for given phase noise
    a = abs(gs["S"])
    if a > 0:
        f = float(np.mean(freqs))
        sig_tau = np.radians(sigma_phi_deg) / (2 * np.pi * f)
        L.append(f"Example: phase noise {sigma_phi_deg} deg per carrier at {f:.0f} Hz -> "
                 f"delay noise {sig_tau*1e9:.3f} ns -> S-contrast velocity noise "
                 f"~{sig_tau / a:.3f} m/s (single carrier, single path pair)")
    L.append("")
    L.append("Conclusions (independent of exact coordinates, see docs/THEORY.md):")
    L.append("  * SIGMA mixes along-path flow, sound speed and DAC->ADC latency: flow in it is NOT observable.")
    L.append("  * S and M both measure the lateral flow component (two independent baselines);")
    L.append("    each is also sensitive to fixed or drifting per-channel DAC/ADC skew -> needs zero calibration.")
    L.append("  * X is insensitive to uniform flow, latency and all channel skews: a null/diagnostic channel.")
    L.append("  * Only ONE flow component (lateral, along the speaker axis) is measurable; the other two")
    L.append("    components and the flow 'inclination' cannot be separated from latency and sound speed.")
    return "\n".join(L)
