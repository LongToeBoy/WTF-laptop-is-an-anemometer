# Limitations

## Fundamental (physics and geometry)

- **One velocity component.** Only the component along the speaker axis
  (lateral, x) is observable. Flow toward the hinge or upward is folded
  into the common mode with sound speed and latency. No software change can
  recover it with one-way propagation on this geometry (THEORY §3). The GUI
  therefore never shows a 2D or 3D direction.
- **Converter skew.** The lateral estimate assumes that the DAC and ADC inter-channel
  timing is constant after calibration. A drift of 1.7 ns in DAC skew
  looks like 1 mm/s of lateral flow on the speaker baseline. This is untested on hardware.
- **Scalar fields.** Temperature, humidity and CO2 changes are
  indistinguishable from each other. Only the uniform part is modelled
  (through path-length asymmetry, which is small). Non-uniform warm air
  (breath, the laptop's own exhaust, a hand) produces model mismatches and
  S/M disagreement. These are flagged, but they also limit how often valid
  estimates exist in a real room.
- **Uniform-flow assumption.** The estimator assumes one velocity over all four
  paths. A fan jet narrower than the 200 mm baseline violates this.
- **Paths are not straight lines.** Bottom- or side-firing speakers produce
  diffracted, longer paths plus a structure-borne path. The flow gain is then
  not the geometric value, so a reference calibration is required for
  quantitative velocity. In simulation the structure path alone biases u_M
  by about +2-3 %.
- **Acoustic speed limits.** Mach-squared effects are ignored in the estimator.
  They are < 0.1 % at 10 m/s.

## Implementation

- The WASAPI shared mode resamples and mixes. Exclusive mode is supported
  (`audio.wasapi_exclusive`) but untested on this laptop.
- Integer-sample latency jumps are resolved only modulo fs/g samples (g =
  carrier grid) and sub-sample jumps are not handled. Both are irrelevant to flow
  but appear in the common mode.
- The interference detector watches silent probe frequencies, so a narrowband
  interferer exactly on a carrier but not near a probe is caught only by the
  multicarrier consistency test.
- Measurement bandwidth is set by the 2 Hz post filter (default). Faster
  dynamics (gusts, turbulence) are averaged.
- The GUI was tested offscreen with the simulator only. Font rendering,
  real-time behaviour on the target laptop and long sessions are untested.
- The simulator shares the linear model's view of the geometry. Its
  reflections and structure path are invented, not measured.

## Validation status

| claim | status |
|---|---|
| observability analysis | theory |
| receiver, estimator and diagnostics recover the truth | simulated (synthetic ground truth) |
| any performance figure on the HP EliteBook 6 G1i | **not measured** |
