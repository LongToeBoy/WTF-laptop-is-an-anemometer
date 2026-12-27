# Results

Three categories, never mixed. A number moves to "Experimentally verified"
only with a hardware run directory under `data/` that reproduces it.

## 1. Theoretical (from `python -m phonos theory`, default unverified geometry)

| quantity | value |
|---|---|
| observable flow components | 1 (lateral, along the speaker axis) |
| S-contrast lateral gain | -1679 ns per m/s |
| M-contrast lateral gain | -320 ns per m/s |
| X-contrast response to uniform dc | 105 ns per m/s of dc (0 for flow, latency, skews) |
| full model rank (flow, dc, latency, 2 skews) | 4 of 7; u_x not estimable if skews drift |
| delay-equivalent of 1 K | about 0.6 m/s of along-path flow |
| single-carrier example | 0.05 deg at 3350 Hz gives 41 ns, about 0.025 m/s |

## 2. Simulated (synthetic ground truth; validates the software chain only)

Source: `python -m phonos run <protocol> --no-raw` on the default simulator,
2026-12-27, commit after 097d6fb. Default noise model: white noise 2e-4 FS,
8 reflections, a structure path at 3 %, no converter skew drift. **Simulated
converter skew is constant, so these figures exclude what THEORY §3.4 names
as the main hardware risk.**

| protocol | result (simulated) |
|---|---|
| selftest | u_true 0 / +1 / -2 m/s gives +0.0001 / +1.0029 / -2.0134 m/s, sd <= 0.0065 m/s |
| baseline (118 s quiet) | NEV (Allan dev. at 1 s) 0.0016 m/s; MDV (3 x NEV) 0.0047 m/s; Allan minimum 0.00014 m/s at 40 s; valid 97 % |
| baseline, per baseline | u_S NEV 0.0016 m/s; u_M NEV 0.0089 m/s (the 38 mm microphone baseline is 5x less sensitive) |
| periodic (8 on/off cycles, 1.5 m/s truth) | lock-in z = 244 on u, 236 on u_M; X channel z = -1.1 (null holds); rise time 10-90 % 0.14 s |
| reversal | +1.50 / -1.50 m/s, sign correct in all 6 windows, asymmetry 5e-4 |
| reference (0.5-4 m/s) | gain 1.001 (95 % CI 0.9997-1.003), offset 0.0026 m/s |
| repeatability (3 recalibrations) | std between repeats 0.0011 m/s; lock-in z = 388 |
| breath | warm exhale and narrow cool jet rejected (S-M z 15 and 4.6); fan classified flow-like and valid |
| thermal | warm hand rejected (S-M z 15); uniform warming rejected with the geometric scalar vector and fitted by the empirical one (measured about [-1952, -1408, -1550, -1403] ns/K) |
| unit/system tests | 32 of 32 pass (`pytest tests`) |

Known simulated biases:
- u_M reads 2-3 % high, because of the simulated structure-borne path.
- X responds weakly to flow through the simulated reflections: 2.3 ns for
  1.5 m/s in the repeatability run (lock-in z = -4.2), about 0.1 % of the
  S-contrast response.

The simulator shares the estimator's straight-path flow model, so a gain
close to 1 here does not predict the hardware gain.

## 3. Experimentally verified (HP EliteBook 6 G1i)

**None yet.** No hardware experiment has been run. Follow
[VALIDATION.md](VALIDATION.md) and record each run here as:

| date | protocol | run dir | key result | conditions | notes |
|---|---|---|---|---|---|
