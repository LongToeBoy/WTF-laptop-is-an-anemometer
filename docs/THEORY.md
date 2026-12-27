# PHONOS theory

Status of everything in this file: **theory**, except where a number is
explicitly marked as coming from the simulator. Theory numbers come from the
configured (unverified) default transducer coordinates; `python -m phonos
theory` recomputes them from your current geometry file.

## 1. What is physically measured

The laptop plays K continuous carriers on each speaker and records both
microphones. With phase-coherent DAC and ADC clocks (one audio codec, one
crystal), the receiver measures, for every path i (speaker j to microphone m)
and every carrier f, the complex transfer function

    H_i(f, t) = Y_m(f, t) / X_j(f, t)

The phase change relative to a still-air calibration,
phi_i(f, t) = arg(H_i(f, t) / H_i0(f)), is converted to a phase-delay change by a
weighted fit across the carriers:

    phi_i(f) = -2 pi f dtau_i + phi_0,i      (the phi_0 term is optional, for dispersion)

The phase-delay changes dtau_i (s) are the **measured** quantities. Everything
else is **inferred** through a model.

## 2. Propagation model

For one straight segment of length L through a uniform medium moving at u, with sound
speed c, the exact travel time T solves |p - u T| = c T. It is used in the
simulator. To first order in the Mach number,

    dtau_i = -(p_i . u)/c^2  -  (L_i/c^2) dc  +  tau_sys  +  s_j  +  m_m  +  e_i

| symbol | meaning | unit |
|---|---|---|
| p_i = r_mic - r_spk | path vector | m |
| L_i | acoustic path length (may exceed abs(p_i) when the direct path is blocked) | m |
| u | uniform air velocity | m/s |
| dc | sound-speed change (temperature, humidity, CO2) | m/s |
| tau_sys | common DAC to ADC latency change | s |
| s_j, m_m | per-DAC-channel and per-ADC-channel skew changes | s |

Note that the flow term depends only on the end points, even for a curved
acoustic path, while the sound-speed term depends on the true path length.

Sensitivity: dc/dT is about 0.62 m/s per K at 22 °C (Cramer 1993 formula in `physics.py`).
A 1 K change is therefore equivalent in delay to about 0.6 m/s of along-path flow.

## 3. The four contrasts

Four paths give exactly four orthogonal combinations (path order L1, L2, R1, R2):

| contrast | weights | flow | dc | latency | DAC skew | ADC skew |
|---|---|---|---|---|---|---|
| SIGMA (common) | (1,1,1,1)/4 | u_y, u_z (along-path) | yes | yes | 0 | 0 |
| S (speaker baseline) | (1,1,-1,-1)/2 | u_x: -1679 ns per m/s | 0 | 0 | 1 | 0 |
| M (microphone baseline) | (-1,1,-1,1)/2 | u_x: -320 ns per m/s | 0 | 0 | 0 | 1 |
| X (cross, null) | (1,-1,-1,1)/2 | 0 | 105 ns per m/s of dc | 0 | 0 | 0 |

Consequences:

1. **Only one flow component, the lateral one (u_x, along the speaker axis), is
   observable.** The other two components (toward the hinge, upward) appear
   only in SIGMA. There they are indistinguishable from sound-speed and
   latency changes. With one-way propagation and no reciprocal (reverse) path
   this cannot be fixed by signal processing. The prototype's "inclined axis"
   velocity was therefore not a measurement: it was the common mode relabelled.
2. **S and M are two independent estimates of u_x** from two different
   baselines (200 mm speakers, 38.1 mm microphones). Their disagreement
   (`sm_z`) is a diagnostic. A uniform flow must produce u_S = u_M within
   uncertainty. Breath, a warm jet, a local reflector or a skew drift
   generally do not.
3. **X is null** for uniform flow, latency and every channel skew, for any
   geometry. It responds to a uniform sound-speed change only through
   path-length asymmetry (L1 + R2 != L2 + R1), and to non-uniform fields and
   multipath changes. Simulation check: the simulator confirms the null with the exact
   travel-time formula: 0.2 ns for 2.2 m/s of y/z flow. With reflections
   present, each echo has its own flow sensitivity and X picks up a
   residue (about 50 ns in the default simulation). An X departure is
   therefore a multipath or non-uniformity indicator, not flow.
4. **Skew sensitivity.** If DAC or ADC inter-channel skew drifts, S and M drift
   with it. Rank analysis of the full 7-parameter model gives rank 4, and
   u_x is *not* estimable once both skews are free. The estimate therefore
   rests on the assumption that the codec's inter-channel timing is constant
   after calibration. VALIDATION.md (baseline and drift protocols) tests
   this assumption. It is the single most important hardware unknown.

## 4. Unobservable quantities (stated explicitly)

- u_y and u_z, and therefore the direction of the flow vector outside the lateral axis.
- The absolute flow direction in 3D. The GUI's "airflow vector" shows the
  lateral component only, with its confidence interval.
- Separation of temperature, humidity and CO2. `dT_if_thermal` is "the
  temperature change if the scalar change were purely thermal".
- Absolute latency. Integer-sample latency jumps after buffer glitches are
  resolved only modulo fs/g samples (g = common frequency grid of the
  carriers) and are removed from the phase (see ARCHITECTURE.md).
- Spatial structure of non-uniform flow. A local jet crossing one path is
  seen as a model mismatch, not as a velocity.

## 5. Estimation

The GLS model (default "lateral+common+soundspeed") is

    dtau = a_lat u + b dT + 1 kappa + e,     e ~ N(0, R)

- a_lat comes from the geometry. Optional empirical S and M gains come from the
  reference anemometer protocol.
- b is the scalar (sound-speed) vector. The geometric value is -(L_i/c^2)
  dc/dT. The empirical value is measured by the thermal protocol: real laptops
  have curved, longer acoustic paths, and in simulation the geometric b gives
  a model mismatch whereas the empirical vector (about [-1684, -1187, -1349,
  -1214] ns/K) fits.
- kappa absorbs latency and along-path flow.
- R is the delay covariance measured during calibration, rescaled by the live
  per-path SNR, plus a flow-proportional term for gain (model) uncertainty
  (10 % default).

Outputs: u ± sigma, chi-square p-value (model mismatch below p = 0.01),
u_S, u_M, sm_z, x_z. The Kalman smoother (random walk in u) is optional
and off by default. It writes a separate `u_kf` series (noise traded for
bandwidth); `u` and the diagnostic channels are never smoothed.

An estimate is marked **valid** only when no rejection reason is active.
The reasons are: receiver warm-up, recent audio glitch or timing event,
clipping, interference (noise floor at silent probe frequencies above 10x
the calibration value), multicarrier inconsistency (carrier delays disagree
beyond 20 ns + 50 %), unresolved cycle ambiguity, model mismatch,
uncertainty above 2 m/s, or fewer than 3 usable paths. Invalid samples are
stored and displayed, but never as valid measurements.

## 6. Noise budget (theory)

Phase noise per carrier sigma_phi = 1/sqrt(2 SNR) for SNR in the
measurement bandwidth. Delay noise is sigma_phi / (2 pi f). For the S contrast, the
velocity noise is that delay noise divided by 1679 ns per m/s and by the
square root of the number of carriers and paths. Example from `phonos
theory`: 0.05 deg of phase noise at 3350 Hz gives 41 ns, or about 0.025 m/s for a single
carrier and path pair. `estimation.predicted_nev` evaluates the full
expression for a given SNR and bandwidth.

Theory cannot predict: codec skew stability, air-temperature
fluctuations along the paths (these dominate real outdoor and indoor
ultrasonic anemometers at low speed), fan-driven convection from the laptop
itself, and the actual acoustic path shapes.

## 7. Distinguishing disturbances

`experiments.classify_signature` labels each disturbance window from evidence
that the physics says should differ between mechanisms. The rules are applied in order:

| mechanism | expected signature | rule |
|---|---|---|
| acoustic interference | power rises at the silent probe tones, or clipping | interference/clipping flag on >= 20 % of samples |
| moving reflector, multipath | carrier phases stop following one delay (an echo change is frequency dependent, a delay change is not); X departs from 0 | multicarrier/ambiguity flag >= 20 % |
| audio glitch | backend status | glitch flag >= 20 % |
| breath, warm hand or plume (local scalar) | large fitted dT, and S and M disagree because the field covers some paths only | abs(S-M z) >= 3 and abs(dT) > 0.2 K |
| non-uniform flow | S and M disagree, small dT | abs(S-M z) >= 3 |
| uniform flow (fan) | significant u with u_S = u_M, X null, no flags | z >= 5 against the quiet steps |
| uniform scalar change | dT only | abs(dT) > 0.2 K |
| vibration | structure-borne gain modulation: amplitude and low-frequency rms rise, usually invalid estimates or model mismatch | reported through the flags above and the `lf_rms`/`amp` series |

The labels are heuristics. They name the mechanism that best matches, and do not
prove it. A narrow jet that crosses only some paths (for example blowing
through pursed lips) is non-uniform, so it is rejected rather than
reported as a velocity; this behaviour is intended. In simulation (see
RESULTS.md) a warm exhale, a narrow cool jet and a warm hand are rejected,
while a fan is classified "flow-like".

## 8. Why the original prototype was not valid

`legacy/sdp_original.py` (preserved unchanged) had these problems:
- no phase unwrapping;
- velocity read from a confounded "inclined axis";
- carrier harmonics and intermodulation not checked;
- block-mean (sinc) filtering without anti-aliasing before decimation;
- no uncertainty;
- an EMA on velocity that hid bias and lag.

Each of these is addressed in the current pipeline (see ARCHITECTURE.md).
