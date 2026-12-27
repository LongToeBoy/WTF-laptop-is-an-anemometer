# PHONOS architecture

## Data flow

```
 Source (signals.py)          AudioBackend (audio/)                 Engine worker thread (engine.py)
 MultiTone / SteppedSine  ->  WASAPI | Simulator | File  -- (n0, rx, tx, status) -->  BlockQueue
 exact integer-index phase    audio callback: render tx,            |
                              copy rx, append to deque (O(1))       v
                                                     BlockFeatures (peak, LF rms) + raw consumers
                                                     CoherentDemodulator  (48 kHz -> 1 kHz -> 50 Hz)
                                                     H[path, carrier], probe noise, SNR
                                                     PhaseTracker (temporal unwrap, slip detect)
                                                     repair_ambiguity (multicarrier consensus)
                                                     fit_delay per path  -> dtau_i +- sigma
                                                     multicarrier consistency test
                                                     VelocityEstimator (GLS, chi2, S/M/X)
                                                     optional KalmanSmoother (separate u_kf)
                                                     History (ring buffer)  -> GUI / Recorder / experiments
```

The audio callback does no DSP and no allocation beyond copying the block.
Every block carries its absolute transmit sample index n0, so the receiver's
local oscillators are computed from the same integer index as the
transmitter (`signals.exact_phase`). No phase accumulates in floating point
and there is no drift between TX and RX references.

## Modules

| module | role |
|---|---|
| `config.py` | dataclass configuration (JSON). `CarrierPlan.validate` rejects plans with spacing < 50 Hz, non-integer carriers, or a 2nd/3rd harmonic or same-speaker IMD3 product landing on a carrier or probe; cross-speaker IMD3 is a warning. |
| `physics.py` | sound speed (Cramer 1993), sensitivities, exact moving-medium travel time |
| `geometry.py` | transducer coordinates, path model, contrasts, rank/estimability analysis |
| `theory.py` | `phonos theory` report |
| `signals.py` | sources: multitone (with silent probe frequencies), stepped sine, exponential sweep, chirp, MLS, buffer playback |
| `audio/base.py` | backend contract (owns the sample clock) |
| `audio/wasapi.py` | full-duplex `sounddevice.Stream` on WASAPI, internal-device selection with exclusion of external devices |
| `audio/sim.py` | acoustic simulator with ground truth (see below) |
| `datalog.py` | `Recorder` (raw float32 RX/TX, history, markers, metadata) and `FileBackend` playback |
| `dsp.py` | Kaiser FIR decimators, complex IIR, coherent demodulator, Allan deviation, PSD |
| `phase.py` | phase tracker, delay fit, cycle-ambiguity repair |
| `estimation.py` | GLS velocity estimator, reason flags, Kalman smoother, predicted NEV |
| `engine.py` | real-time pipeline, calibration, timing-discontinuity handling |
| `characterization.py` | automated channel characterisation and carrier selection |
| `experiments.py` | protocol definitions, runner, per-window statistics, reports, signature classification |
| `metrics.py` | NEV, MDV, Allan deviation at 1 s, lock-in, step response, Newey-West SE, reference regression |
| `analysis.py` | offline analysis and re-processing of recordings with a different configuration |
| `gui/app.py` | PyQtGraph/Qt GUI |
| `__main__.py` | CLI |

## Receiver

- **Mixing:** each microphone signal is multiplied by exp(-j 2 pi f n / fs)
  for every carrier and every silent probe frequency (matched filtering of a
  known tone).
- **Stage 1:** Kaiser FIR, 48 kHz to 1 kHz. The passband is 10 Hz, and the stopband is
  defined so that nothing folds onto [-10, 10] Hz, with 90 dB attenuation.
  This is a true anti-alias filter before decimation; the prototype used a block mean.
- **Stage 2:** Kaiser FIR, 1 kHz to 50 Hz (pass 10 Hz, stop 40 Hz, 90 dB).
- **Post filter:** 4th-order complex Butterworth IIR at 2 Hz (configurable,
  0 = off), which sets the measurement bandwidth. `metrics.receiver_bandwidth`
  reports the equivalent noise bandwidth.
- **Group delay:** FIR delays are compensated in the output time index. The
  IIR phase is identical on all channels at baseband, so it cancels in
  H/H0.
- **Warm-up:** samples are flagged until the FIR history is filled, plus 3/f_c
  for the IIR.
- No FFT is used in the real-time path. FFTs are used only for spectra in
  the GUI and in offline analysis.

Carrier and probe frequencies are integers in Hz. The ±10 Hz baseband
passband means that interferers more than about 10 Hz from a carrier are
removed by the filters. In-band interferers are caught by the
multicarrier consistency test, and broadband ones by the noise rise at the
probes.

## Phase and delay

- `PhaseTracker` unwraps each (path, carrier) phase in time. Steps above
  1 rad per output sample, low SNR or |H|/|H0| < 0.3 make a channel
  unusable. After more than 5 unusable samples the cycle count is unknown
  (`needs_anchor`), and it is re-anchored by multicarrier consensus or by
  recalibration.
- `fit_delay` does a weighted least-squares fit of phase versus frequency per
  path, with a chi-square consistency check.
- **Timing discontinuities:** when the backend reports an overflow or underflow, a
  timing event starts. Estimates are flagged for 1.5 s. Then the
  integer-sample latency jump s that best explains the phase jumps on all
  carriers and paths is found. The jump is removed by rotating H0 and is
  accumulated in `Engine.latency_jump_samples`. Because carriers on a grid
  of g Hz only determine s modulo fs/g, the smallest |s| among
  equivalent solutions is reported. That choice does not affect flow.
- **Noise floor:** the probe-power estimate is an EMA with a 5 s
  window. Each update is clipped at 30x the current floor, so a single click or
  glitch cannot hold the interference flag for many seconds, while sustained
  interference still raises the floor within about 0.2 s.

## Calibration

`request_calibration(s)` averages H over s seconds of still air to obtain H0. It
then replays the window through a fresh tracker to measure the 4x4 delay
covariance R (after removing a linear trend), and stores the probe noise floor.
Any change of carriers or geometry invalidates the calibration.

## Simulator (`audio/sim.py`)

- **Components per path:** the direct airborne path, eight fixed reflections (by
  default) and a structure-borne path. All airborne segments use the exact
  moving-medium travel time for the instantaneous uniform u(t) and c(t).
- **Local "jets":** these add first-order perturbations of flow and temperature on
  selected paths. Breath and hand-warmth scenarios use them.
- **Transducers:** distinct speaker and microphone IIR responses, including a
  speaker resonance.
- **Fractional delays:** a 32-tap Kaiser-windowed sinc interpolator.
- **Impairments:**
  - latency and clock drift (ppm);
  - xrun jumps;
  - DAC and ADC skew functions;
  - additive tones;
  - broadband wind noise;
  - vibration (gain modulation);
  - moving reflectors;
  - white noise.
- **Scenarios:** `controlled_scenario()` exposes slewed `Controlled` values that
  the GUI's Simulator tab and the tests drive.

The simulator is used to verify the software chain only. It shares the
first-order model's assumptions about geometry, so agreement with it says
nothing about the laptop.

## GUI

Tabs:
- **Live:** raw TX/RX, I/Q, filtered carriers, spectrum.
- **Estimate:** lateral velocity with confidence interval, u_S/u_M, residuals, the X
  channel and validity reasons. Measured and inferred values are labelled separately.
- **Characterisation:** transfer functions, stability, and the recommended carriers.
- **Geometry**.
- **Configuration**.
- **Experiments:** guided protocols and a markdown report.
- **Record/Playback:** markers and offline re-processing.
- **Simulator:** ground-truth controls and glitch and tone injection.

The toolbar always shows the data origin (SIMULATED, HARDWARE or PLAYBACK of
either).

## Data on disk

Recordings and experiment runs are stored under `data/`:
- `rx.f32` and `tx.f32` (interleaved float32, optional);
- `measurements.npz` (history);
- `markers.json`;
- `meta.json`, with the configuration, backend description and data kind;
- for experiment runs, `results.json`, `windows.json` and `report.md`; `analyze` adds `overview.png` and `allan.png`.

`phonos analyze DIR --reprocess` re-runs the full receiver on the raw audio
with the current configuration.
