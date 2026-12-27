# PHONOS: software-defined phononics

*Repository: "WTF laptop is an anemometer". PHONOS is a software-defined acoustic anemometry laboratory.*

PHONOS tests whether a laptop's own stereo speakers and two-microphone array
(target: HP EliteBook 6 G1i, WASAPI, 48 kS/s) can measure airflow from the
coherent phase of continuous acoustic carriers.

**Status:**
- **Theory:** complete.
- **Software:** implemented and tested against a simulator with synthetic ground truth.
- **Hardware:** no measurement has been made yet. Nothing in this repository is a
  hardware result until it appears under "Experimentally verified" in
  [docs/RESULTS.md](docs/RESULTS.md).

**Main theoretical result:** with one-way propagation on this geometry, only the
**lateral** flow component (along the speaker axis) is observable. It is
measured independently on two baselines: the speaker pair (S) and the
microphone pair (M). The other components cannot be separated from sound-speed
and latency changes. See [docs/THEORY.md](docs/THEORY.md).

## Install

Requirements: Windows 10/11 and Python 3.10 or newer (developed on 3.13).

```
python -m pip install -r requirements.txt
```

Alternatively, `pip install -e .[test]` installs the `phonos` command.

Run everything from the project directory, either with `python -m phonos ...`
or with `PYTHONPATH` pointing at it.

## Quick start (simulator, no sound is played)

```
python -m phonos selftest          # end-to-end check on synthetic data
python -m phonos theory            # observability report for the configured geometry
python -m phonos gui --sim         # GUI on the acoustic simulator
python -m pytest -q tests          # 32 tests, 2-8 minutes depending on the CPU
python -m pytest -q -m "not slow" tests
```

## Hardware

This mode plays audible tones of 2.5-6 kHz through the internal speakers.
Read [docs/VALIDATION.md](docs/VALIDATION.md) §0 first. In particular, disable
all audio enhancements and noise suppression; they destroy phase coherence.

```
python -m phonos devices                         # check internal devices are found
python -m phonos characterize --hw --stability 30
python -m phonos gui --hw
python -m phonos run baseline --hw               # guided protocol, writes data/<run>/
python -m phonos analyze data/<run> --reprocess  # offline re-analysis
```

## CLI

| command | purpose |
|---|---|
| `gui [--sim, --hw, --play DIR] [--config F]` | scientific GUI |
| `devices` | list audio devices and the internal pair selected |
| `theory [--config F]` | observability and sensitivity report (theory) |
| `characterize [--sim, --hw] [--stability S] [--yes]` | transfer functions, linearity, stability, carrier recommendation |
| `run PROTOCOL [--sim, --hw] [--scale X] [--no-raw]` | guided experiment and report |
| `analyze DIR [--reprocess] [--no-plot]` | offline metrics, plots, re-processing |
| `selftest` | quick simulated end-to-end check |

Protocols:
- `baseline`, `drift`;
- `periodic`, `reversal`;
- `interference`, `thermal`, `vibration`, `multipath`, `breath`;
- `repeatability`, `reference`;
- `carriers` (from a characterisation result, in the GUI).

## GUI overview

- **Toolbar:** the data origin (SIMULATED, HARDWARE or PLAYBACK) is always visible.
  The toolbar also holds the backend, restart, calibrate, window length and freeze controls.
- **Live:** raw TX/RX, I/Q, filtered carriers, spectrum.
- **Estimate:** lateral velocity with 95 % CI, u_S and u_M, the X null channel,
  residuals and validity reasons. Measured and inferred quantities are labelled separately.
- **Characterisation:** the 4 transfer functions, phase stability, and the recommended carriers.
- **Geometry:** transducer coordinates (mm) and effective path lengths, with live observability.
- **Configuration:** carriers, receiver and estimator settings; save and load.
- **Experiments:** guided protocols with operator prompts and a markdown report.
- **Record/Playback:** raw recording with markers; offline re-analysis.
- **Simulator:** ground-truth controls and impairment injection (sim only).

## Documentation

- [docs/THEORY.md](docs/THEORY.md): model, observability, unobservable quantities.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, receiver, real-time design.
- [docs/VALIDATION.md](docs/VALIDATION.md): hardware procedures and pass criteria.
- [docs/RESULTS.md](docs/RESULTS.md): theoretical, simulated and verified results, kept apart.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

All quantities are in SI units: m, s, m/s, K, Hz. Delays are shown in ns only where labelled.

The original prototype is preserved unchanged in `legacy/sdp_original.py`
(git commit `4fe9fa8`).
