# Hardware validation procedures

No hardware experiment has been run yet. This document says how to run
the experiments and how to judge them. Results go in `docs/RESULTS.md`
under "Experimentally verified", with the run directory, date and notes.

## 0. Pre-flight (do once per session)

1. **Disable all audio processing.** Do this for the internal microphone array
   *and* the internal speakers. Windows: Settings > System > Sound > device >
   "Audio enhancements" = Off. Also turn off the vendor's AI noise reduction,
   voice focus, beam-forming, "Bang & Olufsen"/"HP Audio" effects and any
   speaker EQ or loudness. Any adaptive filter, AGC or beam-former destroys
   phase coherence. The characterisation step detects this (unstable phase,
   level-dependent gain), but it cannot fix it.
2. **Set the default format to 48 000 Hz** (stereo, 24- or 16-bit) for both
   devices (device properties > Advanced).
3. **Fix the output volume.** Use 30-50 % system volume and
   `carriers.level` 0.05 peak. Do not change the volume after calibration.
4. Unplug headphones and USB/Bluetooth audio. `python -m phonos devices`
   lists devices; the WASAPI backend picks the internal microphone array and
   speakers and excludes external ones. Override with
   `audio.input_device` / `audio.output_device` in the config if needed.
5. **Physical setup:** a hard desk, lid at 90°, mains power (fan noise and clock
   behaviour may change on battery), and the laptop warmed up for 15 min with the GUI
   running (thermal settling of the chassis air).
6. **Geometry:** measure the speaker grille and microphone port positions with
   a ruler (±2 mm) and enter them in the Geometry tab. Save them to
   `geometry.json`. The defaults are placeholders.

**Safety:** the carriers are audible tones of 2.5-6 kHz at a moderate level. Use
low volume, and stop if the tones are uncomfortable. Long runs (drift) are
best done unattended in a closed room. Hearing protection is not needed at
the default level and 30-50 % volume.

## 1. Channel characterisation

```
python -m phonos characterize --hw --stability 30
```

Or use GUI > Characterisation > Run. This runs exponential sweeps (impulse
responses of the 4 paths), stepped sines (linearity, SNR, harmonics) and a
superposition test, followed by a multitone stability recording.

**Accept the channel if (proposed thresholds):**
- all 4 paths have SNR > 30 dB at the chosen carriers;
- THD < -30 dB;
- superposition error < 1 %;
- phase two-sample deviation at 1 s < 0.05 rad.

**Reject the channel if** the phase stability is much worse than the SNR
predicts (sigma_phi much larger than 1/sqrt(2 SNR)). That points to processing
or clock problems. Apply the recommended carriers and save the result JSON with the run.

## 2. Protocols

Run each protocol with `python -m phonos run NAME --hw`, or from the GUI
Experiments tab. Every run writes `data/<timestamp>_<name>/` with raw audio,
history, markers, meta and `report.md`. Re-analyse any run offline with
`python -m phonos analyze DIR --reprocess`.

The order matters: each step tests an assumption the later steps depend on.

| # | protocol | duration | what it tests | pass criterion (proposed) |
|---|---|---|---|---|
| 1 | baseline | 130 s | noise floor, NEV, Allan deviation | valid fraction > 90 %; NEV(1 s) and MDV reported with CI |
| 2 | drift | 30 min | stability of inter-channel skew and of the zero | the zero drift of u_S and u_M is << the flow to be measured; u_S and u_M drift *differently* means skew drift (see THEORY §3.4) |
| 3 | vibration | 95 s | structure-borne false velocity | |false u| during typing/tapping < 3x baseline std, or flagged |
| 4 | interference | 130 s | sound rejection | either flagged invalid or |false u| < 3x baseline std |
| 5 | multipath | 130 s | moving reflectors | false u flagged (X rise, chi2, multicarrier) or < 3x std |
| 6 | thermal | 210 s | warm plume and uniform warming | a local warm plume shows a model mismatch or an S/M disagreement, not a valid velocity; uniform warming shows in dT_if_thermal, not u |
| 7 | periodic | 100 s | detection of a known on/off fan pattern | lock-in z > 5 in **both** u_S and u_M, with the same sign; X modulation below 1 % of the S-contrast modulation (reflections make X respond weakly to flow, so a high z alone is not a failure) |
| 8 | reversal | 118 s | the sign follows the direction | sign correct in all 6 flow windows; |u_left| and |u_right| consistent with the fan symmetry |
| 9 | breath | 95 s | discrimination | warm exhale classified "scalar" / mismatch; fan classified "flow-like" |
| 10 | repeatability | 174 s | spread over recalibrations | repeat std reported; reproducibility across days compared |
| 11 | reference | 160 s | gain and offset against a hot-wire/vane anemometer | slope with 95 % CI; empirical gains entered as `gain_S` and `gain_M` only after this test |
| 12 | carriers | variable | carrier plan comparison (needs a characterisation result) | choose the plan with the lowest NEV at an equal valid fraction |

The criteria marked "proposed" are engineering judgements, not standards.
Record which ones were used when reporting a result.

## 3. Interpreting outcomes

The scientific question is "can this laptop measure lateral airflow from
coherent acoustic phase?"

**Support for "yes"** requires all of:
- periodic and reversal pass on **both** independent baselines (S and M) with
  consistent signs and magnitudes (u_S is about u_M);
- X does not respond to flow;
- disturbances (thermal, breath, vibration, multipath, interference) are
  either flagged or produce false velocities well below the flow being
  claimed;
- a reference regression exists, so that a calibrated gain is given.

**Partial outcome:** flow is detected (lock-in significant) but S and M disagree,
or the reference slope is far from 1. Report this as "airflow detected,
velocity not quantitatively measured". The likely causes are non-uniform
flow over the 200 mm baseline, path shapes that differ from straight lines, or a
structure path.

**"No"** outcome, in either of these cases:
- the baseline drift of u_S and u_M from skew wander is larger than any
  achievable fan signal, or
- phase is not stable (processing that cannot be disabled).
Report the measured skew Allan deviation; it is the limiting quantity.

In every case, keep the three categories separate. Simulated numbers never
count as hardware evidence.

## 4. What to record with every hardware run

- the laptop serial or model, BIOS and audio driver version, and the Windows build;
- power source, volume and lid angle;
- room temperature at the start and end, and whether HVAC was running;
- the fan model, distance and speed setting, and the reference instrument with its accuracy;
- the `meta.json` (written automatically, including the full configuration).
