# Pre-defined analysis plan: Paper 3 (smartphone-style gait timing vs GAITRite)

Version 0.1, 2026-11-10. Written after a data-structure audit (`notes/paper3_data_check.md`), which computed **no** MediaPipe-vs-GAITRite comparison. Changes are logged in the changelog. Scope is fixed by `docs/paper_scope_boundaries.md`: this dataset, movement and reference are used in Paper 3 only.

## Working title
Front- and back-view video gait timing with MediaPipe Pose against an instrumented walkway: effects of walking pace, walking direction and frame rate.

## Novelty (search 2026-11-10)
- No pose-estimation study on this dataset was found. Most video-gait validations use sagittal views; this is a frontal-plane view (camera at the end of the walkway).
- The paired 60 → 30 fps comparison on identical walks, and the toward-vs-away comparison, are the methodological contributions.

## Data
- **Dataset:** Insole-GAITRite (doi:10.5281/zenodo.19662017, CC BY 4.0).
  - 22 healthy adults; 21 have all three paces.
  - Walking passes FP / NP / SP (fast / normal / slow, inferred from cadence), 664 passes, each with a GAITRite per-footfall export.
  - STAND/SITDOWN clips are excluded (no walkway reference).
- **Units:** participants are the independent unit; passes are repeated measurements.
- **Video:** 1920×1088, H.264, with a constant per-file frame rate of either 60 fps (442 clips) or about 29–30 fps (352 clips).

## Research questions
- **RQ1 (primary): temporal agreement.** At pass level, how well do MediaPipe-derived **mean stride time** (primary), **mean step time** and **cadence** agree with GAITRite? How does agreement depend on pace and on walking direction (away = posterior view, toward = anterior view)?
- **RQ2: gait speed.** Can GAITRite gait speed be estimated from scale-invariant MediaPipe features, under leave-one-participant-out (LOPO) evaluation, better than (a) a training-set mean predictor, (b) a pace-condition mean predictor and (c) a cadence-only linear model? Step length is a secondary target. Only weak performance is expected, because the view has no metric depth.
- **RQ3: frame rate.** On the 60 fps clips, does halving the frame rate to 30 fps (keeping every 2nd frame and re-running MediaPipe) change the RQ1 error? This is a paired, within-pass comparison.

## Reference outcomes (GAITRite, per pass)
- GAITRite zeros are recoded to NaN before any summary.
- **Mean stride time:** mean of non-NaN `Stride_time` (s).
- **Mean step time:** mean of non-NaN `Step_time` (s).
- **Cadence** = 60 / mean step time (steps/min).
- **Gait speed:** mean of non-NaN `Stride_velocity` (cm/s → m/s).
- **Mean step length:** mean of non-NaN `Step_length` (cm).
- `StepWidth` is **not used**, because the column appears mislabelled (≈ 1.02 × step length).
- A pass needs ≥ 2 valid stride times to enter RQ1 stride-time analyses (and ≥ 2 valid step times for step-time analyses). Counts are reported.
- **Walking direction per pass:** sign of GAITRite heel-X progression (increasing = away). This is not taken from trial-number parity, which fails for 16 passes.

## MediaPipe processing (exact)
1. **Extraction:** `src/extract_mediapipe.py` with `pose_landmarker_full`, `--fps` = **the file's own metadata fps**, at native resolution, with no resizing.
2. **Coordinates:** image coordinates in pixels. For scale invariance, every vertical/horizontal signal is divided by the per-frame **hip width** (distance between landmarks 23 and 24), median-smoothed over 0.5 s.
3. **Missing data:**
   - Frames with no detection → NaN.
   - Gaps ≤ **0.17 s** are linearly interpolated (5 frames at 30 fps, 10 at 60 fps).
   - **Low-pass:** 4th-order zero-lag Butterworth, **6 Hz**, fs = the file's fps.
4. **Analysis window:**
   - **Primary:** the whole clip (clips are pre-trimmed to the pass, so this needs no external sync).
   - **Sensitivity:** the window from first to last GAITRite contact, mapped into video time via `sync_auto.json` (video time = GAITRite time + mean of L/R `offset_seconds`).
5. **Stride time** (primary method, label-free, robust to left/right swaps):
   - Signal s(t) = **|y_left ankle − y_right ankle| / hip width**. It peaks once per step regardless of left/right labelling.
   - The **step period** is the lag of the first autocorrelation peak of s(t) (mean removed) within 0.25–1.5 s.
   - Mean step time = that lag; stride time = 2 × step time; cadence = 60 / step time.
   - Rationale: robust to the observed 5–16 % left/right swaps in toward passes.
6. **Secondary method (event-based):**
   - Step events are local maxima of s(t) with minimum separation 0.25 s and prominence ≥ 0.1 (hip-width units).
   - Step time = mean inter-event interval.
   - Reported as a sensitivity analysis; results do not depend on which method is better.
7. **Pass validity:** ≥ 80 % of frames detected, and the autocorrelation peak exists with height ≥ 0.2 (otherwise the pass is a failed estimate, counted and reported per pace and direction).

## RQ2 features (per pass, all scale-invariant)
- MediaPipe step frequency (from point 5 above)
- Step amplitude: median peak height of s(t)
- Apparent approach/recession rate: slope of log(body height) over time, where body height = nose-to-mean-ankle distance in pixels, signed by walking direction
- Lateral sway: SD of the mid-hip x-position divided by hip width
- Walking direction (0/1)

**Model:** ridge regression (α = 1.0, fixed), with standardisation fitted on training participants only, LOPO with fixed folds.

**Baselines:**
- (a) training mean
- (b) training mean per pace condition (uses the known condition label, so it is a strong baseline)
- (c) linear model on MediaPipe cadence only

**Metrics:** MAE, RMSE, R², with participant-bootstrap CIs.

## Statistics
- **Primary outcome:** absolute error of mean stride time (MediaPipe − GAITRite), pass level.
- **Metrics:**
  - bias, MAE, RMSE
  - Bland–Altman 95 % LoA for repeated measures (Bland & Altman 2007)
  - ICC(A,1)
- **Aggregation:** passes are averaged within participant × pace × direction first.
- **Uncertainty:** 95 % CIs from a participant-level cluster bootstrap (10,000 resamples, seed 20261110).
- **Effects:**
  - Error by pace (SP/NP/FP) and by direction, as paired within-participant differences with bootstrap CIs.
  - Supporting: a linear mixed model, |error| ~ pace + direction + fps + (1 | participant). fps is a covariate because 60/30 fps is mixed across participants and conditions.
- **Baseline for RQ1:** the training-participant mean stride time per pace condition (LOPO). MediaPipe must beat it to show it adds information beyond knowing the pace.
- **RQ3:** paired difference in |error| (30 fps decimated − 60 fps native) on the same passes, with a participant bootstrap.

## Exclusions and sensitivity analyses
- **Excluded from all analyses:** STAND/SITDOWN clips.
- **Primary analysis:** all walking passes, including extra re-recorded ones.
- **Sensitivity analyses:**
  - S1: only the first 10 passes per participant × condition
  - S2: excluding passes with a visible bystander. Detected by a second MediaPipe run with `num_poses = 2`: the pass is excluded if a second pose is detected in > 10 % of frames.
  - S3: the GAITRite-contact window instead of the whole clip
  - S4: excluding P20-NP-8 (left/right sync offsets differ by 1.58 s)
  - S5: event-based method instead of autocorrelation

## Figures and tables (6 pages)
- **Fig 1:** setup and example signals (skeleton overlay only; no faces).
- **Fig 2:** Bland–Altman plot for stride time, coloured by pace.
- **Fig 3:** error by pace × direction.
- **Fig 4:** RQ2 predicted vs measured speed, with baselines.
- **Fig 5:** RQ3 60 vs 30 fps paired errors.
- **Table 1:** data inventory and exclusions.
- **Table 2:** agreement metrics.
- **Table 3:** RQ2 LOPO results vs baselines.

## Limitations to state
- Healthy adults only.
- The metronome protocol is undocumented (to confirm from the dataset paper).
- Frontal/posterior view only.
- Few strides per pass.
- Monocular view without metric scale.
- The fps differs between clips.
- Video–GAITRite sync assumption (only S3 uses it).
- MediaPipe landmarks ≠ anatomical joint centres.

## Changelog
- v0.1 (2026-11-10): initial plan, after the structure audit; no outcome computed.
- v0.2 (2026-11-16): implementation notes.
  - The bootstrap now resamples per-participant values computed once (identical estimator, keeps duplicates). This was applied before the first complete run.
  - RQ3 and S2 are implemented in `src/paper3/analyze_rq3_s2.py` exactly as specified (stride-2 re-run; > 10 % frames with a second pose).
  - **Post hoc, descriptive only:** the gross-error rate (|error| > 0.2 s) and the median absolute error are reported in addition to the pre-specified metrics, because a few period-doubling errors inflate RMSE and LoA.

- v0.3 (2026-11-16): the pre-specified supporting mixed model (|stride error| ~ pace + direction + fps + (1 | participant)) was run (`src/paper3/mixed_model.py`, REML, Wald CIs). A refit without the 10 gross errors (> 0.2 s) was added and is labelled exploratory, because the period-doubling errors dominate a model of absolute error.
- v0.4 (2026-11-17): exploratory (`src/paper3/guard_and_transfer.py`). (3A) half-lag period-doubling guard, rule fixed before testing: it changed 12 passes, removed 0 of 10 gross errors and worsened 6, so it was not adopted and is reported as a negative result. The rule was not tuned afterwards. (3B) cross-direction transfer of the speed model.
- v0.5 (2026-11-26, before running): two exploratory additions.
  - **(a) Clinical framing:** the speed MAE is compared with published meaningful-change thresholds: Perera 2006, small about 0.05 and substantial about 0.10 m/s; Bohannon 2014, MCID 0.10–0.20 m/s in patient groups. Both verified in Crossref.
  - **(b) Stride-to-stride variability** (`src/paper3/variability.py`):
    - Video steps are peaks of the same label-free ankle-separation signal, with minimum peak distance 0.6 × that pass's ACF step period and prominence ≥ 0.1. They are restricted to the GAITRite footfall window (same sync as sensitivity S3).
    - Stride times are intervals between every second peak.
    - GAITRite stride times come from the per-footfall export.
    - Passes are short, so per participant × pace × direction the pooled within-pass SD of stride time (ms) is compared between video and GAITRite (Spearman, ICC(A,1), MAE; participant bootstrap). This needs ≥ 2 strides per pass in both sources.
    - The parameters (0.6, 0.1) are fixed here and not tuned.
  - Result (2026-11-26), reported unchanged and not tuned. 621 passes; 22 participants.
    - Video within-pass stride SD 80 ms vs GAITRite 29 ms.
    - ICC 0.10 [0.01, 0.24]; Spearman 0.50 [0.16, 0.75]; MAE 52 ms.
    - Conclusion: video does not measure variability reliably. Reported in Limitations.
