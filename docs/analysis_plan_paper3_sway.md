# Pre-defined analysis plan: Paper 5 (quiet-standing sway from video vs pressure insoles)

Version 0.1, 2026-11-17. Drafted before any outcome was computed. Source: scout report (`results/paper3_sway_scout/`, `src/explore_paper3_sway/`); structure and feasibility checks only.

**Exposure disclosed by the scout:**
- MediaPipe detection rates on 3 STAND clips
- a COP-file vs sensor-map unit check (r ≥ 0.997)

No sway, agreement or reliability statistic was computed.

**Status:** draft. It depends on the user approving the revised scope rule (see `docs/paper_scope_boundaries.md` §7).

## Working title
Single-Camera Video Resolves Quiet-Standing Sway Only Above Its Own Landmark-Noise Floor

## Data
- Insole-GAITRite dataset (CC BY 4.0), **STAND** clips only:
  - 22 participants; 65 trials of about 33 s (3 per participant; P16 has 2)
  - 1920×1088 video at 60 fps (36 clips) or about 30 fps (29 clips)
  - paired L/R insoles at 64 Hz: 32 sensors, copX/copY, sumP
- **SITDOWN** clips (quiet sitting, 65 trials) are used only as a within-subject noise control.
- Paper 3 never reads these clips. Shared dataset disclosed in cover letters.

## Research questions
- **RQ1 (primary):** Does anterior–posterior (AP) sway measured from sagittal-plane video agree with insole AP centre-of-pressure (COP) sway?
- **RQ2:** What is the video noise floor, and by how much does standing sway exceed it?
- **RQ3:** Is within-session test–retest reliability across the 3 trials similar for video and insoles?

## Signals
- **Video:** MediaPipe Pose (v0.10.35, **heavy** model, decided now because full-model detection was poor in feasibility).
  - Run on a **fixed person ROI crop** per clip. The crop is defined from the median bounding box of the first 2 s with detection, plus a 25% margin; the person is stationary.
  - **COM proxy:** mean of mid-hip and mid-shoulder 2D landmarks, AP coordinate relative to the mid-ankle landmark, in pixels.
- **Insole:** COP_AP = sumP-weighted mean of L and R copY.
- **Processing, identical for both:**
  - drop the first and last 3 s
  - detrend (linear)
  - zero-lag 4th-order Butterworth low-pass at 5 Hz
  - video gaps of ≤ 0.1 s interpolated; trial excluded if < 80% of frames are valid
- **Alignment:** none at frame level for primary trial-level outcomes. Insole start is assumed equal to video frame 0 (durations agree within a median 0.02 s; assumption stated).

## Outcomes (per trial)
- **Primary:** RMS of AP displacement.
- **Secondary:** AP range (95th − 5th percentile) and mean AP velocity.
- **Scale-free analysis (primary):** metrics are log-transformed and compared as z-scores within modality, so no unit conversion is needed. Absolute mm (via body height or world landmarks) are secondary only.

## Statistics
- **RQ1:**
  - Agreement: Spearman ρ and ICC(A,1) on z-scored log RMS between video and insole, at participant level (mean of trials).
  - Calibration: leave-one-participant-out linear calibration video → insole log RMS, compared with an **intercept-only baseline** (MAE).
  - 95% CIs from a participant bootstrap (10,000).
- **RQ2:**
  - Noise floor 1: SD of the stationary ankle and heel landmarks within STAND trials.
  - Noise floor 2: video "sway" during SITDOWN trials.
  - Signal-to-noise ratio = STAND RMS / SITDOWN RMS per participant, with a participant bootstrap CI. Reported whatever its value.
- **RQ3:** ICC(A,1) and SEM across the 3 trials, per modality.
- **Covariate:** frame rate (60 vs 30 fps), reported descriptively.
- **Sensitivity analyses:**
  - full model without crop
  - 3 Hz and 8 Hz cut-offs
  - exclusion of clips with a second person in more than 10% of frames

## Exclusions
- Trials with < 80% valid frames.
- Insole trials with zero-load samples (none found in the scout).

## Risks stated in advance
At about 4 mm per pixel, quiet AP sway (typically a few mm RMS) may be below the noise floor. A negative RQ1 is publishable when RQ2 quantifies the floor. Other risks: undocumented COP units, a healthy narrow-range sample, and mixed fps.

## Compute
About 104k STAND + 104k SITDOWN frames, heavy model with crop: about 4–6 h with 3 parallel processes.

---
## v0.2 (2026-11-17, before any outcome): models compared, metrics and statistics
The user approved the revised scope rule (§7 of the scope document) by instructing that Papers 5–7 be done.

**ROI definition (replaces the v0.1 "first 2 s" rule; the person is stationary):** median landmark bounding box over a stride-10 full-model pass of the whole clip, plus a 25% margin.

### Pipelines (every output is compared with insole AP COP)
| ID | Pipeline | Role |
|---|---|---|
| B0 | Intercept-only: predicts each participant's insole sway as the training participants' mean (leave-one-participant-out, LOPO) | No-information baseline |
| B1 | Full model, full frame, COM = mid-hip AP (2D px), 5 Hz low-pass | Standard pipeline (baseline) |
| B2 | Full model, full frame, mid-hip AP from **world** landmarks (m) | Standard 3D alternative |
| **P** | **Heavy model + fixed ROI crop + segmental COM proxy (mean of mid-hip and mid-shoulder) + noise-floor correction**: RMS_corr = sqrt(max(RMS² − σ²_noise, 0)), with σ_noise = within-trial AP SD of the mid-ankle landmark (stationary in quiet standing) | **Proposed** |
| A1–A3 | Ablations of P: without crop (heavy, full frame); without noise correction; full model instead of heavy | Attribute the gain |

No parameter of P is fitted to insole data. Cut-off, margin and COM weights are fixed here.

### Evaluation metrics
- **Primary:** Spearman ρ between participant-level video and insole log RMS AP sway.
- **Secondary:**
  - ICC(A,1) on z-scored log RMS
  - LOPO linear-calibration MAE (mm of insole COP) vs B0
  - Bland–Altman bias and 95% LoA of the log ratio
  - detection rate
  - SNR (STAND / SITDOWN RMS)
  - test–retest ICC over the 3 trials (per pipeline and for the insole)
  - within-trial COM–COP cross-correlation peak (secondary, ±1 s lag window)

### Statistics
- 95% CIs from a participant bootstrap (10,000; trials nested in participants).
- **Primary comparison:** P vs B1, as the paired bootstrap difference in Spearman ρ and in calibration MAE.
- Secondary comparisons (P vs B2, P vs each ablation, every pipeline vs B0): Holm-adjusted across the family.
- No p-value is reported without its effect size and CI.

## v0.3 (2026-11-17, implementation details fixed while writing `src/paper3_sway/analyze_p5.py`, before its first run)
- **View check:** STAND clips are side views (contact sheet `results/paper3_sway_scout/s02_sheet_P1_STAND_1.jpg`), so AP sway = horizontal image coordinate (x). Facing direction varies; RMS, range and velocity are sign-free.
- **Insole COP_AP:** (sumP_L·copY_L + sumP_R·copY_R) / (sumP_L + sumP_R) at 64 Hz (copY = heel-to-toe axis; units undocumented, so the primary metrics are scale-free).
- **Video AP signals:**
  - B1: mid-hip x (px), full model.
  - B2: mid-hip world x (m), full model.
  - P: (mid-hip + mid-shoulder)/2 x minus mid-ankle x (px), heavy + ROI crop, noise-corrected.
  - A1: P's signal and correction on heavy, full frame (extra extraction stage `p5_heavy`; analysed if available).
  - A2: P without the noise correction.
  - A3: P's signal and correction on full-model, full-frame landmarks.
- **Noise term σ_noise:** SD of the processed mid-ankle x within the trial.
- **Processing (all signals):** drop first and last 3 s; gaps ≤ 0.1 s interpolated (valid ≥ 80% of frames, else the trial is excluded for that pipeline); linear detrend; zero-lag 4th-order Butterworth at 5 Hz.
- **Trial metrics:** RMS, 95th–5th percentile range, mean absolute velocity.
- **Participant level:** mean of log RMS over STAND trials.
- **RQ1:**
  - Spearman ρ of participant log RMS (video vs insole).
  - ICC(A,1) on z-scored participant log RMS.
  - Bland–Altman on z-scored values.
  - LOPO calibration: linear regression of insole log RMS on video log RMS (training persons), MAE in insole units after exp(), vs B0 = training mean.
- **RQ2:** SNR per participant = mean STAND RMS / mean SITDOWN RMS (same pipeline), plus ankle-jitter SD; participant bootstrap CIs.
- **RQ3:** ICC(A,1) of log RMS across trials 1–3 (participants with 3 trials).
- **Secondary:** within-trial peak normalised cross-correlation of video AP and COP AP (video resampled to 64 Hz, lag window ±1 s).
- **Bootstrap:** participants resampled (10,000; seed 20261117); two-sided bootstrap p-values; Holm for secondary comparisons.

## v0.4 (2026-11-26): primary result and improvement round 1 of 2, logged BEFORE running
- **Primary result (reported unchanged):**
  - P ρ 0.59 [0.31, 0.80]. GO is met by the lower bound ≥ 0.30.
  - P vs B1: ρ −0.06 [−0.35, 0.31]; cal MAE +0.71 [−1.09, 3.06]. P did not beat the baseline.
  - Ablation A1 (heavy model, full frame) had ρ 0.83 [0.63, 0.91].
  - Insole retest ICC 0.34.
- **Round 1 = menu item (ii): 1 Hz low-pass cut-off** (2nd-order zero-lag Butterworth, as before) for **all video pipelines** (B1, B2, P, A1–A3), so the baseline gets the same change.
  - The insole reference processing is unchanged (5 Hz). No choice is made on the reference.
  - Everything else is identical: trim 3 s, gaps, detrend, noise correction (σ_noise from the 1 Hz-filtered ankle signal), statistics, seed.
  - Implemented as env `P5_FC=1`, output `results/paper3_sway/round1_fc1/`.
- **Adoption rule:** round 1 is reported as post hoc whatever its result. The paper's headline changes only if P beats B1 with a paired CI excluding 0; otherwise the primary framing stands.
- A possible round 2 (menu (i) head-inclusive COM, or (iii) 5 s trim) is decided only after round 1 and is logged before running.
- **Round 1 result (2026-11-26), reported as post hoc:**
  - P ρ 0.65 [0.40, 0.82]; P−B1 ρ −0.00 [−0.28, 0.32]; cal MAE +0.51 [−1.33, 2.86].
  - A1 ρ 0.83 [0.64, 0.91]. The headline is unchanged under the adoption rule.
- **Decision (user, 2026-11-26): Paper 5 is merged into Paper 3** as RQ4 (quiet-standing sway).
  - Same dataset and participants, so a separate submission would be salami slicing.
  - The primary 5 Hz analysis is reported; the 1 Hz round and the A1 ablation are reported as post hoc. There is no round 2.
