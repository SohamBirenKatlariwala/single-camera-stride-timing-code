# Stride Timing from a Single End-of-Walkway Camera: Walkway-Level Agreement for Gait, Limited Resolution for Postural Sway

Code and result tables for the paper of the same title. Stride timing and walking speed from MediaPipe on a fixed end-of-walkway camera are compared with GAITRite, and quiet-standing sway with pressure-insole centre of pressure, in the Insole-GAITRite dataset. Includes the 60 vs 30 fps comparison, the bystander sensitivity analysis and a second-estimator check.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/extract_rtmpose.py` | Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md). |
| `src/run_rtm_jobs.py` | Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list (same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... . Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d |
| `src/calibrate_rtm3d.py` | Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17). RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z (z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's summed length of all eight limbs. Uses the video only, never a reference. Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z) |
| `src/paper3/analyze_gait.py` | Paper 3 analysis (plan docs/analysis_plan_paper3.md v0.1): MediaPipe gait timing/speed vs GAITRite. |
| `src/paper3/analyze_rq3_s2.py` | Paper 3, plan v0.1: RQ3 (60 fps native vs 30 fps by keeping every 2nd frame) and sensitivity S2 (bystanders). |
| `src/paper3/fig_method_example.py` | Paper 3, Fig. 1: method illustration on one walking pass, chosen objectively as the normal-pace 'away' pass whose absolute stride-time error is the median of those passes. (a) frame with MediaPipe skeleton (head region blurred in addition to the dataset's own pixelation); (b) ankle-separation signal s(t) with GAITRite heel contacts; (c) autocorrelation of s(t) with the selected step lag. Output: figures/paper3/fig1_method_example.pdf/png |
| `src/paper3/guard_and_transfer.py` | Paper 3, exploratory analyses added 2026-11-17 after internal review (plan v0.4). |
| `src/paper3/make_figures.py` | Paper 3 figures: Bland-Altman stride time, error by pace x direction, speed prediction, 60 vs 30 fps. Outputs: figures/paper3/fig{2..5}_*.pdf/.png |
| `src/paper3/make_thumbs.py` | Paper 3 pipeline-figure thumbnails (Insole-GAITRite; faces already pixelated by the dataset, plus a light blur): - thumb_walk.jpg : the walking pass used in the method figure (P12, normal pace, pass 1), mid-pass frame, MediaPipe skeleton - thumb_stand.jpg: the same participant's first quiet-standing clip (side view), middle frame, MediaPipe skeleton Output: figures/paper3/thumb_{walk,stand}.jpg |
| `src/paper3/mixed_model.py` | Paper 3, supporting analysis pre-specified in docs/analysis_plan_paper3.md: linear mixed model /stride-time error/ (ms) ~ pace + direction + fps + (1 / participant). Reference levels: normal pace (NP), walking away, 60 fps. Also refitted without gross errors (> 0.2 s), labelled exploratory. Output: results/paper3/mixed_model.csv |
| `src/paper3/run_all.py` | Paper 3: MediaPipe (full) on all Insole-GAITRite walking clips (FP/NP/SP), at each file's true fps. |
| `src/paper3/run_variant.py` | Paper 3 extra MediaPipe runs (plan v0.1):   stride2 : RQ3 - the 60 fps walking clips re-processed at every 2nd frame (effective 30 fps)   np2     : sensitivity S2 - all walking clips with num_poses=2 (bystander detection) Existing outputs are skipped. Usage: python src/paper3/run_variant.py stride2/np2 [workers] |
| `src/paper3/variability.py` | Paper 3, exploratory (plan v0.5b): stride-to-stride variability, video vs GAITRite. Fixed parameters (not tuned): min peak distance 0.6 x pass ACF step period, prominence 0.1, GAITRite footfall window. Outputs results/paper3/variability/{passes.csv, cells.csv, summary.csv} |
| `src/paper3_sway/analyze_p5.py` | Paper 5: quiet-standing AP sway from single-camera video vs pressure-insole COP (Insole-GAITRite STAND/SITDOWN). Implements docs/analysis_plan_paper3_sway.md v0.2-v0.3. Pipelines: B0 intercept-only, B1 full mid-hip px, B2 full mid-hip world, P heavy+crop segmental COM rel. ankle + noise correction, ablations A1 (heavy full frame), A2 (no correction), A3 (full model). Outputs: results/paper3_sway/{trials.csv, participants.csv, metrics.csv, comparisons.csv, snr.csv, retest.csv} |
| `src/paper1/analyze_rehab24.py` | Paper 1, REHAB24-6 analysis (plan docs/analysis_plan.md v0.3). (shared with a companion study; imported by this paper's scripts) |
| `src/paper2/analyze_d1.py` | Paper 2, D1 analyses (plan v0.3): RQ1 cross-view reliability, RQ3 LOPO detection + quality flag, RQ4 orientation. (shared with a companion study; imported by this paper's scripts) |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (66 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **Insole-GAITRite**: Zenodo, doi:10.5281/zenodo.19662017; licence: CC BY 4.0. Extract `insole-gaitrite-dataset.zip` into `data/insole-gaitrite/` (giving `P1/`, `P2/`, ...).

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/paper3/run_all.py 2                # MediaPipe on all walking clips at their true fps
python src/paper3/run_variant.py stride2 && python src/paper3/run_variant.py np2
python src/paper3/analyze_gait.py            # primary gait analysis (see the docstring for options)
python src/paper3/analyze_rq3_s2.py && python src/paper3/mixed_model.py
python src/paper3/guard_and_transfer.py && python src/paper3/variability.py   # exploratory
python src/run_mp_jobs.py p5_bbox && python src/run_mp_jobs.py p5_crop && python src/run_mp_jobs.py p5_full   # standing clips
python src/paper3_sway/analyze_p5.py         # postural sway vs insole COP
python src/run_rtm_jobs.py p3 && python src/run_rtm_jobs.py p5   # second estimator
python src/paper3/make_figures.py && python src/paper3/fig_method_example.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
