# Perception: box poses from two cameras and a friction fit

Butter-box poses from the left/right RGB-D cameras (FoundationPose register on every row), their analysis, and a Coulomb friction fit in the
SIMPLE simulator. All settings are in `configs/pipeline.yaml`; every stage is one command of `scripts/pipeline.py`.

Conventions: world = robot base (z up), metres; times in seconds since the first trajectory row (step_start) of a recording; FoundationPose
poses are object-in-own-camera, mapped with `input.json` cameras[view].W (base_from_camera); exposure settings are in 100 us units and are not
stored in the recordings (capture-settings files). Stored poses are never changed: resolved and depth-corrected series are separate files.

## Layout

| Path | Role |
| --- | --- |
| `scripts/pipeline.py` | Command-line entry point, one sub-command per stage. |
| `scripts/clips.py` | Recordings: overview (timing summary, review video, contact sheet, seed frames), clip index of a selection, clip preparation (rows, images, depth, SAM2 masks). |
| `scripts/poses.py`, `scripts/pose_backends.py` | FoundationPose register on every row and camera (container `sia-foundationpose`), with resume. |
| `scripts/series.py` | Pose analysis: phases, plausibility, D2 symmetry resolution, local velocity fits, depth vs board plane, depth correction, robot check. |
| `scripts/friction.py` | Friction stage: observation files, throw classification, fit configs, fits and forecasts (container `sia-simple`), tray held by the robot. |
| `scripts/video_sysid.py`, `scripts/support/moving_plane.py` | SIMPLE fit engine (static table or moving plane), EKI/CEM from `../SysID/scripts`. |
| `scripts/reports.py` | Pose-quality and friction reports (HTML + JSON). |
| `scripts/common.py` | Shared settings, paths, the clip folder layout (`CLIP_FILES`, `clip_file`), statistics, rotations. |
| `configs/pipeline.yaml` | All settings, the clip sets (reviewed selection + capture settings + clip folder). |
| `assets/libero_butter_s0.01/` | LIBERO butter visual mesh in metres (used by FoundationPose); `assets/libero_butter/` is its source. |
| `patches/foundationpose-memory.patch` | `max_batch` chunking applied to `external/FoundationPose` (GPU memory only). |
| `results/inputs/` | Reviewed inputs: one `<set>.json` selection per clip set (clip windows, SAM2 prompts, review labels) and one `capture_settings.json` for all runs. |
| `results/clips/<set>/<clip>/` | One clip: `input.json` (the record) and `prepare/`, `poses/`, `analysis/` (see below). |
| `results/analysis/` | `depth_correction.json`, the summary `analyse` writes (depth correction, what it changes, robot check); read by `report friction`. |
| `results/friction/`, `results/pose_report/` | Friction fits and report; pose quality report. |
| `results/_excluded/leftovers_2026-11-21/_pipeline_snapshot_2026-11-19/` | The helper code that produced the stored 2026-11-19/20 results (record only). |
| `data/`, `checkpoints/`, `external/`, `.venv/`, `results/` | Recordings (read-only), weights, vendored repos, environment, outputs. Git-ignored. |

## A new run (from Perception/)

```sh
.venv/bin/python scripts/pipeline.py overview data/collection230/run1 --out results/overview_collection230   # timing summary (--gaps: every gap), video, sheet
.venv/bin/python scripts/pipeline.py overview data/collection230/run1 --seed 5.5 --out results/overview_collection230   # gridded seed frames for the box prompt
# write results/inputs/collection230.json (format in scripts/clips.py), add the run to results/inputs/capture_settings.json and a clip set to configs/pipeline.yaml
.venv/bin/python scripts/pipeline.py prepare --set collection230                         # GPU (SAM2), takes the GPU lock
.venv/bin/python scripts/pipeline.py poses --set collection230                           # GPU container, takes the lock itself
.venv/bin/python scripts/pipeline.py analyse --sets collection230 --out results/analysis_collection230    # series + depth_correction.json
# set friction.first_pass / second_pass / holdouts in configs/pipeline.yaml for the new recordings, then:
.venv/bin/python scripts/pipeline.py friction --sets collection230 --out results/friction_collection230   # plan, trays, fits (sia-simple), forecasts
.venv/bin/python scripts/pipeline.py report pose --sets collection230 --out results/friction_collection230
.venv/bin/python scripts/pipeline.py report friction --friction results/friction_collection230 --analysis results/analysis_collection230 --out results/friction_collection230
```

Both GPU stages take the shared lock `/tmp/sia_perception_gpu.lock`; container calls run under an in-container `timeout -s KILL` (process group), and a container the
pipeline started is stopped again.

The collection216-era code (all_runs, table_releases, camera_audit, pose_benchmark, support_sensitivity, focused_improvement, the M3T / MegaPose /
AlignPose comparisons) was removed on 2026-11-20; it is in git (commit 405bef8) and its results are under `results/_excluded/`.

`analyse` writes the resolved and depth-corrected series into the clip folders of the sets it is given; without `--sets` it uses every clip set
in the config, the stored ones included (it would rewrite their series files; since the jump-test fix of 2026-11-22 some accepted flags differ
from the stored ones).

Table filter (`poses.table_filter`, off by default): when on, the pose stage drops the mask pixels that lie less than 8 mm above the table
before FoundationPose sees a row. The table is a plane fitted to the clip's own raw depth outside the masks, so the raw-depth offset needs no
correction. The masks in `prepare/` stay unchanged; the setting goes into the pose config (runs with and without it never mix), and
`poses/{view}.npz` records per row what was removed, or that the unfiltered mask was kept because too few pixels would remain.

## What each stage checks

Every stage ends with a block of check lines: `OK` or `WARNING`, the measured value, what was expected and, for a WARNING, the check image or
file to open. A WARNING never stops a stage and never changes a result. A check over up to three items (clips, throws or fits) gets one line
per item; over more, only the flagged items get one, then a total per check. The thresholds are in the `checks` section of
`configs/pipeline.yaml`, each with the stored-data number it comes from.

| Stage | Checks | Look at |
| --- | --- | --- |
| overview | share of the frames each camera produced that were never saved; longest capture gap | `<run>.mp4`, `overview --gaps` |
| prepare | rows with an empty mask; mask area jumping between neighbouring rows while the box is still or sliding; mask pixels at table depth at rest (the clip's own raw table plane, as the table filter: depth and masks are enough, so it needs no later stage) | `prepare/mask_check.jpg` |
| poses | rows without a pose; resting poses whose lowest corner lies under the clip's own table | `poses/pose_check.jpg`, `poses/{view}.json` |
| analyse | slide rows rejected; accepted left-camera slide rows (at least `friction.min_slide_samples`); resting box centre above the board plane after the depth correction; left/right distance at rest; slide speed only falling | `analysis/analysis_check.png` (`--plot`) |
| friction (fit step) | fit error per throw; EKI and CEM agreeing in friction and in final cost (the clearly higher cost is the search to distrust); fitted friction against the plain deceleration estimate | `fits/<fit>/<optimizer>/<clip>_fit.png`, `plan.json` |

## What the friction fit assumes

- One Coulomb friction coefficient for the whole slide, shared by all throws of a fit: the same value while the box slides and while it
  sticks (SIMPLE's Coulomb cone; no separate static value).
- The real box: 96 x 47 x 26 mm (`assets.box_dimensions_m`), 0.085 kg from a kitchen scale, uniform density, so the centre of mass is in the
  middle. The mass cancels for sliding (the deceleration is friction x g).
- A flat, rigid, level table: the half-space under the table frame, gravity (9.81 m/s^2) perpendicular to it; per calibration the plane is
  parallel to the calibrated board plane, at the height where the resting boxes sit. Time step 1 ms.
- Unknowns: the friction (bounds 0.05-1.0, start 0.4) plus 12 starting values per throw: position and rotation within 20 mm and 0.2 rad of
  the first observed pose, linear and angular velocity within 1 m/s and 12 rad/s of the start velocity from the local fits.
- Data: the left camera after the flip (symmetry) fix and the depth correction (series `corr_left`), accepted rows only, from the first slide
  row with a local-fit velocity to 0.3 s (`rest_kept_s`) after the last slide row. Throws that tumble, rock, bounce, keep fewer than 4 accepted
  slide rows or start slower than 0.1 m/s are left out.
- Match: each position error is divided by 5 mm and each rotation error by 0.05 rad before they are squared and summed; these are weights, not
  pass/fail tolerances.
- EKI and CEM use the general recipe in `friction.model.methods`; ensemble/population size and evaluation budget follow a rule on the number
  of unknowns, and both start with the spread `prior_std` (0.08; it replaces the recipe's CEM value 0.12). The code does not tune them on
  these throws; the agreement of EKI and CEM is the check.

## A clip folder

Defined once, in `scripts/common.py` (`CLIP_FILES`); `{view}` = left | right.

| File | Written by | Content |
| --- | --- | --- |
| `input.json` | prepare (last) | The record: cameras (K, W), review labels, selection entry; its presence means the clip is prepared. |
| `prepare/images.npz`, `prepare/depth.npz` | prepare | Rows, capture times, BGR images of both cameras; raw aligned depth of the same rows with validity flags. |
| `prepare/masks_{view}.npz` | prepare | SAM2 masks, packed bits. |
| `prepare/mask_check.jpg` | prepare --mask-check | The masks drawn over the frames. |
| `poses/{view}.npz`, `poses/{view}.json` | poses | FoundationPose register per row (object-in-own-camera), its run config (resume fingerprint) and progress report. |
| `poses/pose_check.jpg` | poses --pose-check | The estimated box drawn over the frames. |
| `poses/review_{view}.mp4` | the 2026-11-20 dense run | Overlay videos (existing clips only). |
| `analysis/{view}_resolved.npz`, `analysis/{view}_corrected.npz` | analyse | World-frame series with D2 symmetry resolved and plausibility labels; the same with the per-camera depth correction. |
| `analysis/analysis_check.png` | analyse --plot | Time series before and after the analysis. |
