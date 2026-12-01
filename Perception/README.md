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
| `scripts/propose.py` | Proposed selection of a hand-throw recording (`overview --propose`): rests of the box, SAM2 tracking back, window, seed, prompts, labels, exceptions. |
| `scripts/poses.py`, `scripts/pose_backends.py` | FoundationPose register on every row and camera (container `sia-foundationpose`), with resume. |
| `scripts/series.py` | Pose analysis: phases, plausibility, D2 symmetry resolution, local velocity fits, depth vs board plane, depth correction, robot check. |
| `scripts/friction.py` | Friction stage: observation files, throw classification, fit configs, fits and forecasts (container `sia-simple`); tray clips: tray pose (robot or cameras), box in the tray frame, slip onsets (static friction), free slides (kinetic friction), impacts. |
| `scripts/video_sysid.py`, `scripts/support/moving_plane.py` | SIMPLE fit engine (static table or moving plane), EKI/CEM from `../SysID/scripts`. |
| `scripts/reports.py` | Pose-quality, friction and tray reports (HTML + JSON); the tray check image and tray time series. |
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
.venv/bin/python scripts/pipeline.py overview data/collection230/run1 --propose --out results/overview_collection230   # hand throws: proposed selection (SAM2, GPU lock)
# review the proposal's exceptions, then use it (or write results/inputs/collection230.json by hand; format in scripts/clips.py), add the run to
# results/inputs/capture_settings.json and a clip set to configs/pipeline.yaml
.venv/bin/python scripts/pipeline.py prepare --set collection230                         # GPU (SAM2), takes the GPU lock
.venv/bin/python scripts/pipeline.py poses --set collection230                           # GPU container, takes the lock itself
.venv/bin/python scripts/pipeline.py analyse --sets collection230 --out results/analysis_collection230    # series + depth_correction.json
# set friction.first_pass / second_pass / holdouts in configs/pipeline.yaml for the new recordings, then:
.venv/bin/python scripts/pipeline.py friction --sets collection230 --out results/friction_collection230   # plan, fits (sia-simple), forecasts
.venv/bin/python scripts/pipeline.py report pose --sets collection230 --out results/friction_collection230
.venv/bin/python scripts/pipeline.py report friction --friction results/friction_collection230 --analysis results/analysis_collection230 --out results/friction_collection230
```

Tray clips (name starting with `tray`, robot-held, or `dust`, held by hand; long clips are fine): give each view's prompt a `tray` entry
(its own SAM2 box / clicks, see `scripts/clips.py`). `prepare` then also segments the tray (`prepare/tray_masks_{view}.npz`), `analyse` fits
the tray floor per row and camera to the depth inside the tray mask (box excluded, points moved by the camera's depth shift as the box;
`analysis/tray_{view}.npz`), `friction --steps trays` (not one of the default steps) puts the box in the tray frame (robot-held: robot pose
and one fixed gripper-to-tray transform from the box resting at the clip start; held by hand: both cameras' floor planes and the footprint
centroid) and finds slip onsets, free slides and impacts (`trays.json`, `analysis/tray.npz`, `analysis/tray_series.png`), and `report tray`
summarises them. A set without hand throws takes the depth shifts from `analysis.depth_correction_from`. The moving-plane SIMPLE fit
(`support/moving_plane.py`) models the floor only, no walls or lip. The jump test of `analyse` also runs on the tray clips' moving samples
(`analysis.a_max_m_s2.moving`). A slip onset counts for static friction only if the tilt rises through its bracket and is not more than
`friction.tray.held_tol_deg` below a tilt the box already held at rest in that clip (first onsets and restarts alike; the other tests in
`friction.tray_clip`). The "path edge" marks are the edge of the box's own path (convex hull of its positions), not the tray outline.

Up for the tray tilts is `friction.vertical`: `board_plane` (the calibrated board normal, as for the throw fits; the default) or `base_z`
(robot base z). They differ by 1.28-1.32 deg in all four calibrations; that ambiguity is added to every tray tilt accuracy until a level
measurement exists. The throw stages support `board_plane` only.

`friction --steps fit` fits the configs `plan.json` lists and the tray configs the current `tray_fit/staged.json` staged; configs left in
`configs/` by an earlier plan or staging are never fitted (also not when named with `--fits`). Each fit writes `fitted_on.json` (sha1 of its config and observation file), and the
checks and reports use a tray fit only when that sha1 is the one staged.json recorded for its slide.

`prepare` keeps a clip whose `input.json` exists as it is only while its selection entry still gives what the clip was prepared from (source,
clip, window, seed row, settings, prompts, labels, calibration_from; notes, segment, `reviewed` and the `proposal` block are not compared). When
an entry was edited after its clip was prepared, `prepare` stops and names the clip, the fields that differ and what to do (move the clip
folder away and prepare it again, or restore the entry). Check images of long clips draw every k-th row; a check image that cannot be written raises.

Proposed selections (`overview --propose`, `scripts/propose.py`, settings in the `propose` section): the throws of a hand-throw recording
without a hand-given prompt. The box is found at rest on the table (background subtraction against the recording's median frame, a box-sized
region still for about 0.45 s that both cameras see on the table at the same point). A place that stays foreground in at least
`propose.scene_presence` of the rows between two rests there is a scene detail, not the box (the box leaves its place between two throws).
Every rest that is not proposed is listed in `rests_not_throws` with its time, place, rule and reason. SAM2 tracks each rest backwards
through slide and flight into the hand. The backward masks give:
- the throw test;
- the seed: the last capture with the whole box still in the hand in both cameras;
- the prompts on the seed row;
- `motion_intervals_s`: ends `propose.motion_end_margin_s` after the box is still, like the reviewed labels;
- `release_landing_s`: the landing is where the triangulated mask centroid is back within `propose.landing_mm` of its resting height.

Every label lies halfway between two captures, so no row's phase depends on rounding. The proposal's slide rows come from `series.phases`
on the written entry. All of this is decided before the pose stage. `prepare` checks that its masks follow the backward track, and `analyse`
checks that the box is on the table at the first slide rows of a proposed landing.

That landing check is one-sided. It catches a landing labelled too early (box still in the air at the first slide rows) but not one labelled
too late (sliding rows called flight). With the hand labels, the left pose's lowest corner at the last flight row is already within 20 mm of
the table in 48 of 50 throws (the flight poses near the table are poor), so the poses cannot tell a late landing from a correct one. A late
landing shows only in the check image.

The output, `<collection>_<run>_proposed.json`, is a selection file. Each entry has a `proposal` block (rest, track, exceptions, check image)
and `reviewed: false`; the reviewer sets `reviewed: true` after checking it. Until then `prepare` prints a WARNING for the entry with the
exceptions it still lists. The file also holds the exception list for review: short slide, landing in a capture gap, box leaving the view,
cameras disagreeing, low-confidence localisation, bounce/tumble. Neither the file nor its image folder is ever overwritten (`--propose`
refuses when either exists). Apart from `reviewed`, a reviewed entry is edited like a hand-made one. `--window T0 T1` proposes only the
rests in that stretch. SAM2 costs about 8 s of GPU time per rest.

The detection threshold (`rest_hold_frames`, 8 -> 4) and the label thresholds were tuned on the 50 hand-selected throws. The figures
measured on them (throws found, label agreement) are therefore fitted; only the pilot recording (collection221/run4) is independent. Where
it fails and how it compares with the hand selections: results/tests/auto_selection/report.html.

`prepare` reads each recording once for all of its clips (videos decoded, depth streamed up to the last needed frame).

`prepare.depth_frame_shift` (per camera, in frames; default 0) pairs each row with that camera's depth frame k captures later; colour, rows and times stay unchanged. A row whose shifted frame was never saved (capture gap) or lies past the recording's end gets no depth: it is zeroed and flagged, as over the RGB-depth offset limit. The shift is recorded in `input.json`, and `prepare` stops rather than keep a clip prepared with another shift.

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

Depth lag correction (`depth_lag`, on by default since 2026-11-29, off in every result stored before; `scripts/depth_lag.py`): the depth stream lags its colour image, so on a moving box the
depth sits behind the mask. `pipeline.py lag --sets NAME` measures the lag per clip set and per run and camera from the set's own hand throws
(the depth's box against the colour mask on fast slide rows) and prints a `depth_lag.values` block. With values in the config and
`depth_lag.enabled: true`, `pipeline.py correct --set NAME` writes `prepare/depth_lag.npz` next to `prepare/depth.npz` (never over it): on
flight and slide rows, optionally the camera's depth frame one capture later (as `prepare.depth_frame_shift`; a frame never saved leaves the
row without depth), then the depth around the box moved by its image displacement over the lag, each moved value scaled so that its point
keeps its height above the table. `poses` then registers on it into `poses/{view}_lag.npz` (rows whose depth did not change keep their
as-recorded pose, so only the changed rows take GPU time), and `analyse` and `friction` read those poses; the pose config, the analysis files,
`depth_correction.json` and `plan.json` record which depth and poses were used. With the option off every stage reads and writes what it did before.

Week-8 options (config `friction`, all off by default; with the defaults every output is the stored one): `positions` (`depth` | `surface` =
the pose's line of sight cut with the plane at the throw's resting height | `two_view` = both cameras' lines of sight crossed, the other camera
interpolated in time, rows without both flagged), `row_time_ms_per_row` (rolling-shutter time shift per image row about `row_time_reference_row`;
measure it, do not guess it), `cameras` (`left` | `right` | `both`: the fits also for the right camera as `<fit>_right`, left minus right checked),
`observation` (`position_and_rotation` | `position_only`), `border_check` and `landing` (plan checks: the box on the image border inside the
window; landing rows kept out of the start state), `forecast.start` (`measured` | `cd3`: the start velocity from the first three slide frames with
the fitted friction's braking) and `forecast.heldout` (`configured` | `leave_one_out`: the sliding-distance error of every training throw predicted
with the other throws' friction, in `fits/predictions.json`). Each option adds its own check line to the friction block when it is on.

## What each stage checks

Every stage ends with a block of check lines: `OK` or `WARNING`, the measured value, what was expected and, for a WARNING, the check image or
file to open. A WARNING never stops a stage and never changes a result. A check over up to three items (clips, throws or fits) gets one line
per item; over more, only the flagged items get one, then a total per check. The thresholds are in the `checks` section of
`configs/pipeline.yaml`, each with the stored-data number it comes from.

| Stage | Checks | Look at |
| --- | --- | --- |
| overview | share of the frames each camera produced that were never saved; longest capture gap | `<run>.mp4`, `overview --gaps` |
| overview --propose | throws found; rests not proposed, per rule (a WARNING for scene-detail, repeat or error drops); per exception kind the proposed throws that need a look | `<run>_proposed/<clip>.jpg`, `rests_not_throws` |
| prepare | rows with an empty mask; mask area jumping between neighbouring rows while the box is still or sliding; mask pixels at table depth at rest (the clip's own raw table plane, as the table filter: depth and masks are enough, so it needs no later stage); tray clips: rows with an empty tray mask, tray-mask area jumping; proposed entries: `reviewed` set (a WARNING with the exceptions still listed until it is), masks following the proposal's backward track | `prepare/mask_check.jpg` |
| correct (depth_lag on) | per camera: share of the box mask at table depth on fast slide rows and the depth's misalignment along the motion, before and after; flight / slide rows left without depth by the frame shift | `prepare/depth_lag.npz` (its `lag_correction` record) |
| poses | rows without a pose; resting poses whose lowest corner lies under the clip's own table; with depth_lag on, slide poses under the table (lag-corrected against as recorded), and rows that lost their depth to the frame shift counted apart | `poses/pose_check.jpg`, `poses/{view}.json` |
| analyse | slide rows rejected; accepted left-camera slide rows (at least `friction.min_slide_samples`); resting box centre above the board plane after the depth correction; left/right distance at rest; slide speed only falling; proposed entries: box on the table at the first slide rows (catches an early landing, not a late one); tray clips: rows with a tray floor plane. A hand throw with only the left pose gets the left-camera checks; the two-camera parts say "not checked (right camera not posed)" | `analysis/analysis_check.png`, `analysis/tray_check.jpg` (`--plot`) |
| friction (trays step) | box samples on the tray floor and inside the tray (and the rows the jump test rejected); camera tray tilt against the robot and the tray staying put in the gripper (robot-held); width of each slip onset bracket | `analysis/tray_series.png` |
| friction (fit step) | fit error per throw; EKI and CEM agreeing in friction and in final cost (the clearly higher cost is the search to distrust), for the throw fits and the tray fits of the current staging; fitted friction against the plain deceleration estimate; with a week-8 option on, its own line: left and right camera frictions agreeing (`cameras: both`), box inside the image on the fit window (`border_check`), landing rows kept out of the start (`landing`), two-view rows with both cameras (`positions: two_view`), the largest row-time shift (`row_time_ms_per_row`), held-out sliding distance (`forecast.heldout: leave_one_out`) | `fits/<fit>/<optimizer>/<clip>_fit.png`, `tray_fit/<slide>/`, `plan.json`, `fits/predictions.json` |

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
| `prepare/tray_masks_{view}.npz` | prepare (tray prompt) | SAM2 masks of the tray, packed bits. |
| `prepare/mask_check.jpg` | prepare --mask-check | The masks drawn over the frames. |
| `prepare/depth_check.jpg` | prepare --depth-check | Per row and camera the colour crop next to its depth, shown as height above the clip's own table plane on a fixed colour scale (missing depth magenta), with the mask outline and the share of mask pixels at table depth: shows e.g. the depth smear on a moving box. |
| `prepare/depth_lag.npz` | correct (depth_lag on) | The lag-corrected depth: the keys of `depth.npz`, per row whether it changed, and the correction record (values used, rows moved or left without depth, the lag measured before and after). |
| `poses/{view}.npz`, `poses/{view}.json` | poses | FoundationPose register per row (object-in-own-camera), its run config (resume fingerprint) and progress report. |
| `poses/{view}_lag.npz`, `poses/{view}_lag.json` | poses (depth_lag on) | The same on the lag-corrected depth; unchanged rows carry the as-recorded pose (`rows_reused` in the report). |
| `poses/pose_check.jpg` | poses --pose-check | The estimated box drawn over the frames. |
| `poses/review_{view}.mp4` | the 2026-11-20 dense run | Overlay videos (existing clips only). |
| `analysis/{view}_resolved.npz`, `analysis/{view}_corrected.npz` | analyse | World-frame series with D2 symmetry resolved and plausibility labels; the same with the per-camera depth correction. |
| `analysis/analysis_check.png` | analyse --plot | Time series before and after the analysis. |
| `analysis/tray_{view}.npz`, `analysis/tray_check.jpg` | analyse (tray clips); --plot | Tray floor plane per row (normal, offset, footprint centroid / axis / extent, residual); drawn over the frames. |
| `analysis/tray.npz`, `analysis/tray_series.png` | friction --steps trays | Box in the tray frame, tilts, relative speed, slips (usable for mu_s or not), impacts, path-edge stops; their time series. |
