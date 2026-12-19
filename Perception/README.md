# Perception: friction of a thrown box from two cameras

Two fixed RealSense D415 cameras (left and right, 640 x 480 colour and depth at 30 Hz) film a small box (or a can) thrown onto a table. The
pipeline cuts each throw into a clip, finds the box in every frame (SAM2 mask, then a FoundationPose registration from colour and depth), turns
the poses into a time series on the table, fits one Coulomb friction coefficient per set of throws by matching the SIMPLE simulator to the
slides, and then tests that friction: the stop prediction (where will a throw stop, given its first frames) and the mid-slide test (the same,
started half way with the frames up to the split only). All settings are in `configs/pipeline.yaml`; every stage is one command of
`scripts/pipeline.py`; nothing needs an agent.

**The method** is the depth-based position: FoundationPose registers the textured mesh on the colour image and the depth of each frame on its
own, and the pose's own position is used. Two corrections are always on:

- **the depth-colour gap** (`depth_lag`): the depth image shows the box where it was a few milliseconds earlier than the colour image. The gap
  is measured per recording and camera on the recording's own throws (`pipeline.py lag`) and the depth around the box is moved back onto the
  colour mask before the pose stage (`pipeline.py correct`). Without it the right camera's position sits 10-24 mm behind the moving box and
  the friction comes out 0.03-0.07 too high. The shift is the box's 3D displacement from the two-camera track, vertical part included, on
  every row where the two cameras' mask-centroid rays cross (one form, no height threshold, 2026-12-06); a row without a crossing gets the
  horizontal height-preserving shift. Stored poses made before that date predate it, `correct` + `poses` refresh them.
- **the row time** (`friction.row_time_ms_per_row`): the colour sensor reads its rows one after another, 0.0685 ms per row (measured with a
  100 Hz flash, both cameras), so a box in the lower part of the image is seen later than the frame's time stamp says. Each pose's time is
  shifted by the row the box is on.

Every fit is made twice, from the left camera and from the right camera, and the two frictions are compared. A fit matches positions and
orientation (`friction.observation: position_and_rotation`, the default); `position_only` switches the rotation off: it was used for the week-8
version-1 numbers and lowers nothing but the rotation match. The can (a cylinder) is always fitted on positions only, whatever the setting, since
its spin about the axis cannot be observed; the plan says so. The box on the dustpan tray (held by the robot or by hand) has its own path: tray
pose, slip onsets and free slides (`friction --steps trays`, see "Tray clips").

Conventions: world = robot base (z up), metres; times in seconds since the first trajectory row (step_start) of a recording; FoundationPose poses
are object-in-own-camera, mapped with `input.json` cameras[view].W (base_from_camera); exposure settings are in 100 us units and are not stored in
the recordings (capture-settings file). Stored poses are never changed: the analysis writes its own files next to them.

## Layout

| Path | Role |
| --- | --- |
| `scripts/pipeline.py` | Command-line entry point, one sub-command per stage. |
| `scripts/clips.py` | Recordings: overview (timing summary, review video, contact sheet, seed frames), clip index of a selection, clip preparation (rows, images, depth, SAM2 masks). |
| `scripts/propose.py` | Proposed selection of a hand-throw recording (`overview --propose`): rests of the box, SAM2 tracking back, window, seed, prompts, labels, exceptions. |
| `scripts/depth_lag.py` | The depth-colour gap: measurement (`lag`), correction (`correct`) and its two check images. |
| `scripts/poses.py`, `scripts/pose_backends.py` | FoundationPose register on every row and camera (container `sia-foundationpose`, or the machine's own environment), with resume. |
| `scripts/series.py` | Pose analysis: phases, plausibility, D2 symmetry resolution, local velocity fits, depth vs board plane, depth correction; the tray floor planes of tray clips. |
| `scripts/friction.py` | Friction stage: observation files, throw classification, fit configs, fits (container `sia-simple`), the predictions (stop prediction, mid-slide test); tray clips: tray pose, slip onsets, free slides, moving-plane fit inputs. |
| `scripts/video_sysid.py`, `scripts/support/moving_plane.py` | SIMPLE fit engine (static table, or the moving plane of the robot-held tray; box or upright cylinder), EKI/CEM from `../SysID/scripts`. |
| `scripts/reports.py` | Pose-quality, friction and tray reports (HTML + JSON); the analysis time series, the per-throw prediction figures, the tray check image and series plot. |
| `scripts/common.py` | Shared settings, paths, the clip folder layout (`CLIP_FILES`, `clip_file`, the tray clips' files `TRAY_KEYS`), the motion of a clip (`motion_of`), the object of a clip set (`object_of`), statistics, rotations. |
| `configs/pipeline.yaml` | All settings: the clip sets, the measured gap values, the fit plan, the tray settings, the check thresholds. |
| `configs/machines.yaml` | Per-machine settings laid over the config: how the FoundationPose and SIMPLE stages are started where there is no docker (Jedi). |
| `assets/libero_butter_s0.01/` | LIBERO butter visual mesh in metres (the box); `assets/libero_tomato_sauce_s0.01/` the tomato-sauce can at the same scale (`asset.json` gives its radius and height). |
| `patches/foundationpose-memory.patch` | `max_batch` chunking applied to `external/FoundationPose` (GPU memory only). |
| `results/inputs/` | One `<set>.json` selection per clip set (clip windows, SAM2 prompts, review labels), `capture_settings.json` (exposure and gain of every recording) and `depth_correction_week7.json` (the depth shifts of the tray clips' recordings, `analysis.depth_correction_from`). |
| `results/clips/<set>/<clip>/` | One clip: `input.json` (the record) and `prepare/`, `poses/`, `analysis/` (see "A clip folder"). |
| `results/analysis/` | `depth_correction.json`, the summary `analyse` writes; read by `report friction`. |
| `results/friction/`, `results/pose_report/` | Friction fits, predictions and report; pose quality report. |
| `results/tests/` | One folder per one-off experiment of the development (see `results/tests/INDEX.txt`); archived ones are in `results/_excluded/tests_archive_2026-12-02/`. |
| `data/`, `checkpoints/`, `external/`, `.venv/`, `results/` | Recordings (read-only), weights, vendored repos, environment, outputs. Git-ignored. |

Recordings live in `data/<collectionNNN>/<run>/` (metadata.yml with the camera calibration, trajectory.hdf5 with the time stamps, the two colour
videos and depth arrays). The clip sets of the config: `collection232_run16` (box on the white paper, 20 throws; friction 0.356 left / 0.350
right from 19 / 18 usable throws, stop prediction 2.3 %), `collection232_run18` (the can on the same paper, 12 throws; friction 0.3185 / 0.3213
with the cylinder body, stop prediction 2.5-2.8 %), `collection231` (tablecloth, four throw directions, 64 throws), `collection229` (tablecloth,
five depth-sensor settings, 33 throws) and `trays` (the box on the dustpan tray, robot-held and hand-held, 20 clips of collections 226-228, left
camera). The earlier hand throws under `results/clips/collection226_228` and `collection221_223` hold poses registered on the recorded depth,
which this pipeline reads for tray clips only (see History). The depth correction is pooled per calibration over the clips analysed together:
`collection232_run16` and `collection232_run18` share one calibration, so their series (and the run-16 friction) depend on whether both sets are
analysed, as the default `analyse` does.

## From a new recording to friction, stop prediction and mid-slide test

Run from `Perception/`. Stages marked GPU take the shared lock `/tmp/sia_perception_gpu.lock`; the FoundationPose and SIMPLE containers are
started when needed and stopped again if the stage started them.

```sh
# 1. look at the recording and propose its throws (GPU for the SAM2 part)
.venv/bin/python -P scripts/pipeline.py overview data/collection233/run1 --out results/overview_collection233     # timing summary, review video, contact sheet
.venv/bin/python -P scripts/pipeline.py overview data/collection233/run1 --propose --out results/overview_collection233   # results/overview_collection233/collection233_run1_proposed.json
# review the proposal's exceptions on their check images, set reviewed: true, copy the file to results/inputs/collection233.json, add the
# recording to results/inputs/capture_settings.json (exposure, gain) and a clip set `collection233` to configs/pipeline.yaml (clip_sets)

# 2. clips, gap, poses
.venv/bin/python -P scripts/pipeline.py prepare --set collection233 --mask-check --depth-check    # GPU (SAM2): rows, images, depth, masks
.venv/bin/python -P scripts/pipeline.py lag --sets collection233                                  # measures the depth-colour gap; prints a depth_lag.values block
# paste that block into configs/pipeline.yaml under depth_lag: values: (the per-run lines); `correct` refuses to run without it
.venv/bin/python -P scripts/pipeline.py correct --set collection233                               # prepare/depth_lag.npz + the stage and gap check images
.venv/bin/python -P scripts/pipeline.py poses --set collection233 --pose-check                    # GPU container: poses/<view>_lag.npz (both cameras)

# 3. analysis, friction, predictions, reports
.venv/bin/python -P scripts/pipeline.py analyse --sets collection233 --out results/analysis_collection233       # series + depth_correction.json
# name the recording in configs/pipeline.yaml friction.first_pass (one pooled fit) and/or friction.second_pass (one fit per entry), then:
.venv/bin/python -P scripts/pipeline.py friction --sets collection233 --out results/friction_collection233     # plan, fits (EKI + CEM, both cameras), predictions, figures
.venv/bin/python -P scripts/pipeline.py report pose --sets collection233 --out results/friction_collection233
.venv/bin/python -P scripts/pipeline.py report friction --friction results/friction_collection233 --analysis results/analysis_collection233 --out results/friction_collection233
```

`prepare`, `correct` and `poses` take `--clips a,b` to work on some clips of the set only. The friction stage fits one object per folder. The
stored default results (2026-12-04, positions and orientation) cover the white paper and one tablecloth recording: `results/friction` holds the
EKI fits of `collection232_run16` (the first pass) and `collection231` run 1, both cameras, with their stop prediction and mid-slide test (the
plan was made with `--sets collection232_run16,collection231` and `second_pass` restricted to run 1; the config's other runs and the CEM fits
were not run), and `results/friction_can` holds the can (`--sets collection232_run18 --out results/friction_can`, EKI and CEM). Where the
results land (`--out` folders; without `--out` the stored folders of `paths` are REPLACED):

- the friction: `<friction folder>/fits/<fit>/<optimizer>/summary.json` (`friction`), one `<fit>` per entry of the plan (`first_pass` for the
  pooled recordings, `second_<entry>` per second-pass entry, `<fit>_right` for the right camera), `plan.json` (every throw, usable or why not,
  the closed-form deceleration estimate per throw) and the check block the stage prints;
- the stop prediction and the mid-slide test: `<friction folder>/fits/predictions.json` (per fit and camera: per-throw and summary numbers) and
  one figure per throw in `fits/series/`;
- the reports: `friction_report.html` and `pose_quality_report.html` in their `--out` folders.

`friction --steps plan,fit,predict` is the default; `--steps fit --fits first_pass_eki` repeats one fit, `--steps predict` only the predictions
(it needs the EKI fits). A friction run fits the entries of the plan that are present in its `--sets`; with several recordings in one set
(as collection231) list each run in `second_pass` to fit them one by one.

## Machines: Pacman and Jedi

The commands above are the same on both machines. What differs is in `configs/machines.yaml`, which `scripts/common.py` lays over the config
(also over a config named by `PERCEPTION_CONFIG`): the entry whose name starts the host name applies, or the one named by the environment
variable `PERCEPTION_MACHINE`.

- **Pacman** has no entry: FoundationPose and SIMPLE run in their docker containers (`containers` in `configs/pipeline.yaml`).
- **Jedi** (no docker rights): `poses` runs FoundationPose on the host in the environment `/data/franka/sebasmp/fp_env`
  (`containers.pose_command`), and the fits and predictions run SIMPLE in the udocker image `simple` with the repository mounted at
  `/workspace` (`containers.simple_command`). Same GPU lock and time limits; the graphics card is `CUDA_VISIBLE_DEVICES` of the calling shell
  (default 0).

Setting up Jedi, once (everything stays in `/data/franka/sebasmp`; the repository must be on `/data`, the results are written inside it):

```sh
bash Perception/scripts/jedi/build_fp_env.sh     # FoundationPose environment (already built; its code and weights are in main/Perception)
bash Perception/scripts/jedi/build_pipe_env.sh   # host environment with SAM2, linked as Perception/.venv; links data/ to /data/franka/experiments
# copy from Pacman: checkpoints/sam2.1_hiera_tiny.pt and results/inputs/ (selections, capture settings; results/ is not in git)
```

Checked on 2026-12-18 with collection232 run 16 from the raw recording (propose, prepare, lag, correct, poses, analyse, friction with the two
EKI fits, predictions, reports): 27 minutes in all, poses 0.6 s per frame; friction 0.353 left / 0.348 right, stop prediction 2.6 % / 2.5 %
(Pacman's stored 0.356 / 0.350 and 2.3 % were analysed together with run 18). The SAM2 masks are not bit-identical between the machines (other
graphics card and PyTorch build): the measured gap was 8.86 ms + 4.77 mm / 13.02 ms on Jedi against 8.94 ms + 4.92 mm / 12.73 ms on Pacman.
The scripts `run_fp.sh`, `run_fric.sh`, `run_all3d.sh`, `run_jedi_in.sh` and `run_sweep.sh` in `scripts/jedi/` are the launchers of earlier
tests and still point to the old copy in `/data/franka/sebasmp/main`.

## The stages

| Stage | What it does | Needs |
| --- | --- | --- |
| `overview` | Timing summary of a recording (frames lost, capture gaps), a review video and a contact sheet; `--seed T` gridded frames to read a box prompt from; `--propose` the proposed selection of a hand-throw recording (`scripts/propose.py`). | the recording |
| `prepare` | For every entry of the set's selection: the clip rows, both cameras' colour images and aligned depth, SAM2 masks from the entry's prompt (and from the tray prompt of a tray clip; long clips in chunks); writes `input.json` last (its presence means prepared). A clip whose entry changed since is refused, not silently reused. | GPU (SAM2) |
| `lag` | The depth-colour gap per run and camera from the set's hand throws: on fast slide rows the depth's box is located against the colour mask (both cut by the plane 13 mm above the table); the lag is the offset along the motion over the speed. Prints the `depth_lag.values` block (per clip set and per run) and writes `lag_<sets>.json`. | prepared clips |
| `correct` | The gap-corrected depth `prepare/depth_lag.npz` of the hand throws: on flight and slide rows the depth around the box is moved by the box's image displacement over the lag (optionally the camera's next depth frame first), each moved value scaled so that its point keeps its height above the table. Also the two check images. Stops with the lag command when a throw has no measured values and no opt-out. Tray clips keep their recorded depth (named, not changed). | `depth_lag.values` |
| `poses` | FoundationPose register per row and camera on the corrected depth into `poses/<view>_lag.npz` (resumes a stopped run); a tray clip registers on its recorded depth into `poses/<view>.npz`. Refreshes the check images with the poses drawn. | GPU container |
| `analyse` | Phases from the review labels, plausibility (below the table, position jumps), symmetry resolution, local velocity fits, the per-camera depth correction (each pose moved toward its camera by the median table range error of the raw depth against the calibrated board plane, measured on the analysed hand throws of the same calibration; a clip of a day without such throws, the tray clips, takes the stored value of `analysis.depth_correction_from`), the resolved and corrected series into `analysis/`; for tray clips also the tray floor plane per row and camera. | poses |
| `friction` | plan: observation files (table frame per calibration, every usable throw's window from the first slide frame to 0.3 s into the rest), the fit plan and one EKI and one CEM config per fit and camera. fit: the fits in the SIMPLE container (the plan's and the staged tray fits). predict: the stop prediction, the mid-slide test, the per-throw figures. trays (not by default): the box on the tray, see "Tray clips". | analysed series, container `sia-simple` |
| `report` | `pose`: pose quality of the analysed series. `friction`: the fits, predictions and throws of a friction folder. `tray`: the tray clips of a friction folder. | the stored files |

## What the friction fit assumes

- One Coulomb friction coefficient for the whole slide, shared by all throws of a fit: the same value while the box slides and while it
  sticks (SIMPLE's Coulomb cone; no separate static value).
- The real box: 96 x 47 x 26 mm (`assets.box_dimensions_m`), 0.085 kg from a kitchen scale, uniform density, so the centre of mass is in the
  middle. The mass cancels for sliding (the deceleration is friction x g). The can (`clip_sets.collection232_run18.object`) is an upright
  cylinder of the asset's radius and height, written with an upright orientation.
- A flat, rigid, level table: the half-space under the table frame, gravity (9.81 m/s^2) perpendicular to it; per calibration the plane is
  parallel to the calibrated board plane, at the height where the resting boxes sit. Time step 1 ms.
- Unknowns: the friction (bounds 0.05-1.0, start 0.4) plus 12 starting values per throw: position and rotation within 20 mm and 0.2 rad of
  the first observed pose, linear and angular velocity within 1 m/s and 12 rad/s of the start velocity from the local fits.
- Data: one camera's depth-corrected, symmetry-resolved series (`corr_left` for `<fit>`, `corr_right` for `<fit>_right`), each pose at its
  row-time-shifted capture time, accepted rows only, from the first slide row with a local-fit velocity to 0.3 s (`rest_kept_s`) after the
  last slide row. Throws that tumble, rock, bounce, keep fewer than 4 accepted slide rows or start slower than 0.1 m/s are left out.
- Match: each position error is divided by 5 mm and each rotation error by 0.05 rad before they are squared and summed
  (`friction.observation: position_and_rotation`, the default). With `position_only` the rotation weight is switched off in the fit config
  (the week-8 version-1 numbers); it lowers nothing but the rotation match. A cylinder is always matched on positions only.
- EKI and CEM use the general recipe in `friction.model.methods`; ensemble/population size and evaluation budget follow a rule on the number
  of unknowns, and both start with the spread `prior_std` (0.08). The code does not tune them on these throws; the agreement of EKI and CEM
  is the check. Every fit config carries seed 0, so a fit repeats exactly.

The closed-form estimate (`decel_mu` per throw in `plan.json`: a constant deceleration along a straight line fitted to the measured positions,
no simulator) is the plain check of each fit.

## Stop prediction and mid-slide test

Both run in `friction --steps predict` on the training throws of every EKI fit, each throw with the friction of the OTHER throws (the median of
their one-parameter fits, leave one out), so no throw predicts itself. The results are in `fits/predictions.json` (per fit and camera) and the
check block of the stage; `fits/series/<throw>_<fit>_<camera>.png` shows each throw.

- **Stop prediction**: start at the first slide frame with that frame's position and orientation; the speed along the slide from a least-squares
  fit over the first `forecast.start_frames` frames (5) assuming constant deceleration with the other throws' friction; the speed across the
  slide from a line through those frames; one simulation to the stop. Error = the simulated stop minus the observed rest along the slide, in %
  of the slide distance (+ = too far). Five start frames: 2.3 % mean |error| on the white paper, both cameras (three frames give 4.5 %; the
  measured local-fit velocity or a finite difference read a decelerating box too slow). On the tablecloth 1-6 % per run, one run 10 %
  (collection231 run 4, right camera).
- **Mid-slide test**: the split is the frame nearest to half the slide distance (at least the third frame); position and orientation are that
  frame's; the speed comes from a fit over frames 0 to the split only (the same constant-deceleration rule); one simulation to the stop. Scored
  on the frames after the split (path rms) and at the stop (% of the remaining distance). It shows whether the first half of a slide predicts
  the second.

Throws without a plausible rest row in their window have no slide distance and are listed under `not_evaluated`.

## Check images

| Image | Written by | What it shows |
| --- | --- | --- |
| `prepare/mask_check.jpg` | `prepare --mask-check` | Per row a 3x crop around the box, left and right, with the SAM2 mask outline (green; holes red), its area and the number of pieces. NO MASK in red when SAM2 lost the box. |
| `prepare/depth_check.jpg` | `prepare --depth-check` | Per row and camera the colour crop next to the recorded depth of the same region as height above the clip's own table plane (TURBO scale, -10 to 50 mm; no depth magenta), with the mask outline and the share of mask pixels at table depth: the depth smear of a moving box. |
| `prepare/stage_check_<view>.jpg` | `correct`, refreshed by `poses` | One row per frame, full frames at half size: colour with the mask outline; the recorded depth; the corrected depth (dark = near, black = no depth); colour with the registered box (magenta). The whole chain of one camera at a glance. |
| `prepare/lag_check_<view>.jpg` | `correct`, refreshed by `poses` | The flight and slide frames zoomed around the box: colour, recorded depth and corrected depth as height above the table, mask outline green, the registered box magenta. A corrected gap shows as the depth's box moving from behind the mask onto it. |
| `poses/pose_check.jpg` | `poses --pose-check` | Per row a 3x crop with the registered box drawn (green edges, red long axis) over the colour image and the mask outline; NO POSE where a row failed. |
| `analysis/analysis_check.png` | `analyse --plot` | Time series of both cameras before (raw poses, rejected samples crossed out) and after the analysis (accepted, flips resolved, depth corrected): x, y, z, heading, speed, phases shaded. |
| `fits/<fit>/<optimizer>/<throw>_fit.png` | `friction` (fit) | Simulated against observed positions of each fitted throw and its rotation error. |
| `fits/series/<throw>_<fit>_<camera>.png` | `friction` (predict) | Observed against predicted x, y, heading, tilt and speed over time for the stop prediction and the mid-slide run, with the position and rotation error over time. |

## What each stage checks

Every stage ends with a block of check lines: `OK` or `WARNING`, the measured value, what was expected and, for a WARNING, the check image or
file to open. A WARNING never stops a stage and never changes a result. The thresholds are in the `checks` section of `configs/pipeline.yaml`,
each with the number it comes from.

| Stage | Checks |
| --- | --- |
| overview | share of the frames each camera produced that were never saved; longest capture gap |
| overview --propose | throws found; rests not proposed, per rule; per exception kind the proposed throws that need a look |
| prepare | rows with an empty mask; mask area jumping between neighbouring rows while the box is still or sliding; mask pixels at table depth at rest; tray clips: empty tray masks, tray-mask area jumping; proposed entries: `reviewed` set, masks following the proposal's backward track |
| correct | per camera: share of the box mask at table depth on fast slide rows and the depth's misalignment along the motion, before and after; flight / slide rows left without depth by the frame shift |
| poses | rows without a pose; resting poses whose lowest corner lies under the clip's own table |
| analyse | slide rows rejected; accepted left-camera slide rows (at least `friction.min_slide_samples`); resting box centre above the board plane after the depth correction; left/right distance at rest; slide speed only falling; proposed entries: box on the table at the first slide rows; tray clips: rows with a tray floor plane |
| friction | fit error per throw; EKI and CEM agreeing in friction and in final cost; fitted friction against the closed-form deceleration estimate (a tray fit against the model-free kinetic friction of its slide); left and right camera frictions agreeing; box inside the image on the fit window; the largest row-time shift; the stop prediction's mean error; the mid-slide test's mean error; with `positions: two_view`, the rows that fell back to the surface position |
| friction trays | per tray clip the share of accepted box samples on the tray floor and inside the tray; robot-held clips: the left camera's tray tilt against the robot, the tray staying put in the gripper; per slip onset the width of its bracket |

With `friction.observation: position_only`, and for the can, the rotation part of "fit error per throw" is expected to WARN: the rotation is
not fitted.

## Settings that are checks or alternatives, not defaults

`friction.observation: position_only` switches the rotation off (the default `position_and_rotation` fits it). `friction.positions`:
`surface` (the pose's line of sight cut with the plane at the throw's resting height) and `two_view` (both cameras' lines of sight crossed) are
depth-free positions; they were the comparison that showed what the depth costs and stay as checks (`plan.json` records the per-throw height
shift they need). `depth_lag.values: {<set>: recorded}` is the explicit opt-out of the gap correction for a set without a measurement (the
recorded depth is kept, the poses then sit behind the moving box). `friction.vertical`: up for the tray tilts, `board_plane` (the default) or
`base_z`; they differ by 1.3 deg in all calibrations and that ambiguity is added to every tray tilt accuracy; the throw fits support
`board_plane` only.

## Tray clips

Tray clips (name starting with `tray`, robot-held, or `dust`, held by hand; clip set `trays`, 20 clips, long clips are fine): give each view's
prompt a `tray` entry (its own SAM2 box / clicks, see `scripts/clips.py`). `prepare` then also segments the tray (`prepare/tray_masks_{view}.npz`).
A tray clip is not gap-corrected (the gap is measured on the fast slides of hand throws; a tray moves slowly): `correct` leaves it alone, `poses`
registers on its recorded depth into `poses/{view}.npz`, and `analyse` reads those poses, takes the depth shift of its calibration from
`analysis.depth_correction_from` (`results/inputs/depth_correction_week7.json`, measured on the week-7 hand throws of the same days; the
calibration is shared with collection229, recorded four days later, and the depth error drifts from day to day) and fits the tray floor per
row and camera to the depth inside the tray mask (`analysis/tray_{view}.npz`). `friction --steps trays` puts the box in the tray frame
(robot-held: robot pose and one fixed gripper-to-tray transform from the box resting at the clip start; held by hand: both cameras' floor
planes) and finds slip onsets, free slides and impacts (`trays.json`, `analysis/tray.npz`, `analysis/tray_series.png`); it stages a moving-plane
SIMPLE fit per robot-held free slide from rest (`tray_fit/staged.json`), which `friction --steps fit` fits; each fit writes `fitted_on.json`
(sha1 of its config and observation file) and the reports use a tray fit only when that sha1 is the one staged. `report tray` summarises
everything. The stored tray results are in `results/tests/tray` (2026-11-22; its clips are the ones under `results/clips/trays`).

## Proposed selections

`overview --propose` (`scripts/propose.py`, settings in the `propose` section) finds the throws of a hand-throw recording without a hand-given
prompt: the box at rest on the table (background subtraction against the recording's median frame, a box-sized region still for about 0.45 s
that both cameras see at the same table point), SAM2 tracking each rest backwards through slide and flight into the hand, which gives the
throw test, the seed (the last capture with the whole box still in the hand), the prompts, the motion interval and the release/landing labels.
Every label lies halfway between two captures. The output, `<collection>_<run>_proposed.json`, is a selection file with a `proposal` block per
entry (rest, track, exceptions, check image) and `reviewed: false`; the reviewer sets `reviewed: true` after checking it (until then `prepare`
prints a WARNING). Neither the file nor its image folder is ever overwritten. The landing check of `analyse` catches a landing labelled too
early, not one labelled too late; a late landing shows only in the check images. The detection and label thresholds were tuned on the 50
hand-selected throws; only collection221/run4 is independent (the archived test `auto_selection`).

## A clip folder

Defined once, in `scripts/common.py` (`CLIP_FILES`); `{view}` = left | right. The clip name says what moves the box (`hand`, `tray`, `dust`;
`common.MOTION`); an entry with another prefix is skipped by every stage.

| File | Written by | Content |
| --- | --- | --- |
| `input.json` | prepare (last) | The record: cameras (K, W), object, review labels, selection entry; its presence means the clip is prepared. |
| `prepare/images.npz`, `prepare/depth.npz` | prepare | Rows, capture times, BGR images of both cameras; raw aligned depth of the same rows with validity flags. |
| `prepare/masks_{view}.npz`, `prepare/tray_masks_{view}.npz` | prepare | SAM2 masks of the box (and of the tray, tray clips), packed bits. |
| `prepare/mask_check.jpg`, `prepare/depth_check.jpg` | prepare (options) | Check images, see above. |
| `prepare/depth_lag.npz` | correct | Hand throws: the gap-corrected depth, the keys of `depth.npz`, per row whether it changed, and the correction record (values used and where from, rows moved or left without depth, the gap measured before and after). |
| `prepare/stage_check_{view}.jpg`, `prepare/lag_check_{view}.jpg` | correct, poses | Check images, see above. |
| `poses/{view}_lag.npz`, `poses/{view}_lag.json` | poses | Hand throws: FoundationPose register per row on the gap-corrected depth (object-in-own-camera), its run config (resume fingerprint) and progress report. |
| `poses/{view}.npz`, `poses/{view}.json` | poses | Tray clips: the same registration on the recorded depth (`common.TRAY_KEYS`). |
| `poses/pose_check.jpg` | poses --pose-check | Check image, see above. |
| `analysis/{view}_resolved.npz`, `analysis/{view}_corrected.npz` | analyse | World-frame series with D2 symmetry resolved and plausibility labels; the same with the per-camera depth correction (what `friction` reads), plus per row the row-time-corrected capture time (`capture_row_s`) and the depth-free two-camera position of the box with its ray miss (`two_view_xyz`, `two_view_miss_mm`; every row where both cameras have a mask; stored, used by no stage yet). |
| `analysis/analysis_check.png` | analyse --plot | Check image, see above. |
| `analysis/tray_{view}.npz`, `analysis/tray_check.jpg`, `analysis/tray.npz`, `analysis/tray_series.png` | analyse, friction --steps trays | Tray clips: floor plane per row, the box in the tray frame, slips, impacts, and their drawings. |

`analyse` writes the resolved and corrected series into the clip folders of the sets it is given; without `--sets` it uses every clip set in
the config (it would rewrite their series files). `prepare` keeps a clip whose `input.json` exists only while its selection entry still gives
what the clip was prepared from; when an entry was edited after its clip was prepared, `prepare` stops and names the clip and the fields.
Both GPU stages take the shared lock; container calls run under an in-container `timeout -s KILL`, and a container the pipeline started is
stopped again.

## History

The results stored before 2026-11-29 (`results/clips/collection221_223`, `collection226_228`, `results/friction`) were made on the recorded
depth (`poses/<view>.npz`) with the left camera and position-and-rotation weights; the code that reads and reproduces them is in git before
2026-12-04 (branch `cleanup`, commit ebe8a3b and earlier). On 2026-12-02 the options the development rejected were removed: the uncorrected
and the fused left+right series, the table filter of the pose stage (changed no pose), the plain image shift of the gap correction (lowered
the points on a steep camera), the depth frame shift of `prepare` (superseded by the frame shift inside the gap correction), and the
measured-velocity start of the forecast (read a decelerating box too slow). On 2026-12-04 the scripts were reduced to the one method and
layout described here: removed were the robot clip set `collection224_robot` (borrowed calibration, the robot check of `analyse`), the switch
back to the recorded depth for hand throws (`depth_lag.enabled`) and the reuse of as-recorded poses, the one-camera fits (`friction.cameras`),
the held-out throws and the landing filter (`friction.holdouts`, `friction.landing`), and `overview --window / --gaps / --gap-ms / --period`.
The tray path (tray clips, `friction --steps trays`, the moving plane of the simulator, `report tray`) and `friction.observation` with both
values were kept; the tray clips moved from the tray test into `results/clips/trays` and stay the only clips registered on the recorded depth.
Later that day the default became `position_and_rotation` (the week-8 version-1 numbers, 0.364 / 0.357 on the white paper, were positions
only) and the stored default outputs were regenerated with it for collection232 run 16, collection231 run 1 and the can (EKI; the other
runs and the CEM fits were not run).
The one-off experiments behind every number here are in `results/tests/` (index: `results/tests/INDEX.txt`); the collection216-era code was
removed on 2026-11-20 (commit 405bef8) and its results are under `results/_excluded/`.
