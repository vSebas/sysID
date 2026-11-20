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
| `scripts/clips.py` | Recordings: continuity check, overview sheets, clip index of a selection, clip preparation (rows, images, depth, SAM2 masks). |
| `scripts/poses.py`, `scripts/pose_backends.py` | FoundationPose register on every row and camera (container `sia-foundationpose`), with resume. |
| `scripts/series.py` | Pose analysis: phases, plausibility, D2 symmetry resolution, local velocity fits, depth vs board plane, depth correction, robot check. |
| `scripts/friction.py` | Friction stage: observation files, throw classification, fit configs, fits and forecasts (container `sia-simple`), tray held by the robot. |
| `scripts/video_sysid.py`, `scripts/support/moving_plane.py` | SIMPLE fit engine (static table or moving plane), EKI/CEM from `../SysID/scripts`. |
| `scripts/reports.py` | Pose-quality and friction reports (HTML + JSON). |
| `scripts/common.py` | Shared settings, paths, statistics, rotations. |
| `configs/pipeline.yaml` | All settings, the clip sets (reviewed selection + capture settings + clip folder). |
| `assets/libero_butter_s0.01/` | LIBERO butter visual mesh in metres (used by FoundationPose); `assets/libero_butter/` is its source. |
| `patches/foundationpose-memory.patch` | `max_batch` chunking applied to `external/FoundationPose` (GPU memory only). |
| `results/*_inputs/` | Reviewed inputs: `selection.json` (clip windows, SAM2 prompts, review labels) and `capture_settings.json`. |
| `results/_pipeline_snapshot_2026-11-19/` | The helper code that produced the stored 2026-11-19/20 results (record only). |
| `data/`, `checkpoints/`, `external/`, `.venv/`, `results/` | Recordings (read-only), weights, vendored repos, environment, outputs. Git-ignored. |

## A new run (from Perception/)

```sh
.venv/bin/python scripts/pipeline.py continuity data/collection230/run1                  # capture gaps (read-only)
.venv/bin/python scripts/pipeline.py overview data/collection230/run1 --out results/overview_collection230
# write results/collection230_inputs/selection.json (format in scripts/clips.py) and capture_settings.json, add a clip set to configs/pipeline.yaml
.venv/bin/python scripts/pipeline.py prepare --set collection230                         # GPU (SAM2), takes the GPU lock
.venv/bin/python scripts/pipeline.py poses --set collection230                           # GPU container, takes the lock itself
.venv/bin/python scripts/pipeline.py analyse --sets collection230 --out results/friction_collection230    # series + depth_correction.json
# set friction.first_pass / second_pass / holdouts in configs/pipeline.yaml for the new recordings, then:
.venv/bin/python scripts/pipeline.py friction --sets collection230 --out results/friction_collection230   # plan, trays, fits (sia-simple), forecasts
.venv/bin/python scripts/pipeline.py report pose --sets collection230 --out results/friction_collection230
.venv/bin/python scripts/pipeline.py report friction --friction results/friction_collection230 --out results/friction_collection230
```

Both GPU stages take the shared lock `/tmp/sia_perception_gpu.lock`; container calls run under an in-container `timeout -s KILL` (process group), and a container the
pipeline started is stopped again.

The collection216-era code (all_runs, table_releases, camera_audit, pose_benchmark, support_sensitivity, focused_improvement, the M3T / MegaPose /
AlignPose comparisons) was removed on 2026-11-20; it is in git (commit 405bef8) and its results are under `results/_excluded/`.

`analyse` writes the resolved and depth-corrected series into the clip folders of the sets it is given; without `--sets` it uses every clip set
in the config, the stored ones included (it would rewrite their series files, with the same numbers).
