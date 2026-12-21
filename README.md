# Friction of a thrown object from two cameras

Two fixed RealSense D415 cameras film a small box (or a can) thrown by hand onto a table. From a recording, the pipeline finds the throws,
estimates the object's 6D pose in every frame of both cameras, and fits the friction coefficient between object and table by matching the
SIMPLE simulator to the slides. It then tests that friction by predicting where each throw stops.

## Run it

Everything lives in `Perception/`; all commands run from there and all paths below are relative to it.

Before the first run:

1. **On Jedi, set your folder.** The environments and temporary files live in a folder of your own, named by `SIA_BASE`. Without it the
   pipeline and the setup scripts stop with a message. Pacman does not need it.

   ```sh
   echo 'export SIA_BASE=/data/franka/<your folder>' >> ~/.bashrc && source ~/.bashrc
   ```

2. **Give the recording's exposure and gain** in `Perception/configs/capture_settings.json`. They are not saved in the recordings, and the
   pipeline refuses a recording without them.

3. **Put the dataset where the code looks for it**: `Perception/data/<collectionNNN>/<runN>/`, for example `data/collection232/run16/`.
   Either copy the collection folders into `Perception/data/`, or make `data` a link to the folder that holds them:

   ```sh
   ln -s /path/to/dataset data      # /path/to/dataset contains collection232/run16/...
   ```

   A run folder must contain `left_color.mp4`, `right_color.mp4`, `left_depth.npz`, `right_depth.npz`, `metadata.yml` (the camera
   calibration) and `trajectory.hdf5`. The folder names give the set name: `collection232/run16` is the set `collection232_run16`.
   The recordings are only read. On Jedi the setup script makes this link to `/data/franka/experiments`.

Then, for the recording in `data/collection233/run1`:

```sh
.venv/bin/python -P scripts/pipeline.py run --set collection233_run1
```

That is everything. It stops at the first stage that fails.

To look at a stage's result before going on, or to repeat a stage, run the stages one by one:

```sh
P=".venv/bin/python -P scripts/pipeline.py"; S=collection233_run1; R=results/runs/$S
$P propose data/collection233/run1
$P prepare --set $S
$P correct --set $S
$P poses   --set $S
$P analyse  --sets $S --out $R/analysis
$P friction --sets $S --out $R/friction --analysis $R/analysis
```

`--clips a,b` limits prepare, correct and poses to some clips. The fits use EKI. Each fit also has a CEM
version as a cross-check of the search, run only when named: `friction --steps fit --fits first_pass_cem` (`run` takes `--fits` too).
`pipeline.py --help` lists every option.

## The stages and where to check their results

`run` executes these six stages in order; each can also be run on its own. Paths are relative to `Perception/`; `<clip>` stands for
`results/clips/<set>/<clip>`.

| # | Stage | What it does | Look at afterwards |
| --- | --- | --- | --- |
| 1 | `propose` | Finds the throws in the recording and writes the selection: per throw its time window, start frame and mask prompt. Skipped by `run` when the selection exists. | `results/inputs/<set>.json` (its `exceptions` list names the doubtful throws) and one image per throw in `results/inputs/<set>/` |
| 2 | `prepare` | Cuts each throw into a clip: colour images, depth, and the SAM2 mask of the object in every frame. | `<clip>/prepare/mask_check.jpg`, `depth_check.jpg` |
| 3 | `correct` | Measures how many milliseconds the depth images lag behind the colour images, then shifts the depth around the object to compensate. | `results/clips/<set>/lag_<set>.json` (the measured lag) and `<clip>/prepare/lag_check_{left,right}.jpg`, `stage_check_{left,right}.jpg` |
| 4 | `poses` | FoundationPose estimates the object's 6D pose in every frame, for both cameras. The long stage: about half of the run time. | `<clip>/poses/pose_check.jpg` |
| 5 | `analyse` | Turns the poses into a time series on the table: labels flight, slide and rest, rejects implausible poses, resolves the box's symmetry, applies a per-camera depth shift. | `<clip>/analysis/analysis_check.png` and `results/runs/<set>/analysis/pose_quality_report.html` |
| 6 | `friction` | Fits one friction coefficient per camera to the slides with SIMPLE, then tests it by predicting where each throw stops. | `results/runs/<set>/friction/friction_report.html`: the friction per camera, the fit of every throw, the stop predictions |

Stages 1, 2 and 4 use the graphics card.

The numbers behind the friction report are in `friction/fits/<fit>/<optimizer>/summary.json` and `friction/fits/predictions.json`.

Every stage also ends with a block of check lines, `OK` or `WARNING`, each with the measured value, what was expected and the file to open.
A WARNING never stops a stage and never changes a result.

## What you may want to do by hand

- **Review the proposed throws** before `prepare`: correct or delete entries in the selection file and set `reviewed: true`. A selection file
  is never overwritten; move it away to propose again. A clip already prepared from an entry that changed is refused until its folder is moved away.
- **Fix the lag values**: `correct` uses the values it measures unless `depth_lag: values:` in the config has an entry for the recording.
- **Fit several recordings together**, or **use another object**: `friction.first_pass` / `second_pass` and `clip_sets` in the config (the can,
  `collection232_run18`, is the example).

## Files

| Path | What |
| --- | --- |
| `scripts/pipeline.py` | The command line; one function per stage. |
| `scripts/propose.py`, `clips.py`, `depth_lag.py`, `poses.py`, `series.py`, `friction.py`, `reports.py` | The stages, in that order. |
| `scripts/video_sysid.py`, `optimizers.py` | The friction fit in SIMPLE and its optimizers (EKI, the default; CEM, a cross-check). |
| `configs/pipeline.yaml` | Every setting, each with a comment saying what it is and where its value comes from. |
| `configs/machines.yaml` | What differs between machines. |
| `assets/` | The meshes of the box and the can. |
| `results/inputs/` | The selections. Not in git. |
| `results/clips/<set>/<clip>/` | One clip: `prepare/`, `poses/`, `analysis/`. Not in git. |
| `data/`, `checkpoints/`, `external/`, `.venv/`, `studies/` | Recordings, weights, FoundationPose, the environment, old studies. Not in git. |

The method itself (the two corrections, what the fit assumes, how each check is defined) is documented where it is implemented: the text at
the top of each script and the comments in `configs/pipeline.yaml`.

## Results so far

| Set | Object, surface | Friction left / right |
| --- | --- | --- |
| `collection232_run16` | box, white paper | 0.356 / 0.350 |
| `collection232_run18` | can, white paper | 0.319 / 0.321 |

`collection231` and `collection229` are the box on the tablecloth. Run 16 and run 18 share one camera calibration and these values were
analysed together; run 16 alone gives 0.353 / 0.348.

## Machines

The commands are the same on both.

- **Pacman**: FoundationPose and SIMPLE run in the docker containers `sia-foundationpose` and `sia-simple` (image of SIMPLE: `Dockerfile` in the repository root).
- **Jedi** (no docker): FoundationPose runs in its own environment and SIMPLE under udocker, as set in `configs/machines.yaml`. Choose the
  graphics card with `CUDA_VISIBLE_DEVICES`. With `SIA_BASE` set (see "Run it"), set up once:

```sh
bash Perception/scripts/setup/build_fp_env.sh     # FoundationPose environment (needs external/FoundationPose and checkpoints/foundationpose from Pacman)
bash Perception/scripts/setup/build_pipe_env.sh   # host environment with SAM2, linked as Perception/.venv; links data/ to /data/franka/experiments
# copy from Pacman: checkpoints/sam2.1_hiera_tiny.pt (and results/inputs/ to reuse the reviewed selections)
```

A full run of one recording of 20 throws takes about 25 minutes on Jedi.
