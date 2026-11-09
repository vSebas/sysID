# Perception: two-view object poses for friction system identification

Rigid-object poses from the collection216 top and side cameras, plus a Coulomb friction fit on the accepted run11 box poses. All metric values are conditional on the recorded stereo baseline.

## Layout

| Path | Role |
| --- | --- |
| `scripts/table_releases.py` | Entry 1: SAM2 mask, CoTracker3 face tracks, stereo face-pose fit per reviewed run11 throw. |
| `scripts/all_runs.py` | Entry 2: windowed SAM2 silhouettes, box/cylinder pose by two-view IoU, fingerprinted window caches. |
| `scripts/camera_audit.py` | Entry 3: background stability, drift and epipolar checks. Writes no calibration. |
| `scripts/video_sysid.py` | Entry 4: real-video adapter, SIMPLE box scene, adaptive EKI over shared friction plus per-toss initial state. |
| `scripts/calibration.py`, `scripts/tracking.py` | Shared helpers (camera models, capture times, SAM2/SAM3, CoTracker3, PnP). |
| `configs/*.yaml` | Settings for entries 1, 2 and 4. `configs/environment.json` pins vendored commits (metadata only). |
| `requirements.lock.txt` | Pinned `.venv` packages (Python 3.12). |
| `assets/collection216/calibration.json` | Active calibration: relative pose, conditional face size and height, resting planes. |
| `data/`, `checkpoints/`, `external/`, `.venv/` | Dataset copy, weights, vendored repos, environment. Git-ignored. |
| `results/` | Git-ignored outputs: `all_runs/`, `table_releases/`, `video_sysid/`, `archive/` (read-only provenance). |

## Commands (run from Perception/)

```sh
.venv/bin/python scripts/table_releases.py       # run11 textured face poses (primary 6-D source)
.venv/bin/python scripts/all_runs.py             # silhouette poses for every run in configs/all_runs.yaml
.venv/bin/python scripts/camera_audit.py         # static-camera / stereo audit for run1..run11
.venv/bin/python scripts/video_sysid.py validate # check the fit input; numpy/scipy/yaml only
python scripts/video_sysid.py fit                # EKI fit; run inside the existing SIMPLE container
```

`all_runs.py` takes an optional comma-separated run subset as its first argument, for example run8,run9. `video_sysid.py` takes `validate` or `fit` and an optional config path. Scripts locate the repository from their own position, so they must stay in `scripts/`; YAML files are read from `configs/`. Paths in `configs/video_sysid.yaml` are relative to that file, so when copying into the container keep the `scripts/`, `configs/` and `results/table_releases/run11_all_throws/` structure, or pass a custom config. A 6 GB GPU suffices.

## Outputs

- `results/table_releases/run11_all_throws/observations.npz`: one row per top capture; use only rows with `valid_pose & post_release_candidate` inside the reviewed window. Rejected rows are never interpolated. COM assumes uniform density; quaternions are xyzw.
- `results/all_runs/<run>/observations.npz`: packed masks, primitive-centre positions, orientations modulo the primitive symmetry, per-frame status. Not a friction-fit input.
- `all_runs.py` cache keys do not depend on file layout; the existing v3 caches stay valid.

## Current state and limitations (2026-11-08)

- run11 textured pipeline: 114 accepted poses (primary); the generic silhouette path gives 59 for run11 (secondary).
- All-runs batch finished for all eleven runs; run2 and run4 have zero accepted silhouette poses (every frame failed the IoU gate). Kept as evidence, cause not diagnosed.
- Calibration and scale are provisional: the baseline is the recorded metadata value; face size and height are image fits conditional on it. Camera stability is not metric validation.
- Friction fit uses accepted masks only, a uniform-density COM although the box holds coffee beans, an assumed 0.25 kg mass, and assumed 5 mm / 0.05 rad residual weights. The fitted mu = 0.352 is exploratory: budget-limited, no ground truth, RMSEs are fit residuals, not accuracy.
- Release windows are visual annotations, not contact labels.
