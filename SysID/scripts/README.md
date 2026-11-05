# Cube system identification

From the project root, `just run` opens the container with MeshCat. Inside it:

```sh
cd /workspace/SysID/scripts
python cube_sysid.py
```

`config.yaml` controls the simulator, tosses, physical properties, observations, optimizer and visualization. It currently selects native SIMPLE integration and CEM with four candidate workers. Main fitting now initializes from noisy airborne poses (`estimation.release_state_frames: auto`). New outputs use `results/cube_rgbd_native_observed` or `results/cube_mujoco_rgbd_observed`; historical exact-state and RK4 results remain unchanged. `estimation.cem.workers: 1`, or omitting that setting, uses serial CEM. Parallel fitting currently supports SIMPLE friction-only cases.

## Main code

| File | Purpose |
|---|---|
| `cube_sysid.py` | Generate observations, fit parameters, save predictions/plots, and launch visualization. |
| `config.yaml` | Main workflow settings. |
| `task.py` | Trial definitions, initial states, pose sampling and orientation error. |
| `optimizers.py` | Optimizers sharing the same residual objective. |
| `parallel_cem.py` | Persistent candidate-worker pool for SIMPLE CEM. |
| `utils.py` | Configuration, output paths, plotting and playback. |
| `release_state.py` | Pose-derived initialization; automatic airborne-window selection is the main default. |
| `models/` | SIMPLE/MuJoCo wrappers and the numerical free-motion integrator. |

## Current experiments

Run these from `SysID/scripts`; each configurable runner reads its neighboring YAML.

| Runner under `experiments/` | Purpose |
|---|---|
| `audit_simulators.py` | Readback, noise, metric and simulator checks. |
| `initial_state_diversity.py` | Friction recovery across supplied release conditions. |
| `release_initialization.py` | Paired exact-versus-observation-derived release-state fits on existing data. |
| `release_refinement.py` | Observation-based sensitivity and bounded velocity/friction refinement with parallel CEM. |
| `view_release_conditions.py` | Replay the eight saved release conditions in MeshCat. |
| `multi_toss_diversity.py` | Shared friction from pooled tosses and withheld-motion prediction. |
| `sequential_friction.py` | Updates after completed tosses, with warm/cold controls. |
| `cem_bootstrap.py` | CEM bootstrap uncertainty, including the current three-toss comparison. |
| `bootstrap_coverage.py` | Independent-dataset coverage of the reported one-/three-toss intervals, with parallel dataset workers. |
| `benchmark_parallel_cem.py` | Serial versus parallel candidate-evaluation timing. |
| `cross_simulator.py` | Fit predictor physics to explicitly selected SIMPLE observations. |
| `native_cross_simulator.py` | Matched native/RK4 source comparison and analytic flight diagnostics. |

The eight benchmark conditions are defined in `experiments/initial_state_diversity.yaml` under `cases`. All eight conditions are selectable through `trials.tosses` in the main `config.yaml`. Presets resolve through `TOSS_STATES` in `task.py`; the original experiment YAML also preserves the custom state values used in the completed benchmark. Each saved dataset has its fully resolved `config.yaml`. Main `config.yaml` selects the ordinary run, rather than the fixed benchmark protocol.

To view all eight completed trajectories:

```sh
python experiments/view_release_conditions.py
```

Open http://localhost:7000/static/. Ctrl+C advances to the next motion. The viewer loads saved clean trajectories (currently RK4), regardless of the main integration setting, and prints each dataset configuration path. It does not generate data or fit parameters.

Example:

```sh
python -u experiments/benchmark_parallel_cem.py
```

`experiments/common.py` contains shared experiment I/O, ranking and contact/prediction diagnostics. The runners use it instead of depending on the old plotting runner.

## Historical work

`experiments/archive/` holds the earlier optimizer sweep, old multi-toss/posterior protocol, release-state/joint-state pilots, and baseline/refinement studies. The emcee implementation is `experiments/archive/bayesian.py`; CEM bootstrap uncertainty is the current active uncertainty experiment. See the archive README for alternatives and entry points.

Saved datasets and results remain in their existing locations. Source/data identity guards remain active: historical experiments can require their matching code version or a fresh output folder. Cleanup does not rewrite manifests to make changed code appear identical, and does not rerun or delete results.

## Confidence-interval validation (stopped; optional future study)

```sh
python -u experiments/bootstrap_coverage.py
```

The user stopped this study; partial checkpoints remain and coverage is unvalidated. It is not a required next step.

`experiments/bootstrap_coverage.yaml` currently specifies eight independent noisy datasets for each of the one-/three-toss protocols (a deadline-limited pilot), with 30 inner bootstrap refits per dataset and 12 independent workers. The runner loads saved fit configurations, so this validates the reported RK4 intervals even when the main workflow selects native SIMPLE. There are no nested worker pools. Pure prediction caches persist within each worker; CEM settings and the objective are unchanged.

Each outer dataset is generated at the known friction 0.5. Its inner bootstrap generates new observations at that dataset's own fitted coefficient. Independent seed streams separate outer noise from inner noise. Noisy frames are not resampled. Every optimizer result is retained, including search failures; known-generating-parameter cost gaps are reported.

Results are saved under `results/toss_0.5_rk4/17 - BOOTSTRAP COVERAGE`. Each dataset checkpoints its point fit, bootstrap refits and interval; rerunning resumes. `summary.json` reports empirical coverage, exact binomial uncertainty on coverage, average interval width and search diagnostics. `coverage.png` shows intervals and misses. The 30-refit procedure itself is being validated; its finite-bootstrap variability is included. These results remain conditional on supplied states and the specified independent pose-noise model.

## Initialization from observations

The main fit defaults to `estimation.release_state_frames: auto` (an integer frame count is also supported). `auto` selects an initial airborne prefix from the noisy observed cube clearance, with the existing noise-based safety margin. It estimates release pose and velocities once, then uses that same estimated state for every friction candidate, including parallel workers. Remove the setting to request the exact-state synthetic baseline. The observation-derived branch never falls back silently to saved ground-truth states if the airborne window is insufficient.

The initializer assumes a known release timestamp, floor/geometry/gravity, ballistic translation and constant world spin for a uniform cube. It does not handle contact in the initialization window, spin aliasing or arbitrary inertia. Native high-spin integration error can violate its assumed free-flight model. Initialization is a plug-in estimate; its uncertainty is not marginalized.

```sh
python -u experiments/release_initialization.py
```

This small comparison reuses the slow-flip, tilted-3D and low-glide datasets at noise IDs 10/11. It replays saved exact-state fit costs, performs only six new observation-initialized fits, and preserves their original RK4 settings and 300-candidate CEM budget. Four candidate workers accelerate each fit. Ground-truth states are used only for baseline evaluation and post-fit initialization-error reporting, not as inputs to the observed initializer. Changing saved oracle pose/velocity fields was checked to leave its output unchanged.

Results: `results/toss_0.5_rk4/18 - OBSERVED RELEASE INITIALIZATION`, including `results.csv`, `summary.json`, `comparison.png` and standard per-fit pose/velocity/contact-force plots. This study leaves the main native-SIMPLE default unchanged.

## Limited release refinement

```sh
python -u experiments/release_refinement.py
```

The six stage-18 datasets remain fixed. First, each release-state coordinate is perturbed by plus/minus one marginal standard error from the local airborne-pose fit. The RMS change in noise-normalized predicted pose residuals is aggregated by state group; group medians across the six datasets select two groups without using true initial states. This finite-perturbation sensitivity is not a calibrated information matrix or proof of identifiability.

Angular and linear velocity were selected. Refine these six components plus friction with four candidate workers and at most 600 CEM candidates per case, warm-starting at the completed observation-initialized friction estimate and zero correction. The selected covariance block supplies correlated scales; correction coordinates are bounded to [-3, 3]. These are local search bounds, not a calibrated confidence region. Initial position and orientation remain fixed at their noisy-pose estimates. Every observed pose enters the original weighted least-squares objective once; the initialization fit is not added again as an independent prior.

The archive helper `experiments/archive/joint_model.py` supplies the unchanged state correction and airborne covariance functions. The active runner only refines selected groups, rather than all 12 state components. Pure-friction caches are not reused across changed states. This is an experimental runner, not enabled in the ordinary main workflow.

Results: `results/toss_0.5_rk4/19 - LIMITED RELEASE REFINEMENT`. Each case saves predictions, cost history, inferred release state and metrics. `sensitivity.json`, `selection.json` and `comparison.png` document the diagnosis and comparison. Lower training pose cost need not imply more accurate friction, and extra refinement compute is not an equal-budget optimizer comparison.
