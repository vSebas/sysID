# Cube system identification

From the project root, `just run` opens the container with MeshCat. Inside it:

```sh
cd /workspace/SysID/scripts
python cube_sysid.py
```

`config.yaml` controls the simulator, tosses, physical properties, observations, optimizer and visualization. The default is native SIMPLE with four-worker full-horizon differential evolution (DE), estimating friction and each toss's initial pose and velocities. CEM remains available as a control; the shared worker count is still configured under `estimation.cem.workers`. For one toss this is 13 unknowns; for N tosses it is 1 + 12N, with shared friction and known mass. Set `estimation.cem.workers: 1` for serial CEM.

The first noisy pose supplies the position/orientation guess. Differences across the first three noisy poses supply velocity guesses, with known gravity correcting the linear difference. A state-only CEM warm-up then uses the confidently airborne observations and short SIMPLE rollouts. Finally, the selected population optimizer fits all states and friction against the complete noisy trajectories using the existing noise-normalized position/relative-orientation residual. No saved true initial state enters this initialization or objective. Search scales propagate the assumed measurement noise; they are not uncertainty intervals.

`initial_state_warmup: 1000` is a separate short-flight budget per toss; `max_evaluations: 2000` is the final joint-fit budget. `release_state_frames: 3` controls the direct starting guess; the warm-up window is selected automatically from observed clearance above the floor. `release_state_radius: 3` bounds each correlated search coordinate, rather than independently bounding each physical state component.

New joint outputs use `results/cube_rgbd_native_observed/<tosses>/toss/friction_<value>/<optimizer>/joint_state`. Saved summaries include fitted release states, warm-up diagnostics and evaluation counts. Plots and estimated playback use those fitted states. Historical exact-state and RK4 results remain unchanged. For the earlier friction-only workflow, set `fit_initial_state: false`; the existing `release_state_frames` setting then enables the previous pose-derived initializer. Remove that setting as well to use configured initial states. Joint fitting supports SIMPLE tosses with `cem`, `cem_dfols`, `cem_least_squares`, `cma_es`, `differential_evolution`, `bads`, `mads` or `eki`; MuJoCo requires `fit_initial_state: false` and `cem.workers: 1`.

## Main code

| File | Purpose |
|---|---|
| `cube_sysid.py` | Generate observations, fit parameters, save predictions/plots, and launch visualization. |
| `config.yaml` | Main workflow settings. |
| `task.py` | Trial definitions, initial states, pose sampling and orientation error. |
| `optimizers.py` | Optimizers sharing the same residual objective and candidate budget. |
| `optimizer_extensions.py` | PyBADS, PyNomad and projected deterministic EKI adapters. |
| `parallel_cem.py` | Persistent candidate-worker pool for SIMPLE CEM. |
| `utils.py` | Configuration, output paths, plotting and playback. |
| `release_state.py` | Observation-only initial guesses, search scales and per-toss state corrections. |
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

The earlier fixed-initialization workflow supports `estimation.release_state_frames: auto` (or an integer frame count). The current joint-fit default uses three frames for its direct guess and then refits all state components. `auto` selects an initial airborne prefix from the noisy observed cube clearance, with the existing noise-based safety margin. It estimates release pose and velocities once, then uses that same estimated state for every friction candidate, including parallel workers. Remove the setting to request the exact-state synthetic baseline. The observation-derived branch never falls back silently to saved ground-truth states if the airborne window is insufficient.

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

## Joint local-refinement comparison

`optimizer: cem_dfols` or `cem_least_squares` keeps the same joint residual and state bounds. CEM uses the first part of `max_evaluations`; `refinement.max_evaluations` reserves the final part for local refinement. Warm-up remains state-only CEM. DFO-LS builds a local residual model without derivatives; TRF estimates its Jacobian with absolute finite differences in the normalized parameter box. All probes count toward the budget. Refinement retains the best evaluated candidate, including the CEM incumbent. Candidate workers accelerate CEM; local calls are serial, so compare elapsed time as well as evaluation counts.

DFO-LS is included in the Dockerfile's Python layer for the next user build. In an existing container, install it without rebuilding SIMPLE:

```sh
python -m pip install --only-binary=:all: DFO-LS==1.6.5
python -u experiments/joint_refinement.py
```

The neighboring YAML scopes the screen to three motions, two observation-noise draws, true friction 0.5 and three methods (18 fits). It reuses compatible native datasets, preserves old results, checkpoints completed fits, and writes a comparison plot/CSV. This is a small comparison, not a tuned ranking or an uncertainty study.

The joint comparison also saves `convergence.png` and `validation.png`. Post-fit diagnostics verify that true release states are feasible, compare state/velocity errors, and check that the hybrids share the baseline's CEM prefix. Withheld sliding and spinning tosses use exact configured initial states **only for validation**, isolating fitted-physics transfer. These tests do not establish online prediction from noisy states. Validation settings are separate from the fit protocol, so changing them reruns diagnostics, not fitting.

## Global alternatives and failure diagnosis

```sh
python -u experiments/joint_global.py
```

This reads `experiments/joint_global.yaml`, reuses the previous 18 fits and six datasets, and adds CMA-ES/DE with the same 13 unknowns and 1,000 + 2,000 evaluation caps. Both use the existing four-worker pool. CMA-ES uses pycma's ask/tell interface; DE uses SciPy with deferred generations and polishing disabled. Initial state search spread is local to the same noisy-state warm-up, while friction is explored broadly. These are fixed pilot configurations, not tuned best implementations.

The runner diagnoses warm-up fit and saved CEM spread, compares the five methods, then repeats TRF and the additional global method with the lowest mean normalized screen cost on the three difficult datasets. Additional search seeds are 1 and 2; `initial_state_seed: 0` keeps state warm-up fixed independently. Search spread is not an uncertainty estimate. Post-fit paths toward synthetic truth are diagnostic only.

Outputs are under `results/joint_global_native`: `1 - DIAGNOSIS`, `2 - FITS`, and `3 - SEED REPEATS`, plus aggregate plots/CSV. Baseline files remain at their original paths. Completed fits resume. No additional packages or simulator compilation are required for CMA-ES/DE.

The global runner also writes `4 - RESTART CONTROL`: a budget-matched comparison assembled from saved DE prefixes (two 1,000-evaluation starts versus one 2,000-evaluation run). Prefix equivalence is checked separately; it is not a fresh runtime benchmark. The control did not resolve the difficult case. The completed studies favor DE as the next global reference, with staged trajectory horizons selected as the next formulation experiment. Horizon continuation and its new-noise holdout are complete in `5 - STAGED HORIZONS`, `6 - STAGED REPEATABILITY` and `7 - OBSERVATION HOLDOUT`. Staging was not consistently better. Main YAML now selects full-horizon DE with the tested warm-start settings; frozen historical experiment protocols remain unchanged.

## Friction profile diagnostic

```sh
python -u experiments/friction_profile.py
```

The neighboring YAML selects existing easy/difficult datasets, a fixed friction grid, two search seeds and a hard per-run candidate budget. At every friction value DE refits all twelve initial-state coordinates. Starting states come from saved observation-based fits, never synthetic true states. Opposite continuation directions and all compatible saved state starts reduce dependence on one nuisance-state basin. Curves remain approximate profiles, not posterior densities or validated confidence intervals. Search-seed disagreement is numerical variability. Saved worker trajectories reproduce the fitted objective. Outputs resume under `results/joint_global_native/8 - FRICTION PROFILE`; no old observations or fits are overwritten.

`python -u experiments/profile_restart.py` runs the bounded follow-up after the selected profiles finish. It compares extra full-horizon DE from the old incumbent, the best profile-derived candidate and the best compatible saved staged candidate on the difficult dataset. Two search seeds each receive the same 2,000 additional joint-candidate cap. Existing starting costs are replayed and coordinate compatibility checked. Profile construction is additional computation, so this is a warm-start diagnostic, not an equal-total-budget optimizer ranking. Results resume in `9 - PROFILE WARM START`.

## Expanded tuned joint comparison

```sh
python -u experiments/tuned_comparison.py
```

The neighboring YAML defines a bounded settings search for CEM, CEM + DFO-LS, CEM + TRF, CMA-ES, DE, BADS, MADS/NOMAD and EKI. It reuses one identical 1,000-candidate state-only warm-up per dataset, then caps every joint search at 2,000 candidates including local/ensemble probes and restarts. Baseline fits are reused only when their initializer and objective replay checks match. Main defaults remain separate from the experiment.

BADS uses the official PyBADS package; MADS uses PyNomadBBO. EKI is a small deterministic, bound-projected implementation whose ensemble-space algebra is checked against the observation-space update. It minimizes the same whitened residual, with no added prior penalty; rejects invalid release updates by retaining previous valid members; and also evaluates each ensemble mean. The returned point is the best evaluated candidate. This is an optimizer, not posterior inference, and ensemble spread is not a confidence interval.

Each tuning/validation batch uses four independent one-candidate-worker fits, with one numerical-library thread each. During final validation, two independent batches overlap (eight fits total on this 20-logical-CPU laptop); `concurrency.json` records that allocation. Per-fit wall times under study load are observational. The separate timing stage runs sequential fits with four candidate workers after validation batches finish. BADS/NOMAD still request scalar evaluations; allocating a pool does not make those steps four-way parallel.

Outputs under `results/joint_tuned_native` are numbered: `0 - SHARED INITIALIZATION`, method checks/SIMPLE smokes, settings tuning, development repeats, locked validation, finalist new-noise checks, new-motion checks and finalist timing. Settings are chosen using observed-data cost on development cases; synthetic friction/state errors are read only after each fit. Both validation noise draws 4/5 cover all eight locked methods and two search seeds. Draw 5 is split between the finalist stage and `8 - SECOND NOISE CONTROLS`; combine those for the all-method comparison. Oblique drop is excluded from tuning: the two development-selected finalists are tested first, followed by an explicitly post-hoc DE control after one finalist fails. Settings are not retuned. The separate four-worker timing check includes those finalists plus CEM/DE controls.

New package pins are recorded in the Dockerfile's final Python layer; no compiled layer was changed. In an existing image before rebuilding, install the wheels inside the active SIMPLE environment with `python -m pip install --only-binary=:all: DFO-LS==1.6.5 pybads==1.5.1 PyNomadBBO==4.6.0`.

The ordinary joint-fit workflow also keeps the state-only initializer at CEM population 128, elite fraction 0.25 and normalized state spread 0.15. These do not inherit tuned full-trajectory CEM settings. `initial_state_seed: 0` keeps that warm-up independent of the later optimizer seed, matching the comparison.

After the numerical stages finish, `python experiments/tuned_report.py` audits saved bounds, budgets, shared starts and pose costs without rerunning physics. It writes `SUMMARY/`, `all_fits.csv`, `verification.json` and `9 - FIT DIAGNOSTICS`. Search-seed repeats on one noisy dataset are not additional independent observation draws. NOMAD can repeat an identical search path on some datasets; the report counts unique paths explicitly.

The completed two-noise comparison does not establish one uniformly reliable winner. CEM+TRF and CEM+DFO-LS have the lowest mean pose costs; DE has slightly lower mean friction error; NOMAD is strong on the first draw but fails on the second low-glide dataset and one oblique-drop seed. Exact settings and per-fit failures are retained in `results/joint_tuned_native/SUMMARY`. Main `config.yaml` is separate and is not automatically replaced by the study winner.


## Joint follow-up: adaptive EKI, diagnosis, and independent multi-toss data

Run `python -u experiments/joint_followup.py`, then `python experiments/joint_followup_report.py` from this directory. The neighboring YAML freezes recipes and dataset seeds; completed fits resume. Outputs are in `results/joint_followup_native`, leaving previous studies intact.

The EKI adapter accepts `eki.adaptive: true` for the Iglesias-Yang data-misfit controller with continued deterministic optimization. It keeps the same pose residual, bounds and ensemble update; no parameter-prior penalty or posterior interpretation is added. Fixed-step EKI remains unchanged. The comparison reuses the old six datasets for an exploratory controller pilot, then tests fresh independent noise streams per toss. Two-/three-toss fits estimate 25/37 unknowns with one shared coefficient. The hybrid population grows only as prescribed to retain enough elites; candidate caps and local settings are fixed.

The adaptive pilot justified adding EKI to the new-data method set before those data were generated. The original protocol remains in `1 - FROZEN SETTINGS/protocol_before_adaptive_selection.yaml`; `adaptive_extension.json` records the addition. The current run can overlap two four-worker CEM+TRF/DE fits with one four-worker adaptive-EKI fit. The targeted profile correction uses one further CPU briefly; timing under that load is not a controlled speed comparison.

Approximate DE profiles are retained even where incomplete. `conditional_state_check()` revisits the slow-flip fixed-friction point with estimated adaptive/profile starts and extra diagnostic budget; it never supplies the true state and is not a benchmark initializer. The report audits every saved objective/budget/start, compares controller/profile outcomes, and predicts a withheld oblique drop. Its release state uses only airborne observations; predictive scores exclude those observations. True-friction predictions use that same estimated state as a reference, not a lower bound on prediction error. Posterior coverage and online/MHE operation remain separate future work.
