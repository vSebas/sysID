# Cube physical-parameter identification

Estimate cube mass and cube-floor friction from synthetic position observations and known external forces using SIMPLE or MuJoCo.

## Configuration

Edit **SysID/scripts/config.yaml**. There are no command-line options.

Main controls:

    simulator: mujoco  # simple or mujoco
    action: run        # generate, fit, or run

    visualization:
      display: true    # MeshCat playback in cube_mujoco.py
      zmq_url: tcp://127.0.0.1:6000
      fps: 60.0
      zoom: 3.0

Other sections configure:
- object: side length in metres, mass in kg, sliding friction;
- simulation: physics timestep, duration, vertical gravity;
- trials.train / trials.test: known force_x and its start/end times;
- observations: sample rate, Gaussian noise standard deviation in centimetres per coordinate (noise_cm), random seed;
- estimation: initial guesses, bounds, grid and finite-difference settings;
- solvers: each simulator's numerical/contact settings;
- output: demo file and each simulator's dataset directory.

Output paths are relative to **SysID/**, regardless of the current working directory. Absolute paths also work.

## Run inside the container

MuJoCo cube demo:

    cd /workspace/SysID/scripts
    python -m models.cube_mujoco

The demo always uses MuJoCo. It saves the trajectory and replays it if visualization.display is true. Use the MeshCat server started by just run and open http://localhost:7000/static/. Ctrl+C stops playback.

Parameter identification:

    python /workspace/SysID/scripts/cube_sysid.py

The simulator and action come from YAML:
- generate: create observations and ground truth;
- fit: estimate parameters from an existing dataset;
- run: generate, then fit and validate.

Use a fresh output directory to generate another dataset. Generation refuses to overwrite existing observations. Set action: fit to reuse a dataset. Fitting reads recorded trial settings and timestamps, so changing generation settings does not alter existing observations. Keep solver settings consistent when reproducing a fit.

The configured mass/friction values are generation truth or demo inputs. The optimizer uses separate initial guesses and search bounds. Observations are synthetic 3D positions, not tracked RGB/video.

## Files and saved settings

- scripts/config.yaml: the single configuration file.
- scripts/cube_config.py: YAML loading and output-path resolution.
- scripts/cube_trial.py: shared trial and position observation model.
- scripts/models/cube_simple.py: SIMPLE rollouts.
- scripts/models/cube_mujoco.py: MuJoCo rollouts and optional MeshCat playback.
- scripts/cube_sysid.py: generation, estimation and validation.
- scripts/cube_sim.py: the existing annotated, standalone manual SIMPLE demo.

Each dataset saves config.yaml, and fitting saves fit_config.yaml. The MuJoCo demo stores config_json in its trajectory NPZ. Old datasets using force_on/force_off and the earlier backend label remain readable. Unlabeled historical datasets are treated as SIMPLE.

PyYAML is installed and included in the Dockerfile for future builds. The Dockerfile includes MuJoCo 3.16.0. Run just build yourself to update the image; a manual installation in an older running container lasts only for that container. Headless fitting needs no MeshCat server.

## Visualize either simulator

Set simulator to simple or mujoco in scripts/config.yaml. Under visualization choose trial: train or test, and parameters: truth, initial, or estimated.

Inside the container, from the same working directory used for generation/fitting:

    python /workspace/SysID/scripts/cube_viewer.py

Open http://localhost:7000/static/ with the MeshCat server started by just run. Ctrl+C stops playback. This browser viewer works with either physics engine; it does not require a native MuJoCo window. Simulator state conventions are converted by the shared renderer.

- truth: replay a saved ground-truth trajectory when available; otherwise simulate the configured object once.
- initial: simulate the selected trial using the configured initial parameter guesses.
- estimated: simulate using estimates from summary.json; run fitting first.

The viewer uses the recorded trial setup if observations exist. It displays clean simulated motion, not noisy position observations. It does not change the dataset or fitted result.

Set visualization.display: true to start this viewer automatically after cube_sysid.py finishes. Run cube_viewer.py directly to view without generating or fitting again. In both cases, trajectories replay until Ctrl+C.

## Code flow

Both simulator modules expose make_simulator(parameters=None, trial=None, config=None) and rollout(trial, parameters=None, config=None). A normal rollout uses the YAML mass/friction. Fitting passes an internal [mass, friction] candidate; these are not command-line options.

cube_sysid.py has a direct flow:
1. main loads YAML and selects models.cube_simple or models.cube_mujoco.
2. generate creates training and test observations.
3. fit defines predict and residual, searches the grid, refines the parameters, then validates.
4. plot_results draws the saved comparisons separately from estimation.

## Units

Set observations.noise_cm in centimetres: 1.0 means a 1 cm standard deviation per coordinate. Generation converts it to metres for simulation and stores sigma_position in metres. Dataset metadata records both cm and m noise values.

New terminal output, summary RMSE fields, the saved loss grid, and its plot colorbar use centimetres (keys end in _cm). Simulated/saved positions and trajectory plot axes remain in metres. Existing datasets and historical results below are not converted or regenerated.

## Experiment

Training trial:
- Physics timestep: 1 ms.
- Duration: 1.5 s; observations include 46 samples at 30 Hz.
- Initial state: cube upright, at rest on the floor.
- Input: +5 N along world x from 0.10 to 0.45 s, then release.
- Independent Gaussian position noise per coordinate, generated once per dataset.

Test trial:
- Same physical properties and initial state.
- Input: +4 N from 0.10 to 0.55 s.
- No test observations participate in fitting.

A fresh simulator is constructed for each candidate:
- SIMPLE: friction cones are set after contact allocation. World-frame forces are converted to the free-flyer's local generalized force coordinates at each step.
- MuJoCo: the MJCF model is compiled with candidate mass and friction, consistently recomputing uniform-box inertia. Both surfaces use the same sliding coefficient, condim=3, and no torsional/rolling friction. Forces are applied at the COM in world coordinates using xfrc_applied and cleared every step.

MuJoCo uses Newton with elliptic cones, a 1 ms timestep, solref="0.02 1", and solimp="0.9 0.95 0.001 0.5 2". These contact settings are fixed while fitting. MuJoCo and SIMPLE use different contact formulations, so equal physical parameters do not imply identical trajectories.

The first three columns of trajectory["q"] are world positions in both backends. Remaining state columns retain native conventions: SIMPLE quaternion xyzw, MuJoCo quaternion wxyz. Velocity conventions also differ; do not directly compare complete q/v arrays without conversion. The current shared trial starts at rest, and the estimator only compares positions.

## Estimator

1. Explore a coarse bounded mass/friction grid. This reveals plateaus and supplies a useful starting point even when a candidate never starts sliding.
2. Refine with bounded SciPy least_squares, using central finite differences.
3. Compare simulated positions with observations at the exact measurement times, using linear interpolation between physics samples.
4. Validate the chosen parameters on the test force sequence.

The residual uses positions directly; it does not differentiate noisy measurements. Positive mass and nonnegative friction are enforced by the default search bounds. Bounds, grid size, initial guesses, and finite-difference perturbation are set under estimation in scripts/config.yaml.

The default relative finite-difference step is 0.005. Check sensitivity to that choice before drawing broader conclusions about contact-rich optimization.

## Outputs

- train_observations.npz, test_observations.npz: measurements and known trial configuration.
- dataset.json: assumptions, schedules, observation rate, and noise seed.
- truth.npz: true parameters and clean sampled positions, used only after fitting for scoring.
- train_truth_trajectory.npz, test_truth_trajectory.npz: full physics trajectories.
- summary.json: estimates, errors, fitting time, optimizer status, and rollout counts.
- fit_predictions.npz: initial/fitted predictions and sampled loss surface.
- comparison.png: training prediction, test prediction, and coarse loss surface.

Position RMSE is the RMS Euclidean 3D position error. Noise level is the standard deviation of each individual coordinate; the two quantities are different.

Fitting time includes coarse exploration and numerical refinement, excluding dataset generation, test rollouts, and plotting. The actual rollout counter includes numerical-Jacobian evaluations; SciPy's nfev alone is not the total simulation cost. Repeated identical candidates are cached.

## Initial verification, October 18, 2026

Using a 5x5 grid, true mass 1 kg and friction 0.25:
- Noiseless observations: recovered approximately 1.000000 kg and 0.250000.
- 1 mm noise per coordinate, seed 7: estimated mass 1.005079 kg and friction 0.248185.
- Noisy-case test error against the clean trajectory: 0.155 mm, compared with 745.463 mm for the deliberately incorrect initial model.
- Noisy-case fitting: approximately 4.29 s and 83 training rollouts on the current machine.

These are single synthetic runs, not a statistical accuracy or generalization claim. Existing results are in results/noiseless and results/noisy_1mm.

## MuJoCo verification, October 19, 2026

MuJoCo 3.16.0, true mass 1 kg and sliding friction 0.25, 5x5 search grid:
- Noiseless: estimated mass 0.999851 kg and friction 0.250063; test clean position RMSE 0.0196 mm.
- 1 mm noise per coordinate, seed 7: estimated mass 1.005237 kg and friction 0.248131; test clean position RMSE 0.1895 mm.
- Noisy run: 148 actual training rollouts, approximately 4.76 s including the grid and refinement. These two verification runs were executed concurrently; timings are not a controlled speed comparison with SIMPLE.

Verified repeatable rollouts, mass/inertia, contact friction, pulse duration, finite state, and a short existing SIMPLE rollout after extracting the shared trial helpers. These are individual synthetic checks, not a statistical benchmark. Results are in results/mujoco_noiseless and results/mujoco_noisy_1mm.

## Next extensions

- Repeat across noise seeds and levels, parameter values, and initial guesses.
- Separate mass-only and friction-only excitation checks.
- Test timestep and solver-tolerance sensitivity.
- Replace proxy 3D positions with a camera/observation model and then tracked video measurements.
- Add rotation and known torques before estimating independent centre-of-mass or inertia parameters.
