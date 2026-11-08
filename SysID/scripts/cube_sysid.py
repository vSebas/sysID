import importlib
import copy
import json
import time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

from optimizers import optimize

from utils import load_config, dataset_output_path, fit_output_path, save_config, plot_results, plot_friction, view, integration_method, check_integration
from task import Trial, observe_poses, orientation_error, trials_from_config

def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        label = "simulator" if "simulator" in data.files else "backend"
        return {
            "trial": Trial.from_dict(json.loads(data["trial_json"].item())),
            "times": data["times"].copy(),
            "positions": data["positions"].copy(),
            "orientations": data["orientations"].copy(),  # xyzw in both backends
            "sigma": float(data["sigma_position"]),
            "sigma_orientation": float(data["sigma_orientation"]),  # radians
            "simulator": str(data[label].item()) if label in data.files else "simple",
        }

def generate(config, simulate, version, output=None):
    output = dataset_output_path(config) if output is None else Path(output)
    manifest = output / "dataset.json"
    if manifest.exists():
        check_integration(config, json.loads(manifest.read_text()))
    output.mkdir(parents=True, exist_ok=True)
    observations = config["observations"]
    rng = np.random.default_rng(observations["seed"])
    sigma = observations["noise_cm"] / 100  # cm -> m; physics uses SI units
    sigma_orientation = np.deg2rad(observations["noise_deg"])
    clean, names = {}, []

    for index, trial in enumerate(trials_from_config(config)):
        name = "train" if index == 0 else f"train_{index + 1}"
        names.append(name)
        trajectory = simulate(trial)
        times = np.arange(int(np.floor(trial.duration * observations["hz"])) + 1) / observations["hz"]
        poses = observe_poses(trajectory, times, config["simulator"])
        positions = poses[:, :3] + rng.normal(0, sigma, poses[:, :3].shape)
        # Add small local rotations, preserving unit quaternions.
        rotation_noise = Rotation.from_rotvec(rng.normal(0, sigma_orientation, (len(times), 3)))
        orientations = (Rotation.from_quat(poses[:, 3:]) * rotation_noise).as_quat()
        np.savez(
            output / f"{name}_observations.npz",
            times=times, positions=positions, orientations=orientations,
            sigma_position=sigma, sigma_orientation=sigma_orientation,
            trial_json=json.dumps(trial.to_dict()), simulator=config["simulator"],
        )
        np.savez(output / f"{name}_truth_trajectory.npz", **trajectory)
        clean[name] = poses

    np.savez(output / "truth.npz", mass=config["object"]["mass"],
             friction=config["object"]["friction"], **clean)
    metadata = {
        "simulator": config["simulator"],
        "simulator_version": version,
        "integration": integration_method(config),
        "trials": names,
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2))
    save_config(output / "config.yaml", config)
    print(f"Generated {len(names)} training trial(s) in {output}")

def position_rmse_cm(predicted, target):
    return float(100 * np.sqrt(np.mean(np.sum((predicted - target) ** 2, axis=1))))

def orientation_rmse_deg(predicted, target):
    errors = orientation_error(predicted, target)
    return float(np.rad2deg(np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))))

def errors(initial, estimated, target):
    return {
        "initial": position_rmse_cm(initial, target),
        "estimated": position_rmse_cm(estimated, target),
    }

def parameter_values(parameters):
    return {"mass_kg": float(parameters[0]), "friction": float(parameters[1])}

def expand(values, initial, active):
    parameters = initial.copy()
    parameters[active] = values
    return parameters

def predict(parameters, train, cache, simulate):
    key = tuple(float(value) for value in parameters)
    if key not in cache:
        trajectory = simulate(train["trial"], parameters)
        cache[key] = observe_poses(trajectory, train["times"], train["simulator"])
    return cache[key]

def residual(parameters, train, cache, simulate):
    """
    Compute the residuals between predicted and observed positions and orientations.
    The optimizer will minimize the sum of squares of these residuals.
    """
    prediction = predict(parameters, train, cache, simulate)
    return np.column_stack((
        (prediction[:, :3] - train["positions"]) / train["sigma"],
        orientation_error(prediction[:, 3:], train["orientations"]) / train["sigma_orientation"],
    )).ravel()

def fit(config, simulate, version, dataset=None, plots=True, result_output=None):
    output = dataset_output_path(config) if dataset is None else Path(dataset)
    dataset_path = output / "dataset.json"
    metadata = json.loads(dataset_path.read_text()) if dataset_path.exists() else {}
    if (config["simulator"] == "simple" and "simulator_version" in metadata
            and metadata["simulator_version"] != version):
        raise ValueError("Saved SIMPLE observations use different dynamics/integration. Use matching data or generate a new dataset.")
    check_integration(config, metadata)
    # The saved manifest determines which trials belong to this dataset.
    names = metadata.get("trials", ["train"])
    trains = [load_data(output / f"{name}_observations.npz") for name in names]
    if any(train["simulator"] != config["simulator"] for train in trains):
        raise ValueError("Saved observations use a different simulator.")
    options = copy.deepcopy(config["estimation"])
    joint = options.get("fit_initial_state", False)
    if not isinstance(joint, bool):
        raise ValueError("fit_initial_state must be true or false")
    if joint and (config["simulator"] != "simple" or options.get("optimizer") not in ("cem", "cem_dfols", "cem_least_squares", "cma_es", "differential_evolution", "bads", "mads", "eki")
                  or any(t["trial"].motion != "toss" for t in trains)):
        raise ValueError("Joint initial-state fitting currently requires SIMPLE, a supported optimizer and toss observations")
    release_states = {}
    release_models = []
    initialization_started = time.perf_counter()
    if joint or options.get("release_state_frames") is not None:
        from release_state import airborne_frames, estimate_release, direct_release_model
        for name, train in zip(names, trains):
            if train["trial"].motion != "toss":
                raise ValueError("Release-state estimation requires toss observations.")
            frames = options.get("release_state_frames", 3)
            if joint:
                model = direct_release_model(train, frames)
                release_models.append(model)
                state, diagnostics = model["state"], model["diagnostics"]
            else:
                if frames == "auto":
                    frames = airborne_frames(train)
                state, diagnostics = estimate_release(train["times"], train["positions"],
                    train["orientations"], train["trial"].gravity_z, train["trial"].side,
                    frames=frames)
            train["trial"] = replace(train["trial"], **state)
            train["trial"].initial_state()  # Validate estimated release geometry.
            release_states[name] = dict(state=state, diagnostics=diagnostics)
    initialization_seconds = time.perf_counter() - initialization_started
    fit_mass = any(train["trial"].motion == "push" for train in trains)
    workers = options.get("cem", {}).get("workers", 1) if options.get("optimizer") in ("cem", "cem_dfols", "cem_least_squares", "cma_es", "differential_evolution", "bads", "mads", "eki") else 1
    if type(workers) is not int or workers < 1:
        raise ValueError("estimation.cem.workers must be a positive integer.")
    if workers > 1 and (config["simulator"] != "simple" or fit_mass):
        raise ValueError("Parallel population evaluation supports SIMPLE toss fits; use cem.workers: 1 for other fits.")

    initial = np.array([
        options["initial_mass"] if fit_mass else config["object"]["mass"],
        options["initial_friction"],
    ])

    # Physics backends always take [mass, friction]; optimize only observable parameters.
    active = [0, 1] if fit_mass else [1]
    bounds = np.array([
        options["mass_bounds"] if fit_mass else [initial[0], initial[0]],
        options["friction_bounds"],
    ]).T

    search_initial, search_bounds = initial[active], bounds[:, active]
    if joint:
        from release_state import joint_release_residual, corrected_release, state_from_trial, airborne_frames
        radius = float(options.get("release_state_radius", 3.0))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("release_state_radius must be positive and finite")
        search_initial = np.r_[initial[1], np.zeros(12*len(trains))]
        search_bounds = np.vstack((np.r_[bounds[0,1], np.full(12*len(trains), -radius)],
                                   np.r_[bounds[1,1], np.full(12*len(trains), radius)]))
        cem = options.setdefault("cem", {})
        # A full covariance needs enough elites for all search dimensions.
        minimum_population = int(np.ceil((len(search_initial)+1)/cem.get("elite_fraction", .25)))
        cem["population_size"] = max(cem.get("population_size", 64), minimum_population)
        cem.setdefault("initial_std", .05)
        cem["global_indices"] = [0]  # Search friction across its bounds; initialize states locally.
        if options.get("optimizer") in ("cem", "cem_dfols", "cem_least_squares") and options.get("max_evaluations", 100) < cem["population_size"]:
            raise ValueError("Joint CEM needs max_evaluations >= its population_size")
    # State-aware caches never reuse a trajectory for a different initial state.
    caches = [{} for train in trains]
    requests = 0
    parent_rollouts = 0
    def counted_simulate(trial, parameters, record_forces=False):
        nonlocal parent_rollouts
        parent_rollouts += 1
        return simulate(trial, parameters, record_forces=True) if record_forces else simulate(trial, parameters)

    def objective(values):
        nonlocal requests
        requests += 1
        if joint:
            return joint_release_residual(values, trains, release_models, caches, counted_simulate, initial[0])
        parameters = expand(values, initial, active)
        return np.concatenate([
            residual(parameters, train, cache, counted_simulate)
            for train, cache in zip(trains, caches)
        ])

    started = time.perf_counter()
    initial_predictions = [
        predict(initial, train, cache.setdefault(tuple(np.zeros(12)), {}) if joint else cache, counted_simulate)
        for train, cache in zip(trains, caches)
    ]
    print(f"Using {len(trains)} training trial(s).")
    print(f"Fitting friction + initial states ({len(search_initial)} unknowns)..." if joint else
          "Fitting mass and friction..." if fit_mass else
          f"Fitting friction (mass fixed at {initial[0]:.4f} kg)...", flush=True)

    initialization_evaluations = 0
    initialization_rollouts = 0
    warmup_results = {}
    warmup_budget = options.get("initial_state_warmup", 1000) if joint else 0
    if type(warmup_budget) is not int or warmup_budget < 0:
        raise ValueError("initial_state_warmup must be a nonnegative candidate budget")
    if warmup_budget:
        # State-only CEM against short airborne observations is smoother and cheaper.
        # SIMPLE itself supplies these predictions; no ballistic trajectory is fitted.
        from parallel_cem import CEMEvaluator
        warm_started = time.perf_counter()
        for i, (name, train, model) in enumerate(zip(names, trains, release_models)):
            count = airborne_frames(train)
            times = train["times"][:count]
            duration = float(np.ceil(times[-1]/train["trial"].dt)*train["trial"].dt)
            short = dict(train, times=times, positions=train["positions"][:count],
                orientations=train["orientations"][:count], trial=replace(train["trial"], duration=duration))
            warm_options = copy.deepcopy(options)
            warm_options["optimizer"] = "cem"
            warm_options["seed"] = options.get("initial_state_seed", options.get("seed", 0))
            warm_options["max_evaluations"] = warmup_budget
            # Keep initialization identical when tuning the later joint optimizer.
            warm_options["cem"] = dict(population_size=128, elite_fraction=.25, initial_std=.15)
            if warmup_budget < warm_options["cem"]["population_size"]:
                raise ValueError("initial_state_warmup must be zero or >= population_size")
            with CEMEvaluator(config, [short], workers, initial[1], [model]) as evaluator:
                def state_batch(candidates):
                    return evaluator.batch([np.r_[initial[1], candidate] for candidate in candidates])
                warm = optimize(lambda values: state_batch([values])[0], np.zeros(12),
                    np.array([[-radius]*12, [radius]*12]), warm_options,
                    evaluate_batch=state_batch if workers > 1 else None)
                initialization_rollouts += evaluator.rollouts + evaluator.preparation_rollouts
            search_initial[1+12*i:1+12*(i+1)] = warm.x
            initialization_evaluations += warm.nfev
            warmup_results[name] = warm
            release_states[name]["warmup"] = dict(frames=count, end_s=float(times[-1]),
                parameter_evaluations=int(warm.nfev), objective_cost=float(warm.cost),
                state=state_from_trial(corrected_release(train["trial"], model, warm.x)))
        initialization_seconds += time.perf_counter() - warm_started
        print(f"Initial-state CEM: {initialization_evaluations} short-flight evaluations", flush=True)

    parallel_rollouts = 0
    pool_startup_seconds = 0.0
    if workers > 1:
        from parallel_cem import CEMEvaluator
        print(f"{options['optimizer']}: {workers} candidate workers", flush=True)
        with CEMEvaluator(config, trains, workers, initial[1], release_models=release_models or None) as evaluator:
            def evaluate_batch(candidates):
                nonlocal requests
                requests += len(candidates)
                return evaluator.batch(candidates)
            result = optimize(objective, search_initial, search_bounds, options,
                              evaluate_batch=evaluate_batch)
            parallel_rollouts = evaluator.rollouts + evaluator.preparation_rollouts
            pool_startup_seconds = evaluator.startup_seconds
    else:
        result = optimize(objective, search_initial, search_bounds, options)
    # Least squares returns its accepted endpoint; sampling methods return their best candidate.
    estimated = np.array([initial[0], result.x[0]]) if joint else expand(result.x, initial, active)
    final_caches = caches
    if joint:
        final_caches = []
        for i, (name, train, model, cache) in enumerate(zip(names, trains, release_models, caches)):
            coordinates = result.x[1+12*i:1+12*(i+1)]
            trial = corrected_release(train["trial"], model, coordinates)
            if trial is None:
                raise RuntimeError("Optimizer returned a release state intersecting the floor")
            train["trial"] = trial
            release_states[name].update(initial_state=model["state"], state=state_from_trial(trial),
                                        correction_coordinates=coordinates.tolist())
            final_caches.append(cache.setdefault(tuple(coordinates), {}))
    train_predictions = [
        predict(estimated, train, cache, counted_simulate)
        for train, cache in zip(trains, final_caches)
    ]
    best_trajectories = [counted_simulate(train["trial"], estimated, record_forces=True) for train in trains] if plots else []
    fitting_seconds = time.perf_counter() - started

    truth = None
    if (output / "truth.npz").exists():
        with np.load(output / "truth.npz", allow_pickle=False) as data:
            truth = {name: data[name].copy() for name in data.files}

    summary = {
        "simulator": config["simulator"], "simulator_version": version,
        "integration": integration_method(config),
        "optimizer": result.method, "parameter_evaluations": int(result.nfev),
        "objective_cost": float(result.cost),
        "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
        "estimated": parameter_values(estimated), "initial": parameter_values(initial),
        "fitted_parameters": ["mass_kg", "friction"] if fit_mass else ["friction"],
        "fixed_parameters": {} if fit_mass else {"mass_kg": float(initial[0])},
        "initial_state_source": "saved per-trial configured ground truth (baseline)",
        "observed_position_rmse_cm": {
            "estimated": position_rmse_cm(
                np.concatenate(train_predictions)[:, :3],
                np.concatenate([train["positions"] for train in trains]),
            ),
        },
        "observed_orientation_rmse_deg": {
            "estimated": orientation_rmse_deg(
                np.concatenate(train_predictions)[:, 3:],
                np.concatenate([train["orientations"] for train in trains]),
            ),
        },
        "fitting_seconds": fitting_seconds,
        "actual_training_rollouts": parent_rollouts + parallel_rollouts + initialization_rollouts,
        "residual_requests": requests,
    }

    if workers > 1:
        summary.update(candidate_workers=workers, pool_startup_seconds=pool_startup_seconds)

    if release_states:
        summary.update(initial_state_source="estimated from initial noisy airborne poses",
                       release_states=release_states, initialization_seconds=initialization_seconds)

    if joint:
        summary.update(initial_state_source=f"jointly estimated from noisy poses with {result.method}",
            fitted_parameters=["friction", *state_from_trial(trains[0]["trial"]).keys()],
            search_dimensions=len(search_initial), state_dimensions_per_toss=12,
            release_state_radius=radius, population_size=int(result.population_size) if "population_size" in result else None,
            initialization_population_size=128 if warmup_budget else 0,
            initialization_evaluations=initialization_evaluations,
            initialization_training_rollouts=initialization_rollouts,
            total_parameter_evaluations=initialization_evaluations+int(result.nfev))

    if "refinement" in result:
        summary["refinement"] = result.refinement

    if "optimality" in result:
        summary["optimality"] = float(result.optimality)

    predictions = {
        "optimizer_parameters": result.history_x,
        "optimizer_cost": result.history_cost,
    }
    if joint:
        predictions.update({f"{name}_release_basis": model["basis"] for name, model in zip(names, release_models)})
        for name, warm in warmup_results.items():
            predictions[f"{name}_initialization_parameters"] = warm.history_x
            predictions[f"{name}_initialization_cost"] = warm.history_cost
    for name, train, initial_prediction, train_prediction in zip(
        names, trains, initial_predictions, train_predictions
    ):
        predictions.update({
            f"{name}_times": train["times"], f"{name}_initial": initial_prediction,
            f"{name}_estimated": train_prediction,
        })
    for name, trajectory in zip(names, best_trajectories):
        predictions.update({
            f"{name}_force_times": trajectory["t"][:-1],
            f"{name}_contact_forces_world": trajectory["contact_forces_world"],
        })

    fit_output = fit_output_path(config) if result_output is None else Path(result_output)
    fit_output.mkdir(parents=True, exist_ok=True)
    saved_config = copy.deepcopy(config)
    saved_config["estimation"] = options
    save_config(fit_output / "fit_config.yaml", saved_config)
    (fit_output / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(fit_output / "fit_predictions.npz", **predictions)
    for name, train, trajectory in zip(names, trains, best_trajectories):
        plot_results(fit_output, train, predictions, truth, trajectory, estimated, name)
    if plots:
        plot_friction(fit_output, result, active, truth)
    if fit_mass:
        print(f"Estimated: mass={estimated[0]:.4f} kg, friction={estimated[1]:.4f}")
    else:
        print(f"Estimated: friction={estimated[1]:.4f} | mass fixed={estimated[0]:.4f} kg")
    print(
        f"RMSE: position={summary['observed_position_rmse_cm']['estimated']:.3f} cm"
        f" | orientation={summary['observed_orientation_rmse_deg']['estimated']:.3f} deg"
    )
    print(
        f"Fit ({result.method}): {fitting_seconds:.1f} s | {result.nfev} evaluations | "
        + str(result.message)
    )
    print(f"Results: {fit_output}")
    return summary

def main():
    config = load_config()
    trials_from_config(config)  # Validate named tosses before generating or loading files.
    tosses = config["trials"].get("tosses")
    if config["trials"].get("motion") == "toss" and tosses:
        # Keep each single/joint toss selection in its own dataset folder.
        simulator = config["simulator"]
        config["output"][simulator] = str(Path(config["output"][simulator]) / "+".join(tosses))
    module = importlib.import_module(f"models.cube_{config['simulator']}")

    def simulate(trial, parameters=None, record_forces=False):
        return module.rollout(trial, parameters, config, record_forces=record_forces)

    print(f"{config['simulator'].upper()} | {config['trials'].get('motion', 'push')} | {config['action']}")

    if config["action"] in ("generate", "run"):
        generate(config, simulate, module.SIMULATOR_VERSION)

    if config["action"] in ("fit", "run"):
        fit(config, simulate, module.SIMULATOR_VERSION)

    view(config)

if __name__ == "__main__":
    main()
