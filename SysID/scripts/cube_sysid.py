import importlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from optimizers import optimize

from utils import load_config, dataset_output_path, fit_output_path, save_config, plot_results, plot_friction, view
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
    # The saved manifest determines which trials belong to this dataset.
    names = metadata.get("trials", ["train"])
    trains = [load_data(output / f"{name}_observations.npz") for name in names]
    if any(train["simulator"] != config["simulator"] for train in trains):
        raise ValueError("Saved observations use a different simulator.")
    options = config["estimation"]
    fit_mass = any(train["trial"].motion == "push" for train in trains)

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

    # Each trial has its own cache: equal parameters do not imply equal trajectories.
    caches = [{} for train in trains]
    requests = 0

    def objective(values):
        nonlocal requests
        requests += 1
        parameters = expand(values, initial, active)
        return np.concatenate([
            residual(parameters, train, cache, simulate)
            for train, cache in zip(trains, caches)
        ])

    started = time.perf_counter()
    initial_predictions = [
        predict(initial, train, cache, simulate)
        for train, cache in zip(trains, caches)
    ]
    print(f"Using {len(trains)} training trial(s).")
    print("Fitting mass and friction..." if fit_mass else
          f"Fitting friction (mass fixed at {initial[0]:.4f} kg)...", flush=True)

    result = optimize(
        objective, initial[active], bounds[:, active], options,
    )
    # Least squares returns its accepted endpoint; sampling methods return their best candidate.
    estimated = expand(result.x, initial, active)
    train_predictions = [
        predict(estimated, train, cache, simulate)
        for train, cache in zip(trains, caches)
    ]
    best_trajectories = [simulate(train["trial"], estimated, record_forces=True) for train in trains] if plots else []
    fitting_seconds = time.perf_counter() - started

    truth = None
    if (output / "truth.npz").exists():
        with np.load(output / "truth.npz", allow_pickle=False) as data:
            truth = {name: data[name].copy() for name in data.files}

    summary = {
        "simulator": config["simulator"], "simulator_version": version,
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
        "actual_training_rollouts": sum(len(cache) for cache in caches) + len(best_trajectories),
        "residual_requests": requests,
    }

    if "optimality" in result:
        summary["optimality"] = float(result.optimality)

    predictions = {
        "optimizer_parameters": result.history_x,
        "optimizer_cost": result.history_cost,
    }
    for name, train, initial_prediction, train_prediction, trajectory in zip(
        names, trains, initial_predictions, train_predictions, best_trajectories
    ):
        predictions.update({
            f"{name}_times": train["times"], f"{name}_initial": initial_prediction,
            f"{name}_estimated": train_prediction,
            f"{name}_force_times": trajectory["t"][:-1],
            f"{name}_contact_forces_world": trajectory["contact_forces_world"],
        })

    fit_output = fit_output_path(config) if result_output is None else Path(result_output)
    fit_output.mkdir(parents=True, exist_ok=True)
    save_config(fit_output / "fit_config.yaml", config)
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
