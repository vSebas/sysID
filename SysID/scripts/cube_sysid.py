import importlib
import json
import time
import numpy as np

from scipy.optimize import least_squares

from utils import load_config, output_path, save_config, plot_results, view
from task import Trial, observe_positions, trials_from_config

def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        label = "simulator" if "simulator" in data.files else "backend"
        return {
            "trial": Trial.from_dict(json.loads(data["trial_json"].item())),
            "times": data["times"].copy(),
            "positions": data["positions"].copy(),
            "sigma": float(data["sigma_position"]),
            "simulator": str(data[label].item()) if label in data.files else "simple",
        }

def generate(config, simulate, version):
    output = output_path(config["output"][config["simulator"]])
    output.mkdir(parents=True, exist_ok=True)
    observations = config["observations"]
    rng = np.random.default_rng(observations["seed"])
    sigma = observations["noise_cm"] / 100  # cm -> m; physics uses SI units
    clean, names = {}, []

    for index, trial in enumerate(trials_from_config(config)):
        name = "train" if index == 0 else f"train_{index + 1}"
        names.append(name)
        trajectory = simulate(trial)
        times = np.arange(int(np.floor(trial.duration * observations["hz"])) + 1) / observations["hz"]
        positions = observe_positions(trajectory, times)
        observed = positions + rng.normal(0, sigma, positions.shape)
        np.savez(
            output / f"{name}_observations.npz",
            times=times, positions=observed, sigma_position=sigma,
            trial_json=json.dumps(trial.to_dict()), simulator=config["simulator"],
        )
        np.savez(output / f"{name}_truth_trajectory.npz", **trajectory)
        clean[name] = positions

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
        cache[key] = observe_positions(trajectory, train["times"])
    return cache[key]

def residual(parameters, train, cache, simulate):
    scale = train["sigma"] if train["sigma"] > 0 else 0.001
    prediction = predict(parameters, train, cache, simulate)
    return ((prediction - train["positions"]) / scale).ravel()

def fit(config, simulate, version):
    output = output_path(config["output"][config["simulator"]])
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
    initial_cost = float(np.sum(objective(initial[active]) ** 2))
    print(f"Using {len(trains)} training trial(s).")
    print("Fitting mass and friction..." if fit_mass else
          f"Fitting friction (mass fixed at {initial[0]:.4f} kg)...", flush=True)

    result = least_squares(
        objective, initial[active],
        bounds=bounds[:, active], jac="3-point",
        diff_step=0.01, x_scale=np.array([1.0, 0.3])[active],
        ftol=1e-8, xtol=1e-8, gtol=1e-8,
    )

    refined = expand(result.x, initial, active)
    refined_cost = float(np.sum(result.fun ** 2))
    estimated = refined if refined_cost <= initial_cost else initial
    train_predictions = [
        predict(estimated, train, cache, simulate)
        for train, cache in zip(trains, caches)
    ]
    best_trajectories = [simulate(train["trial"], estimated) for train in trains]
    fitting_seconds = time.perf_counter() - started

    truth = None
    if (output / "truth.npz").exists():
        with np.load(output / "truth.npz", allow_pickle=False) as data:
            truth = {name: data[name].copy() for name in data.files}

    summary = {
        "simulator": config["simulator"], "simulator_version": version,
        "estimated": parameter_values(estimated), "initial": parameter_values(initial),
        "fitted_parameters": ["mass_kg", "friction"] if fit_mass else ["friction"],
        "fixed_parameters": {} if fit_mass else {"mass_kg": float(initial[0])},
        "initial_state_source": "saved per-trial configured ground truth (baseline)",
        "observed_position_rmse_cm": {
            "estimated": position_rmse_cm(
                np.concatenate(train_predictions),
                np.concatenate([train["positions"] for train in trains]),
            ),
        },
        "fitting_seconds": fitting_seconds,
        "actual_training_rollouts": sum(len(cache) for cache in caches) + len(trains),
        "residual_requests": requests,
    }

    predictions = {}
    for name, train, initial_prediction, train_prediction in zip(
        names, trains, initial_predictions, train_predictions
    ):
        predictions.update({
            f"{name}_times": train["times"], f"{name}_initial": initial_prediction,
            f"{name}_estimated": train_prediction,
        })

    save_config(output / "fit_config.yaml", config)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(output / "fit_predictions.npz", **predictions)
    for name, train, trajectory in zip(names, trains, best_trajectories):
        plot_results(output, train, predictions, truth, trajectory, estimated, name)
    if fit_mass:
        print(f"Estimated: mass={estimated[0]:.4f} kg, friction={estimated[1]:.4f}")
    else:
        print(f"Estimated: friction={estimated[1]:.4f} | mass fixed={estimated[0]:.4f} kg")
    print(
        f"Position RMSE: {summary['observed_position_rmse_cm']['estimated']:.3f} cm"
    )
    print(
        f"Fit: {fitting_seconds:.1f} s | "
        + ("converged" if result.success else f"stopped: {result.message}")
    )
    print(f"Results: {output}")

def main():
    config = load_config()
    module = importlib.import_module(f"models.cube_{config['simulator']}")

    def simulate(trial, parameters=None):
        return module.rollout(trial, parameters, config)

    print(f"{config['simulator'].upper()} | {config['trials'].get('motion', 'push')} | {config['action']}")

    if config["action"] in ("generate", "run"):
        generate(config, simulate, module.SIMULATOR_VERSION)

    if config["action"] in ("fit", "run"):
        fit(config, simulate, module.SIMULATOR_VERSION)

    view(config)

if __name__ == "__main__":
    main()
