import importlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from cube_config import DEFAULT_CONFIG, load_config, output_path, save_config
from cube_trial import Trial, observe_positions, trial_from_config

GRID_SIZE = 5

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
    clean, trials = {}, {}

    trial = trial_from_config(config, "train")
    trials["train"] = trial.to_dict()
    trajectory = simulate(trial)
    times = np.arange(int(np.floor(trial.duration * observations["hz"])) + 1) / observations["hz"]
    positions = observe_positions(trajectory, times)
    observed = positions + rng.normal(0, sigma, positions.shape)
    np.savez(
        output / f"train_observations.npz",
        times=times, positions=observed, sigma_position=sigma,
        trial_json=json.dumps(trials["train"]), simulator=config["simulator"],
    )
    np.savez(output / f"train_truth_trajectory.npz", **trajectory)
    clean["train"] = positions

    np.savez(output / "truth.npz", mass=config["object"]["mass"],
             friction=config["object"]["friction"], **clean)
    metadata = {
        "simulator": config["simulator"], "simulator_version": version,
        "observation_type": "synthetic 3D positions, NOT tracked RGB/video",
        "observation_hz": observations["hz"],
        "noise_std_cm_per_axis": observations["noise_cm"], "noise_std_m_per_axis": sigma,
        "seed": observations["seed"], "trials": trials,
        "known": ["geometry", "initial state", "world-frame force at COM", "timing"],
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2))
    save_config(output / "config.yaml", config)
    print(f"Generated observations in {output}")

def position_rmse_cm(predicted, target):
    return float(100 * np.sqrt(np.mean(np.sum((predicted - target) ** 2, axis=1))))

def errors(initial, estimated, target):
    return {
        "initial": position_rmse_cm(initial, target),
        "estimated": position_rmse_cm(estimated, target),
    }

def parameter_values(parameters):
    return {"mass_kg": float(parameters[0]), "friction": float(parameters[1])}

def fit(config, simulate, version):
    output = output_path(config["output"][config["simulator"]])
    train = load_data(output / "train_observations.npz")
    options = config["estimation"]
    initial = np.array([options["initial_mass"], options["initial_friction"]])
    bounds = np.array([options["mass_bounds"], options["friction_bounds"]]).T
    cache = {}
    requests = 0

    def predict(parameters):
        key = tuple(float(value) for value in parameters)
        if key not in cache:
            trajectory = simulate(train["trial"], parameters)
            cache[key] = observe_positions(trajectory, train["times"])
        return cache[key]

    def residual(parameters):
        nonlocal requests
        requests += 1
        scale = train["sigma"] if train["sigma"] > 0 else 0.001
        return ((predict(parameters) - train["positions"]) / scale).ravel()

    started = time.perf_counter()
    initial_prediction = predict(initial)

    start = initial.copy()
    best_cost = float(np.sum(residual(start) ** 2))
    masses = np.linspace(*options["mass_bounds"], GRID_SIZE)
    frictions = np.linspace(*options["friction_bounds"], GRID_SIZE)
    grid = np.empty((len(frictions), len(masses)))

    print("Fitting mass and friction...")
    for i, friction in enumerate(frictions):
        for j, mass in enumerate(masses):
            candidate = np.array([mass, friction])
            cost = float(np.sum(residual(candidate) ** 2))
            grid[i, j] = position_rmse_cm(predict(candidate), train["positions"])
            if cost < best_cost:
                best_cost, start = cost, candidate

    result = least_squares(
        residual, start, bounds=bounds, jac="3-point",
        diff_step=0.01, x_scale=[1.0, 0.3],
        ftol=1e-8, xtol=1e-8, gtol=1e-8,
    )
    estimated = result.x if np.sum(residual(result.x) ** 2) <= best_cost else start
    train_prediction = predict(estimated)
    fitting_seconds = time.perf_counter() - started

    # Plot only the final selected candidate, using the training force schedule.
    if config["simulator"] == "mujoco":
        from models.cube_mujoco import plot_velocity
        best_trajectory = simulate(train["trial"], estimated)
        plot_velocity(
            best_trajectory["t"], best_trajectory["v"],
            mass=float(estimated[0]), friction=float(estimated[1]),
        )

    # Neither test measurements nor ground truth participate in fitting.
    test = load_data(output / "test_observations.npz")
    test_initial = observe_positions(simulate(test["trial"], initial), test["times"])
    test_prediction = observe_positions(simulate(test["trial"], estimated), test["times"])
    truth = None
    if (output / "truth.npz").exists():
        with np.load(output / "truth.npz", allow_pickle=False) as data:
            truth = {name: data[name].copy() for name in data.files}

    summary = {
        "simulator": config["simulator"], "simulator_version": version,
        "estimated": parameter_values(estimated), "initial": parameter_values(initial),
        "fitting_seconds_including_grid": fitting_seconds,
        "actual_training_rollouts": len(cache), "residual_requests": requests,
    }

    predictions = {
        "train_times": train["times"], "train_initial": initial_prediction,
        "train_estimated": train_prediction, 
        "grid_masses": masses, "grid_frictions": frictions, "grid_position_rmse_cm": grid,
    }

    save_config(output / "fit_config.yaml", config)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(output / "fit_predictions.npz", **predictions)
    plot_results(output, "train": train, predictions, truth)
    print(f"Estimated: mass={estimated[0]:.4f} kg, friction={estimated[1]:.4f}")
    print(
        f"Position RMSE: {summary['observed_position_rmse_cm']['estimated']:.3f} cm"
    )
    print(
        f"Fit: {fitting_seconds:.1f} s | "
        + ("converged" if result.success else f"stopped: {result.message}")
    )
    print(f"Results: {output}")

def plot_results(output, datasets, predictions, truth):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, name, title in zip(axes, ("train", "test"), ("Fitting trial", "Test trial")):
        data = datasets[name]
        times = data["times"]
        ax.axvspan(data["trial"].start, data["trial"].end,
                   color="grey", alpha=.12, label="Known force active")
        ax.scatter(times, data["positions"][:, 0], s=12, c="black", label="Position observations")
        ax.plot(times, predictions[f"{name}_estimated"][:, 0],
                color="tab:orange", label="Estimated model")
        if truth is not None:
            ax.plot(times, truth[name][:, 0], ":", color="tab:green", label="Ground truth")
        ax.set(title=title, xlabel="Time [s]", ylabel="x position [m]")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)

def main():
    config = load_config()
    module = importlib.import_module(f"models.cube_{config['simulator']}")

    def simulate(trial, parameters=None):
        return module.rollout(trial, parameters, config)

    print(f"{config['simulator'].upper()} | {config['action']}")
    if config["action"] in ("generate", "run"):
        generate(config, simulate, module.SIMULATOR_VERSION)

    if config["action"] in ("fit", "run"):
        fit(config, simulate, module.SIMULATOR_VERSION)

    if config["visualization"]["display"]:
        from cube_viewer import main as view
        view(config)

if __name__ == "__main__":
    main()
