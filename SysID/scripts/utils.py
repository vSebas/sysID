import importlib
from dataclasses import replace
import json
import time
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
SYSID_DIR = Path(__file__).resolve().parents[1]

def load_config(path=DEFAULT_CONFIG):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    return config

def integration_method(config):
    # Missing setting preserves native dynamics for saved historical configs.
    return config.get("simple_integration", "native") if config["simulator"] == "simple" else "implicitfast"

def check_integration(config, metadata):
    legacy = "native" if config["simulator"] == "simple" else "implicitfast"
    if metadata.get("integration", legacy) != integration_method(config):
        raise ValueError("Saved data uses different integration. Generate a new dataset or use its original configuration.")

def output_path(value):
    return Path(value)

def dataset_output_path(config):
    motion = config["trials"].get("motion", "push")
    friction = f"friction_{float(config['object']['friction'])}"
    return output_path(config["output"][config["simulator"]]) / motion / friction

def fit_output_path(config):
    optimizer = config["estimation"].get("optimizer", "least_squares")
    output = dataset_output_path(config) / optimizer
    return output / "joint_state" if config["estimation"].get("fit_initial_state", False) else output

def save_config(path, values):
    Path(path).write_text(yaml.safe_dump(values, sort_keys=False))

def replay(trajectory, side, simulator, visual):
    import meshcat
    import meshcat.geometry as geometry

    viewer = meshcat.Visualizer(zmq_url=visual["zmq_url"])
    scene = viewer["cube_experiment"]
    scene.delete()
    scene["cube"].set_object(
        geometry.Box([side] * 3),
        geometry.MeshLambertMaterial(color=0x1A59F2 if simulator == "mujoco" else 0xF2591A)
    )
    positions = trajectory["q"][:, :3]
    low, high = positions[:, :2].min(axis=0), positions[:, :2].max(axis=0)
    size = np.maximum(2., high - low + 1.)
    scene["floor"].set_object(
        geometry.Box([*size, .02]), geometry.MeshLambertMaterial(color=0xA6ADB8)
    )
    transform = np.eye(4)
    transform[:2, 3] = (low + high) / 2
    transform[2, 3] = -.01
    scene["floor"].set_transform(transform)
    viewer["/Cameras/default/rotated/<object>"].set_property("zoom", visual["zoom"])

    times = trajectory["t"]
    frames = np.unique(np.r_[
        np.searchsorted(times, np.arange(0, times[-1], 1 / visual["fps"])),
        len(times) - 1,
    ])
    print("MeshCat: http://localhost:7000/static/ | Ctrl+C stops playback")
    try:
        while True:
            started = time.perf_counter()
            for frame in frames:
                delay = float(times[frame]) - (time.perf_counter() - started)
                if delay > 0:
                    time.sleep(delay)
                q = trajectory["q"][frame]
                # Convert both conventions to a normalized w,x,y,z quaternion.
                quat = q[[6, 3, 4, 5]] if simulator == "simple" else q[3:7]
                w, x, y, z = quat / np.linalg.norm(quat)
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                transform = np.eye(4)
                transform[:3, :3] = np.eye(3) + 2 * w * skew + 2 * skew @ skew
                transform[:3, 3] = q[:3]
                scene["cube"].set_transform(transform)
            time.sleep(.5)
    except KeyboardInterrupt:
        print("\nPlayback stopped.")


def view(config=None):
    # task imports load_config from this module; import it here to avoid a cycle.
    from task import Trial, trial_from_config

    config = load_config() if config is None else config
    simulator = config["simulator"]
    visual = config["visualization"]
    mode = visual["parameters"]
    if mode not in ("truth", "initial", "estimated"):
        raise ValueError("Choose parameters: truth/initial/estimated.")

    output = dataset_output_path(config)
    dataset_path = output / "dataset.json"
    metadata = json.loads(dataset_path.read_text()) if dataset_path.exists() else {}
    if metadata:
        check_integration(config, metadata)
    names = metadata.get("trials", ["train"])
    index = visual.get("trial", 1)
    if not isinstance(index, int) or not 1 <= index <= len(names):
        raise ValueError(f"visualization.trial must be between 1 and {len(names)}.")
    name = names[index - 1]
    trial = trial_from_config(config)
    observation_path = output / f"{name}_observations.npz"
    if observation_path.exists():
        with np.load(observation_path, allow_pickle=False) as data:
            trial = Trial.from_dict(json.loads(data["trial_json"].item()))
            if "simulator" in data.files and str(data["simulator"].item()) != simulator:
                raise ValueError("Saved observations use a different simulator.")

    # Reuse saved truth motion if available. Other views simulate once, then replay.
    truth_path = output / f"{name}_truth_trajectory.npz"
    if mode == "truth" and truth_path.exists():
        with np.load(truth_path, allow_pickle=False) as data:
            trajectory = {key: data[key].copy() for key in ("t", "q")}
    else:
        parameters = None
        if mode == "initial":
            if config["estimation"].get("fit_initial_state", False):
                from cube_sysid import load_data
                from release_state import direct_release_model
                model = direct_release_model(load_data(observation_path), config["estimation"].get("release_state_frames", 3))
                trial = replace(trial, **model["state"])
            parameters = [
                config["object"]["mass"] if trial.motion == "toss"
                else config["estimation"]["initial_mass"],
                config["estimation"]["initial_friction"],
            ]
        elif mode == "estimated":
            summary_path = fit_output_path(config) / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Fit the selected optimizer first: {summary_path}")
            summary = json.loads(summary_path.read_text())
            estimated = summary["estimated"]
            if name in summary.get("release_states", {}):
                trial = replace(trial, **summary["release_states"][name]["state"])
            parameters = [estimated["mass_kg"], estimated["friction"]]
        elif (output / "truth.npz").exists():
            with np.load(output / "truth.npz", allow_pickle=False) as data:
                parameters = [float(data["mass"]), float(data["friction"])]
        module = importlib.import_module(f"models.cube_{simulator}")
        trajectory = module.rollout(trial, parameters, config)

    print(f"Viewing {simulator.upper()} | {trial.motion} | trial {index} | {mode}")
    replay(trajectory, trial.side, simulator, visual)

def plot_results(output, train, predictions, truth, trajectory, parameters, name="train"):
    from task import orientation_error

    fig = plt.figure(figsize=(13, 7), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    position_axes = [fig.add_subplot(grid[0, axis]) for axis in range(3)]
    orientation_ax = fig.add_subplot(grid[1, 0])
    velocity_ax = fig.add_subplot(grid[1, 1])
    friction_ax = fig.add_subplot(grid[1, 2])
    axes = [*position_axes, orientation_ax, velocity_ax, friction_ax]
    mass, friction = parameters
    mass_label = "mass fixed" if train["trial"].motion == "toss" else "mass"
    friction_label = f"Friction: estimated={friction:.6g}"
    if truth is not None and "friction" in truth:
        true_friction = float(truth["friction"])
        error = abs(friction - true_friction)
        friction_label += f" | true={true_friction:.6g} | absolute error={error:.4g}"
        if true_friction != 0:
            friction_label += f" ({100 * error / abs(true_friction):.2f}%)"
    fig.suptitle(
        f"{name} fit | {train['trial'].motion} | {mass_label}={mass:.6g} kg"
        f"\n{friction_label}"
    )
    for ax in axes:
        if train["trial"].motion == "push":
            ax.axvspan(train["trial"].start, train["trial"].end,
                       color="grey", alpha=.12, label="Known force active")
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=.2)

    times = train["times"]
    for axis, (ax, label) in enumerate(zip(position_axes, ("x", "y", "z"))):
        ax.scatter(times, train["positions"][:, axis], s=12, c="black",
                   label="Position observations")
        ax.plot(times, predictions[f"{name}_estimated"][:, axis],
                color="tab:orange", label="Estimated model")
        if truth is not None and name in truth:
            ax.plot(times, truth[name][:, axis], ":",
                    color="tab:green", label="Ground truth")
        ax.set(title=f"Training {label} position", ylabel=f"{label} position [m]")
        ax.legend(fontsize=7)

    angle_errors = orientation_error(predictions[f"{name}_estimated"][:, 3:], train["orientations"])
    orientation_ax.plot(times, np.rad2deg(np.linalg.norm(angle_errors, axis=1)), label="Estimated model")
    if truth is not None and name in truth:
        truth_errors = orientation_error(truth[name][:, 3:], train["orientations"])
        orientation_ax.plot(times, np.rad2deg(np.linalg.norm(truth_errors, axis=1)),
                            ":", color="tab:green", label="Ground truth")
    orientation_ax.set(title="Orientation error vs observations", ylabel="Angle error [deg]")
    orientation_ax.legend(fontsize=7)

    velocities = trajectory["v"][:, :3]
    if train["simulator"] == "simple":
        velocities = Rotation.from_quat(trajectory["q"][:, 3:7]).apply(velocities)
    for axis, label in enumerate(("x", "y", "z")):
        velocity_ax.plot(trajectory["t"], velocities[:, axis], label=label)
    velocity_ax.set(title="Best model velocity (world frame)",
                    ylabel="Linear velocity [m/s]")
    velocity_ax.legend(fontsize=7)
    # The floor is horizontal: tangential contact force is its world x/y part.
    tangential = trajectory["contact_forces_world"][:, :2]
    force_times = trajectory["t"][:-1]
    for axis, label in enumerate(("Fx", "Fy")):
        friction_ax.plot(force_times, tangential[:, axis], label=label)
    friction_ax.plot(force_times, np.linalg.norm(tangential, axis=1),
                     color="black", linestyle=":", label="Magnitude")
    friction_ax.set(title="Best model friction force (world)", ylabel="Net tangential force [N]")
    friction_ax.legend(fontsize=7)
    filename = "comparison.png" if name == "train" else f"comparison_{name}.png"
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)


def plot_friction(output, result, active, truth):
    """Show best evaluated candidates separately from the optimizer's returned point."""
    index = active.index(1)
    friction = result.history_x[:, index]
    costs = result.history_cost
    evaluations = np.arange(1, len(costs) + 1)
    best = np.zeros(len(costs), dtype=int)
    for i in range(1, len(costs)):
        best[i] = i if costs[i] < costs[best[i - 1]] else best[i - 1]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    fig.suptitle(f"{result.method} | all evaluated candidates; star = returned result")
    axes[0].plot(evaluations, friction[best], label="Best cost so far")
    axes[0].scatter(evaluations[-1], result.x[index], marker="*", s=100, color="black", label="Returned")
    axes[0].set(title="Friction estimate", xlabel="Parameter evaluation", ylabel="Friction")
    if truth is not None and "friction" in truth:
        target = float(truth["friction"])
        axes[0].axhline(target, color="tab:green", linestyle=":", label="Ground truth")
        axes[1].plot(evaluations, np.abs(friction[best] - target))
        axes[1].scatter(evaluations[-1], abs(result.x[index] - target), marker="*", s=100, color="black")
        axes[1].set(title="Error of best-cost candidate", ylabel="Absolute friction error")
    else:
        axes[1].plot(evaluations, costs[best])
        axes[1].set(title="Best cost so far", ylabel="Weighted pose cost")
    axes[1].set_xlabel("Parameter evaluation")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output / "friction.png", dpi=180)
    plt.close(fig)
