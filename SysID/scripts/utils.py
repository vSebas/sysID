import importlib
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

def output_path(value):
    return Path(value)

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

    output = output_path(config["output"][simulator])
    dataset_path = output / "dataset.json"
    metadata = json.loads(dataset_path.read_text()) if dataset_path.exists() else {}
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
            parameters = [
                config["object"]["mass"] if trial.motion == "toss"
                else config["estimation"]["initial_mass"],
                config["estimation"]["initial_friction"],
            ]
        elif mode == "estimated":
            summary_path = output / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError("Fit this simulator first, or select parameters: truth.")
            estimated = json.loads(summary_path.read_text())["estimated"]
            parameters = [estimated["mass_kg"], estimated["friction"]]
        elif (output / "truth.npz").exists():
            with np.load(output / "truth.npz", allow_pickle=False) as data:
                parameters = [float(data["mass"]), float(data["friction"])]
        module = importlib.import_module(f"models.cube_{simulator}")
        trajectory = module.rollout(trial, parameters, config)

    print(f"Viewing {simulator.upper()} | trial {index} | {mode}")
    replay(trajectory, trial.side, simulator, visual)

def plot_results(output, train, predictions, truth, trajectory, parameters, name="train"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    mass, friction = parameters
    mass_label = "mass fixed" if train["trial"].motion == "toss" else "mass"
    fig.suptitle(
        f"{name} fit | {train['trial'].motion} | {mass_label}={mass:.6g} kg"
        f" | friction={friction:.6g}"
    )
    for ax in axes.flat:
        if train["trial"].motion == "push":
            ax.axvspan(train["trial"].start, train["trial"].end,
                       color="grey", alpha=.12, label="Known force active")
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=.2)

    times = train["times"]
    for axis, (ax, label) in enumerate(zip(list(axes.flat)[:3], ("x", "y", "z"))):
        ax.scatter(times, train["positions"][:, axis], s=12, c="black",
                   label="Position observations")
        ax.plot(times, predictions[f"{name}_estimated"][:, axis],
                color="tab:orange", label="Estimated model")
        if truth is not None and name in truth:
            ax.plot(times, truth[name][:, axis], ":",
                    color="tab:green", label="Ground truth")
        ax.set(title=f"Training {label} position", ylabel=f"{label} position [m]")
        ax.legend(fontsize=7)

    velocity_ax = axes[1, 1]
    velocities = trajectory["v"][:, :3]
    if train["simulator"] == "simple":
        velocities = Rotation.from_quat(trajectory["q"][:, 3:7]).apply(velocities)
    for axis, label in enumerate(("x", "y", "z")):
        velocity_ax.plot(trajectory["t"], velocities[:, axis], label=label)
    velocity_ax.set(title="Best model velocity (world frame)",
                    ylabel="Linear velocity [m/s]")
    velocity_ax.legend(fontsize=7)
    filename = "comparison.png" if name == "train" else f"comparison_{name}.png"
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)
