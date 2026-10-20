import importlib
import json
import time

import numpy as np

from cube_config import load_config, output_path
from cube_trial import Trial, trial_from_config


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


def main(config=None):
    config = load_config() if config is None else config
    simulator = config["simulator"]
    visual = config["visualization"]
    name = visual["trial"]
    mode = visual["parameters"]
    if name not in ("train", "test") or mode not in ("truth", "initial", "estimated"):
        raise ValueError("Choose trial: train/test and parameters: truth/initial/estimated.")

    output = output_path(config["output"][simulator])
    trial = trial_from_config(config, name)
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
            parameters = [config["estimation"]["initial_mass"],
                          config["estimation"]["initial_friction"]]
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

    print(f"Viewing {simulator.upper()} | {name} | {mode}")
    replay(trajectory, trial.side, simulator, visual)


if __name__ == "__main__":
    main()
