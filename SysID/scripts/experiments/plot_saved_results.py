"""Plot saved fits; replay final parameters for pose/contact plots, without refitting."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import numpy as np
from utils import load_config, plot_friction, plot_results
from cube_sysid import load_data
from task import observe_poses, orientation_error
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt

ROOT = SCRIPTS / "results/toss_0.5"
METHODS = ["least_squares", "cem", "cma_es", "bo"]


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tuning_summary(stage):
    rows = sorted(read_rows(stage / "summary.csv"),
                  key=lambda row: (METHODS.index(row["method"]), float(row["mean_friction_error"])))
    labels = [f"{r['method']} / {r['setting']}" for r in rows]
    colors = [f"C{METHODS.index(r['method'])}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), constrained_layout=True)
    for ax, field, title in zip(axes,
            ("mean_friction_error", "mean_seconds"),
            ("Mean absolute friction error", "Mean fit + validation time [s]")):
        ax.barh(labels, [float(r[field]) for r in rows], color=colors)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    axes[1].tick_params(axis="y", labelleft=False)
    fig.suptitle("Optimizer settings tuning | 2 motions x 2 noise realizations per setting")
    fig.savefig(stage / "summary.png", dpi=160)
    plt.close(fig)


def comparison_summary(stage, groups):
    rows = read_rows(stage / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for method in METHODS:
        selected = {r["motion"]: r for r in rows if r["method"] == method}
        if not selected:
            continue
        for ax, field in zip(axes, ("mean_friction_error", "mean_validation_position_cm", "mean_seconds")):
            ax.plot(groups, [float(selected[g][field]) if g in selected else np.nan for g in groups],
                    "o-", color=f"C{METHODS.index(method)}", label=method)
    for ax, title in zip(axes, ("Absolute friction error", "Independent-throw position RMSE [cm]", "Fit + validation time [s]")):
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=.2)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(stage.name + " | mean across noise realizations of optimizer-seed medians")
    fig.savefig(stage / "summary.png", dpi=160)
    plt.close(fig)



def replay_contacts(trial, parameters, config):
    """Observe actual contact counts while using the unchanged backend rollout."""
    from models import cube_simple as backend
    counts = []
    factory = backend.make_simulator

    class Recorder:
        def __init__(self, simulator):
            self.simulator = simulator

        def __getattr__(self, name):
            return getattr(self.simulator, name)

        def step(self, *args):
            self.simulator.step(*args)
            counts.append(self.simulator.constraints_problem.getNumberOfContacts())

    def recording_factory(*args, **kwargs):
        model, simulator = factory(*args, **kwargs)
        return model, Recorder(simulator)

    backend.make_simulator = recording_factory
    try:
        trajectory = backend.rollout(trial, parameters, config, record_forces=True)
    finally:
        backend.make_simulator = factory
    trajectory["contact_count"] = np.asarray(counts)
    return trajectory


def force_check(trajectory):
    flight = trajectory["contact_count"] == 0
    forces = trajectory["contact_forces_world"]
    maximum = float(np.max(np.abs(forces[flight]))) if flight.any() else 0.
    if maximum > 1e-10:
        raise ValueError(f"Nonzero constraint force without contact: {maximum:g} N")
    return {"flight_steps": int(flight.sum()), "total_steps": len(flight),
            "max_abs_flight_force_N": maximum}


def contact_plot(output, name, fitted, truth):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for trajectory, label, style in ((fitted, "Fitted", "-"), (truth, "Ground truth", "--")):
        times = trajectory["t"][:-1]
        forces = trajectory["contact_forces_world"]
        axes[0].plot(times, np.linalg.norm(forces[:, :2], axis=1), style, label=label)
        axes[1].plot(times, forces[:, 2], style, label=label)
        axes[2].step(times, trajectory["contact_count"], where="post", linestyle=style, label=label)
    flight = fitted["contact_count"] == 0
    for ax in axes[:2]:
        ax.fill_between(fitted["t"][:-1], 0, 1, where=flight, step="post",
                        transform=ax.get_xaxis_transform(), color="gray", alpha=.15,
                        label="Fitted: no ground contact")
    for ax, label in zip(axes, ("Tangential force magnitude [N]", "Normal force [N]", "Active contact points")):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_yticks(range(5))
    fig.suptitle(f"{name}: net ground-contact forces | forces averaged over each 1 ms step")
    suffix = "" if name == "train" else f"_{name}"
    fig.savefig(output / f"contact_forces{suffix}.png", dpi=150)
    plt.close(fig)


def trajectory_plots(output, cache):
    job = json.loads((output / "job.json").read_text())
    config = load_config(output / "fit_config.yaml")
    summary = json.loads((output / "summary.json").read_text())
    estimated = [summary["estimated"]["mass_kg"], summary["estimated"]["friction"]]
    dataset = Path(job["dataset"])
    metadata = json.loads((dataset / "dataset.json").read_text())
    checks = {}
    for index, name in enumerate(metadata.get("trials", ["train"])):
        train = load_data(dataset / f"{name}_observations.npz")
        source = ROOT / metadata["sources"][index] if "sources" in metadata else dataset
        with np.load(source / "train_truth_trajectory.npz", allow_pickle=False) as saved:
            clean = {key: saved[key].copy() for key in saved.files}
        actual = load_config(source / "config.yaml")["object"]
        actual_parameters = [actual["mass"], actual["friction"]]

        def replay(parameters):
            key = json.dumps([train["trial"].to_dict(), parameters], sort_keys=True)
            if key not in cache:
                cache[key] = replay_contacts(train["trial"], parameters, config)
            return cache[key]

        fitted, truth_replay = replay(estimated), replay(actual_parameters)
        checks[name] = {"fitted": force_check(fitted), "truth": force_check(truth_replay)}
        # Ground-truth pose curves use the original saved clean trajectories.
        predicted = observe_poses(fitted, train["times"], "simple")
        true_poses = observe_poses(clean, train["times"], "simple")
        truth = {name: true_poses, "friction": actual["friction"]}
        plot_results(output, train, {f"{name}_estimated": predicted}, truth, fitted, estimated, name)
        contact_plot(output, name, fitted, truth_replay)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        axes[0].plot(train["times"], 100 * np.linalg.norm(predicted[:, :3] - true_poses[:, :3], axis=1))
        axes[0].set_ylabel("Position error [cm]")
        axes[1].plot(train["times"], np.rad2deg(np.linalg.norm(orientation_error(predicted[:, 3:], true_poses[:, 3:]), axis=1)))
        axes[1].set_ylabel("Orientation error [deg]")
        for ax in axes:
            ax.set_xlabel("Time [s]")
            ax.grid(alpha=.2)
        fig.suptitle(f"{name}: fitted pose error relative to saved ground truth")
        suffix = "" if name == "train" else f"_{name}"
        fig.savefig(output / f"pose_errors{suffix}.png", dpi=150)
        plt.close(fig)
    (output / "contact_check.json").write_text(json.dumps(checks, indent=2))
    return checks


def main():
    stages = [ROOT / name for name in (
        "1 - HYPERPARAM TUNING", "2 - MOTION COMPARISON", "3 - MULTI-TOSS ESTIMATION")]
    tuning_summary(stages[0])
    comparison_summary(stages[1], ["fast_flip", "slow_flip", "sliding_toss", "tilted_3d"])
    comparison_summary(stages[2], ["fast_flip", "tilted_3d", "two_flips", "all_tosses"])
    count = 0
    cache, contact_checks = {}, {}
    for stage in stages:
        for path in sorted(stage.rglob("fit_predictions.npz")):
            output = path.parent
            summary = json.loads((output / "summary.json").read_text())
            config = load_config(output / "fit_config.yaml")
            index = summary["fitted_parameters"].index("friction")
            with np.load(path, allow_pickle=False) as data:
                result = SimpleNamespace(
                    method=summary["optimizer"],
                    history_x=data["optimizer_parameters"][:, [index]],
                    history_cost=data["optimizer_cost"],
                    x=np.array([summary["estimated"]["friction"]]))
            if not (output / "friction.png").exists():
                plot_friction(output, result, [1], {"friction": config["object"]["friction"]})
            checks = trajectory_plots(output, cache)
            contact_checks[str(output.relative_to(ROOT))] = checks
            count += 1
            if count % 10 == 0:
                print(f"Rendered {count} fitted trajectory/force comparisons", flush=True)
    (ROOT / "contact_checks.json").write_text(json.dumps(contact_checks, indent=2))
    print(f"Saved plots for {count} fits; {len(cache)} unique final/truth replays. No refitting.", flush=True)


if __name__ == "__main__":
    main()
