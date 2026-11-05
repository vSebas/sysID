"""Shared experiment I/O, ranking and contact/prediction diagnostics."""
import json
import statistics
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from task import orientation_error


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def read_sources(settings, seed):
    root = Path(settings["source"])
    names = list(dict.fromkeys([m for group in settings["groups"].values() for m in group]
                              + list(settings["validation"])))
    return {name: json.loads((root / name / f"noise_{seed}/metrics.json").read_text()) for name in names}


def validation_plot(output, case, train, predicted, truth, fitted, clean):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    times = train["times"]
    for axis, ax in enumerate(axes[0]):
        ax.scatter(times, train["positions"][:, axis], s=8, c="gray", label="Withheld observations")
        ax.plot(times, truth[:, axis], "--", label="Ground truth")
        ax.plot(times, predicted[:, axis], label="Fitted model")
        ax.set_ylabel(f"{'xyz'[axis]} position [m]")
    ax = axes[1, 0]
    ax.plot(times, np.rad2deg(np.linalg.norm(orientation_error(predicted[:, 3:], truth[:, 3:]), axis=1)), label="Fitted model")
    ax.plot(times, np.rad2deg(np.linalg.norm(orientation_error(train["orientations"], truth[:, 3:]), axis=1)), ":", color="gray", label="Observation noise")
    ax.set_ylabel("Orientation error vs truth [deg]")
    for trajectory, style in ((fitted, "-"), (clean, "--")):
        velocities = Rotation.from_quat(trajectory["q"][:, 3:]).apply(trajectory["v"][:, :3])
        for axis in range(3):
            axes[1, 1].plot(trajectory["t"], velocities[:, axis], style, color=f"C{axis}",
                           label=f"{'xyz'[axis]} {'fitted' if style == '-' else 'truth'}")
        forces = trajectory["contact_forces_world"]
        axes[1, 2].plot(trajectory["t"][:-1], np.linalg.norm(forces[:, :2], axis=1), style,
                       label="Fitted" if style == "-" else "Ground truth")
    axes[1, 1].set_ylabel("World linear velocity [m/s]")
    axes[1, 2].set_ylabel("Net tangential contact force [N]")
    axes[1, 2].fill_between(fitted["t"][:-1], 0, 1, where=fitted["contact_count"] == 0,
                          step="post", transform=axes[1, 2].get_xaxis_transform(), color="gray", alpha=.15,
                          label="Fitted: no contact")
    for ax in axes.flat:
        ax.set_xlabel("Time [s]"); ax.grid(alpha=.2); ax.legend(fontsize=6)
    fig.suptitle(f"Withheld motion: {case} | one shared fitted friction | {output.parent.name}/{output.name}")
    fig.savefig(output / f"validation_{case}.png", dpi=140)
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


def rank(records, fields):
    """Average per-dataset seed medians; failures rank before error and time."""
    groups = {}
    for row in records:
        groups.setdefault(tuple(row[field] for field in fields), []).append(row)
    summary = []
    for key, rows in groups.items():
        good = [r for r in rows if r["status"] == "completed"]
        cases = {}
        for row in good:
            cases.setdefault((row["motion"], row["observation_seed"]), []).append(row)
        item = dict(zip(fields, key), completed=len(good), failed=len(rows)-len(good))
        for source, target in (("friction_error", "mean_friction_error"),
                               ("validation_position_cm", "mean_validation_position_cm"),
                               ("validation_orientation_deg", "mean_validation_orientation_deg"),
                               ("wall_seconds", "mean_seconds")):
            item[target] = statistics.mean(statistics.median(r[source] for r in group)
                                           for group in cases.values()) if cases else None
        summary.append(item)
    return sorted(summary, key=lambda r: (r["failed"], r["mean_friction_error"] if r["mean_friction_error"] is not None else float("inf"),
                                         r["mean_seconds"] if r["mean_seconds"] is not None else float("inf")))


