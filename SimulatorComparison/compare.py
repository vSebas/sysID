"""Compare native SIMPLE and MuJoCo against analytic motion."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "SysID/scripts"))
from models import cube_simple, cube_mujoco
from task import Trial

METHODS = {
    "simple_native": "SIMPLE native",
    "mujoco_implicitfast": "MuJoCo implicitfast",
    "mujoco_rk4": "MuJoCo RK4",
}


def simulate(method, trial, parameters):
    model, state = (cube_simple if method == "simple_native" else cube_mujoco).make_simulator(parameters, trial)
    q, velocity = trial.initial_state()
    if method == "simple_native":
        rotation = Rotation.from_quat(q[3:])
        v = np.r_[rotation.inv().apply(velocity[:3]), rotation.inv().apply(velocity[3:])]
    else:
        model.opt.integrator = (mujoco.mjtIntegrator.mjINT_RK4 if method == "mujoco_rk4"
                                else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        q, v = state.qpos.copy(), state.qvel.copy()
    poses, velocities = [q.copy()], [v.copy()]
    for _ in range(round(trial.duration / trial.dt)):
        if method == "simple_native":
            state.step(q, v, np.zeros(6), trial.dt)
            assert state.constraints_problem.getNumberOfContacts() == 0
            assert np.max(np.abs(state.tau_constraints)) == 0
            q, v = state.qnew.copy(), state.vnew.copy()
        else:
            mujoco.mj_step(model, state)
            assert state.ncon == 0
            assert np.max(np.abs(state.qfrc_constraint)) == 0
            q, v = state.qpos.copy(), state.qvel.copy()
        poses.append(q.copy())
        velocities.append(v.copy())
    return np.asarray(poses), np.asarray(velocities)


def compare(config):
    rows, traces = [], {}
    for spin in config["spins_rad_s"]:
        for dt in config["timesteps"]:
            if not np.isclose(config["duration"] / dt, round(config["duration"] / dt)):
                raise ValueError("duration must be a whole number of simulation steps.")
            trial = Trial(motion="toss", side=config["side"], duration=config["duration"], dt=dt,
                          gravity_z=config["gravity_z"], initial_position=config["initial_position"],
                          initial_orientation_deg=config["initial_orientation_deg"],
                          initial_linear_velocity=config["initial_linear_velocity"],
                          initial_angular_velocity=tuple(spin * np.asarray(config["spin_axis"], dtype=float)))
            trial.initial_state()  # Validate the release pose before running either engine.
            times = np.arange(round(trial.duration / dt) + 1) * dt
            gravity = np.array([0, 0, trial.gravity_z])
            reference = np.asarray(trial.initial_position) + times[:, None] * trial.initial_linear_velocity + .5 * times[:, None]**2 * gravity
            reference_velocity = np.asarray(trial.initial_linear_velocity) + times[:, None] * gravity
            reference_rotation = (Rotation.from_rotvec(times[:, None] * trial.initial_angular_velocity)
                                  * Rotation.from_euler("xyz", trial.initial_orientation_deg, degrees=True))
            for method in METHODS:
                q, v = simulate(method, trial, [config["mass"], config["friction"]])
                columns = [3, 4, 5, 6] if method.startswith("simple") else [4, 5, 6, 3]
                rotation = Rotation.from_quat(q[:, columns])
                clearance = q[:, 2] - trial.side / 2 * np.abs(rotation.as_matrix()[:, 2]).sum(axis=1)
                if clearance.min() <= 0:
                    raise ValueError("Comparison requires contact-free motion; raise the release or shorten duration.")
                linear = rotation.apply(v[:, :3]) if method.startswith("simple") else v[:, :3]
                position_error = 1000 * np.linalg.norm(q[:, :3] - reference, axis=1)
                velocity_error = np.linalg.norm(linear - reference_velocity, axis=1)
                angle_error = np.rad2deg((reference_rotation.inv() * rotation).magnitude())
                rows.append(dict(method=method, spin_rad_s=spin, timestep_s=dt,
                                 max_position_error_mm=float(position_error.max()),
                                 max_linear_velocity_error_m_s=float(velocity_error.max()),
                                 max_orientation_error_deg=float(angle_error.max())))
                if dt == max(config["timesteps"]):
                    traces[method, spin] = dict(time=times, position=q[:, :3], reference=reference,
                                                position_error=position_error, velocity_error=velocity_error)
    return rows, traces


def plot(config, rows, traces, output):
    spins = config["spins_rad_s"]
    fig, axes = plt.subplots(2, len(spins), figsize=(5 * len(spins), 7), squeeze=False, constrained_layout=True)
    for column, spin in enumerate(spins):
        for method, label in METHODS.items():
            data = traces[method, spin]
            axes[0, column].plot(data["time"], data["position_error"], label=label)
            axes[1, column].plot(data["time"], data["velocity_error"], label=label)
        axes[0, column].set_title(f"Spin: {spin:g} rad/s")
        axes[0, column].set_ylabel("Position error [mm]")
        axes[1, column].set_ylabel("World linear velocity error [m/s]")
        axes[1, column].set_ylim(0, max(.001, axes[1, column].get_ylim()[1]))
        for ax in axes[:, column]:
            ax.set_xlabel("Time [s]"); ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Error against analytic motion | dt = {1000 * max(config['timesteps']):g} ms")
    fig.savefig(output / "error_vs_time.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, len(spins), figsize=(5 * len(spins), 4), squeeze=False, constrained_layout=True)
    for column, spin in enumerate(spins):
        ax = axes[0, column]
        for method, label in METHODS.items():
            data = sorted([r for r in rows if r["method"] == method and r["spin_rad_s"] == spin], key=lambda r:r["timestep_s"])
            ax.loglog([1000 * r["timestep_s"] for r in data], [r["max_position_error_mm"] for r in data], "o-", label=label)
        ax.set(title=f"Spin: {spin:g} rad/s", xlabel="Timestep [ms]", ylabel="Maximum position error [mm]")
        ticks = sorted(1000 * np.asarray(config["timesteps"]))
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{value:g}" for value in ticks]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Timestep sensitivity | very small errors are floating-point roundoff")
    fig.savefig(output / "error_vs_timestep.png", dpi=160); plt.close(fig)

    spin = max(spins)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    reference = traces["simple_native", spin]
    for i, ax in enumerate(axes):
        for method, label in METHODS.items():
            data = traces[method, spin]
            ax.plot(data["time"], data["position"][:, i], label=label)
        ax.plot(reference["time"], reference["reference"][:, i], "k--", label="Analytic reference")
        ax.set(xlabel="Time [s]", ylabel=f"{'xyz'[i]} position [m]")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Positions | spin = {spin:g} rad/s | dt = {1000 * max(config['timesteps']):g} ms")
    fig.savefig(output / "trajectories.png", dpi=160); plt.close(fig)


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    if not np.isclose(np.linalg.norm(config["spin_axis"]), 1):
        raise ValueError("spin_axis must be a unit vector.")
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    rows, traces = compare(config)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    plot(config, rows, traces, output)
    for row in rows:
        if row["spin_rad_s"] == max(config["spins_rad_s"]) and row["timestep_s"] == max(config["timesteps"]):
            print(f"{METHODS[row['method']]}: max position error {row['max_position_error_mm']:.6g} mm")
    print(f"Saved {len(rows)} comparisons and 3 plots in {output}")


if __name__ == "__main__":
    main()
