"""Read back simulator inputs and check short flight/contact rollouts; no fitting."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import csv
import hashlib
from dataclasses import replace
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from task import TOSS_STATES, trials_from_config
from utils import load_config
from models import cube_simple, cube_mujoco

OUTPUT = SCRIPTS / "results/simulator_audit"
BACKENDS = {"simple": cube_simple, "mujoco": cube_mujoco}


def rotations(trajectory, simulator):
    columns = [3, 4, 5, 6] if simulator == "simple" else [4, 5, 6, 3]
    return Rotation.from_quat(trajectory["q"][:, columns])


def world_velocities(trajectory, simulator):
    rotation = rotations(trajectory, simulator)
    linear = rotation.apply(trajectory["v"][:, :3]) if simulator == "simple" else trajectory["v"][:, :3]
    angular = rotation.apply(trajectory["v"][:, 3:])
    return linear, angular


def parameter_checks(config, trials):
    rows = []
    for name, backend in BACKENDS.items():
        for mass, friction in ((.4, .05), (1., .5), (1.7, .37),
                               (config["object"]["mass"], config["estimation"]["initial_friction"])):
            for motion, trial in trials.items():
                model, state = backend.make_simulator([mass, friction], trial, config)
                q, velocity = trial.initial_state()
                if name == "simple":
                    np.testing.assert_allclose(state.geom_model.geometryObjects[0].geometry.halfSide, trial.side / 2, atol=1e-12)
                    np.testing.assert_allclose(model.gravity.linear, [0, 0, trial.gravity_z], atol=1e-12)
                    assert state.constraints_problem.getMaxNumberOfContactsPerCollisionPair() == 4
                    actual_mass = model.inertias[1].mass
                    inertia = np.linalg.eigvalsh(model.inertias[1].inertia)
                    coefficients = [float(c.extract().set.mu) for c in state.constraints_problem.frictional_point_constraint_models]
                    # Record the inputs actually passed into SIMPLE's first step.
                    rotation = Rotation.from_quat(q[3:7])
                    v = np.r_[rotation.inv().apply(velocity[:3]), rotation.inv().apply(velocity[3:])]
                    state.step(q, v, np.zeros(6), trial.dt)
                    actual_q, actual_v = np.asarray(state.q), np.asarray(state.v)
                    actual_velocity = np.r_[rotation.apply(actual_v[:3]), rotation.apply(actual_v[3:])]
                    actual_pose = actual_q
                    # Convert the derivative of body-frame velocity to physical world acceleration.
                    free_world_acceleration = rotation.apply(np.asarray(state.anew[:3]) + np.cross(actual_v[3:], actual_v[:3]))
                    acceleration_error = float(np.linalg.norm(free_world_acceleration - [0, 0, trial.gravity_z]))
                else:
                    np.testing.assert_allclose(model.geom_size[model.geom("cube_geom").id], trial.side / 2, atol=1e-12)
                    np.testing.assert_allclose(model.opt.gravity, [0, 0, trial.gravity_z], atol=1e-12)
                    assert model.opt.timestep == trial.dt
                    body = model.body("cube").id
                    actual_mass = model.body_mass[body]
                    inertia = model.body_inertia[body]
                    coefficients = model.geom_friction[:, 0].tolist()
                    actual_pose = np.r_[state.qpos[:3], state.qpos[[4, 5, 6, 3]]]
                    actual_velocity = np.r_[state.qvel[:3], Rotation.from_quat(actual_pose[3:]).apply(state.qvel[3:])]
                    acceleration_error = None
                expected_inertia = mass * trial.side**2 / 6
                np.testing.assert_allclose(actual_mass, mass, atol=1e-12, rtol=0)
                np.testing.assert_allclose(inertia, expected_inertia, atol=1e-12, rtol=0)
                np.testing.assert_allclose(coefficients, friction, atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual_pose, q, atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual_velocity, velocity, atol=1e-12, rtol=0)
                rows.append(dict(simulator=name, motion=motion, mass_kg=mass, friction=friction,
                                 principal_inertia_kg_m2=np.asarray(inertia).tolist(),
                                 friction_readback=coefficients, initial_state_passed=True,
                                 initial_world_acceleration_error_m_s2=acceleration_error))
    return rows


def flight_checks(config, trials):
    rows, curves = [], {}
    for name, backend in BACKENDS.items():
        for motion, original in trials.items():
            steps = (.001, .0005, .00025, .000125) if motion == "fast_flip" else (.001, .00025)
            for dt in steps:
                trial = replace(original, initial_position=(0., 0., 5.), duration=.4, dt=dt)
                trajectory = backend.rollout(trial, [1., .5], config, record_forces=True)
                t = trajectory["t"]
                gravity = np.array([0., 0., trial.gravity_z])
                expected_position = (np.asarray(trial.initial_position) + t[:, None] * trial.initial_linear_velocity
                                     + .5 * t[:, None]**2 * gravity)
                expected_velocity = np.asarray(trial.initial_linear_velocity) + t[:, None] * gravity
                expected_rotation = (Rotation.from_rotvec(t[:, None] * trial.initial_angular_velocity)
                                     * Rotation.from_euler("xyz", trial.initial_orientation_deg, degrees=True))
                linear, angular = world_velocities(trajectory, name)
                error = np.linalg.norm(trajectory["q"][:, :3] - expected_position, axis=1)
                force = float(np.max(np.abs(trajectory["contact_forces_world"])))
                # Entire cube stays well clear of the floor in these raised-release checks.
                clearance = trajectory["q"][:, 2] - trial.side / 2 * np.abs(rotations(trajectory, name).as_matrix()[:, 2]).sum(axis=1)
                assert float(clearance.min()) > 1 and force == 0
                rows.append(dict(simulator=name, motion=motion, dt_s=dt, duration_s=trial.duration,
                                 max_position_error_cm=float(100 * error.max()),
                                 final_linear_velocity_error_m_s=float(np.linalg.norm(linear[-1] - expected_velocity[-1])),
                                 final_horizontal_speed_m_s=float(np.linalg.norm(linear[-1, :2])),
                                 max_rotation_error_deg=float(np.rad2deg((expected_rotation.inv() * rotations(trajectory, name)).magnitude()).max()),
                                 max_angular_velocity_error_rad_s=float(np.linalg.norm(angular - trial.initial_angular_velocity, axis=1).max()),
                                 max_contact_force_N=force))
                if dt == .001:
                    curves[name, motion] = (t, 100 * error)
    # No-spin control against the continuous ballistic trajectory.
    for name, backend in BACKENDS.items():
        trial = replace(trials["fast_flip"], initial_position=(0., 0., 5.), duration=.4,
                        dt=.001, initial_angular_velocity=(0., 0., 0.))
        trajectory = backend.rollout(trial, [1., .5], config)
        t = trajectory["t"]
        expected = np.array(trial.initial_position) + t[:, None] * trial.initial_linear_velocity + .5 * t[:, None]**2 * [0., 0., trial.gravity_z]
        rows.append(dict(simulator=name, motion="no_spin_control", dt_s=trial.dt, duration_s=trial.duration,
                         max_error_vs_ballistic_motion_m=float(np.linalg.norm(trajectory["q"][:, :3] - expected, axis=1).max())))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for (name, motion), (times, error) in curves.items():
        if name == "simple":
            axes[0].plot(times, error, label=motion)
    for name in BACKENDS:
        data = sorted([r for r in rows if r["simulator"] == name and r["motion"] == "fast_flip"], key=lambda r:r["dt_s"])
        axes[1].loglog([r["dt_s"] * 1000 for r in data], [r["max_position_error_cm"] for r in data], "o-", label=name)
    axes[0].set(xlabel="Time [s]", ylabel="Position error vs ballistic motion [cm]", title="SIMPLE: raised release, no contact, dt=1 ms")
    axes[1].set(xlabel="Simulation timestep [ms]", ylabel="Max position error over 0.4 s [cm]", title="Fast flip: timestep sensitivity")
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUTPUT / "free_flight.png", dpi=170)
    plt.close(fig)
    return rows



def contact_checks(config, trials):
    from experiments.common import replay_contacts
    import mujoco
    rows = []
    for name, backend in BACKENDS.items():
        for motion, trial in trials.items():
            if name == "simple":
                trajectory = replay_contacts(trial, [1., .5], config)
                contacts = trajectory["contact_count"]
            else:
                counts = []
                step = mujoco.mj_step
                def record_step(model, data):
                    step(model, data)
                    counts.append(data.ncon)
                mujoco.mj_step = record_step
                try:
                    trajectory = backend.rollout(trial, [1., .5], config, record_forces=True)
                finally:
                    mujoco.mj_step = step
                contacts = np.asarray(counts)
            forces = trajectory["contact_forces_world"]
            flight = contacts == 0
            maximum = float(np.abs(forces[flight]).max()) if flight.any() else 0.
            assert maximum == 0.
            first = int(np.flatnonzero(contacts)[0])
            times = trajectory["t"][:first + 1]
            ballistic = (np.asarray(trial.initial_position) + times[:, None] * trial.initial_linear_velocity
                         + .5 * times[:, None]**2 * [0, 0, trial.gravity_z])
            error = float(100 * np.linalg.norm(trajectory["q"][:first + 1, :3] - ballistic, axis=1).max())
            # All contact normals are vertical, so the net force also obeys the Coulomb cone.
            excess = np.linalg.norm(forces[:, :2], axis=1) - .5 * forces[:, 2]
            rows.append(dict(simulator=name, motion=motion, flight_steps=int(flight.sum()),
                             max_no_contact_force_N=maximum, first_contact_time_s=float(times[-1]),
                             max_position_error_before_first_contact_cm=error,
                             max_net_friction_cone_excess_N=float(max(0., excess.max()))))
    return rows


def metric_checks():
    root = SCRIPTS / "results/toss_0.5"
    checked = 0
    for name in ("1 - HYPERPARAM TUNING", "2 - MOTION COMPARISON", "3 - MULTI-TOSS ESTIMATION"):
        for path in (root / name).rglob("metrics.json"):
            metrics = json.loads(path.read_text())
            if metrics.get("status") != "completed":
                continue
            summary = json.loads(path.with_name("summary.json").read_text())
            estimate = summary["estimated"]["friction"]
            assert abs(metrics["estimated_friction"] - estimate) < 1e-12
            assert abs(metrics["friction_error"] - abs(estimate - .5)) < 1e-12
            assert abs(metrics["objective_cost"] - summary["objective_cost"]) < 1e-9
            with np.load(path.with_name("fit_predictions.npz"), allow_pickle=False) as history:
                assert abs(history["optimizer_parameters"][0, -1] - summary["initial"]["friction"]) < 1e-12
                index = np.argmin(np.abs(history["optimizer_parameters"][:, -1] - estimate))
                assert abs(history["optimizer_parameters"][index, -1] - estimate) < 1e-12
                assert np.isclose(history["optimizer_cost"][index], summary["objective_cost"], rtol=1e-10, atol=1e-8)
            checked += 1
    # Verify aggregate CSV errors use the same per-noise optimizer-seed medians.
    from experiments.common import rank
    tables = 0
    for stage, results, summary, fields in (
        ("1 - HYPERPARAM TUNING", "results.csv", "summary.csv", ["method", "setting"]),
        ("2 - MOTION COMPARISON", "results.csv", "summary.csv", ["method", "motion"]),
        ("2 - MOTION COMPARISON", "results.csv", "ranking.csv", ["method"]),
        ("3 - MULTI-TOSS ESTIMATION", "comparison.csv", "summary.csv", ["method", "motion"])):
        with (root / stage / results).open() as stream:
            data = list(csv.DictReader(stream))
        for row in data:
            for key in ("friction_error", "wall_seconds", "validation_position_cm", "validation_orientation_deg"):
                row[key] = float(row[key])
        recomputed = {tuple(r[k] for k in fields):r for r in rank(data, fields)}
        with (root / stage / summary).open() as stream:
            saved = list(csv.DictReader(stream))
        assert len(saved) == len(recomputed)
        for row in saved:
            expected = recomputed[tuple(row[k] for k in fields)]
            for key in ("mean_friction_error", "mean_seconds", "mean_validation_position_cm", "mean_validation_orientation_deg"):
                assert np.isclose(float(row[key]), expected[key], atol=1e-12, rtol=1e-12)
        tables += 1
    return dict(completed_fits_checked=checked, aggregate_tables_checked=tables,
                friction_error="abs(estimated friction - 0.5)",
                objective_cost="0.5 * dot(noise-normalized pose residual, residual)",
                optimizer_selection="Each optimizer minimizes objective_cost; benchmark tuning/ranking uses friction_error.")



def noise_checks():
    root = SCRIPTS / "results/toss_0.5/DATASETS"
    position, orientation = [], []
    # Historical noise check uses the four presets in the original 12 datasets.
    for motion in ("fast_flip", "slow_flip", "sliding_toss", "tilted_3d"):
        for seed in (10, 11, 12):
            dataset = root / motion / f"noise_{seed}"
            with np.load(dataset / "train_observations.npz", allow_pickle=False) as observed, np.load(dataset / "truth.npz", allow_pickle=False) as saved:
                clean = saved["train"]
                position.append((observed["positions"] - clean[:, :3]) / float(observed["sigma_position"]))
                error = (Rotation.from_quat(clean[:, 3:]).inv() * Rotation.from_quat(observed["orientations"])).as_rotvec()
                orientation.append(error / float(observed["sigma_orientation"]))
                np.testing.assert_allclose(float(observed["sigma_position"]), .01, atol=1e-15)
                np.testing.assert_allclose(float(observed["sigma_orientation"]), np.deg2rad(1.), atol=1e-15)
    position, orientation = np.concatenate(position), np.concatenate(orientation)
    return dict(datasets=12, poses=len(position),
                assumed_position_sigma_per_component_cm=1., assumed_rotation_sigma_per_component_deg=1.,
                measured_position_sigma_per_axis_cm=position.std(axis=0, ddof=1).tolist(),
                measured_rotation_sigma_per_axis_deg=orientation.std(axis=0, ddof=1).tolist(),
                truth_vs_observations_position_rmse_cm=float(np.sqrt(np.mean(np.sum(position**2, axis=1)))),
                truth_vs_observations_rotation_rmse_deg=float(np.sqrt(np.mean(np.sum(orientation**2, axis=1)))),
                normalized_position_cost_at_truth=float(.5 * np.sum(position**2)),
                normalized_orientation_cost_at_truth=float(.5 * np.sum(orientation**2)),
                expected_cost_per_block_at_truth=1.5 * len(position),
                interpretation="Synthetic-noise consistency only; this does not validate real pose-tracker noise.")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["simple_integration"] = "native"
    config["trials"]["motion"] = "toss"
    trials = {}
    for name in TOSS_STATES:
        config["trials"]["tosses"] = [name]
        trials[name] = trials_from_config(config)[0]
    report = dict(metrics=metric_checks(), previous_dataset_noise=noise_checks(),
                  configured_noise=dict(position_sigma_cm=config["observations"]["noise_cm"],
                                        rotation_sigma_deg=config["observations"]["noise_deg"]),
                  parameters=parameter_checks(config, trials),
                  free_flight=flight_checks(config, trials),
                  contact=contact_checks(config, trials),
                  threading=dict(candidate_rollouts="serial", batch_environment_threads=1,
                                 historical_cpu_affinity_measured=False),
                  versions={name:backend.SIMULATOR_VERSION for name, backend in BACKENDS.items()})
    report["source_sha256"] = {name:hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest()
        for name in ("models/cube_simple.py", "models/cube_mujoco.py", "task.py", "cube_sysid.py", "optimizers.py", "experiments/audit_simulators.py")}
    existing = SCRIPTS / "results/toss_0.5/contact_checks.json"
    if existing.exists():
        contact = json.loads(existing.read_text())
        report["previous_contact_checks"] = dict(fits=len(contact), max_no_contact_force_N=max(
            x["max_abs_flight_force_N"] for fit in contact.values() for trial in fit.values() for x in trial.values()))
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"metrics":report["metrics"], "parameter_cases":len(report["parameters"]),
                      "flight_cases":len(report["free_flight"]), "output":str(OUTPUT)}, indent=2))
    for row in report["free_flight"]:
        if "max_position_error_cm" in row:
            print(row["simulator"], row["motion"], row["dt_s"], "position error [cm]", round(row["max_position_error_cm"], 6))


if __name__ == "__main__":
    main()
