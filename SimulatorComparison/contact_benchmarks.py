"""Native cube-floor benchmarks: invariants, ideal rigid limits and self-convergence."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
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
    "simple": "SIMPLE native",
    "mujoco_implicitfast": "MuJoCo implicitfast (20 ms contact)",
    "mujoco_rk4": "MuJoCo RK4 (20 ms contact)",
    "mujoco_stiff": "MuJoCo implicitfast (5 ms contact)",
}


def simulate(method, trial, mass, friction, config, stepper_factory=None):
    backend = cube_simple if method == "simple" else cube_mujoco
    model, state = backend.make_simulator([mass, friction], trial)
    if method == "simple" and stepper_factory is not None:
        state = stepper_factory(model, state)
    q, world_velocity = trial.initial_state()
    if method == "simple":
        rotation = Rotation.from_quat(q[3:])
        v = np.r_[rotation.inv().apply(world_velocity[:3]), rotation.inv().apply(world_velocity[3:])]
    else:
        model.opt.integrator = (mujoco.mjtIntegrator.mjINT_RK4 if method == "mujoco_rk4"
                                else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        if method == "mujoco_stiff":
            model.geom_solref[:, 0] = config["mujoco_stiff_timeconst"]
        if friction == 0:
            # condim=3 clamps zero coefficients to a small positive friction.
            model.geom_condim[:] = 1
        q, v = state.qpos.copy(), state.qvel.copy()
    poses, velocities, forces, counts = [q.copy()], [v.copy()], [], []
    started = time.perf_counter()
    for _ in range(round(trial.duration / trial.dt)):
        if method == "simple":
            rotation = Rotation.from_quat(q[3:])
            state.step(q, v, np.zeros(6), trial.dt)
            forces.append(rotation.apply(np.asarray(state.tau_constraints[:3])))
            counts.append(state.constraints_problem.getNumberOfContacts())
            q, v = state.qnew.copy(), state.vnew.copy()
        else:
            mujoco.mj_step(model, state)
            forces.append(state.qfrc_constraint[:3].copy())
            counts.append(state.ncon)
            q, v = state.qpos.copy(), state.qvel.copy()
        poses.append(q.copy()); velocities.append(v.copy())
    seconds = time.perf_counter() - started
    q, v, force, contacts = np.asarray(poses), np.asarray(velocities), np.asarray(forces), np.asarray(counts)
    if not np.isfinite(q).all() or not np.isfinite(v).all() or not np.isfinite(force).all():
        raise ValueError(f"Nonfinite state/force: {method}")
    columns = [3, 4, 5, 6] if method == "simple" else [4, 5, 6, 3]
    rotation = Rotation.from_quat(q[:, columns])
    linear = rotation.apply(v[:, :3]) if method == "simple" else v[:, :3]
    angular = rotation.apply(v[:, 3:])
    clearance = q[:, 2] - trial.side / 2 * np.abs(rotation.as_matrix()[:, 2]).sum(axis=1)
    inertia = mass * trial.side**2 / 6
    energy = .5 * mass * np.sum(linear**2, axis=1) + .5 * inertia * np.sum(angular**2, axis=1) - mass * trial.gravity_z * q[:, 2]
    return dict(t=np.arange(len(q)) * trial.dt, p=q[:, :3], v=linear, force=force,
                contacts=contacts, clearance=clearance, energy=energy, rotation=rotation, angular=angular,
                seconds=seconds, integration_stats=dict(getattr(state, "statistics", {})))


def metrics(data, trial, case, method, mass, friction):
    flight = data["contacts"] == 0
    air_force = float(np.abs(data["force"][flight]).max()) if flight.any() else 0.
    if air_force > 1e-10:
        raise ValueError(f"Nonzero solver force without contact: {case}, {method}")
    first = np.flatnonzero(data["contacts"])
    rotation_change = (data["rotation"][0].inv() * data["rotation"]).magnitude()
    row = dict(case=case, method=method, timestep_s=trial.dt, mass_kg=mass, friction=friction,
               max_penetration_mm=float(1000 * max(0., -data["clearance"].min())),
               final_clearance_mm=float(1000 * data["clearance"][-1]),
               final_x_m=float(data["p"][-1, 0]),
               final_speed_m_s=float(np.linalg.norm(data["v"][-1])),
               max_rotation_change_deg=float(np.rad2deg(rotation_change).max()),
               max_energy_above_initial_J=float(max(0., (data["energy"] - data["energy"][0]).max())),
               max_flight_force_N=air_force,
               first_contact_step_start_s=float(data["t"][first[0]]) if len(first) else None,
               max_contact_points=int(data["contacts"].max()), step_loop_seconds=data["seconds"])
    if case == "rest":
        row["late_mean_normal_force_N"] = float(data["force"][int(.8 * len(data["force"])):, 2].mean())
        row["support_force_error_pct"] = 100 * abs(row["late_mean_normal_force_N"] + mass * trial.gravity_z) / (-mass * trial.gravity_z)
    elif case == "frictionless_slide":
        row["max_horizontal_velocity_error_m_s"] = float(np.linalg.norm(data["v"][:, :2] - np.array(trial.initial_linear_velocity)[:2], axis=1).max())
    elif case == "coulomb_slide":
        speed = trial.initial_linear_velocity[0]
        ideal_stop = speed**2 / (2 * friction * -trial.gravity_z)
        row["ideal_rigid_stop_distance_m"] = ideal_stop
        row["stop_distance_error_mm"] = 1000 * abs(data["p"][-1, 0] - trial.initial_position[0] - ideal_stop)
        row["flat_slide_rotation_under_one_degree"] = bool(np.rad2deg(rotation_change).max() < 1)
    elif case == "normal_drop":
        impact = np.sqrt(2 * (trial.initial_position[2] - trial.side / 2) / -trial.gravity_z)
        row["ideal_rigid_impact_time_s"] = float(impact)
        row["impact_step_time_error_ms"] = 1000 * abs(row["first_contact_step_start_s"] - impact)
    return row


def ideal(case, trial, mass, friction, times):
    if case == "rest":
        return np.zeros_like(times)
    if case == "frictionless_slide":
        return np.full_like(times, trial.side / 2)
    if case == "coulomb_slide":
        speed = trial.initial_linear_velocity[0]
        moving = np.minimum(times, speed / (friction * -trial.gravity_z))
        return trial.initial_position[0] + speed * moving + .5 * friction * trial.gravity_z * moving**2
    if case == "normal_drop":
        return np.maximum(trial.side / 2, trial.initial_position[2] + .5 * trial.gravity_z * times**2)
    return None


def plots(config, rows, traces, trials, output):
    cases = list(config["cases"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    labels = {"rest":"Lowest-corner clearance [mm]", "frictionless_slide":"COM height [m]",
              "coulomb_slide":"World x position [m]", "normal_drop":"COM height [m]",
              "tilted_drop":"Kinetic + gravitational energy change [J]", "fast_toss":"Kinetic + gravitational energy change [J]"}
    for case, ax in zip(cases, axes.flat):
        for method, label in METHODS.items():
            a = traces[case, method]
            y = (1000 * a["clearance"] if case == "rest" else a["p"][:, 2] if case == "frictionless_slide"
                 else a["p"][:, 0] if case == "coulomb_slide" else a["p"][:, 2] if case == "normal_drop"
                 else a["energy"] - a["energy"][0])
            ax.plot(a["t"], y, label=label)
        reference = ideal(case, trials[case], config["mass"], config["cases"][case].get("friction",config["friction"]), a["t"])
        if reference is not None:
            ax.plot(a["t"], reference, "k--", label="Ideal rigid limit")
        else:
            ax.axhline(0, color="black", linestyle="--", label="Initial energy")
        ax.set(title=case, xlabel="Time [s]", ylabel=labels[case]); ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Native contact benchmarks | largest timestep | rigid limits are references, not real measurements")
    fig.savefig(output / "contact_motion.png", dpi=150); plt.close(fig)

    for field, filename, ylabel in (("max_penetration_mm", "penetration.png", "Maximum geometric penetration [mm]"),
                                    ("max_position_difference_finest_mm", "self_convergence.png", "Max position difference vs own finest run [mm]")):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        for case, ax in zip(cases, axes.flat):
            for method, label in METHODS.items():
                data = sorted([r for r in rows if r["case"] == case and r["method"] == method],key=lambda r:r["timestep_s"])
                ax.plot([1000*r["timestep_s"] for r in data], [r[field] for r in data], "o-", label=label)
            ticks = sorted(1000 * np.asarray(config["timesteps"]))
            ax.set_xscale("log");ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FixedFormatter([f"{x:g}" for x in ticks]));ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set(title=case, xlabel="Timestep [ms]", ylabel=ylabel);ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("Contact diagnostics | self-convergence is not physical ground truth")
        fig.savefig(output / filename, dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for case, ax in zip(("rest", "coulomb_slide", "normal_drop", "fast_toss"), axes.flat):
        for method, label in METHODS.items():
            a = traces[case, method]
            t = a["t"][1:] if method == "mujoco_rk4" else a["t"][:-1]
            line, = ax.plot(t, a["force"][:, 2], label=label)
            ax.plot(t, np.linalg.norm(a["force"][:, :2],axis=1), "--", color=line.get_color())
        ax.set_yscale("symlog",linthresh=1)
        ax.set(title=case,xlabel="Time [s]",ylabel="Solver force sample [N]");ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Solid: normal force; dashed: net tangential magnitude | RK4: final-stage samples, not impulse averages")
    fig.savefig(output / "contact_forces.png",dpi=150);plt.close(fig)



def zero_friction_probe(config, output):
    rows = []
    for dt in (max(config["timesteps"]), min(config["timesteps"])):
        for friction in (0., 1e-5, .001):
            trial = Trial(motion="toss",duration=.6,dt=dt,side=config["side"],gravity_z=config["gravity_z"],
                          initial_position=(0,0,config["side"]/2+1e-9), initial_orientation_deg=(0,0,0),
                          initial_linear_velocity=(1,0,0),initial_angular_velocity=(0,0,0))
            a = simulate("simple",trial,config["mass"],friction,config)
            rows.append(dict(timestep_s=dt,friction=friction,
                             max_com_height_m=float(a["p"][:,2].max()),
                             max_energy_above_initial_J=float(max(0.,(a["energy"]-a["energy"][0]).max())),
                             max_rotation_change_deg=float(np.rad2deg((a["rotation"][0].inv()*a["rotation"]).magnitude()).max())))
    with (output/"zero_friction_probe.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    config = yaml.safe_load((HERE / "contacts.yaml").read_text())
    output = HERE / "results/contacts";output.mkdir(parents=True,exist_ok=True)
    rows, traces, trials = [], {}, {}
    for case, specification in config["cases"].items():
        trajectories = {}
        for method in METHODS:
            for dt in sorted(config["timesteps"], reverse=True):
                if not np.isclose(specification["duration"] / dt, round(specification["duration"] / dt)):
                    raise ValueError("duration must be a whole number of steps")
                values = {k:v for k,v in specification.items() if k != "friction"}
                trial = Trial(motion="toss",side=config["side"],dt=dt,gravity_z=config["gravity_z"],
                              initial_orientation_deg=values.pop("initial_orientation_deg",[0,0,0]),
                              initial_linear_velocity=values.pop("initial_linear_velocity",[0,0,0]),
                              initial_angular_velocity=values.pop("initial_angular_velocity",[0,0,0]),**values)
                data = simulate(method,trial,config["mass"],specification.get("friction",config["friction"]),config)
                row = metrics(data,trial,case,method,config["mass"],specification.get("friction",config["friction"]))
                rows.append(row);trajectories[method,dt]=data
                if dt == max(config["timesteps"]): traces[case,method]=data;trials[case]=trial
        for row in [r for r in rows if r["case"] == case]:
            data=trajectories[row["method"],row["timestep_s"]]
            fine=trajectories[row["method"],min(config["timesteps"]) ]
            reference=np.column_stack([np.interp(data["t"],fine["t"],fine["p"][:,axis]) for axis in range(3)])
            row["max_position_difference_finest_mm"]=float(1000*np.linalg.norm(data["p"]-reference,axis=1).max())
            row["reference_timestep_s"]=min(config["timesteps"])
        print(f"Completed {case}: {len(METHODS)*len(config['timesteps'])} native runs",flush=True)
    with (output / "summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*rows)));writer.writeheader();writer.writerows(rows)
    (output/"config.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
    metadata=dict(simple_version=cube_simple.SIMULATOR_VERSION,mujoco_version=mujoco.__version__,
                  frictionless_mujoco="condim=1 for mu=0; positive-friction cases use condim=3.",
                  ground_truth="None for general contacts. Analytic rigid limits and same-method finest-step references are explicitly labelled.",
                  force_samples="RK4 forces are final-stage evaluations, not step-averaged impulses. Peak forces are not accuracy rankings.",
                  source_sha256={name:hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest() for name in ("SysID/scripts/models/cube_simple.py","SysID/scripts/models/cube_mujoco.py","SimulatorComparison/contact_benchmarks.py")})
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2))
    plots(config,rows,traces,trials,output)
    zero_friction_probe(config,output)
    print(f"Saved {len(rows)} contact runs and 4 figures to {output}",flush=True)


if __name__ == "__main__": main()
