"""Compare known and pose-estimated release states with the same CEM budget."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import fit, load_data, residual, position_rmse_cm, orientation_rmse_deg
from models import cube_simple
from release_state import estimate_release
from utils import load_config


def write_results(output, rows):
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = list(dict.fromkeys(f"{r['motion']}\nnoise {r['noise_seed']}" for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for mode, offset in (("known_release", -.12), ("estimated_release", .12)):
        group = [r for r in rows if r["initialization"] == mode]
        x = [labels.index(f"{r['motion']}\nnoise {r['noise_seed']}") + offset for r in group]
        for ax, key in zip(axes, ("estimated_friction", "position_rmse_clean_cm")):
            ax.scatter(x, [r[key] for r in group], label=mode.replace("_", " "))
            ax.set_xticks(range(len(labels)), labels, fontsize=8)
            ax.grid(alpha=.2)
    axes[0].axhline(.5, color="black", linestyle=":", label="True friction")
    axes[0].set_ylabel("Estimated friction")
    axes[1].set_ylabel("Position RMSE vs clean trajectory [cm]")
    axes[0].legend(fontsize=8)
    fig.suptitle("Release-state estimation | same observations, CEM budget and search seed")
    fig.savefig(output / "summary.png", dpi=160)
    plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml"))
    baseline, refinement, output = map(Path, (settings["baseline"], settings["refinement"], settings["output"]))
    budget = load_config(refinement / "selected.yaml")["max_evaluations"]
    original = json.loads((baseline / "manifest.json").read_text())
    for name in ("task.py", "optimizers.py", "models/cube_simple.py", "models/free_motion.py"):
        if hashlib.sha256((SCRIPTS/name).read_bytes()).hexdigest() != original["source_sha256"][name]:
            raise ValueError("Physics, trials or optimizer changed since baseline.")
    names = ("cube_sysid.py", "utils.py", "task.py", "optimizers.py", "release_state.py",
             "models/cube_simple.py", "models/free_motion.py", "experiments/archive/release_states.py")
    files = [SCRIPTS/name for name in names] + [refinement / "selected.yaml"]
    for motion in settings["motions"]:
        for noise in settings["observation_seeds"]:
            case = baseline / motion / f"noise_{noise}"
            files += list((case / "dataset").glob("*"))
            files += [case / "cem/fit_config.yaml"]
    signature = dict(settings=settings, budget=budget, simple_version=cube_simple.SIMULATOR_VERSION,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()})
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError("Inputs changed; use a new output folder.")
    marker.write_text(json.dumps(signature, indent=2))
    rows = []
    for motion in settings["motions"]:
        for noise in settings["observation_seeds"]:
            case = baseline / motion / f"noise_{noise}"
            train = load_data(case / "dataset/train_observations.npz")
            state, diagnostics = estimate_release(train["times"], train["positions"], train["orientations"],
                train["trial"].gravity_z, train["trial"].side, settings["release_state_frames"])
            q0, v0 = train["trial"].initial_state()  # Evaluation only, after estimation.
            errors = dict(position_error_cm=float(100*np.linalg.norm(np.array(state["initial_position"])-q0[:3])),
                orientation_error_deg=float(np.rad2deg((Rotation.from_quat(q0[3:]).inv()*Rotation.from_euler("xyz",state["initial_orientation_deg"],degrees=True)).magnitude())),
                linear_velocity_error_m_s=float(np.linalg.norm(np.array(state["initial_linear_velocity"])-v0[:3])),
                angular_velocity_error_rad_s=float(np.linalg.norm(np.array(state["initial_angular_velocity"])-v0[3:])))
            case_output = output / motion / f"noise_{noise}"
            case_output.mkdir(parents=True, exist_ok=True)
            (case_output / "release_state.json").write_text(json.dumps(dict(state=state, diagnostics=diagnostics, evaluation_errors=errors),indent=2))
            for mode in ("known_release", "estimated_release"):
                folder = case_output / mode
                completed = folder / "metrics.json"
                if completed.exists():
                    row = json.loads(completed.read_text())
                else:
                    config = load_config(case / "cem/fit_config.yaml")
                    config["estimation"].update(max_evaluations=budget, seed=settings["optimizer_seed"])
                    config["estimation"].pop("release_state_frames", None)
                    if mode == "estimated_release":
                        config["estimation"]["release_state_frames"] = settings["release_state_frames"]
                    reused = mode == "known_release" and motion == "fast_flip" and settings["optimizer_seed"] == 0
                    if reused:
                        phase = "comparison" if noise == 10 else "validation"
                        fit_folder = refinement / phase / f"noise_{noise}" / f"evaluations_{budget}" / "seed_0/cem"
                        summary = json.loads((fit_folder / "summary.json").read_text())
                        control = load_config(fit_folder / "fit_config.yaml")
                        if (control["estimation"]["max_evaluations"] != budget
                                or control["estimation"]["cem"] != config["estimation"]["cem"]):
                            raise ValueError("Control does not match the selected CEM settings.")
                        seconds = json.loads((fit_folder.parent / "metrics.json").read_text())["total_seconds"]
                    else:
                        fit_folder = folder / "cem"
                        print(f"Starting {motion}, noise {noise}, {mode}", flush=True)
                        def simulate(trial, parameters=None, record_forces=False):
                            return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
                        started = time.perf_counter()
                        summary = fit(config, simulate, cube_simple.SIMULATOR_VERSION,
                                      dataset=case / "dataset", result_output=fit_folder, plots=True)
                        seconds = time.perf_counter()-started
                    with np.load(fit_folder / "fit_predictions.npz") as saved:
                        prediction = saved["train_estimated"].copy()
                    with np.load(case / "dataset/truth.npz") as saved:
                        clean = saved["train"].copy()
                    diagnostic_train = dict(train)
                    if mode == "estimated_release":
                        diagnostic_train["trial"] = replace(train["trial"], **state)
                    diagnostic = residual([config["object"]["mass"],.5], diagnostic_train, {},
                        lambda trial, parameters: cube_simple.rollout(trial,parameters,config))
                    true_cost = .5*float(diagnostic@diagnostic)
                    estimate = summary["estimated"]["friction"]
                    row = dict(motion=motion, noise_seed=noise, initialization=mode,
                        reused_control=reused, fit_folder=str(fit_folder), estimated_friction=estimate,
                        friction_absolute_error=abs(estimate-.5), objective_cost=summary["objective_cost"],
                        true_friction_cost_fixed_release=true_cost, cost_ratio_to_true_fixed_release=summary["objective_cost"]/true_cost,
                        position_rmse_clean_cm=position_rmse_cm(prediction[:,:3],clean[:,:3]),
                        orientation_rmse_clean_deg=orientation_rmse_deg(prediction[:,3:],clean[:,3:]),
                        position_rmse_observations_cm=summary["observed_position_rmse_cm"]["estimated"],
                        orientation_rmse_observations_deg=summary["observed_orientation_rmse_deg"]["estimated"],
                        fitting_seconds=summary["fitting_seconds"], initialization_seconds=summary.get("initialization_seconds",0.),
                        measured_seconds=seconds, evaluations=summary["parameter_evaluations"])
                    folder.mkdir(parents=True, exist_ok=True)
                    completed.write_text(json.dumps(row,indent=2))
                rows.append(row)
                write_results(output,rows)
                print(f"{motion}, noise {noise}, {mode}: friction={row['estimated_friction']:.6f}",flush=True)
    (output / "README.md").write_text(
        "# Release-state estimation\n\nKnown and estimated initialization use identical noisy observations, CEM population 64, "
        f"elite fraction 0.25, search seed {settings['optimizer_seed']} and budget {budget}. Matching fast-flip controls are reused; "
        "slow-flip controls are rerun at the same budget. Original datasets/results are unchanged.\n\n"
        f"The first {settings['release_state_frames']} noisy airborne poses estimate position, orientation and world linear/angular velocity. "
        "Translation uses known gravity; orientation fits constant world angular velocity, appropriate for this uniform isolated cube. "
        "True release states are accessed only for evaluation, never for initialization. No analytic trajectory is inserted into SIMPLE.\n\n"
        "Assumptions: known release time (first observation is t=0), airborne initialization window, known geometry/gravity, "
        "and inter-frame rotation below 180 degrees. Pose tracking is assumed to resolve cube symmetry. "
        "This is two-stage point estimation: release states are fixed during friction fitting; uncertainty is not propagated or jointly refined.\n\n"
        "See results.csv, summary.png and per-case release_state.json. New fits include pose/velocity/contact-force and friction plots. "
        "fit_folder points to reused control plots where applicable. Lower cost at a biased friction can compensate for initialization error; "
        "the true-friction cost is evaluated with the same fixed release state as each fit. Rerunning skips completed cases.\n")
    print(f"Done: {output}",flush=True)


if __name__ == "__main__":
    main()
