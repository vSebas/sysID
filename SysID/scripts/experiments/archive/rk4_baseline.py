"""Small CEM baseline with RK4 free motion and native SIMPLE contact steps."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import copy
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
import matplotlib.pyplot as plt
import numpy as np
from cube_sysid import generate, fit, load_data, position_rmse_cm, orientation_rmse_deg
from models import cube_simple
from task import orientation_error
from utils import load_config, save_config


def write_results(output, records):
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for motion in dict.fromkeys(r["motion"] for r in records):
        rows = [r for r in records if r["motion"] == motion]
        for ax, key in zip(axes, ("friction_absolute_error", "fitting_seconds")):
            ax.plot([r["noise_seed"] for r in rows], [r[key] for r in rows], "o-", label=motion)
            ax.set_xlabel("Observation-noise realization ID")
            ax.set_xticks([r["noise_seed"] for r in rows])
            ax.grid(alpha=.2)
    axes[0].set_ylabel("Absolute friction error")
    axes[1].set_ylabel("Fitting time [s], excluding plots")
    axes[0].legend()
    fig.suptitle("CEM | SIMPLE RK4 flight / native contact | true friction 0.5")
    fig.savefig(output / "summary.png", dpi=160)
    plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml"))
    output = Path(settings["output"])
    selected = load_config(settings["selected_settings"])["cem"][0]
    base = load_config()
    base.update(simulator="simple", simple_integration="rk4")
    base["object"].update(mass=1., friction=.5)
    base["simulation"].update(dt=.001, duration=2.)
    base["observations"].update(hz=30., noise_cm=.5, noise_deg=3.)
    base["estimation"].update(optimizer="cem", max_evaluations=settings["max_evaluations"],
                              strict_budget=True, seed=settings["optimizer_seed"],
                              cem={k:v for k,v in selected.items() if k != "name"})
    sources = [Path(__file__), Path(__file__).with_suffix(".yaml")] + [SCRIPTS / p for p in
               ("cube_sysid.py", "optimizers.py", "task.py", "utils.py", "models/cube_simple.py", "models/free_motion.py")]
    manifest = dict(settings=settings, base=base, selected_cem=selected,
                    source_sha256={str(p.relative_to(SCRIPTS)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    versions={p:version(p) for p in ("numpy", "scipy", "matplotlib")},
                    simple_version=cube_simple.SIMULATOR_VERSION)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise ValueError("Code/settings changed; use a new output folder.")
    marker.write_text(json.dumps(manifest, indent=2))
    save_config(output / "config.yaml", base)
    records = []
    for motion in settings["motions"]:
        for noise in settings["observation_seeds"]:
            folder = output / motion / f"noise_{noise}"
            completed = folder / "metrics.json"
            if completed.exists():
                record = json.loads(completed.read_text())
                print(f"Already complete: {motion}, noise {noise}", flush=True)
            else:
                config = copy.deepcopy(base)
                config["trials"].pop("initial_states", None)
                config["trials"].update(motion="toss", tosses=[motion])
                motion_id = int.from_bytes(hashlib.sha256(motion.encode()).digest()[:4], "little")
                config["observations"]["seed"] = int(np.random.SeedSequence([noise, motion_id]).generate_state(1)[0])
                def simulate(trial, parameters=None, record_forces=False):
                    return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
                print(f"Starting {motion}, noise {noise}", flush=True)
                started = time.perf_counter()
                dataset = folder / "dataset"
                generate(config, simulate, cube_simple.SIMULATOR_VERSION, output=dataset)
                summary = fit(config, simulate, cube_simple.SIMULATOR_VERSION,
                              dataset=dataset, result_output=folder / "cem", plots=True)
                total_seconds = time.perf_counter() - started
                train = load_data(dataset / "train_observations.npz")
                with np.load(dataset / "truth.npz") as saved:
                    truth = saved["train"].copy()
                with np.load(folder / "cem/fit_predictions.npz") as saved:
                    prediction = saved["train_estimated"].copy()
                true_residual = np.column_stack(((truth[:,:3]-train["positions"])/train["sigma"],
                    orientation_error(truth[:,3:], train["orientations"])/train["sigma_orientation"])).ravel()
                true_cost = .5 * float(true_residual @ true_residual)
                estimate = summary["estimated"]["friction"]
                record = dict(motion=motion, noise_seed=noise, observation_rng_seed=config["observations"]["seed"],
                    estimated_friction=estimate, friction_absolute_error=abs(estimate-.5),
                    position_rmse_observations_cm=summary["observed_position_rmse_cm"]["estimated"],
                    orientation_rmse_observations_deg=summary["observed_orientation_rmse_deg"]["estimated"],
                    position_rmse_clean_cm=position_rmse_cm(prediction[:,:3],truth[:,:3]),
                    orientation_rmse_clean_deg=orientation_rmse_deg(prediction[:,3:],truth[:,3:]),
                    fitting_seconds=summary["fitting_seconds"], job_seconds_including_plots=total_seconds,
                    evaluations=summary["parameter_evaluations"], objective_cost=summary["objective_cost"],
                    objective_at_true_friction=true_cost, cost_ratio_to_true=summary["objective_cost"]/true_cost)
                completed.write_text(json.dumps(record, indent=2))
            records.append(record)
            write_results(output, records)
            print(json.dumps(record), flush=True)
    text = "# RK4 CEM baseline\n\nSix separate fits: slow/fast flips, noise IDs 10/11/12, optimizer seed 0. "
    text += "Mass 1 kg is known, true friction 0.5, dt 1 ms, duration 2 s, 30 Hz observations. "
    text += "Position noise is 5 mm per coordinate and orientation noise is 3 degrees per local rotvec component. "
    text += "Release states are supplied ground truth for this baseline. CEM reuses population 64, elite fraction 0.25, "
    text += "and up to 100 distinct candidate evaluations. Every candidate uses RK4 flight/native SIMPLE contact.\n\n"
    text += "| Motion | Mean absolute friction error | Range of estimates | Mean fit time |\n|---|---:|---:|---:|\n"
    for motion in settings["motions"]:
        rows = [r for r in records if r["motion"] == motion]
        estimates = [r["estimated_friction"] for r in rows]
        text += f"| {motion} | {np.mean([r['friction_absolute_error'] for r in rows]):.6f} | {min(estimates):.6f}?{max(estimates):.6f} | {np.mean([r['fitting_seconds'] for r in rows]):.2f} s |\n"
    text += "\n`results.csv` contains every run, clean/noisy pose errors, cost at true friction and measured timing. "
    text += "`summary.png` shows friction error and fitting time. Each run's `cem/` contains pose/velocity/contact-force "
    text += "and friction-convergence plots. Fit time excludes plot writing; total job time includes dataset generation and plots.\n\n"
    text += "This is same-simulator identification with known release states. It does not establish robustness to "
    text += "simulator mismatch or online latency. Historical native runs used different noise settings, so they are not "
    text += "a matched control for attributing parameter-estimation changes to RK4. Old results were not modified.\n"
    (output / "README.md").write_text(text)
    print(f"Completed {len(records)} fits: {output}", flush=True)


if __name__ == "__main__":
    main()
