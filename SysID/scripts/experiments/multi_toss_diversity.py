"""One shared friction from nested toss sets; fixed, disjoint motion validation."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import fit, load_data, residual, position_rmse_cm, orientation_rmse_deg
from experiments.common import save_json, read_sources, validation_plot, replay_contacts, force_check
from models import cube_simple
from task import observe_poses, orientation_error, trials_from_config
from utils import load_config, save_config, check_integration






def combine(output, members, sources, config):
    """Link existing observations. Each trial keeps its own supplied release state."""
    dataset = output / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    names, truth, states = [], {}, []
    fields = ("initial_position", "initial_orientation_deg", "initial_linear_velocity", "initial_angular_velocity")
    for i, member in enumerate(members):
        name = "train" if i == 0 else f"train_{i + 1}"
        names.append(name)
        source = Path(sources[member]["dataset"])
        original = (source / "train_observations.npz").resolve()
        target = dataset / f"{name}_observations.npz"
        if target.is_symlink():
            if target.resolve() != original: raise ValueError("Changed observation link")
        elif target.exists():
            raise ValueError("Expected a link to original observations")
        else:
            target.symlink_to(os.path.relpath(original, target.parent))
        with np.load(source / "truth.npz") as data:
            truth[name] = data["train"].copy()
        trial = load_data(original)["trial"]
        states.append({key: trial.to_dict()[key] for key in fields})
    np.savez(dataset / "truth.npz", mass=config["object"]["mass"], friction=config["object"]["friction"], **truth)
    config["trials"].pop("tosses", None)
    config["trials"]["initial_states"] = states
    trials_from_config(config)
    metadata = dict(simulator="simple", simulator_version=cube_simple.SIMULATOR_VERSION,
                    integration="rk4", trials=names, sources=[sources[m]["dataset"] for m in members])
    save_json(dataset / "dataset.json", metadata)
    save_config(dataset / "config.yaml", config)
    return dataset




def run_job(job):
    settings, group, seed = job
    members = settings["groups"][group]
    output = Path(settings["output"]) / group / f"noise_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "metrics.json"
    if marker.exists(): return json.loads(marker.read_text())
    started = time.perf_counter()
    sources = read_sources(settings, seed)
    first = sources[members[0]]
    config = load_config(Path(first["fit_folder"]) / "fit_config.yaml")
    options = config["estimation"]
    if (config.get("simple_integration") != "rk4" or options["optimizer"] != "cem"
            or options["max_evaluations"] != settings["max_evaluations"]
            or options["seed"] != settings["optimizer_seed"] or options.get("release_state_frames") is not None):
        raise ValueError("Expected the unchanged CEM supplied-state baseline")
    seeds = []
    for case, source in sources.items():
        folder = Path(source["dataset"])
        other = load_config(folder / "config.yaml")
        metadata = json.loads((folder / "dataset.json").read_text())
        check_integration(config, metadata)
        if metadata["simulator_version"] != cube_simple.SIMULATOR_VERSION: raise ValueError("Simulator version changed")
        for key in ("object", "simulation", "simulator"):
            if other[key] != config[key]: raise ValueError(f"Inconsistent {key} for {case}")
        if {k:v for k,v in other["observations"].items() if k != "seed"} != {k:v for k,v in config["observations"].items() if k != "seed"}:
            raise ValueError("Different observation model")
        seeds.append(other["observations"]["seed"])
    if len(set(seeds)) != len(seeds): raise ValueError("Cases must have independent observation noise streams")
    def simulate(trial, parameters=None, record_forces=False):
        return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
    reused = len(members) == 1
    print(f"Starting {group}, noise {seed}, {'reuse single fit' if reused else 'new shared-friction fit'}", flush=True)
    if reused:
        dataset, fit_folder = Path(first["dataset"]), Path(first["fit_folder"])
        summary = json.loads((fit_folder / "summary.json").read_text())
    else:
        dataset = combine(output, members, sources, config)
        fit_folder = output / "cem"
        summary = fit(config, simulate, cube_simple.SIMULATOR_VERSION, dataset=dataset, result_output=fit_folder, plots=True)
    if summary["fitted_parameters"] != ["friction"] or "release_states" in summary: raise ValueError("Unexpected fitted states/parameters")
    mass, mu = summary["estimated"]["mass_kg"], summary["estimated"]["friction"]
    true_mu = config["object"]["friction"]
    train_cost, true_cost = 0., 0.
    pose_count = 0
    for member in members:
        data = load_data(Path(sources[member]["dataset"]) / "train_observations.npz")
        for value, is_true in ((mu, False), (true_mu, True)):
            r = residual([mass, value], data, {}, simulate)
            if is_true: true_cost += .5 * float(r @ r)
            else: train_cost += .5 * float(r @ r)
        pose_count += len(data["times"])
    np.testing.assert_allclose(train_cost, summary["objective_cost"], rtol=1e-10)
    validation = []
    predictions = {}
    for case, role in settings["validation"].items():
        source = Path(sources[case]["dataset"])
        data = load_data(source / "train_observations.npz")
        with np.load(source / "truth.npz") as saved: truth = saved["train"].copy()
        fitted = replay_contacts(data["trial"], [mass, mu], config)
        clean = replay_contacts(data["trial"], [config["object"]["mass"], true_mu], config)
        predicted = observe_poses(fitted, data["times"], "simple")
        np.testing.assert_allclose(observe_poses(clean, data["times"], "simple"), truth, atol=1e-12, rtol=1e-12)
        validation.append(dict(case=case, role=role,
            position_rmse_clean_cm=position_rmse_cm(predicted[:, :3], truth[:, :3]),
            orientation_rmse_clean_deg=orientation_rmse_deg(predicted[:, 3:], truth[:, 3:]),
            position_rmse_observed_cm=position_rmse_cm(predicted[:, :3], data["positions"]),
            orientation_rmse_observed_deg=orientation_rmse_deg(predicted[:, 3:], data["orientations"]),
            fitted_contact_check=force_check(fitted), truth_contact_check=force_check(clean)))
        predictions.update({f"{case}_poses": predicted, f"{case}_times": data["times"],
            f"{case}_force_times": fitted["t"][:-1], f"{case}_contact_forces_world": fitted["contact_forces_world"],
            f"{case}_contact_count": fitted["contact_count"]})
        validation_plot(output, case, data, predicted, truth, fitted, clean)
    np.savez(output / "validation_predictions.npz", **predictions)
    row = dict(group=group, noise_seed=seed, training_members=members, training_tosses=len(members),
        reused=reused, fit_folder=str(fit_folder), estimated_friction=mu, friction_absolute_error=abs(mu-true_mu),
        objective_cost=train_cost, cost_per_observed_pose=train_cost/pose_count,
        true_friction_cost=true_cost, known_feasible_cost_gap=max(0., train_cost-true_cost),
        cost_ratio_to_true=train_cost/true_cost, evaluations=summary["parameter_evaluations"],
        training_rollouts=summary["actual_training_rollouts"], fitting_seconds=summary["fitting_seconds"],
        new_job_seconds=time.perf_counter()-started, validation=validation)
    save_json(marker, row)
    return row


def write_results(output, rows, settings):
    order = list(settings["groups"])
    rows = sorted(rows, key=lambda r:(order.index(r["group"]), r["noise_seed"]))
    for filename, records in (("results.csv", [{k:v for k,v in r.items() if k != "validation"} for r in rows]),
        ("validation.csv", [dict(group=r["group"], noise_seed=r["noise_seed"], **v) for r in rows for v in r["validation"]])):
        with (output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for seed in settings["observation_seeds"]:
        group = [r for r in rows if r["noise_seed"] == seed]
        x = [r["training_tosses"] for r in group]
        axes[0].plot(x, [r["estimated_friction"] for r in group], "o-", label=f"Noise {seed}")
        for role, style in (("representative", "-"), ("stress", "--")):
            axes[1].plot(x, [np.mean([v["position_rmse_clean_cm"] for v in r["validation"] if v["role"] == role]) for r in group],
                         "o"+style, label=f"{role}, noise {seed}")
        axes[2].plot(x, [r["fitting_seconds"] for r in group], "o-", label=f"Noise {seed}")
    axes[0].axhline(.5, color="black", linestyle=":", label="True friction")
    for ax, label in zip(axes, ("Estimated shared friction", "Mean withheld position RMSE [cm]", "Fit time [s]")):
        ax.set_xticks([1,2,3]); ax.set_xlabel("Training tosses (nested sets)"); ax.set_ylabel(label); ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.suptitle("Shared friction | fixed 300-candidate CEM | supplied initial states")
    fig.savefig(output / "summary.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    labels = [f"{r['group']} / noise {r['noise_seed']}" for r in rows]
    cases = list(settings["validation"])
    for ax, key, title in zip(axes, ("position_rmse_clean_cm", "orientation_rmse_clean_deg"), ("Position RMSE [cm]", "Orientation RMSE [deg]")):
        matrix = np.array([[next(v[key] for v in r["validation"] if v["case"] == c) for c in cases] for r in rows])
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        for i,j in np.ndindex(matrix.shape): ax.text(j,i,f"{matrix[i,j]:.3g}",ha="center",va="center",color="white" if matrix[i,j] < .5*np.max(matrix) else "black", fontsize=8)
        ax.set_xticks(range(len(cases)), cases, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), labels, fontsize=8); ax.set_title(title); fig.colorbar(im, ax=ax)
    fig.suptitle("Same five withheld motions for every training group | errors vs clean truth")
    fig.savefig(output / "validation.png", dpi=160); plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml"))
    groups = list(settings["groups"].values())
    for i, members in enumerate(groups):
        if len(set(members)) != len(members) or (i and members[:-1] != groups[i-1]): raise ValueError("Use nested training sets")
        if set(members) & set(settings["validation"]): raise ValueError("Training/validation leakage")
    output = Path(settings["output"]); output.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), Path(__file__).with_suffix(".yaml"), SCRIPTS/"cube_sysid.py", SCRIPTS/"task.py",
             SCRIPTS/"optimizers.py", SCRIPTS/"utils.py", SCRIPTS/"models/cube_simple.py", SCRIPTS/"models/free_motion.py",
             SCRIPTS/"experiments/common.py"]
    for seed in settings["observation_seeds"]:
        for source in read_sources(settings, seed).values():
            files += [Path(source["dataset"])/name for name in ("config.yaml", "dataset.json", "truth.npz", "train_observations.npz")]
            files += [Path(source["fit_folder"])/name for name in ("fit_config.yaml", "summary.json")]
        files += list((Path(settings["source"])).glob(f"*/noise_{seed}/metrics.json"))
    manifest = dict(settings=settings, simulator_version=cube_simple.SIMULATOR_VERSION,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    marker = output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest: raise ValueError("Inputs changed; use a new output folder")
    save_json(marker, manifest); save_config(output/"config.yaml", settings)
    jobs = [(settings, group, seed) for group in settings["groups"] for seed in settings["observation_seeds"]]
    rows = []
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=settings["workers"], mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result(); rows.append(row); write_results(output, rows, settings)
            print(f"Completed {len(rows)}/{len(jobs)}: {row['group']}, noise {row['noise_seed']}, friction={row['estimated_friction']:.6f}", flush=True)
    text = "# Diverse multi-toss validation\n\nOne shared friction, supplied per-toss initial states, mass fixed. "
    text += "Existing stage 9 observations are linked, never regenerated. Nested training sets are declared in config.yaml. "
    text += "The same five withheld motions never enter fitting or selection. Two noise draws and one optimizer seed are limited diagnostics.\n\n"
    text += "CEM settings and 300 candidate cap are unchanged. A candidate simulates every training toss, so rollout count and runtime grow with the training set. "
    text += "Single-toss fits are reused and replay-checked; their runtimes are historical. New fits run two at a time. "
    text += "All fits use the same stacked, noise-weighted position and relative-orientation residuals; cost is half their squared norm. "
    text += "Raw costs across different dataset sizes are not directly comparable; results.csv also reports cost per observed pose.\n\n"
    text += "summary.png: friction, representative/stress validation position errors, runtime. validation.png/csv: each withheld motion including low-motion check. "
    text += "Each group/noise folder contains withheld position/orientation/velocity/contact-force plots and prediction arrays. "
    text += "Flight contact forces are checked using actual active-contact counts for fitted and true simulations. "
    text += "Ground-truth replay must reproduce saved clean poses. All errors are same-simulator, with supplied release states; no real-video or online claim.\n"
    (output/"README.md").write_text(text)
    print(f"Done: {output}", flush=True)


if __name__ == "__main__":
    main()
