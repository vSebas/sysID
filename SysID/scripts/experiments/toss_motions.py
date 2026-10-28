"""Tune four optimizers, then compare toss motions; settings in toss_motions.yaml."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import copy
import csv
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import numpy as np
from cube_sysid import generate, fit, load_data, position_rmse_cm, orientation_rmse_deg
from task import observe_poses, orientation_error
from utils import load_config, save_config
import matplotlib.pyplot as plt

TUNING = "1 - HYPERPARAM TUNING"
COMPARISON = "2 - MOTION COMPARISON"


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def write_csv(path, records):
    if records:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*records)))
            writer.writeheader()
            writer.writerows(records)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_case(root, reference, motion, seed, base, checksums):
    """Reuse saved observations, or add fresh noise without rerunning physics."""
    target = root / "DATASETS" / motion / f"noise_{seed}"
    if not target.exists():
        original = reference / motion / f"noise_{seed}" / "dataset/toss/friction_0.5"
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.exists():
            target.symlink_to(os.path.relpath(original, target.parent), target_is_directory=True)
        else:
            original = reference / motion / "noise_0/dataset/toss/friction_0.5"
            config = load_config(original / "config.yaml")
            # A replicate ID is shared across motions, but measurement noise is not.
            motion_id = int.from_bytes(hashlib.sha256(motion.encode()).digest()[:4], "little")
            config["observations"]["seed"] = int(
                np.random.SeedSequence([seed, motion_id]).generate_state(1)[0])
            with np.load(original / "train_truth_trajectory.npz") as data:
                trajectory = {name: data[name].copy() for name in data.files}
            generate(config, lambda trial: trajectory, "saved SIMPLE trajectory", output=target)
    for name in ("dataset.json", "config.yaml", "train_observations.npz",
                 "train_truth_trajectory.npz", "truth.npz"):
        path = target / name
        key = str(path.relative_to(root))
        fingerprint = digest(path)
        if key in checksums and checksums[key] != fingerprint:
            raise ValueError(f"Dataset changed: {path}")
        checksums[key] = fingerprint
    saved = load_config(target / "config.yaml")
    for key in ("side", "mass", "friction"):
        if saved["object"][key] != base["object"][key]:
            raise ValueError(f"Saved object setting differs: {key}")
    if saved["simulation"] != base["simulation"] or saved["simulator"] != "simple":
        raise ValueError("Use the saved SIMPLE simulation settings.")
    for key in ("hz", "noise_cm", "noise_deg"):
        if saved["observations"][key] != base["observations"][key]:
            raise ValueError(f"Saved observation setting differs: {key}")
    return target


def freeze(root, suite, base):
    """Keep resumable runs tied to one implementation and configuration."""
    manifest = root / "manifest.json"
    source = root / "source"
    paths = list(SCRIPTS.glob("*.py")) + list((SCRIPTS / "models").glob("*.py"))
    paths += [SCRIPTS / "config.yaml", Path(__file__).resolve(),
              Path(__file__).with_suffix(".yaml"), Path(__file__).with_name("view_toss_motions.py")]
    current = {str(p.relative_to(SCRIPTS)): digest(p) for p in paths}
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        layout_path = root / "layout.json"
        layout = json.loads(layout_path.read_text()) if layout_path.exists() else None
        if layout and layout["original_manifest_sha256"] != digest(manifest):
            raise ValueError("Original experiment manifest changed.")
        expected = layout["source_sha256"] if layout else saved["source_sha256"]
        if saved["suite"] != suite or expected != current:
            raise ValueError("Settings/code changed. Use a new output folder, or restore the saved settings to resume.")
        for name, fingerprint in saved["source_sha256"].items():
            if digest(source / name) != fingerprint:
                raise ValueError(f"Frozen source changed: {name}")
        snapshot = root / "source_layout" if layout else source
        for name, fingerprint in current.items():
            if digest(snapshot / name) != fingerprint:
                raise ValueError(f"Source snapshot changed: {name}")
    else:
        source.mkdir(exist_ok=True)
        for path in paths:
            target = source / path.relative_to(SCRIPTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        save_json(manifest, {"suite": suite, "base": base, "source_sha256": current,
                            "versions": {name: version(name) for name in
                                         ("numpy", "scipy", "cma", "scikit-optimize")}})
    return source


def jobs(root, reference, suite, base, phase, settings, checksums):
    stage = suite[phase]
    motions = stage.get("motions", suite["motions"])
    result = []
    for motion in motions:
        for noise in stage["observation_seeds"]:
            dataset = prepare_case(root, reference, motion, noise, base, checksums)
            for method, configurations in settings.items():
                seeds = stage["optimizer_seeds"][:1] if method == "least_squares" else stage["optimizer_seeds"]
                for parameters in configurations:
                    for seed in seeds:
                        output = (root / (TUNING if phase == "tuning" else COMPARISON) /
                                  method / parameters["name"] / motion / f"noise_{noise}" / f"seed_{seed}")
                        config = load_config(dataset / "config.yaml")
                        config["estimation"] = copy.deepcopy(base["estimation"])
                        specific = {k: v for k, v in parameters.items() if k not in ("name", "initial_friction")}
                        config["estimation"].update(
                            optimizer=method, max_evaluations=suite["max_evaluations"],
                            strict_budget=True, seed=seed,
                            initial_friction=parameters.get("initial_friction", base["estimation"]["initial_friction"]))
                        config["estimation"][method] = specific
                        context = dict(method=method, setting=parameters["name"], motion=motion,
                                       observation_seed=noise, optimizer_seed=seed,
                                       candidate_budget=suite["max_evaluations"])
                        result.append(dict(config=config, dataset=str(dataset), output=str(output),
                                           validation=str(root / "DATASETS/validation.npz"), context=context))
    save_json(root / "DATASETS/checksums.json", checksums)
    return result


def worker(job):
    config, output = job["config"], Path(job["output"])
    module = importlib.import_module("models.cube_simple")
    def simulate(trial, parameters=None, record_forces=False):
        return module.rollout(trial, parameters, config, record_forces=record_forces)
    started = time.perf_counter()
    summary = fit(config, simulate, module.SIMULATOR_VERSION, dataset=job["dataset"],
                  plots=False, result_output=output)
    if summary["parameter_evaluations"] > job["context"]["candidate_budget"]:
        raise RuntimeError("Distinct evaluations exceeded the shared allowance.")
    from task import Trial
    with np.load(job["validation"]) as data:
        trial = Trial.from_dict(json.loads(data["trial_json"].item()))
        times, truth = data["times"].copy(), data["poses"].copy()
    estimate = summary["estimated"]
    prediction = observe_poses(simulate(trial, [estimate["mass_kg"], estimate["friction"]]), times, "simple")
    metrics = dict(job["context"], status="completed", estimated_friction=estimate["friction"],
                   friction_error=abs(estimate["friction"] - .5),
                   objective_cost=summary["objective_cost"],
                   evaluations=summary["parameter_evaluations"],
                   optimizer_success=summary["optimizer_success"],
                   termination=summary["optimizer_message"],
                   fitting_seconds=summary["fitting_seconds"],
                   validation_position_cm=position_rmse_cm(prediction[:, :3], truth[:, :3]),
                   validation_orientation_deg=orientation_rmse_deg(prediction[:, 3:], truth[:, 3:]),
                   wall_seconds=time.perf_counter() - started)
    save_json(output / "metrics.json", metrics)


def run_jobs(job_list, stage, source, minutes, timeout_minutes):
    deadline = time.monotonic() + minutes * 60
    records = []
    for index, job in enumerate(job_list, 1):
        output = Path(job["output"])
        marker = output / "metrics.json"
        existing = json.loads(marker.read_text()) if marker.exists() else {}
        if existing.get("status") != "completed":
            remaining = deadline - time.monotonic()
            if remaining <= 1:
                print(f"{stage.name}: time cap reached. Run the same command to resume.", flush=True)
                write_csv(stage / "results.csv", records)
                return False, records
            output.mkdir(parents=True, exist_ok=True)
            save_json(output / "job.json", job)
            print(f"{stage.name} [{index}/{len(job_list)}] {job['context']}", flush=True)
            environment = dict(os.environ, SYSID_TOSS_JOB=str(output / "job.json"))
            try:
                with (output / "run.log").open("w") as log:
                    runner = source / "experiments/toss_motions.py"
                    if not runner.exists():  # Existing runs retain their original frozen layout.
                        runner = source / "toss_motions.py"
                    run = subprocess.run([sys.executable, "-u", str(runner)],
                                         cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=min(remaining, timeout_minutes * 60))
                status = "failed" if run.returncode else "completed"
            except subprocess.TimeoutExpired:
                status = "timeout"
            if status != "completed" or not marker.exists():
                save_json(marker, dict(job["context"], status=status if status != "completed" else "failed"))
            existing = json.loads(marker.read_text())
        records.append(existing)
        write_csv(stage / "results.csv", records)
    return True, records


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


def plot_comparison(stage, records, motions):
    good = [r for r in records if r["status"] == "completed"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for method in dict.fromkeys(r["method"] for r in good):
        for ax, field in zip(axes, ("friction_error", "validation_position_cm", "wall_seconds")):
            values = [[r[field] for r in good if r["method"] == method and r["motion"] == motion]
                      for motion in motions]
            ax.plot(motions, [statistics.median(v) if v else np.nan for v in values], "o-", label=method)
    for ax, title in zip(axes, ("Absolute friction error", "Independent-throw RMSE [cm]", "Fit + validation time [s]")):
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(stage / "summary.png", dpi=180)
    plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    suite, base = load_config(Path(__file__).with_suffix(".yaml")), load_config()
    base["simulator"], base["trials"]["motion"], base["object"]["friction"] = "simple", "toss", .5
    methods = {"least_squares", "cem", "cma_es", "bo"}
    if set(suite["tuning"]["settings"]) != methods:
        raise ValueError("Include all four optimizers in tuning.")
    if set(suite["tuning"]["observation_seeds"]) & set(suite["comparison"]["observation_seeds"]):
        raise ValueError("Tuning and evaluation noise seeds must be disjoint.")
    root, reference = Path(suite["output"]).resolve(), Path(suite["reference_run"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not reference.exists():
        raise FileNotFoundError(f"Missing saved motion data: {reference}")
    for phase in (TUNING, COMPARISON):
        (root / phase).mkdir(exist_ok=True)
    (root / "DATASETS").mkdir(exist_ok=True)
    source = freeze(root, suite, base)
    validation = root / "DATASETS/validation.npz"
    if not validation.exists():
        shutil.copy2(reference / "validation_truth.npz", validation)
    checksums_path = root / "DATASETS/checksums.json"
    checksums = json.loads(checksums_path.read_text()) if checksums_path.exists() else {}
    saved_validation = checksums.setdefault("validation.npz", digest(validation))
    if saved_validation != digest(validation):
        raise ValueError("Saved validation trajectory changed.")
    # Check the retained simulator against saved clean trajectories before tuning.
    check = root / "model_check.json"
    if not check.exists():
        module = importlib.import_module("models.cube_simple")
        errors = {}
        for motion in suite["motions"]:
            dataset = prepare_case(root, reference, motion, 0, base, checksums)
            train = load_data(dataset / "train_observations.npz")
            config = load_config(dataset / "config.yaml")
            with np.load(dataset / "train_truth_trajectory.npz") as data:
                clean = observe_poses(data, train["times"], "simple")
            prediction = observe_poses(module.rollout(train["trial"], [base["object"]["mass"], .5], config), train["times"], "simple")
            error = max(float(np.max(np.abs(prediction[:, :3]-clean[:, :3])) / train["sigma"]),
                        float(np.max(np.abs(orientation_error(prediction[:, 3:], clean[:, 3:]))) / train["sigma_orientation"]))
            errors[motion] = error
            # Saved trajectories can differ slightly across numerical builds.
            # Accept drift up to 5% of the observation standard deviations.
            if error > .05:
                raise ValueError(f"Saved physics no longer matches {motion} (normalized error {error:g}).")
        save_json(check, errors)
    tuning_jobs = jobs(root, reference, suite, base, "tuning", suite["tuning"]["settings"], checksums)
    print(f"Tuning: {len(tuning_jobs)} fits; no visualization or per-fit figures.", flush=True)
    complete, records = run_jobs(tuning_jobs, root / TUNING, source, suite["tuning"]["max_minutes"], suite["job_timeout_minutes"])
    summary = rank(records, ["method", "setting"])
    write_csv(root / TUNING / "summary.csv", summary)
    if not complete:
        return
    selected = {}
    for method, configurations in suite["tuning"]["settings"].items():
        candidates = [r for r in summary if r["method"] == method and r["failed"] == 0]
        if not candidates:
            raise RuntimeError(f"No fully successful setting for {method}; inspect run.log and rerun.")
        best = candidates[0]
        selected[method] = [next(p for p in configurations if p["name"] == best["setting"])]
    save_config(root / TUNING / "selected.yaml", selected)
    print(f"Selected settings: {selected}", flush=True)
    comparison_jobs = jobs(root, reference, suite, base, "comparison", selected, checksums)
    print(f"Motion comparison: {len(comparison_jobs)} fits on fresh noise.", flush=True)
    complete, records = run_jobs(comparison_jobs, root / COMPARISON, source, suite["comparison"]["max_minutes"], suite["job_timeout_minutes"])
    write_csv(root / COMPARISON / "summary.csv", rank(records, ["method", "motion"]))
    ranking = rank(records, ["method"])
    write_csv(root / COMPARISON / "ranking.csv", ranking)
    plot_comparison(root / COMPARISON, records, suite["motions"])
    if complete and ranking and ranking[0]["failed"] == 0:
        save_config(root / COMPARISON / "best_by_error.yaml",
                    {"method": ranking[0]["method"], "settings": selected[ranking[0]["method"]][0],
                     "criterion": "Mean per-dataset median absolute friction error; review runtime too."})
    print(f"Results: {root}. Stage 3 is planned, not executed.", flush=True)


if __name__ == "__main__":
    if os.environ.get("SYSID_TOSS_JOB"):
        worker(json.loads(Path(os.environ["SYSID_TOSS_JOB"]).read_text()))
    else:
        main()
