"""Fit one shared friction from saved tosses; run from inside Docker."""
import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import copy
import csv
import json
import shutil
import statistics

from experiments.toss_motions import (run_jobs, rank, plot_comparison, save_json, digest, freeze,
                          write_csv, TUNING, COMPARISON)
from utils import load_config, save_config

STAGE = "3 - MULTI-TOSS ESTIMATION"


def combine(dataset_root, parent, group, motions, noise):
    """Link observations; fit() reads each toss's own saved release state."""
    dataset = dataset_root / group / f"noise_{noise}"
    dataset.mkdir(parents=True, exist_ok=True)
    sources = [parent / "DATASETS" / motion / f"noise_{noise}" for motion in motions]
    streams = [json.dumps(load_config(p / "config.yaml")["observations"]["seed"]) for p in sources]
    if len(set(streams)) != len(streams):
        raise ValueError("Pooled tosses reuse a noise stream; regenerate independent observations.")
    names = ["train" if i == 0 else f"train_{i + 1}" for i in range(len(sources))]
    metadata = {"simulator": "simple", "trials": names,
                "sources": [str(p.relative_to(parent)) for p in sources]}
    marker = dataset / "dataset.json"
    if marker.exists() and json.loads(marker.read_text()) != metadata:
        raise ValueError(f"Combined dataset changed: {dataset}")
    config = load_config(sources[0] / "config.yaml")
    for name, source in zip(names, sources):
        other = load_config(source / "config.yaml")
        if any(other[key] != config[key] for key in ("object", "simulation", "simulator")):
            raise ValueError("All tosses must share the same object and simulator settings.")
        target = dataset / f"{name}_observations.npz"
        original = source / "train_observations.npz"
        if target.exists():
            if target.resolve() != original.resolve():
                raise ValueError(f"Observation link changed: {target}")
        else:
            target.symlink_to(os.path.relpath(original, target.parent))
    save_json(marker, metadata)
    save_config(dataset / "config.yaml", config)
    return dataset


def main():
    os.chdir(SCRIPTS)
    settings_path = Path(__file__).with_suffix(".yaml")
    settings = load_config(settings_path)
    parent = Path(settings["parent_run"]).resolve()
    stage = parent / STAGE
    selected = load_config(parent / TUNING / "selected.yaml")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    # Workers use the exact implementation that produced stages 1 and 2.
    source = freeze(parent, parent_manifest["suite"], parent_manifest["base"])
    if parent_manifest["base"]["object"]["friction"] != .5:
        raise ValueError("This experiment uses the completed friction-0.5 comparison.")
    if settings["max_evaluations"] != parent_manifest["suite"]["max_evaluations"]:
        raise ValueError("Keep the single- and multi-toss candidate budgets equal.")

    previous = list(csv.DictReader((parent / COMPARISON / "results.csv").open()))
    for row in previous:
        for key in ("friction_error", "estimated_friction", "objective_cost", "wall_seconds",
                    "validation_position_cm", "validation_orientation_deg"):
            row[key] = float(row[key])
    baseline = [row for row in previous if row["method"] in settings["methods"]
                and int(row["observation_seed"]) in settings["observation_seeds"]
                and int(row["optimizer_seed"]) in settings["optimizer_seeds"]]
    motions = list(dict.fromkeys(m for group in settings["groups"].values() for m in group))
    expected = len(settings["methods"]) * len(motions) * len(settings["observation_seeds"]) * len(settings["optimizer_seeds"])
    baseline = [r for r in baseline if r["motion"] in motions]
    if len(baseline) != expected or any(r["status"] != "completed" for r in baseline):
        raise ValueError("Complete the matching single-toss comparison before pooling.")
    if any(r["setting"] != selected[r["method"]][0]["name"] for r in baseline):
        raise ValueError("Single-toss results must use the selected optimizer settings.")

    inputs = [parent / TUNING / "selected.yaml", parent / COMPARISON / "results.csv",
              parent / "DATASETS/validation.npz"]
    for motion in motions:
        for noise in settings["observation_seeds"]:
            dataset = parent / "DATASETS" / motion / f"noise_{noise}"
            inputs += [dataset / name for name in ("config.yaml", "dataset.json",
                       "train_observations.npz", "train_truth_trajectory.npz", "truth.npz")]
    original_checksums = json.loads((parent / "DATASETS/checksums.json").read_text())
    for path in inputs[2:]:
        key = str(path.relative_to(parent))
        if key == "DATASETS/validation.npz":
            key = "validation.npz"
        if original_checksums.get(key) != digest(path):
            raise ValueError(f"Saved input changed: {path}")

    files = [Path(__file__).resolve(), settings_path]
    manifest = {"settings": settings, "parent_manifest_sha256": digest(parent / "manifest.json"),
                "inputs": {str(p.relative_to(parent)): digest(p) for p in inputs},
                "source_sha256": {str(p.relative_to(SCRIPTS)): digest(p) for p in files}}
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / "manifest.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        layout_path = stage / "layout.json"
        layout = json.loads(layout_path.read_text()) if layout_path.exists() else None
        expected = layout["source_sha256"] if layout else saved["source_sha256"]
        if (layout and layout["original_manifest_sha256"] != digest(marker)
                or dict(saved, source_sha256=manifest["source_sha256"]) != manifest
                or expected != manifest["source_sha256"]):
            raise ValueError("Multi-toss settings, source or inputs changed; use a new parent run.")
        for name, fingerprint in saved["source_sha256"].items():
            if digest(stage / "source" / name) != fingerprint:
                raise ValueError(f"Multi-toss snapshot changed: {name}")
        snapshot = stage / "source_layout" if layout else stage / "source"
        for name, fingerprint in expected.items():
            if digest(snapshot / name) != fingerprint:
                raise ValueError(f"Multi-toss layout snapshot changed: {name}")
    else:
        for path in files:
            target = stage / "source" / path.relative_to(SCRIPTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        save_json(marker, manifest)

    jobs = []
    for group, members in settings["groups"].items():
        if len(members) < 2 or len(set(members)) != len(members):
            raise ValueError("Each group needs at least two distinct toss motions.")
        for noise in settings["observation_seeds"]:
            dataset = combine(stage / "DATASETS", parent, group, members, noise)
            for method in settings["methods"]:
                parameters = selected[method][0]
                for seed in settings["optimizer_seeds"]:
                    config = load_config(dataset / "config.yaml")
                    config["estimation"] = copy.deepcopy(parent_manifest["base"]["estimation"])
                    config["estimation"].update(
                        optimizer=method, max_evaluations=settings["max_evaluations"],
                        strict_budget=True, seed=seed)
                    config["estimation"][method] = {
                        key: value for key, value in parameters.items() if key != "name"}
                    context = dict(method=method, setting=parameters["name"], motion=group,
                                   observation_seed=noise, optimizer_seed=seed,
                                   candidate_budget=settings["max_evaluations"],
                                   training_tosses=len(members))
                    output = stage / method / group / f"noise_{noise}" / f"seed_{seed}"
                    jobs.append(dict(config=config, dataset=str(dataset), output=str(output),
                                     validation=str(parent / "DATASETS/validation.npz"), context=context))
    print(f"Multi-toss: {len(jobs)} fits; one shared friction per fit; mass/release states supplied.", flush=True)
    complete, records = run_jobs(jobs, stage, source, settings["max_minutes"],
                                 settings["job_timeout_minutes"])
    # The existing single-toss fits provide the baseline; no reruns or averaging estimates.
    for row in baseline:
        row["training_tosses"] = 1
        row["training_rollouts"] = int(row["evaluations"])
    for row in records:
        output = stage / row["method"] / row["motion"] / f"noise_{row['observation_seed']}" / f"seed_{row['optimizer_seed']}"
        if row["status"] == "completed":
            row["training_rollouts"] = json.loads((output / "summary.json").read_text())["actual_training_rollouts"]
    write_csv(stage / "results.csv", records)
    combined = baseline + records
    write_csv(stage / "comparison.csv", combined)
    summary = rank(combined, ["method", "motion"])
    for row in summary:
        good = [r for r in combined if r["method"] == row["method"] and r["motion"] == row["motion"]
                and r["status"] == "completed"]
        row["training_tosses"] = int(good[0]["training_tosses"]) if good else None
        row["mean_training_rollouts"] = statistics.mean(float(r["training_rollouts"]) for r in good) if good else None
    write_csv(stage / "summary.csv", summary)
    plot_comparison(stage, combined, motions + list(settings["groups"]))
    failed = sum(row["status"] != "completed" for row in records)
    print(f"Results: {stage}", flush=True)
    if complete and not failed:
        print("Multi-toss comparison complete. Posterior inference has not been run.")
    elif failed:
        raise RuntimeError(f"{failed} fits failed or timed out; inspect run.log and rerun.")


if __name__ == "__main__":
    main()
