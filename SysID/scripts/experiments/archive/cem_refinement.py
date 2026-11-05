"""Compare CEM budgets/seeds on saved RK4 fast-flip observations, then validate."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
from cube_sysid import fit
from models import cube_simple
from utils import load_config, save_config


def main():
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml"))
    baseline, output = Path(settings["baseline"]), Path(settings["output"])
    original = json.loads((baseline / "manifest.json").read_text())
    names = ("cube_sysid.py", "optimizers.py", "task.py", "utils.py", "models/cube_simple.py", "models/free_motion.py")
    hashes = {name: hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest() for name in names}
    if any(original["source_sha256"][name] != digest for name, digest in hashes.items()):
        raise ValueError("Model/estimator changed since baseline; use matching baseline data and code.")
    hashes["experiments/archive/cem_refinement.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    noises = [settings["comparison_noise"], *settings["validation_noise"]]
    signature = dict(settings=settings, sources=hashes, simple_version=cube_simple.SIMULATOR_VERSION,
        data={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for noise in noises
              for p in (baseline / "fast_flip" / f"noise_{noise}").rglob("*") if p.is_file()})
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError("Inputs changed; use a new output folder.")
    marker.write_text(json.dumps(signature, indent=2))
    records = []

    def run(noise, budget, seed, phase):
        case = baseline / "fast_flip" / f"noise_{noise}"
        folder = output / phase / f"noise_{noise}" / f"evaluations_{budget}" / f"seed_{seed}"
        metrics = folder / "metrics.json"
        if metrics.exists():
            row = json.loads(metrics.read_text())
        else:
            reference = json.loads((case / "metrics.json").read_text())
            reused = budget == 100 and seed == 0
            if reused:
                summary = json.loads((case / "cem/summary.json").read_text())
                seconds = reference["job_seconds_including_plots"]
            else:
                config = load_config(case / "cem/fit_config.yaml")
                config["estimation"].update(max_evaluations=budget, seed=seed, strict_budget=True)
                def simulate(trial, parameters=None, record_forces=False):
                    return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
                started = time.perf_counter()
                summary = fit(config, simulate, cube_simple.SIMULATOR_VERSION,
                              dataset=case / "dataset", result_output=folder / "cem", plots=True)
                seconds = time.perf_counter() - started
            estimate = summary["estimated"]["friction"]
            row = dict(phase=phase, noise_seed=noise, budget=budget, optimizer_seed=seed,
                reused_baseline=reused, estimated_friction=estimate, friction_absolute_error=abs(estimate-.5),
                objective_cost=summary["objective_cost"],
                cost_ratio_to_true=summary["objective_cost"]/reference["objective_at_true_friction"],
                fitting_seconds=summary["fitting_seconds"], total_seconds=seconds,
                evaluations=summary["parameter_evaluations"],
                position_rmse_cm=summary["observed_position_rmse_cm"]["estimated"],
                orientation_rmse_deg=summary["observed_orientation_rmse_deg"]["estimated"])
            folder.mkdir(parents=True, exist_ok=True)
            metrics.write_text(json.dumps(row, indent=2))
        records.append(row)
        with (output / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(records)
        print(f"{phase}: noise={noise}, budget={budget}, seed={seed}, friction={row['estimated_friction']:.6f}, cost/true={row['cost_ratio_to_true']:.3f}", flush=True)
        return row

    for budget in settings["budgets"]:
        for seed in settings["optimizer_seeds"]:
            run(settings["comparison_noise"], budget, seed, "comparison")
    means = {budget: sum(r["objective_cost"] for r in records if r["budget"] == budget)/len(settings["optimizer_seeds"])
             for budget in settings["budgets"]}
    selected = min(means, key=lambda budget: (means[budget], budget))
    save_config(output / "selected.yaml", dict(max_evaluations=selected, mean_comparison_cost=means,
                rule="Lowest mean objective across search seeds on comparison noise; ties prefer fewer evaluations."))
    for noise in settings["validation_noise"]:
        run(noise, selected, 0, "validation")
    (output / "README.md").write_text(
        "# CEM refinement\n\nFast flip, RK4 flight/native contact, true friction 0.5, known release states. "
        "Reuses stage 1 observations (5 mm / 3 degrees) and CEM population 64, elite fraction 0.25. "
        "Compares 100/300 evaluations and search seeds 0/1/2 on noise 10. "
        "Selects budget by mean objective, then checks noise 11/12 with fixed search seed 0. "
        "True friction is only a diagnostic reference. Cost below its reference does not prove global convergence.\n\n"
        f"Selected budget: {selected}. See results.csv and selected.yaml. Each new fit has trajectory/force and friction plots in its cem/ folder. "
        "Rows marked reused_baseline refer to the existing stage 1 plots and timings. Rerunning skips completed fits.\n")
    print(f"Done. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
