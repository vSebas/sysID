"""Compare conditional friction posteriors; settings in posterior.yaml."""
import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import copy
import json
import shutil
from importlib.metadata import version
import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt

from bayesian import infer
from experiments.toss_motions import freeze, digest, save_json, write_csv
from utils import load_config, save_config

STAGE = "4 - POSTERIOR ANALYSIS"


def main():
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml"))
    parent = Path(settings["parent_run"]).resolve()
    stage = parent / STAGE
    run = settings.get("run")
    if run:
        if not isinstance(run, str) or not all(c.isalnum() or c in "_-" for c in run):
            raise ValueError("run must be a simple folder name.")
        stage = stage / run
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    freeze(parent, parent_manifest["suite"], parent_manifest["base"])
    checksums = json.loads((parent / "DATASETS/checksums.json").read_text())
    cases = settings["cases"]
    allowed = parent_manifest["suite"]["motions"] + ["all_tosses"]
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(allowed):
        raise ValueError(f"Choose distinct posterior cases from {allowed}.")
    from models import cube_simple
    files = [SCRIPTS / name for name in
             ("bayesian.py", "cube_sysid.py", "task.py", "utils.py", "optimizers.py",
              "models/cube_simple.py", "experiments/posterior.py", "experiments/toss_motions.py")]
    manifest = {
        "parent_manifest_sha256": digest(parent / "manifest.json"),
        "source_sha256": {str(p.relative_to(SCRIPTS)): digest(p) for p in files},
        "versions": {name: version(name) for name in ("numpy", "scipy", "emcee", "h5py")},
    }
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / "manifest.json"
    if marker.exists():
        if json.loads(marker.read_text()) != manifest:
            raise ValueError("Posterior code/environment changed; use a separate experiment folder.")
        for name, fingerprint in manifest["source_sha256"].items():
            if digest(stage / "source" / name) != fingerprint:
                raise ValueError(f"Posterior source snapshot changed: {name}")
    else:
        for path in files:
            target = stage / "source" / path.relative_to(SCRIPTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        save_json(marker, manifest)
    save_config(stage / "config.yaml", settings)
    records = []
    truth = float(parent_manifest["base"]["object"]["friction"])
    for noise in settings["observation_seeds"]:
        for case in cases:
            if case == "all_tosses":
                dataset = parent / "3 - MULTI-TOSS ESTIMATION/DATASETS/all_tosses" / f"noise_{noise}"
            else:
                dataset = parent / "DATASETS" / case / f"noise_{noise}"
            metadata = json.loads((dataset / "dataset.json").read_text())
            names = metadata["trials"]
            sources = metadata.get("sources", [str(dataset.relative_to(parent))])
            if len(sources) != len(names):
                raise ValueError("Dataset trial/source counts differ.")
            rng_streams = []
            for name, original in zip(names, sources):
                source = parent / original
                for filename in ("train_observations.npz", "config.yaml", "dataset.json"):
                    key = str((source / filename).relative_to(parent))
                    if checksums.get(key) != digest(source / filename):
                        raise ValueError(f"Corrected data changed: {source / filename}")
                if digest(dataset / f"{name}_observations.npz") != digest(source / "train_observations.npz"):
                    raise ValueError("Pooled observations differ from their corrected sources.")
                rng_streams.append(json.dumps(load_config(source / "config.yaml")["observations"]["seed"]))
            if len(set(rng_streams)) != len(rng_streams):
                raise ValueError("Pooled observations reuse a measurement-noise stream.")
            config = load_config(dataset / "config.yaml")
            config["estimation"] = copy.deepcopy(parent_manifest["base"]["estimation"])
            config["bayesian"] = copy.deepcopy(settings["bayesian"])
            if settings.get("initialization") == "profile":
                reference = parent / STAGE / "likelihood_check"
                identity = json.loads((reference / "inputs.json").read_text())[case]
                if identity["observations"] != {
                        name: digest(dataset / f"{name}_observations.npz") for name in names}:
                    raise ValueError("Likelihood profile belongs to different observations.")
                if identity["mass_kg"] != config["object"]["mass"] or identity["bounds"] != config["estimation"]["friction_bounds"]:
                    raise ValueError("Likelihood profile uses different conditioning/prior bounds.")
                for filename, expected in identity["model_source_sha256"].items():
                    if digest(SCRIPTS / filename) != expected:
                        raise ValueError(f"Likelihood-profile model changed: {filename}")
                profile = reference / f"{case}_profile.npz"
                if digest(profile) != identity["profile_sha256"]:
                    raise ValueError("Likelihood-profile file changed.")
                with np.load(profile) as data:
                    x, density = data["friction"], data["density"]
                cdf = cumulative_trapezoid(density, x, initial=0)
                cdf /= cdf[-1]
                rng = np.random.default_rng(config["bayesian"]["seed"])
                config["bayesian"]["initial_positions"] = np.interp(
                    rng.random(config["bayesian"]["walkers"]), cdf, x)[:, None].tolist()
            output = stage / case / f"noise_{noise}"
            output.mkdir(parents=True, exist_ok=True)
            save_config(output / "config.yaml", config)
            print(f"Posterior: {case}, noise {noise}, {len(names)} toss(es)", flush=True)
            def simulate(trial, parameters=None):
                return cube_simple.rollout(trial, parameters, config)
            # infer() validates checkpoint identity and resumes or extends saved chains.
            summary = infer(config, simulate, dataset=dataset, output=output)
            stats, diagnostics = summary["posterior"], summary["diagnostics"]
            lower, upper = stats["credible_interval_95"]
            record = dict(case=case, observation_seed=noise, training_tosses=len(names),
                          mean=stats["mean"], std=stats["std"], map=stats["map"],
                          lower_95=lower, upper_95=upper, interval_width=upper-lower,
                          truth_in_interval=lower <= truth <= upper,
                          mean_friction_error=abs(stats["mean"]-truth),
                          chain_length_sufficient=diagnostics["chain_length_sufficient"],
                          acceptance_fraction=diagnostics["acceptance_fraction"],
                          low_density_walkers=len(diagnostics.get("low_density_walkers", [])),
                          autocorrelation_time=diagnostics["autocorrelation_time"],
                          effective_samples=diagnostics["effective_samples"],
                          steps=diagnostics["steps"], burn_in=diagnostics["burn_in"],
                          seconds_this_invocation=summary["fitting_seconds"],
                          rollouts_this_invocation=summary["actual_training_rollouts"])
            records.append(record)
            write_csv(stage / "summary.csv", records)
    seeds = settings["observation_seeds"]
    fig, axes = plt.subplots(1, len(seeds), figsize=(6 * len(seeds), 4), squeeze=False,
                             constrained_layout=True)
    for ax, noise in zip(axes[0], seeds):
        for case in cases:
            with np.load(stage / case / f"noise_{noise}/posterior.npz") as data:
                ax.hist(data["samples"], bins=50, density=True, histtype="step", linewidth=1.5,
                        label=case)
        ax.axvline(truth, color="black", linestyle=":", label="Truth (evaluation only)")
        ax.set(title=f"Noise realization {noise}", xlabel="Friction", ylabel="Posterior density")
        ax.legend(fontsize=8)
    fig.savefig(stage / "comparison.png", dpi=180)
    plt.close(fig)
    for noise in seeds:
        by_case = {r["case"]: r for r in records if r["observation_seed"] == noise}
        if "tilted_3d" in by_case and "all_tosses" in by_case:
            ratio = by_case["all_tosses"]["interval_width"] / by_case["tilted_3d"]["interval_width"]
            print(f"Noise {noise}: pooled/single 95% interval width = {ratio:.3f}", flush=True)
    if not all(r["chain_length_sufficient"] and not r["low_density_walkers"] for r in records):
        print("Sampling diagnostics flag a problem. Check mixing and length before interpreting intervals.")
    print(f"Results: {stage}", flush=True)


if __name__ == "__main__":
    main()
