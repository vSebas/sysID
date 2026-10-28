"""Friction posterior sampling with emcee; mass, geometry and release states are supplied."""
import importlib
import hashlib
import json
import time
from pathlib import Path

import emcee
import numpy as np

from cube_sysid import load_data, residual
from utils import dataset_output_path, load_config
import matplotlib.pyplot as plt

def sample_posterior(log_probability, bounds, options, backend_path=None):
    """Sample with standard emcee moves; discard burn-in before summarizing."""
    walkers = options.get("walkers", 8)
    steps = options.get("steps", 2000)
    burn_in = options.get("burn_in", 500)
    seed = options.get("seed", 0)
    if (not all(isinstance(n, int) for n in (walkers, steps, burn_in))
            or walkers < 4 or walkers % 2 or not 0 <= burn_in < steps):
        raise ValueError("Use an even number of walkers >= 4 and 0 <= burn_in < steps.")
    lower, upper = bounds
    if not np.isfinite(bounds).all() or not 0 <= lower < upper:
        raise ValueError("Use finite ordered nonnegative friction bounds.")
    # Optional data-based positions affect initialization only; the prior remains unchanged.
    positions = options.get("initial_positions")
    start = (np.random.default_rng(seed).uniform(lower, upper, size=(walkers, 1))
             if positions is None else np.asarray(positions, dtype=float))
    if start.shape != (walkers, 1) or not np.isfinite(start).all() or np.any(start <= lower) or np.any(start >= upper):
        raise ValueError("Initial walker positions must be finite, interior to bounds, and shaped (walkers, 1).")
    backend = emcee.backends.HDFBackend(str(backend_path)) if backend_path else None
    if backend is not None and not backend.initialized:
        backend.reset(walkers, 1)
    if backend is not None and backend.shape != (walkers, 1):
        raise ValueError("Checkpoint has a different walker count.")
    proposal = options.get("proposal", "stretch")
    if proposal == "mixed":
        jump_std = float(options.get("jump_std", .03))
        if not np.isfinite(jump_std) or jump_std <= 0:
            raise ValueError("jump_std must be finite and positive.")
        # Symmetric larger jumps can escape isolated contact-induced likelihood basins.
        moves = [(emcee.moves.StretchMove(), .7),
                 (emcee.moves.GaussianMove(jump_std ** 2), .3)]
    elif proposal == "stretch":
        moves = emcee.moves.StretchMove()
    else:
        raise ValueError("Choose proposal: stretch or mixed.")
    sampler = emcee.EnsembleSampler(walkers, 1, log_probability, backend=backend, moves=moves)
    completed = sampler.iteration
    if completed > steps:
        raise ValueError("Requested steps are below the saved chain length.")
    if not completed:
        sampler.random_state = np.random.RandomState(seed).get_state()
    print(f"Sampling posterior: {walkers} walkers, {completed}/{steps} saved steps, {burn_in} burn-in", flush=True)
    while sampler.iteration < steps:
        sampler.run_mcmc(start if sampler.iteration == 0 else None,
                         min(100, steps - sampler.iteration))
        print(f"Saved {sampler.iteration}/{steps} steps", flush=True)
    chain = sampler.get_chain()[:, :, 0]
    log_prob = sampler.get_log_prob()
    samples = chain[burn_in:].ravel()
    retained_log_prob = log_prob[burn_in:].ravel()
    if not np.isfinite(retained_log_prob).all():
        raise ValueError("Posterior contains invalid samples; check the likelihood and chain.")
    sufficient = True
    try:
        tau = float(sampler.get_autocorr_time(discard=burn_in)[0])
    except emcee.autocorr.AutocorrError as error:
        tau = float(error.tau[0])
        sufficient = False
    if not np.isfinite(tau) or tau <= 0:
        tau, sufficient = None, False
    diagnostics = {
        "walkers": walkers, "steps": steps, "burn_in": burn_in, "seed": seed,
        "proposal": proposal,
        "initialization": "profile" if positions is not None else "uniform prior",
        "per_walker_median_log_probability": np.median(log_prob[burn_in:], axis=0).tolist(),
        "low_density_walkers": np.flatnonzero(
            np.max(retained_log_prob) - np.median(log_prob[burn_in:], axis=0) > 20).tolist(),
        "acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
        "per_walker_acceptance_fraction": sampler.acceptance_fraction.tolist(),
        "per_walker_retained_mean": chain[burn_in:].mean(axis=0).tolist(),
        "autocorrelation_time": tau,
        "effective_samples": float(samples.size / tau) if tau else None,
        "chain_length_sufficient": sufficient,
    }
    # The 50-autocorrelation-time check is a diagnostic, not proof of convergence.
    if not sufficient:
        print("Chain too short for a reliable autocorrelation estimate; inspect traces and length.", flush=True)
    if diagnostics["low_density_walkers"]:
        print("Walkers remain in much lower-density regions; intervals may be unreliable.", flush=True)
    return chain, log_prob, samples, retained_log_prob, diagnostics

def infer(config, simulate, dataset=None, output=None):
    """Sample p(friction | noisy poses), using the existing SIMPLE/MuJoCo residual."""
    dataset = dataset_output_path(config) if dataset is None else Path(dataset)
    output = dataset / "bayesian_emcee" if output is None else Path(output)
    names = json.loads((dataset / "dataset.json").read_text()).get("trials", ["train"])
    trains = [load_data(dataset / f"{name}_observations.npz") for name in names]
    if not trains or any(train["trial"].motion != "toss" for train in trains):
        raise ValueError("Friction-only inference requires saved toss observations.")
    if any(train["simulator"] != config["simulator"] for train in trains):
        raise ValueError("Dataset and configured simulator differ.")
    if any(not np.isfinite([train["sigma"], train["sigma_orientation"]]).all()
           or min(train["sigma"], train["sigma_orientation"]) <= 0 for train in trains):
        raise ValueError("Use finite positive observation-noise scales.")
    lower, upper = config["estimation"]["friction_bounds"]
    output.mkdir(parents=True, exist_ok=True)
    options = config.get("bayesian", {})
    sources = [Path(__file__), Path(__file__).with_name("cube_sysid.py"),
               Path(__file__).with_name("task.py"),
               Path(__file__).parent / "models" / f"cube_{config['simulator']}.py"]
    signature = {
        "observations": {name: hashlib.sha256((dataset / f"{name}_observations.npz").read_bytes()).hexdigest()
                         for name in names},
        "mass_kg": config["object"]["mass"], "bounds": [lower, upper],
        "simulator": config["simulator"], "emcee_version": emcee.__version__,
        "walkers": options.get("walkers", 8), "seed": options.get("seed", 0),
        "proposal": options.get("proposal", "stretch"),
        "initial_positions": options.get("initial_positions"),
        "jump_std": options.get("jump_std", .03) if options.get("proposal") == "mixed" else None,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    marker = output / "sampling.json"
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError("Checkpoint inputs, prior, sampler or code changed; use a new output folder.")
    else:
        if (output / "chain.h5").exists():
            raise ValueError("Checkpoint has no input signature; use a new output folder.")
        marker.write_text(json.dumps(signature, indent=2))
    evaluations = 0
    def log_probability(values):
        nonlocal evaluations
        friction = float(values[0])
        if not lower <= friction <= upper:
            return -np.inf  # Uniform prior inside the bounds, zero outside.
        evaluations += 1
        # MCMC mostly visits new values; avoid retaining every simulated pose array.
        errors = np.concatenate([
            residual([config["object"]["mass"], friction], train, {}, simulate)
            for train in trains
        ])
        if not np.isfinite(errors).all():
            raise ValueError("Simulator returned nonfinite pose residuals.")
        return -.5 * float(errors @ errors)
    started = time.perf_counter()
    chain, log_prob, samples, retained_log_prob, diagnostics = sample_posterior(
        log_probability, (lower, upper), options, backend_path=output / "chain.h5"
    )
    statistics = {
        "map": float(samples[np.argmax(retained_log_prob)]),  # Best retained sample.
        "mean": float(np.mean(samples)), "std": float(np.std(samples)),
        "median": float(np.median(samples)),
        "credible_interval_95": np.quantile(samples, [.025, .975]).tolist(),
    }
    interval = statistics["credible_interval_95"]
    summary = {
        "method": "bayesian", "sampler": "emcee", "sampler_version": emcee.__version__,
        "conditioning": "Supplied mass, geometry and per-trial release states",
        "prior": {"distribution": "uniform", "bounds": [lower, upper]},
        "likelihood": "Independent Gaussian position and local rotation-vector errors",
        "estimated": {"mass_kg": config["object"]["mass"], "friction": statistics["map"]},
        "posterior": statistics, "diagnostics": diagnostics,
        "training_tosses": len(trains),
        "parameter_evaluations": evaluations,
        "actual_training_rollouts": evaluations * len(trains),
        "evaluation_count_scope": "Current invocation only; earlier checkpoint work is not recounted",
        "objective_cost": float(-np.max(retained_log_prob)),
        "fitting_seconds": time.perf_counter() - started,
    }
    # Ground truth is used only for evaluation, after inference.
    truth = None
    if (dataset / "truth.npz").exists():
        with np.load(dataset / "truth.npz") as data:
            truth = float(data["friction"])
        summary["truth_in_credible_interval_95"] = bool(interval[0] <= truth <= interval[1])
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "posterior.npz", samples=samples, chain=chain, log_probability=log_prob)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    fig, (ax, trace) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax.hist(samples, bins=40, density=True, alpha=.6, label="Posterior samples")
    ax.axvspan(*interval, alpha=.2, color="tab:orange", label="95% credible interval")
    ax.axvline(statistics["map"], linestyle="--", label="Best retained sample")
    if truth is not None:
        ax.axvline(truth, color="tab:green", linestyle=":", label="Truth (evaluation only)")
    ax.set(xlabel="Friction", ylabel="Probability density", title="Conditional friction posterior")
    ax.legend(fontsize=8)
    trace.plot(chain, alpha=.4, linewidth=.6)
    trace.axvline(diagnostics["burn_in"], color="black", linestyle="--", label="End of burn-in")
    trace.set(xlabel="Step", ylabel="Friction", title="Walker traces")
    trace.legend(fontsize=8)
    fig.savefig(output / "posterior.png", dpi=180)
    plt.close(fig)
    print(f"Posterior: mean={statistics['mean']:.5f}, 95% interval={interval}", flush=True)
    print(f"Results: {output}", flush=True)
    return summary

if __name__ == "__main__":
    config = load_config()
    module = importlib.import_module(f"models.cube_{config['simulator']}")
    infer(config, lambda trial, parameters=None: module.rollout(trial, parameters, config))
