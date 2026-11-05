"""Friction posterior sampling with emcee; mass, geometry and release states are supplied."""
import importlib
import hashlib
import json
import time
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

import emcee
import numpy as np

from cube_sysid import load_data, residual
from utils import dataset_output_path, load_config, integration_method, check_integration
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
    metadata = json.loads((dataset / "dataset.json").read_text())
    check_integration(config, metadata)
    names = metadata.get("trials", ["train"])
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
    sources = [Path(__file__), SCRIPTS / "cube_sysid.py",
               SCRIPTS / "task.py",
               SCRIPTS / "models" / f"cube_{config['simulator']}.py"]
    if config["simulator"] == "simple" and integration_method(config) == "rk4":
        sources.append(SCRIPTS / "models/free_motion.py")
    signature = {
        "integration": integration_method(config),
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



class JointReleasePosterior:
    """Full pose likelihood with explicit physical priors; flight covariance only reparameterizes."""
    def __init__(self,train,config,state,basis,prior,beta=1.):
        self.train,self.config,self.state,self.basis,self.prior,self.beta=train,config,state,basis,prior,beta

    def trial(self,values):
        from experiments.archive.joint_model import corrected_trial
        return corrected_trial(self.train["trial"],self.state,self.basis@np.asarray(values)[1:])

    def log_prior(self,values):
        values=np.asarray(values,dtype=float)
        if values.shape!=(13,) or not np.isfinite(values).all():
            return -np.inf
        lower,upper=self.config["estimation"]["friction_bounds"]
        if not lower<=values[0]<=upper:
            return -np.inf
        delta=self.basis@values[1:]
        angle=float(np.linalg.norm(delta[3:6]))
        if angle>=np.pi:
            return -np.inf  # Unique exponential-coordinate chart on SO(3).
        trial=self.trial(values)
        p=np.asarray(trial.initial_position)
        if (np.any(p<self.prior["position_lower"]) or np.any(p>self.prior["position_upper"])
                or np.linalg.norm(trial.initial_linear_velocity)>self.prior["max_linear_speed"]
                or np.linalg.norm(trial.initial_angular_velocity)>self.prior["max_angular_speed"]):
            return -np.inf
        try:
            trial.initial_state()
        except ValueError:
            return -np.inf
        # Uniform physical position/velocity volumes and uniform orientation (Haar).
        # Linear coordinate-transform determinants are constant and cancel.
        return float(2*np.log(np.sinc(angle/(2*np.pi))))

    def __call__(self,values):
        prior=self.log_prior(values)
        if not np.isfinite(prior):
            return -np.inf
        from models import cube_simple
        trial=self.trial(values)
        errors=residual([self.config["object"]["mass"],values[0]],dict(self.train,trial=trial),{},
            lambda t,parameters: cube_simple.rollout(t,parameters,self.config))
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite joint Bayesian residual.")
        return prior-self.beta*.5*float(errors@errors)


def sample_release_posterior(target,centers,output,options,identity):
    """Joint emcee pilot, with annealing used only for initialization, not saved posterior samples."""
    from contextlib import nullcontext
    import multiprocessing as mp
    from experiments.archive.joint_model import corrected_trial
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    walkers=int(options.get("walkers",32));steps=int(options.get("steps",256));burn=int(options.get("burn_in",64))
    seed=int(options.get("seed",0));workers=int(options.get("workers",4))
    if walkers<26 or walkers%2 or not 0<=burn<steps or workers<1:
        raise ValueError("Use an even walker count >=26, workers>=1 and 0<=burn_in<steps.")
    if not np.isclose(target.beta,1.):
        raise ValueError("Posterior sampling must target beta=1.")
    signature=dict(identity=identity,prior=target.prior,walkers=walkers,seed=seed,
        warmup=options.get("warmup_temperatures",[.1,.3,1.]),warmup_steps=options.get("warmup_steps",24),
        centers=np.asarray(centers).tolist(),emcee_version=emcee.__version__,
        initialization=options.get("initialization","mixed"),local_moves=options.get("local_moves",False),
        source_sha256={name:hashlib.sha256((SCRIPTS/name).read_bytes()).hexdigest()
            for name in ("experiments/archive/bayesian.py","cube_sysid.py","experiments/archive/joint_model.py","release_state.py","task.py","models/cube_simple.py","models/free_motion.py")})
    marker=output/"sampling.json"
    if marker.exists() and json.loads(marker.read_text())!=signature:
        raise ValueError("Joint posterior inputs changed; use a new output folder.")
    marker.write_text(json.dumps(signature,indent=2))
    backend=emcee.backends.HDFBackend(str(output/"chain.h5"))
    if not backend.initialized:
        backend.reset(walkers,13)
    if backend.shape!=(walkers,13) or backend.iteration>steps:
        raise ValueError("Checkpoint dimensions or requested steps differ.")
    started=time.perf_counter()
    moves=[(emcee.moves.DEMove(),.8),(emcee.moves.DESnookerMove(),.2)]
    if signature["local_moves"]:
        local_covariance=np.diag(np.r_[.003,np.full(12,.03)]**2)
        moves=[(emcee.moves.DEMove(),.4),(emcee.moves.DESnookerMove(),.1),
               (emcee.moves.GaussianMove(local_covariance),.5)]
    rng=np.random.default_rng(seed)
    pool_context=mp.get_context("spawn").Pool(workers) if workers>1 else nullcontext(None)
    with pool_context as pool:
        coordinates=None
        if backend.iteration==0:
            start_centers=centers
            if signature["initialization"]=="best":
                scores=list(pool.map(target,centers)) if pool else [target(c) for c in centers]
                start_centers=[centers[int(np.argmax(scores))]]
            coordinates=[]
            for i in range(walkers):
                for attempt in range(1000):
                    jitter=np.r_[.003,np.full(12,.02)] if signature["initialization"]=="best" else np.r_[.01,np.full(12,.1)]
                    candidate=np.asarray(start_centers[i%len(start_centers)])+rng.normal(size=13)*jitter
                    if np.isfinite(target.log_prior(candidate)):
                        coordinates.append(candidate);break
                else:
                    raise ValueError("Could not initialize a physically valid walker.")
            coordinates=np.asarray(coordinates)
            for index,beta in enumerate(signature["warmup"]):
                target.beta=float(beta)
                warm=emcee.EnsembleSampler(walkers,13,target,moves=moves,pool=pool)
                warm.random_state=np.random.RandomState(seed+index).get_state()
                state=warm.run_mcmc(coordinates,int(signature["warmup_steps"]))
                coordinates=state.coords
                print(f"Joint posterior initialization: beta={beta}, acceptance={warm.acceptance_fraction.mean():.3f}",flush=True)
        target.beta=1.
        sampler=emcee.EnsembleSampler(walkers,13,target,moves=moves,pool=pool,backend=backend)
        if sampler.iteration==0:
            sampler.random_state=np.random.RandomState(seed+100).get_state()
        while sampler.iteration<steps:
            sampler.run_mcmc(coordinates if sampler.iteration==0 else None,min(32,steps-sampler.iteration))
            print(f"Joint posterior saved {sampler.iteration}/{steps} steps",flush=True)
    chain=sampler.get_chain();log_prob=sampler.get_log_prob()
    retained=chain[burn:];samples=retained.reshape(-1,13)
    reliable=True
    try:
        tau=np.asarray(sampler.get_autocorr_time(discard=burn),dtype=float)
    except emcee.autocorr.AutocorrError as error:
        tau=np.asarray(error.tau,dtype=float);reliable=False
    finite=bool(np.isfinite(tau).all() and np.all(tau>0))
    if not finite or steps-burn<50*np.max(tau):reliable=False
    medians=np.median(log_prob[burn:],axis=0)
    low=np.flatnonzero(np.max(log_prob[burn:])-medians>20)
    if len(low):reliable=False
    friction=samples[:,0]
    best_index=int(np.argmax(log_prob[burn:].ravel()));best=samples[best_index]
    trial=target.trial(best)
    fields=("initial_position","initial_orientation_deg","initial_linear_velocity","initial_angular_velocity")
    summary=dict(method="joint_bayesian_inference",sampler="emcee",target="all noisy poses, each once; explicit physical priors",
        conditioning="known mass/geometry/gravity/release time; pose-derived coordinates and initialization only",
        estimated=dict(mass_kg=target.config["object"]["mass"],friction=float(best[0])),
        release_states=dict(train=dict(state={name:getattr(trial,name) for name in fields})),
        estimate_kind="Best retained joint posterior sample; not the mode of the marginal friction density",
        posterior_sample_statistics=dict(mean=float(friction.mean()),median=float(np.median(friction)),
            std=float(friction.std()),quantiles_025_975=np.quantile(friction,[.025,.975]).tolist()),
        diagnostics=dict(steps=steps,burn_in=burn,walkers=walkers,workers=workers,
            acceptance_fraction=float(sampler.acceptance_fraction.mean()),
            per_walker_acceptance=sampler.acceptance_fraction.tolist(),
            autocorrelation_time=tau.tolist() if finite else None,
            effective_samples_estimate=float(len(samples)/np.max(tau)) if finite else None,
            low_density_walkers=low.tolist(),sampling_checks_passed=reliable,
            interpretation="Provisional samples only; do not interpret quantiles as a validated credible interval." if not reliable else "Sampling checks passed; unvisited modes remain possible."),
        proposals_upper_bound=(steps+1+len(signature["warmup"])*(signature["warmup_steps"]+1))*walkers+len(centers),
        proposal_count_note="Upper bound from schedule; includes rejected prior proposals, not an actual simulator-rollout count.",
        seconds_this_invocation=time.perf_counter()-started)
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    np.savez(output/"posterior.npz",chain=chain,log_probability=log_prob,retained_samples=samples)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    axes[0].plot(chain[:,:,0],alpha=.35,linewidth=.6)
    axes[0].axvline(burn,color="black",linestyle=":")
    axes[0].set(xlabel="Step",ylabel="Friction",title="Joint-chain traces")
    axes[1].hist(friction,bins=40,density=True,histtype="step")
    axes[1].set(xlabel="Friction",ylabel="Sample density",title="Provisional marginal" if not reliable else "Friction marginal")
    fig.savefig(output/"sampling.png",dpi=160);plt.close(fig)
    print(f"Joint posterior checks passed: {reliable}. Results: {output}",flush=True)
    return summary


if __name__ == "__main__":
    config = load_config()
    module = importlib.import_module(f"models.cube_{config['simulator']}")
    infer(config, lambda trial, parameters=None: module.rollout(trial, parameters, config))
