"""Sequential friction updates after each completed toss, with fixed supplied states."""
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
from cube_sysid import load_data, residual, position_rmse_cm, orientation_rmse_deg
from experiments.common import read_sources, save_json, validation_plot
from experiments.common import replay_contacts, force_check
from models import cube_simple
from optimizers import optimize
from task import observe_poses
from utils import load_config, save_config, check_integration


def run_sequence(job):
    settings, mode, seed = job
    root = Path(settings["output"]) / mode / f"noise_{seed}"
    sources = read_sources(settings, seed)
    config = load_config(Path(sources[settings["groups"]["one_toss"][0]]["fit_folder"]) / "fit_config.yaml")
    if config.get("simple_integration") != "rk4" or config["estimation"].get("release_state_frames") is not None:
        raise ValueError("Use the supplied-state RK4 baseline")
    names = list(settings["groups"].values())[-1]
    observations, truth = {}, {}
    for case, source in sources.items():
        dataset = Path(source["dataset"])
        other = load_config(dataset / "config.yaml")
        metadata = json.loads((dataset / "dataset.json").read_text())
        check_integration(config, metadata)
        if metadata["simulator_version"] != cube_simple.SIMULATOR_VERSION: raise ValueError("Simulator version changed")
        if any(other[k] != config[k] for k in ("object", "simulation", "simulator")): raise ValueError("Different physical settings")
        observations[case] = load_data(dataset / "train_observations.npz")
        with np.load(dataset / "truth.npz") as data: truth[case] = data["train"].copy()
    caches = {name:{} for name in names}
    rollout_count = 0
    def simulate(trial, parameters):
        nonlocal rollout_count
        rollout_count += 1
        return cube_simple.rollout(trial, parameters, config)
    previous = None
    rows = []
    for stage, (group, members) in enumerate(settings["groups"].items(), 1):
        output = root / group; output.mkdir(parents=True, exist_ok=True)
        marker = output / "metrics.json"
        if marker.exists():
            row = json.loads(marker.read_text()); previous = row["estimated_friction"]; rows.append(row); continue
        batch_folder = Path(settings["batch_reference"]) / group / f"noise_{seed}"
        batch = json.loads((batch_folder / "metrics.json").read_text())
        if batch["training_members"] != members: raise ValueError("Batch reference uses other training motions")
        options = copy.deepcopy(config["estimation"])
        if options["optimizer"] != "cem" or options.get("seed",0) != settings["optimizer_seed"]:
            raise ValueError("Expected matching CEM baseline")
        def objective(values):
            return np.concatenate([residual([config["object"]["mass"],float(values[0])],
                observations[name], caches[name], simulate) for name in members])
        reused = stage == 1
        if reused:
            mu = batch["estimated_friction"]
            check = objective([mu])
            np.testing.assert_allclose(.5*float(check@check), batch["objective_cost"], rtol=1e-10)
            start = options["initial_friction"]
            cost = batch["objective_cost"]
            seconds, evaluations, rollouts = batch["fitting_seconds"], batch["evaluations"], batch["training_rollouts"]
            initial_cost = None
            success, message = None, "Reused the same 300-candidate-cap initialization for both modes"
        else:
            options.update(max_evaluations=settings["update"]["max_evaluations"],strict_budget=True,seed=settings["optimizer_seed"])
            options["cem"] = {k:v for k,v in settings["update"].items() if k != "max_evaluations"}
            if mode == "cold": options["cem"].pop("initial_std")
            start = previous if mode == "warm" else config["estimation"]["initial_friction"]
            before = rollout_count; started = time.perf_counter()
            result = optimize(objective, [start], np.asarray(options["friction_bounds"],dtype=float).reshape(2,1), options)
            seconds = time.perf_counter()-started; rollouts = rollout_count-before
            mu, cost, evaluations = float(result.x[0]), float(result.cost), int(result.nfev)
            initial_cost = float(result.history_cost[0])
            success, message = bool(result.success), str(result.message)
            np.savez(output/"optimizer_history.npz", friction=result.history_x[:,0], cost=result.history_cost)
            if cost > initial_cost + 1e-9: raise ValueError("CEM discarded a better supplied incumbent")
        validation_started = time.perf_counter()
        validation = []
        predictions = {}
        for case, role in settings["validation"].items():
            data = observations[case]
            fitted = replay_contacts(data["trial"], [config["object"]["mass"],mu], config)
            predicted = observe_poses(fitted, data["times"], "simple")
            validation.append(dict(case=case, role=role,
                position_rmse_clean_cm=position_rmse_cm(predicted[:,:3],truth[case][:,:3]),
                orientation_rmse_clean_deg=orientation_rmse_deg(predicted[:,3:],truth[case][:,3:]),
                contact_check=force_check(fitted)))
            predictions.update({f"{case}_times":data["times"], f"{case}_poses":predicted})
            if stage == len(settings["groups"]):
                clean = replay_contacts(data["trial"], [config["object"]["mass"],config["object"]["friction"]], config)
                validation_plot(output, case, data, predicted, truth[case], fitted, clean)
        np.savez(output/"validation_predictions.npz", **predictions)
        previous = mu
        row = dict(mode=mode,noise_seed=seed,stage=stage,group=group,training_members=members,reused_initialization=reused,
            initial_friction=start,estimated_friction=mu,friction_absolute_error=abs(mu-config["object"]["friction"]),
            objective_cost=cost,initial_objective_cost=initial_cost,optimizer_success=success,optimizer_message=message,
            fitting_seconds=seconds,parameter_evaluations=evaluations,training_rollouts=rollouts,
            validation_seconds=time.perf_counter()-validation_started,
            batch_friction=batch["estimated_friction"],batch_objective_cost=batch["objective_cost"],
            batch_fitting_seconds=batch["fitting_seconds"],batch_training_rollouts=batch["training_rollouts"],
            validation=validation)
        save_json(marker,row);save_config(output/"optimizer_config.yaml",options)
        rows.append(row)
        print(f"{mode}, noise {seed}, after {stage} toss(es): friction={mu:.6f}, fit={seconds:.2f}s, rollouts={rollouts}" + (" [reused]" if reused else ""),flush=True)
    return rows


def write_results(output, rows):
    rows = sorted(rows,key=lambda r:(r["mode"],r["noise_seed"],r["stage"]))
    for filename,records in (("results.csv",[{k:v for k,v in r.items() if k != "validation"} for r in rows]),
        ("validation.csv",[dict(mode=r["mode"],noise_seed=r["noise_seed"],stage=r["stage"],**v) for r in rows for v in r["validation"]])):
        with (output/filename).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for mode,style in (("warm","-"),("cold","--")):
        for seed in sorted({r["noise_seed"] for r in rows}):
            group=[r for r in rows if r["mode"]==mode and r["noise_seed"]==seed]
            if not group: continue
            stages=[r["stage"] for r in group];label=f"{mode}, noise {seed}"
            axes[0].plot(stages,[r["estimated_friction"] for r in group],"o"+style,label=label)
            axes[1].plot(stages,[r["fitting_seconds"] for r in group],"o"+style,label=label)
            axes[2].plot(stages,[np.mean([v["position_rmse_clean_cm"] for v in r["validation"]]) for r in group],"o"+style,label=label)
    references={}
    for r in rows: references[(r["noise_seed"],r["stage"])]=r
    for seed in sorted({r["noise_seed"] for r in rows}):
        batch=sorted([r for (s,_),r in references.items() if s==seed],key=lambda r:r["stage"])
        for ax,key in zip(axes[:2],("batch_friction","batch_fitting_seconds")):
            ax.plot([r["stage"] for r in batch],[r[key] for r in batch],":",color="gray",label=f"Batch 300, noise {seed}")
    axes[0].axhline(.5,color="black",linestyle=":",label="True friction")
    for ax,title in zip(axes,("Shared friction estimate","Fitting time per update [s]","Mean withheld position RMSE [cm]")):
        ax.set_xticks([1,2,3]);ax.set_xlabel("Completed tosses available");ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle("Sequential cumulative-data updates | supplied initial states | 60-candidate updates")
    fig.savefig(output/"summary.png",dpi=160);plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml"))
    groups=list(settings["groups"].values())
    if list(settings["groups"])[0] != "one_toss" or len(groups[0]) != 1: raise ValueError("Start from the saved one-toss baseline")
    for i,members in enumerate(groups):
        if len(set(members)) != len(members) or (i and members[:-1] != groups[i-1]): raise ValueError("Use nested training sets")
        if set(members)&set(settings["validation"]): raise ValueError("Training/validation leakage")
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_suffix(".yaml"),SCRIPTS/"optimizers.py",SCRIPTS/"cube_sysid.py",SCRIPTS/"utils.py",SCRIPTS/"task.py",
           SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",SCRIPTS/"experiments/common.py"]
    for seed in settings["observation_seeds"]:
        for source in read_sources(settings,seed).values():
            files += [Path(source["dataset"])/name for name in ("train_observations.npz","truth.npz","dataset.json","config.yaml")]
            files += [Path(source["fit_folder"])/"fit_config.yaml"]
        files += [Path(settings["batch_reference"])/group/f"noise_{seed}/metrics.json" for group in settings["groups"]]
    manifest=dict(settings=settings,simulator_version=cube_simple.SIMULATOR_VERSION,
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest: raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,manifest);save_config(output/"config.yaml",settings)
    jobs=[(settings,mode,seed) for mode in ("warm","cold") for seed in settings["observation_seeds"]]
    rows=[]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn")) as pool:
        for result in pool.map(run_sequence,jobs):
            rows+=result;write_results(output,rows)
    text="# Sequential friction updates\n\nEach update fits one shared friction using ALL completed training tosses. Initial states and mass remain supplied. "
    text+="The first fit is the same reused 300-candidate-cap cold initialization for both modes. Later updates have a 60-candidate cap, population 16, elite fraction 0.25. "
    text+="Warm updates center CEM at the previous estimate, with std 5% of the full bounds width. Cold controls keep the original broad distribution and initial estimate 0.15. "
    text+="Both use the same objective, bounds, budget and optimizer seed. Warm distribution spread is a search setting, not posterior uncertainty.\n\n"
    text+="The objective stacks the existing noise-weighted position and relative-orientation residuals from every received toss; no extra prior or forgetting is added. "
    text+="Rollout caches are retained within each sequence invocation for both modes. Training rollouts count actual simulator calls during fitting; validation and plotting are timed separately. "
    text+="Reused initialization timing/rollout counts and batch timings are historical. New fits run two at a time. Same budget means a cap; CEM may stop earlier.\n\n"
    text+="Five fixed withheld motions are evaluated after every update, never used for fitting or choosing settings. Final-stage plots show poses, velocities and forces. "
    text+="This is a per-completed-toss sequential prototype, not frame-by-frame filtering, Bayesian inference, evidence of parameter-change tracking or a real-time demonstration. "
    text+="Smaller warm-start spread can miss distant minima; observed performance on a constant coefficient does not establish robustness to changes.\n"
    (output/"README.md").write_text(text)
    print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
