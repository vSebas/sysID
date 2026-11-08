"""Diagnose difficult joint fits and compare two additional global optimizers."""
import copy
import json
import sys
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from cube_sysid import load_data, fit
from models import cube_simple
from release_state import direct_release_model, _state_delta, state_from_trial, joint_release_residual
from parallel_cem import CEMEvaluator
from utils import load_config, save_config
from experiments.joint_refinement import configuration, dataset_for, metrics, report, analyze

SETTINGS = Path(__file__).with_suffix(".yaml")


def study(settings):
    source = Path(settings["source"])
    protocol = load_config(source / "protocol.yaml")
    common, base = copy.deepcopy(protocol["settings"]), protocol["base"]
    common["analysis"] = load_config(source / "analysis_config.yaml")
    # Reuse all six original datasets without copying or regenerating observations.
    for motion in common["motions"]:
        for seed in common["observation_seeds"]:
            common.setdefault("reuse", {}).setdefault(motion, {}).setdefault(seed,
                str(source / "1 - DATASETS" / motion / f"noise_{seed}"))
    common["workers"] = settings["workers"]
    return source, common, base


def diagnose(settings):
    output = Path(settings["output"]) / "1 - DIAGNOSIS"
    output.mkdir(parents=True, exist_ok=True)
    source, common, base = study(settings)
    records = []
    fig,axes = plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    path_fig,path_axes = plt.subplots(1,len(settings["repeat_cases"]),figsize=(13,4),squeeze=False,constrained_layout=True)
    for motion in common["motions"]:
        for seed in common["observation_seeds"]:
            dataset = Path(common["reuse"][motion][seed])
            train = load_data(dataset / "train_observations.npz")
            target = source / "2 - FITS" / motion / f"noise_{seed}" / "cem"
            summary = json.loads((target / "summary.json").read_text())
            config = configuration(base,common,motion,seed,"cem")
            model = direct_release_model(train,3)
            true_coordinates = np.linalg.solve(model["basis"],_state_delta(state_from_trial(train["trial"]),model["state"]))
            true_values = np.r_[common["friction"],true_coordinates]
            state = summary["release_states"]["train"]
            warm = state["warmup"]
            count = warm["frames"]
            short = dict(train,times=train["times"][:count],positions=train["positions"][:count],
                orientations=train["orientations"][:count],trial=replace(train["trial"],duration=float(np.ceil(warm["end_s"]/train["trial"].dt)*train["trial"].dt)))
            def residual(values,trains):
                return joint_release_residual(values,trains,[model],[{}],
                    lambda trial,p: cube_simple.rollout(trial,p,config),base["object"]["mass"])
            warm_true = residual(true_values,[short])
            full_true = residual(true_values,[train])
            with np.load(target / "fit_predictions.npz") as data:
                xs,costs = data["optimizer_parameters"].copy(),data["optimizer_cost"].copy()
            lower = np.r_[config["estimation"]["friction_bounds"][0],np.full(12,-3.)]
            upper = np.r_[config["estimation"]["friction_bounds"][1],np.full(12,3.)]
            unit_true = (true_values-lower)/(upper-lower)
            population = summary["population_size"]
            elite_count = max(2,int(np.ceil(population*.25)))
            trace=[]
            for start in range(1,len(xs),population-1):
                end = min(start+population-1,len(xs))
                incumbent = int(np.argmin(costs[:start]))
                candidates = np.vstack((xs[incumbent],xs[start:end]))
                values = np.r_[costs[incumbent],costs[start:end]]
                elite = candidates[np.argsort(values,kind="stable")[:elite_count]]
                unit = (elite-lower)/(upper-lower)
                mean = unit.mean(axis=0);centered = unit-mean
                covariance = centered.T@centered/len(elite)+1e-12*np.eye(13)
                delta = unit_true-mean
                trace.append(dict(evaluations=end,best_cost=float(np.min(costs[:end])),
                    median_state_std=float(np.median(np.sqrt(np.diag(covariance))[1:])),
                    friction_std=float(np.sqrt(covariance[0,0])),
                    generating_point_search_distance=float(np.sqrt(delta@np.linalg.solve(covariance,delta)))))
            warm_error = _state_delta(warm["state"],state_from_trial(train["trial"]))
            item = dict(motion=motion,observation_seed=seed,airborne_frames=count,
                warmup_objective=warm["objective_cost"],warmup_generating_objective=.5*float(warm_true@warm_true),
                warmup_position_error_cm=100*float(np.linalg.norm(warm_error[:3])),
                warmup_orientation_error_deg=float(np.rad2deg(np.linalg.norm(warm_error[3:6]))),
                warmup_linear_velocity_error_m_s=float(np.linalg.norm(warm_error[6:9])),
                warmup_angular_velocity_error_rad_s=float(np.linalg.norm(warm_error[9:])),
                final_objective=summary["objective_cost"],generating_objective=.5*float(full_true@full_true),
                generating_state_inside_bounds=bool(np.all(np.abs(true_coordinates)<=3)),distribution_trace=trace)
            x=[t["evaluations"] for t in trace]
            label=f"{motion}/noise_{seed}"
            axes[0].semilogy(x,[t["best_cost"]/item["generating_objective"] for t in trace],label=label)
            axes[1].semilogy(x,[t["median_state_std"] for t in trace],label=label)
            case=dict(motion=motion,observation_seed=seed)
            if case in settings["repeat_cases"]:
                best = xs[int(np.argmin(costs))]
                fractions = np.unique(np.r_[0,1e-4,1e-3,.01,np.linspace(.025,1,40)])
                candidates = [(1-a)*best+a*true_values for a in fractions]
                with CEMEvaluator(config,[train],settings["workers"],release_models=[model]) as evaluator:
                    errors = evaluator.batch(candidates)
                path_cost = np.array([.5*float(r@r) for r in errors])
                item["generating_state_path"] = dict(fraction=fractions.tolist(),cost=path_cost.tolist(),
                    largest_increase_between_samples=float(np.max(np.diff(path_cost))),
                    note="Post-fit feasible segment; sampled nonmonotonicity is not a proof about every direction.")
                ax = path_axes[0,settings["repeat_cases"].index(case)]
                ax.semilogy(fractions,path_cost);ax.axhline(item["generating_objective"],ls="--",color="gray")
                ax.set_title(label);ax.set_xlabel("Fraction toward generating state");ax.set_ylabel("Pose cost");ax.grid(alpha=.2)
            records.append(item)
            print(label,"warm J",round(item["warmup_objective"],2),"true warm J",round(item["warmup_generating_objective"],2),
                  "final state spread",round(trace[-1]["median_state_std"],5),flush=True)
    axes[0].axhline(1,color="gray",ls="--");axes[0].set_ylabel("Best cost / generating-state cost")
    axes[1].set_ylabel("Median state std in unit-box coordinates")
    for ax in axes:ax.set_xlabel("Joint candidate evaluations");ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("CEM progress and search spread | reconstructed from saved candidates, not uncertainty intervals")
    fig.savefig(output/"search_progress.png",dpi=150);plt.close(fig)
    path_fig.suptitle("Diagnostic paths from fitted to generating states | true states used after fitting only")
    path_fig.savefig(output/"feasible_paths.png",dpi=150);plt.close(path_fig)
    (output/"diagnosis.json").write_text(json.dumps(records,indent=2))
    return records


def config_for(base,common,settings,motion,observation_seed,method,optimizer_seed=0):
    config = configuration(base,common,motion,observation_seed,method)
    config["estimation"].update(seed=optimizer_seed,initial_state_seed=0)
    for name in ("cma_es","differential_evolution"):
        config["estimation"][name] = copy.deepcopy(settings[name])
    return config


def run_fit(config,dataset,target,motion,observation_seed,method,optimizer_seed):
    path = target / "summary.json"
    if path.exists():
        summary = json.loads(path.read_text())
    else:
        def simulate(trial,parameters=None,record_forces=False):
            return cube_simple.rollout(trial,parameters,config,record_forces=record_forces)
        summary = fit(config,simulate,cube_simple.SIMULATOR_VERSION,dataset=dataset,result_output=target,plots=False)
    row = metrics(summary,dataset,target,motion,observation_seed,method)
    row["optimizer_seed"] = optimizer_seed
    return row


def repeat_report(output,rows,settings,methods):
    import csv
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"results.json").write_text(json.dumps(rows,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,field,label in zip(axes.flat,("estimated_friction","objective","clean_position_rmse_cm","seconds"),
                             ("Estimated friction (true = 0.5)","Cost / generating-state cost","Position RMSE vs clean trajectory [cm]","Fit time [s]")):
        for k,method in enumerate(methods):
            for i,case in enumerate(settings["repeat_cases"]):
                values=[row for row in rows if row["method"]==method and row["motion"]==case["motion"] and row["observation_seed"]==case["observation_seed"]]
                for row in values:
                    value=row[field]/row["generating_state_objective"] if field=="objective" else row[field]
                    ax.scatter(i+(k-.5)*.20+(row["optimizer_seed"]-1)*.025,value,
                               marker=("o","s","^")[row["optimizer_seed"]],color=f"C{k}",
                               label=method if i==0 and row["optimizer_seed"]==0 else None)
        if field=="estimated_friction":ax.axhline(.5,color="gray",ls="--")
        if field=="objective":ax.axhline(1,color="gray",ls="--")
        ax.set_xticks(range(len(settings["repeat_cases"])),[f"{c['motion']}\nnoise {c['observation_seed']}" for c in settings["repeat_cases"]])
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("Difficult-case repeats | warm-up seed fixed at 0\nSearch seed: circle = 0, square = 1, triangle = 2")
    fig.savefig(output/"comparison.png",dpi=150);plt.close(fig)


def restart_control(settings):
    """Budget-matched restart control reconstructed from verified run prefixes."""
    import csv
    source,common,base=study(settings)
    output=Path(settings["output"])
    repeated=output/"3 - SEED REPEATS"
    selection=json.loads((repeated/"selection.json").read_text())
    method=selection["methods"][-1]
    seeds=settings["repeat_seeds"]
    cap=common["max_evaluations"]//len(seeds)
    target=output/"4 - RESTART CONTROL";target.mkdir(exist_ok=True)
    records=[]
    for case in settings["repeat_cases"]:
        motion,noise=case["motion"],case["observation_seed"]
        dataset=Path(common["reuse"][motion][noise]);train=load_data(dataset/"train_observations.npz")
        history={};origins=[];model=None
        for seed in seeds:
            path=repeated/motion/f"noise_{noise}"/f"seed_{seed}"/method
            info=json.loads((path/"summary.json").read_text())
            with np.load(path/"fit_predictions.npz") as data:
                basis=data["train_release_basis"].copy()
                if model is None:
                    model=dict(state=info["release_states"]["train"]["initial_state"],basis=basis)
                elif not np.array_equal(model["basis"],basis):
                    raise ValueError("Restart coordinate bases differ; cannot combine raw coordinates.")
                for x,cost in zip(data["optimizer_parameters"][:cap],data["optimizer_cost"][:cap]):
                    history[tuple(x)]=float(cost)
            origins.append(str(path))
        best=min(history,key=history.get);cost=history[best]
        config=config_for(base,common,settings,motion,noise,method)
        errors=joint_release_residual(best,[train],[model],[{}],
            lambda trial,p:cube_simple.rollout(trial,p,config),base["object"]["mass"])
        replay_cost=.5*float(errors@errors)
        if not np.isclose(replay_cost,cost,rtol=1e-6,atol=1e-4):
            raise ValueError(f"Restart prefix does not replay: {replay_cost} versus {cost}")
        original=output/"2 - FITS"/motion/f"noise_{noise}"/method
        single=json.loads((original/"summary.json").read_text())
        from release_state import corrected_release
        state=state_from_trial(corrected_release(train["trial"],model,np.asarray(best[1:])))
        delta=_state_delta(state,state_from_trial(train["trial"]))
        row=dict(motion=motion,observation_seed=noise,method=method,
            single_friction=single["estimated"]["friction"],single_objective=single["objective_cost"],
            restarted_friction=float(best[0]),restarted_objective=cost,
            single_friction_error=abs(single["estimated"]["friction"]-common["friction"]),
            restarted_friction_error=abs(best[0]-common["friction"]),
            restarted_position_error_cm=100*float(np.linalg.norm(delta[:3])),
            restarted_orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),
            restarted_linear_velocity_error_m_s=float(np.linalg.norm(delta[6:9])),
            restarted_angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])),
            max_joint_evaluations=cap*len(seeds),unique_joint_evaluations=len(history))
        records.append(row)
        case_target=target/motion/f"noise_{noise}";case_target.mkdir(parents=True,exist_ok=True)
        (case_target/"summary.json").write_text(json.dumps(dict(row,
            state=state,restart_seeds=seeds,per_restart_cap=cap,warmup_evaluations=common["initial_state_warmup"],
            source_runs=origins,note="Post-hoc prefix control; equivalence checked. No new end-to-end runtime is claimed."),indent=2))
    with (target/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (target/"results.json").write_text(json.dumps(records,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    x=np.arange(len(records))
    for ax,suffix,label in ((axes[0],"friction","Estimated friction"),(axes[1],"objective","Pose cost")):
        ax.bar(x-.17,[r[f"single_{suffix}"] for r in records],.34,label=f"One {common['max_evaluations']}-evaluation run")
        ax.bar(x+.17,[r[f"restarted_{suffix}"] for r in records],.34,label=f"{len(seeds)} x {cap}-evaluation restarts")
        if suffix=="friction":ax.axhline(common["friction"],color="gray",ls="--")
        ax.set_xticks(x,[f"{r['motion']}\nnoise {r['observation_seed']}" for r in records])
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.2);ax.legend(fontsize=7)
    fig.suptitle(f"{method}: exploratory fixed-budget restart control | warm-up shared")
    fig.savefig(target/"comparison.png",dpi=150);plt.close(fig)
    return records


def main():
    settings=load_config(SETTINGS)
    source,common,base=study(settings)
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    protocol=dict(settings=settings,source_protocol=load_config(source/"protocol.yaml"))
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=protocol:
        raise ValueError("Global-study settings changed; use a new output folder.")
    save_config(output/"protocol.yaml",protocol)
    if not (output/"1 - DIAGNOSIS/diagnosis.json").exists():
        diagnose(settings)
    common["methods"] += ["cma_es","differential_evolution"]
    rows=[]
    for motion in common["motions"]:
        for seed in common["observation_seeds"]:
            config=config_for(base,common,settings,motion,seed,"cma_es")
            dataset=dataset_for(config,common,motion,seed,output)
            for method in common["methods"]:
                target=(source if method in ("cem","cem_dfols","cem_least_squares") else output)/"2 - FITS"/motion/f"noise_{seed}"/method
                if method in ("cem","cem_dfols","cem_least_squares") and not (target/"summary.json").exists():
                    raise ValueError(f"Missing baseline: {target}; do not silently recompute historical fits.")
                print(f"\nSCREEN {motion} | noise {seed} | {method}",flush=True)
                config=config_for(base,common,settings,motion,seed,method)
                rows.append(run_fit(config,dataset,target,motion,seed,method,0))
                report(output,rows,common)
    record_fields=list(rows[0])
    analyze(output,rows,common,base)
    # Choose the additional global method by objective reduction, not true-state access during fitting.
    scores={method:float(np.mean([row["objective"]/row["generating_state_objective"] for row in rows if row["method"]==method]))
            for method in ("cma_es","differential_evolution")}
    selected=min(scores,key=scores.get)
    methods=["cem_least_squares",selected]
    repeats=output/"3 - SEED REPEATS";repeats.mkdir(exist_ok=True)
    (repeats/"selection.json").write_text(json.dumps(dict(methods=methods,screen_scores=scores,
        criterion="Mean cost/generating-state cost on the six development datasets; selection is exploratory."),indent=2))
    repeated=[];warm_checks=[]
    for case in settings["repeat_cases"]:
        motion,seed=case["motion"],case["observation_seed"]
        dataset=Path(common["reuse"][motion][seed])
        for method in methods:
            original=next(row for row in rows if row["motion"]==motion and row["observation_seed"]==seed and row["method"]==method)
            repeated.append({key:original[key] for key in record_fields})
            for optimizer_seed in settings["repeat_seeds"]:
                print(f"\nREPEAT {motion} | noise {seed} | {method} | optimizer seed {optimizer_seed}",flush=True)
                target=repeats/motion/f"noise_{seed}"/f"seed_{optimizer_seed}"/method
                config=config_for(base,common,settings,motion,seed,method,optimizer_seed)
                row=run_fit(config,dataset,target,motion,seed,method,optimizer_seed)
                with np.load(Path(original["path"])/"fit_predictions.npz") as a,np.load(target/"fit_predictions.npz") as b:
                    same=np.array_equal(a["train_initialization_parameters"],b["train_initialization_parameters"])
                    same_cost=np.array_equal(a["train_initialization_cost"],b["train_initialization_cost"])
                if not (same and same_cost):
                    raise ValueError("Warm-up changed across optimizer seeds; do not conflate initialization and global-search variability.")
                warm_checks.append(dict(motion=motion,observation_seed=seed,method=method,optimizer_seed=optimizer_seed,
                                        identical_warmup=True))
                repeated.append(row)
                repeat_report(repeats,repeated,settings,methods)
                (repeats/"warmup_checks.json").write_text(json.dumps(warm_checks,indent=2))
    restart_control(settings)
    print(f"Completed {len(rows)} screen records (18 reused), {len(repeated)} repeat records (6 reused).",flush=True)


if __name__ == "__main__":
    main()
