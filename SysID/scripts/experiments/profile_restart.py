"""Controlled DE continuations from the old incumbent versus a profile-derived state.

A diagnostic intervention, not a cost-matched end-to-end optimizer ranking:
profile construction has its own separately reported simulator budget.
"""
import copy
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.friction_profile import prepare
from experiments.joint_global import study
from optimizers import optimize
from parallel_cem import CEMEvaluator
from task import orientation_error
from utils import load_config,save_config

SETTINGS=Path(__file__).with_suffix(".yaml")


def main():
    settings=load_config(SETTINGS);profile=load_config(settings["profile_settings"])
    global_settings=load_config(profile["source_settings"]);_,common,base=study(global_settings)
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((Path(profile["output"])/"results.json").read_text())
    expected=len(profile["seeds"])*(len(profile["friction_values"])+1)*len(profile["cases"])
    if len(rows)!=expected:raise ValueError("Complete the selected profile study before choosing a follow-up start")
    protocol=dict(settings=settings,profile_protocol=load_config(Path(profile["output"])/"protocol.yaml"))
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=protocol:
        raise ValueError("Continuation protocol changed; use another output folder")
    save_config(output/"protocol.yaml",protocol);results=[]
    for case in settings["cases"]:
        train,model,config,baseline,pool,info=prepare(profile,global_settings,common,base,case)
        key=f"{case['motion']}/noise_{case['observation_seed']}"
        candidates=[row for row in rows if row["case"]==key]
        selected=min(candidates,key=lambda r:r["cost"])
        with np.load(Path(selected["path"])/"fit.npz") as data:profile_start=data["candidate"].copy()
        staged=[]
        for folder in ["5 - STAGED HORIZONS","6 - STAGED REPEATABILITY"]:
            for path in (Path(profile["source_root"])/folder).rglob("summary.json"):
                item=json.loads(path.read_text())
                if item.get("motion")==case["motion"] and item.get("observation_seed")==case["observation_seed"]:
                    # These completed studies explicitly reused this dataset's exact warm-up basis.
                    with np.load(Path(info["reference"])/"fit_predictions.npz") as original:
                        if not np.array_equal(item["initial_candidate"],original["optimizer_parameters"][0]):
                            raise ValueError("Staged run used another initial coordinate system")
                    staged.append((float(item["staged_cost"]),np.asarray(item["stages"][-1]["candidate"]),str(path)))
        staged_best=min(staged,key=lambda x:x[0]) if staged else None
        radius=config["estimation"]["release_state_radius"]
        lower=np.r_[config["estimation"]["friction_bounds"][0],np.full(12,-radius)]
        upper=np.r_[config["estimation"]["friction_bounds"][1],np.full(12,radius)]
        with CEMEvaluator(config,[train],settings["workers"],release_models=[model]) as evaluator:
            for seed in settings["seeds"]:
                starts=[("saved_incumbent",baseline),("profile_start",profile_start)]
                if staged_best is not None:starts.append(("saved_staged_start",staged_best[1]))
                for name,initial in starts:
                    target=output/case["motion"]/f"noise_{case['observation_seed']}"/f"seed_{seed}"/name
                    if (target/"summary.json").exists():
                        row=json.loads((target/"summary.json").read_text())
                    else:
                        if np.any(initial<lower) or np.any(initial>upper):raise ValueError("Continuation start outside common bounds")
                        initial_errors=evaluator.residual(initial);initial_cost=.5*float(initial_errors@initial_errors)
                        if name=="saved_staged_start" and not np.isclose(initial_cost,staged_best[0],rtol=1e-6,atol=1e-4):
                            raise ValueError("Staged candidate does not replay in the shared coordinates")
                        target.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
                        options=copy.deepcopy(config["estimation"])
                        options.update(optimizer="differential_evolution",seed=seed,max_evaluations=settings["max_evaluations"])
                        result=optimize(evaluator.residual,initial,[lower,upper],options,evaluate_batch=evaluator.batch)
                        item=evaluator.replay([result.x])[0][0];poses=item["poses"]
                        errors=np.column_stack(((poses[:,:3]-train["positions"])/train["sigma"],
                            orientation_error(poses[:,3:],train["orientations"])/train["sigma_orientation"])).ravel()
                        replay=.5*float(errors@errors)
                        if not np.isclose(result.cost,replay,rtol=1e-6,atol=1e-4):raise ValueError("Continuation replay differs")
                        row=dict(case=key,seed=seed,start=name,friction=float(result.x[0]),cost=float(result.cost),
                            replay_cost=replay,evaluations=int(result.nfev),seconds=time.perf_counter()-started,
                            initial_friction=float(initial[0]),profile_source=selected["path"] if name=="profile_start" else None,
                            initial_cost=initial_cost,staged_source=staged_best[2] if name=="saved_staged_start" else None,
                            baseline_friction=info["baseline_friction"],baseline_cost=info["baseline_cost"],
                            state=item["state"],path=str(target))
                        # Synthetic truth is accessed only now for post-fit reporting, never start selection.
                        with np.load(Path(info["dataset"])/"truth.npz") as truth:
                            row["friction_error"]=abs(row["friction"]-float(truth["friction"]))
                        np.savez(target/"fit.npz",candidate=result.x,poses=poses,initial=initial,
                            optimizer_parameters=result.history_x,optimizer_cost=result.history_cost)
                        (target/"summary.json").write_text(json.dumps(row,indent=2))
                        print(key,seed,name,'mu',round(row['friction'],5),'J',round(row['cost'],3),flush=True)
                    results.append(row)
                    (output/"results.json").write_text(json.dumps(results,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    labels={"saved_incumbent":"Old fit","profile_start":"Profile","saved_staged_start":"Staged"}
    names=[f"Seed {r['seed']}\n{labels[r['start']]}" for r in results]
    if len(settings["cases"])>1:names=[r["case"]+"\n"+name for r,name in zip(results,names)]
    axes[0].bar(range(len(results)),[r["cost"] for r in results]);axes[0].set_ylabel("Pose cost")
    axes[1].bar(range(len(results)),[r["friction"] for r in results]);axes[1].set_ylabel("Estimated friction")
    axes[0].scatter(range(len(results)),[r["initial_cost"] for r in results],marker="_",s=100,color="black",label="Starting cost");axes[0].legend(fontsize=7)
    axes[1].axhline(common["friction"],color="gray",ls="--",label="Synthetic truth (diagnostic)");axes[1].legend(fontsize=7)
    for ax in axes:ax.set_xticks(range(len(results)),names,fontsize=7);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Extra joint DE search: old incumbent versus profile-derived start\nProfile construction is additional computation, not a free initializer")
    fig.savefig(output/"comparison.png",dpi=150);plt.close(fig)
    print('PROFILE WARM-START CHECK COMPLETE',flush=True)


if __name__=="__main__":main()
