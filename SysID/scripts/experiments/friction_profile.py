"""Approximate friction profiles: refit every release-state coordinate, not just mu."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cube_sysid import load_data
from experiments.joint_global import study,config_for
from optimizers import optimize
from parallel_cem import CEMEvaluator
from task import orientation_error
from utils import load_config,save_config

SETTINGS=Path(__file__).with_suffix(".yaml")


def sources(settings,motion,noise):
    root=Path(settings["source_root"])
    paths=list(root.rglob("fit_predictions.npz"))
    old=Path(settings["baseline_root"])
    paths+=list(old.rglob("fit_predictions.npz"))
    return sorted(p.parent for p in paths if motion in p.parts and f"noise_{noise}" in p.parts
                  and (p.parent/"summary.json").exists())


def prepare(settings,global_settings,common,base,case):
    motion,noise=case["motion"],case["observation_seed"]
    reference=Path(settings["source_root"])/"2 - FITS"/motion/f"noise_{noise}"/"differential_evolution"
    info=json.loads((reference/"summary.json").read_text())
    with np.load(reference/"fit_predictions.npz") as data:
        basis=data["train_release_basis"].copy()
        baseline=data["optimizer_parameters"][np.argmin(data["optimizer_cost"])].copy()
        warm=data["optimizer_parameters"][0].copy()
    model=dict(state=info["release_states"]["train"]["initial_state"],basis=basis)
    pool=[warm[1:],baseline[1:]];used=[]
    for path in sources(settings,motion,noise):
        with np.load(path/"fit_predictions.npz") as data:
            if "train_release_basis" not in data or "optimizer_parameters" not in data:continue
            if not np.array_equal(basis,data["train_release_basis"]):
                raise ValueError(f"Coordinate bases differ: {path}")
            if data["optimizer_parameters"].shape[1]!=13:continue
            pool.append(data["optimizer_parameters"][np.argmin(data["optimizer_cost"])][1:].copy())
        used.append(str(path))
    pool=np.unique(np.array(pool),axis=0)
    dataset=Path(common["reuse"][motion][noise]);train=load_data(dataset/"train_observations.npz")
    config=config_for(base,common,global_settings,motion,noise,"differential_evolution",0)
    return train,model,config,baseline,pool,dict(reference=str(reference),sources=used,
        observation_sha256=hashlib.sha256((dataset/"train_observations.npz").read_bytes()).hexdigest(),
        baseline_cost=float(info["objective_cost"]),baseline_friction=float(baseline[0]),dataset=str(dataset))


def profile_run(evaluator,config,train,mu,seed,starts,settings,path):
    if (path/"summary.json").exists():
        with np.load(path/"fit.npz") as data:state=data["candidate"][1:].copy()
        return json.loads((path/"summary.json").read_text()),state
    path.mkdir(parents=True,exist_ok=True);cache={};requests=0;started=time.perf_counter()
    def batch(candidates):
        nonlocal requests
        keys=[tuple(np.asarray(x,dtype=float)) for x in candidates];requests+=len(keys)
        missing=list(dict.fromkeys(k for k in keys if k not in cache))
        if missing:
            errors=evaluator.batch([np.r_[mu,k] for k in missing])
            cache.update((key,np.asarray(error).copy()) for key,error in zip(missing,errors))
        return [cache[k] for k in keys]
    # Every saved point was estimated from observations; no generating state seeds this search.
    errors=batch(starts);selection=len(cache)
    initial=starts[np.argmin([.5*float(e@e) for e in errors])]
    options=copy.deepcopy(config["estimation"])
    options.update(optimizer="differential_evolution",seed=seed,
        max_evaluations=settings["evaluations_per_run"]-selection+1)
    options["differential_evolution"]=dict(population_size=settings["population_size"],initial_std=settings["initial_std"])
    radius=options["release_state_radius"];bounds=np.array([np.full(12,-radius),np.full(12,radius)])
    result=optimize(lambda x:batch([x])[0],initial,bounds,options,evaluate_batch=batch)
    candidate=np.r_[mu,result.x];prediction=evaluator.replay([candidate])[0][0]
    poses=prediction["poses"]
    residual=np.column_stack(((poses[:,:3]-train["positions"])/train["sigma"],
        orientation_error(poses[:,3:],train["orientations"])/train["sigma_orientation"])).ravel()
    replay_cost=.5*float(residual@residual)
    if not np.isclose(replay_cost,result.cost,rtol=1e-6,atol=1e-4):
        raise ValueError(f"Worker trajectory cost differs from fitted residual: {replay_cost}/{result.cost}")
    if len(cache)>settings["evaluations_per_run"]:raise ValueError("Profile evaluation budget exceeded")
    summary=dict(friction=float(mu),seed=seed,cost=float(result.cost),replay_cost=replay_cost,
        initial_cost=float(min(.5*float(e@e) for e in errors)),unique_evaluations=len(cache),
        initial_candidate_probes=selection,requests=requests,seconds=time.perf_counter()-started,
        state=prediction["state"],boundary_coordinates=int(np.sum(np.isclose(abs(result.x),radius,atol=1e-4))))
    np.savez(path/"fit.npz",candidate=candidate,poses=poses,residual=residual,
        optimizer_parameters=np.c_[np.full(len(result.history_x),mu),result.history_x],optimizer_cost=result.history_cost)
    (path/"summary.json").write_text(json.dumps(summary,indent=2))
    print(f"mu={mu:.6f} seed={seed} J={result.cost:.3f} evaluations={len(cache)}",flush=True)
    return summary,result.x


def report(output,records,meta,settings):
    (output/"results.json").write_text(json.dumps(records,indent=2))
    fig,axes=plt.subplots(2,len(meta),figsize=(12,7),squeeze=False,constrained_layout=True)
    for index,(key,info) in enumerate(meta.items()):
        ax=axes[0,index];detail=axes[1,index]
        rows=[r for r in records if r["case"]==key]
        minimum=min(r["cost"] for r in rows) if rows else 0.
        for seed in settings["seeds"]:
            values=sorted([r for r in rows if r["seed"]==seed],key=lambda r:r["friction"])
            ax.plot([r["friction"] for r in values],[r["cost"] for r in values],".-",label=f"Search seed {seed}")
            detail.plot([r["friction"] for r in values],[r["cost"]-minimum for r in values],".-",label=f"Search seed {seed}")
        ax.axhline(info["baseline_cost"],color="gray",ls="--",label="Saved full DE cost")
        ax.set_title(key);ax.set_xlabel("Fixed friction");ax.set_ylabel("Pose cost after refitting all 12 state coordinates")
        ax.set_yscale("log");ax.grid(alpha=.2);ax.legend(fontsize=7)
        detail.set_xlabel("Fixed friction");detail.set_ylabel("Cost above lowest found value (zoom)")
        detail.set_ylim(-5,150);detail.grid(alpha=.2);detail.legend(fontsize=7)
    fig.suptitle("Approximate profile objective | search-seed variability is not uncertainty")
    fig.savefig(output/"profiles.png",dpi=150);plt.close(fig)


def main():
    settings=load_config(SETTINGS);global_settings=load_config(settings["source_settings"])
    _,common,base=study(global_settings);output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    prepared=[prepare(settings,global_settings,common,base,case) for case in settings["cases"]]
    meta={f"{c['motion']}/noise_{c['observation_seed']}":p[-1] for c,p in zip(settings["cases"],prepared)}
    protocol=dict(settings=settings,inputs=meta,source_protocol=load_config(Path(settings["source_root"])/"protocol.yaml"))
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=protocol:
        raise ValueError("Profile inputs/settings changed; preserve previous outputs in a different folder")
    save_config(output/"protocol.yaml",protocol);records=[]
    for case,(train,model,config,baseline,pool,info) in zip(settings["cases"],prepared):
        key=f"{case['motion']}/noise_{case['observation_seed']}"
        values=sorted(set(settings["friction_values"]+[float(baseline[0])]))
        lower,upper=config["estimation"]["friction_bounds"]
        if min(values)<lower or max(values)>upper:raise ValueError("Profile grid outside friction bounds")
        radius=config["estimation"]["release_state_radius"]
        if np.any(abs(pool)>radius+1e-12):raise ValueError("Saved fitted state outside profile bounds")
        print(f"\nPROFILE {key}: {len(pool)} saved state starts, {len(values)} friction values",flush=True)
        with CEMEvaluator(config,[train],settings["workers"],release_models=[model]) as evaluator:
            # Opposite continuation directions reduce reliance on one neighbor's state basin.
            for i,seed in enumerate(settings["seeds"]):
                neighbor=None
                for mu in values if i%2==0 else values[::-1]:
                    starts=pool if neighbor is None else np.vstack((pool,neighbor))
                    path=output/"1 - PROFILES"/case["motion"]/f"noise_{case['observation_seed']}"/f"mu_{mu:.9f}"/f"seed_{seed}"
                    row,neighbor=profile_run(evaluator,config,train,mu,seed,starts,settings,path)
                    records.append(dict(case=key,**row,path=str(path)));report(output,records,meta,settings)
    print('PROFILE STUDY COMPLETE',flush=True)


if __name__=="__main__":main()
