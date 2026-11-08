"""Joint horizon continuation with the same final full-data pose cost."""
import copy
import csv
import json
import sys
import time
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from cube_sysid import load_data,fit
from experiments.joint_global import study,config_for
from models import cube_simple
from optimizers import optimize
from parallel_cem import CEMEvaluator
from release_state import corrected_release,state_from_trial,_state_delta,direct_release_model,joint_release_residual
from task import observe_poses,orientation_error
from experiments.joint_refinement import dataset_for
from utils import load_config,save_config

SETTINGS=Path(__file__).with_suffix(".yaml")


def replay_stages(config,train,model,stages,workers):
    # Match the worker execution context used for candidate evaluation.
    with CEMEvaluator(config,[train],workers,release_models=[model]) as evaluator:
        items=evaluator.replay([stage["candidate"] for stage in stages])
    for stage,item in zip(stages,items):
        prediction=item[0]["poses"]
        errors=np.column_stack(((prediction[:,:3]-train["positions"])/train["sigma"],
            orientation_error(prediction[:,3:],train["orientations"])/train["sigma_orientation"])).ravel()
        stage["full_data_cost_after_fit"] = .5*float(errors@errors)
    return prediction,items[-1][0]["state"],errors


def run_case(settings,global_settings,common,base,case,output,source_override=None,dataset_override=None,reference_override=None):
    motion,noise=case["motion"],case["observation_seed"]
    source=Path(global_settings["output"])/"2 - FITS"/motion/f"noise_{noise}"/settings["optimizer"]
    if settings["optimizer_seed"]:
        source=Path(global_settings["output"])/"3 - SEED REPEATS"/motion/f"noise_{noise}"/f"seed_{settings['optimizer_seed']}"/settings["optimizer"]
    if source_override is not None:source=Path(source_override)
    saved=json.loads((source/"summary.json").read_text())
    dataset=Path(common["reuse"][motion][noise]) if dataset_override is None else Path(dataset_override)
    train=load_data(dataset/"train_observations.npz")
    with np.load(source/"fit_predictions.npz") as data:
        initial=data["optimizer_parameters"][0].copy()
        basis=data["train_release_basis"].copy()
    model=dict(state=saved["release_states"]["train"]["initial_state"],basis=basis)
    config=config_for(base,common,global_settings,motion,noise,settings["optimizer"],settings["optimizer_seed"])
    frames=saved["release_states"]["train"]["warmup"]["frames"]
    counts=[min(len(train["times"]),frames+extra) for extra in settings["prefix_extra_frames"]]+[len(train["times"])]
    budgets=settings["evaluation_budgets"]
    if len(counts)!=len(budgets) or any(a>=b for a,b in zip(counts,counts[1:])) or sum(budgets)!=common["max_evaluations"]:
        raise ValueError("Use increasing prefixes and budgets summing to the original joint cap.")
    radius=config["estimation"]["release_state_radius"]
    bounds=np.array([np.r_[config["estimation"]["friction_bounds"][0],np.full(12,-radius)],
                     np.r_[config["estimation"]["friction_bounds"][1],np.full(12,radius)]])
    stages=[];histories={};started=time.perf_counter()
    for i,(count,budget) in enumerate(zip(counts,budgets)):
        duration=float(np.ceil(train["times"][count-1]/train["trial"].dt)*train["trial"].dt)
        short=dict(train,times=train["times"][:count],positions=train["positions"][:count],
            orientations=train["orientations"][:count],trial=replace(train["trial"],duration=duration))
        options=copy.deepcopy(config["estimation"]);options["max_evaluations"]=budget
        stage_started=time.perf_counter()
        with CEMEvaluator(config,[short],global_settings["workers"],release_models=[model]) as evaluator:
            result=optimize(evaluator.residual,initial,bounds,options,
                evaluate_batch=evaluator.batch if global_settings["workers"]>1 else None)
            rollouts=evaluator.rollouts+evaluator.preparation_rollouts
        stages.append(dict(frames=count,end_s=float(short["times"][-1]),duration=duration,
            evaluations=int(result.nfev),rollouts=rollouts,physics_steps=round(duration/train["trial"].dt)*rollouts,
            prefix_cost=float(result.cost),friction=float(result.x[0]),candidate=result.x.tolist(),
            seconds=time.perf_counter()-stage_started))
        histories[f"stage_{i}_parameters"]=result.history_x;histories[f"stage_{i}_cost"]=result.history_cost
        initial=result.x.copy()
        print(motion,noise,'stage',i+1,'poses',count,'friction',round(initial[0],5),'prefix J',round(result.cost,2),flush=True)
    search_seconds=time.perf_counter()-started
    # Full-sequence checks are diagnostic only; they never select an intermediate incumbent.
    prediction,fitted,errors=replay_stages(config,train,model,stages,global_settings["workers"])
    final=stages[-1]
    replay_difference=float(np.max(np.abs(result.fun-errors)))
    if not np.isclose(final["prefix_cost"],final["full_data_cost_after_fit"],rtol=1e-6,atol=1e-4):
        target=output/motion/f"noise_{noise}";target.mkdir(parents=True,exist_ok=True)
        (target/"replay_discrepancy.json").write_text(json.dumps(dict(expected=final["prefix_cost"],replayed=final["full_data_cost_after_fit"],
            max_whitened_residual_difference=float(np.max(np.abs(result.fun-errors))),candidate=initial.tolist(),stages=stages,model_state=model["state"]),indent=2))
        np.savez(target/"replay_discrepancy.npz",expected_residual=result.fun,replay_residual=errors,basis=basis,candidate=initial,**histories)
        raise ValueError(f"Final stage and full-data cost disagree: {final['prefix_cost']} versus {final['full_data_cost_after_fit']}; max whitened residual change {np.max(np.abs(result.fun-errors))}.")
    delta=_state_delta(fitted,state_from_trial(train["trial"]))
    reference=reference_override if reference_override is not None else json.loads((Path(global_settings["output"])/"diagnostics.json").read_text())["references"][f"{motion}/noise_{noise}"]["feasible_generating_objective"]
    row=dict(motion=motion,observation_seed=noise,optimizer=settings["optimizer"],
        baseline_friction=saved["estimated"]["friction"],baseline_cost=saved["objective_cost"],
        staged_friction=final["friction"],staged_cost=final["full_data_cost_after_fit"],
        generating_cost=reference,
        baseline_friction_error=abs(saved["estimated"]["friction"]-common["friction"]),
        staged_friction_error=abs(final["friction"]-common["friction"]),
        maximum_replay_residual_change_sigma=replay_difference,optimized_cost=float(result.cost),
        joint_evaluations=sum(s["evaluations"] for s in stages),
        stage_rollouts=sum(s["rollouts"] for s in stages),stage_physics_steps=sum(s["physics_steps"] for s in stages),
        search_seconds=search_seconds,release_position_error_cm=100*float(np.linalg.norm(delta[:3])),
        release_orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),
        release_linear_velocity_error_m_s=float(np.linalg.norm(delta[6:9])),
        release_angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])))
    target=output/motion/f"noise_{noise}";target.mkdir(parents=True,exist_ok=True)
    save_config(target/"config.yaml",config)
    (target/"summary.json").write_text(json.dumps(dict(row,stages=stages,state=fitted,initial_candidate=
        histories["stage_0_parameters"][0].tolist(),common_warmup_reused_evaluations=saved["initialization_evaluations"],
        note="Same saved state warm-up, coordinate basis and full-data objective; no true states supplied to optimization. "
             "Stage populations reset around the incumbent; horizon and restart effects are not isolated."),indent=2))
    np.savez(target/"fit_predictions.npz",times=train["times"],estimated=prediction,optimized_residual=result.fun,**histories)
    return row


def report(output,rows):
    with (output/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"results.json").write_text(json.dumps(rows,indent=2))
    x=np.arange(len(rows));fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,key,label in ((axes[0],"friction","Estimated friction"),(axes[1],"cost","Final full-data pose cost")):
        ax.bar(x-.17,[r[f"baseline_{key}"] for r in rows],.34,label="One full-horizon run")
        ax.bar(x+.17,[r[f"staged_{key}"] for r in rows],.34,label="Staged horizons")
        if key=="friction":ax.axhline(.5,ls="--",color="gray")
        else:ax.scatter(x,[r["generating_cost"] for r in rows],marker="_",s=250,color="black",label="Generating state")
        ax.set_xticks(x,[f"{r['motion']}\nnoise {r['observation_seed']}" for r in rows]);ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("DE: staged versus full horizons | unchanged final objective | matched candidate cap")
    fig.savefig(output/"comparison.png",dpi=150);plt.close(fig)



def repeatability(settings,global_settings,common,base,pilot_output):
    output=Path(settings["repeat_output"]);output.mkdir(parents=True,exist_ok=True)
    protocol=dict(settings={k:v for k,v in settings.items() if k!="holdout"},pilot_protocol=load_config(pilot_output/"protocol.yaml"))
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=protocol:
        raise ValueError("Repeat protocol changed; use a new output folder.")
    save_config(output/"protocol.yaml",protocol)
    rows=[]
    for case in settings["cases"]:
        motion,noise=case["motion"],case["observation_seed"]
        canonical=Path(global_settings["output"])/"2 - FITS"/motion/f"noise_{noise}"/settings["optimizer"]
        train=load_data(Path(common["reuse"][motion][noise])/"train_observations.npz")
        for seed in [settings["optimizer_seed"]]+settings["repeat_seeds"]:
            baseline=canonical if seed==0 else Path(global_settings["output"])/"3 - SEED REPEATS"/motion/f"noise_{noise}"/f"seed_{seed}"/settings["optimizer"]
            saved=json.loads((baseline/"summary.json").read_text())
            with np.load(canonical/"fit_predictions.npz") as a,np.load(baseline/"fit_predictions.npz") as b:
                for key in ("train_release_basis","train_initialization_parameters","train_initialization_cost"):
                    if not np.array_equal(a[key],b[key]):
                        raise ValueError("Baseline warm-up or coordinate basis differs across seeds.")
                if not np.array_equal(a["optimizer_parameters"][0],b["optimizer_parameters"][0]):
                    raise ValueError("Baseline initial candidate differs across seeds.")
            target=pilot_output if seed==settings["optimizer_seed"] else output/f"seed_{seed}"
            path=target/motion/f"noise_{noise}"/"summary.json"
            if not path.exists():
                options=copy.deepcopy(settings);options["optimizer_seed"]=seed
                run_case(options,global_settings,common,base,case,target)
            data=json.loads(path.read_text())
            row={key:value for key,value in data.items() if key not in
                ("stages","state","initial_candidate","common_warmup_reused_evaluations","note")}
            if row["joint_evaluations"]!=sum(settings["evaluation_budgets"]):
                raise ValueError("Unexpected staged evaluation budget.")
            if not np.isclose(row["baseline_cost"],saved["objective_cost"]) or not np.isclose(row["baseline_friction"],saved["estimated"]["friction"]):
                raise ValueError("Staged result uses a different full-horizon baseline.")
            with np.load(baseline/"fit_predictions.npz") as b:
                if not np.array_equal(data["initial_candidate"],b["optimizer_parameters"][0]):
                    raise ValueError("Staged run did not reuse the common initial candidate.")
            delta=_state_delta(saved["release_states"]["train"]["state"],state_from_trial(train["trial"]))
            row.update(optimizer_seed=seed,baseline_release_position_error_cm=100*float(np.linalg.norm(delta[:3])),
                baseline_release_orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),
                baseline_release_linear_velocity_error_m_s=float(np.linalg.norm(delta[6:9])),
                baseline_release_angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])),
                baseline_physics_steps=(saved["actual_training_rollouts"]-saved["initialization_training_rollouts"])*round(train["trial"].duration/train["trial"].dt),
                baseline_path=str(baseline),staged_path=str(path.parent))
            rows.append(row)
            repeat_report(output,rows,settings)
    print("Repeatability check complete:",output,flush=True)


def repeat_report(output,rows,settings):
    with (output/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"results.json").write_text(json.dumps(rows,indent=2))
    fields=("friction_error","cost","release_position_error_cm","release_orientation_error_deg",
            "release_linear_velocity_error_m_s","release_angular_velocity_error_rad_s")
    labels=("Absolute friction error","Full-data pose cost","Initial position error [cm]",
            "Initial orientation error [deg]","Initial linear velocity error [m/s]","Initial angular velocity error [rad/s]")
    fig,axes=plt.subplots(3,2,figsize=(11,10),constrained_layout=True)
    for ax,field,label in zip(axes.flat,fields,labels):
        for row in rows:
            case_index=settings["cases"].index(dict(motion=row["motion"],observation_seed=row["observation_seed"]))
            x=case_index+.045*(row["optimizer_seed"]-1)
            staged_key="staged_"+field if field in ("friction_error","cost") else field
            a,b=row["baseline_"+field],row[staged_key]
            ax.plot([x-.18,x+.18],[a,b],color="gray",alpha=.4,lw=1)
            for offset,value,color in ((-.18,a,"C0"),(.18,b,"C1")):
                ax.scatter(x+offset,value,color=color,marker=("o","s","^")[row["optimizer_seed"]])
        ax.set_xticks(range(len(settings["cases"])),[f"{c['motion']}\nnoise {c['observation_seed']}" for c in settings["cases"]])
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker="o",color="C0",ls="",label="Full horizon"),Line2D([],[],marker="o",color="C1",ls="",label="Staged")]
    handles += [Line2D([],[],marker=marker,color="gray",ls="",label=f"Seed {seed}") for seed,marker in enumerate(("o","s","^"))]
    fig.legend(handles=handles,loc="upper center",ncol=5,bbox_to_anchor=(.5,1.025))
    fig.suptitle("Paired DE repeatability | identical observations and state warm-up | 2000 joint evaluations")
    fig.savefig(output/"comparison.png",dpi=150,bbox_inches="tight");plt.close(fig)



def holdout(settings,global_settings,common,base):
    selection=settings["holdout"];output=Path(selection["output"]);output.mkdir(parents=True,exist_ok=True)
    protocol=dict(settings=settings,source_protocol=load_config(Path(global_settings["output"])/"protocol.yaml"))
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=protocol:
        raise ValueError("Holdout protocol changed; preserve previous results in another folder.")
    save_config(output/"protocol.yaml",protocol)
    rows=[]
    for motion in selection["motions"]:
        for noise in selection["observation_seeds"]:
            config=config_for(base,common,global_settings,motion,noise,settings["optimizer"],selection["optimizer_seed"])
            dataset=dataset_for(config,common,motion,noise,output)
            full=output/"2 - FULL HORIZON"/motion/f"noise_{noise}"
            if (full/"summary.json").exists():saved=json.loads((full/"summary.json").read_text())
            else:
                print("HOLDOUT FULL",motion,noise,flush=True)
                def simulate(trial,parameters=None,record_forces=False):
                    return cube_simple.rollout(trial,parameters,config,record_forces=record_forces)
                saved=fit(config,simulate,cube_simple.SIMULATOR_VERSION,dataset=dataset,result_output=full,plots=False)
            train=load_data(dataset/"train_observations.npz");model=direct_release_model(train,3)
            coordinates=np.linalg.solve(model["basis"],_state_delta(state_from_trial(train["trial"]),model["state"]))
            errors=joint_release_residual(np.r_[common["friction"],coordinates],[train],[model],[{}],
                lambda t,p:cube_simple.rollout(t,p,config),base["object"]["mass"])
            reference=.5*float(errors@errors)
            target=output/"3 - STAGED";path=target/motion/f"noise_{noise}"/"summary.json"
            if not path.exists():
                options=copy.deepcopy(settings);options["optimizer_seed"]=selection["optimizer_seed"]
                run_case(options,global_settings,common,base,dict(motion=motion,observation_seed=noise),target,
                    source_override=full,dataset_override=dataset,reference_override=reference)
            saved_staged=json.loads(path.read_text())
            with np.load(full/"fit_predictions.npz") as a:
                replay_model=dict(state=saved["release_states"]["train"]["initial_state"],basis=a["train_release_basis"].copy())
            prediction,state,replayed=replay_stages(config,train,replay_model,saved_staged["stages"],global_settings["workers"])
            expected=saved_staged["stages"][-1]["prefix_cost"]
            if not np.isclose(expected,.5*replayed@replayed,rtol=1e-6,atol=1e-4):raise ValueError("Holdout worker replay differs from fitted objective")
            with np.load(path.parent/"fit_predictions.npz") as data:arrays={k:data[k].copy() for k in data.files}
            original_residual=arrays.get("optimized_residual")
            if original_residual is None and (path.parent/"replay_discrepancy.npz").exists():
                with np.load(path.parent/"replay_discrepancy.npz") as old:
                    np.testing.assert_array_equal(old["candidate"],saved_staged["stages"][-1]["candidate"])
                    original_residual=old["expected_residual"].copy()
            residual_difference=None if original_residual is None else float(np.max(np.abs(original_residual-replayed)))
            arrays["estimated"]=prediction;arrays["optimized_residual"]=replayed if original_residual is None else original_residual
            np.savez(path.parent/"fit_predictions.npz",**arrays)
            saved_staged.update(staged_cost=.5*float(replayed@replayed),state=state,
                staged_friction_error=abs(saved_staged["staged_friction"]-common["friction"]),maximum_replay_residual_change_sigma=residual_difference,optimized_cost=expected)
            delta_stage=_state_delta(state,state_from_trial(train["trial"]))
            for field,values,scale in [("release_position_error_cm",delta_stage[:3],100.),("release_orientation_error_deg",delta_stage[3:6],180/np.pi),
                    ("release_linear_velocity_error_m_s",delta_stage[6:9],1.),("release_angular_velocity_error_rad_s",delta_stage[9:],1.)]:saved_staged[field]=float(np.linalg.norm(values)*scale)
            path.write_text(json.dumps(saved_staged,indent=2))
            row={key:value for key,value in saved_staged.items() if key not in
                ("stages","state","initial_candidate","common_warmup_reused_evaluations","note")}
            delta=_state_delta(saved["release_states"]["train"]["state"],state_from_trial(train["trial"]))
            row.update(baseline_release_position_error_cm=100*float(np.linalg.norm(delta[:3])),
                baseline_release_orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),
                baseline_release_linear_velocity_error_m_s=float(np.linalg.norm(delta[6:9])),
                baseline_release_angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])),
                generating_state_inside_bounds=bool(np.all(np.abs(coordinates)<=config["estimation"]["release_state_radius"])),
                optimizer_seed=selection["optimizer_seed"],baseline_path=str(full),staged_path=str(path.parent),dataset=str(dataset))
            rows.append(row);report(output,rows)
    aggregate=dict(cases=len(rows),full_mean_friction_error=float(np.mean([r["baseline_friction_error"] for r in rows])),
        staged_mean_friction_error=float(np.mean([r["staged_friction_error"] for r in rows])),
        full_mean_cost=float(np.mean([r["baseline_cost"] for r in rows])),staged_mean_cost=float(np.mean([r["staged_cost"] for r in rows])),
        staged_friction_wins=sum(r["staged_friction_error"]<r["baseline_friction_error"] for r in rows),
        staged_cost_wins=sum(r["staged_cost"]<r["baseline_cost"] for r in rows),
        note="Two previously untested observation-noise draws on two known motions; fixed optimizer seed. Same objective, bounds and 2000 joint candidates; state warm-up reused within each paired comparison. This is not new-motion or real-data validation.")
    (output/"aggregate.json").write_text(json.dumps(aggregate,indent=2));print("HOLDOUT COMPLETE",aggregate,flush=True)


def main():
    settings=load_config(SETTINGS);global_settings=load_config(settings["source_settings"])
    _,common,base=study(global_settings)
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    pilot_settings={key:value for key,value in settings.items() if key not in ("repeat_seeds","repeat_output","holdout")}
    if (output/"protocol.yaml").exists() and load_config(output/"protocol.yaml")!=pilot_settings:
        raise ValueError("Staged protocol changed; use a new output folder.")
    save_config(output/"protocol.yaml",pilot_settings)
    rows=[]
    for case in settings["cases"]:
        path=output/case["motion"]/f"noise_{case['observation_seed']}"/"summary.json"
        if path.exists():
            data=json.loads(path.read_text());row={k:v for k,v in data.items() if k not in
                ("stages","state","initial_candidate","common_warmup_reused_evaluations","note")}
        else:row=run_case(settings,global_settings,common,base,case,output)
        rows.append(row);report(output,rows)
    print('Staged-horizon pilot complete:',output,flush=True)
    if settings.get('repeat_seeds'):
        repeatability(settings,global_settings,common,base,output)
    if settings.get("holdout"):
        holdout(settings,global_settings,common,base)


if __name__=='__main__':main()
