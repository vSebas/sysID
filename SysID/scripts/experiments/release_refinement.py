"""Observation-based release sensitivity and limited, bounded parallel-CEM refinement."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import load_data,residual,position_rmse_cm,orientation_rmse_deg
from experiments.archive.joint_model import corrected_trial,release_basis
from experiments.common import save_json
from models import cube_simple
from optimizers import optimize
from task import observe_poses
from utils import load_config,save_config

GROUPS={"position":list(range(3)),"orientation":list(range(3,6)),
        "linear_velocity":list(range(6,9)),"angular_velocity":list(range(9,12))}


def initialize(train,config,state,basis):
    global STATE
    STATE=(train,config,state,basis)


def trial_at(trial,state,delta):
    corrected=corrected_trial(trial,state,delta)
    if not np.any(delta[3:6]):
        # Preserve the exact saved Euler representation for the zero-correction baseline.
        corrected=replace(corrected,initial_orientation_deg=state["initial_orientation_deg"])
    return corrected


def evaluate(values):
    train,config,state,basis=STATE
    trial=trial_at(train["trial"],state,basis@np.asarray(values[1:]))
    data=dict(train,trial=trial)
    return residual([config["object"]["mass"],float(values[0])],data,{},
                    lambda t,p:cube_simple.rollout(t,p,config))


def inputs(row):
    folder=Path(row["observed_fit"])
    config=load_config(folder/"fit_config.yaml")
    summary=json.loads((folder/"summary.json").read_text())
    train=load_data(Path(row["dataset"])/"train_observations.npz")
    state=summary["release_states"]["train"]["state"]
    return train,config,state


def sensitivity(row,workers):
    train,config,state=inputs(row)
    basis=release_basis(train,state,row["frames"])
    covariance=basis@basis.T
    scales=np.sqrt(np.diag(covariance))
    values=[np.r_[row["observed_friction"],np.zeros(12)]]
    values += [np.r_[row["observed_friction"],sign*np.eye(12)[i]*scales[i]]
               for i in range(12) for sign in (-1,1)]
    # Here basis is identity: perturb each physical coordinate by its marginal SE.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
            initializer=initialize,initargs=(train,config,state,np.eye(12))) as pool:
        errors=list(pool.map(evaluate,values))
    axis_scores=[float(np.sqrt(np.mean(np.concatenate([errors[1+2*i]-errors[0],errors[2+2*i]-errors[0]])**2)))
                 for i in range(12)]
    scores={name:float(np.sqrt(np.mean(np.asarray(axis_scores)[indices]**2))) for name,indices in GROUPS.items()}
    return dict(case=row["case"],noise_seed=row["noise_seed"],group_scores=scores,
                axis_scores=axis_scores,marginal_state_se=scales.tolist(),covariance=covariance.tolist())


def refine(row,diagnostic,groups,settings,output):
    folder=output/row["case"]/f"noise_{row['noise_seed']}";folder.mkdir(parents=True,exist_ok=True)
    marker=folder/"metrics.json"
    if marker.exists():return json.loads(marker.read_text())
    train,config,state=inputs(row)
    indices=[i for name in groups for i in GROUPS[name]]
    covariance=np.asarray(diagnostic["covariance"])[np.ix_(indices,indices)]
    local=np.linalg.cholesky(covariance)
    basis=np.zeros((12,len(indices)));basis[indices]=local
    radius=settings["state_radius"]
    bounds=np.array(config["estimation"]["friction_bounds"])
    lower=np.r_[bounds[0],np.full(len(indices),-radius)]
    upper=np.r_[bounds[1],np.full(len(indices),radius)]
    start=np.r_[row["observed_friction"],np.zeros(len(indices))]
    options=dict(optimizer="cem",max_evaluations=settings["cem"]["max_evaluations"],strict_budget=True,
        seed=settings["cem"]["seed"],cem={k:v for k,v in settings["cem"].items() if k not in ("max_evaluations","seed")})
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=settings["candidate_workers"],mp_context=mp.get_context("spawn"),
            initializer=initialize,initargs=(train,config,state,basis)) as pool:
        def batch(candidates):return list(pool.map(evaluate,candidates))
        result=optimize(lambda x:batch([x])[0],start,np.vstack((lower,upper)),options,evaluate_batch=batch)
    seconds=time.perf_counter()-started
    delta=basis@result.x[1:]
    fitted=trial_at(train["trial"],state,delta)
    trajectory=cube_simple.rollout(fitted,[config["object"]["mass"],result.x[0]],config,record_forces=True)
    prediction=observe_poses(trajectory,train["times"],"simple")
    check=residual([config["object"]["mass"],result.x[0]],dict(train,trial=fitted),{},
                   lambda t,p:cube_simple.rollout(t,p,config))
    np.testing.assert_allclose(.5*float(check@check),result.cost,rtol=1e-10)
    assert result.cost<=row["observed_cost"]+1e-7
    # Only after selection and optimization: use truth for evaluation.
    with np.load(Path(row["dataset"])/"truth.npz") as data:
        truth=data["train"].copy();true_friction=float(data["friction"])
    q0,v0=train["trial"].initial_state();q,v=fitted.initial_state()
    states={name:getattr(fitted,name) for name in state}
    metrics=dict(case=row["case"],noise_seed=row["noise_seed"],selected_groups=groups,
        exact_friction=row["exact_friction"],fixed_observed_friction=row["observed_friction"],
        refined_friction=float(result.x[0]),refined_friction_error=abs(float(result.x[0])-true_friction),
        initial_cost=row["observed_cost"],refined_cost=float(result.cost),candidate_evaluations=int(result.nfev),
        seconds=seconds,optimizer_message=str(result.message),correction_coordinates=result.x[1:].tolist(),
        maximum_abs_correction_coordinate=float(np.max(np.abs(result.x[1:]))),release_state=states,
        position_rmse_clean_cm=position_rmse_cm(prediction[:,:3],truth[:,:3]),
        orientation_rmse_clean_deg=orientation_rmse_deg(prediction[:,3:],truth[:,3:]),
        release_errors=dict(position_cm=float(100*np.linalg.norm(q[:3]-q0[:3])),
            orientation_deg=float(np.rad2deg((Rotation.from_quat(q0[3:]).inv()*Rotation.from_quat(q[3:])).magnitude())),
            linear_velocity_m_s=float(np.linalg.norm(v[:3]-v0[:3])),angular_velocity_rad_s=float(np.linalg.norm(v[3:]-v0[3:]))))
    save_json(marker,metrics)
    np.savez(folder/"predictions.npz",times=train["times"],predicted=prediction,
             optimizer_parameters=result.history_x,optimizer_cost=result.history_cost,basis=basis,
             force_times=trajectory["t"][:-1],contact_forces_world=trajectory["contact_forces_world"])
    save_config(folder/"fit_config.yaml",config)
    print(f"{row['case']} noise {row['noise_seed']}: friction {row['observed_friction']:.4f} -> {result.x[0]:.4f}, cost {row['observed_cost']:.1f} -> {result.cost:.1f}, {seconds:.1f}s",flush=True)
    return metrics


def main():
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml"))
    source=Path(settings["source"])
    rows=json.loads((source/"summary.json").read_text())["comparison"]
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),SCRIPTS/"experiments/archive/joint_model.py",SCRIPTS/"cube_sysid.py",SCRIPTS/"optimizers.py",
           SCRIPTS/"release_state.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",SCRIPTS/"task.py",SCRIPTS/"utils.py",source/"summary.json"]
    for row in rows:
        files += list(Path(row["dataset"]).glob("*"))
        files += [Path(row["observed_fit"])/"summary.json",Path(row["observed_fit"])/"fit_config.yaml"]
    identity=dict(settings=settings,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,identity);save_config(output/"config.yaml",settings)
    diagnostic_path=output/"sensitivity.json"
    if diagnostic_path.exists():diagnostics=json.loads(diagnostic_path.read_text())
    else:
        diagnostics=[]
        for row in rows:
            item=sensitivity(row,settings["candidate_workers"]);diagnostics.append(item)
            print("Sensitivity",row["case"],row["noise_seed"],item["group_scores"],flush=True)
        save_json(diagnostic_path,diagnostics)
    scores={g:float(np.median([r["group_scores"][g] for r in diagnostics])) for g in GROUPS}
    groups=sorted(scores,key=scores.get,reverse=True)[:settings["selected_groups"]]
    save_json(output/"selection.json",dict(group_median_scores=scores,selected_groups=groups,
        rule="Top two groups by median RMS pose-residual change for +/- one marginal flight-fit SE, across six datasets; no ground-truth state used"))
    print("Selected",groups,flush=True)
    results=[]
    for row,diagnostic in zip(rows,diagnostics):
        results.append(refine(row,diagnostic,groups,settings,output))
        save_json(output/"summary.json",dict(completed=len(results),selected_groups=groups,results=results))
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    x=np.arange(len(rows));labels=[f"{r['case']}\nnoise {r['noise_seed']}" for r in rows]
    for offset,label,key,data in [(-.22,"Exact","exact_friction",rows),(0,"Fixed observed","observed_friction",rows),(.22,"Refined","refined_friction",results)]:
        axes[0].bar(x+offset,[r[key] for r in data],.22,label=label)
    axes[0].axhline(.5,color="black",linestyle=":");axes[0].set_ylabel("Estimated friction");axes[0].legend(fontsize=7)
    for offset,label,key in [(-.15,"Fixed observed","initial_cost"),(.15,"Refined","refined_cost")]:
        axes[1].bar(x+offset,[r[key] for r in results],.3,label=label)
    axes[1].set_yscale("log");axes[1].set_ylabel("Weighted pose cost");axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xticks(x,labels,rotation=25,ha="right",fontsize=7);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Limited release refinement: "+", ".join(groups))
    fig.savefig(output/"comparison.png",dpi=160);plt.close(fig)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in identity["sha256"].items())
    print("Done",output,flush=True)


if __name__=="__main__":main()
