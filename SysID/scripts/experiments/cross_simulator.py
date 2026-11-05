"""Fit predictor friction to unchanged SIMPLE observations; explicit model mismatch."""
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
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import load_data, residual, position_rmse_cm, orientation_rmse_deg
from experiments.common import save_json
from experiments.common import replay_contacts, force_check
from models import cube_simple, cube_mujoco
from optimizers import optimize
from task import observe_poses, orientation_error
from utils import load_config, save_config, check_integration


def source_record(settings, case, seed):
    return json.loads((Path(settings["source"])/case/f"noise_{seed}/metrics.json").read_text())


def mujoco_rollout(trial, parameters, config, integrator, record_forces=False):
    """Use the existing backend; change integrator only inside this experiment."""
    factory, step = cube_mujoco.make_simulator, mujoco.mj_step
    counts = []
    def make(*args, **kwargs):
        model, data = factory(*args, **kwargs)
        model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_"+integrator.upper())
        return model, data
    def recording_step(model, data):
        step(model, data)
        counts.append(int(data.ncon))
    cube_mujoco.make_simulator = make
    if record_forces: mujoco.mj_step = recording_step
    try:
        trajectory = cube_mujoco.rollout(trial, parameters, config, record_forces=record_forces)
    finally:
        cube_mujoco.make_simulator, mujoco.mj_step = factory, step
    if record_forces: trajectory["contact_count"] = np.asarray(counts)
    return trajectory


def audit_mujoco(trial, config, integrator):
    model, data = cube_mujoco.make_simulator([config["object"]["mass"],config["object"]["friction"]],trial,config)
    q,v = trial.initial_state();body=model.body("cube").id
    np.testing.assert_allclose(data.qpos[:3],q[:3],atol=1e-12)
    np.testing.assert_allclose(data.qpos[[4,5,6,3]],q[3:],atol=1e-12)
    np.testing.assert_allclose(np.r_[data.qvel[:3],Rotation.from_quat(q[3:]).apply(data.qvel[3:])],v,atol=1e-12)
    np.testing.assert_allclose(model.body_mass[body],config["object"]["mass"])
    np.testing.assert_allclose(model.body_inertia[body],config["object"]["mass"]*trial.side**2/6)
    np.testing.assert_allclose(model.geom("cube_geom").size,[trial.side/2]*3)
    np.testing.assert_allclose(model.geom_friction[:,0],config["object"]["friction"])
    np.testing.assert_allclose(model.geom_friction[:,1:],0)
    np.testing.assert_allclose(model.opt.timestep,trial.dt)
    return dict(integrator=integrator,solver="Newton",cone="elliptic",iterations=int(model.opt.iterations),
        tolerance=float(model.opt.tolerance),condim=model.geom_condim.tolist(),
        solref=model.geom_solref.tolist(),solimp=model.geom_solimp.tolist(),
        initial_state_mass_inertia_geometry_friction_checks="passed")


def pose_metrics(predicted, train, truth):
    return dict(position_rmse_clean_cm=position_rmse_cm(predicted[:,:3],truth[:,:3]),
        orientation_rmse_clean_deg=orientation_rmse_deg(predicted[:,3:],truth[:,3:]),
        position_rmse_observed_cm=position_rmse_cm(predicted[:,:3],train["positions"]),
        orientation_rmse_observed_deg=orientation_rmse_deg(predicted[:,3:],train["orientations"]))


def comparison_plot(output, name, train, truth, reference, trajectories, engine, mu):
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    times=train["times"]
    for axis,ax in enumerate(axes[0]):
        ax.scatter(times,train["positions"][:,axis],s=8,color="gray",label="SIMPLE observations")
        ax.plot(times,truth[:,axis],"--",color="black",label="SIMPLE clean truth")
        ax.set_ylabel(f"{'xyz'[axis]} position [m]")
    for label,trajectory,color in [("SIMPLE truth",reference,"black")]+[(key,t,color) for (key,t),color in zip(trajectories.items(),["C1","C2"])]:
        source_engine="simple" if label=="SIMPLE truth" else engine
        poses=observe_poses(trajectory,times,source_engine)
        if label!="SIMPLE truth":
            for axis,ax in enumerate(axes[0]):ax.plot(times,poses[:,axis],color=color,label=label)
            axes[1,0].plot(times,np.rad2deg(np.linalg.norm(orientation_error(poses[:,3:],truth[:,3:]),axis=1)),color=color,label=label)
        velocity=trajectory["v"][:,:3]
        if source_engine=="simple":velocity=Rotation.from_quat(trajectory["q"][:,3:]).apply(velocity)
        axes[1,1].plot(trajectory["t"],np.linalg.norm(velocity,axis=1),color=color,label=label)
        axes[1,2].plot(trajectory["t"][:-1],np.linalg.norm(trajectory["contact_forces_world"][:,:2],axis=1),color=color,label=label)
    axes[1,0].set_ylabel("Orientation error vs SIMPLE truth [deg]")
    axes[1,1].set_ylabel("World linear speed [m/s]")
    axes[1,2].set_ylabel("Net tangential contact force [N]")
    fitted=trajectories["Fitted friction"]
    axes[1,2].fill_between(fitted["t"][:-1],0,1,where=fitted["contact_count"]==0,step="post",
        transform=axes[1,2].get_xaxis_transform(),color="gray",alpha=.15,label="Fitted: no contact")
    for ax in axes.flat:ax.set_xlabel("Time [s]");ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle(f"{name} | fitted friction={mu:.5f}, source friction=0.5\nForces: engine-exposed samples, not an impact-impulse accuracy comparison")
    fig.savefig(output/"comparison.png",dpi=140);plt.close(fig)


def run_job(job):
    settings,case,seed,predictor=job
    spec=settings["predictors"][predictor];engine=spec["engine"]
    output=Path(settings["output"])/case/f"noise_{seed}"/predictor
    output.mkdir(parents=True,exist_ok=True)
    marker=output/"metrics.json"
    if marker.exists():return json.loads(marker.read_text())
    record=source_record(settings,case,seed);dataset=Path(record["dataset"])
    config=load_config(Path(record["fit_folder"])/"fit_config.yaml")
    metadata=json.loads((dataset/"dataset.json").read_text());check_integration(config,metadata)
    if metadata["simulator_version"]!=cube_simple.SIMULATOR_VERSION:raise ValueError("Source SIMPLE version changed")
    options=copy.deepcopy(config["estimation"])
    if (config["simulator"]!="simple" or config.get("simple_integration","native")!=settings.get("source_integration","rk4")
        or options["optimizer"]!="cem" or options["max_evaluations"]!=settings["max_evaluations"]
        or options["seed"]!=settings["optimizer_seed"] or options.get("release_state_frames") is not None
        or "initial_std" in options["cem"]):raise ValueError("Use the original global CEM supplied-state benchmark")
    train=load_data(dataset/"train_observations.npz")
    with np.load(dataset/"truth.npz") as saved:truth=saved["train"].copy()
    # Only the predictor's state-array convention changes. Source observations stay xyzw/SIMPLE-labeled on disk.
    target=dict(train,simulator=engine)
    mass,true_mu=config["object"]["mass"],config["object"]["friction"]
    predictor_config=copy.deepcopy(config);predictor_config["simulator"]=engine
    calls=0
    def simulate(trial,parameters):
        nonlocal calls
        calls+=1
        if engine=="simple":return cube_simple.rollout(trial,parameters,config)
        return mujoco_rollout(trial,parameters,predictor_config,spec["integrator"])
    def recorded(trial,parameters):
        if engine=="simple":return replay_contacts(trial,parameters,config)
        return mujoco_rollout(trial,parameters,predictor_config,spec["integrator"],record_forces=True)
    cache={}
    known_errors=residual([mass,true_mu],target,cache,simulate)
    known_cost=.5*float(known_errors@known_errors)
    audit=audit_mujoco(train["trial"],predictor_config,spec["integrator"]) if engine=="mujoco" else dict(integrator=config.get("simple_integration","native"))
    print(f"Starting {case}, noise {seed}, {predictor}",flush=True)
    if engine=="simple":
        summary=json.loads((Path(record["fit_folder"])/"summary.json").read_text())
        mu=summary["estimated"]["friction"];evaluations=summary["parameter_evaluations"]
        seconds=summary["fitting_seconds"];rollouts=summary["actual_training_rollouts"]
        reused=True;message="Reused SIMPLE coefficient; cost and trajectories replayed"
    else:
        options.update(strict_budget=True)
        before=calls;started=time.perf_counter()
        result=optimize(lambda x:residual([mass,float(x[0])],target,cache,simulate),
            [options["initial_friction"]],np.asarray(options["friction_bounds"]).reshape(2,1),options)
        seconds=time.perf_counter()-started;rollouts=calls-before
        mu=float(result.x[0]);evaluations=int(result.nfev);reused=False;message=str(result.message)
        np.savez(output/"optimizer_history.npz",friction=result.history_x[:,0],cost=result.history_cost)
        if result.nfev>settings["max_evaluations"]:raise ValueError("Candidate budget exceeded")
    fitted_errors=residual([mass,mu],target,cache,simulate);cost=.5*float(fitted_errors@fitted_errors)
    reference=replay_contacts(train["trial"],[mass,true_mu],config)
    reference_poses=observe_poses(reference,train["times"],"simple")
    replay_p=float(np.max(np.linalg.norm(reference_poses[:,:3]-truth[:,:3],axis=1)))
    replay_r=float(np.rad2deg(np.max(np.linalg.norm(orientation_error(reference_poses[:,3:],truth[:,3:]),axis=1))))
    if replay_p>1e-4 or replay_r>.1:raise ValueError("SIMPLE replay differs materially from saved source truth")
    trajectories={"Known friction":recorded(train["trial"],[mass,true_mu]),"Fitted friction":recorded(train["trial"],[mass,mu])}
    predictions={key:observe_poses(t,train["times"],engine) for key,t in trajectories.items()}
    checks={key:force_check(t) for key,t in trajectories.items()};checks["SIMPLE truth"]=force_check(reference)
    # Check the common contact-free prefix separately from post-impact mismatch.
    first_contact=lambda t:np.flatnonzero(t["contact_count"]>0)[0] if np.any(t["contact_count"]>0) else len(t["contact_count"])
    end=min(first_contact(reference),first_contact(trajectories["Known friction"]))
    mask=train["times"]<reference["t"][end]
    precontact_mm=float(1000*np.max(np.linalg.norm(predictions["Known friction"][mask,:3]-truth[mask,:3],axis=1)))
    transfer_case=next(c for c in settings["cases"] if c!=case)
    other=Path(source_record(settings,transfer_case,seed)["dataset"])
    held=load_data(other/"train_observations.npz")
    with np.load(other/"truth.npz") as saved:held_truth=saved["train"].copy()
    transfer={}
    for key,value in (("known",true_mu),("fitted",mu)):
        prediction=observe_poses(simulate(held["trial"],[mass,value]),held["times"],engine)
        transfer[key]=pose_metrics(prediction,held,held_truth)
    row=dict(case=case,noise_seed=seed,predictor=predictor,engine=engine,integrator=spec["integrator"],
        data_engine="simple",source_friction=true_mu,estimated_friction=mu,friction_absolute_error=abs(mu-true_mu),
        reused=reused,known_friction_cost=known_cost,fitted_cost=cost,cost_ratio_fitted_to_known=cost/known_cost,
        known_feasible_cost_gap=max(0.,cost-known_cost),
        **{"known_"+k:v for k,v in pose_metrics(predictions["Known friction"],train,truth).items()},
        **{"fitted_"+k:v for k,v in pose_metrics(predictions["Fitted friction"],train,truth).items()},
        evaluations=evaluations,training_rollouts=rollouts,fitting_seconds=seconds,optimizer_message=message,
        known_max_precontact_position_error_mm=precontact_mm,transfer_case=transfer_case,
        transfer=transfer,force_checks=checks,source_replay_max_position_error_mm=1000*replay_p,
        source_replay_max_orientation_error_deg=replay_r)
    np.savez(output/"predictions.npz",times=train["times"],known=predictions["Known friction"],fitted=predictions["Fitted friction"],
        contact_times=trajectories["Fitted friction"]["t"][:-1],fitted_contact_count=trajectories["Fitted friction"]["contact_count"],
        fitted_contact_forces_world=trajectories["Fitted friction"]["contact_forces_world"])
    save_json(output/"model_audit.json",audit)
    save_config(output/"config.yaml",dict(data_source=str(dataset),predictor=spec,object=config["object"],simulation=config["simulation"],estimation=options))
    comparison_plot(output,f"{case} | noise {seed} | {predictor}",train,truth,reference,trajectories,engine,mu)
    save_json(marker,row);return row


def write_results(output,rows,settings):
    rows=sorted(rows,key=lambda r:(settings["cases"].index(r["case"]),r["noise_seed"],r["predictor"]))
    records=[{k:v for k,v in r.items() if k not in ("transfer","force_checks")} for r in rows]
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    transfers=[dict(case=r["case"],noise_seed=r["noise_seed"],predictor=r["predictor"],transfer_case=r["transfer_case"],parameters=key,**value)
        for r in rows for key,value in r["transfer"].items()]
    with (output/"transfer.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(transfers[0]));writer.writeheader();writer.writerows(transfers)
    labels=list(settings["predictors"])
    fig,axes=plt.subplots(len(settings["cases"]),3,figsize=(14,8),squeeze=False,constrained_layout=True)
    for i,case in enumerate(settings["cases"]):
        group=[r for r in rows if r["case"]==case]
        for j,seed in enumerate(settings["observation_seeds"]):
            rs=[r for r in group if r["noise_seed"]==seed]
            axes[i,0].scatter([labels.index(r["predictor"])+(j-.5)*.12 for r in rs],[r["estimated_friction"] for r in rs],label=f"Noise {seed}")
        axes[i,0].axhline(.5,color="black",linestyle=":",label="Source friction")
        for ax,key,title in zip(axes[i,1:],("position_rmse_clean_cm","orientation_rmse_clean_deg"),("Position RMSE [cm]","Orientation RMSE [deg]")):
            for prefix,offset in (("known",-.17),("fitted",.17)):
                means=[np.mean([r[prefix+"_"+key] for r in group if r["predictor"]==label]) if any(r["predictor"]==label for r in group) else np.nan for label in labels]
                ax.bar(np.arange(len(labels))+offset,means,width=.32,label="Known friction 0.5" if prefix=="known" else "Fitted friction")
            ax.set_ylabel(title)
        axes[i,0].set_ylabel(f"{case}\nEstimated friction")
        for ax in axes[i]:ax.set_xticks(range(len(labels)),labels,rotation=15,ha="right",fontsize=8);ax.grid(axis="y",alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("SIMPLE observations fitted by three predictors | same CEM settings | pose bars mean two noise draws")
    fig.savefig(output/"summary.png",dpi=160);plt.close(fig)


def main(settings=None):
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    if len(settings["cases"])!=2:raise ValueError("This scoped experiment transfers each fit to the other motion")
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_suffix(".yaml"),SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/cube_mujoco.py",
        SCRIPTS/"models/free_motion.py",SCRIPTS/"cube_sysid.py",SCRIPTS/"optimizers.py",SCRIPTS/"task.py",SCRIPTS/"utils.py",
        SCRIPTS/"experiments/common.py"]
    for case in settings["cases"]:
        for seed in settings["observation_seeds"]:
            record=source_record(settings,case,seed)
            files += [Path(settings["source"])/case/f"noise_{seed}/metrics.json"]
            files += [Path(record["dataset"])/name for name in ("train_observations.npz","truth.npz","dataset.json")]
            files += [Path(record["fit_folder"])/name for name in ("fit_config.yaml","summary.json")]
    manifest=dict(settings=settings,simple_version=cube_simple.SIMULATOR_VERSION,mujoco_version=mujoco.__version__,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=manifest:raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,manifest);save_config(output/"config.yaml",settings)
    jobs=[(settings,case,seed,predictor) for case in settings["cases"] for seed in settings["observation_seeds"] for predictor in settings["predictors"]]
    rows=[]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(run_job,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result();rows.append(row);write_results(output,rows,settings)
            print(f"Completed {len(rows)}/{len(jobs)}: {row['case']}, noise {row['noise_seed']}, {row['predictor']}, friction={row['estimated_friction']:.6f}",flush=True)
    text=f"# Cross-simulator identification\n\nAll observations and clean references come from SIMPLE with {settings.get('source_integration','rk4')} integration at friction 0.5. "
    text+="Mass, geometry and per-trial initial pose/velocities are supplied. Four existing SIMPLE coefficients are reused and replayed; eight MuJoCo fits are new. "
    text+="CEM retains the global distribution, population 64, elite fraction 0.25, seed 0 and a 300-candidate cap. "
    text+="The shared residual is unchanged; only the predicted raw-state quaternion convention is adapted explicitly. Source datasets are never relabeled or regenerated.\n\n"
    text+="MuJoCo keeps Newton, elliptic sliding friction condim 3, solref 0.02/1 and existing solimp/tolerances. "
    text+="Implicitfast is the current backend default; RK4 is an experiment-only control. No production backend, contact solver or default is changed. "
    text+="Geometry/mass/inertia/initial-state readbacks are checked. Known-friction predictions precede fitting. Other-motion transfer uses no refitting.\n\n"
    text+="results.csv separates friction bias, pose error, cost and timing; transfer.csv evaluates each fitted coefficient on the other motion. "
    text+="Positive cost gap above the known-friction candidate diagnoses a search gap, not model error alone. "
    text+="SIMPLE high-spin fits already have such a gap and must not be treated as optimal fits. "
    text+="MuJoCo's fitted coefficient may absorb compliance, integration and contact-model differences. "
    text+="This is model-to-model mismatch, not a ranking of physical accuracy against reality. Two motions, two noise draws and one search seed are a limited diagnostic. "
    text+="Force samples are engine-exposed quantities (RK4 final-stage samples), not a common step-averaged impulse reference. Flight zeros are checked against active contacts.\n"
    (output/"README.md").write_text(text);print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
