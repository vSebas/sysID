"""CEM friction identification across varied, supplied initial conditions."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy,csv,hashlib,json,time
from pathlib import Path
import sys
SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS))
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from cube_sysid import generate,fit,load_data,residual,position_rmse_cm,orientation_rmse_deg
from models import cube_simple
from task import trials_from_config,observe_poses,orientation_error
from utils import load_config,save_config


def make_jobs(settings):
    base=load_config()
    base.update(simulator="simple",simple_integration="rk4")
    base["object"].update(side=.1,mass=1.,friction=.5)
    base["simulation"].update(dt=.001,duration=2.,gravity_z=-9.81)
    base["observations"].update(hz=30.,noise_cm=.5,noise_deg=3.)
    base["estimation"].pop("release_state_frames",None)
    base["estimation"]["fit_initial_state"] = False  # This study supplies exact release states.
    chosen=load_config(settings["cem_settings"])["cem"][0]
    base["estimation"].update(optimizer="cem",max_evaluations=settings["max_evaluations"],
        strict_budget=True,seed=settings["optimizer_seed"],cem={k:v for k,v in chosen.items() if k!="name"})
    jobs=[]
    for name,spec in settings["cases"].items():
        config=copy.deepcopy(base)
        config["trials"].pop("tosses",None);config["trials"].pop("initial_states",None)
        config["trials"]["motion"]="toss"
        if "preset" in spec:config["trials"]["tosses"]=[spec["preset"]]
        else:config["trials"]["initial_states"]=[spec["state"]]
        trials_from_config(config)[0].initial_state()
        for seed in settings["observation_seeds"]:
            case=copy.deepcopy(config)
            case_id=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],"little")
            case["observations"]["seed"]=int(np.random.SeedSequence([seed,case_id]).generate_state(1)[0])
            jobs.append(dict(case=name,role=spec["role"],noise=seed,config=case,
                output=str(Path(settings["output"])/name/f"noise_{seed}"),
                dataset=str(Path(settings["baseline"])/name/f"noise_{seed}/dataset") if seed in spec.get("reuse",{}) else None,
                reuse=spec.get("reuse",{}).get(seed)))
    return jobs


def run_case(job):
    config=job["config"];output=Path(job["output"])
    completed=output/"metrics.json"
    if completed.exists():return json.loads(completed.read_text())
    trial=trials_from_config(config)[0]
    def simulate(t,parameters=None,record_forces=False):
        return cube_simple.rollout(t,parameters,config,record_forces=record_forces)
    started=time.perf_counter();reused=job["reuse"] is not None
    print(f"Starting {job['case']}, noise {job['noise']}, {'reuse' if reused else 'new fit'}",flush=True)
    if reused:
        dataset=Path(job["dataset"]);fit_folder=Path(job["reuse"])
        saved=load_config(fit_folder/"fit_config.yaml")
        train=load_data(dataset/"train_observations.npz")
        if json.loads(json.dumps(train["trial"].to_dict()))!=json.loads(json.dumps(trial.to_dict())):
            raise ValueError("Reused initial state differs.")
        for key in ("object","simulation","observations"):
            if saved[key]!=config[key]:raise ValueError(f"Reused {key} settings differ.")
        for key in ("optimizer","max_evaluations","seed","initial_friction","friction_bounds","cem"):
            if saved["estimation"][key]!=config["estimation"][key]:raise ValueError(f"Reused optimizer setting differs: {key}")
        if saved.get("simple_integration")!="rk4" or saved["estimation"].get("release_state_frames") is not None:
            raise ValueError("Reused result does not use RK4/supplied states.")
        summary=json.loads((fit_folder/"summary.json").read_text())
        check=residual([1.,summary["estimated"]["friction"]],train,{},simulate)
        np.testing.assert_allclose(.5*float(check@check),summary["objective_cost"],rtol=1e-10)
    else:
        dataset=output/"dataset";fit_folder=output/"cem"
        generate(config,simulate,cube_simple.SIMULATOR_VERSION,output=dataset)
        train=load_data(dataset/"train_observations.npz")
        with np.load(dataset/"train_truth_trajectory.npz") as saved:
            q,v=trial.initial_state();np.testing.assert_allclose(saved["q"][0],q,atol=1e-12)
            rotation=Rotation.from_quat(q[3:]);world=np.r_[rotation.apply(saved["v"][0,:3]),rotation.apply(saved["v"][0,3:])]
            np.testing.assert_allclose(world,v,atol=1e-12)
        summary=fit(config,simulate,cube_simple.SIMULATOR_VERSION,dataset=dataset,result_output=fit_folder,plots=True)
    if summary["fitted_parameters"]!=["friction"] or "release_states" in summary:
        raise ValueError("This benchmark must fit only friction with supplied initialization.")
    with np.load(dataset/"truth.npz") as data:truth=data["train"].copy()
    with np.load(fit_folder/"fit_predictions.npz") as data:prediction=data["train_estimated"].copy()
    errors=np.column_stack(((truth[:,:3]-train["positions"])/train["sigma"],
        orientation_error(truth[:,3:],train["orientations"])/train["sigma_orientation"])).ravel()
    truth_cost=.5*float(errors@errors);estimate=summary["estimated"]["friction"]
    row=dict(case=job["case"],role=job["role"],noise_seed=job["noise"],reused=reused,
        estimated_friction=estimate,friction_absolute_error=abs(estimate-.5),
        objective_cost=summary["objective_cost"],true_friction_cost=truth_cost,
        known_feasible_cost_gap=max(0.,summary["objective_cost"]-truth_cost),
        cost_ratio_to_true=summary["objective_cost"]/truth_cost,
        position_rmse_clean_cm=position_rmse_cm(prediction[:,:3],truth[:,:3]),
        orientation_rmse_clean_deg=orientation_rmse_deg(prediction[:,3:],truth[:,3:]),
        fitting_seconds=summary["fitting_seconds"],new_job_seconds=time.perf_counter()-started,
        evaluations=summary["parameter_evaluations"],fit_folder=str(fit_folder),dataset=str(dataset))
    output.mkdir(parents=True,exist_ok=True);save_config(output/"case_config.yaml",config)
    completed.write_text(json.dumps(row,indent=2));return row


def write_results(output,rows,settings):
    order={name:i for i,name in enumerate(settings["cases"])}
    rows=sorted(rows,key=lambda r:(order[r["case"]],r["noise_seed"]))
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    names=list(settings["cases"])
    fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    for j,seed in enumerate(settings["observation_seeds"]):
        group=[r for r in rows if r["noise_seed"]==seed]
        x=[names.index(r["case"])+(j-.5)*.16 for r in group]
        axes[0].scatter(x,[r["estimated_friction"] for r in group],label=f"Noise {seed}")
        axes[1].scatter(x,[r["known_feasible_cost_gap"] for r in group],label=f"Noise {seed}")
    for ax in axes:
        for i,name in enumerate(names):
            if settings["cases"][name]["role"]=="stress":ax.axvspan(i-.4,i+.4,color="red",alpha=.06)
        ax.set_xticks(range(len(names)),names,rotation=30,ha="right",fontsize=8);ax.grid(alpha=.2)
    axes[0].axhline(.5,color="black",linestyle=":",label="True friction")
    axes[0].set_ylabel("Estimated friction");axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Cost above known true-friction reference")
    fig.suptitle("Supplied initial-state diversity | friction only | stress cases shaded")
    fig.savefig(output/"summary.png",dpi=160);plt.close(fig)


def main(settings=None):
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    jobs=make_jobs(settings);output=Path(settings["output"])
    files=[Path(__file__),SCRIPTS/"cube_sysid.py",SCRIPTS/"task.py",SCRIPTS/"optimizers.py",SCRIPTS/"utils.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",Path(settings["cem_settings"])]
    for job in jobs:
        if job["reuse"]:
            files+=list(Path(job["dataset"]).glob("*"))+list(Path(job["reuse"]).glob("*"))
    manifest=dict(settings=settings,configs={f"{j['case']}/{j['noise']}":j["config"] for j in jobs},
        source_and_reference_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},
        simple_version=cube_simple.SIMULATOR_VERSION)
    output.mkdir(parents=True,exist_ok=True);marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=manifest:raise ValueError("Inputs changed; use a new output folder.")
    marker.write_text(json.dumps(manifest,indent=2));save_config(output/"config.yaml",settings)
    rows=[]
    if settings["workers"]==1:
        for job in jobs:
            rows.append(run_case(job));write_results(output,rows,settings)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn")) as pool:
            futures=[pool.submit(run_case,job) for job in jobs]
            for future in as_completed(futures):
                row=future.result();rows.append(row);write_results(output,rows,settings)
                print(f"Completed {len(rows)}/{len(jobs)}: {row['case']}, noise {row['noise_seed']}, friction={row['estimated_friction']:.6f}",flush=True)
    text="# Supplied initial-state diversity\n\nFriction is the only optimized parameter. Release pose/velocities are supplied, not estimated. "
    text+="SIMPLE uses RK4 flight/native contact, dt 1 ms, duration 2 s, mass 1 kg, true friction 0.5, 30 Hz poses, 5 mm/3 degree noise. "
    text+="CEM population 64, elite fraction 0.25, search seed 0 and a 300-evaluation cap are fixed. Case roles were declared before fitting. "
    text+="Two observation-noise draws assess limited noise sensitivity; this does not establish robustness to all noise or search seeds.\n\n"
    text+="| Case | Role | Friction range | Mean absolute error | Largest known-feasible cost gap |\n|---|---|---:|---:|---:|\n"
    for name,spec in settings["cases"].items():
        group=[r for r in rows if r["case"]==name];est=[r["estimated_friction"] for r in group]
        text+=f"| {name} | {spec['role']} | {min(est):.5f} to {max(est):.5f} | {np.mean([r['friction_absolute_error'] for r in group]):.5f} | {max(r['known_feasible_cost_gap'] for r in group):.3f} |\n"
    text+="\nNew fits contain pose/velocity/contact-force and friction-history plots. Reused controls are linked through results.csv; datasets are not copied. "
    text+="Reused configurations and fitted costs were checked against the current model. Reused runtimes came from earlier runs; new independent fits run in parallel, "
    text+="so timing comparisons are descriptive. Each optimizer/rollout remains serial. Positive cost gap shows a known better candidate exists, not a global-optimality certificate. "
    text+="Small cost gap with large parameter error can indicate noise/weak information and needs further checks. Absolute XY translation alone does not change homogeneous-floor physics. "
    text+="This is a same-simulator supplied-state benchmark, not video-ready joint identification or an online estimator. Reruns skip completed cases.\n"
    (output/"README.md").write_text(text);print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
