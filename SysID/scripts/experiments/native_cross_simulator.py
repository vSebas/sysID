"""Matched native/RK4 SIMPLE observations, MuJoCo fits, and analytic flight checks."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy,csv,hashlib,json
from pathlib import Path
import sys
SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS))
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import generate,fit,load_data
from models import cube_simple
from utils import load_config,save_config
from task import observe_poses,orientation_error
from experiments.common import replay_contacts
from experiments import cross_simulator


def save_json(path,value):path.write_text(json.dumps(value,indent=2))


def reference(settings,case,seed):
    return json.loads((Path(settings["reference_source"])/case/f"noise_{seed}/metrics.json").read_text())


def prepare_native(job):
    settings,case,seed=job
    output=Path(settings["native_source"])/case/f"noise_{seed}";output.mkdir(parents=True,exist_ok=True)
    marker=output/"metrics.json"
    if marker.exists():return json.loads(marker.read_text())
    old=reference(settings,case,seed)
    config=load_config(Path(old["fit_folder"])/"fit_config.yaml")
    config["simple_integration"]="native"
    def simulate(trial,parameters=None,record_forces=False):
        return cube_simple.rollout(trial,parameters,config,record_forces=record_forces)
    dataset=output/"dataset";fit_folder=output/"cem"
    generate(config,simulate,cube_simple.SIMULATOR_VERSION,output=dataset)
    summary=fit(config,simulate,cube_simple.SIMULATOR_VERSION,dataset=dataset,result_output=fit_folder,plots=False)
    old_data=load_data(Path(old["dataset"])/"train_observations.npz");new_data=load_data(dataset/"train_observations.npz")
    assert old_data["trial"].to_dict()==new_data["trial"].to_dict()
    with np.load(Path(old["dataset"])/"truth.npz") as f:old_truth=f["train"].copy()
    with np.load(dataset/"truth.npz") as f:new_truth=f["train"].copy()
    dp_old=old_data["positions"]-old_truth[:,:3];dp_new=new_data["positions"]-new_truth[:,:3]
    dr_old=orientation_error(old_data["orientations"],old_truth[:,3:]);dr_new=orientation_error(new_data["orientations"],new_truth[:,3:])
    np.testing.assert_allclose(dp_old,dp_new,atol=1e-15,rtol=0)
    np.testing.assert_allclose(dr_old,dr_new,atol=1e-12,rtol=0)
    row=dict(case=case,noise_seed=seed,dataset=str(dataset),fit_folder=str(fit_folder),
        estimated_friction=summary["estimated"]["friction"],objective_cost=summary["objective_cost"],
        same_initial_state=True,matched_position_and_rotation_noise=True,
        max_position_noise_difference_m=float(np.max(np.abs(dp_old-dp_new))),
        max_rotation_noise_difference_rad=float(np.max(np.abs(dr_old-dr_new))))
    save_json(marker,row);return row


def compare(settings):
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for source,root in (("native",settings["cross_output"]),("rk4",settings["rk4_comparison"])):
        for case in settings["cases"]:
            for seed in settings["observation_seeds"]:
                for predictor in ("mujoco_implicitfast","mujoco_rk4"):
                    r=json.loads((Path(root)/case/f"noise_{seed}"/predictor/"metrics.json").read_text())
                    rows.append(dict(source_integration=source,case=case,noise_seed=seed,predictor=predictor,
                        estimated_friction=r["estimated_friction"],known_friction_cost=r["known_friction_cost"],fitted_cost=r["fitted_cost"],
                        known_position_rmse_clean_cm=r["known_position_rmse_clean_cm"],fitted_position_rmse_clean_cm=r["fitted_position_rmse_clean_cm"],
                        known_orientation_rmse_clean_deg=r["known_orientation_rmse_clean_deg"],fitted_orientation_rmse_clean_deg=r["fitted_orientation_rmse_clean_deg"],
                        known_max_precontact_position_error_mm=r["known_max_precontact_position_error_mm"]))
    with (output/"fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    flight=[]
    for i,case in enumerate(settings["cases"]):
        seed=settings["observation_seeds"][0]
        old=reference(settings,case,seed)
        new=json.loads((Path(settings["native_source"])/case/f"noise_{seed}/metrics.json").read_text())
        config=load_config(Path(old["fit_folder"])/"fit_config.yaml")
        train=load_data(Path(old["dataset"])/"train_observations.npz")
        trajectories={}
        for method in ("native","rk4"):
            cfg=copy.deepcopy(config);cfg["simple_integration"]=method
            trajectories[method]=replay_contacts(train["trial"],[config["object"]["mass"],config["object"]["friction"]],cfg)
        first=lambda traj:np.flatnonzero(traj["contact_count"]>0)[0] if np.any(traj["contact_count"]>0) else len(traj["contact_count"])
        end=min(first(t) for t in trajectories.values())
        initial,velocity=train["trial"].initial_state()
        for method,traj in trajectories.items():
            t=traj["t"][:end]
            exact=initial[:3]+t[:,None]*velocity[:3]+.5*t[:,None]**2*np.array([0,0,train["trial"].gravity_z])
            error=1000*np.linalg.norm(traj["q"][:end,:3]-exact,axis=1)
            axes[i].plot(t,error,label=method)
            flight.append(dict(case=case,integration=method,common_contact_free_until_s=float(traj["t"][end]),max_COM_error_mm=float(error.max())))
        axes[i].set(title=case,xlabel="Time [s]",ylabel="COM error vs analytic flight [mm]")
        axes[i].grid(alpha=.2);axes[i].legend()
    labels=[f"{case}\n{method}" for case in settings["cases"] for method in ("native","rk4")]
    for j,seed in enumerate(settings["observation_seeds"]):
        selected=[next(r for r in rows if r["case"]==case and r["source_integration"]==method and r["predictor"]=="mujoco_rk4" and r["noise_seed"]==seed)
                  for case in settings["cases"] for method in ("native","rk4")]
        axes[2].scatter(np.arange(len(labels))+(j-.5)*.12,[r["estimated_friction"] for r in selected],label=f"Noise {seed}")
    axes[2].axhline(.5,color="black",linestyle=":",label="Source friction")
    axes[2].set_xticks(range(len(labels)),labels,rotation=20,ha="right",fontsize=8)
    axes[2].set(title="MuJoCo RK4 fitting each source",ylabel="Estimated friction")
    axes[2].legend(fontsize=7);axes[2].grid(alpha=.2)
    fig.suptitle("Native and improved SIMPLE source data | same initial states and noise | analytic flight is reference only")
    fig.savefig(output/"comparison.png",dpi=160);plt.close(fig)
    save_json(output/"flight.json",flight)
    text="# Native versus RK4 SIMPLE observations\n\nGenerate matched source observations from native SIMPLE, then fit MuJoCo using the existing CEM protocol. "
    text+="The earlier RK4-source results are reused. Same mass, geometry, release states, frame rate and position/local-rotation noise innovations. "
    text+="MuJoCo contact settings are unchanged; implicitfast and RK4 predictor variants are both evaluated. "
    text+="Only source integration changes between the source datasets. Friction fitting cannot correct contact-free motion through the friction parameter.\n\n"
    text+="Analytic unforced COM motion is an independent evaluation reference on a common prefix before either SIMPLE variant detects contact. "
    text+="It is never inserted into simulated states. This separates free-flight numerical error from engine-to-engine contact discrepancies. "
    text+="Cross-engine fit quality alone cannot establish which contact model matches reality, and finite CEM runs do not certify a global minimum.\n\n"
    text+="| Motion | Source integration | Common flight prefix [s] | Max COM error [mm] |\n|---|---|---:|---:|\n"
    for r in flight:text+=f"| {r['case']} | {r['integration']} | {r['common_contact_free_until_s']:.3f} | {r['max_COM_error_mm']:.6g} |\n"
    (output/"README.md").write_text(text)


def main():
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml"))
    files=[Path(__file__),Path(__file__).with_suffix(".yaml"),SCRIPTS/"cube_sysid.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",SCRIPTS/"experiments/cross_simulator.py",SCRIPTS/"optimizers.py",SCRIPTS/"task.py",SCRIPTS/"utils.py"]
    for case in settings["cases"]:
        for seed in settings["observation_seeds"]:
            r=reference(settings,case,seed)
            files += [Path(r["fit_folder"])/"fit_config.yaml"]
            files += [Path(r["dataset"])/name for name in ("train_observations.npz","truth.npz","dataset.json")]
            for predictor in ("mujoco_implicitfast","mujoco_rk4"):
                files.append(Path(settings["rk4_comparison"])/case/f"noise_{seed}"/predictor/"metrics.json")
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    manifest=dict(settings=settings,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=manifest:raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,manifest);save_config(output/"config.yaml",settings)
    jobs=[(settings,case,seed) for case in settings["cases"] for seed in settings["observation_seeds"]]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn")) as pool:
        for r in pool.map(prepare_native,jobs):print(f"Native source ready: {r['case']}, noise {r['noise_seed']}",flush=True)
    cross_simulator.main(dict(source=settings["native_source"],source_integration="native",output=settings["cross_output"],
        cases=settings["cases"],observation_seeds=settings["observation_seeds"],workers=settings["workers"],max_evaluations=300,optimizer_seed=0,
        predictors=dict(simple_native=dict(engine="simple",integrator="native"),
                        mujoco_implicitfast=dict(engine="mujoco",integrator="implicitfast"),mujoco_rk4=dict(engine="mujoco",integrator="RK4"))))
    compare(settings);print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
