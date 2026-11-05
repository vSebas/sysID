"""Refine release state and friction jointly; reuse the completed CEM fits."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

SCRIPTS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SCRIPTS))
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import OptimizeResult
from scipy.spatial.transform import Rotation
from cube_sysid import load_data,position_rmse_cm,orientation_rmse_deg
from experiments.archive.joint_model import corrected_trial,release_basis,refine_joint
from release_state import estimate_release,airborne_frames
from models import cube_simple
from task import observe_poses,orientation_error
from utils import load_config,save_config,plot_results,plot_friction


def save_results(output,rows):
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    labels=list(dict.fromkeys(f"{r['motion']}\nnoise {r['noise_seed']}" for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
    modes=list(dict.fromkeys(r["initialization"] for r in rows))
    for mode,offset in zip(modes,np.linspace(-.24,.24,len(modes))):
        group=[r for r in rows if r["initialization"]==mode]
        x=[labels.index(f"{r['motion']}\nnoise {r['noise_seed']}")+offset for r in group]
        for ax,key in zip(axes,("estimated_friction","position_rmse_clean_cm")):
            ax.scatter(x,[r[key] for r in group],label=mode.replace("_"," "))
            ax.set_xticks(range(len(labels)),labels,fontsize=8);ax.grid(alpha=.2)
    axes[0].axhline(.5,color="black",linestyle=":",label="True friction")
    axes[0].set_ylabel("Estimated friction");axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Position RMSE vs clean trajectory [cm]")
    fig.suptitle("Joint release/friction refinement | same noisy observations; additional search budget")
    fig.savefig(output/"summary.png",dpi=160);plt.close(fig)


def main(settings=None):
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    if "configuration" in settings:
        settings=load_config(Path(__file__).parent/settings["configuration"])
    is_cma=settings["joint"].get("optimizer")=="cma_es"
    is_continuation=settings["joint"].get("optimizer")=="continuation"
    mode="horizon_continuation" if is_continuation else "joint_cma_es" if is_cma else "joint_release"
    base,previous,output=map(Path,(settings["baseline"],settings["release_comparison"],settings["output"]))
    source_files=[Path(__file__),SCRIPTS/"experiments/archive/joint_model.py",SCRIPTS/"release_state.py",SCRIPTS/"cube_sysid.py",
                  SCRIPTS/"task.py",SCRIPTS/"utils.py",SCRIPTS/"optimizers.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py"]
    inputs=[previous/"manifest.json"]
    reference=Path(settings["joint_reference"]) if settings.get("joint_reference") else None
    if reference:
        inputs.append(reference/"manifest.json")
    for motion in settings["motions"]:
        for noise in settings["observation_seeds"]:
            inputs+=list((base/motion/f"noise_{noise}/dataset").glob("*"))
            inputs+=list((previous/motion/f"noise_{noise}").glob("*/metrics.json"))
            inputs+=list((previous/motion/f"noise_{noise}/estimated_release/cem").glob("*"))
            if reference:
                inputs.append(reference/motion/f"noise_{noise}/joint_release/metrics.json")
    signature=dict(settings=settings,simple_version=cube_simple.SIMULATOR_VERSION,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files+inputs if p.is_file()})
    output.mkdir(parents=True,exist_ok=True)
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=signature:
        raise ValueError("Inputs changed; use a new output folder.")
    marker.write_text(json.dumps(signature,indent=2))
    rows=[]
    for motion in settings["motions"]:
        for noise in settings["observation_seeds"]:
            old=previous/motion/f"noise_{noise}"
            for baseline_mode in ("known_release","estimated_release"):
                record=json.loads((old/baseline_mode/"metrics.json").read_text())
                rows.append(dict(motion=motion,noise_seed=noise,initialization=baseline_mode,
                    estimated_friction=record["estimated_friction"],friction_absolute_error=record["friction_absolute_error"],
                    objective_cost=record["objective_cost"],position_rmse_clean_cm=record["position_rmse_clean_cm"],
                    orientation_rmse_clean_deg=record["orientation_rmse_clean_deg"],
                    new_rollouts=0,prior_cem_evaluations=record["evaluations"],new_seconds=0.,prior_cem_seconds=record["fitting_seconds"]))
            if reference:
                record=json.loads((reference/motion/f"noise_{noise}/joint_release/metrics.json").read_text())
                record["initialization"]="joint_least_squares"
                rows.append(record)
            folder=output/motion/f"noise_{noise}"/mode
            completed=folder/"metrics.json"
            if completed.exists():
                row=json.loads(completed.read_text())
            else:
                print(f"Starting joint refinement: {motion}, noise {noise}",flush=True)
                started=time.perf_counter()
                dataset=base/motion/f"noise_{noise}/dataset"
                train=load_data(dataset/"train_observations.npz")
                frames=airborne_frames(train) if settings["release_state_frames"]=="auto" else settings["release_state_frames"]
                state,diagnostics=estimate_release(train["times"],train["positions"],train["orientations"],
                    train["trial"].gravity_z,train["trial"].side,frames)
                basis=release_basis(train,state,frames)
                warm=json.loads((old/"estimated_release/cem/summary.json").read_text())
                config=load_config(old/"estimated_release/cem/fit_config.yaml")
                config["estimation"]["release_state_frames"]=frames
                mass=config["object"]["mass"];bounds=config["estimation"]["friction_bounds"]
                def simulate(trial,parameters,record_forces=False):
                    return cube_simple.rollout(trial,parameters,config,record_forces=record_forces)
                use_warm=settings.get("friction_start","warm_and_midpoint")=="warm_and_midpoint"
                starts=list(dict.fromkeys((warm["estimated"]["friction"],float(np.mean(bounds))))) if use_warm else [float(np.mean(bounds))]
                prior_evaluations=warm["parameter_evaluations"] if use_warm else 0
                prior_seconds=warm["fitting_seconds"] if use_warm else 0.
                results=[]
                for initial in starts:
                    result=refine_joint(train,state,basis,initial,mass,bounds,simulate,settings["joint"])
                    results.append(result)
                    print(f"  Start {initial:.6f}: cost={result.cost:.3f}, friction={result.x[0]:.6f}, rollouts={result.nfev}",flush=True)
                best=min(results,key=lambda r:r.cost)
                result=OptimizeResult(best)
                result.history_x=np.concatenate([r.history_x for r in results])
                result.history_cost=np.concatenate([r.history_cost for r in results])
                result.nfev=sum(r.nfev for r in results)
                joint_trial=corrected_trial(train["trial"],state,basis@result.x[1:])
                trajectory=simulate(joint_trial,[mass,result.x[0]],record_forces=True)
                prediction=observe_poses(trajectory,train["times"],"simple")
                errors=np.column_stack(((prediction[:,:3]-train["positions"])/train["sigma"],
                    orientation_error(prediction[:,3:],train["orientations"])/train["sigma_orientation"])).ravel()
                np.testing.assert_allclose(.5*float(errors@errors),result.cost,rtol=1e-10)
                # Ground truth is loaded only after optimization, for diagnostics/plots.
                with np.load(dataset/"truth.npz") as data:
                    truth={key:data[key].copy() for key in data.files}
                fields=("initial_position","initial_orientation_deg","initial_linear_velocity","initial_angular_velocity")
                final_state={key:getattr(joint_trial,key) for key in fields}
                q_true,v_true=train["trial"].initial_state();q_fit,v_fit=joint_trial.initial_state()
                summary=dict(simulator="simple",simulator_version=cube_simple.SIMULATOR_VERSION,integration="rk4",
                    optimizer="horizon_continuation" if is_continuation else "joint_cma_es" if is_cma else "cem_then_joint_least_squares",estimated=dict(mass_kg=mass,friction=float(result.x[0])),
                    fitted_parameters=["friction","release_position","release_orientation","release_linear_velocity","release_angular_velocity"],
                    fixed_parameters=dict(mass_kg=mass),initial_state_source="jointly refined from noisy poses",
                    release_states=dict(train=dict(state=final_state,diagnostics=diagnostics)),
                    objective_cost=float(result.cost),new_rollouts=result.nfev,diagnostic_replays=1,
                    stages=result.get("stages",[]),history_scope="final full-horizon stage" if is_continuation else "all starts",
                    optimizer_success=bool(result.success),optimizer_message=str(result.message),
                    prior_cem_evaluations=prior_evaluations,prior_cem_seconds=prior_seconds,
                    starts=[dict(initial_friction=initial,friction=float(r.x[0]),cost=float(r.cost),rollouts=r.nfev,success=bool(r.success),message=str(r.message)) for initial,r in zip(starts,results)],
                    release_errors=dict(position_cm=float(100*np.linalg.norm(q_fit[:3]-q_true[:3])),
                        orientation_deg=float(np.rad2deg((Rotation.from_quat(q_true[3:]).inv()*Rotation.from_quat(q_fit[3:])).magnitude())),
                        linear_velocity_m_s=float(np.linalg.norm(v_fit[:3]-v_true[:3])),angular_velocity_rad_s=float(np.linalg.norm(v_fit[3:]-v_true[3:]))))
                folder.mkdir(parents=True,exist_ok=True)
                predictions=dict(train_times=train["times"],train_estimated=prediction,
                    train_force_times=trajectory["t"][:-1],train_contact_forces_world=trajectory["contact_forces_world"],
                    optimizer_parameters=result.history_x,optimizer_cost=result.history_cost)
                np.savez(folder/"fit_predictions.npz",**predictions)
                np.savez(folder/"release_scaling.npz",basis=basis,correction_coordinates=result.x[1:],
                         stage_parameters=result.get("stage_parameters",np.empty((0,13))))
                plot_results(folder,dict(train,trial=joint_trial),predictions,truth,trajectory,[mass,result.x[0]])
                plot_friction(folder,result,[1],truth)
                config["joint_refinement"]=settings["joint"]
                save_config(folder/"fit_config.yaml",config)
                summary["new_seconds"]=time.perf_counter()-started
                (folder/"summary.json").write_text(json.dumps(summary,indent=2))
                row=dict(motion=motion,noise_seed=noise,initialization=mode,estimated_friction=float(result.x[0]),
                    friction_absolute_error=abs(float(result.x[0])-float(truth["friction"])),objective_cost=float(result.cost),
                    position_rmse_clean_cm=position_rmse_cm(prediction[:,:3],truth["train"][:,:3]),
                    orientation_rmse_clean_deg=orientation_rmse_deg(prediction[:,3:],truth["train"][:,3:]),
                    new_rollouts=result.nfev,prior_cem_evaluations=prior_evaluations,new_seconds=summary["new_seconds"],prior_cem_seconds=prior_seconds)
                completed.write_text(json.dumps(row,indent=2))
            rows.append(row);save_results(output,rows)
            print(f"Saved {motion}, noise {noise}: friction={row['estimated_friction']:.6f}",flush=True)
    if is_continuation:
        (output/"README.md").write_text(
            "# Horizon continuation\n\nStarts from a release state fitted to the confidently airborne prefix. "
            "The prefix is selected using noisy cube geometry above the known floor, with conservative noise margins. "
            "The joint fit then grows from first-impact windows to 1 second and the entire observation record. "
            "Every stage reuses the previous state/friction estimate within a fixed coordinate system and search box.\n\n"
            "All observations appear exactly once in the final weighted pose objective; early stages only initialize that final fit. "
            "No true state, contact time or parameter initializes the estimator. Local airborne covariance supplies scales and bounds, not an extra likelihood. "
            "The final stage uses smaller absolute finite-difference steps. This experiment changes both initialization and search schedule, not physics.\n\n"
            "summary.json records every stage and its rollout count; friction.png shows the final full-horizon stage only. "
            "results.csv compares against the reused controls. Budgets differ, so this is not an equal-cost optimizer ranking. "
            "This remains bounded local point estimation, not a global solution or Bayesian marginalization. Existing results remain unchanged.\n")
    elif is_cma:
        (output/"README.md").write_text(
            "# Joint CMA-ES pilot\n\nFast flip, observation-noise realizations 10 and 11. Uses the existing pycma wrapper "
            "to search friction and 12 release-state coordinates jointly. Starts at the friction-bound midpoint and pose-estimated release state. "
            "Known/fixed-state and joint least-squares results are reused as references; no CEM warm start is used.\n\n"
            f"Budget: {settings['joint']['evaluations_per_start']} distinct optimization rollouts per case, plus one plotting replay. "
            f"Search seed: {settings['joint'].get('seed',0)}. Initial sigma: {settings['joint'].get('cma_es',{}).get('sigma0',.3)} in normalized bound coordinates. "
            "Population size follows pycma defaults. State bounds and the correlated flight-derived scaling match the LS experiment.\n\n"
            "The objective is unchanged: half the squared norm of noise-normalized position and relative-orientation residuals, all poses counted once. "
            "Covariance sets release coordinates/search limits; no extra prior is added. This is point estimation, not Bayesian inference. "
            "True parameters are used only for evaluation. Different methods used different budgets; this is a search diagnostic, not an equal-cost ranking.\n\n"
            "See results.csv, summary.png and per-case plots/summaries. Resume by running the same command; completed cases are skipped. "
            "A lower objective or a CMA-ES stop flag does not establish correct friction or global convergence.\n")
    else:
        (output/"README.md").write_text(
        "# Joint release-state and friction refinement\n\nReuses the previous known/fixed-release results and CEM friction warm starts. "
        "Jointly adjusts friction and 12 release-state coordinates with bounded SciPy trust-region least squares. "
        "Two local starts use the prior CEM friction and the midpoint of its allowed range; no true parameter initializes the solver.\n\n"
        "The objective remains half the squared norm of position and relative-orientation residuals divided by their noise standard deviations. "
        "All noisy poses are counted once. Local airborne covariance sets correlated parameter scales and a finite search box; "
        "it is not added as a second likelihood/prior term. This is joint point estimation, not Bayesian marginalization.\n\n"
        f"Each start allows {settings['joint']['evaluations_per_start']} new optimization rollouts including Jacobian probes, plus one final replay per case for plots. "
        "Default finite differences are 0.001 in friction and 0.05 in scaled state coordinates. "
        "Bounds on release corrections are a local four-unit box in covariance coordinates, not a calibrated confidence region. "
        "This is a local search: lower pose cost need not mean more accurate friction, and success flags do not establish global convergence.\n\n"
        "results.csv and summary.png compare known, fixed-estimated and joint release states. New work is additional to the reused CEM fits, "
        "so this is not an equal-computation optimizer ranking. Per-case folders contain summaries, pose/velocity/force plots, friction history and scaling. "
        "Assumptions remain known release time, airborne initialization, uniform cube, resolved orientation symmetry and no rotational aliasing. "
        "Rerunning skips completed cases. Existing datasets and results are unchanged.\n")
    print(f"Done: {output}",flush=True)


if __name__=="__main__":
    main()
