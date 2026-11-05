"""Finite perturbation diagnostic: numerical sensitivity, not a physical-accuracy ranking."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from dataclasses import replace
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
SCRIPTS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SCRIPTS))
from cube_sysid import load_data
from models import cube_simple,cube_mujoco
from task import Trial,observe_poses,orientation_error,trials_from_config
from utils import load_config


def main():
    os.chdir(SCRIPTS)
    root=Path("results/toss_0.5_rk4")
    output=root/"8 - FORWARD SENSITIVITY";output.mkdir(parents=True,exist_ok=True)
    data=root/"1 - CEM BASELINE/fast_flip/noise_11/dataset"
    train=load_data(data/"train_observations.npz");config=load_config(data/"config.yaml")
    saved=json.loads((root/"7 - JOINT BAYESIAN PILOT/local_moves/fast_flip/noise_11/summary.json").read_text())
    config["trials"]["tosses"]=["tilted_3d"]
    centers={"symmetric_fast":(train["trial"],.5),
             "fitted_fast":(replace(train["trial"],**saved["release_states"]["train"]["state"]),saved["estimated"]["friction"]),
             "tilted_3d":(trials_from_config(config)[0],.5)}
    methods={"simple":"SIMPLE: RK4 flight/native contact","mujoco":"MuJoCo: RK4"}
    times=train["times"]
    def simulate(trial,friction,method):
        if method=="simple":
            trajectory=cube_simple.rollout(trial,[1.,friction],config)
        else:
            # Override only the integrator for this diagnostic; Newton/contact settings remain unchanged.
            import mujoco
            model,data=cube_mujoco.make_simulator([1.,friction],trial,config)
            model.opt.integrator=mujoco.mjtIntegrator.mjINT_RK4
            qs=[data.qpos.copy()]
            for k in range(round(trial.duration/trial.dt)):
                mujoco.mj_step(model,data);qs.append(data.qpos.copy())
            trajectory=dict(t=np.arange(len(qs))*trial.dt,q=np.asarray(qs))
        return observe_poses(trajectory,times,method)
    directions=("height","velocity_y","spin_x","roll")
    rows=[]
    for name,(center,friction) in centers.items():
        for method in methods:
            baseline=simulate(center,friction,method)
            for direction in directions:
                for epsilon in (1e-10,1e-8,1e-6,1e-4,1e-2):
                    for sign in (-1,1):
                        value=epsilon*sign
                        if direction=="height":
                            p=np.array(center.initial_position,dtype=float);p[2]+=value;trial=replace(center,initial_position=p.tolist())
                        elif direction=="velocity_y":
                            v=np.array(center.initial_linear_velocity,dtype=float);v[1]+=value;trial=replace(center,initial_linear_velocity=v.tolist())
                        elif direction=="spin_x":
                            w=np.array(center.initial_angular_velocity,dtype=float);w[0]+=value;trial=replace(center,initial_angular_velocity=w.tolist())
                        else:
                            rotation=Rotation.from_rotvec([value,0,0])*Rotation.from_euler("xyz",center.initial_orientation_deg,degrees=True)
                            trial=replace(center,initial_orientation_deg=rotation.as_euler("xyz",degrees=True).tolist())
                        original_q,original_v=center.initial_state();changed_q,changed_v=trial.initial_state()
                        if direction=="height":applied=np.linalg.norm(changed_q[:3]-original_q[:3])
                        elif direction=="velocity_y":applied=np.linalg.norm(changed_v[:3]-original_v[:3])
                        elif direction=="spin_x":applied=np.linalg.norm(changed_v[3:]-original_v[3:])
                        else:applied=np.linalg.norm(orientation_error(changed_q[None,3:],original_q[None,3:]))
                        if not np.isclose(applied,epsilon,rtol=.001,atol=1e-15):
                            raise AssertionError("Requested perturbation was not applied.")
                        prediction=simulate(trial,friction,method)
                        positions=np.linalg.norm(prediction[:,:3]-baseline[:,:3],axis=1)*1000
                        angles=np.rad2deg(np.linalg.norm(orientation_error(prediction[:,3:],baseline[:,3:]),axis=1))
                        rows.append(dict(center=name,method=method,direction=direction,epsilon=epsilon,sign=sign,
                            max_position_mm=float(positions.max()),max_orientation_deg=float(angles.max()),
                            max_first_0p3_position_mm=float(positions[times<=.3].max()),
                            max_first_0p3_orientation_deg=float(angles[times<=.3].max()),
                            position_rmse_mm=float(np.sqrt(np.mean(positions**2))),orientation_rmse_deg=float(np.sqrt(np.mean(angles**2)))))
            print(f"Sensitivity complete: {name}, {method}",flush=True)
    (output/"metadata.json").write_text(json.dumps(dict(perturbations_verified=True,
        centers={name:dict(trial=trial.to_dict(),friction=friction) for name,(trial,friction) in centers.items()},
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/cube_mujoco.py",SCRIPTS/"models/free_motion.py"]}),indent=2))
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for name in centers:
        fig,axes=plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
        for column,direction in enumerate(directions):
            for method,label in methods.items():
                subset=[r for r in rows if r["center"]==name and r["direction"]==direction and r["method"]==method]
                eps=sorted({r["epsilon"] for r in subset})
                for ax,key in zip(axes[:,column],("max_position_mm","max_orientation_deg")):
                    values=[max(r[key] for r in subset if r["epsilon"]==e) for e in eps]
                    ax.loglog(eps,np.maximum(values,1e-12),"o-",label=label)
                    ax.grid(alpha=.2);ax.set_xlabel({"height":"Height perturbation [m]","velocity_y":"Velocity perturbation [m/s]","spin_x":"Spin perturbation [rad/s]","roll":"Roll perturbation [rad]"}[direction])
            axes[0,column].set_title(direction.replace("_"," "))
            axes[0,column].set_ylabel("Maximum position change [mm]")
            axes[1,column].set_ylabel("Maximum orientation change [deg]")
        axes[0,0].legend(fontsize=7)
        fig.suptitle(name+" | worst of +/- perturbations | same initial state and physics per method")
        fig.savefig(output/(name+".png"),dpi=160);plt.close(fig)
    (output/"README.md").write_text(
        "# Forward sensitivity diagnostic\n\nEach engine is compared against its own unperturbed trajectory. Perturbation units are meters (height), m/s (velocity_y), "
        "rad/s (spin_x), and radians (roll). Both signs are tested at dt 1 ms, duration 2 s. Samples are evaluated at 30 Hz. "
        "SIMPLE uses RK4 in flight/native contact; MuJoCo uses RK4/Newton with the existing compliant contact settings. "
        "The symmetric and generic 3D states are diagnostic known initial conditions; fitted_fast uses a data-derived fitted state. "
        "This tests numerical sensitivity and does not establish physical correctness. Tiny-perturbation amplification can reflect contact "
        "branching, numerical tolerances or genuine instability; a simulator difference alone does not identify which.\n")
    print('Saved',len(rows),'perturbation tests to',output,flush=True)


if __name__=="__main__":main()
