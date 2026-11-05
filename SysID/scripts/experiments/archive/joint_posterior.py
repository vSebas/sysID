"""Bounded joint friction/release-state emcee pilot, with checkpoint diagnostics."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
from dataclasses import replace
import sys,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
SCRIPTS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SCRIPTS))
from experiments.archive.bayesian import JointReleasePosterior,sample_release_posterior
from cube_sysid import load_data
from experiments.archive.joint_model import release_basis,corrected_trial
from release_state import estimate_release,airborne_frames
from utils import load_config,save_config,plot_results
from task import observe_poses
from models import cube_simple


def main(settings=None):
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    root=Path("results/toss_0.5_rk4");noise=settings["noise_seed"]
    dataset=root/"1 - CEM BASELINE"/f"fast_flip/noise_{noise}/dataset"
    config=load_config(dataset/"config.yaml")
    train=load_data(dataset/"train_observations.npz")
    frames=airborne_frames(train)
    state,_=estimate_release(train["times"],train["positions"],train["orientations"],train["trial"].gravity_z,train["trial"].side,frames)
    basis=release_basis(train,state,frames)
    target=JointReleasePosterior(train,config,state,basis,settings["prior"])
    bounds=config["estimation"]["friction_bounds"]
    centers=[np.r_[np.mean(bounds),np.zeros(12)]]
    paths=[root/"3 - RELEASE STATE ESTIMATION"/f"fast_flip/noise_{noise}/estimated_release/cem/summary.json",
           root/"4 - JOINT RELEASE AND FRICTION"/f"fast_flip/noise_{noise}/joint_release/summary.json",
           root/"5 - JOINT CMA-ES"/f"fast_flip/noise_{noise}/joint_cma_es/summary.json",
           root/"6 - HORIZON CONTINUATION"/f"fast_flip/noise_{noise}/horizon_continuation/summary.json"]
    for path in paths:
        if not path.exists():continue
        saved=json.loads(path.read_text());previous=saved["release_states"]["train"]["state"]
        delta=np.r_[np.array(previous["initial_position"])-state["initial_position"],
            (Rotation.from_euler("xyz",previous["initial_orientation_deg"],degrees=True)*Rotation.from_euler("xyz",state["initial_orientation_deg"],degrees=True).inv()).as_rotvec(),
            np.array(previous["initial_linear_velocity"])-state["initial_linear_velocity"],
            np.array(previous["initial_angular_velocity"])-state["initial_angular_velocity"]]
        centers.append(np.r_[saved["estimated"]["friction"],np.linalg.solve(basis,delta)])
    inputs=[dataset/"train_observations.npz",dataset/"config.yaml",Path(__file__)]+[p for p in paths if p.exists()]
    if settings.get("initialize_from_samples"):
        path=Path(settings["initialize_from_samples"])
        source_identity=json.loads((path.parent/"sampling.json").read_text())
        if (source_identity["prior"]!=settings["prior"] or source_identity["identity"]["airborne_frames"]!=frames
                or source_identity["identity"]["noise_seed"]!=noise):
            raise ValueError("Initialization chain uses a different prior or release coordinate system.")
        for filename in ("experiments/archive/joint_model.py","release_state.py","models/cube_simple.py","models/free_motion.py"):
            if source_identity["source_sha256"].get(filename)!=hashlib.sha256((SCRIPTS/filename).read_bytes()).hexdigest():
                raise ValueError("Initialization model/coordinates changed.")
        with np.load(path) as saved:
            centers.append(saved["chain"].reshape(-1,13)[int(np.argmax(saved["log_probability"]))])
        inputs.extend([path,path.parent/"sampling.json"])
    output_base=Path(settings["output"])
    if settings.get("run"):
        output_base=output_base/settings["run"]
    identity=dict(noise_seed=noise,airborne_frames=frames,
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    output=output_base/f"fast_flip/noise_{noise}"
    summary=sample_release_posterior(target,centers,output,settings["sampling"],identity)
    # Ground truth is accessed only after sampling, for evaluation and plots.
    summary["evaluation"]=dict(true_friction=float(config["object"]["friction"]),
        best_sample_absolute_error=abs(summary["estimated"]["friction"]-float(config["object"]["friction"])))
    with np.load(dataset/"truth.npz") as saved:truth={key:saved[key].copy() for key in saved.files}
    fitted=summary["release_states"]["train"]["state"]
    trial=replace(train["trial"],**fitted)
    trajectory=cube_simple.rollout(trial,[config["object"]["mass"],summary["estimated"]["friction"]],config,record_forces=True)
    prediction=observe_poses(trajectory,train["times"],"simple")
    plot_results(output,dict(train,trial=trial),dict(train_estimated=prediction),truth,trajectory,
                 [config["object"]["mass"],summary["estimated"]["friction"]])
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    save_config(output/"config.yaml",settings)
    (output/"README.md").write_text(
        "# Joint Bayesian pilot\n\nSamples friction and 12 release-state variables with emcee. Each noisy pose enters once. "
        "Airborne covariance supplies numerical coordinates and data-based initialization only; no Gaussian prior derived from those same poses is added. "
        "Physical priors are explicit in config.yaml: uniform position box, uniform velocity balls, uniform SO(3) orientation and uniform friction bounds. "
        "The orientation-chart Jacobian is included. These are assumed experimental bounds, not measured tracker calibration.\n\n"
        "Initial centers come only from noisy-pose estimates and previous estimated-state fits; known-release controls are excluded. "
        "Annealing initializes walkers; saved samples use inverse temperature one. Sampling is parallel, checkpointed and resumable. "
        "Only steps can be extended without changing inputs; burn-in changes analysis, not the target.\n\n"
        "This is a bounded pilot. Check diagnostics.sampling_checks_passed before interpreting sample quantiles. "
        "Passing autocorrelation checks still cannot rule out unvisited modes. The best joint posterior sample is not necessarily the marginal friction mode. "
        "See chain.h5, sampling.png, posterior.npz, comparison.png and summary.json.\n")
    print(json.dumps(summary["posterior_sample_statistics"]),flush=True)
    print(summary["diagnostics"]["interpretation"],flush=True)


if __name__=="__main__":
    main()
