"""Compare saved exact-state fits with initialization from the same noisy poses."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import fit, load_data, residual, position_rmse_cm, orientation_rmse_deg
from experiments.common import save_json
from models import cube_simple
from release_state import airborne_frames
from utils import check_integration, load_config, save_config


def run_case(case, seed, record, settings):
    dataset, baseline = Path(record["dataset"]), Path(record["fit_folder"])
    config = load_config(baseline / "fit_config.yaml")
    metadata = json.loads((dataset / "dataset.json").read_text())
    check_integration(config, metadata)
    if metadata["simulator_version"] != cube_simple.SIMULATOR_VERSION:
        raise ValueError("Saved simulator version differs")
    if config["estimation"]["optimizer"] != "cem" or len(metadata["trials"]) != 1:
        raise ValueError("Expected a single-toss CEM baseline")
    name = metadata["trials"][0]
    train = load_data(dataset / f"{name}_observations.npz")
    if train["trial"].motion != "toss":
        raise ValueError("Expected a toss")
    output = Path(settings["output"]) / case / f"noise_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "comparison.json"
    if marker.exists():
        return json.loads(marker.read_text())
    # All initialization inputs come from noisy poses, geometry and known gravity.
    frames = airborne_frames(train)
    config["estimation"]["release_state_frames"] = "auto"
    config["estimation"].setdefault("cem", {})["workers"] = settings["candidate_workers"]
    def simulate(trial, parameters=None, record_forces=False):
        return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
    print(f"{case}, noise {seed}: {frames} observed airborne poses", flush=True)
    exact = json.loads((baseline / "summary.json").read_text())
    errors = residual([exact["estimated"]["mass_kg"], exact["estimated"]["friction"]], train, {}, simulate)
    np.testing.assert_allclose(.5 * float(errors @ errors), exact["objective_cost"], rtol=1e-10)
    estimated_folder = output / "observed_release"
    if (estimated_folder / "summary.json").exists():
        estimated = json.loads((estimated_folder / "summary.json").read_text())
    else:
        estimated = fit(config, simulate, cube_simple.SIMULATOR_VERSION, dataset=dataset,
                        result_output=estimated_folder, plots=True)
    state = estimated["release_states"][name]
    assert state["diagnostics"]["frames"] == frames
    # Ground truth is read only after fitting, for evaluation.
    original = train["trial"]
    inferred = replace(original, **state["state"])
    true_q, true_v = original.initial_state()
    q, v = inferred.initial_state()
    initial_errors = dict(position_cm=float(100*np.linalg.norm(q[:3]-true_q[:3])),
        orientation_deg=float(np.rad2deg((Rotation.from_quat(true_q[3:]).inv()*Rotation.from_quat(q[3:])).magnitude())),
        linear_velocity_m_s=float(np.linalg.norm(v[:3]-true_v[:3])),
        angular_velocity_rad_s=float(np.linalg.norm(v[3:]-true_v[3:])))
    with np.load(dataset / "truth.npz") as data:
        truth = data[name].copy()
        true_friction = float(data["friction"])
    row = dict(case=case, noise_seed=seed, integration=config.get("simple_integration", "native"),
        dataset=str(dataset), exact_fit=str(baseline), observed_fit=str(estimated_folder),
        frames=frames, window_end_s=state["diagnostics"]["window_end_s"],
        initialization_errors=initial_errors, true_friction=true_friction,
        exact_friction=exact["estimated"]["friction"], observed_friction=estimated["estimated"]["friction"],
        exact_friction_error=abs(exact["estimated"]["friction"]-true_friction),
        observed_friction_error=abs(estimated["estimated"]["friction"]-true_friction),
        exact_cost=exact["objective_cost"], observed_cost=estimated["objective_cost"],
        observed_fit_seconds=estimated["fitting_seconds"], initialization_seconds=estimated["initialization_seconds"])
    for label, folder in (("exact",baseline), ("observed",estimated_folder)):
        with np.load(folder / "fit_predictions.npz") as data:
            predicted = data[f"{name}_estimated"].copy()
        row[label+"_position_rmse_clean_cm"] = position_rmse_cm(predicted[:,:3], truth[:,:3])
        row[label+"_orientation_rmse_clean_deg"] = orientation_rmse_deg(predicted[:,3:], truth[:,3:])
    fixed_train = dict(train, trial=inferred)
    error = residual([config["object"]["mass"],true_friction], fixed_train, {}, simulate)
    row["true_friction_cost_with_observed_release"] = .5*float(error@error)
    row["known_feasible_cost_gap"] = max(0., row["observed_cost"]-row["true_friction_cost_with_observed_release"])
    save_json(marker,row)
    print(f"  friction: exact {row['exact_friction']:.5f} -> observed {row['observed_friction']:.5f}",flush=True)
    return row


def write_results(output, rows):
    flat = [{**{k:v for k,v in row.items() if k!="initialization_errors"}, **row["initialization_errors"]} for row in rows]
    with (output / "results.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    save_json(output/"summary.json",dict(completed=len(rows),comparison=rows,
        limitation="Six same-simulator fits; measured release time and floor/geometry/gravity are supplied. No claim of video readiness or calibrated initialization uncertainty."))
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    labels=[f"{r['case']}\nnoise {r['noise_seed']}" for r in rows]
    x=np.arange(len(rows))
    for label,title,key in [("exact","Exact release","exact"),("observed","Observed release","observed")]:
        offset=-.16 if label=="exact" else .16
        axes[0].bar(x+offset,[r[key+"_friction"] for r in rows],.32,label=title)
        axes[2].bar(x+offset,[r[key+"_position_rmse_clean_cm"] for r in rows],.32,label=title)
    axes[0].axhline(rows[0]["true_friction"],color="black",linestyle=":")
    axes[0].set_ylabel("Estimated friction")
    axes[1].bar(x,[r["initialization_errors"]["linear_velocity_m_s"] for r in rows])
    axes[1].set_ylabel("Release linear velocity error [m/s]")
    axes[2].set_ylabel("Position RMSE vs clean truth [cm]")
    for ax in axes:
        ax.set_xticks(x,labels,rotation=30,ha="right",fontsize=7);ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8);axes[2].legend(fontsize=8)
    fig.suptitle("Same noisy observations and CEM settings | exact vs observation-derived initialization")
    fig.savefig(output/"comparison.png",dpi=160);plt.close(fig)


def main():
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml"))
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    jobs=[];files=[Path(__file__),SCRIPTS/"cube_sysid.py",SCRIPTS/"release_state.py",SCRIPTS/"task.py",
        SCRIPTS/"optimizers.py",SCRIPTS/"parallel_cem.py",SCRIPTS/"utils.py",
        SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py"]
    for case in settings["cases"]:
        for seed in settings["observation_seeds"]:
            path=Path(settings["source"])/case/f"noise_{seed}/metrics.json"
            record=json.loads(path.read_text());jobs.append((case,seed,record))
            files += [path,Path(record["fit_folder"])/"fit_config.yaml",Path(record["fit_folder"])/"summary.json"]
            files += [p for p in Path(record["dataset"]).iterdir() if p.is_file()]
    identity=dict(settings=settings,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  simulator_version=cube_simple.SIMULATOR_VERSION)
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=identity:
        raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,identity);save_config(output/"config.yaml",settings)
    rows=[]
    for case,seed,record in jobs:
        rows.append(run_case(case,seed,record,settings));write_results(output,rows)
    # Confirm this run did not modify any source dataset or saved baseline.
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in identity["sha256"].items())
    print(f"Done: {output}",flush=True)


if __name__ == "__main__":
    main()
