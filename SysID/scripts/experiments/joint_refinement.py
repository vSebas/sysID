"""Matched native-SIMPLE joint fits; settings live in joint_refinement.yaml."""
import copy
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from cube_sysid import generate, fit, load_data, position_rmse_cm, orientation_rmse_deg
from models import cube_simple
from task import trials_from_config, orientation_error
from utils import load_config, save_config, check_integration

SETTINGS = Path(__file__).with_suffix(".yaml")


def configuration(base, settings, motion, seed, method):
    config = copy.deepcopy(base)
    config.update(simulator="simple", simple_integration="native", action="fit")
    config["object"]["friction"] = settings["friction"]
    config["trials"].pop("initial_states", None)
    config["trials"].update(motion="toss", tosses=[motion])
    config["observations"]["seed"] = seed
    config["estimation"].update(optimizer=method, seed=settings["optimizer_seed"],
        max_evaluations=settings["max_evaluations"], fit_initial_state=True,
        initial_state_warmup=settings["initial_state_warmup"], release_state_frames=3,
        refinement=dict(max_evaluations=settings["refinement_evaluations"]),
        dfols=settings["dfols"], least_squares=settings["least_squares"])
    config["estimation"]["cem"]["workers"] = settings["workers"]
    return config


def dataset_for(config, settings, motion, seed, output):
    candidate = settings.get("reuse", {}).get(motion, {}).get(seed)
    dataset = Path(candidate) if candidate else output / "1 - DATASETS" / motion / f"noise_{seed}"
    simulate = lambda trial, parameters=None: cube_simple.rollout(trial, parameters, config)
    if not (dataset / "dataset.json").exists():
        if candidate:
            raise ValueError(f"Reuse dataset does not exist: {dataset}")
        generate(config, simulate, cube_simple.SIMULATOR_VERSION, output=dataset)
    saved = load_config(dataset / "config.yaml")
    metadata = json.loads((dataset / "dataset.json").read_text())
    check_integration(config, metadata)
    if metadata["simulator_version"] != cube_simple.SIMULATOR_VERSION:
        raise ValueError(f"Saved simulator version differs: {dataset}")
    for field in ("object", "simulation", "observations"):
        if saved[field] != config[field]:
            raise ValueError(f"Dataset {field} differs: {dataset}")
    train = load_data(dataset / "train_observations.npz")
    if json.dumps(train["trial"].to_dict(), sort_keys=True) != json.dumps(trials_from_config(config)[0].to_dict(), sort_keys=True):
        raise ValueError(f"Dataset release condition differs: {dataset}")
    # Version strings alone do not prove that installed simulator behavior is unchanged.
    replay = simulate(train["trial"])
    with np.load(dataset / "train_truth_trajectory.npz") as truth:
        # Reject meaningful drift, allowing roundoff far below measurement noise.
        pose_error = max(float(np.max(np.abs(replay["q"][:, :3]-truth["q"][:, :3])))/train["sigma"],
            float(np.max(np.abs(orientation_error(replay["q"][:, 3:], truth["q"][:, 3:]))))/train["sigma_orientation"])
        interval = 1/config["observations"]["hz"]
        velocity_scale = np.r_[np.full(3, train["sigma"]), np.full(3, train["sigma_orientation"])] * np.sqrt(2)/interval
        velocity_error = float(np.max(np.abs(replay["v"]-truth["v"])/velocity_scale))
        if not np.array_equal(replay["t"], truth["t"]) or max(pose_error, velocity_error) > 1e-6:
            raise ValueError(f"Saved physics no longer replays: {dataset}; normalized pose/velocity "
                             f"errors {pose_error:g}/{velocity_error:g}. Preserve the data and use matching physics.")
    return dataset


def metrics(summary, dataset, target, motion, seed, method):
    with np.load(target / "fit_predictions.npz") as data:
        predicted = data["train_estimated"].copy()
    with np.load(dataset / "truth.npz") as data:
        truth, friction = data["train"].copy(), float(data["friction"])
    train = load_data(dataset / "train_observations.npz")
    noise = np.column_stack(((truth[:, :3]-train["positions"])/train["sigma"],
        orientation_error(truth[:, 3:], train["orientations"])/train["sigma_orientation"])).ravel()
    return dict(motion=motion, observation_seed=seed, method=method,
        estimated_friction=summary["estimated"]["friction"],
        friction_error=abs(summary["estimated"]["friction"]-friction),
        objective=summary["objective_cost"], generating_state_objective=.5*float(noise@noise),
        clean_position_rmse_cm=position_rmse_cm(predicted[:, :3], truth[:, :3]),
        clean_orientation_rmse_deg=orientation_rmse_deg(predicted[:, 3:], truth[:, 3:]),
        evaluations=summary["total_parameter_evaluations"],
        rollouts=summary["actual_training_rollouts"], seconds=summary["fitting_seconds"],
        path=str(target))


def report(output, rows, settings):
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(rows, indent=2))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    fields = ("friction_error", "objective", "clean_position_rmse_cm", "seconds")
    labels = ("Absolute friction error", "Noise-weighted pose cost", "Position RMSE vs clean trajectory [cm]", "Fit time, including warm-up [s]")
    for ax, field, label in zip(axes.flat, fields, labels):
        for i, method in enumerate(settings["methods"]):
            for j, motion in enumerate(settings["motions"]):
                values = [row[field] for row in rows if row["method"] == method and row["motion"] == motion]
                if values:
                    ax.scatter(np.full(len(values), j+(i-(len(settings["methods"])-1)/2)*.12), values, color=f"C{i}", s=30,
                               label=method if j == 0 else None)
        ax.set_xticks(range(len(settings["motions"])), settings["motions"])
        ax.set_ylabel(label); ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.suptitle("Joint state + friction | native SIMPLE | dots = independent pose-noise draws")
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def analyze(output, rows, settings, base):
    """Post-fit diagnostics only; true states never enter the optimizer."""
    from release_state import direct_release_model, _state_delta, state_from_trial, corrected_release, joint_release_residual
    from task import observe_poses
    validation = {}
    for motion in settings["analysis"]["validation_tosses"]:
        if motion in settings["motions"]:
            raise ValueError("Validation must use motions absent from fitting.")
        config = configuration(base, settings, motion, 0, "cem")
        trial = trials_from_config(config)[0]
        times = np.arange(int(np.floor(trial.duration*config["observations"]["hz"]))+1)/config["observations"]["hz"]
        clean = observe_poses(cube_simple.rollout(trial, None, config), times, "simple")
        validation[motion] = (trial, times, clean)
    save_config(output / "analysis_config.yaml", settings["analysis"])
    references = {}
    prefixes = []
    fig, axes = plt.subplots(len(settings["motions"]), len(settings["observation_seeds"]),
                             squeeze=False, figsize=(11, 9), constrained_layout=True)
    for row in rows:
        target = Path(row["path"])
        summary = json.loads((target / "summary.json").read_text())
        dataset = settings.get("reuse", {}).get(row["motion"], {}).get(row["observation_seed"])
        dataset = Path(dataset) if dataset else output / "1 - DATASETS" / row["motion"] / f"noise_{row['observation_seed']}"
        train = load_data(dataset / "train_observations.npz")
        model = direct_release_model(train, 3)
        key = f"{row['motion']}/noise_{row['observation_seed']}"
        if key not in references:
            coordinates = np.linalg.solve(model["basis"], _state_delta(state_from_trial(train["trial"]), model["state"]))
            values = np.r_[settings["friction"], coordinates]
            errors = joint_release_residual(values, [train], [model], [{}],
                lambda t,p: cube_simple.rollout(t,p,config), config["object"]["mass"])
            references[key] = dict(max_abs_true_state_coordinate=float(np.max(np.abs(coordinates))),
                true_state_inside_bounds=bool(np.all(np.abs(coordinates)<=config["estimation"]["release_state_radius"])),
                feasible_generating_objective=.5*float(errors@errors))
        row["reference_cost_gap"] = row["objective"]-references[key]["feasible_generating_objective"]
        fitted = summary["release_states"]["train"]["state"]
        delta = _state_delta(fitted, state_from_trial(train["trial"]))
        for name, values, scale in (("release_position_error_cm", delta[:3],100),
                                    ("release_orientation_error_deg",delta[3:6],180/np.pi),
                                    ("release_linear_velocity_error_m_s",delta[6:9],1),
                                    ("release_angular_velocity_error_rad_s",delta[9:],1)):
            row[name] = float(scale*np.linalg.norm(values))
        row["max_abs_fitted_state_coordinate"] = float(np.max(np.abs(summary["release_states"]["train"]["correction_coordinates"])))
        warm_steps = round(summary["release_states"]["train"]["warmup"]["end_s"]/train["trial"].dt)
        warm_rollouts = summary["initialization_training_rollouts"]
        row["integrated_physics_steps"] = warm_steps*warm_rollouts + (row["rollouts"]-warm_rollouts)*round(train["trial"].duration/train["trial"].dt)
        for motion, (trial, times, clean) in validation.items():
            predicted = observe_poses(cube_simple.rollout(trial,[config["object"]["mass"],row["estimated_friction"]],config), times,"simple")
            row[f"validation_{motion}_position_rmse_cm"] = position_rmse_cm(predicted[:,:3],clean[:,:3])
            row[f"validation_{motion}_orientation_rmse_deg"] = orientation_rmse_deg(predicted[:,3:],clean[:,3:])
        i,j = settings["motions"].index(row["motion"]),settings["observation_seeds"].index(row["observation_seed"])
        ax = axes[i,j]
        with np.load(target / "fit_predictions.npz") as history:
            costs = history["optimizer_cost"]
            ax.semilogy(np.arange(1,len(costs)+1), np.minimum.accumulate(costs),label=row["method"])
            if "refinement" in summary:
                n = summary["refinement"]["cem_evaluations"]
                with np.load(target.parent / "cem/fit_predictions.npz") as baseline:
                    prefixes.append(dict(case=key,method=row["method"],
                        identical_coordinates=bool(np.array_equal(history["optimizer_parameters"][:n],baseline["optimizer_parameters"][:n])),
                        max_abs_cost_difference=float(np.max(np.abs(costs[:n]-baseline["optimizer_cost"][:n])))))
        ax.set_title(key);ax.set_xlabel("Joint candidate evaluations (warm-up excluded)")
        ax.set_ylabel("Best noise-weighted pose cost");ax.grid(alpha=.2);ax.legend(fontsize=7)
    for i,m in enumerate(settings["motions"]):
        for j,seed in enumerate(settings["observation_seeds"]):
            ax=axes[i,j]
            ax.axhline(references[f"{m}/noise_{seed}"]["feasible_generating_objective"], color="gray",ls="--",lw=1)
            ax.axvline(settings["max_evaluations"]-settings["refinement_evaluations"],color="gray",ls=":",lw=.8)
    fig.suptitle("Joint search histories | dashed = generating-state cost; dotted = hybrid local-stage start")
    fig.savefig(output / "convergence.png",dpi=150);plt.close(fig)
    (output / "diagnostics.json").write_text(json.dumps(dict(references=references,cem_prefix_checks=prefixes,
        validation=dict(trials={name: value[0].to_dict() for name,value in validation.items()},
                        initial_state="exact configured state, post-fit diagnostic only",
                        note="Isolates fitted-physics transfer; does not validate noisy-state online prediction.")),indent=2))
    fig,axes=plt.subplots(2,len(validation),squeeze=False,figsize=(12,7),constrained_layout=True)
    cases=[(motion,seed) for motion in settings["motions"] for seed in settings["observation_seeds"]]
    for j,motion in enumerate(validation):
        for i,(suffix,label) in enumerate((("position_rmse_cm","Position RMSE [cm]"),("orientation_rmse_deg","Orientation RMSE [deg]"))):
            ax=axes[i,j]
            for method in settings["methods"]:
                values=[next(row[f"validation_{motion}_{suffix}"] for row in rows
                             if (row["motion"],row["observation_seed"])==case and row["method"]==method) for case in cases]
                ax.plot(range(len(cases)),values,"o-",label=method,ms=4)
            ax.set_xticks(range(len(cases)),[f"{m}\nnoise {seed}" for m,seed in cases],rotation=20,fontsize=7)
            ax.set_title(motion);ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle("Withheld motions | exact initial states | post-fit physics transfer, not noisy-state prediction")
    fig.savefig(output/"validation.png",dpi=150);plt.close(fig)
    report(output,rows,settings)


def main():
    settings, base = load_config(SETTINGS), load_config()
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(settings={key:value for key,value in settings.items() if key != "analysis"}, base=base)
    if (output / "protocol.yaml").exists() and load_config(output / "protocol.yaml") != protocol:
        raise ValueError("Study settings changed; select a new output folder to preserve completed results.")
    save_config(output / "protocol.yaml", protocol)
    rows = []
    for motion in settings["motions"]:
        for seed in settings["observation_seeds"]:
            config = configuration(base, settings, motion, seed, "cem")
            dataset = dataset_for(config, settings, motion, seed, output)
            for method in settings["methods"]:
                config = configuration(base, settings, motion, seed, method)
                target = output / "2 - FITS" / motion / f"noise_{seed}" / method
                summary_path = target / "summary.json"
                print(f"\n{motion} | noise {seed} | {method}", flush=True)
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text())
                else:
                    def simulate(trial, parameters=None, record_forces=False):
                        return cube_simple.rollout(trial, parameters, config, record_forces=record_forces)
                    summary = fit(config, simulate, cube_simple.SIMULATOR_VERSION, dataset=dataset,
                                  result_output=target, plots=False)
                rows.append(metrics(summary, dataset, target, motion, seed, method))
                report(output, rows, settings)
    analyze(output, rows, settings, base)
    print(f"Completed {len(rows)} fits. Summary: {output / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
