"""Independent-dataset coverage of the existing CEM/basic bootstrap intervals."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from cube_sysid import load_data, predict, residual
from experiments.cem_bootstrap import bootstrap_poses, bootstrap_statistics
from models import cube_simple
from optimizers import optimize
from utils import check_integration, load_config, save_config


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def initialize(protocols, settings):
    global STATE, SETTINGS
    SETTINGS = settings
    STATE = {}
    for name, protocol in protocols.items():
        STATE[name] = dict(protocol, caches=[{} for _ in protocol["trains"]])


def run_dataset(job):
    name, index = job
    state = STATE[name]
    config, source = state["config"], state["trains"]
    folder = Path(SETTINGS["output"]) / name / f"dataset_{index:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "interval.json"
    if marker.exists():
        return json.loads(marker.read_text())
    group = list(SETTINGS["protocols"]).index(name)
    seeds = [int(np.random.SeedSequence([SETTINGS["seed"], group, index, stream]).generate_state(1)[0])
             for stream in (0, 1)]
    calls = 0
    def simulate(trial, parameters):
        nonlocal calls
        calls += 1
        return cube_simple.rollout(trial, parameters, config)
    def poses_at(friction):
        return [predict([config["object"]["mass"], friction], train, cache, simulate)
                for train, cache in zip(source, state["caches"])]
    def noisy(centers, seed, replicate):
        trains = []
        for i, (train, center) in enumerate(zip(source, centers)):
            positions, orientations = bootstrap_poses(
                center, train["sigma"], train["sigma_orientation"], seed, replicate, i)
            trains.append(dict(train, positions=positions, orientations=orientations))
        return trains
    def refit(trains, reference, path):
        if path.exists():
            return json.loads(path.read_text())
        before = calls
        def objective(values):
            return np.concatenate([residual([config["object"]["mass"], float(values[0])], train, cache, simulate)
                                   for train, cache in zip(trains, state["caches"])])
        options = copy.deepcopy(config["estimation"])
        options.update(seed=state["optimizer_seed"], strict_budget=True)
        started = time.perf_counter()
        result = optimize(objective, [options["initial_friction"]],
                          np.array(options["friction_bounds"]).reshape(2, 1), options)
        seconds, fitting_calls = time.perf_counter() - started, calls - before
        error = objective([reference])
        reference_cost = .5 * float(error @ error)
        record = dict(estimate=float(result.x[0]), cost=float(result.cost),
                      evaluations=int(result.nfev), fitting_seconds=seconds, fitting_rollouts=fitting_calls,
                      generating_friction=float(reference), generating_cost=reference_cost,
                      known_feasible_cost_gap=max(0., float(result.cost) - reference_cost),
                      optimizer_message=str(result.message))
        if record["evaluations"] > options["max_evaluations"]:
            raise ValueError("CEM candidate budget exceeded")
        save(path, record)
        return record
    started = time.perf_counter()
    truth = float(config["object"]["friction"])
    outer = noisy(poses_at(truth), seeds[0], 0)
    point = refit(outer, truth, folder / "point.json")
    centers = poses_at(point["estimate"])
    snapshot = {}
    for i, train in enumerate(outer):
        snapshot.update({f"trial_{i}_positions": train["positions"],
                         f"trial_{i}_orientations": train["orientations"],
                         f"trial_{i}_bootstrap_center": centers[i]})
    np.savez_compressed(folder / "observations.npz", **snapshot)
    records = [refit(noisy(centers, seeds[1], b), point["estimate"], folder / f"bootstrap_{b:03d}.json")
               for b in range(SETTINGS["bootstrap_replicates"])]
    stats = bootstrap_statistics([r["estimate"] for r in records], point["estimate"], SETTINGS["confidence_level"])
    stats.pop("interpretation")
    result = dict(protocol=name, dataset=index, truth=truth, outer_seed=seeds[0], bootstrap_seed=seeds[1],
                  training_tosses=len(source), statistics=stats,
                  basic_covers=bool(stats["basic_interval"][0] <= truth <= stats["basic_interval"][1]),
                  percentile_covers=bool(stats["percentile_interval"][0] <= truth <= stats["percentile_interval"][1]),
                  point_known_feasible_gap=point["known_feasible_cost_gap"],
                  bootstrap_max_known_feasible_gap=max(r["known_feasible_cost_gap"] for r in records),
                  bootstrap_gaps_above_one=sum(r["known_feasible_cost_gap"] > 1 for r in records),
                  invocation_seconds=time.perf_counter()-started)
    save(marker, result)
    print(f"{name} dataset {index}: point={point['estimate']:.5f}, basic CI={stats['basic_interval']}, "
          f"covers={result['basic_covers']}, {result['invocation_seconds']:.1f}s", flush=True)
    return result


def summarize(settings, rows):
    output = Path(settings["output"])
    summary = dict(nominal_level=settings["confidence_level"], outer_datasets_requested=settings["outer_datasets"],
                   bootstrap_replicates=settings["bootstrap_replicates"],
                   conditioning="RK4 SIMPLE; supplied states/mass/geometry; independent 5 mm / 3 degree pose noise",
                   protocols={})
    flat = []
    for name in settings["protocols"]:
        group = sorted([r for r in rows if r["protocol"] == name], key=lambda r:r["dataset"])
        if not group:
            continue
        item = dict(completed=len(group), complete=len(group)==settings["outer_datasets"],
                    point_bias=float(np.mean([r["statistics"]["point_estimate"]-r["truth"] for r in group])),
                    maximum_point_gap=max(r["point_known_feasible_gap"] for r in group),
                    bootstrap_gaps_above_one=sum(r["bootstrap_gaps_above_one"] for r in group))
        for interval in ("basic", "percentile"):
            hits = sum(r[interval+"_covers"] for r in group)
            ci = binomtest(hits, len(group)).proportion_ci(confidence_level=.95)
            item[interval] = dict(hits=hits, coverage=hits/len(group), coverage_binomial_95_interval=[ci.low,ci.high],
                mean_width=float(np.mean([np.ptp(r["statistics"][interval+"_interval"]) for r in group])))
        summary["protocols"][name] = item
        for row in group:
            flat.append(dict(protocol=name, dataset=row["dataset"], point=row["statistics"]["point_estimate"],
                             low=row["statistics"]["basic_interval"][0], high=row["statistics"]["basic_interval"][1],
                             covers=row["basic_covers"], bootstrap_se=row["statistics"]["standard_error"]))
    summary["complete"] = all(summary["protocols"].get(n,{}).get("complete",False) for n in settings["protocols"])
    save(output/"summary.json", summary)
    if flat:
        with (output/"intervals.csv").open("w", newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return summary


def plot_results(settings, rows):
    fig, axes = plt.subplots(1, len(settings["protocols"]), figsize=(12, 6), constrained_layout=True, squeeze=False)
    for ax, name in zip(axes[0], settings["protocols"]):
        group = sorted([r for r in rows if r["protocol"]==name],key=lambda r:r["dataset"])
        for i, row in enumerate(group):
            low, high = row["statistics"]["basic_interval"]
            color = "C0" if row["basic_covers"] else "C3"
            ax.hlines(i, low, high, color=color)
            ax.plot(row["statistics"]["point_estimate"],i,".",color=color,markersize=3)
        if group:
            ax.axvline(group[0]["truth"], color="black", linestyle=":")
        ax.set(title=name.replace("_"," "), xlabel="Friction: point estimate and 95% basic interval", ylabel="Independent noisy dataset")
        ax.grid(alpha=.2)
    fig.savefig(Path(settings["output"])/"coverage.png",dpi=160)
    plt.close(fig)


def main(settings=None):
    os.chdir(SCRIPTS)
    settings = load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    if settings["outer_datasets"] < 2 or settings["bootstrap_replicates"] < 4 or settings["workers"] < 1:
        raise ValueError("Need >=2 independent datasets, >=4 bootstrap refits and >=1 worker")
    output = Path(settings["output"]);output.mkdir(parents=True, exist_ok=True)
    protocols, files = {}, [Path(__file__), SCRIPTS/"task.py",SCRIPTS/"optimizers.py",SCRIPTS/"cube_sysid.py",
        SCRIPTS/"utils.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",SCRIPTS/"experiments/cem_bootstrap.py"]
    for name, directory in settings["protocols"].items():
        directory = Path(directory)
        protocol = load_config(directory/"config.yaml")
        reference_path = Path(protocol["reference"])
        reference = json.loads(reference_path.read_text())
        config_path = Path(reference["fit_folder"])/"fit_config.yaml"
        config = load_config(config_path)
        if "dataset" in protocol:
            dataset = Path(protocol["dataset"])
        else:
            row = json.loads((Path("results/toss_0.5_rk4/9 - INITIAL STATE DIVERSITY")/
                reference["training_members"][0]/f"noise_{reference['noise_seed']}"/"metrics.json").read_text())
            dataset = Path(row["dataset"])
        metadata = json.loads((dataset/"dataset.json").read_text())
        check_integration(config,metadata)
        if config["simulator"]!="simple" or metadata["simulator_version"]!=cube_simple.SIMULATOR_VERSION:
            raise ValueError("Source simulator/version changed")
        if config["estimation"]["optimizer"]!="cem" or "initial_std" in config["estimation"]["cem"] or config["estimation"].get("release_state_frames"):
            raise ValueError("Use the reported global CEM/supplied-state estimator")
        data_files = [dataset/f"{trial}_observations.npz" for trial in metadata["trials"]]
        trains = [load_data(p) for p in data_files]
        if any(min(t["sigma"],t["sigma_orientation"]) <= 0 or t["trial"].motion!="toss" for t in trains):
            raise ValueError("Need tosses and positive observation-noise scales")
        protocols[name] = dict(config=config, trains=trains, optimizer_seed=protocol["optimizer_seed"])
        files += [directory/"config.yaml",reference_path,config_path,dataset/"dataset.json"]+data_files
        save_config(output/f"{name}_fit_config.yaml",config)
    identity = dict(settings={k:v for k,v in settings.items() if k not in ("workers","outer_datasets")},
                    version=cube_simple.SIMULATOR_VERSION,
                    sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=identity:
        raise ValueError("Inputs changed; use a new output folder")
    save(marker,identity);save_config(output/"config.yaml",settings)
    rows=[];jobs=[]
    for index in range(settings["outer_datasets"]):
        for name in protocols:
            path=output/name/f"dataset_{index:03d}"/"interval.json"
            if path.exists(): rows.append(json.loads(path.read_text()))
            else: jobs.append((name,index))
    summarize(settings,rows)
    started=time.perf_counter()
    print(f"Coverage: {len(jobs)} datasets pending, {settings['bootstrap_replicates']} inner refits each, {settings['workers']} workers",flush=True)
    with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn"),
            initializer=initialize,initargs=(protocols,settings)) as pool:
        futures=[pool.submit(run_dataset,job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result());summarize(settings,rows)
            print(f"Completed {len(rows)}/{settings['outer_datasets']*len(protocols)} intervals; elapsed {time.perf_counter()-started:.1f}s",flush=True)
    plot_results(settings,rows)
    print(json.dumps(summarize(settings,rows),indent=2),flush=True)


if __name__ == "__main__":
    main()
