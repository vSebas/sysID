"""Compare serial and candidate-parallel CEM on identical recorded warm updates."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import csv,hashlib,json,time
from pathlib import Path
import sys
SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS))
import numpy as np
from cube_sysid import load_data
from optimizers import optimize
from parallel_cem import CEMEvaluator
from utils import load_config,save_config,check_integration
from models import cube_simple


def save_json(path,value):path.write_text(json.dumps(value,indent=2))


def run_sequence(settings,workers,repeat,config,trains,references):
    output=Path(settings["output"])/f"repeat_{repeat}"/f"workers_{workers}"
    output.mkdir(parents=True,exist_ok=True)
    marker=output/"sequence.json"
    if marker.exists():return json.loads(marker.read_text())
    rows=[];histories={};started_sequence=time.perf_counter()
    initial=references[next(iter(settings["groups"]))]["metrics"]["initial_friction"]
    with CEMEvaluator(config,trains,workers,initial) as evaluator:
        startup=evaluator.startup_seconds
        for group,members in settings["groups"].items():
            reference=references[group];options=reference["options"]
            evaluator.trial_count=len(members);evaluator.rollouts=0
            # Fixed recorded initial estimates isolate worker count from update-to-update drift.
            start=reference["metrics"]["initial_friction"]
            before=time.perf_counter()
            result=optimize(evaluator.residual,[start],np.asarray(options["friction_bounds"]).reshape(2,1),options,
                evaluate_batch=evaluator.batch if workers>1 else None)
            seconds=time.perf_counter()-before
            rows.append(dict(group=group,workers=workers,repeat=repeat,training_tosses=len(members),
                initial_friction=start,estimated_friction=float(result.x[0]),objective_cost=float(result.cost),
                update_seconds=seconds,startup_seconds=startup,evaluations=int(result.nfev),
                actual_fitting_rollouts=evaluator.rollouts,worker_pids=evaluator.worker_pids,
                preparation_rollouts=evaluator.preparation_rollouts))
            histories[group]=dict(parameters=result.history_x,cost=result.history_cost)
            print(f"Repeat {repeat}, {workers} worker(s), {group}: friction={result.x[0]:.8f}, time={seconds:.2f}s, evaluations={result.nfev}, rollouts={evaluator.rollouts}",flush=True)
    result=dict(workers=workers,repeat=repeat,startup_seconds=startup,
        sequence_seconds=time.perf_counter()-started_sequence,rows=rows)
    for group,history in histories.items():np.savez(output/f"{group}_history.npz",**history)
    save_json(marker,result);return result


def report(settings,sequences):
    output=Path(settings["output"])
    rows=[r for seq in sequences for r in seq["rows"]]
    for row in rows:
        baseline=next(r for r in rows if r["workers"]==1 and r["group"]==row["group"] and r["repeat"]==row["repeat"])
        basepath=output/f"repeat_{row['repeat']}/workers_1/{row['group']}_history.npz"
        actual=output/f"repeat_{row['repeat']}/workers_{row['workers']}/{row['group']}_history.npz"
        with np.load(basepath) as b,np.load(actual) as a:
            same=a["parameters"].shape==b["parameters"].shape and np.array_equal(a["parameters"],b["parameters"])
            delta=float(np.max(np.abs(a["cost"]-b["cost"]))) if same else None
        row.update(speedup=baseline["update_seconds"]/row["update_seconds"],
            friction_difference_from_serial=row["estimated_friction"]-baseline["estimated_friction"],
            relative_cost_difference_from_serial=(row["objective_cost"]-baseline["objective_cost"])/baseline["objective_cost"],
            same_candidate_history=same,max_cost_history_difference=delta)
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for group in settings["groups"]:
        baseline=np.median([r["update_seconds"] for r in rows if r["workers"]==1 and r["group"]==group])
        for workers in settings["workers"]:
            selected=[r for r in rows if r["group"]==group and r["workers"]==workers]
            summary.append(dict(group=group,workers=workers,median_update_seconds=float(np.median([r["update_seconds"] for r in selected])),
                speedup=float(baseline/np.median([r["update_seconds"] for r in selected])),
                median_startup_seconds=float(np.median([r["startup_seconds"] for r in selected])),
                max_abs_friction_difference=max(abs(r["friction_difference_from_serial"]) for r in selected),
                max_abs_relative_cost_difference=max(abs(r["relative_cost_difference_from_serial"]) for r in selected),
                identical_candidate_histories=all(r["same_candidate_history"] for r in selected)))
    save_json(output/"summary.json",dict(rows=summary,sequences=sequences))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for group in settings["groups"]:
        selected=[r for r in summary if r["group"]==group]
        axes[0].plot([r["workers"] for r in selected],[r["median_update_seconds"] for r in selected],"o-",label=group)
        axes[1].plot([r["workers"] for r in selected],[r["speedup"] for r in selected],"o-",label=group)
    for workers in settings["workers"]:
        selected=[r for r in rows if r["workers"]==workers]
        axes[2].scatter([list(settings["groups"]).index(r["group"])+.05*(workers-2) for r in selected],
            [abs(r["friction_difference_from_serial"]) for r in selected],label=f"{workers} workers")
    for ax in axes[:2]:ax.set_xticks(settings["workers"]);ax.set_xlabel("Candidate worker processes")
    axes[0].set_ylabel("Median update time [s]");axes[1].set_ylabel("Speedup over measured serial")
    axes[2].set_xticks(range(len(settings["groups"])),settings["groups"]);axes[2].set_ylabel("Absolute friction difference from serial")
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Candidate-parallel CEM | same 60-candidate cap, population 16, seed 0 | two timing repeats")
    fig.savefig(output/"comparison.png",dpi=160);plt.close(fig)
    text="# Candidate-parallel CEM\n\nOne benchmark sequence runs at a time. Only candidate evaluations within each CEM generation run concurrently. "
    text+="Each worker evaluates its candidate's training tosses serially, using fresh SIMPLE simulators and separate per-trial prediction caches. "
    text+="Ordered results and parent-side deduplication preserve candidate insertion/ranking order for identical residuals. "
    text+="Pools persist across the two updates, with startup/preparation reported separately. BLAS/OpenMP threads are configured to one per process.\n\n"
    text+="Both warm updates use their fixed saved initial estimates, the same observations and 60-candidate cap, population 16, elite fraction 0.25, normalized initial std 0.05 and seed 0. "
    text+="Different worker modes are not fed each other's estimates. Each sequence starts with fresh caches and prewarms the first-toss incumbent once per worker. "
    text+="Two repeats reverse worker-count order. Timing is descriptive, not a statistical performance guarantee. Startup and full-sequence times are in sequence.json/summary.json.\n\n"
    text+="| Training tosses | Workers | Median update [s] | Speedup | Median startup [s] | Max friction difference |\n|---|---:|---:|---:|---:|---:|\n"
    for r in summary:text+=f"| {r['group']} | {r['workers']} | {r['median_update_seconds']:.3f} | {r['speedup']:.2f} | {r['median_startup_seconds']:.3f} | {r['max_abs_friction_difference']:.3g} |\n"
    text+="\nRead numerical agreement alongside timing: native floating-point/contact sensitivity can change costs and elite selection across processes. "
    text+="This remains supplied-state identification after completed tosses; parallelism does not establish real-time or frame-by-frame operation.\n"
    (output/"README.md").write_text(text)


def main():
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml"))
    names=list(settings["groups"].values())[-1];trains=[];files=[]
    for name in names:
        source=Path(settings["source"])/name/f"noise_{settings['noise_seed']}/metrics.json"
        data=json.loads(source.read_text());folder=Path(data["dataset"])
        train=load_data(folder/"train_observations.npz");trains.append(train)
        metadata=json.loads((folder/"dataset.json").read_text())
        cfg=load_config(Path(data["fit_folder"])/"fit_config.yaml")
        if not files:config=cfg
        if any(config[k]!=cfg[k] for k in ("object","simulation","simple_integration")):raise ValueError("Dataset physics differ")
        check_integration(config,metadata)
        if metadata["simulator_version"]!=cube_simple.SIMULATOR_VERSION:raise ValueError("Source simulator version changed")
        files += [source,folder/"train_observations.npz",folder/"dataset.json"]
    references={}
    for group,members in settings["groups"].items():
        if members!=names[:len(members)]:raise ValueError("Use nested training sets")
        folder=Path(settings["sequential_reference"])/"warm"/f"noise_{settings['noise_seed']}"/group
        metrics=json.loads((folder/"metrics.json").read_text());options=load_config(folder/"optimizer_config.yaml")
        if options["optimizer"]!="cem" or options["max_evaluations"]!=60:raise ValueError("Expected recorded CEM update settings")
        references[group]=dict(metrics=metrics,options=options)
        files += [folder/"metrics.json",folder/"optimizer_config.yaml"]
    files += [Path(__file__),Path(__file__).with_suffix(".yaml"),SCRIPTS/"optimizers.py",SCRIPTS/"parallel_cem.py",SCRIPTS/"cube_sysid.py",SCRIPTS/"task.py",SCRIPTS/"utils.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py"]
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    manifest=dict(settings=settings,simulator_version=cube_simple.SIMULATOR_VERSION,
        cpu_count=os.cpu_count(),cpu_affinity=sorted(os.sched_getaffinity(0)),
        cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=manifest:raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,manifest);save_config(output/"config.yaml",settings)
    sequences=[]
    for repeat in range(settings["repetitions"]):
        order=settings["workers"] if repeat%2==0 else list(reversed(settings["workers"]))
        for workers in order:sequences.append(run_sequence(settings,workers,repeat,config,trains,references))
    report(settings,sequences);print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
