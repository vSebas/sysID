"""Parametric bootstrap for the existing CEM estimator, with search-seed controls."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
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
import numpy as np
from scipy.spatial.transform import Rotation
from cube_sysid import load_data, residual
from experiments.common import save_json
from models import cube_simple
from optimizers import optimize
from task import observe_poses, orientation_error
from utils import load_config, save_config, check_integration


def bootstrap_poses(center, sigma, sigma_orientation, seed, replicate, trial=0):
    # Simulate the measurement process at fitted poses, preserving timestamps.
    rng=np.random.default_rng(np.random.SeedSequence([seed,replicate] if trial==0 else [seed,replicate,trial]))
    positions=center[:,:3]+rng.normal(0,sigma,center[:,:3].shape)
    noise=Rotation.from_rotvec(rng.normal(0,sigma_orientation,(len(center),3)))
    orientations=(Rotation.from_quat(center[:,3:])*noise).as_quat()
    return positions,orientations


def bootstrap_statistics(estimates,point,level=.95):
    estimates=np.asarray(estimates,dtype=float)
    if len(estimates)<2 or not np.isfinite(estimates).all():raise ValueError("Need at least two finite bootstrap estimates")
    alpha=(1-level)/2
    low,high=np.quantile(estimates,[alpha,1-alpha])
    return dict(replicates=len(estimates),point_estimate=float(point),mean=float(estimates.mean()),
        bootstrap_bias=float(estimates.mean()-point),standard_error=float(estimates.std(ddof=1)),
        percentile_interval=[float(low),float(high)],basic_interval=[float(2*point-high),float(2*point-low)],
        confidence_level=level,interpretation="Preliminary parametric-bootstrap intervals, not posterior credible intervals; coverage untested")


def initialize_worker(config,trains,centers,positions,orientations,settings,reference):
    global STATE
    STATE=dict(config=config,trains=trains,centers=centers,positions=positions,orientations=orientations,
               settings=settings,reference=reference,caches=[{} for train in trains])


def run_refit(job):
    kind,replicate,seed=job
    state=STATE;settings=state["settings"]
    output=Path(settings["output"])/kind/("original" if replicate is None else f"draw_{replicate:03d}")/f"seed_{seed}"
    marker=output/"metrics.json"
    if marker.exists():return json.loads(marker.read_text())
    config=state["config"];trains=[dict(train) for train in state["trains"]];point=state["reference"]["estimated_friction"]
    for i,data in enumerate(trains):
        if replicate is not None:
            data.update(positions=state["positions"][i][replicate],orientations=state["orientations"][i][replicate])
    data_hash=hashlib.sha256(b"".join(data["positions"].tobytes()+data["orientations"].tobytes() for data in trains)).hexdigest()
    calls=0
    def simulate(trial,parameters):
        nonlocal calls
        calls+=1
        return cube_simple.rollout(trial,parameters,config)
    def objective(values):
        return np.concatenate([residual([config["object"]["mass"],float(values[0])],data,cache,simulate)
                               for data,cache in zip(trains,state["caches"])])
    options=copy.deepcopy(config["estimation"]);options.update(seed=seed,strict_budget=True)
    if options["optimizer"]!="cem" or "initial_std" in options["cem"]:raise ValueError("Preserve the original global CEM estimator")
    started=time.perf_counter()
    reused=replicate is None and seed==settings["optimizer_seed"]
    if reused:
        reference=state["reference"]
        estimate=point;nfev=reference["evaluations"];seconds=reference["fitting_seconds"];rollouts=reference["training_rollouts"]
        message="Reused original seed-0 point fit; cost replayed"
    else:
        result=optimize(objective,
            [options["initial_friction"]],np.asarray(options["friction_bounds"]).reshape(2,1),options)
        seconds=time.perf_counter()-started;rollouts=calls;estimate=float(result.x[0]);nfev=int(result.nfev);message=str(result.message)
        if nfev>options["max_evaluations"]:raise ValueError("Candidate budget exceeded")
    # A generating-parameter reference is evaluated after optimization; it is not injected into CEM.
    errors=objective([estimate])
    cost=.5*float(errors@errors)
    errors=objective([point])
    point_cost=.5*float(errors@errors)
    row=dict(kind=kind,replicate=replicate,optimizer_seed=seed,observations_sha256=data_hash,training_tosses=len(trains),
        generating_friction=point if replicate is not None else None,estimated_friction=estimate,
        objective_cost=cost,generating_or_reference_cost=point_cost,known_feasible_cost_gap=max(0.,cost-point_cost),
        fitting_seconds=seconds,parameter_evaluations=nfev,actual_fitting_rollouts=rollouts,
        reused_original_fit=reused,optimizer_message=message)
    output.mkdir(parents=True,exist_ok=True);save_json(marker,row)
    print(f"{kind}, draw {replicate}, seed {seed}: friction={estimate:.6f}, fit={seconds:.1f}s, gap={row['known_feasible_cost_gap']:.3f}",flush=True)
    return row


def write_results(output,rows,settings,point):
    rows=sorted(rows,key=lambda r:(r["kind"],-1 if r["replicate"] is None else r["replicate"],r["optimizer_seed"]))
    with (output/"refits.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    primary=sorted([r for r in rows if r["kind"]=="bootstrap"],key=lambda r:r["replicate"])
    if len(primary)<2:return
    estimates=np.array([r["estimated_friction"] for r in primary])
    statistics=bootstrap_statistics(estimates,point)
    controls=[r for r in rows if r["kind"]=="optimizer_control"]
    original=[r for r in controls if r["replicate"] is None]
    paired=[]
    for rep in settings["paired_replicates"]:
        group=[r for r in primary+controls if r["replicate"]==rep]
        if len(group)>1:
            if len({r["observations_sha256"] for r in group})!=1:raise ValueError("Paired controls use different observations")
            paired.append(dict(replicate=rep,estimates={r["optimizer_seed"]:r["estimated_friction"] for r in group},
                parameter_range=float(np.ptp([r["estimated_friction"] for r in group])),
                cost_range=float(np.ptp([r["objective_cost"] for r in group]))))
    summary=dict(method="parametric bootstrap of CEM",conditioning="Known mass, geometry, release states and independent pose-noise model",
        posterior=False,training_tosses=rows[0].get("training_tosses",1),statistics=statistics,requested_replicates=settings["replicates"],complete=len(primary)==settings["replicates"],
        optimizer_controls=dict(original_estimates={r["optimizer_seed"]:r["estimated_friction"] for r in original},
            original_parameter_range=float(np.ptp([r["estimated_friction"] for r in original])) if original else None,
            paired=paired,interpretation="Search-seed diagnostics, not an exact variance decomposition"),
        bootstrap_known_feasible_gaps=dict(maximum=max(r["known_feasible_cost_gap"] for r in primary),
            count_above_one_cost_unit=sum(r["known_feasible_cost_gap"]>1 for r in primary)),
        total_new_fitting_rollouts=sum(r["actual_fitting_rollouts"] for r in rows if not r["reused_original_fit"]),
        noise_and_algorithm_note="Fixed primary optimizer seed; changing data can still alter CEM search success. Keep all refits, including poor ones.")
    if len(primary)>=4:
        summary["first_half_statistics"]=bootstrap_statistics(estimates[:len(estimates)//2],point)
    save_json(output/"summary.json",summary)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    axes[0].hist(estimates,bins=min(12,len(estimates)),alpha=.7,label="CEM bootstrap refits")
    axes[0].axvline(point,color="black",linestyle=":",label="Original estimate / generator")
    axes[0].axvspan(*statistics["percentile_interval"],alpha=.15,color="orange",label="Empirical 95% estimate range")
    axes[0].set(xlabel="Estimated friction",ylabel="Refit count",title="Bootstrap distribution, not a posterior")
    counts=np.arange(2,len(estimates)+1)
    axes[1].plot(counts,[estimates[:n].std(ddof=1) for n in counts],"o-",markersize=3)
    axes[1].set(xlabel="Bootstrap refits",ylabel="Bootstrap standard error",title="Finite-replicate stability")
    labels=["Original"]+[f"Draw {n}" for n in settings["paired_replicates"]]
    for seed in settings["control_optimizer_seeds"]:
        group=controls+([r for r in primary if r["replicate"] in settings["paired_replicates"]] if seed==settings["optimizer_seed"] else [])
        group=[r for r in group if r["optimizer_seed"]==seed]
        axes[2].scatter([0 if r["replicate"] is None else 1+settings["paired_replicates"].index(r["replicate"]) for r in group],
            [r["estimated_friction"] for r in group],label=f"CEM seed {seed}")
    axes[2].axhline(point,color="black",linestyle=":")
    axes[2].set_xticks(range(len(labels)),labels);axes[2].set(ylabel="Estimated friction",title="Same-data search-seed controls")
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=6);axes[2].legend(fontsize=7)
    fig.suptitle(f"CEM + parametric-bootstrap uncertainty | {len(primary)} noise draws | {rows[0].get('training_tosses',1)} toss(es) | supplied initial states")
    fig.savefig(output/"uncertainty.png",dpi=160);plt.close(fig)



def write_comparison(output,previous):
    summaries=[json.loads((root/"summary.json").read_text()) for root in (previous,output)]
    stats=[r["statistics"] for r in summaries]
    estimates=[]
    for root in (previous,output):
        with (root/"refits.csv").open() as stream:
            records=list(csv.DictReader(stream))
        estimates.append(np.array([float(r["estimated_friction"]) for r in records if r["kind"]=="bootstrap"]))
    ratio=stats[1]["standard_error"]/stats[0]["standard_error"]
    width_ratio=np.ptp(stats[1]["basic_interval"])/np.ptp(stats[0]["basic_interval"])
    result=dict(single=stats[0],pooled=stats[1],standard_error_ratio=float(ratio),basic_interval_width_ratio=float(width_ratio),
        caveat="Each parametric bootstrap is local to its own fitted generator. This does not isolate a pure data-count or information effect; coverage is untested.")
    save_json(output/"comparison.json",result)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    colors=["C0","C1"];labels=["One toss","Three tosses"]
    errors=[x-stat["point_estimate"] for x,stat in zip(estimates,stats)]
    bins=np.histogram_bin_edges(np.concatenate(errors),bins=12)
    for i,(x,stat,label) in enumerate(zip(errors,stats,labels)):
        axes[0].hist(x,bins=bins,histtype="step",linewidth=1.7,color=colors[i],label=f"{label}: SE={stat['standard_error']:.5f}")
        axes[1].hlines(i,*stat["basic_interval"],color=colors[i],linewidth=3)
        axes[1].scatter(stat["point_estimate"],i,color=colors[i],zorder=3)
    axes[0].axvline(0,color="black",linestyle=":");axes[0].set(xlabel="Bootstrap estimate minus its generating coefficient",ylabel="Refit count",title="Centered estimator variability")
    axes[0].legend(fontsize=8)
    axes[1].set_yticks([0,1],labels);axes[1].set(xlabel="Friction",title="Point estimates and preliminary 95% basic intervals")
    axes[1].axvline(.5,color="black",linestyle=":",label="Synthetic truth (evaluation)");axes[1].legend(fontsize=7)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle(f"CEM bootstrap: one versus three tosses | SE ratio={ratio:.3f} | draws {stats[0]['replicates']}/{stats[1]['replicates']}")
    fig.savefig(output/"comparison.png",dpi=160);plt.close(fig)

def main(settings=None):
    os.chdir(SCRIPTS)
    settings=load_config(Path(__file__).with_suffix(".yaml")) if settings is None else settings
    if settings["replicates"]<4 or max(settings["paired_replicates"],default=-1)>=settings["replicates"]:raise ValueError("Use at least 4 draws and valid paired indices")
    reference=json.loads(Path(settings["reference"]).read_text())
    if reference["training_tosses"]<1:raise ValueError("Need at least one training toss")
    fit_folder=Path(reference["fit_folder"]);config=load_config(fit_folder/"fit_config.yaml")
    if config.get("simple_integration")!="rk4" or config["estimation"].get("release_state_frames") is not None:raise ValueError("Use supplied-state RK4 data")
    if "dataset" in settings:
        dataset=Path(settings["dataset"])
    else:
        source=Path('results/toss_0.5_rk4/9 - INITIAL STATE DIVERSITY')/reference["training_members"][0]/f"noise_{reference['noise_seed']}/metrics.json"
        dataset=Path(json.loads(source.read_text())["dataset"])
    metadata=json.loads((dataset/"dataset.json").read_text());check_integration(config,metadata)
    if metadata["simulator_version"]!=cube_simple.SIMULATOR_VERSION:raise ValueError("Source model version changed")
    names=metadata["trials"]
    trains=[load_data(dataset/f"{name}_observations.npz") for name in names]
    if len(trains)!=reference["training_tosses"]:raise ValueError("Reference/dataset trial counts differ")
    if any(min(train["sigma"],train["sigma_orientation"])<=0 for train in trains):raise ValueError("Positive noise scales required")
    if any(train["simulator"]!="simple" or train["trial"].motion!="toss" for train in trains):raise ValueError("Use SIMPLE toss observations")
    files=[Path(__file__),SCRIPTS/"optimizers.py",SCRIPTS/"cube_sysid.py",SCRIPTS/"utils.py",SCRIPTS/"task.py",SCRIPTS/"models/cube_simple.py",SCRIPTS/"models/free_motion.py",
        SCRIPTS/"experiments/common.py",Path(settings["reference"]),fit_folder/"fit_config.yaml",dataset/"dataset.json"]
    files += [dataset/f"{name}_observations.npz" for name in names]
    if settings.get("comparison"):
        files += [Path(settings["comparison"])/name for name in ("summary.json","refits.csv","config.yaml")]
        previous=load_config(Path(settings["comparison"])/"config.yaml")
        old_reference=json.loads(Path(previous["reference"]).read_text())
        old_config=load_config(Path(old_reference["fit_folder"])/"fit_config.yaml")
        if any(old_config[key]!=config[key] for key in ("object","simulation","estimation")):raise ValueError("Comparison uses different physics or CEM settings")
        if any(previous[key]!=settings[key] for key in ("bootstrap_seed","optimizer_seed","control_optimizer_seeds","paired_replicates")):raise ValueError("Comparison settings differ")
    identity=dict(settings={k:v for k,v in settings.items() if k!="replicates"},simulator_version=cube_simple.SIMULATOR_VERSION,
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    output=Path(settings["output"]);output.mkdir(parents=True,exist_ok=True)
    marker=output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError("Inputs changed; use a new output folder")
    save_json(marker,identity);save_config(output/"config.yaml",settings)
    data_path=output/"bootstrap_observations.npz"
    centers=[];positions=[];orientations=[];snapshot={}
    with np.load(data_path) if data_path.exists() else nullcontext(None) as saved:
        for i,(name,train) in enumerate(zip(names,trains)):
            key=name+"_"
            if saved is not None:
                # Accept the previous single-toss snapshot layout when reading it.
                old_key=key if key+"center" in saved.files else ""
                center=saved[old_key+"center"].copy()
                old_positions=saved[old_key+"positions"].copy();old_orientations=saved[old_key+"orientations"].copy()
                if len(old_positions)>settings["replicates"]:raise ValueError("Do not shrink a completed bootstrap run")
            else:
                trajectory=cube_simple.rollout(train["trial"],[config["object"]["mass"],reference["estimated_friction"]],config)
                center=observe_poses(trajectory,train["times"],"simple")
                old_positions=old_orientations=None
            draws=[bootstrap_poses(center,train["sigma"],train["sigma_orientation"],settings["bootstrap_seed"],rep,i) for rep in range(settings["replicates"])]
            p=np.stack([d[0] for d in draws]);q=np.stack([d[1] for d in draws])
            if old_positions is not None:
                np.testing.assert_array_equal(p[:len(old_positions)],old_positions)
                np.testing.assert_array_equal(q[:len(old_orientations)],old_orientations)
            centers.append(center);positions.append(p);orientations.append(q)
            snapshot.update({key+"center":center,key+"times":train["times"],key+"positions":p,key+"orientations":q,
                key+"sigma_position":train["sigma"],key+"sigma_orientation":train["sigma_orientation"],key+"trial_json":json.dumps(train["trial"].to_dict())})
    np.savez(data_path,**snapshot)
    jobs=[("optimizer_control",None,seed) for seed in settings["control_optimizer_seeds"]]
    jobs += [("bootstrap",i,settings["optimizer_seed"]) for i in range(settings["replicates"])]
    jobs += [("optimizer_control",i,seed) for i in settings["paired_replicates"] for seed in settings["control_optimizer_seeds"] if seed!=settings["optimizer_seed"]]
    import multiprocessing as mp
    rows=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=settings["workers"],mp_context=mp.get_context("spawn"),initializer=initialize_worker,
        initargs=(config,trains,centers,positions,orientations,settings,reference)) as pool:
        futures=[pool.submit(run_refit,job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result());write_results(output,rows,settings,reference["estimated_friction"])
            print(f"Completed {len(rows)}/{len(jobs)} refits",flush=True)
    text="# CEM + parametric-bootstrap uncertainty\n\nGenerate noisy poses at the fitted friction, then refit with the unchanged CEM estimator. "
    text+=f"This pilot uses {len(trains)} toss(es), supplied mass/geometry/release states, saved noise scales (5 mm / 3 deg per component), and independent Gaussian measurement noise. "
    text+="No original noisy observations are perturbed a second time. Sampling times remain fixed; no frame resampling is used.\n\n"
    text+="Primary bootstrap refits fix CEM seed 0. Original-data and paired-draw controls vary only the CEM seed. "
    text+="These diagnose search variability, not an exact variance decomposition. Every refit uses the original global CEM population 64, elite fraction 0.25, initial friction 0.15 and 300-candidate cap. "
    text+="Per-worker pure-prediction caches are shared across refits; candidate counts and actual fitting rollouts differ. Diagnostic generating-point evaluations are outside fitting counts.\n\n"
    text+="summary.json reports bootstrap standard error, estimated bias, percentile interval and basic/reverse-percentile interval. "
    text+="With 30 replicates, 95% tails are preliminary; coverage has not been tested. These are not posterior credible intervals or CEM elite covariance. "
    text+="Fixed-state, same-model bootstrap does not include release uncertainty, geometry error, tracker bias/correlation/dropouts or missing physics. "
    text+="Keep poor optimizer refits in the distribution and inspect their known-feasible cost gaps. Increasing replicates reuses completed refits and preserves the generated-data prefix.\n\n"
    text+=f"Current invocation wall time: {time.perf_counter()-started:.1f} seconds.\n"
    (output/"README.md").write_text(text)
    if settings.get("comparison"):write_comparison(output,Path(settings["comparison"]))
    print(f"Done: {output}",flush=True)


if __name__=="__main__":main()
