"""Resumable tuned joint-estimator comparison; every fit uses the same warm-up.

Each batch shares four candidate CPUs; independent validation batches can
overlap as recorded in concurrency.json. Wall times under study load are
observational; the timing stage runs separately with four candidate workers. Edit the neighboring YAML, not command-line arguments.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import copy
import hashlib
import importlib.metadata
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cube_sysid import load_data,position_rmse_cm,orientation_rmse_deg
from experiments.joint_global import study,config_for
from experiments.joint_refinement import dataset_for
from models import cube_simple
from optimizers import optimize
from parallel_cem import CEMEvaluator
from release_state import direct_release_model,airborne_frames,state_from_trial,_state_delta
from task import orientation_error
from utils import load_config,save_config

SETTINGS=Path(__file__).with_suffix('.yaml')


def merge(left,right):
    result=copy.deepcopy(left)
    for key,value in right.items():
        result[key]=merge(result.get(key,{}),value) if isinstance(value,dict) else copy.deepcopy(value)
    return result


def base_config(settings,motion,noise):
    global_settings=load_config(settings['source_settings']);_,common,base=study(global_settings)
    config=config_for(base,common,global_settings,motion,noise,'differential_evolution',0)
    return config,common


def data_path(settings,case):
    config,common=base_config(settings,case['motion'],case['observation_seed'])
    return dataset_for(config,common,case['motion'],case['observation_seed'],Path(settings['output']))


def preparation(settings,case):
    motion,noise=case['motion'],case['observation_seed'];config,_=base_config(settings,motion,noise)
    dataset=data_path(settings,case);train=load_data(dataset/'train_observations.npz')
    model=direct_release_model(train,3)
    output=Path(settings['output'])/'0 - SHARED INITIALIZATION'/motion/f'noise_{noise}'
    if (output/'summary.json').exists():return output
    output.mkdir(parents=True,exist_ok=True)
    source=Path(settings['source_root'])/'2 - FITS'/motion/f'noise_{noise}'/'differential_evolution'
    if (source/'summary.json').exists():
        old=json.loads((source/'summary.json').read_text())
        with np.load(source/'fit_predictions.npz') as d:
            if not np.array_equal(d['train_release_basis'],model['basis']):raise ValueError('Historical initializer basis differs')
            initial=d['optimizer_parameters'][0].copy();warm_x=d['train_initialization_parameters'].copy();warm_j=d['train_initialization_cost'].copy()
        if old['release_states']['train']['initial_state']!=model['state']:raise ValueError('Historical noisy starting pose differs')
        seconds=None;reused=str(source)
    else:
        count=airborne_frames(train);duration=float(np.ceil(train['times'][count-1]/train['trial'].dt)*train['trial'].dt)
        short=dict(train,times=train['times'][:count],positions=train['positions'][:count],orientations=train['orientations'][:count],trial=replace(train['trial'],duration=duration))
        options=copy.deepcopy(config['estimation']);options.update(optimizer='cem',seed=0,max_evaluations=1000,strict_budget=True)
        options['cem']=dict(population_size=128,elite_fraction=.25,initial_std=.15)
        started=time.perf_counter()
        with CEMEvaluator(config,[short],settings['warmup_workers'],release_models=[model]) as evaluator:
            def batch(xs):return evaluator.batch([np.r_[options['initial_friction'],x] for x in xs])
            warm=optimize(lambda x:batch([x])[0],np.zeros(12),[np.full(12,-3.),np.full(12,3.)],options,evaluate_batch=batch)
        initial=np.r_[options['initial_friction'],warm.x];warm_x,warm_j=warm.history_x,warm.history_cost
        seconds=time.perf_counter()-started;reused=None
    if len(warm_j)!=1000:raise ValueError('Common warm-up must have 1000 evaluations')
    np.savez(output/'warmup.npz',initial=initial,basis=model['basis'],parameters=warm_x,cost=warm_j)
    (output/'summary.json').write_text(json.dumps(dict(dataset=str(dataset),state=model['state'],evaluations=1000,seconds=seconds,reused=reused,
        observation_sha256=hashlib.sha256((dataset/'train_observations.npz').read_bytes()).hexdigest()),indent=2))
    return output


def options_for(settings,config,method,name,seed,budget):
    options=copy.deepcopy(config['estimation'])
    options.update(optimizer=method,seed=seed,max_evaluations=budget,strict_budget=True)
    options['cem'].update(initial_std=.05,global_indices=[0],population_size=128,elite_fraction=.25)
    return merge(options,settings['configurations'][method][name])


def run_one(job):
    settings,case,method,name,seed,stage,budget,workers=job
    target=Path(settings['output'])/stage/case['motion']/f"noise_{case['observation_seed']}"/method/name/f'seed_{seed}'
    if (target/'summary.json').exists():
        row=json.loads((target/'summary.json').read_text())
        if row.get('status')=='completed':return row
    target.mkdir(parents=True,exist_ok=True)
    try:
        warm=Path(settings['output'])/'0 - SHARED INITIALIZATION'/case['motion']/f"noise_{case['observation_seed']}"
        meta=json.loads((warm/'summary.json').read_text());train=load_data(Path(meta['dataset'])/'train_observations.npz')
        with np.load(warm/'warmup.npz') as d:initial=d['initial'].copy();model=dict(state=meta['state'],basis=d['basis'].copy())
        config,_=base_config(settings,case['motion'],case['observation_seed'])
        options=options_for(settings,config,method,name,seed,budget)
        lower=np.r_[options['friction_bounds'][0],np.full(12,-options['release_state_radius'])]
        upper=np.r_[options['friction_bounds'][1],np.full(12,options['release_state_radius'])]
        source=None;result=None;seconds=None;reused=False
        if stage=='2 - SETTINGS TUNING' and name=='baseline' and seed==0:
            base=Path(settings['baseline_root'] if method in ('cem','cem_dfols','cem_least_squares') else settings['source_root'])
            candidate=base/'2 - FITS'/case['motion']/f"noise_{case['observation_seed']}"/method
            if (candidate/'summary.json').exists():source=candidate
        with CEMEvaluator(config,[train],workers,release_models=[model]) as evaluator:
            if source is not None:
                old=json.loads((source/'summary.json').read_text())
                with np.load(source/'fit_predictions.npz') as d:
                    xs=d['optimizer_parameters'].copy();costs=d['optimizer_cost'].copy()
                    compatible=np.array_equal(d['train_release_basis'],model['basis']) and np.array_equal(xs[0],initial)
                if compatible and len(xs)<=budget:
                    best=xs[np.argmin(costs)];item=evaluator.replay([best])[0][0]
                    residual=pose_residual(item['poses'],train);replay=.5*float(residual@residual)
                    if np.isclose(replay,old['objective_cost'],rtol=1e-6,atol=1e-4):
                        from scipy.optimize import OptimizeResult
                        result=OptimizeResult(x=best,cost=replay,nfev=len(xs),history_x=xs,history_cost=costs,success=old['optimizer_success'],message=old['optimizer_message'])
                        reused=True
            if result is None:
                started=time.perf_counter()
                result=optimize(evaluator.residual,initial,[lower,upper],options,evaluate_batch=evaluator.batch)
                seconds=time.perf_counter()-started;item=evaluator.replay([result.x])[0][0]
                residual=pose_residual(item['poses'],train);replay=.5*float(residual@residual)
            if not np.isclose(replay,result.cost,rtol=1e-6,atol=1e-4):raise ValueError(f'Worker replay differs: {replay}/{result.cost}')
            rollouts=evaluator.rollouts;startup=evaluator.startup_seconds
        if len(result.history_x)>budget or np.any(result.history_x<lower-1e-12) or np.any(result.history_x>upper+1e-12):raise ValueError('Candidate budget/bounds violated')
        if not np.isclose(min(result.history_cost),result.cost,rtol=1e-6,atol=1e-4):raise ValueError('Best evaluated candidate was not retained')
        # All truth access below is post-fit reporting; configuration selection uses cost only.
        with np.load(Path(meta['dataset'])/'truth.npz') as truth:
            true_mu=float(truth['friction']);clean=truth['train'].copy()
        delta=_state_delta(item['state'],state_from_trial(train['trial']))
        row=dict(status='completed',motion=case['motion'],observation_seed=case['observation_seed'],method=method,configuration=name,seed=seed,
            friction=float(result.x[0]),cost=float(result.cost),score=float(result.cost/len(residual)),friction_error=abs(float(result.x[0])-true_mu),
            evaluations=int(result.nfev),warmup_evaluations=1000,total_evaluations=1000+int(result.nfev),joint_seconds=seconds,
            workers=workers,pool_startup_seconds=startup,new_backend_rollouts=rollouts,reused=reused,source=str(source) if reused else None,
            optimizer_success=bool(result.success),message=str(result.message),dataset=meta['dataset'],path=str(target),
            position_error_cm=100*float(np.linalg.norm(delta[:3])),orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),
            velocity_error_m_s=float(np.linalg.norm(delta[6:9])),angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])),
            clean_position_rmse_cm=position_rmse_cm(item['poses'][:,:3],clean[:,:3]),
            clean_orientation_rmse_deg=orientation_rmse_deg(item['poses'][:,3:],clean[:,3:]),
            state=item['state'],boundary_coordinates=int(np.sum(np.isclose(result.x,lower,atol=1e-5)|np.isclose(result.x,upper,atol=1e-5))))
        save_config(target/'fit_config.yaml',dict(config,estimation=options))
        np.savez(target/'fit.npz',candidate=result.x,initial=initial,poses=item['poses'],times=train['times'],residual=residual,
            optimizer_parameters=result.history_x,optimizer_cost=result.history_cost,basis=model['basis'])
        (target/'summary.json').write_text(json.dumps(row,indent=2))
        print(f"{stage} | {case['motion']}/{case['observation_seed']} {method}/{name} seed {seed}: J={result.cost:.2f} mu={result.x[0]:.4f} n={result.nfev} {'reused' if reused else f'{seconds:.1f}s'}",flush=True)
        return row
    except Exception as error:
        row=dict(status='error',motion=case['motion'],observation_seed=case['observation_seed'],method=method,configuration=name,seed=seed,
            error=repr(error),path=str(target))
        (target/'error.txt').write_text(traceback.format_exc());(target/'summary.json').write_text(json.dumps(row,indent=2))
        print('FIT ERROR',row,flush=True);return row


def pose_residual(poses,train):
    return np.column_stack(((poses[:,:3]-train['positions'])/train['sigma'],orientation_error(poses[:,3:],train['orientations'])/train['sigma_orientation'])).ravel()


def batch(settings,jobs,stage):
    output=Path(settings['output'])/stage;output.mkdir(parents=True,exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=settings['parallel_jobs']) as executor:
        futures=[executor.submit(run_one,job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            (output/'results.json').write_text(json.dumps(rows,indent=2))
            (Path(settings['output'])/'progress.json').write_text(json.dumps(dict(stage=stage,finished=len(rows),total=len(jobs),errors=sum(r['status']=='error' for r in rows)),indent=2))
    if any(r['status']=='error' for r in rows):raise ValueError(f'{stage}: adapter/run errors saved; fix them before ranking methods')
    return rows


def select(settings,rows,output):
    scores={}
    for method,names in settings['configurations'].items():
        values={name:float(np.mean([r['score'] for r in rows if r['method']==method and r['configuration']==name])) for name in names}
        scores[method]=values
    kept={m:sorted(values,key=lambda name:values[name])[:2] for m,values in scores.items()}
    (output/'screen_selection.json').write_text(json.dumps(dict(scores=scores,retained=kept,criterion='Mean observed pose cost per residual coordinate; no true states or friction errors'),indent=2))
    return kept


def plot_results(output,rows,title):
    methods=sorted({r['method'] for r in rows});fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for i,method in enumerate(methods):
        group=[r for r in rows if r['method']==method]
        axes[0].scatter(np.full(len(group),i),[r['score'] for r in group],s=18)
        axes[1].scatter(np.full(len(group),i),[r['friction_error'] for r in group],s=18)
        times=[r['joint_seconds'] for r in group if r['joint_seconds'] is not None]
        axes[2].scatter(np.full(len(times),i),times,s=18)
    for ax,label in zip(axes,['Pose cost / residual coordinate','Absolute friction error (post-fit)','Joint time under study load [s]']):
        ax.set_xticks(range(len(methods)),methods,rotation=35,ha='right',fontsize=8);ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0].set_yscale('log');fig.suptitle(title);fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


def main():
    settings=load_config(SETTINGS);root=Path(settings['output']);root.mkdir(parents=True,exist_ok=True)
    protocol=dict(settings={k:v for k,v in settings.items() if k!="smoke_only"},source_protocol=load_config(Path(settings['source_root'])/'protocol.yaml'),
        versions={x:importlib.metadata.version(x) for x in ['numpy','scipy','cma','scikit-optimize','DFO-LS','pybads','PyNomadBBO']})
    if (root/'protocol.yaml').exists() and load_config(root/'protocol.yaml')!=protocol:raise ValueError('Tuning protocol changed: preserve prior results in another folder')
    save_config(root/'protocol.yaml',protocol)
    for case in settings['development']:preparation(settings,case)
    smoke=[]
    for method in ['bads','mads','eki']:
        name=next(iter(settings['configurations'][method]))
        for case in settings['development'][:2]:smoke.append((settings,case,method,name,0,'1 - SIMPLE SMOKE',settings['smoke_evaluations'],1))
    smoke_rows=batch(settings,smoke,'1 - SIMPLE SMOKE')
    if settings.get('smoke_only',False):print('SIMPLE SMOKE COMPLETE',flush=True);return
    jobs=[]
    for case in settings['development']:
        for method,names in settings['configurations'].items():
            for name in names:jobs.append((settings,case,method,name,0,'2 - SETTINGS TUNING',settings['max_evaluations'],1))
    tuned=batch(settings,jobs,'2 - SETTINGS TUNING');plot_results(root/'2 - SETTINGS TUNING',tuned,'Development settings screen | includes archived baseline fits')
    retained=select(settings,tuned,root/'2 - SETTINGS TUNING')
    jobs=[(settings,case,method,name,1,'3 - DEVELOPMENT REPEATS',settings['max_evaluations'],1)
          for case in settings['development'] for method,names in retained.items() for name in names]
    repeated=batch(settings,jobs,'3 - DEVELOPMENT REPEATS')
    combined=[r for r in tuned if r['configuration'] in retained[r['method']]]+repeated
    selected={method:min(names,key=lambda name:np.mean([r['score'] for r in combined if r['method']==method and r['configuration']==name])) for method,names in retained.items()}
    scores={method:float(np.mean([r['score'] for r in combined if r['method']==method and r['configuration']==name])) for method,name in selected.items()}
    finalists=sorted(scores,key=scores.get)[:settings['finalists']]
    lock=dict(selected=selected,development_scores=scores,finalists=finalists,criterion='Mean normalized observed-data cost across development cases and search seeds 0/1; no validation/truth metric selection')
    if (root/'locked_selection.json').exists():
        previous=json.loads((root/'locked_selection.json').read_text())
        same=previous['selected']==lock['selected'] and previous['finalists']==lock['finalists']
        same=same and all(np.isclose(previous['development_scores'][m],scores[m],rtol=1e-12,atol=1e-12) for m in scores)
        if not same:raise ValueError('Locked method selection changed after validation was enabled')
        lock=previous  # Completion-order roundoff does not rewrite the locked settings.
    else:(root/'locked_selection.json').write_text(json.dumps(lock,indent=2))
    print('LOCKED SETTINGS',lock,flush=True)
    stages=[('4 - LOCKED VALIDATION',list(selected),[dict(motion=m,observation_seed=4) for m in settings['validation_motions']]),
        ('5 - FINALIST NOISE CHECK',finalists,[dict(motion=m,observation_seed=5) for m in settings['validation_motions']]),
        ('6 - NEW MOTION',list(dict.fromkeys(finalists+['differential_evolution'])),[dict(motion=settings['new_motion'],observation_seed=5)])]
    for stage,methods,cases in stages:
        for case in cases:preparation(settings,case)
        jobs=[(settings,case,method,selected[method],seed,stage,settings['max_evaluations'],1) for case in cases for method in methods for seed in [0,1]]
        rows=batch(settings,jobs,stage);plot_results(root/stage,rows,stage+' | settings fixed before validation')
    # A separate latency check; tuning fits above share hardware across independent jobs.
    case=dict(motion='low_glide',observation_seed=4)
    timing_methods=list(dict.fromkeys(finalists+['cem','differential_evolution']))
    timing=[run_one((settings,case,m,selected[m],0,'7 - FINALIST TIMING',settings['max_evaluations'],settings['warmup_workers'])) for m in timing_methods]
    (root/'7 - FINALIST TIMING/results.json').write_text(json.dumps(timing,indent=2))
    if any(r['status']=='error' for r in timing):raise ValueError('Finalist timing check failed')
    # Give the remaining methods the second new draw as well; do not rank a
    # finalist-only subset as though it were an all-method validation.
    other=[m for m in selected if m not in finalists]
    cases=[dict(motion=m,observation_seed=5) for m in settings['validation_motions']]
    for case in cases:preparation(settings,case)
    stage='8 - SECOND NOISE CONTROLS'
    jobs=[(settings,case,m,selected[m],seed,stage,settings['max_evaluations'],1) for case in cases for m in other for seed in [0,1]]
    rows=batch(settings,jobs,stage);plot_results(root/stage,rows,'Second new-noise draw | remaining locked methods')
    print('EXPANDED TUNED COMPARISON COMPLETE',flush=True)


if __name__=='__main__':main()
