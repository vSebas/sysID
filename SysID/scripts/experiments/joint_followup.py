"""Frozen-optimizer follow-up: adaptive EKI, fit diagnosis, joint multi-toss.

Read the neighboring YAML. No command-line options or simulator modifications.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import copy
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from cube_sysid import load_data,position_rmse_cm,orientation_rmse_deg
from experiments import tuned_comparison as tc
from optimizers import optimize
from parallel_cem import CEMEvaluator
from release_state import direct_release_model,state_from_trial,_state_delta
from utils import load_config,save_config

SETTINGS=Path(__file__).with_suffix('.yaml')


def setup():
    s=load_config(SETTINGS);s['base']=load_config(tc.SETTINGS)
    s['lock']=json.loads((Path(s['source'])/'locked_selection.json').read_text())
    root=Path(s['output']);root.mkdir(parents=True,exist_ok=True)
    protocol={k:v for k,v in s.items() if k!='smoke_only'}
    target=root/'1 - FROZEN SETTINGS/protocol.yaml'
    if target.exists() and load_config(target)!=protocol:raise ValueError('Follow-up protocol changed; preserve previous outputs')
    save_config(target,protocol)
    frozen=Path(s['source'])/'source_sha256_final.json'
    shutil.copyfile(frozen,root/'1 - FROZEN SETTINGS/previous_source_sha256.json')
    recipes={m:options(s,s['adaptive_cases'][0],m,0,13,s['max_evaluations'])[1] for m in s['methods']+['eki']}
    save_config(root/'1 - FROZEN SETTINGS/locked_recipes.yaml',dict(previous_selection=s['lock'],recipes=recipes))
    return s


def case_model(s,case):
    warm=Path(s['output'])/'0 - SHARED INITIALIZATION'/case['motion']/f"noise_{case['observation_seed']}"
    meta=json.loads((warm/'summary.json').read_text())
    train=load_data(Path(meta['dataset'])/'train_observations.npz')
    with np.load(warm/'warmup.npz') as d:model=dict(state=meta['state'],basis=d['basis'].copy());initial=d['initial'][1:].copy()
    return train,model,initial,meta


def prepare(s,case):
    destination=Path(s['output'])/'0 - SHARED INITIALIZATION'/case['motion']/f"noise_{case['observation_seed']}"
    if (destination/'summary.json').exists():return
    original=Path(s['source'])/'0 - SHARED INITIALIZATION'/case['motion']/f"noise_{case['observation_seed']}"
    if original.exists():
        destination.mkdir(parents=True,exist_ok=True)
        for name in ['summary.json','warmup.npz']:shutil.copyfile(original/name,destination/name)
    else:
        settings=copy.deepcopy(s['base']);settings.update(output=s['output'],warmup_workers=s['workers'])
        tc.preparation(settings,case)
    train,model,_,meta=case_model(s,case)
    if not np.array_equal(model['basis'],direct_release_model(train,3)['basis']):raise ValueError('Shared noisy-state basis changed')
    if hashlib.sha256((Path(meta['dataset'])/'train_observations.npz').read_bytes()).hexdigest()!=meta['observation_sha256']:
        raise ValueError('Observation data changed')


def options(s,case,method,seed,dimensions,budget):
    config,_=tc.base_config(s['base'],case['motion'],case['observation_seed'])
    result=tc.options_for(s['base'],config,method,s['lock']['selected'][method],seed,budget)
    if method=='eki':result['eki']['adaptive']=True
    if method=='cem_least_squares':
        # At 25% elites, use a full-rank ensemble when state dimension grows.
        result['cem']['population_size']=max(128,64*int(np.ceil(4*(dimensions+1)/64)))
    return config,result


def run_fit(job):
    s,cases,method,seed,stage,group,bundle,budget=job
    target=Path(s['output'])/stage/group/bundle/method/f'seed_{seed}'
    summary=target/'summary.json'
    if summary.exists():return json.loads(summary.read_text())
    target.mkdir(parents=True,exist_ok=True)
    loaded=[case_model(s,c) for c in cases]
    trains=[x[0] for x in loaded];models=[x[1] for x in loaded];metas=[x[3] for x in loaded]
    config,opt=options(s,cases[0],method,seed,1+12*len(cases),budget)
    initial=np.r_[opt['initial_friction'],np.concatenate([x[2] for x in loaded])]
    if stage=='1 - SIMPLE SMOKE' and method=='cem_least_squares':opt['refinement']['max_evaluations']=128
    lower=np.r_[opt['friction_bounds'][0],np.full(len(initial)-1,-3.)]
    upper=np.r_[opt['friction_bounds'][1],np.full(len(initial)-1,3.)]
    with CEMEvaluator(config,trains,s['workers'],release_models=models) as evaluator:
        started=time.perf_counter()
        result=optimize(evaluator.residual,initial,[lower,upper],opt,evaluate_batch=evaluator.batch)
        elapsed=time.perf_counter()-started
        replay=evaluator.replay([result.x])[0]
        residual=np.concatenate([tc.pose_residual(item['poses'],train) for item,train in zip(replay,trains)])
        cost=.5*float(residual@residual)
        if not np.isclose(cost,result.cost,rtol=1e-6,atol=1e-4):raise ValueError(f'Fit replay mismatch: {cost}/{result.cost}')
        rollouts=evaluator.rollouts+evaluator.preparation_rollouts;startup=evaluator.startup_seconds
    assert result.nfev<=budget and len(result.history_x)==result.nfev
    assert np.all(result.history_x>=lower-1e-12) and np.all(result.history_x<=upper+1e-12)
    assert np.array_equal(result.history_x[0],initial)
    assert np.isclose(result.cost,min(result.history_cost),rtol=1e-8,atol=1e-6)
    data=dict(initial=initial,candidate=result.x,residual=residual,optimizer_parameters=result.history_x,optimizer_cost=result.history_cost)
    states=[];reference=[];inside=True
    for i,(item,train,model,meta) in enumerate(zip(replay,trains,models,metas)):
        data[f'poses_{i}']=item['poses'];data[f'basis_{i}']=model['basis']
        with np.load(Path(meta['dataset'])/'truth.npz') as d:clean=d['train'].copy();true_mu=float(d['friction'])
        reference.append(tc.pose_residual(clean,train))
        coordinates=np.linalg.solve(model['basis'],_state_delta(state_from_trial(train['trial']),model['state']))
        inside=inside and bool(np.max(abs(coordinates))<=3)
        delta=_state_delta(item['state'],state_from_trial(train['trial']))
        states.append(dict(state=item['state'],position_error_cm=100*float(np.linalg.norm(delta[:3])),
            orientation_error_deg=float(np.rad2deg(np.linalg.norm(delta[3:6]))),velocity_error_m_s=float(np.linalg.norm(delta[6:9])),
            angular_velocity_error_rad_s=float(np.linalg.norm(delta[9:])),
            clean_position_rmse_cm=position_rmse_cm(item['poses'][:,:3],clean[:,:3]),clean_orientation_rmse_deg=orientation_rmse_deg(item['poses'][:,3:],clean[:,3:])))
    ref=np.concatenate(reference);generating_cost=.5*float(ref@ref)
    row=dict(method=method,variant='adaptive_dmc' if method=='eki' else s['lock']['selected'][method],cases=cases,
        group=group,bundle=bundle,seed=seed,stage=stage,dimensions=len(initial),friction=float(result.x[0]),
        friction_error=abs(float(result.x[0])-true_mu),cost=cost,score=cost/len(residual),evaluations=result.nfev,
        warmup_evaluations=1000*len(cases),total_evaluations=1000*len(cases)+result.nfev,
        joint_seconds=elapsed,pool_startup_seconds=startup,new_backend_rollouts=rollouts,workers=s['workers'],
        optimizer_success=bool(result.success),message=str(result.message),generating_cost=generating_cost,
        generating_point_inside_bounds=inside,gap_to_feasible_reference=cost-generating_cost if inside else None,
        datasets=[x['dataset'] for x in metas],states=states,path=str(target),
        clean_position_rmse_cm=float(np.mean([x['clean_position_rmse_cm'] for x in states])),
        clean_orientation_rmse_deg=float(np.mean([x['clean_orientation_rmse_deg'] for x in states])))
    if 'ensemble_trace' in result:row['ensemble_trace']=result.ensemble_trace
    save_config(target/'fit_config.yaml',dict(config,trials=dict(config['trials'],tosses=[c['motion'] for c in cases]),estimation=opt,cases=cases))
    np.savez(target/'fit.npz',**data)
    summary.write_text(json.dumps(row,indent=2))
    print(f"{stage} | {group}/{bundle} {method} seed {seed}: mu={row['friction']:.4f}, J={cost:.2f}, n={result.nfev}, {elapsed:.1f}s",flush=True)
    return row


def batch(s,jobs,stage,function=run_fit):
    root=Path(s['output']);rows=[]
    with ProcessPoolExecutor(max_workers=s['parallel_jobs']) as executor:
        for future in as_completed([executor.submit(function,j) for j in jobs]):
            rows.append(future.result())
            (root/'progress.json').write_text(json.dumps(dict(stage=stage,finished=len(rows),total=len(jobs)),indent=2))
    return rows


def source_rows(s,case):
    rows=[]
    for stage in ['4 - LOCKED VALIDATION','5 - FINALIST NOISE CHECK','8 - SECOND NOISE CONTROLS']:
        for p in (Path(s['source'])/stage/case['motion']/f"noise_{case['observation_seed']}").rglob('summary.json'):
            row=json.loads(p.read_text());rows.append(row)
    return rows


def profile_job(job):
    s,case,seed=job
    group=f"{case['motion']}_noise_{case['observation_seed']}"
    output=Path(s['output'])/'3 - FIT DIAGNOSIS'/group/f'seed_{seed}';output.mkdir(parents=True,exist_ok=True)
    archive=source_rows(s,case);best=min(archive,key=lambda r:r['cost'])
    grid=sorted(set(s['profile_grid']+[best['friction']]),reverse=bool(seed))
    train,model,_,meta=case_model(s,case)
    starts=[]
    for row in archive:
        with np.load(Path(row['path'])/'fit.npz') as d:
            assert np.array_equal(d['basis'],model['basis'])
            starts.append(d['candidate'][1:].copy())
    config,opt=options(s,case,'differential_evolution',seed,13,s['profile_evaluations'])
    opt['differential_evolution']['global_indices']=[]
    continuation=None;rows=[]
    with CEMEvaluator(config,[train],s['workers'],release_models=[model]) as evaluator:
        for mu in grid:
            target=output/f'friction_{mu:.8f}';summary=target/'summary.json'
            if summary.exists():
                row=json.loads(summary.read_text())
                with np.load(target/'fit.npz') as d:continuation=d['candidate'].copy()
                rows.append(row);continue
            target.mkdir(parents=True,exist_ok=True)
            def population(xs):return evaluator.batch([np.r_[mu,x] for x in xs])
            pool=starts+([continuation] if continuation is not None else [])
            errors=population(pool);costs=[.5*float(r@r) for r in errors]
            incumbent=pool[int(np.argmin(costs))]
            # Start selection consumes unique candidate evaluations as well.
            unique={tuple(x):r for x,r in zip(pool,errors)}
            opt['max_evaluations']=s['profile_evaluations']-len(unique)+1
            def cached(xs):
                pending=list(dict.fromkeys(tuple(x) for x in xs if tuple(x) not in unique))
                if pending:
                    for x,r in zip(pending,population(pending)):unique[x]=r
                return [unique[tuple(x)] for x in xs]
            started=time.perf_counter()
            result=optimize(lambda x:cached([x])[0],incumbent,[np.full(12,-3.),np.full(12,3.)],opt,evaluate_batch=cached)
            # All saved start candidates remain eligible, even if optimize exits early.
            key=min(unique,key=lambda x:float(unique[x]@unique[x]));continuation=np.asarray(key)
            item=evaluator.replay([np.r_[mu,continuation]])[0][0]
            residual=tc.pose_residual(item['poses'],train);cost=.5*float(residual@residual)
            assert np.isclose(cost,.5*float(unique[key]@unique[key]),rtol=1e-6,atol=1e-4)
            assert len(unique)<=s['profile_evaluations']
            row=dict(motion=case['motion'],observation_seed=case['observation_seed'],seed=seed,friction=mu,cost=cost,
                evaluations=len(unique),seconds=time.perf_counter()-started,path=str(target),dataset=meta['dataset'],state=item['state'],
                start_selection_evaluations=len({tuple(x) for x in pool}),initial_cost=float(min(costs)))
            np.savez(target/'fit.npz',candidate=continuation,poses=item['poses'],residual=residual,parameters=np.asarray(list(unique)),costs=np.array([.5*float(r@r) for r in unique.values()]))
            summary.write_text(json.dumps(row,indent=2));rows.append(row)
            print(f"PROFILE {group} seed {seed} mu={mu:.4f}: J={cost:.2f} n={len(unique)}",flush=True)
    return rows


def conditional_state_check(s):
    """Diagnostic extra work: revisit the slow-flip profile's infeasible cost gap.

    Friction fixed at an existing grid point; no true-state starts or prior.
    """
    s=dict(s,workers=1)
    case=dict(motion='slow_flip',observation_seed=5);mu=.5
    train,model,_,meta=case_model(s,case)
    starts=[]
    for p in (Path(s['output'])/'2 - ADAPTIVE EKI/slow_flip_noise_5').rglob('fit.npz'):
        with np.load(p) as d:starts.append(d['candidate'][1:].copy())
    originals=[]
    for p in (Path(s['output'])/'3 - FIT DIAGNOSIS/slow_flip_noise_5').rglob('summary.json'):
        row=json.loads(p.read_text())
        if row['friction']==mu:
            with np.load(p.parent/'fit.npz') as d:starts.append(d['candidate'].copy())
            originals.append(row['cost'])
    assert len(starts)==4
    rows=[]
    for seed in s['search_seeds']:
        target=Path(s['output'])/'3 - CONDITIONAL STATE CHECK'/f'seed_{seed}'
        if (target/'summary.json').exists():rows.append(json.loads((target/'summary.json').read_text()));continue
        target.mkdir(parents=True,exist_ok=True)
        config,opt=options(s,case,'eki',seed,12,s['profile_evaluations'])
        opt['eki']['global_indices']=[]
        with CEMEvaluator(config,[train],s['workers'],release_models=[model]) as evaluator:
            def physical(xs):return evaluator.batch([np.r_[mu,x] for x in xs])
            errors=physical(starts);cache={tuple(x):r for x,r in zip(starts,errors)}
            initial=np.asarray(min(cache,key=lambda x:float(cache[x]@cache[x])))
            opt['max_evaluations']=s['profile_evaluations']-len(cache)+1
            def batch(xs):
                missing=list(dict.fromkeys(tuple(x) for x in xs if tuple(x) not in cache))
                for x,r in zip(missing,physical(missing)):cache[x]=r
                return [cache[tuple(x)] for x in xs]
            result=optimize(lambda x:batch([x])[0],initial,[np.full(12,-3.),np.full(12,3.)],opt,evaluate_batch=batch)
            key=min(cache,key=lambda x:float(cache[x]@cache[x]));item=evaluator.replay([np.r_[mu,key]])[0][0]
            residual=tc.pose_residual(item['poses'],train);cost=.5*float(residual@residual)
            assert np.isclose(cost,.5*float(cache[key]@cache[key]),rtol=1e-6,atol=1e-4)
        assert len(cache)<=s['profile_evaluations']
        row=dict(motion=case['motion'],observation_seed=5,seed=seed,friction=mu,cost=cost,evaluations=len(cache),
            dataset=meta['dataset'],state=item['state'],previous_profile_cost=min(originals),workers=s['workers'],
            ensemble_trace=result.ensemble_trace,path=str(target),note='Extra diagnostic budget; estimated adaptive/profile starts only')
        np.savez(target/'fit.npz',candidate=np.asarray(key),parameters=np.asarray(list(cache)),costs=[.5*float(r@r) for r in cache.values()],
            poses=item['poses'],residual=residual)
        (target/'summary.json').write_text(json.dumps(row,indent=2));rows.append(row)
        print(f"CONDITIONAL EKI | slow_flip/noise5 seed {seed} mu=.5: J={cost:.3f}, old profile={min(originals):.3f}",flush=True)
    return rows


def main():
    s=setup();root=Path(s['output'])
    for case in s['adaptive_cases']:prepare(s,case)
    cases=[dict(motion='slow_flip',observation_seed=4),dict(motion='tilted_3d',observation_seed=4),dict(motion='low_glide',observation_seed=5)]
    jobs=[(s,cases[:1],'eki',0,'1 - SIMPLE SMOKE','adaptive','check',160),
          (s,cases[:2],'cem_least_squares',0,'1 - SIMPLE SMOKE','two_tosses','check',384),
          (s,cases,'cem_least_squares',0,'1 - SIMPLE SMOKE','three_tosses','check',384)]
    batch(s,jobs,'1 - SIMPLE SMOKE')
    if s['smoke_only']:print('FOLLOW-UP SMOKES COMPLETE',flush=True);return
    jobs=[(s,[case],'eki',seed,'2 - ADAPTIVE EKI',f"{case['motion']}_noise_{case['observation_seed']}",'existing',s['max_evaluations'])
          for case in s['adaptive_cases'] for seed in s['search_seeds']]
    batch(s,jobs,'2 - ADAPTIVE EKI')
    batch(s,[(s,c,seed) for c in s['profile_cases'] for seed in s['search_seeds']],'3 - FIT DIAGNOSIS',profile_job)
    conditional_state_check(s)
    for bundle in s['bundles'].values():
        for motion,noise in bundle.items():prepare(s,dict(motion=motion,observation_seed=noise))
    jobs=[]
    for bundle,noise in s['bundles'].items():
        for group,motions in s['groups'].items():
            cases=[dict(motion=m,observation_seed=noise[m]) for m in motions]
            for method in s['methods']:
                for seed in s['search_seeds']:jobs.append((s,cases,method,seed,'4 - JOINT MULTI-TOSS',group,bundle,s['max_evaluations']))
    batch(s,jobs,'4 - JOINT MULTI-TOSS')
    print('JOINT FOLLOW-UP FITS COMPLETE; run joint_followup_report.py for diagnostics/prediction checks.',flush=True)


if __name__=='__main__':main()
