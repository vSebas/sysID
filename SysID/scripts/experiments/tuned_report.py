"""Audit saved tuned-comparison outputs and render tables/pose diagnostics.

No fits or simulator queries are made here. Numerical settings remain locked.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cube_sysid import load_data,position_rmse_cm,orientation_rmse_deg
from release_state import state_from_trial,_state_delta
from task import orientation_error
from utils import load_config
from experiments.tuned_comparison import pose_residual,plot_results


def table(path,rows,fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def aggregate(rows):
    result=[]
    for method in sorted({r['method'] for r in rows}):
        values=[r for r in rows if r['method']==method]
        result.append(dict(method=method,runs=len(values),observation_cases=len({(r['motion'],r['observation_seed']) for r in values}),
            unique_search_paths=len({(r['motion'],r['observation_seed'],r['history_sha256']) for r in values}),
            mean_cost=float(np.mean([r['cost'] for r in values])),mean_score=float(np.mean([r['score'] for r in values])),
            mean_friction_error=float(np.mean([r['friction_error'] for r in values])),median_friction_error=float(np.median([r['friction_error'] for r in values])),max_friction_error=float(max(r['friction_error'] for r in values)),
            mean_position_error_cm=float(np.mean([r['position_error_cm'] for r in values])),
            mean_orientation_error_deg=float(np.mean([r['orientation_error_deg'] for r in values])),
            mean_velocity_error_m_s=float(np.mean([r['velocity_error_m_s'] for r in values])),
            mean_angular_velocity_error_rad_s=float(np.mean([r['angular_velocity_error_rad_s'] for r in values])),
            mean_clean_position_rmse_cm=float(np.mean([r['clean_position_rmse_cm'] for r in values])),
            mean_clean_orientation_rmse_deg=float(np.mean([r['clean_orientation_rmse_deg'] for r in values])),
            boundary_runs=sum(r['boundary_coordinates']>0 for r in values),
            feasible_reference_runs=sum(r['generating_point_inside_bounds'] for r in values),
            runs_above_feasible_generating_cost=sum(r['gap_to_feasible_reference'] is not None and r['gap_to_feasible_reference']>1 for r in values),
            mean_joint_evaluations=float(np.mean([r['evaluations'] for r in values])),
            mean_concurrent_wall_seconds=float(np.mean([r['joint_seconds'] for r in values if r['joint_seconds'] is not None]))))
    return result



def settings_plot(output,rows,title):
    methods=sorted({r['method'] for r in rows});fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    for ax,method in zip(axes.flat,methods):
        names=sorted({r['configuration'] for r in rows if r['method']==method})
        for i,name in enumerate(names):
            values=[r for r in rows if r['method']==method and r['configuration']==name]
            ax.scatter(i,np.mean([r['score'] for r in values]),marker='_',s=160,color='black',zorder=4)
            for seed,marker in [(0,'o'),(1,'^')]:
                group=sorted([r for r in values if r['seed']==seed],key=lambda r:r['motion'])
                if group:ax.scatter(i+np.linspace(-.12,.12,len(group)),[r['score'] for r in group],marker=marker,s=18,label=f'Seed {seed}' if i==0 else None)
        ax.set_xticks(range(len(names)),names,rotation=20,fontsize=7);ax.set_title(method,fontsize=10)
        ax.set_ylabel('Pose cost / residual coordinate');ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle(title+' | black mark = mean; dots/triangles = motion/search repeats')
    fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


def friction_plot(output,rows):
    methods=list(dict.fromkeys(r['method'] for r in rows));motions=sorted({r['motion'] for r in rows})
    labels={'cem':'CEM','differential_evolution':'DE','cma_es':'CMA-ES','cem_dfols':'CEM+DFO','cem_least_squares':'CEM+TRF','bads':'BADS','mads':'NOMAD','eki':'EKI'}
    fig,axes=plt.subplots(1,len(motions),figsize=(14,4),sharey=True,constrained_layout=True)
    for ax,motion in zip(axes,motions):
        for noise,color,offset in [(4,'C0',-.12),(5,'C1',.12)]:
            for seed,marker in [(0,'o'),(1,'^')]:
                group=[r for r in rows if r['motion']==motion and r['observation_seed']==noise and r['seed']==seed]
                ax.scatter([methods.index(r['method'])+offset+(seed-.5)*.05 for r in group],[r['friction'] for r in group],
                    color=color,marker=marker,s=24,label=f'Noise {noise}, search {seed}')
        ax.axhline(.5,color='black',lw=1);ax.set_title(motion);ax.grid(alpha=.2)
        ax.set_xticks(range(len(methods)),[labels[m] for m in methods],rotation=40,ha='right',fontsize=8)
    axes[0].set_ylabel('Estimated friction (black line = true 0.5)');axes[0].legend(fontsize=7)
    fig.suptitle('Locked configurations | noise-draw variation and search repeats kept distinct')
    fig.savefig(output/'friction_estimates.png',dpi=150);plt.close(fig)


def convergence(output,rows,noise):
    group=[r for r in rows if r['observation_seed']==noise]
    motions=sorted({r['motion'] for r in group});methods=sorted({r['method'] for r in group})
    fig,axes=plt.subplots(2,len(motions),figsize=(15,7),sharex=True,constrained_layout=True)
    for col,motion in enumerate(motions):
        for color,method in enumerate(methods):
            for row in [r for r in group if r['motion']==motion and r['method']==method]:
                with np.load(Path(row['path'])/'fit.npz') as d:
                    costs=d['optimizer_cost'];parameters=d['optimizer_parameters'];residual_count=len(d['residual'])
                previous=np.r_[np.inf,np.minimum.accumulate(costs[:-1])]
                best=np.maximum.accumulate(np.where(costs<previous,np.arange(len(costs)),0))
                count=np.arange(1,len(costs)+1);style='-' if row['seed']==0 else '--'
                label=method if row['seed']==0 else None
                axes[0,col].plot(count,costs[best]/residual_count,
                    style,color=f'C{color}',lw=1,alpha=.75,label=label)
                axes[1,col].plot(count,parameters[best,0],style,color=f'C{color}',lw=1,alpha=.75)
        axes[0,col].set_title(motion);axes[0,col].set_yscale('log')
        axes[0,col].set_ylabel('Best pose cost / residual coordinate');axes[1,col].set_ylabel('Friction of best evaluated candidate')
        axes[1,col].axhline(.5,color='black',lw=1,label='True friction');axes[1,col].set_xlabel('Joint candidate evaluations (warm-up excluded)')
        for ax in axes[:,col]:ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2);axes[1,0].legend(fontsize=7)
    fig.suptitle(f'Locked settings | observation draw {noise} | solid/dashed = search seeds 0/1')
    fig.savefig(output/f'convergence_noise_{noise}.png',dpi=150);plt.close(fig)


def diagnostics(row,output):
    with np.load(Path(row['path'])/'fit.npz') as d:poses=d['poses'].copy();times=d['times'].copy()
    train=load_data(Path(row['dataset'])/'train_observations.npz')
    with np.load(Path(row['dataset'])/'truth.npz') as d:clean=d['train'].copy()
    error=np.rad2deg(orientation_error(poses[:,3:],clean[:,3:]));noise=np.rad2deg(orientation_error(train['orientations'],clean[:,3:]))
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,constrained_layout=True)
    for i,axis in enumerate('xyz'):
        axes[0,i].plot(times,clean[:,i],color='black',label='Clean truth')
        axes[0,i].plot(times,poses[:,i],color='C0',label='Fitted')
        axes[0,i].scatter(times,train['positions'][:,i],s=8,color='C1',alpha=.5,label='Noisy observation')
        axes[0,i].set_ylabel(f'{axis} position [m]')
        axes[1,i].plot(times,error[:,i],color='C0',label='Fitted relative-rotation error')
        axes[1,i].scatter(times,noise[:,i],s=8,color='C1',alpha=.4,label='Observation relative-rotation error')
        axes[1,i].axhline(0,color='black',lw=.7);axes[1,i].set_ylabel(f'Relative rotvec {axis} [deg]');axes[1,i].set_xlabel('Time [s]')
        for ax in axes[:,i]:ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7)
    fig.suptitle(f"{row['method']} | {row['motion']} | noise {row['observation_seed']}, search seed {row['seed']} | mu={row['friction']:.4f}")
    fig.savefig(output/f"{row['method']}_{row['motion']}_noise_{row['observation_seed']}.png",dpi=150);plt.close(fig)


def main():
    settings=load_config(Path(__file__).with_name('tuned_comparison.yaml'));root=Path(settings['output'])
    rows=[];checks={}
    for path in sorted(root.rglob('fit.npz')):
        if 'concurrent_diagnostic' in path.parts:continue
        summary=path.parent/'summary.json'
        if not summary.exists():continue
        row=json.loads(summary.read_text())
        if row.get('status')!='completed':raise ValueError(f'Unresolved fit: {summary}')
        train=load_data(Path(row['dataset'])/'train_observations.npz')
        with np.load(Path(row['dataset'])/'truth.npz') as d:clean=d['train'].copy();true_mu=float(d['friction'])
        warm=root/'0 - SHARED INITIALIZATION'/row['motion']/f"noise_{row['observation_seed']}"
        warm_meta=json.loads((warm/'summary.json').read_text())
        with np.load(warm/'warmup.npz') as d:initial=d['initial'].copy()
        config=load_config(path.parent/'fit_config.yaml');bounds=config['estimation']['friction_bounds']
        with np.load(path) as data:
            residual=pose_residual(data['poses'],train);actual=.5*float(residual@residual)
            assert np.isclose(actual,row['cost'],rtol=1e-6,atol=1e-4),str(path)
            assert np.allclose(residual,data['residual'],atol=1e-10,rtol=1e-10),str(path)
            assert np.array_equal(data['initial'],initial) and np.array_equal(data['optimizer_parameters'][0],initial),str(path)
            assert len(data['optimizer_cost'])==row['evaluations']<=config['estimation']['max_evaluations'],str(path)
            assert np.isclose(min(data['optimizer_cost']),row['cost'],rtol=1e-6,atol=1e-4),str(path)
            assert np.all(abs(data['optimizer_parameters'][:,1:])<=3+1e-12),str(path)
            assert np.all((data['optimizer_parameters'][:,0]>=bounds[0]-1e-12)&(data['optimizer_parameters'][:,0]<=bounds[1]+1e-12)),str(path)
            row['history_sha256']=hashlib.sha256(data['optimizer_parameters'].tobytes()).hexdigest()
            row['clean_position_rmse_cm']=position_rmse_cm(data['poses'][:,:3],clean[:,:3])
            row['clean_orientation_rmse_deg']=orientation_rmse_deg(data['poses'][:,3:],clean[:,3:])
            coordinates=np.linalg.solve(data['basis'],_state_delta(state_from_trial(train['trial']),warm_meta['state']))
        reference=pose_residual(clean,train);row['generating_cost']=.5*float(reference@reference)
        row['reference_max_abs_state_coordinate']=float(np.max(abs(coordinates)))
        row['generating_point_inside_bounds']=bool(np.max(abs(coordinates))<=3 and bounds[0]<=true_mu<=bounds[1])
        row['gap_to_feasible_reference']=row['cost']-row['generating_cost'] if row['generating_point_inside_bounds'] else None
        row['stage']=path.relative_to(root).parts[0]
        # The initial evaluator preparation makes one complete rollout per worker.
        row['preparation_backend_rollouts']=row['workers'];row['actual_new_backend_rollouts']=row['new_backend_rollouts']+row['workers']
        row['new_integrated_physics_steps']=row['actual_new_backend_rollouts']*round(train['trial'].duration/train['trial'].dt)
        summary.write_text(json.dumps(row,indent=2));rows.append(row)
        checks[row['stage']]=checks.get(row['stage'],0)+1
    if not rows:raise ValueError('No completed fits to audit')
    fields=['stage','motion','observation_seed','method','configuration','seed','friction','friction_error','cost','score',
        'position_error_cm','orientation_error_deg','velocity_error_m_s','angular_velocity_error_rad_s',
        'clean_position_rmse_cm','clean_orientation_rmse_deg','evaluations','total_evaluations','joint_seconds','workers','reused',
        'generating_cost','generating_point_inside_bounds','reference_max_abs_state_coordinate','gap_to_feasible_reference','actual_new_backend_rollouts','new_integrated_physics_steps','history_sha256','path']
    table(root/'all_fits.csv',rows,fields)
    expected={'1 - SIMPLE SMOKE':6,'2 - SETTINGS TUNING':54,'3 - DEVELOPMENT REPEATS':48,
        '4 - LOCKED VALIDATION':48,'5 - FINALIST NOISE CHECK':12,'6 - NEW MOTION':6,
        '7 - FINALIST TIMING':4,'8 - SECOND NOISE CONTROLS':36}
    complete=all(checks.get(stage,0)==count for stage,count in expected.items())
    (root/'verification.json').write_text(json.dumps(dict(verified_fit_counts=checks,expected_fit_counts=expected,study_complete=complete,all_checks_passed=True,
        checks=['shared start','bounds','hard budgets','best-history candidate','saved pose objective'],
        rmse_convention='Euclidean 3D position/geodesic orientation, consistent with cube_sysid helpers',
        note='No fits or physics queries during this audit. Same noise ID is paired across motions; search repeats are not independent observation draws.'),indent=2))
    for stage in ['2 - SETTINGS TUNING','3 - DEVELOPMENT REPEATS']:
        group=[r for r in rows if r['stage']==stage]
        if group:settings_plot(root/stage,group,stage)
    held=[r for r in rows if r['stage'] in ['4 - LOCKED VALIDATION','5 - FINALIST NOISE CHECK','8 - SECOND NOISE CONTROLS']]
    if held:
        output=root/'SUMMARY';output.mkdir(exist_ok=True)
        groups={'draw_4_all_methods':[r for r in held if r['observation_seed']==4],
                'draw_5_completed_methods':[r for r in held if r['observation_seed']==5]}
        if len(groups['draw_4_all_methods'])==48 and len(groups['draw_5_completed_methods'])==48:groups['both_draws_all_methods']=held
        for label,group in groups.items():
            if not group:continue
            values=aggregate(group);table(output/(label+'.csv'),values,list(values[0]));(output/(label+'.json')).write_text(json.dumps(values,indent=2))
        for noise in [4,5]:
            if len([r for r in held if r['observation_seed']==noise])==48:convergence(output,held,noise)
        lock=json.loads((root/'locked_selection.json').read_text())
        development=[]
        for method,names in settings['configurations'].items():
            first=next(iter(names));selected=lock['selected'][method]
            def mean_setting(name,field):
                return float(np.mean([r[field] for r in rows if r['stage']=='2 - SETTINGS TUNING' and r['method']==method and r['configuration']==name]))
            before=mean_setting(first,'score');after=mean_setting(selected,'score')
            development.append(dict(method=method,initial_configuration=first,selected_configuration=selected,
                initial_mean_score_seed0=before,selected_mean_score_seed0=after,
                selected_mean_score_two_seeds=lock['development_scores'][method],
                relative_score_reduction_seed0=(before-after)/before))
        table(output/'development_settings.csv',development,list(development[0]))
        latency=[]
        for row in rows:
            if row['stage']!='7 - FINALIST TIMING':continue
            warm=root/'0 - SHARED INITIALIZATION'/row['motion']/f"noise_{row['observation_seed']}"/'summary.json'
            warm_seconds=json.loads(warm.read_text())['seconds']
            latency.append(dict(method=row['method'],configuration=row['configuration'],workers=row['workers'],joint_seconds=row['joint_seconds'],
                pool_startup_seconds=row['pool_startup_seconds'],warmup_seconds=warm_seconds,
                charged_total_seconds=row['joint_seconds']+row['pool_startup_seconds']+warm_seconds if warm_seconds is not None else None,
                friction=row['friction'],cost=row['cost'],evaluations=row['evaluations']))
        if latency:table(output/'finalist_latency.csv',latency,list(latency[0]))
        table(output/'heldout_fits.csv',held,fields)
        if 'both_draws_all_methods' in groups:
            plot_results(output,held,'All locked methods | new noise draws 4/5 | two search seeds | paired noise across motions')
            friction_plot(output,held)
        lock=json.loads((root/'locked_selection.json').read_text());save_config=__import__('utils',fromlist=['save_config']).save_config
        save_config(output/'selected.yaml',{m:dict(configuration=name,options=settings['configurations'][m][name]) for m,name in lock['selected'].items()})
        pics=root/'9 - FIT DIAGNOSTICS';pics.mkdir(exist_ok=True)
        selected=[r for r in rows if (r['method'] in lock['finalists'] or r['stage']=='6 - NEW MOTION') and r['seed']==0 and r['observation_seed']==5 and r['stage'] in ['5 - FINALIST NOISE CHECK','6 - NEW MOTION']]
        for row in selected:diagnostics(row,pics)
    if complete:(root/'progress.json').write_text(json.dumps(dict(stage='complete',finished_fits=sum(checks.values()),all_checks_passed=True),indent=2))
    print('AUDIT COMPLETE',checks,'complete=',complete,flush=True)


if __name__=='__main__':main()
