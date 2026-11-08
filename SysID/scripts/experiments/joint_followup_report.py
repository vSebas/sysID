"""Audit the joint follow-up, plot diagnostics, and predict a withheld toss.

Prediction uses only its airborne poses for the release state. No refitting to
withheld contact observations. Run after joint_followup.py completes.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import csv
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cube_sysid import load_data,position_rmse_cm,orientation_rmse_deg
from experiments.joint_followup import SETTINGS,case_model,options,source_rows
from experiments.tuned_comparison import pose_residual
from parallel_cem import CEMEvaluator
from release_state import airborne_frames,state_from_trial,_state_delta
from task import orientation_error
from utils import load_config,save_config


def table(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(key for r in rows for key in r))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def audit(s):
    root=Path(s['output']);rows=[];counts={}
    fingerprints=json.loads((root/'source_sha256_initial.json').read_text())
    for name in ['optimizers.py','optimizer_extensions.py','parallel_cem.py','release_state.py','models/cube_simple.py','task.py']:
        assert hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()==fingerprints[name],name
    for stage in ['1 - SIMPLE SMOKE','2 - ADAPTIVE EKI','4 - JOINT MULTI-TOSS']:
        for p in sorted((root/stage).rglob('summary.json')):
            row=json.loads(p.read_text());config=load_config(p.parent/'fit_config.yaml')
            names=[c['motion'] for c in row['cases']]
            if config['trials']['tosses']!=names:
                config['trials']['tosses']=names;save_config(p.parent/'fit_config.yaml',config)
            with np.load(p.parent/'fit.npz') as d:
                residual=np.concatenate([pose_residual(d[f'poses_{i}'],load_data(Path(path)/'train_observations.npz')) for i,path in enumerate(row['datasets'])])
                assert np.allclose(residual,d['residual'],rtol=1e-10,atol=1e-10),str(p)
                assert np.isclose(.5*float(residual@residual),row['cost'],rtol=1e-6,atol=1e-4),str(p)
                assert len(d['optimizer_cost'])==row['evaluations']<=config['estimation']['max_evaluations'],str(p)
                assert np.isclose(min(d['optimizer_cost']),row['cost'],rtol=1e-6,atol=1e-4),str(p)
                assert np.array_equal(d['initial'],d['optimizer_parameters'][0]),str(p)
                assert np.all(abs(d['optimizer_parameters'][:,1:])<=3+1e-12),str(p)
                assert np.all((d['optimizer_parameters'][:,0]>=.05-1e-12)&(d['optimizer_parameters'][:,0]<=1+1e-12)),str(p)
                expected=np.r_[config['estimation']['initial_friction'],np.concatenate([case_model(s,c)[2] for c in row['cases']])]
                assert np.array_equal(d['initial'],expected),str(p)
            counts[stage]=counts.get(stage,0)+1;rows.append(row)
    profile=[]
    paths=[]
    for stage in ['3 - FIT DIAGNOSIS','3 - CONDITIONAL STATE CHECK']:
        selected=list((root/stage).rglob('summary.json'));counts[stage]=len(selected)
        paths.extend((stage,p) for p in selected)
    for stage,p in sorted(paths):
        row=json.loads(p.read_text());train=load_data(Path(row['dataset'])/'train_observations.npz')
        with np.load(p.parent/'fit.npz') as d:
            residual=pose_residual(d['poses'],train)
            assert np.allclose(residual,d['residual'],atol=1e-10,rtol=1e-10)
            assert np.isclose(.5*float(residual@residual),row['cost'],atol=1e-4,rtol=1e-6)
            assert row['evaluations']==len(d['parameters'])<=s['profile_evaluations']
            assert np.isclose(min(d['costs']),row['cost'],atol=1e-4,rtol=1e-6)
            assert np.all(abs(d['parameters'])<=3+1e-12)
        row['diagnostic_stage']=stage;profile.append(row)
    expected={'1 - SIMPLE SMOKE':3,'2 - ADAPTIVE EKI':12,'3 - FIT DIAGNOSIS':24,'3 - CONDITIONAL STATE CHECK':2,'4 - JOINT MULTI-TOSS':len(s['methods'])*len(s['groups'])*len(s['bundles'])*len(s['search_seeds'])}
    assert counts==expected,(counts,expected)
    return rows,profile,counts


def adaptive_report(s,rows,out):
    pairs=[]
    for r in rows:
        case=r['cases'][0]
        old=next(x for x in source_rows(s,case) if x['method']=='eki' and x['seed']==r['seed'])
        pairs.append(dict(motion=case['motion'],noise=case['observation_seed'],seed=r['seed'],
            fixed_cost=old['cost'],adaptive_cost=r['cost'],fixed_score=old['score'],adaptive_score=r['score'],fixed_friction=old['friction'],adaptive_friction=r['friction'],
            fixed_friction_error=old['friction_error'],adaptive_friction_error=r['friction_error'],
            adaptive_evaluations=r['evaluations'],adaptive_steps=len(r['ensemble_trace']),
            first_step=r['ensemble_trace'][0]['step'],last_step=r['ensemble_trace'][-1]['step']))
    table(out/'adaptive_eki.csv',pairs)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for i,motion in enumerate(sorted({p['motion'] for p in pairs})):
        group=[p for p in pairs if p['motion']==motion]
        axes[0].scatter([p['fixed_cost'] for p in group],[p['adaptive_cost'] for p in group],label=motion)
        axes[1].scatter([p['fixed_friction_error'] for p in group],[p['adaptive_friction_error'] for p in group],label=motion)
    for ax,label in zip(axes,['Pose cost','Absolute friction error']):
        lo,hi=min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set_xlabel('Fixed EKI: '+label);ax.set_ylabel('Adaptive EKI: '+label);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Same starts, ensemble, residual and candidate cap | below diagonal favors adaptive')
    fig.savefig(out/'adaptive_eki.png',dpi=150);plt.close(fig)
    return dict(fits=len(pairs),fixed_mean_score=float(np.mean([r['fixed_score'] for r in pairs])),
        adaptive_mean_score=float(np.mean([x['score'] for x in rows])),cost_improved=sum(p['adaptive_cost']<p['fixed_cost'] for p in pairs),
        fixed_mean_friction_error=float(np.mean([p['fixed_friction_error'] for p in pairs])),
        adaptive_mean_friction_error=float(np.mean([p['adaptive_friction_error'] for p in pairs])))


def diagnosis_report(s,profile,out):
    controls=[r for r in profile if r['diagnostic_stage']=='3 - CONDITIONAL STATE CHECK']
    profile=[r for r in profile if r['diagnostic_stage']=='3 - FIT DIAGNOSIS']
    cases=s['adaptive_cases'];retained=[];summaries=[]
    for c in cases:
        old=source_rows(s,c)
        extra=[]
        group=f"{c['motion']}_noise_{c['observation_seed']}"
        for path in (Path(s['output'])/'2 - ADAPTIVE EKI'/group).rglob('summary.json'):
            r=json.loads(path.read_text());extra.append(dict(r,method='adaptive_eki'))
        extra.extend(dict(r,method='conditional_state_eki') for r in controls if r['motion']==c['motion'] and r['observation_seed']==c['observation_seed'])
        combined=old+extra;best=min(r['cost'] for r in combined)
        close=[r for r in combined if r['cost']<=best+10]
        summaries.append(dict(motion=c['motion'],noise=c['observation_seed'],best_saved_cost=best,
            low_cost_solutions=len(close),minimum_friction_near_best=min(r['friction'] for r in close),
            maximum_friction_near_best=max(r['friction'] for r in close),
            note='Within 10 cost units of best retained solution; not a confidence region'))
        retained.extend(dict(motion=c['motion'],noise=c['observation_seed'],method=r['method'],seed=r['seed'],cost=r['cost'],friction=r['friction']) for r in combined)
    table(out/'retained_solutions.csv',retained);table(out/'retained_ambiguity.csv',summaries)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);diagnosis=[]
    for ax,c in zip(axes,s['profile_cases']):
        group=[r for r in profile if r['motion']==c['motion'] and r['observation_seed']==c['observation_seed']]
        old=source_rows(s,c)
        for seed in [0,1]:
            values=sorted([r for r in group if r['seed']==seed],key=lambda r:r['friction'])
            ax.plot([r['friction'] for r in values],[r['cost'] for r in values],'-o',label=f'Profile direction {seed}',ms=4)
        ax.scatter([r['friction'] for r in old],[r['cost'] for r in old],color='gray',marker='x',s=25,label='Retained joint fits')
        adaptive=[]
        group_name=f"{c['motion']}_noise_{c['observation_seed']}"
        for path in (Path(s['output'])/'2 - ADAPTIVE EKI'/group_name).rglob('summary.json'):adaptive.append(json.loads(path.read_text()))
        ax.scatter([r['friction'] for r in adaptive],[r['cost'] for r in adaptive],marker='+',s=70,color='C3',label='Adaptive joint EKI')
        check=[r for r in controls if r['motion']==c['motion']]
        if check:ax.scatter([r['friction'] for r in check],[r['cost'] for r in check],marker='*',s=140,color='C2',label='Adaptive state check (extra budget)')
        ax.set_title(f"{c['motion']} | noise {c['observation_seed']}");ax.set_xlabel('Fixed friction');ax.set_ylabel('Pose cost after state refitting');ax.grid(alpha=.2)
        ax.set_yscale('log');ax.legend(fontsize=7)
        mus=sorted({r['friction'] for r in group})
        gaps=[abs(next(r['cost'] for r in group if r['friction']==mu and r['seed']==0)-next(r['cost'] for r in group if r['friction']==mu and r['seed']==1)) for mu in mus]
        best=min(group,key=lambda r:r['cost'])
        diagnosis.append(dict(motion=c['motion'],noise=c['observation_seed'],best_profile_friction=best['friction'],best_profile_cost=best['cost'],
            old_best_friction=min(old,key=lambda r:r['cost'])['friction'],old_best_cost=min(r['cost'] for r in old),
            maximum_direction_disagreement=max(gaps),note='Finite-budget upper bounds; not global profiles or confidence limits'))
    fig.suptitle('Nuisance-state profiles | all 12 release coordinates refitted; no true-state starts')
    fig.savefig(out/'friction_profiles.png',dpi=150);plt.close(fig)
    table(out/'profile_points.csv',profile);table(out/'diagnosis.csv',diagnosis)
    table(out/'conditional_state_checks.csv',[{k:r[k] for k in ['motion','observation_seed','seed','friction','cost','previous_profile_cost','evaluations','workers']} for r in controls])
    return diagnosis


def prediction(s,rows,out):
    root=Path(s['output']);all_rows=[]
    for bundle,seeds in s['bundles'].items():
        target=root/'5 - PREDICTION'/bundle;target.mkdir(parents=True,exist_ok=True)
        group=[r for r in rows if r['bundle']==bundle]
        case=dict(motion='oblique_drop',observation_seed=seeds['oblique_drop'])
        train,model,start,meta=case_model(s,case);count=airborne_frames(train)
        evaluation_start=count+1  # Also exclude the near-floor frame used to select the airborne prefix.
        assert evaluation_start<len(train['times'])
        config,_=options(s,case,'cem_least_squares',0,13,s['max_evaluations'])
        with np.load(Path(meta['dataset'])/'truth.npz') as d:clean=d['train'].copy();true_mu=float(d['friction'])
        candidates=[np.r_[r['friction'],start] for r in group]+[np.r_[true_mu,start]]
        if (target/'predictions.npz').exists():
            with np.load(target/'predictions.npz') as d:
                assert np.array_equal(d['candidates'],np.array(candidates));poses=d['poses'].copy()
        else:
            with CEMEvaluator(config,[train],s['workers'],release_models=[model]) as evaluator:poses=np.array([x[0]['poses'] for x in evaluator.replay(candidates)])
            np.savez(target/'predictions.npz',candidates=candidates,poses=poses,times=train['times'],initial_state_coordinates=start)
        for r,q in zip(group,poses):
            residual=pose_residual(q,train)[6*evaluation_start:]
            all_rows.append(dict(bundle=bundle,group=r['group'],method=r['method'],seed=r['seed'],friction=r['friction'],
                prediction_cost=.5*float(residual@residual),prediction_position_rmse_cm=position_rmse_cm(q[evaluation_start:,:3],clean[evaluation_start:,:3]),
                prediction_orientation_rmse_deg=orientation_rmse_deg(q[evaluation_start:,3:],clean[evaluation_start:,3:]),
                oracle_friction_position_rmse_cm=position_rmse_cm(poses[-1,evaluation_start:,:3],clean[evaluation_start:,:3]),
                oracle_friction_orientation_rmse_deg=orientation_rmse_deg(poses[-1,evaluation_start:,3:],clean[evaluation_start:,3:]),
                initialization_frames=count,selection_trigger_frame=count,evaluation_frames=len(train['times'])-evaluation_start,
                evaluation_start_s=float(train['times'][evaluation_start]),dataset=meta['dataset']))
        fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,constrained_layout=True)
        chosen=[i for i,r in enumerate(group) if r['seed']==0 and r['group'] in ['tilted_3d','three_tosses']]
        for j,axis in enumerate('xyz'):
            axes[0,j].plot(train['times'],clean[:,j],color='black',lw=2,label='Clean truth')
            axes[0,j].scatter(train['times'],train['positions'][:,j],s=8,color='gray',alpha=.5,label='Noisy observations')
            for i in chosen:
                r=group[i];label=f"{r['method']} {r['group']} mu={r['friction']:.3f}"
                axes[0,j].plot(train['times'],poses[i,:,j],lw=1,label=label)
                err=np.rad2deg(orientation_error(poses[i,:,3:],clean[:,3:]))
                axes[1,j].plot(train['times'],err[:,j],lw=1,label=label)
            axes[0,j].plot(train['times'],poses[-1,:,j],'k--',lw=1,label='True friction + same estimated release')
            reference_error=np.rad2deg(orientation_error(poses[-1,:,3:],clean[:,3:]))
            axes[1,j].plot(train['times'],reference_error[:,j],'k--',lw=1)
            axes[1,j].axhline(0,color='black',lw=.7)
            for ax in axes[:,j]:ax.axvline(train['times'][count],color='gray',ls=':');ax.grid(alpha=.2)
            axes[0,j].set_ylabel(f'{axis} position [m]');axes[1,j].set_ylabel(f'Relative rotvec {axis} [deg]');axes[1,j].set_xlabel('Time [s]')
        axes[0,0].legend(fontsize=6)
        fig.suptitle(f'Withheld oblique drop | bundle {bundle} | release from airborne poses only; scores exclude prefix and selection-trigger frame')
        fig.savefig(out/f'withheld_prediction_{bundle}.png',dpi=150);plt.close(fig)
    table(out/'withheld_prediction.csv',all_rows)
    return all_rows


def oracle_release_check(s,out):
    """Post-fit diagnostic only: isolate release error from simulator replay error."""
    rows=[]
    for bundle,seeds in s['bundles'].items():
        case=dict(motion='oblique_drop',observation_seed=seeds['oblique_drop'])
        train,model,_,meta=case_model(s,case)
        config,_=options(s,case,'eki',0,13,s['max_evaluations'])
        with np.load(Path(meta['dataset'])/'truth.npz') as d:clean=d['train'].copy();mu=float(d['friction'])
        coordinates=np.linalg.solve(model['basis'],_state_delta(state_from_trial(train['trial']),model['state']))
        with CEMEvaluator(config,[train],1,release_models=[model]) as evaluator:poses=evaluator.replay([np.r_[mu,coordinates]])[0][0]['poses']
        rows.append(dict(bundle=bundle,position_rmse_cm=position_rmse_cm(poses[:,:3],clean[:,:3]),
            orientation_rmse_deg=orientation_rmse_deg(poses[:,3:],clean[:,3:]),
            note='True friction and true release used after fitting only, never as estimator/test-initializer inputs'))
    table(out/'oracle_release_check.csv',rows)
    return rows


def multi_report(rows,pred,out):
    for r in rows:
        best=min(x['score'] for x in rows if x['bundle']==r['bundle'] and x['group']==r['group'])
        r['gap_to_best_known_score']=r['score']-best
    fields=['bundle','group','method','seed','dimensions','friction','friction_error','cost','score','evaluations','warmup_evaluations','total_evaluations','joint_seconds','new_backend_rollouts','clean_position_rmse_cm','clean_orientation_rmse_deg','generating_point_inside_bounds','gap_to_feasible_reference','gap_to_best_known_score','path']
    table(out/'multi_toss_fits.csv',[{k:r[k] for k in fields} for r in rows])
    groups=['slow_flip','tilted_3d','low_glide','two_tosses','three_tosses'];summary=[]
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for mi,method in enumerate(['cem_least_squares','differential_evolution','eki']):
        color=f'C{mi}'
        for i,g in enumerate(groups):
            values=[r for r in rows if r['group']==g and r['method']==method]
            prediction=[p for p in pred if p['group']==g and p['method']==method]
            summary.append(dict(method=method,group=g,dimensions=values[0]['dimensions'],fits=len(values),
                mean_score=float(np.mean([r['score'] for r in values])),mean_gap_to_best_known_score=float(np.mean([r['gap_to_best_known_score'] for r in values])),mean_friction_error=float(np.mean([r['friction_error'] for r in values])),
                max_friction_error=max(r['friction_error'] for r in values),mean_evaluations=float(np.mean([r['evaluations'] for r in values])),
                mean_new_rollouts=float(np.mean([r['new_backend_rollouts'] for r in values])),
                mean_withheld_position_rmse_cm=float(np.mean([p['prediction_position_rmse_cm'] for p in prediction]))))
            for bundle,marker,offset in [('A','o',-.06),('B','^',.06)]:
                v=[r for r in values if r['bundle']==bundle];p=[r for r in prediction if r['bundle']==bundle]
                label=method if i==0 and bundle=='A' else None
                x=i+(mi-1)*.22+offset
                axes[0].scatter(np.full(len(v),x),[r['friction'] for r in v],color=color,marker=marker,s=25,label=label)
                axes[1].scatter(np.full(len(v),x),[r['score'] for r in v],color=color,marker=marker,s=25)
                axes[2].scatter(np.full(len(p),x),[r['prediction_position_rmse_cm'] for r in p],color=color,marker=marker,s=25)
    axes[0].axhline(.5,color='black',lw=1);axes[0].legend(fontsize=7)
    for ax,label in zip(axes,['Estimated friction (true 0.5)','Pose cost / residual coordinate','Withheld post-prefix position RMSE [cm]']):
        ax.set_ylabel(label);ax.set_xticks(range(len(groups)),groups,rotation=30,ha='right',fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Shared friction + separate unknown release states | circle/triangle = independent noise bundles A/B')
    fig.savefig(out/'multi_toss_comparison.png',dpi=150);plt.close(fig);table(out/'multi_toss_summary.csv',summary)
    return summary


def convergence_report(rows,out):
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,constrained_layout=True)
    for col,bundle in enumerate(['A','B']):
        for mi,method in enumerate(['cem_least_squares','differential_evolution','eki']):
            for row in [r for r in rows if r['bundle']==bundle and r['group']=='three_tosses' and r['method']==method]:
                with np.load(Path(row['path'])/'fit.npz') as d:
                    costs=d['optimizer_cost'];parameters=d['optimizer_parameters'];count=len(d['residual'])
                previous=np.r_[np.inf,np.minimum.accumulate(costs[:-1])]
                best=np.maximum.accumulate(np.where(costs<previous,np.arange(len(costs)),0))
                x=np.arange(1,len(costs)+1);style='-' if row['seed']==0 else '--'
                label=method if row['seed']==0 else None
                axes[0,col].plot(x,costs[best]/count,style,color=f'C{mi}',label=label,lw=1)
                axes[1,col].plot(x,parameters[best,0],style,color=f'C{mi}',lw=1)
        axes[0,col].set_title(f'Three tosses | bundle {bundle}');axes[0,col].set_yscale('log')
        axes[0,col].set_ylabel('Best pose cost / residual coordinate');axes[1,col].set_ylabel('Friction of incumbent')
        axes[1,col].axhline(.5,color='black',lw=1,label='True friction')
        axes[1,col].set_xlabel('Joint evaluations (per-toss warm-ups excluded)')
        for ax in axes[:,col]:ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8)
    fig.suptitle('Same noisy-state start | solid/dashed = search seeds 0/1 | EKI uses adaptive DMC')
    fig.savefig(out/'three_toss_convergence.png',dpi=150);plt.close(fig)


def main():
    settings=load_config(SETTINGS);root=Path(settings['output'])
    s=load_config(root/'1 - FROZEN SETTINGS/protocol.yaml')
    rows,profiles,counts=audit(s)
    out=root/'SUMMARY';out.mkdir(exist_ok=True)
    adaptive=adaptive_report(s,[r for r in rows if r['stage']=='2 - ADAPTIVE EKI'],out)
    diagnosis=diagnosis_report(s,profiles,out)
    multi=[r for r in rows if r['stage']=='4 - JOINT MULTI-TOSS']
    reference=oracle_release_check(s,out)
    pred=prediction(s,multi,out);summary=multi_report(multi,pred,out)
    convergence_report(multi,out)
    (out/'assessment.json').write_text(json.dumps(dict(adaptive=adaptive,diagnosis=diagnosis,multi_toss=summary,oracle_release_check=reference),indent=2))
    (root/'verification.json').write_text(json.dumps(dict(study_complete=True,all_checks_passed=True,verified_fit_counts=counts,
        prediction_checks=len(pred),notes=['Independent noise seeds per toss in the new bundles','Profile directions are not independent datasets',
        'Prediction metrics exclude airborne state-fit poses and the near-floor selection-trigger frame','Uncertainty coverage and online operation are not established']),indent=2))
    (root/'progress.json').write_text(json.dumps(dict(stage='complete',verified_fits=sum(counts.values())),indent=2))
    print('FOLLOW-UP AUDIT AND PREDICTION COMPLETE',counts,flush=True)


if __name__=='__main__':main()
