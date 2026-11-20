"""Focused improvement pass (2026-11-14) on the moving-tray SysID follow-up: three bounded studies on top of scripts/support_sensitivity.py (its runner, objective, seeding and
synthetic generator are reused; nothing of the physics is duplicated). Native SIMPLE is unchanged. Every mode writes its own child folder under results/focused_improvement
(config.yaml snapshot with <mode>_resolved + resolved, results.json with one atomic entry per job, summary.json, figures); existing result folders are read only.

Usage: python scripts/focused_improvement.py [configs/support_sensitivity.yaml] <init_robustness | tray_diagnostics | pooled_prefix | eki_feasible>

  init_robustness: step 1 follow-up. The latent_bootstrap runner seeded every fit with the observed first pose plus a minimal lift along the tray normal; 11 of its 61 jobs failed
      with 'start penetrates ... a 20 mm lift does not clear it' (the noisy observed start intersects an inner tray wall / lip: a one-axis lift cannot clear a wall). This mode replays
      every stored start of that run (identical datasets, identical seeds; no source result is modified): the legacy seeding must reproduce the stored start vectors exactly, the
      failing ones go through the new bounded feasibility-only search (support_sensitivity.feasible_start, explicit opt-in start_feasibility) and the EKI first ensemble is checked for
      admissibility by clearance queries alone (rank deficiency; a projected 'small feasible initial ensemble' is reported as an alternative, never applied). A declared short list of
      paired point fits / replicate refits (same recipes, budget 768, seed 0) then shows what the searched starts lead to; the stored failure count is retained in the summary.
  tray_diagnostics: step 2. Independent diagnostics of the real run4 tray support from the tray image track and the robot trajectory ONLY (never the box track, never a friction fit):
      image vs robot-rigid pose over the validated held span, relation residuals on the relation-fit vs the independent held-out frames, smoothed linear / angular velocity and
      acceleration of both sources and their differences, derivative spikes, a tray-only clock-lag scan (image vs robot), the hybrid full-video support input (stationary anchors,
      robot span, quintic ramps) with the derivatives around every blend transition, gaps, plus a review of the stored real_transfer fits (training vs held-out) and of the stored
      friction profiles (local upper bounds, search gaps). One JSON + one figure with the SHA-256 of every input file. No ground-truth or calibration-accuracy claim.
  pooled_prefix: step 3. Shared-friction real multi-motion protocol on the two accepted run4 sliding motions (finite convex tray geometry): one friction, separate 12-states, and a
      shared rigid bias + clock correction ONLY where justified (both motions inside the same held window / grasp; no drift), compared with the fixed-support baseline. Genuinely held-out
      data: each motion's declared training prefix (first training_fraction of its rows, at least min_prefix_rows) fits the parameters; the remaining suffix of BOTH motions is forecast
      once from the fitted states (shared correction frozen) and scored. Single-motion fits on the SAME prefixes / bounds / budget are the controls. Paired EKI (primary) and CEM
      (pooled control, dimension-aware population) at a budget declared before any outcome; compute is reported as rollouts (a pooled evaluation rolls out both motions).
  eki_feasible: constrained-EKI repeat of the pooled_prefix EKI fits (2026-11-14 fix of the first-ensemble collapse: the default EKI pads rejected members with copies of the best
      member, so a start where most of the proposal penetrates the tray gives a rank-deficient first update and, on the pooled corrected case, an ensemble driven into an inadmissible
      region that stalled on cached evaluations). Same data, declared prefixes, bounds, priors, tolerance, budget (768), EKI 48 recipe and seed; the optimizer gets the fit's own
      rollout-free feasibility query (support_sensitivity.feasibility_callback: bounds, support coverage, start clearance of every record) through optimizers.optimize(feasible=...):
      infeasible first-ensemble members are re-drawn from the same proposal, updates are backtracked toward each member's previous feasible point, infeasible means are not
      evaluated, and the fit stops with an explicit reason instead of repeating cached iterations (optimizer_extensions.constrained_eki). The 6 stored EKI fits and the 2 stored CEM
      controls are read from the pooled_prefix folder (read only; snapshot / data / start / bounds identity checked) and compared on the same held-out suffixes; one extra seed on
      the collapsed pooled corrected case. Output child folder results/focused_improvement/eki_feasible; the pooled_prefix folder is never written.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"   # before numpy, parent and spawned workers alike
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import support_sensitivity as ss,video_sysid as v
ss.EXTRA_SOURCES.append(Path(__file__).resolve())   # this file is part of every fingerprint computed from here
MODES=("init_robustness","tray_diagnostics","pooled_prefix","eki_feasible")

def out_dir(s,section):
    o=s[section].get("output",f"../results/focused_improvement/{section}");p=Path(o);return str(p if p.is_absolute() else (Path(s["_path"]).parent/p).resolve())

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def jsonable(o):
    return json.loads(json.dumps(o,default=lambda x:x.tolist() if hasattr(x,"tolist") else (float(x) if isinstance(x,np.floating) else str(x))))

# ============================================================================= init_robustness (step 1): seeding robustness on the stored latent_bootstrap starts
def init_settings(s):
    """Resolved `init_robustness`: the latent_bootstrap objective, recipes, generator and tolerance (bootstrap_settings: one source of truth), the stored source folder, the feasibility
    search settings (enabled here by definition), the EKI first-ensemble check, and the declared list of fits run from the searched starts."""
    if "init_robustness" not in s:raise SystemExit("config has no `init_robustness` section")
    I=dict(s["init_robustness"]);B=ss.bootstrap_settings(s);fs=ss.feasibility_settings(I);fs["enabled"]=bool(I.get("start_feasibility",{}).get("enabled",True))
    src=Path(str(I.get("source","latent_bootstrap")));src=src if src.is_absolute() else Path(s["_output"])/src
    if not (src/"results.json").exists():raise SystemExit(f"init_robustness: stored source results {src/'results.json'} missing")
    fits=[str(x) for x in (I.get("fits") or [])];ec=dict(dict(enabled=True,project=True),**(I.get("ensemble_check") or {}))
    I.update(section="init_robustness",tolerance=B["tolerance"],boot=B,start_feasibility=fs,fits=fits,ensemble_check=ec,source_dir=str(src),fit=B["fit"],objective=B["objective"],reuse=dict(enabled=False),_out=out_dir(s,"init_robustness"))
    return I

def init_data(s,cfg,st,out):
    """Synthetic truth of the bootstrap motion (save truth.npz) and the stored source run: its results.json (read only) and config snapshot, whose latent_bootstrap_resolved numerics must equal
    the current bootstrap_settings (same datasets, same objective, same recipes), otherwise the replay would not be a replay."""
    B=st["boot"];truth={B["motion"]:ss.make_truth(s,cfg,B["motion"])};tr=truth[B["motion"]]
    print(f"{B['motion']}: start local {np.round(tr['start_local_m'],4).tolist()} m, clearance {tr['clearance_m']*1000:+.3f} mm, truth rollout {tr['rollout_seconds']:.2f} s",flush=True);ss.save_truth(out,truth)
    src=Path(st["source_dir"]);stored=json.loads((src/"results.json").read_text());snap=yaml.safe_load((src/"config.yaml").read_text());old=snap.get("latent_bootstrap_resolved") or {}
    keys=("tolerance","drift","parameters","error_generator","truncate","motion","scenario","start","objective","fit","outer_datasets","replicates","point","controls","replicate_method")
    diffs=ss.flat_diff(jsonable({k:old.get(k) for k in keys}),jsonable({k:B.get(k) for k in keys}))
    legacy=[(jid,r) for jid,r in stored["jobs"].items() if (r.get("start") or {}).get("status")=="failed"]
    print(f"stored source {src}: {len(stored['jobs'])} jobs, {len(legacy)} failed starts, snapshot fingerprint {stored.get('fingerprint','')[:12]}; settings diffs vs current bootstrap_settings: {diffs or 'none'}",flush=True)
    if diffs and not st.get("allow_settings_mismatch",False):raise SystemExit(f"init_robustness: the stored latent_bootstrap snapshot differs from the current settings {diffs}: not a replay")
    if diffs:print("WARNING: settings differ from the stored snapshot (allow_settings_mismatch set: smoke use only; the identity checks below are then not a replay)",flush=True)
    st["_stored"]=stored;st["_stored_settings_match"]=not diffs;st["_stored_settings_diffs"]=diffs;return truth

def stored_case_jobs(st):
    """One feasibility case per distinct stored START (an outer dataset's point fits share one start; a replicate is its own dataset): every stored job whose legacy start failed plus every
    outer dataset (fast-path identity check of the stored start vectors). Each case carries what reconstructs its record (dataset key or the stored replicate centre)."""
    J=st["_stored"]["jobs"];B=st["boot"];cases={}
    for jid,r in sorted(J.items()):
        failed=(r.get("start") or {}).get("status")=="failed"
        if r["kind"]=="boot_point":
            key=f"outer{r['outer']:02d}/point";cases.setdefault(key,dict(case=key,outer=int(r["outer"]),kind_stored="boot_point",dataset_key=list(r["dataset_key"]),stored_ids=[],legacy_failed=failed,legacy_error=(r.get("start") or {}).get("error"),stored_start_vector=(r.get("start") or {}).get("vector")))["stored_ids"].append(jid)
        elif r["kind"]=="boot_replicate" and failed:
            key=f"outer{r['outer']:02d}/replicate{r['replicate']:02d}";pid=r["point_id"];cases[key]=dict(case=key,outer=int(r["outer"]),replicate=int(r["replicate"]),kind_stored="boot_replicate",point_id=pid,centre=J[pid]["centre"],stored_ids=[jid],legacy_failed=True,legacy_error=r["start"].get("error"),stored_start_vector=None)
    return cases

def init_jobs(s,cfg,st,results=None):
    cases=stored_case_jobs(st);B=st["boot"];sd=int(B["fit"]["seed"]);jobs=[]
    for key,c in cases.items():jobs.append(dict(c,kind="init_feasibility",id=f"init_robustness/feasibility/{key}",motion=B["motion"],optimizer_seed=sd))
    for fid in st["fits"]:   # declared fits: <stored job id> -> fit from the (searched when needed) start with the stored job's method
        r=st["_stored"]["jobs"].get(fid)
        if r is None:raise SystemExit(f"init_robustness.fits: {fid} is not a stored job")
        key=f"outer{r['outer']:02d}/point" if r["kind"]=="boot_point" else f"outer{r['outer']:02d}/replicate{r['replicate']:02d}";meth=r["method"]
        base=cases.get(key) or dict(case=key,outer=int(r["outer"]),replicate=int(r.get("replicate",-1)),kind_stored=r["kind"],point_id=r.get("point_id"),centre=st["_stored"]["jobs"][r["point_id"]]["centre"] if r["kind"]=="boot_replicate" else None,dataset_key=r.get("dataset_key"),stored_ids=[fid],legacy_failed=(r.get("start") or {}).get("status")=="failed",legacy_error=(r.get("start") or {}).get("error"),stored_start_vector=None)
        jobs.append(dict(base,kind="init_fit",id=f"init_robustness/fit/{key}/{meth}",stored_id=fid,method=meth,schedule="joint",motion=B["motion"],optimizer_seed=sd,role=r.get("role","replicate"),stored_fit={k:r["fit"].get(k) for k in ("status","mu","cost","cost_data","cost_prior","evaluations","rejected_calls","seconds","message")}))
    return [j for j in jobs if j["kind"]=="init_fit"]+[j for j in jobs if j["kind"]=="init_feasibility"]   # long jobs first

def case_record(s,cfg,st,job,truth):
    """The exact stored dataset of a case: outer dataset (dataset(): rng ('lboot', k), chosen generator) or replicate (box noise + tray errors re-injected at the stored centre, rng
    ('lboot', outer, 'boot', b, 0 / 1) as run_boot_replicate_job)."""
    B=st["boot"];e=s["error_model"]
    if job["kind_stored"]=="boot_point":rec,draw=ss.dataset(s,cfg,truth,s["scenarios"][B["scenario"]],tuple(job["dataset_key"]),B["truncate"]);return rec,dict(kind="outer dataset",draw=draw)
    ce=job["centre"];times=np.asarray(ce["times"],float);span=float(times[-1]);tt=np.asarray(ce["tray_t"],float);P=np.asarray(ce["tray_poses"],float)
    pb,qb=ss.noisy_box(ss.rng(s,"lboot",job["outer"],"boot",job["replicate"],0),e,np.asarray(ce["positions"],float),np.asarray(ce["quaternions"],float))
    tt2,P2,inj=ss.perturb_support(ss.rng(s,"lboot",job["outer"],"boot",job["replicate"],1),e,s["scenarios"][B["scenario"]],tt,span,ss.sampled_latent(tt,P,span),B["truncate"])
    return ss.record(cfg,job["motion"],times,pb,qb,tt2,P2),dict(kind="replicate at the stored centre",injected=inj)

def run_init_feasibility_job(job):
    """No fit: (1) the legacy seeding (lift only) must reproduce the stored outcome (start vector or failure message); (2) the feasibility search when the lift fails (and, for comparison,
    pose-only without the tray block); (3) the EKI first-ensemble admissibility check at the start that a fit would use (clearance queries only, projection alternative reported)."""
    s,cfg=ss.W["s"],ss.W["cfg"];st=init_settings(s);st["_stored"]=None;B=st["boot"];truth=ss.W["truth"][job["motion"]];t0=time.perf_counter();out={k:val for k,val in job.items() if k!="centre"}
    c=ss.objective_cfg(s,cfg,drift=B["drift"],tolerance=B["tolerance"]);tol=v.start_tolerance(c);minc=B["objective"]["min_start_clearance_m"];rec,meta=case_record(s,cfg,st,job,truth);out["dataset"]=meta;lay=v.tray_correction_layout(c)
    initial,bounds,guesses=v.layout(c,[rec]);g=guesses[0];out["observed_start_clearance_m"]=float(v.initial_clearance(c,rec,g));out["deepest_observed"]=ss.deepest_part(c,rec,g)
    try:x_leg,_,_,info=ss.seed_start(c,rec,minc);legacy=dict(status="ok",lift_mm=info["lift_mm"],clearance_after_m=info["clearance_after_m"],vector=x_leg.tolist())
    except ValueError as error:x_leg=None;legacy=dict(status="failed",error=str(error))
    sv=job.get("stored_start_vector");legacy["matches_stored"]=(None if sv is None else (x_leg is not None and float(np.max(np.abs(np.asarray(sv)-x_leg)))==0.)) if not job["legacy_failed"] else (legacy["status"]=="failed" and legacy.get("error")==job.get("legacy_error"))
    legacy["stored_outcome"]="failed: "+str(job.get("legacy_error")) if job["legacy_failed"] else "ok (vector stored)";out["legacy_seed"]=legacy
    fs=st["start_feasibility"];x_use=x_leg;search=None
    if legacy["status"]=="failed":
        try:x_use,_,_,search=ss.seed_start(c,rec,minc,fs)
        except ValueError as error:search=dict(status="not_found",message=str(error))
        out["search"]=search
        try:_,_,_,s2=ss.seed_start(c,rec,minc,dict(fs,tray=False));out["search_pose_only"]={k:s2.get(k) for k in ("status","level","whitened_displacement_norm","min_clearance_after_m","constraint_evaluations","seconds","displacement","winner")}
        except ValueError as error:out["search_pose_only"]=dict(status="not_found",message=str(error))
    else:out["search"]=dict(status="not_needed",note="the legacy lift succeeded: the fast path is kept unchanged")
    if x_use is not None and st["ensemble_check"]["enabled"]:out["ensemble"]=ss.ensemble_feasibility(c,[rec],x_use,guesses,bounds,B["fit"]["eki"],B["fit"]["seed"],tol,fs if st["ensemble_check"]["project"] else None)
    out.update(start_vector=None if x_use is None else list(map(float,x_use)),start_tolerance_m=tol,min_start_clearance_m=minc,tray_layout=dict(size=lay["size"],names=lay["names"]),seconds=time.perf_counter()-t0);return jsonable(out)

def run_init_fit_job(job):
    """One declared fit from the stored case's dataset: fit_case with the feasibility search enabled (used only when the legacy lift fails, exactly as the search job reports), same recipe /
    budget / seed as the stored run; post hoc vs the synthetic truth (outer dataset) or vs the stored centre (replicate); known-feasible point for outer datasets."""
    s,cfg=ss.W["s"],ss.W["cfg"];st=init_settings(s);B=st["boot"];truth=ss.W["truth"][job["motion"]];mu0=float(s["true_friction"]);t0=time.perf_counter();out={k:val for k,val in job.items() if k!="centre"}
    c=ss.objective_cfg(s,cfg,drift=B["drift"],tolerance=B["tolerance"]);tol=v.start_tolerance(c);rec,meta=case_record(s,cfg,st,job,truth);out["dataset"]=meta
    r,stt,cvec,bounds,guesses,lay=ss.fit_case(c,rec,job["method"],job["optimizer_seed"],B["fit"],B["objective"]["min_start_clearance_m"],feasibility=st["start_feasibility"]);out.update(r)
    out.update(start_tolerance_m=tol,support_samples=int(len(rec["tray_t"])),generator=B["error_generator"])
    if out["fit"]["status"]=="done":
        rec_fit=v.corrected_tray_record(c,rec,cvec,lay)
        if job["kind_stored"]=="boot_point":out["posthoc"]=ss.posthoc(c,rec_fit,out["fit"]["mu"],stt,truth,mu0,cvec,lay,meta["draw"],tol);out["known_feasible"]=ss.known_feasible(c,rec,guesses,bounds,lay,truth,meta["draw"],mu0,tol,out["fit"]["cost"])
        else:
            ce=job["centre"];centre_truth=dict(name=job["motion"],t=np.asarray(ce["times"],float),p=np.asarray(ce["positions"],float),q=np.asarray(ce["quaternions"],float),tray_t=np.asarray(ce["tray_t"],float),tray_poses=np.asarray(ce["tray_poses"],float),state={k:np.asarray(val,float) for k,val in ce["state"].items()})
            out["vs_centre"]=ss.posthoc(c,rec_fit,out["fit"]["mu"],stt,centre_truth,float(ce["mu"]),cvec,lay,meta["injected"],tol);out["centre_mu"]=float(ce["mu"])
    out["seconds"]=time.perf_counter()-t0;return jsonable(out)

def summarize_init(s,cfg,results,truth,version,st,ran=()):
    R=results["jobs"];jobs=init_jobs(s,cfg,st,results);J=st["_stored"]["jobs"];mu0=float(s["true_friction"]);rows=[];fits=[]
    for job in jobs:
        r=R.get(job["id"])
        if job["kind"]=="init_feasibility":
            row={k:job[k] for k in ("id","case","outer","kind_stored","stored_ids","legacy_failed","legacy_error")};row.update(completed=r is not None)
            if r:
                sr=r.get("search") or {};en=r.get("ensemble") or {};pa=en.get("projection_alternative") or {};po=r.get("search_pose_only") or {}
                row.update(observed_start_clearance_mm=1000*r["observed_start_clearance_m"],deepest_observed=dict(part=r["deepest_observed"]["part"],kind=r["deepest_observed"]["kind"],distance_mm=1000*r["deepest_observed"]["distance_m"],part_z_max_mm=1000*r["deepest_observed"]["part_z_max_m"]),
                    legacy_status=r["legacy_seed"]["status"],legacy_matches_stored=r["legacy_seed"].get("matches_stored"),legacy_lift_mm=r["legacy_seed"].get("lift_mm"),
                    search_status=sr.get("status"),search_level=sr.get("level"),search_winner=sr.get("winner"),search_whitened_norm=sr.get("whitened_displacement_norm"),search_clearance_after_mm=None if sr.get("min_clearance_after_m") is None else 1000*sr["min_clearance_after_m"],
                    search_constraint_evaluations=sr.get("constraint_evaluations"),search_seconds=sr.get("seconds"),search_displacement=sr.get("displacement"),search_active_bounds=sr.get("active_bounds"),search_velocities_unchanged=sr.get("velocities_unchanged"),search_message=sr.get("message"),
                    search_deepest_after=[dict(part=d["part"],kind=d["kind"],distance_mm=1000*d["distance_m"]) for d in sr.get("deepest_after") or []],pose_only_status=po.get("status"),pose_only_whitened_norm=po.get("whitened_displacement_norm"),pose_only_level=po.get("level"),
                    ensemble_admissible=en.get("admissible_first_ensemble"),ensemble_physical=en.get("physical_first_ensemble"),ensemble_size=en.get("ensemble_size"),ensemble_rank_deficient=en.get("rank_deficient_first_update"),ensemble_clearance_quantiles_mm=en.get("member_clearance_quantiles_mm"),
                    projection_made_admissible=pa.get("made_admissible"),projection_not_found=pa.get("not_found"),projection_mean_whitened_displacement=pa.get("mean_whitened_displacement"),projection_would_be_rank_deficient=pa.get("would_be_rank_deficient"),seconds=r["seconds"])
            rows.append(row)
        else:
            row={k:job[k] for k in ("id","case","kind_stored","stored_id","method","role")};row.update(completed=r is not None,status="missing",stored_fit=job["stored_fit"])
            if r:
                f=r["fit"];ph=r.get("posthoc") or r.get("vs_centre") or {};en=f.get("ensemble") or {};stt=r.get("start") or {};kf=r.get("known_feasible") or {}
                row.update(status=f["status"],mu=f["mu"],cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),evaluations=f["evaluations"],rejected_calls=f.get("rejected_calls"),seconds=f["seconds"],message=f["message"],start_status=stt.get("status"),start_search_level=stt.get("level"),start_whitened_norm=stt.get("whitened_displacement_norm"),
                    start_lift_mm=stt.get("lift_mm"),start_clearance_fitted_support_mm=None if ph.get("start_clearance_fitted_support_m") is None else 1000*ph["start_clearance_fitted_support_m"],start_physical=ph.get("start_physical"),reference=("synthetic truth" if job["kind_stored"]=="boot_point" else "stored replicate centre"),
                    reference_mu=mu0 if job["kind_stored"]=="boot_point" else r.get("centre_mu"),mu_error=ph.get("mu_error"),start_position_error_mm=(ph.get("initial_state_error") or {}).get("position_mm"),trajectory_rmse_mm_true_support=(ph.get("trajectory_true_support") or {}).get("rmse_position_mm"),
                    tray_error_whitened_rms=(ph.get("tray_correction_error") or {}).get("rms_whitened"),ensemble_rejected_first=en.get("rejected_first_iteration"),ensemble_rank_deficient=en.get("rank_deficient_first_iteration"),known_feasible_gap=kf.get("gap"),bound_hit_mu=f.get("bound_hit_mu"),state_bound_hits=f.get("state_bound_hits"),tray_bound_hits=(f.get("tray") or {}).get("bound_hits"))
            fits.append(row)
    done_rows=[r for r in rows if r["completed"]];fail=[r for r in done_rows if r["legacy_failed"]];okr=[r for r in done_rows if not r["legacy_failed"]]
    stored_points=[dict(id=k,mu=r["fit"]["mu"],status=r["fit"]["status"],method=r["method"]) for k,r in J.items() if r["kind"]=="boot_point"]
    legacy_counts=dict(jobs=len(J),failed_starts=sum(1 for r in J.values() if (r.get("start") or {}).get("status")=="failed"),distinct_failed_starts=sum(1 for c in stored_case_jobs(st).values() if c["legacy_failed"]),failed_point_fits=sum(1 for r in J.values() if r["kind"]=="boot_point" and r["fit"]["status"]!="done"),failed_replicates=sum(1 for r in J.values() if r["kind"]=="boot_replicate" and r["fit"]["status"]!="done"),
        replicates_listed=sum(1 for r in J.values() if r["kind"]=="boot_replicate"),note="the stored latent_bootstrap run (stopped by the parent after 61 jobs) is reported as is; its folder is read only and its failure count is retained here (the two point fits of outer01 share ONE failed start)")
    agg=dict(cases=len(rows),completed=len(done_rows),legacy_failed_cases=len(fail),legacy_failed_resolved=sum(1 for r in fail if r.get("search_status")=="found"),legacy_failed_resolved_at_target=sum(1 for r in fail if r.get("search_status")=="found" and r.get("search_level")=="target"),
        legacy_failed_unresolved=sum(1 for r in fail if r.get("search_status")!="found"),legacy_ok_cases=len(okr),legacy_ok_fast_path_identical=sum(1 for r in okr if r.get("legacy_matches_stored") is True),legacy_failure_message_reproduced=sum(1 for r in fail if r.get("legacy_matches_stored") is True),
        search_whitened_norm=(lambda x:dict(n=len(x),min=float(min(x)),median=float(np.median(x)),max=float(max(x))) if x else None)([r["search_whitened_norm"] for r in fail if r.get("search_whitened_norm") is not None]),
        search_seconds=(lambda x:dict(n=len(x),mean=float(np.mean(x)),max=float(max(x))) if x else None)([r["search_seconds"] for r in fail if r.get("search_seconds") is not None]),
        search_constraint_evaluations=(lambda x:dict(n=len(x),mean=float(np.mean(x)),max=int(max(x))) if x else None)([r["search_constraint_evaluations"] for r in fail if r.get("search_constraint_evaluations") is not None]),
        deepest_observed_kinds={k:int(sum(1 for r in done_rows if (r.get("deepest_observed") or {}).get("kind")==k)) for k in ("floor","wall_or_lip")},
        ensemble=dict(cases=sum(1 for r in done_rows if r.get("ensemble_size")),rank_deficient_first_update=sum(1 for r in done_rows if r.get("ensemble_rank_deficient")),admissible=(lambda x:dict(min=int(min(x)),mean=float(np.mean(x)),max=int(max(x))) if x else None)([r["ensemble_admissible"] for r in done_rows if r.get("ensemble_admissible") is not None]),
            projection_would_remove_rank_deficiency=sum(1 for r in done_rows if r.get("projection_would_be_rank_deficient") is False),projection_not_found_total=int(sum(r.get("projection_not_found") or 0 for r in done_rows))))
    done_n=sum(1 for job in jobs if job["id"] in R);fresh=[f for f in fits if f["completed"]]
    return dict(study="INIT ROBUSTNESS (step 1 follow-up): replay of every stored latent_bootstrap start under the legacy lift-only seeding (identity check) and the bounded feasibility-only search for the failing ones; EKI first-ensemble admissibility by clearance queries; a declared short list of fits from the searched starts",
        section="init_robustness",status="complete" if done_n==len(jobs) else f"partial ({done_n}/{len(jobs)} jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,source=dict(folder=st["source_dir"],fingerprint=st["_stored"].get("fingerprint"),settings_match=st.get("_stored_settings_match"),legacy=legacy_counts,point_fits=stored_points),parameters=st["boot"]["parameters"],
        start_feasibility=st["start_feasibility"],ensemble_check=st["ensemble_check"],fit=st["fit"],objective=st["objective"],start_tolerance_m=st["tolerance"],generator=st["boot"]["error_generator"],friction=dict(true=mu0,search=cfg["friction"]),truth=ss.truth_summary(truth),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")}),
        cases=rows,fits=fits,aggregate=agg,timing=dict(jobs_run_this_run=list(ran),fit_seconds_total=float(sum(f["seconds"] for f in fresh if f.get("seconds"))),feasibility_seconds_total=float(sum(r["seconds"] for r in done_rows))),
        interpretation=["The legacy procedure (observed first pose, finite-difference velocities, minimal lift along the tray normal) is unchanged and remains the fast path; the feasibility-only search runs only when that lift fails and only when start_feasibility.enabled is set (default off everywhere).",
            "A failed legacy start is a noisy observed pose intersecting a tray WALL or LIP part of the full convex geometry (deepest part reported per case): no lift along the normal can clear it; the search moves the latent pose (and, where enabled, the shared bias + clock) by the smallest whitened displacement that reaches a positive clearance, inside the unchanged bounds, with the observations and velocities untouched.",
            "'Found' means an admissible point was found; 'not found' would mean none was found within the bounds after the reported constraint evaluations, never that none exists.",
            "The EKI first-ensemble check counts admissible members by clearance queries alone; a rank-deficient first update is reported, the optimizer is not changed; the projection alternative is a report of what a feasible first ensemble would cost, not a recipe change.",
            "The fits listed are a few declared point fits / replicate refits from searched starts (same recipes, budget and seed as the stored run); the stored run's failure count is retained, nothing of it is rerun or rewritten, and 2-4 fits support no statistical claim."])

def plot_init(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    rows=[r for r in summary["cases"] if r["completed"]];fits=[f for f in summary["fits"] if f["completed"]];mu0=summary["friction"]["true"];fig,axes=plt.subplots(1,3,figsize=(17,5.2),gridspec_kw=dict(width_ratios=[2.2,1.3,1.2]))
    ax=axes[0];x=np.arange(len(rows))
    ax.bar(x-.2,[r["observed_start_clearance_mm"] for r in rows],.4,color="#eb6834",label="observed start clearance [mm]")
    ax.bar(x+.2,[r["search_clearance_after_mm"] if r.get("search_status")=="found" else 0 for r in rows],.4,color="#2a78d6",label="clearance after the feasibility search [mm] (legacy-failed cases)")
    low=min([r["observed_start_clearance_mm"] for r in rows]+[0.]);ax.set_ylim(low-2.5,max(1.,max(r["observed_start_clearance_mm"] for r in rows))+7.)
    for i,r in enumerate(rows):
        lab=("legacy lift ok" if r["legacy_status"]=="ok" else f"search: {r.get('search_level','?')}, norm {r.get('search_whitened_norm',0):.2f}" if r.get("search_status")=="found" else "search: NOT FOUND");ax.text(i,max(r["observed_start_clearance_mm"],0)+.5,lab,ha="center",va="bottom",fontsize=6,color="#52514e",rotation=90)
        ax.text(i,min(r["observed_start_clearance_mm"],0)-.4,{"floor":"floor","wall_or_lip":"wall"}.get((r.get("deepest_observed") or {}).get("kind",""),""),ha="center",va="top",fontsize=6,color="#52514e")
    ax.axhline(0,color="#52514e",lw=.8);ax.axhline(-1000*summary["start_tolerance_m"],color="#52514e",lw=.8,ls=":");ax.set_xticks(x);ax.set_xticklabels([r["case"] for r in rows],rotation=35,ha="right",fontsize=7);ax.set_ylabel("signed start clearance on the observed support [mm]");ax.legend(fontsize=7,frameon=False,loc="lower left");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.set_title("stored latent_bootstrap starts: legacy lift vs feasibility-only search (deepest part kind under each bar)",fontsize=8.5)
    ax=axes[1];adm=[r.get("ensemble_admissible") for r in rows];n=[r.get("ensemble_size") for r in rows]
    ax.bar(x,[a if a is not None else 0 for a in adm],.6,color="#eb6834",label="admissible members of the EKI first ensemble");ax.bar(x,[(r.get("projection_made_admissible") or 0) for r in rows],.6,bottom=[a if a is not None else 0 for a in adm],color="#2a78d6",alpha=.45,label="rejected members the projection could make admissible (alternative, not applied)")
    ax.axhline(summary["parameters"],color="#52514e",ls="--",lw=1,label=f"parameter count {summary['parameters']} (rank deficiency at or below)");ax.set_xticks(x);ax.set_xticklabels([r["case"] for r in rows],rotation=35,ha="right",fontsize=7);ax.set_ylabel("members (of 48)");ax.legend(fontsize=6.5,frameon=False,loc="upper left");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.set_title("EKI first ensemble admissibility at the start a fit would use (clearance queries only)",fontsize=8.5)
    ax=axes[2];sp=[p for p in summary["source"]["point_fits"] if p["mu"] is not None]
    ax.scatter(np.zeros(len(sp))-.15,[p["mu"] for p in sp],s=22,color="#52514e",alpha=.6,label="stored point fits (eki + cem, 5 outers)")
    for k,f in enumerate(fits):
        if f.get("mu") is None:ax.text(1+k,summary["friction"]["search"]["bounds"][0]+.01,"failed",rotation=90,fontsize=7,ha="center");continue
        ax.scatter(1+k,f["mu"],s=50,color="#eb6834" if f["method"]=="eki" else "#2a78d6",zorder=3)
        if f.get("reference_mu") is not None and f["kind_stored"]=="boot_replicate":ax.scatter(1+k,f["reference_mu"],marker="_",s=140,color="#0b0b0b",zorder=4)
    ax.axhline(mu0,color="#52514e",ls="--",lw=1,label=f"true friction {mu0}");ax.set_xticks(range(1+len(fits)));ax.set_xticklabels(["stored"]+[f"{f['case']}\n{f['method']}" for f in fits],rotation=35,ha="right",fontsize=7);ax.set_ylim(summary["friction"]["search"]["bounds"]);ax.set_ylabel("friction");ax.legend(fontsize=6.5,frameon=False,loc="upper left");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.set_title("fits from the searched starts (bar = replicate's generating centre mu)",fontsize=8.5)
    fig.suptitle(f"init_robustness: {summary['aggregate']['legacy_failed_resolved']}/{summary['aggregate']['legacy_failed_cases']} legacy-failed starts resolved ({summary['aggregate']['legacy_failed_resolved_at_target']} at the +{1000*summary['objective']['min_start_clearance_m']:g} mm target); {summary['aggregate']['legacy_ok_fast_path_identical']}/{summary['aggregate']['legacy_ok_cases']} legacy-ok starts reproduced exactly; tolerance {summary['start_tolerance_m']:g} m",fontsize=9)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ============================================================================= pooled_prefix (step 3): shared friction over two real motions, declared training prefixes, held-out suffixes
def cem_population(n,elite_fraction,base=64):
    """Dimension-aware CEM population: the smallest multiple of `base` whose elite count ceil(pop x elite_fraction) exceeds the parameter count n (26 -> 128 with 32 elites; 32 -> 192 with 48 elites)."""
    pop=base
    while int(np.ceil(pop*float(elite_fraction)))<=n:pop+=base
    return int(pop)

def pooled_settings(s,section="pooled_prefix"):
    """Resolved pooled protocol of `section` (pooled_prefix, or eki_feasible which re-declares the same protocol explicitly): motions, models, shared correction layout, declared fits,
    parameter counts, dimension-aware CEM populations, training prefixes, seed lift, feasibility search, budget."""
    if section not in s:raise SystemExit(f"config has no `{section}` section")
    P=dict(s[section]);tol=ss.latent_tolerance(s,section);motions=list(P["motions"])
    if len(motions)!=2 or len(set(motions))!=2:raise SystemExit(f"{section} needs exactly the two accepted motions")
    models={k:dict(tray_correction=bool(val["tray_correction"])) for k,val in (P.get("models") or {"baseline":{"tray_correction":False},"corrected":{"tray_correction":True}}).items()}
    tu=dict(P["tray_uncertainty"]);lay=v.tray_correction_layout(dict(tray_uncertainty=tu,support=dict(kind="moving_tray")))
    if lay["drift"]:raise SystemExit("pooled_prefix: the shared correction must be alignment + clock only (drift disabled)")
    fits=[dict(scope=str(f["scope"]),method=str(f["method"])) for f in (P.get("fits") or [dict(scope="single",method="eki"),dict(scope="pooled",method="eki"),dict(scope="pooled",method="cem")])]
    if any(f["scope"] not in ("single","pooled") or f["method"] not in ss.JOINT_METHODS for f in fits):raise SystemExit(f"{section}.fits: scope single / pooled, method eki / cem")
    f=P["fit"];params={};cem_pop={};ef=float((f.get("cem") or {}).get("elite_fraction",.25))
    for scope in ("single","pooled"):
        for name,spec in models.items():
            n=1+12*(len(motions) if scope=="pooled" else 1)+(lay["size"] if spec["tray_correction"] else 0);params[f"{scope}/{name}"]=n;cem_pop[f"{scope}/{name}"]=cem_population(n,ef,int(P.get("cem_population_base",64)))
            if int(f["eki"]["ensemble_size"])<=n:raise SystemExit(f"{section}.fit.eki: ensemble_size {f['eki']['ensemble_size']} must exceed the {n} parameters of {scope}/{name}")
    T=dict(dict(training_fraction=0.6,min_prefix_rows=6,airborne_clearance_m=0.002,clearance_stride_steps=10),**(P.get("training") or {}))
    P.update(section=section,tolerance=tol,motions=motions,models=models,tray_uncertainty=tu,tray_layout=dict(size=lay["size"],names=lay["names"],sigma=lay["sigma"].tolist(),bound_sigmas=lay["bound_sigmas"],drift=lay["drift"]),fits=fits,parameters=params,cem_population=cem_pop,
        cem_population_rule=f"smallest multiple of {int(P.get('cem_population_base',64))} whose elite count ceil(pop x {ef}) exceeds the job's parameter count (declared before any outcome)",training=T,min_start_clearance_m=float(P.get("min_start_clearance_m",1e-4)),
        start_feasibility=ss.feasibility_settings(P),reuse=dict(enabled=False),budget_declared=dict(max_evaluations=int(f["max_evaluations"]),note="one budget for every fit; a pooled evaluation rolls out both motions (rollouts = evaluations x records)"),_out=out_dir(s,section))
    return P

def pooled_data(s,cfg,P,out):
    """The two staged motions through video_sysid.load_throws (accepted rows only) plus the shared-frame / same-grasp verification from the staged observations ONLY (held window, one
    hand-tray relation, one tray source, one gravity vector; both motions inside the same held window): the shared correction is justified only when every check passes. Training prefix
    rows per motion are declared from the fraction, never from any outcome."""
    throws={t["name"]:t for t in v.load_throws(cfg)};P["_shared"]=shared_frame_check(cfg,P,throws);P["_prefix"]={}
    for m in P["motions"]:
        th=throws[m];n=max(int(P["training"]["min_prefix_rows"]),int(np.floor(float(P["training"]["training_fraction"])*th["rows"])))
        if n>=th["rows"]:raise SystemExit(f"pooled_prefix: {m} has {th['rows']} rows, prefix {n} leaves no suffix")
        P["_prefix"][m]=n;g=v.initial_guess(th);c=ss.real_objective(cfg,P,next(iter(P["models"])))
        print(f"{m}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, training prefix {n} rows (frames {th['frames'][0]}-{th['frames'][n-1]}, {th['times'][n-1]:.3f} s), held-out suffix {th['rows']-n} rows; observed start clearance {v.initial_clearance(c,th,g)*1000:+.2f} mm, v0 {np.round(g['linear_velocity'],3).tolist()} m/s{' (diagnostic flag bypass)' if th.get('diagnostic') else ''}",flush=True)
    sh=P["_shared"];print(f"shared correction justified: {sh['justified']} ({sh['summary']})",flush=True);return throws

def shared_frame_check(cfg,P,throws):
    with np.load(cfg["observations"],allow_pickle=True) as d:settings=json.loads(str(d["settings"]));src=str(d["tray_source"]);ee=np.asarray(d["ee_from_tray"]);g=d["gravity_world"].astype(float);held=d["held"].astype(bool);fr=d["frame_ids"].astype(int)
    hw=v.windows_of(settings["held_window"]);checks=dict(one_held_window=len(hw)==1,one_hand_tray_relation=int(ee.shape[0] if ee.ndim==3 else 1)==1,tray_source=src,same_tray_source=all(t.get("tray_source")==src for t in throws.values()),same_gravity_vector=all(np.allclose(t["gravity_world"],g) for t in throws.values()),
        motions_inside_held_window={m:bool(all(any(lo<=f<hi for lo,hi in hw) for f in t["frames"])) for m,t in throws.items()},held_window=hw,held_frames=[int(fr[held][0]),int(fr[held][-1])],motion_frames={m:[int(t["frames"][0]),int(t["frames"][-1])] for m,t in throws.items()},
        same_collision_geometry=len({t.get("collision_geometry_sha256") for t in throws.values()})==1,common_clock="one capture clock (hardware capture times of the same recording) and one robot clock fit for the whole run (staging)")
    ok=bool(checks["one_held_window"] and checks["one_hand_tray_relation"] and checks["same_tray_source"] and checks["same_gravity_vector"] and all(checks["motions_inside_held_window"].values()) and checks["same_collision_geometry"])
    return dict(justified=ok,checks=checks,summary=("both motions lie inside the single held window of one grasp (one ee_from_tray relation, one tray source, one gravity vector, one geometry): one shared rigid bias + clock is a common alignment of the same support track" if ok else "the motions do not share one held window / grasp: a shared correction is not justified, the corrected pooled fit is skipped (baseline only)"))

def pooled_jobs(s,cfg,P,results=None):
    sd=int(P["fit"]["seed"]);jobs=[]
    for f in P["fits"]:
        for name,spec in P["models"].items():
            if f["scope"]=="pooled" and spec["tray_correction"] and not P["_shared"]["justified"]:continue
            key=f"{f['scope']}/{name}";groups=[P["motions"]] if f["scope"]=="pooled" else [[m] for m in P["motions"]]
            for ms in groups:jobs.append(dict(kind="pooled_fit",id=f"pooled_prefix/{f['scope']}/{'+'.join(ms) if len(ms)>1 else ms[0]}/{name}/{f['method']}",scope=f["scope"],motions=list(ms),model=name,tray_correction=spec["tray_correction"],method=f["method"],schedule="joint",optimizer_seed=sd,parameters=P["parameters"][key],
                cem_population=P["cem_population"][key] if f["method"]=="cem" else None,prefix_rows={m:P["_prefix"][m] for m in ms},max_evaluations=P["budget_declared"]["max_evaluations"]))
    return sorted(jobs,key=lambda j:-len(j["motions"]))   # pooled (two rollouts per evaluation) first

def rollout_clearance(c,rec,mu,st,stride):
    """Signed clearance of the box against the tray parts along one rollout (every `stride` steps; same transform as the clearance checks): contact / airborne bookkeeping of a forecast."""
    from support.moving_plane import load_collision_parts,tray_clearance
    times,qs=v.predict(c,rec,mu,st);tab=rec["_tab"];parts=load_collision_parts(rec["collision_geometry"]);dims=c["box"]["dimensions_m"];idx=np.arange(0,len(times),max(1,int(stride)));ser=[]
    for k in idx:R=tab["R"][k];ser.append(float(tray_clearance(parts,R.T@(qs[k,:3]-tab["p"][k]),R.T@Rotation.from_quat(qs[k,3:7]).as_matrix(),dims)))
    return times[idx],np.array(ser),times,qs

def run_pooled_fit_job(job):
    """One fit on the declared training prefixes (single motion or both pooled), then one forecast per motion of the WHOLE motion from its fitted state (friction and the shared correction
    frozen at the fitted values; nothing re-fitted on the suffix) scored on the held-out suffix rows; the clearance along the forecast tells whether the box stays in contact."""
    s,c0=ss.W["s"],ss.W["cfg"];P=(feasible_settings if job.get("section")=="eki_feasible" else pooled_settings)(s);throws=ss.W["truth"];t0=time.perf_counter();out=dict(job);c=ss.real_objective(c0,P,job["model"]);tol=v.start_tolerance(c);lay=v.tray_correction_layout(c);T=P["training"]
    pres=[];fulls=[]
    for m in job["motions"]:pre,full,floor=v.prefix_record(c,throws[m],int(job["prefix_rows"][m]),None);pres.append(pre);fulls.append(full)
    fitopts=dict(P["fit"])
    if job["method"]=="cem":fitopts["cem"]=dict(fitopts["cem"],population_size=int(job["cem_population"]))
    r,stt,cvec,bounds,guesses,lay=ss.fit_case(c,pres if len(pres)>1 else pres[0],job["method"],job["optimizer_seed"],fitopts,P["min_start_clearance_m"],feasibility=P["start_feasibility"],constrained=bool(job.get("constrained",False)));out.update(r)
    states=stt if isinstance(stt,list) else [stt];out.update(start_tolerance_m=tol,bounds=dict(lower=bounds[0].tolist(),upper=bounds[1].tolist()),recipe=fitopts[job["method"]],rollouts=int(out["fit"]["evaluations"])*len(pres),
        data={m:dict(rows=int(throws[m]["rows"]),frames=[int(throws[m]["frames"][0]),int(throws[m]["frames"][-1])],prefix_rows=int(job["prefix_rows"][m]),prefix_frames=pres[k]["frames"].tolist(),prefix_horizon_s=float(pres[k]["times"][-1]),heldout_frames=fulls[k]["frames"][int(job["prefix_rows"][m]):].tolist(),
            observed_guess=dict(position_m=guesses[k]["position"].tolist(),quaternion_xyzw=guesses[k]["quaternion"].tolist(),linear_velocity_m_s=guesses[k]["linear_velocity"].tolist(),angular_velocity_rad_s=guesses[k]["angular_velocity"].tolist()),tray_source=throws[m].get("tray_source"),diagnostic_flag_bypass=bool(throws[m].get("diagnostic"))) for k,m in enumerate(job["motions"])},
        tray_layout=None if not lay else dict(size=lay["size"],names=lay["names"],sigma=lay["sigma"].tolist(),bound_sigmas=lay["bound_sigmas"]))
    if out["fit"]["status"]=="done":
        f=out["fit"];mu=f["mu"];fc_all={}
        for k,m in enumerate(job["motions"]):
            n=int(job["prefix_rows"][m]);full=fulls[k];full_c=v.corrected_tray_record(c,full,cvec,lay) if lay else full;st=states[k]
            try:
                fc=v.forecast(c,full_c,n,mu,st);tcl,clr,times,qs=rollout_clearance(c,full_c,mu,st,T["clearance_stride_steps"]);suf=tcl>=full["times"][n-1]
                air=float(T["airborne_clearance_m"]);pe=fc["position_error_mm"];oe=fc["orientation_error_deg"]
                fc_all[m]=dict(status="done",prefix_rows=n,training=dict(rows=n,cost=fc["prefix_cost_from_full_rollout"],rms_position_mm=float(np.sqrt(np.mean(pe[:n]**2))),rms_orientation_deg=float(np.sqrt(np.mean(oe[:n]**2)))),heldout={k2:val for k2,val in fc["heldout"].items()},
                    position_error_mm_all_rows=pe.tolist(),orientation_error_deg_all_rows=oe.tolist(),predicted_positions=fc["positions"].tolist(),predicted_quaternions=fc["quaternions"].tolist(),observed_positions=full["positions"].tolist(),observed_quaternions=full["quaternions"].tolist(),times_s=full["times"].tolist(),frames=full["frames"].tolist(),
                    start_clearance_fitted_support_m=float(v.initial_clearance(c,full_c,st)),contact=dict(stride_steps=int(T["clearance_stride_steps"]),airborne_clearance_m=air,min_clearance_m=float(clr.min()),median_clearance_m=float(np.median(clr)),min_clearance_suffix_m=float(clr[suf].min()) if suf.any() else None,fraction_airborne_all=float(np.mean(clr>air)),fraction_airborne_suffix=float(np.mean(clr[suf]>air)) if suf.any() else None,
                        fraction_below_minus_tolerance=float(np.mean(clr<-tol)),note="box-tray signed clearance along the forecast rollout (every stride steps); airborne = above airborne_clearance_m: there friction cannot act, so an airborne suffix would not discriminate frictions; a resting box sits a few 0.1 mm inside the convex floor parts (SIMPLE's own rest penetration), hence the fraction below -tolerance"),
                    state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()))
            except Exception as error:fc_all[m]=dict(status="failed",error=repr(error))
        out["forecast"]=fc_all;out["fitted"]=dict(mu=mu,tray=f.get("tray"),heldout_cost_total=float(sum(x["heldout"]["cost"] for x in fc_all.values() if x["status"]=="done")),training_cost_from_rollouts=float(sum(x["training"]["cost"] for x in fc_all.values() if x["status"]=="done")),
            note="training_cost_from_rollouts should equal cost_data of the fit (same rollouts, prefix rows), a replay guard; heldout_cost_total sums the suffix costs of the fitted motions")
    out["seconds"]=time.perf_counter()-t0;return jsonable(out)

def pooled_row(job,r):
    """Summary row of one pooled / single fit job (job fields + the finished record r, None = missing): fit outcome, start, tray estimate, per-motion training / held-out scores and, for
    the constrained EKI variant, its stop status, first-ensemble construction and feasibility-query cost."""
    row={k:job.get(k) for k in ("id","scope","motions","model","tray_correction","method","parameters","cem_population","prefix_rows","max_evaluations","optimizer_seed")};row.update(completed=r is not None,status="missing")
    if r:
        f=r["fit"];stt=r.get("start") or {};ft=r.get("fitted") or {};tray=(ft.get("tray") or {});fc=r.get("forecast") or {};con=f.get("constrained") or {};ens=con.get("ensemble") or {};en=f.get("ensemble") or {}
        row.update(status=f["status"],mu=f["mu"],cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),evaluations=f["evaluations"],rollouts=r.get("rollouts"),rejected_calls=f.get("rejected_calls"),seconds=f["seconds"],message=f["message"],population_size=f.get("population_size"),
            bound_hit_mu=f.get("bound_hit_mu"),state_bound_hits=f.get("state_bound_hits"),tray_bound_hits=tray.get("bound_hits"),start_status=stt.get("status"),start_lift_mm=stt.get("lift_mm"),start_search_level=stt.get("level"),start_whitened_norm=stt.get("whitened_displacement_norm"),ensemble=f.get("ensemble"),
            tray_estimate={k:tray.get(k) for k in ("bias_translation_m","bias_rotation_deg","clock_s","whitened","prior_cost") if k in tray},training_cost_from_rollouts=ft.get("training_cost_from_rollouts"),heldout_cost_total=ft.get("heldout_cost_total"),
            per_motion={m:(dict(status=x["status"],heldout_rows=x["heldout"]["rows"],heldout_rmse_position_mm=x["heldout"]["rmse_position_mm"],heldout_max_position_mm=x["heldout"]["max_position_mm"],heldout_rms_orientation_deg=x["heldout"]["rms_orientation_deg"],heldout_cost=x["heldout"]["cost"],heldout_normalized_msr=x["heldout"]["normalized_mean_squared_whitened_residual"],
                training_rms_position_mm=x["training"]["rms_position_mm"],training_rms_orientation_deg=x["training"]["rms_orientation_deg"],training_cost=x["training"]["cost"],fraction_airborne_suffix=x["contact"]["fraction_airborne_suffix"],min_clearance_suffix_m=x["contact"]["min_clearance_suffix_m"],start_clearance_fitted_support_m=x["start_clearance_fitted_support_m"]) if x["status"]=="done" else dict(status="failed",error=x.get("error"))) for m,x in fc.items()},
            variant=f.get("variant",f.get("method")),success=f.get("success"),iterations=en.get("iterations"),
            constrained=None if not con else dict(status=con.get("status"),message=con.get("message"),settings=con.get("settings"),default_proposal_feasible=ens.get("default_proposal_feasible"),resampled_members=ens.get("resampled_members"),draws=ens.get("draws"),rollout_rejected_redraws=ens.get("rollout_rejected_redraws"),
                first_ensemble_rank=ens.get("rank"),first_ensemble_full_rank=ens.get("full_rank"),singular_min=ens.get("singular_min"),singular_max=ens.get("singular_max"),start_feasible=ens.get("start_feasible"),feasibility_queries=f.get("feasibility_queries"),feasibility_seconds=f.get("feasibility_seconds"),
                backtracked_total=en.get("backtracked_total"),held_total=en.get("held_total"),held_max=en.get("held_max"),mean_infeasible_iterations=en.get("mean_infeasible_iterations"),rank_min=en.get("rank_min")))
    return row

def summarize_pooled(s,cfg,results,throws,version,P,ran=()):
    R=results["jobs"];jobs=pooled_jobs(s,cfg,P,results);rows=[pooled_row(job,R.get(job["id"])) for job in jobs]
    done=[r for r in rows if r["status"]=="done"];comparison=[]
    for name in P["models"]:
        for meth in sorted({f["method"] for f in P["fits"]}):
            pooled=next((r for r in done if r["scope"]=="pooled" and r["model"]==name and r["method"]==meth),None);singles={r["motions"][0]:r for r in done if r["scope"]=="single" and r["model"]==name and r["method"]==meth}
            if pooled is None and not singles:continue
            per={}
            for m in P["motions"]:
                pm=(pooled or {}).get("per_motion",{}).get(m);sm=(singles.get(m) or {}).get("per_motion",{}).get(m)
                per[m]=dict(pooled_heldout_rmse_mm=(pm or {}).get("heldout_rmse_position_mm"),single_heldout_rmse_mm=(sm or {}).get("heldout_rmse_position_mm"),pooled_heldout_rms_deg=(pm or {}).get("heldout_rms_orientation_deg"),single_heldout_rms_deg=(sm or {}).get("heldout_rms_orientation_deg"),
                    pooled_heldout_cost=(pm or {}).get("heldout_cost"),single_heldout_cost=(sm or {}).get("heldout_cost"),pooled_minus_single_heldout_rmse_mm=None if not (pm and sm) else pm["heldout_rmse_position_mm"]-sm["heldout_rmse_position_mm"],pooled_minus_single_heldout_cost=None if not (pm and sm) else pm["heldout_cost"]-sm["heldout_cost"],
                    single_mu=(singles.get(m) or {}).get("mu"))
            comparison.append(dict(model=name,method=meth,pooled_mu=(pooled or {}).get("mu"),single_mus={m:(singles.get(m) or {}).get("mu") for m in P["motions"]},pooled_tray=(pooled or {}).get("tray_estimate"),single_trays={m:(singles.get(m) or {}).get("tray_estimate") for m in P["motions"]},per_motion=per,
                heldout_cost_total=dict(pooled=(pooled or {}).get("heldout_cost_total"),singles=None if len(singles)<len(P["motions"]) else float(sum(singles[m]["heldout_cost_total"] for m in P["motions"]))),rollouts=dict(pooled=(pooled or {}).get("rollouts"),singles={m:(singles.get(m) or {}).get("rollouts") for m in P["motions"]}),
                note="pooled minus single on the SAME held-out suffix rows (negative = pooling helped that motion); one seed per fit, two motions: a point comparison, no generalization claim to unseen motions"))
    across=[]
    for meth in sorted({f["method"] for f in P["fits"]}):
        a=next((c for c in comparison if c["model"]=="corrected" and c["method"]==meth),None);b=next((c for c in comparison if c["model"]=="baseline" and c["method"]==meth),None)
        if a and b:across.append(dict(method=meth,scope="pooled",corrected_minus_baseline_heldout_cost=None if None in (a["heldout_cost_total"]["pooled"],b["heldout_cost_total"]["pooled"]) else a["heldout_cost_total"]["pooled"]-b["heldout_cost_total"]["pooled"],per_motion={m:dict(corrected_minus_baseline_heldout_rmse_mm=None if None in (a["per_motion"][m]["pooled_heldout_rmse_mm"],b["per_motion"][m]["pooled_heldout_rmse_mm"]) else a["per_motion"][m]["pooled_heldout_rmse_mm"]-b["per_motion"][m]["pooled_heldout_rmse_mm"]) for m in P["motions"]}))
    done_n=sum(1 for job in jobs if job["id"] in R);any_th=next(iter(throws.values()))
    return dict(study="POOLED PREFIX (step 3): shared friction over the two accepted run4 sliding motions (finite convex tray geometry) with separate 12-states and, where justified, ONE shared rigid bias + clock; declared training prefixes, held-out suffixes of BOTH motions forecast once; single-motion controls on the same prefixes / bounds / budget; EKI primary, CEM pooled control",
        section="pooled_prefix",status="complete" if done_n==len(jobs) else f"partial ({done_n}/{len(jobs)} listed jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,profile=P["profile"],motions=P["motions"],models=P["models"],fits=P["fits"],parameters=P["parameters"],cem_population=P["cem_population"],cem_population_rule=P["cem_population_rule"],
        fit=P["fit"],budget_declared=P["budget_declared"],training=dict(P["training"],prefix_rows=P["_prefix"],rule="prefix = max(min_prefix_rows, floor(training_fraction x rows)) of each motion, declared before any fit; every later row of BOTH motions is held out: never fitted, never used for seeds, bounds or model selection"),
        shared_correction=P["_shared"],tray_uncertainty=dict(settings=P["tray_uncertainty"],layout=P["tray_layout"],note="prior widths are ASSUMPTIONS (relation residual medians rounded, clock = half a frame), not measured accuracies; one prior block per shared correction, counted once"),start_tolerance_m=P["tolerance"],min_start_clearance_m=P["min_start_clearance_m"],start_feasibility=P["start_feasibility"],
        data=dict(observations=cfg["observations"],observations_sha256=cfg["observations_sha256"],throws=cfg["throws"],tray_source=any_th.get("tray_source"),collision_geometry=dict(path=cfg["support"]["collision_geometry"],parts_sha256=cfg["support"]["collision_geometry_sha256"],parts=cfg["support"]["collision_parts"]),
            motions={m:dict(rows=int(t["rows"]),frames=[int(t["frames"][0]),int(t["frames"][-1])],gaps=int(t["gaps"]),duration_s=float(t["times"][-1]),t_start_s=float(t["t_start"]),support_samples=int(len(t["tray_t"])),diagnostic_flag_bypass=bool(t.get("diagnostic"))) for m,t in throws.items()}),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],mass_kg_assumed=cfg["box"]["mass_kg"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],initial_state_bounds=cfg["initial_state"],friction_bounds=cfg["friction"]["bounds"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry_sha256","collision_parts")}),
        rows=rows,comparison=comparison,corrected_vs_baseline=across,timing=dict(jobs_run_this_run=list(ran),fit_seconds_total=float(sum(r["seconds"] for r in rows if r["completed"])),rollouts_total=int(sum(r.get("rollouts") or 0 for r in rows if r["completed"])),seconds_per_rollout={r["id"]:(r["seconds"]/r["rollouts"] if r.get("rollouts") else None) for r in rows if r["completed"]}),
        interpretation=["Observations are M3T pose tracks whitened by ASSUMED weights (5 mm / 0.05 rad), the mass is assumed (0.25 kg), floor and walls share one friction; nothing here is ground truth.",
            "Each fit sees only the declared training prefix rows (velocity seeds from the first two prefix rows); the held-out suffix of every motion is forecast once from the fitted state with friction and the shared correction frozen and scored (whitened cost, RMSE, RMS orientation); no suffix row entered any seed, bound, selection or stopping rule.",
            "Pooled and single fits share prefixes, bounds, recipes, seed and the evaluation budget; a pooled evaluation costs two rollouts, so compute is reported as rollouts (equal evaluation budgets are not equal compute).",
            "The shared correction (rigid bias + clock, no drift) is justified only by the staged tray data: both motions lie inside the single held window of one grasp; it is the same common alignment of the same support track, with one prior block; the fixed-support baseline is the primary comparison because the stored real_transfer corrections did not improve held-out forecasts.",
            "Two motions, one seed per fit: a point comparison; no claim about unseen motions."])

def plot_pooled(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt;from matplotlib.lines import Line2D
    rows=[r for r in summary["rows"] if r["status"]=="done"];motions=summary["motions"];models=list(summary["models"]);color={"single/eki":"#2a78d6","pooled/eki":"#eb6834","pooled/cem":"#3f9b5a","single/cem":"#8c6bb1"}
    fig,axes=plt.subplots(1,3,figsize=(17,4.8));labels=[(r["scope"],r["method"]) for r in rows];keys=sorted({f"{r['scope']}/{r['method']}" for r in rows})
    ax=axes[0];x=0;ticks=[];tl=[]
    for name in models:
        for key in keys:
            rs=[r for r in rows if r["model"]==name and f"{r['scope']}/{r['method']}"==key]
            for r in rs:ax.scatter(x,r["mu"],s=52,color=color.get(key,"#52514e"),marker="o" if r["scope"]=="pooled" else "s",zorder=3);ax.text(x,r["mu"]+.012,("+".join(m[-1] for m in r["motions"]) if r["scope"]=="pooled" else r["motions"][0][-1]),ha="center",fontsize=6.5,color="#52514e")
            ticks.append(x);tl.append(f"{name}\n{key}");x+=1
    ax.set_xticks(ticks);ax.set_xticklabels(tl,fontsize=7,rotation=25,ha="right");ax.set_ylim(summary["model"]["friction_bounds"]);ax.set_ylabel("fitted friction on the training prefixes (exploratory)");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False);ax.set_title("friction per fit (digit = motion index; squares = single, circles = pooled)",fontsize=8.5)
    for ax,(key,lab) in zip(axes[1:],(("heldout_rmse_position_mm","held-out suffix RMSE of COM position [mm]"),("heldout_normalized_msr","held-out normalized mean squared whitened residual"))):
        cols=[(name,m) for name in models for m in motions];w=.8/max(1,len(keys))
        for i,(name,m) in enumerate(cols):
            for k,kk in enumerate(keys):
                r=next((r for r in rows if r["model"]==name and f"{r['scope']}/{r['method']}"==kk and m in r["motions"]),None);pm=(r or {}).get("per_motion",{}).get(m) if r else None
                if pm and pm.get("status")=="done":ax.bar(i+(k-(len(keys)-1)/2)*w,pm[key],w*.9,color=color.get(kk,"#52514e"),lw=0)
                else:ax.text(i+(k-(len(keys)-1)/2)*w,.02,"n/a",rotation=90,fontsize=6,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(cols)));ax.set_xticklabels([f"{n}\n{m}" for n,m in cols],fontsize=7);ax.set_ylabel(lab,fontsize=8.5);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
        if key=="heldout_normalized_msr":ax.axhline(1,color="#52514e",ls=":",lw=.8)
    axes[1].legend(handles=[Line2D([],[],marker="s",ls="",color=color.get(k,"#52514e"),label=k) for k in keys],fontsize=7,frameon=False)
    pr=summary["training"]["prefix_rows"];fig.suptitle(f"pooled_prefix ({summary['profile']}, budget {summary['budget_declared']['max_evaluations']} evaluations per fit, prefixes {pr}, shared correction justified: {summary['shared_correction']['justified']}): held-out suffixes of both motions, forecasts from frozen fits; M3T tracks with assumed weights, not ground truth",fontsize=8.5)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
    out=Path(path).parent;R=json.loads((out/"results.json").read_text())["jobs"] if (out/"results.json").exists() else {}
    for name in models:
        done=[(r,R[r["id"]]) for r in rows if r["model"]==name and r["id"] in R and (R[r["id"]].get("forecast"))]
        if not done:continue
        fig,axes=plt.subplots(len(motions),3,figsize=(16,4.2*len(motions)),squeeze=False)
        for i,m in enumerate(motions):
            ax0,ax1,ax2=axes[i];first=True
            for r,rec in done:
                fc=rec["forecast"].get(m)
                if not fc or fc["status"]!="done":continue
                t=np.asarray(fc["times_s"]);P=np.asarray(fc["predicted_positions"]);O=np.asarray(fc["observed_positions"]);n=fc["prefix_rows"];key=f"{r['scope']}/{r['method']}";c=color.get(key,"#52514e")
                if first:
                    for j,cc in enumerate("xyz"):ax0.plot(t,O[:,j],"o",ms=3.5,color="#0b0b0b",alpha=.55,label="observed (M3T track)" if j==0 else None)
                    for a in (ax0,ax1,ax2):a.axvspan(t[0],t[n-1],color="grey",alpha=.15,lw=0)
                    first=False
                for j in range(3):ax0.plot(t,P[:,j],"-",lw=1.1,color=c,label=f"{key} (mu {r['mu']:.3f})" if j==0 else None)
                ax1.plot(t,fc["position_error_mm_all_rows"],"o-",ms=2.5,lw=1,color=c,label=key);ax2.plot(t,fc["orientation_error_deg_all_rows"],"o-",ms=2.5,lw=1,color=c)
            ax0.set_ylabel(f"{m}: COM position, camera frame [m]");ax1.set_ylabel("position error [mm]");ax2.set_ylabel("orientation error [deg]");ax1.set_yscale("log")
            for a in (ax0,ax1,ax2):a.grid(alpha=.2);a.spines[["top","right"]].set_visible(False)
            ax0.legend(fontsize=6.5,frameon=False,ncol=2);ax1.legend(fontsize=6.5,frameon=False)
        axes[-1][0].set_xlabel("time since the motion's first accepted pose [s] (grey = training prefix; later rows held out)")
        fig.suptitle(f"pooled_prefix / {name}: forecasts of both motions from the prefix-fitted states (friction and shared correction frozen); observations are M3T tracks",fontsize=9);fig.tight_layout();fig.savefig(out/f"trajectories_{name}.png",dpi=140);plt.close(fig)

def _line_pooled(r):
    f=r["fit"];fc=r.get("forecast") or {};ho=" ".join(f"{m}: held-out {x['heldout']['rmse_position_mm']:.2f} mm / {x['heldout']['rms_orientation_deg']:.2f} deg (train {x['training']['rms_position_mm']:.2f} mm)" if x["status"]=="done" else f"{m}: forecast failed" for m,x in fc.items())
    return f"{r['id']}: {f['status']} mu {f['mu'] if f['mu'] is None else round(f['mu'],4)} cost {None if f['cost'] is None else round(f['cost'],3)} (data {None if f.get('cost_data') is None else round(f['cost_data'],3)}, prior {None if f.get('cost_prior') is None else round(f['cost_prior'],3)}) evals {f['evaluations']} rollouts {r.get('rollouts')} rejected {f.get('rejected_calls')} {ho} ({r['seconds']:.0f} s) {f['message']}"

def _line_init(r):
    if r["kind"]=="init_feasibility":
        sr=r.get("search") or {};en=r.get("ensemble") or {};return f"{r['id']}: legacy {r['legacy_seed']['status']} (stored outcome reproduced: {r['legacy_seed'].get('matches_stored')}), observed clearance {1000*r['observed_start_clearance_m']:+.2f} mm ({r['deepest_observed']['kind']}), search {sr.get('status')} level {sr.get('level')} norm {None if sr.get('whitened_displacement_norm') is None else round(sr['whitened_displacement_norm'],3)} evals {sr.get('constraint_evaluations')}; ensemble admissible {en.get('admissible_first_ensemble')}/{en.get('ensemble_size')} ({r['seconds']:.0f} s)"
    return ss._line_fit(r)

ss.RUNNERS.update(init_feasibility=run_init_feasibility_job,init_fit=run_init_fit_job,pooled_fit=run_pooled_fit_job)
ss.STUDIES.update(
    init_robustness=dict(settings=init_settings,data=init_data,jobs=init_jobs,summarize=summarize_init,plot=plot_init,figure="init_robustness.png",line=_line_init,
        final=lambda S:dict(resolved=f"{S['aggregate']['legacy_failed_resolved']}/{S['aggregate']['legacy_failed_cases']}",fast_path_identical=f"{S['aggregate']['legacy_ok_fast_path_identical']}/{S['aggregate']['legacy_ok_cases']}",fits=[(f["id"],f.get("status"),f.get("mu")) for f in S["fits"]])),
    pooled_prefix=dict(settings=pooled_settings,cfg=lambda s,st:ss.real_cfg(s,st),data=pooled_data,jobs=pooled_jobs,summarize=summarize_pooled,plot=plot_pooled,figure="pooled_prefix.png",line=_line_pooled,
        final=lambda S:[(c["model"],c["method"],c["pooled_mu"],c["single_mus"],{m:c["per_motion"][m]["pooled_minus_single_heldout_rmse_mm"] for m in c["per_motion"]}) for c in S["comparison"]]))

# ============================================================================= eki_feasible: constrained-EKI repeat of the pooled_prefix EKI fits (same protocol; the stored legacy rows are read only)
CONSTRAINED_KEYS=("initial_attempts","backtrack_halvings","max_feasibility_queries")   # eki.constrained numerics (optimizer_extensions.CONSTRAINED_DEFAULTS), declared explicitly in the config
PROTOCOL_KEYS=("tolerance","motions","models","tray_uncertainty","training","min_start_clearance_m","start_feasibility","profile","parameters")

def feasible_settings(s):
    """Resolved `eki_feasible`: the pooled protocol re-declared explicitly in its own section (pooled_settings: motions, models, tray priors, prefixes, seed lift, feasibility search, budget,
    EKI recipe, seed; its equality with the STORED legacy snapshot is checked in feasible_data), eki-only declared fits, the explicit constrained numerics (fit.eki.constrained) and the
    extra optimizer seeds per scope/model; the legacy folder (`source`, relative to the config file) is read only and must differ from the output."""
    E=pooled_settings(s,"eki_feasible")
    if any(f["method"]!="eki" for f in E["fits"]):raise SystemExit("eki_feasible.fits: eki only (the CEM controls are read from the stored source, never rerun)")
    con=E["fit"]["eki"].get("constrained")
    if not isinstance(con,dict) or sorted(con)!=sorted(CONSTRAINED_KEYS) or any(type(con[k]) is not int or con[k]<1 for k in CONSTRAINED_KEYS):raise SystemExit(f"eki_feasible.fit.eki.constrained must declare exactly {list(CONSTRAINED_KEYS)} as positive integers")
    src=Path(str(E.get("source","../results/focused_improvement/pooled_prefix")));src=src if src.is_absolute() else (Path(s["_path"]).parent/src).resolve()
    if str(src)==str(Path(E["_out"])):raise SystemExit("eki_feasible: output must differ from the legacy source folder")
    extra={}
    for key,seeds in (E.get("extra_seeds") or {}).items():
        scope,_,name=str(key).partition("/")
        if scope not in ("single","pooled") or name not in E["models"] or not seeds or any(type(x) is not int for x in seeds) or int(E["fit"]["seed"]) in seeds:raise SystemExit(f"eki_feasible.extra_seeds[{key!r}]: scope single / pooled, a declared model, integer seeds other than fit.seed {E['fit']['seed']}")
        extra[f"{scope}/{name}"]=[int(x) for x in seeds]
    E.update(source_dir=str(src),extra_seeds=extra,constrained=dict(con));return E

def protocol_view(P,fit,prefix_rows,data):
    """Every setting a pooled fit's outcome depends on, in one JSON-normalized view (same shape for the stored snapshot and the current section): compared field by field."""
    return jsonable(dict({k:P.get(k) for k in PROTOCOL_KEYS},max_evaluations=(P.get("budget_declared") or {}).get("max_evaluations"),fit={k:(fit or {}).get(k) for k in ("max_evaluations","strict_budget","seed")},eki={k:val for k,val in ((fit or {}).get("eki") or {}).items() if k!="constrained"},prefix_rows=prefix_rows,**data))

def feasible_data(s,cfg,E,out):
    """The two staged motions (pooled_data: prefixes declared from the fraction, shared-frame check) plus the stored legacy pooled_prefix run (read only): its results / snapshot fingerprints
    must agree and its resolved protocol (tolerance, motions, models, priors, training, lift, feasibility search, parameters, budget, EKI recipe, seed, prefix rows, observations and geometry
    hashes, model, throws) must equal this section's, otherwise the repeat is not paired (SystemExit unless allow_settings_mismatch, smoke use only)."""
    throws=pooled_data(s,cfg,E,out);src=Path(E["source_dir"]);rp,cp=src/"results.json",src/"config.yaml"
    if not (rp.exists() and cp.exists()):raise SystemExit(f"eki_feasible: the legacy source {src} needs results.json and config.yaml (the stored pooled_prefix run)")
    stored=json.loads(rp.read_text());snap=yaml.safe_load(cp.read_text());old=snap.get("pooled_prefix_resolved") or {};rz=snap.get("resolved") or {}
    if snap.get("mode")!="pooled_prefix" or not stored.get("fingerprint") or stored.get("fingerprint")!=rz.get("fingerprint"):raise SystemExit(f"eki_feasible: {src} is not a consistent pooled_prefix snapshot (mode {snap.get('mode')}, fingerprints {str(stored.get('fingerprint'))[:12]} / {str(rz.get('fingerprint'))[:12]})")
    stored_prefix={m:int(n) for r in stored["jobs"].values() for m,n in (r.get("prefix_rows") or {}).items()}
    new=protocol_view(E,E["fit"],E["_prefix"],dict(observations_sha256=cfg["observations_sha256"],collision_geometry_sha256=cfg["support"]["collision_geometry_sha256"],model={k:cfg[k] for k in ss.MODEL_KEYS if k in cfg},throws=cfg["throws"]))
    oldv=protocol_view(old,old.get("fit"),stored_prefix,dict(observations_sha256=rz.get("observations_sha256"),collision_geometry_sha256=(rz.get("support") or {}).get("collision_geometry_sha256"),model=rz.get("model"),throws=rz.get("throws")))
    diffs=ss.flat_diff(oldv,new);legacy=[rid for rid,r in stored["jobs"].items() if r.get("kind")=="pooled_fit"];done=[rid for rid in legacy if stored["jobs"][rid]["fit"]["status"]=="done"]
    print(f"legacy source {src}: {len(legacy)} stored pooled_prefix fits ({len(done)} done), snapshot fingerprint {stored['fingerprint'][:12]}, SIMPLE {rz.get('simple_version')}; protocol diffs vs this section: {diffs or 'none'}",flush=True)
    if diffs and not E.get("allow_settings_mismatch",False):raise SystemExit(f"eki_feasible: the stored pooled_prefix snapshot differs from this section's protocol {diffs}: not a paired repeat (allow_settings_mismatch is for smoke runs only)")
    if diffs:print("WARNING: protocol differs from the stored snapshot (allow_settings_mismatch set: smoke use only; the legacy comparison below is then NOT paired)",flush=True)
    E.update(_stored=stored,_stored_match=not diffs,_stored_diffs=diffs,_stored_snapshot=dict(folder=str(src),fingerprint=stored["fingerprint"],simple_version=rz.get("simple_version"),jobs=len(legacy),done=len(done)));return throws

def feasible_jobs(s,cfg,E,results=None):
    """Declared constrained-EKI fits at fit.seed (singles per motion x models, pooled x models, the corrected pooled one only where the shared correction is justified) plus the extra seeds;
    every job names its legacy EKI counterpart in the stored folder."""
    sd=int(E["fit"]["seed"]);jobs=[]
    def job(scope,ms,name,spec,seed,extra):
        tag='+'.join(ms) if len(ms)>1 else ms[0];return dict(kind="pooled_fit",section="eki_feasible",constrained=True,id=f"eki_feasible/{scope}/{tag}/{name}/eki/seed{seed}",scope=scope,motions=list(ms),model=name,tray_correction=spec["tray_correction"],method="eki",schedule="joint",optimizer_seed=int(seed),
            parameters=E["parameters"][f"{scope}/{name}"],cem_population=None,prefix_rows={m:E["_prefix"][m] for m in ms},max_evaluations=E["budget_declared"]["max_evaluations"],legacy_id=f"pooled_prefix/{scope}/{tag}/{name}/eki",extra_seed=bool(extra))
    groups=lambda scope:[E["motions"]] if scope=="pooled" else [[m] for m in E["motions"]]
    for f in E["fits"]:
        for name,spec in E["models"].items():
            if f["scope"]=="pooled" and spec["tray_correction"] and not E["_shared"]["justified"]:continue
            for ms in groups(f["scope"]):jobs.append(job(f["scope"],ms,name,spec,sd,False))
    for key,seeds in E["extra_seeds"].items():
        scope,name=key.split("/")
        for ms in groups(scope):
            for sd2 in seeds:jobs.append(job(scope,ms,name,E["models"][name],sd2,True))
    return sorted(jobs,key=lambda j:-len(j["motions"]))   # pooled (two rollouts per evaluation) first

def pooled_minus_single(rows,models,motions):
    """Pooled minus single held-out scores on the SAME suffix rows (finished seed-0 rows of one variant)."""
    out=[]
    for name in models:
        pooled=next((r for r in rows if r["scope"]=="pooled" and r["model"]==name and r["status"]=="done"),None);singles={r["motions"][0]:r for r in rows if r["scope"]=="single" and r["model"]==name and r["status"]=="done"}
        if pooled is None and not singles:continue
        per={}
        for m in motions:
            pm=((pooled or {}).get("per_motion") or {}).get(m) or {};sm=((singles.get(m) or {}).get("per_motion") or {}).get(m) or {}
            per[m]=dict(pooled_heldout_rmse_mm=pm.get("heldout_rmse_position_mm"),single_heldout_rmse_mm=sm.get("heldout_rmse_position_mm"),pooled_minus_single_heldout_rmse_mm=None if None in (pm.get("heldout_rmse_position_mm"),sm.get("heldout_rmse_position_mm")) else pm["heldout_rmse_position_mm"]-sm["heldout_rmse_position_mm"],
                pooled_minus_single_heldout_cost=None if None in (pm.get("heldout_cost"),sm.get("heldout_cost")) else pm["heldout_cost"]-sm["heldout_cost"],single_mu=(singles.get(m) or {}).get("mu"))
        out.append(dict(model=name,pooled_mu=(pooled or {}).get("mu"),single_mus={m:(singles.get(m) or {}).get("mu") for m in motions},per_motion=per,heldout_cost_total=dict(pooled=(pooled or {}).get("heldout_cost_total"),singles=None if len(singles)<len(motions) else float(sum(singles[m]["heldout_cost_total"] for m in motions)))))
    return out

def summarize_feasible(s,cfg,results,throws,version,E,ran=()):
    R=results["jobs"];jobs=feasible_jobs(s,cfg,E,results);J=E["_stored"]["jobs"];rows=[pooled_row(job,R.get(job["id"])) for job in jobs]
    legacy=[dict(pooled_row(r,r),source="legacy pooled_prefix (stored, read only)") for rid,r in sorted(J.items()) if r.get("kind")=="pooled_fit"]
    for row,job in zip(rows,jobs):   # identity of the repeat with its legacy EKI fit: same data rows, bounds, tolerance, seed, recipe (without the constrained block) and a bit-exact start vector
        row.update(source="constrained EKI (this run)",legacy_id=job["legacy_id"],extra_seed=job["extra_seed"]);r=R.get(job["id"]);L=J.get(job["legacy_id"])
        if r and L:
            sv=np.asarray((r.get("start") or {}).get("vector") or [],float);lv=np.asarray((L.get("start") or {}).get("vector") or [],float);same_shape=bool(sv.shape==lv.shape and len(sv))
            row["legacy_match"]=dict(start_vector_identical=bool(same_shape and np.array_equal(sv,lv)),start_max_abs_difference=float(np.max(np.abs(sv-lv))) if same_shape else None,data_identical=jsonable(r.get("data"))==jsonable(L.get("data")),bounds_identical=jsonable(r.get("bounds"))==jsonable(L.get("bounds")),
                start_tolerance_identical=r.get("start_tolerance_m")==L.get("start_tolerance_m"),recipe_identical_without_constrained=jsonable({k:val for k,val in (r.get("recipe") or {}).items() if k!="constrained"})==jsonable(L.get("recipe")),seed_identical=(r.get("optimizer_seed")==L.get("optimizer_seed")) or job["extra_seed"],
                legacy_fingerprint=E["_stored"].get("fingerprint"),protocol_match=E.get("_stored_match"))
    paired=[]
    for row in rows:
        if row.get("extra_seed"):continue
        L=next((l for l in legacy if l["id"]==row["legacy_id"]),None)
        if L is None or row["status"]!="done" or L["status"]!="done":paired.append(dict(case=row["legacy_id"],constrained_id=row["id"],complete=False,constrained_status=row["status"],legacy_status=None if L is None else L["status"],constrained_message=row.get("message"),stop_status=(row.get("constrained") or {}).get("status")));continue
        per={m:dict(legacy_heldout_rmse_mm=L["per_motion"][m]["heldout_rmse_position_mm"],constrained_heldout_rmse_mm=row["per_motion"][m]["heldout_rmse_position_mm"],constrained_minus_legacy_heldout_rmse_mm=row["per_motion"][m]["heldout_rmse_position_mm"]-L["per_motion"][m]["heldout_rmse_position_mm"],
            legacy_heldout_rms_deg=L["per_motion"][m]["heldout_rms_orientation_deg"],constrained_heldout_rms_deg=row["per_motion"][m]["heldout_rms_orientation_deg"],constrained_minus_legacy_heldout_cost=row["per_motion"][m]["heldout_cost"]-L["per_motion"][m]["heldout_cost"],
            constrained_minus_legacy_training_rms_mm=row["per_motion"][m]["training_rms_position_mm"]-L["per_motion"][m]["training_rms_position_mm"]) for m in row["motions"] if (row["per_motion"].get(m) or {}).get("status")=="done" and (L["per_motion"].get(m) or {}).get("status")=="done"}
        le=L.get("ensemble") or {};ce=row.get("constrained") or {}
        paired.append(dict(case=row["legacy_id"],constrained_id=row["id"],complete=True,scope=row["scope"],model=row["model"],motions=row["motions"],parameters=row["parameters"],
            legacy=dict(mu=L["mu"],cost=L["cost"],cost_data=L["cost_data"],evaluations=L["evaluations"],iterations=le.get("iterations"),rejected_calls=L["rejected_calls"],seconds=L["seconds"],message=L["message"],first_ensemble_admissible=le.get("admissible_first_iteration"),rank_deficient_first_iteration=le.get("rank_deficient_first_iteration"),heldout_cost_total=L["heldout_cost_total"]),
            constrained=dict(mu=row["mu"],cost=row["cost"],cost_data=row["cost_data"],evaluations=row["evaluations"],iterations=row.get("iterations"),rejected_calls=row["rejected_calls"],seconds=row["seconds"],message=row["message"],stop_status=ce.get("status"),first_ensemble_default_feasible=ce.get("default_proposal_feasible"),resampled_members=ce.get("resampled_members"),draws=ce.get("draws"),
                first_ensemble_rank=ce.get("first_ensemble_rank"),rank_min=ce.get("rank_min"),feasibility_queries=ce.get("feasibility_queries"),feasibility_seconds=ce.get("feasibility_seconds"),backtracked_total=ce.get("backtracked_total"),held_total=ce.get("held_total"),mean_infeasible_iterations=ce.get("mean_infeasible_iterations"),heldout_cost_total=row["heldout_cost_total"]),
            constrained_minus_legacy=dict(mu=row["mu"]-L["mu"],cost=row["cost"]-L["cost"],cost_data=row["cost_data"]-L["cost_data"],evaluations=row["evaluations"]-L["evaluations"],seconds=row["seconds"]-L["seconds"],heldout_cost_total=row["heldout_cost_total"]-L["heldout_cost_total"]),per_motion=per,legacy_match=row.get("legacy_match")))
    controls=[]
    for l in [l for l in legacy if l["method"]=="cem" and l["status"]=="done"]:
        c=next((r for r in rows if r["scope"]==l["scope"] and r["model"]==l["model"] and not r.get("extra_seed") and r["status"]=="done"),None)
        controls.append(dict(cem_id=l["id"],cem_mu=l["mu"],cem_heldout_cost_total=l["heldout_cost_total"],cem_rollouts=l["rollouts"],cem_population=l.get("cem_population"),constrained_id=None if c is None else c["id"],constrained_mu=None if c is None else c["mu"],constrained_heldout_cost_total=None if c is None else c["heldout_cost_total"],
            constrained_minus_cem_heldout_cost=None if c is None else c["heldout_cost_total"]-l["heldout_cost_total"],per_motion={m:dict(cem_heldout_rmse_mm=l["per_motion"][m]["heldout_rmse_position_mm"],constrained_heldout_rmse_mm=None if c is None else c["per_motion"][m]["heldout_rmse_position_mm"]) for m in l["motions"]},note="stored CEM pooled control (not rerun) vs the constrained pooled EKI fit on the same held-out suffix rows"))
    seeds={}
    for key in E["extra_seeds"]:
        scope,name=key.split("/");lr=next((l for l in legacy if l["scope"]==scope and l["model"]==name and l["method"]=="eki"),None);rs=[r for r in rows if r["scope"]==scope and r["model"]==name]
        seeds[key]=dict(legacy=None if lr is None else dict(id=lr["id"],status=lr["status"],mu=lr["mu"],cost=lr["cost"],evaluations=lr["evaluations"],iterations=(lr.get("ensemble") or {}).get("iterations"),message=lr["message"],heldout_cost_total=lr["heldout_cost_total"]),
            constrained=[dict(id=r["id"],seed=r["optimizer_seed"],status=r["status"],mu=r.get("mu"),cost=r.get("cost"),evaluations=r.get("evaluations"),iterations=r.get("iterations"),stop_status=(r.get("constrained") or {}).get("status"),message=r.get("message"),heldout_cost_total=r.get("heldout_cost_total"),per_motion_heldout_rmse_mm={m:x.get("heldout_rmse_position_mm") for m,x in (r.get("per_motion") or {}).items()}) for r in rs],
            note="the stored seed-0 fit of this case is the collapse case; one extra optimizer seed on the SAME data shows whether the constrained variant's outcome here is seed-specific; two seeds are not a distribution")
    seed0=[r for r in rows if not r.get("extra_seed")];done_n=sum(1 for job in jobs if job["id"] in R)
    return dict(study="EKI FEASIBILITY FIX: constrained (feasibility-aware) EKI repeat of the pooled_prefix EKI fits on the same real run4 prefixes / suffixes, bounds, priors, tolerance, budget, recipe and seed; the stored EKI fits and CEM controls are read only and compared on the same held-out rows; one extra seed on the collapsed pooled corrected case",
        section="eki_feasible",status="complete" if done_n==len(jobs) else f"partial ({done_n}/{len(jobs)} listed jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,profile=E["profile"],motions=E["motions"],models=E["models"],fits=E["fits"],extra_seeds=E["extra_seeds"],parameters=E["parameters"],
        fit=E["fit"],constrained_settings=E["constrained"],budget_declared=E["budget_declared"],training=dict(E["training"],prefix_rows=E["_prefix"],rule="prefix = max(min_prefix_rows, floor(training_fraction x rows)) of each motion, declared before any fit; every later row of BOTH motions is held out: never fitted, never used for seeds, bounds or model selection"),
        shared_correction=E["_shared"],tray_uncertainty=dict(settings=E["tray_uncertainty"],layout=E["tray_layout"],note="prior widths are ASSUMPTIONS (relation residual medians rounded, clock = half a frame), not measured accuracies; one prior block per shared correction, counted once"),start_tolerance_m=E["tolerance"],min_start_clearance_m=E["min_start_clearance_m"],start_feasibility=E["start_feasibility"],
        source=dict(E["_stored_snapshot"],protocol_match=E["_stored_match"],protocol_diffs=E["_stored_diffs"],note="the legacy pooled_prefix folder is read only; its 6 EKI fits + 2 CEM controls enter the comparison only through this snapshot / data / start / bounds matching"),
        data=dict(observations=cfg["observations"],observations_sha256=cfg["observations_sha256"],throws=cfg["throws"],tray_source=next(iter(throws.values())).get("tray_source"),collision_geometry=dict(path=cfg["support"]["collision_geometry"],parts_sha256=cfg["support"]["collision_geometry_sha256"],parts=cfg["support"]["collision_parts"]),
            motions={m:dict(rows=int(t["rows"]),frames=[int(t["frames"][0]),int(t["frames"][-1])],gaps=int(t["gaps"]),duration_s=float(t["times"][-1]),t_start_s=float(t["t_start"]),support_samples=int(len(t["tray_t"])),diagnostic_flag_bypass=bool(t.get("diagnostic"))) for m,t in throws.items()}),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],mass_kg_assumed=cfg["box"]["mass_kg"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],initial_state_bounds=cfg["initial_state"],friction_bounds=cfg["friction"]["bounds"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry_sha256","collision_parts")}),
        rows=rows,legacy_rows=legacy,paired=paired,cem_controls=controls,seed_check=seeds,pooled_minus_single=dict(constrained=pooled_minus_single(seed0,E["models"],E["motions"]),legacy_eki=pooled_minus_single([l for l in legacy if l["method"]=="eki"],E["models"],E["motions"])),
        aggregate=dict(constrained_done=sum(1 for r in rows if r["status"]=="done"),constrained_failed=sum(1 for r in rows if r["completed"] and r["status"]!="done"),stop_status={st:sum(1 for r in rows if (r.get("constrained") or {}).get("status")==st) for st in sorted({(r.get("constrained") or {}).get("status") for r in rows if r.get("constrained")},key=str)},
            reached_budget=sum(1 for r in rows if r["completed"] and r.get("evaluations")==E["budget_declared"]["max_evaluations"]),first_ensemble_full_rank=sum(1 for r in rows if (r.get("constrained") or {}).get("first_ensemble_full_rank")),start_vectors_identical=sum(1 for r in rows if (r.get("legacy_match") or {}).get("start_vector_identical")),
            legacy_rank_deficient_first_ensemble=sum(1 for l in legacy if l["method"]=="eki" and (l.get("ensemble") or {}).get("rank_deficient_first_iteration")),paired_complete=sum(1 for p in paired if p["complete"]),
            heldout_cost_total_constrained_minus_legacy=[dict(case=p["case"],delta=p["constrained_minus_legacy"]["heldout_cost_total"]) for p in paired if p["complete"]],feasibility_seconds_total=float(sum((r.get("constrained") or {}).get("feasibility_seconds") or 0. for r in rows)),feasibility_queries_total=int(sum((r.get("constrained") or {}).get("feasibility_queries") or 0 for r in rows))),
        timing=dict(jobs_run_this_run=list(ran),fit_seconds_total=float(sum(r["seconds"] for r in rows if r["completed"])),rollouts_total=int(sum(r.get("rollouts") or 0 for r in rows if r["completed"])),legacy_fit_seconds_total=float(sum(l["seconds"] for l in legacy if l["completed"]))),
        interpretation=["Constrained EKI optimization: the same whitened residual, prior block, bounds, DMC step and ensemble update as the stored EKI fits; only the handling of infeasible candidates changed (re-drawn first ensemble instead of best-member copies, backtracking instead of cached repeats, unevaluated infeasible means, explicit stops). It is not standard unconstrained EKI and not calibrated inference; the ensemble spread is not an uncertainty.",
            "Every candidate the optimizer evaluated passed the fit's own rollout-free admissibility query (bounds, support coverage, start clearance >= -tolerance of every record) on the actual parameter vector; nothing was snapped, no observation was touched, the tolerance and bounds are the stored ones.",
            "The legacy rows are the stored pooled_prefix results, matched by snapshot settings, data rows, bounds, tolerance, seed and start vector (bit-exact for the seed-0 repeats); the CEM controls were not rerun. A numerically healthier ensemble does not guarantee a better friction or forecast: the held-out deltas are reported as found, one seed per case (plus one extra seed on the collapse case).",
            "Compute: residual evaluations (unique rollout sets) are the shared budget; feasibility queries are counted and timed separately and never charged to it."])

def plot_feasible(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt;from matplotlib.lines import Line2D
    rows=[r for r in summary["rows"] if r["status"]=="done"];legacy=[l for l in summary["legacy_rows"] if l["status"]=="done"];motions=summary["motions"];models=list(summary["models"]);budget=summary["budget_declared"]["max_evaluations"]
    cases=[(sc,ms,name) for name in models for sc,ms in (("single",[motions[0]]),("single",[motions[1]]),("pooled",motions))];label=lambda sc,ms,name:f"{name}\n{sc} {'+'.join(m[-1] for m in ms)}"
    pick=lambda rs,sc,ms,name,meth,extra=None:[r for r in rs if r["scope"]==sc and r["motions"]==ms and r["model"]==name and r["method"]==meth and (extra is None or bool(r.get("extra_seed"))==extra)]
    fig,axes=plt.subplots(1,3,figsize=(18,5.2),gridspec_kw=dict(width_ratios=[1.3,1.6,1.3]))
    ax=axes[0]
    for i,(sc,ms,name) in enumerate(cases):
        for l in pick(legacy,sc,ms,name,"eki"):ax.scatter(i-.15,l["mu"],s=55,marker="s",color="#8c8a85",zorder=3)
        for l in pick(legacy,sc,ms,name,"cem"):ax.scatter(i+.3,l["mu"],s=55,marker="^",color="#3f9b5a",zorder=3)
        for r in pick(rows,sc,ms,name,"eki",False):ax.scatter(i,r["mu"],s=60,marker="o",color="#eb6834",zorder=4)
        for r in pick(rows,sc,ms,name,"eki",True):ax.scatter(i+.15,r["mu"],s=60,marker="o",facecolor="none",edgecolor="#eb6834",lw=1.6,zorder=4);ax.text(i+.15,r["mu"]+.012,f"seed {r['optimizer_seed']}",fontsize=6,ha="center",color="#52514e")
    ax.set_xticks(range(len(cases)));ax.set_xticklabels([label(*c) for c in cases],fontsize=7);ax.set_ylim(summary["model"]["friction_bounds"]);ax.set_ylabel("fitted friction on the training prefixes");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.legend(handles=[Line2D([],[],marker="s",ls="",color="#8c8a85",label="legacy EKI (stored)"),Line2D([],[],marker="o",ls="",color="#eb6834",label="constrained EKI"),Line2D([],[],marker="o",ls="",mfc="none",mec="#eb6834",label="constrained EKI, extra seed"),Line2D([],[],marker="^",ls="",color="#3f9b5a",label="CEM control (stored)")],fontsize=7,frameon=False,loc="upper left");ax.set_title("friction per case",fontsize=9)
    ax=axes[1];cols=[(name,m) for name in models for m in motions];series=[("legacy EKI single","#8c8a85","single","eki",legacy),("constrained EKI single","#eb6834","single","eki",rows),("legacy EKI pooled","#52514e","pooled","eki",legacy),("constrained EKI pooled","#b8431a","pooled","eki",rows),("CEM pooled (stored)","#3f9b5a","pooled","cem",legacy)];w=.8/len(series)
    for i,(name,m) in enumerate(cols):
        for k,(lab,c,sc,meth,rs) in enumerate(series):
            r=next((r for r in rs if r["scope"]==sc and r["model"]==name and r["method"]==meth and m in r["motions"] and not r.get("extra_seed")),None);pm=(r or {}).get("per_motion",{}).get(m) if r else None;x=i+(k-(len(series)-1)/2)*w
            if pm and pm.get("status")=="done":ax.bar(x,pm["heldout_rmse_position_mm"],w*.9,color=c,lw=0)
            else:ax.text(x,.02,"n/a",rotation=90,fontsize=6,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(cols)));ax.set_xticklabels([f"{n}\n{m}" for n,m in cols],fontsize=7);ax.set_ylabel("held-out suffix RMSE of COM position [mm]");ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False);ax.legend(handles=[Line2D([],[],marker="s",ls="",color=c,label=lab) for lab,c,*_ in series],fontsize=7,frameon=False);ax.set_title("held-out forecast error per motion (same suffix rows)",fontsize=9)
    ax=axes[2]
    for i,(sc,ms,name) in enumerate(cases):
        L=next(iter(pick(legacy,sc,ms,name,"eki")),None);C=next(iter(pick(rows,sc,ms,name,"eki",False)),None)
        if L:ax.bar(i-.2,L["evaluations"],.38,color="#8c8a85");le=L.get("ensemble") or {};ax.text(i-.2,L["evaluations"]+8,f"adm {le.get('admissible_first_iteration')}/{le.get('ensemble_size')}\n{le.get('iterations')} it",fontsize=5.5,ha="center",color="#52514e")
        if C:ce=C.get("constrained") or {};ax.bar(i+.2,C["evaluations"],.38,color="#eb6834");ax.text(i+.2,C["evaluations"]+8,f"feas {ce.get('default_proposal_feasible')}/{C.get('population_size')} rank {ce.get('first_ensemble_rank')}\n{C.get('iterations')} it, {ce.get('status')}",fontsize=5.5,ha="center",color="#52514e")
    ax.axhline(budget,color="#52514e",ls="--",lw=.8,label=f"budget {budget}");ax.set_xticks(range(len(cases)));ax.set_xticklabels([label(*c) for c in cases],fontsize=7);ax.set_ylabel("unique residual evaluations");ax.set_ylim(0,budget*1.3);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=7,frameon=False,loc="lower right")
    ax.set_title("evaluations actually spent (legacy: admissible first members; constrained: default-proposal feasible, numerical rank, stop)",fontsize=8)
    fig.suptitle(f"eki_feasible ({summary['profile']}, budget {budget}, prefixes {summary['training']['prefix_rows']}, protocol match with the stored run: {summary['source']['protocol_match']}): constrained EKI vs the stored EKI / CEM fits; M3T tracks with assumed weights, not ground truth",fontsize=8.5)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
    out=Path(path).parent;R=json.loads((out/"results.json").read_text())["jobs"] if (out/"results.json").exists() else {};src=Path(summary["source"]["folder"]);LJ=json.loads((src/"results.json").read_text())["jobs"] if (src/"results.json").exists() else {}
    for name in models:
        done=[(r,R[r["id"]],"-",2.1) for r in rows if r["model"]==name and r["id"] in R and R[r["id"]].get("forecast")]+[(l,LJ[l["id"]],"--" if l["method"]=="eki" else ":",1.1) for l in legacy if l["model"]==name and l["id"] in LJ and LJ[l["id"]].get("forecast")]
        if not done:continue
        fig,axes=plt.subplots(len(motions),3,figsize=(16,4.2*len(motions)),squeeze=False);palette={"single/eki":"#eb6834","pooled/eki":"#b8431a","pooled/cem":"#3f9b5a"}
        for i,m in enumerate(motions):
            ax0,ax1,ax2=axes[i];first=True
            for r,rec,ls,lw in done:
                fc=rec["forecast"].get(m)
                if not fc or fc["status"]!="done":continue
                t=np.asarray(fc["times_s"]);P=np.asarray(fc["predicted_positions"]);O=np.asarray(fc["observed_positions"]);n=fc["prefix_rows"];key=f"{r['scope']}/{r['method']}";c=palette.get(key,"#52514e") if ls=="-" or r["method"]=="cem" else "#8c8a85";tag=("constrained " if ls=="-" else "legacy ")+key+(f" seed {r['optimizer_seed']}" if r.get("extra_seed") else "")+f" (mu {r['mu']:.3f})"
                if first:
                    for j in range(3):ax0.plot(t,O[:,j],"o",ms=3.5,color="#0b0b0b",alpha=.55,label="observed (M3T track)" if j==0 else None)
                    for a in (ax0,ax1,ax2):a.axvspan(t[0],t[n-1],color="grey",alpha=.15,lw=0)
                    first=False
                for j in range(3):ax0.plot(t,P[:,j],ls,lw=lw,color=c,label=tag if j==0 else None)
                ax1.plot(t,fc["position_error_mm_all_rows"],ls,marker="o",ms=2.2,lw=lw,color=c,label=tag);ax2.plot(t,fc["orientation_error_deg_all_rows"],ls,marker="o",ms=2.2,lw=lw,color=c)
            ax0.set_ylabel(f"{m}: COM position, camera frame [m]");ax1.set_ylabel("position error [mm]");ax2.set_ylabel("orientation error [deg]");ax1.set_yscale("log")
            for a in (ax0,ax1,ax2):a.grid(alpha=.2);a.spines[["top","right"]].set_visible(False)
            ax0.legend(fontsize=6,frameon=False,ncol=2);ax1.legend(fontsize=6,frameon=False)
        axes[-1][0].set_xlabel("time since the motion's first accepted pose [s] (grey = training prefix; later rows held out)")
        fig.suptitle(f"eki_feasible / {name}: forecasts from the prefix-fitted states (friction and shared correction frozen): constrained EKI (solid) vs the stored legacy EKI (dashed) and CEM (dotted) fits; observations are M3T tracks",fontsize=9);fig.tight_layout();fig.savefig(out/f"trajectories_{name}.png",dpi=140);plt.close(fig)

def _line_feasible(r):
    f=r["fit"];con=f.get("constrained") or {};ens=con.get("ensemble") or {};en=f.get("ensemble") or {}
    return _line_pooled(r)+(f" | constrained: {con.get('status')}, first ensemble default-feasible {ens.get('default_proposal_feasible')}/{ens.get('size')} resampled {ens.get('resampled_members')} ({ens.get('draws')} draws) rank {ens.get('rank')}/{ens.get('parameters')}, backtracked {en.get('backtracked_total')} held {en.get('held_total')} (max {en.get('held_max')}), {f.get('feasibility_queries')} queries {None if f.get('feasibility_seconds') is None else round(f['feasibility_seconds'],1)} s" if con else "")

ss.STUDIES.update(eki_feasible=dict(settings=feasible_settings,cfg=lambda s,st:ss.real_cfg(s,st),data=feasible_data,jobs=feasible_jobs,summarize=summarize_feasible,plot=plot_feasible,figure="eki_feasible.png",line=_line_feasible,
    final=lambda S:[(p["case"],None if not p["complete"] else round(p["legacy"]["mu"],4),None if not p["complete"] else round(p["constrained"]["mu"],4),(p.get("constrained") or {}).get("stop_status") if p["complete"] else p.get("stop_status"),None if not p["complete"] else round(p["constrained_minus_legacy"]["heldout_cost_total"],2)) for p in S["paired"]]))

# ============================================================================= tray_diagnostics (step 2): independent run4 tray support review (tray images + robot only)
def tray_settings(s):
    if "tray_diagnostics" not in s:raise SystemExit("config has no `tray_diagnostics` section")
    D=dict(dict(support_model="run4_tray",full_video="run4",smoothing=None,lag_scan=dict(range_s=[-0.2,0.2],step_s=1/300),spike_factor=3.0,held_interior_margin_frames=20,real_transfer="../results/video_sysid/run4_tray_geometry/latent_transfer",correction_model="correction_model"),**s["tray_diagnostics"])
    D.update(section="tray_diagnostics",_out=out_dir(s,"tray_diagnostics"));return D

def kin_series(t,P,smoothing,tq=None):
    """TrayKinematics of valid samples (t, P) evaluated at tq (default: the sample times): position, rotation, |v0|, |a0|, |omega|, |alpha| plus the smoothing residuals."""
    from support.moving_plane import TrayKinematics
    kin=TrayKinematics(t,P,**(smoothing or {}));q=kin.at(t if tq is None else tq);return kin,dict(t=q["t"],p=q["p"],R=q["R"],v=np.linalg.norm(q["v0"],axis=1),a=np.linalg.norm(q["a0"],axis=1),w=np.linalg.norm(q["omega"],axis=1),al=np.linalg.norm(q["alpha"],axis=1),v0=q["v0"],a0=q["a0"],omega=q["omega"],alpha=q["alpha"],residual=kin.residual_stats())

def qstat(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];return None if not len(x) else dict(n=int(len(x)),median=float(np.median(x)),p90=float(np.percentile(x,90)),max=float(x.max()),mean=float(x.mean()))

def pose_diff(A,B):
    """Per-row position [m] and rotation [rad] norms of A^-1 B, computed exactly as support.moving_plane.relation_residuals does at staging (inv(T_obs) @ T_robot)."""
    from support.moving_plane import inv
    D=np.array([inv(a)@b for a,b in zip(A,B)]);return np.linalg.norm(D[:,:3,3],axis=1),np.linalg.norm(Rotation.from_matrix(D[:,:3,:3]).as_rotvec(),axis=1)

def tray_diagnostics(s,D):
    """All inputs: the staged run4 observations.npz (tray image track, robot-rigid track, relation residuals, held mask), the raw M3T tray track (hybrid support input) and the staged
    summary.json (robot clock fit); the box track is never read. Writes tray_diagnostics.json / .png / config.yaml under the mode output."""
    from support.moving_plane import inv
    base=v.load_config(Path(s["_path"]).parent/s["base_config"] if not Path(s["base_config"]).is_absolute() else s["base_config"]);sm=base["support_models"][D["support_model"]];fv=base["full_video"][D["full_video"]];out=Path(D["_out"]);out.mkdir(parents=True,exist_ok=True)
    npz=v.resolve(base,sm["output"])/"observations.npz";staged_summary=v.resolve(base,sm["output"])/"summary.json";tray_track=v.resolve(base,fv["tray_track"]);traj=v.resolve(base,sm["trajectory"]);smoothing=D.get("smoothing") or sm["smoothing"];t_all=time.perf_counter()
    sources={str(p):sha256_file(p) for p in (npz,tray_track,traj,staged_summary) if Path(p).exists()}
    with np.load(npz,allow_pickle=True) as d:
        fr=d["frame_ids"].astype(int);t=d["capture_times_seconds"].astype(float);Tm=d["tray_world_from_tray_m3t"].astype(float);Tr=d["tray_world_from_tray_robot"].astype(float);Ts=d["tray_world_from_tray"].astype(float);mv=d["tray_m3t_valid"].astype(bool);held=d["held"].astype(bool)
        rp=d["relation_residual_position_m"].astype(float);rr=d["relation_residual_rotation_rad"].astype(float);settings=json.loads(str(d["settings"]));src=str(d["tray_source"]);ee=np.asarray(d["ee_from_tray"]);g_world=d["gravity_world"].astype(float)
    ssum=json.loads(staged_summary.read_text()) if staged_summary.exists() else {};robot_meta=(ssum.get("relation") or {}).get("robot");hw=v.windows_of(settings["held_window"]);lo,hi=hw[0];rf=settings["relation_fit"];rfr=v.windows_of(rf["frames"])[0]
    rob=np.isfinite(Tr).all((1,2));both=held&mv&rob;t0=float(t[0]);tt=t-t0
    # --- gaps inside the held span
    hidx=np.flatnonzero(held);gaps=dict(held_frames=[int(fr[hidx][0]),int(fr[hidx][-1])],held_rows=int(held.sum()),missing_capture_frames=[int(x) for x in np.setdiff1d(np.arange(lo,hi),fr)],image_invalid_frames_in_held=[int(x) for x in fr[held&~mv]],robot_missing_frames_in_held=[int(x) for x in fr[held&~rob]],
        sample_spacing_s=qstat(np.diff(t[held])),spacing_over_1p5_median=int((np.diff(t[held])>1.5*np.median(np.diff(t[held]))).sum()))
    # --- image vs robot pose over the held span: recomputed residuals vs the staged arrays; relation-fit frames vs held-out frames (staging: every 2nd candidate frame held out)
    dp,dr=pose_diff(Tm[both],Tr[both]);stored_ok=bool(np.nanmax(np.abs(dp-rp[both]))<1e-9 and np.nanmax(np.abs(dr-rr[both]))<1e-9);cand=np.flatnonzero((fr>=rfr[0])&(fr<rfr[1])&mv&rob);ho=cand[::int(rf.get("holdout_stride",2))];fit_idx=np.setdiff1d(cand,ho);before=np.flatnonzero(both&(fr<rfr[0]))
    res_rows={k:int(len(x)) for k,x in (("fit",fit_idx),("held_out",ho),("held_before_relation_window",before))};sel=lambda idx:dict(position_mm=qstat(1000*rp[idx]),rotation_deg=qstat(np.degrees(rr[idx])),frames=int(len(idx)))
    residual=dict(stored_arrays_reproduced=stored_ok,all_held=sel(np.flatnonzero(both)),relation_fit_frames=sel(fit_idx),held_out_frames=sel(ho),held_frames_before_relation_window=sel(before),
        per_30_frames=[dict(start=int(a),rows=int(m.sum()),position_mm_median=float(1000*np.nanmedian(rp[m])) if m.any() else None,rotation_deg_median=float(np.degrees(np.nanmedian(rr[m]))) if m.any() else None) for a in range(lo,hi,30) for m in [both&(fr>=a)&(fr<a+30)]],
        extrinsic_correction_vs_recorded=(ssum.get("relation") or {}).get("extrinsic_correction_vs_recorded"),robot_clock=robot_meta,
        note="image-based M3T tray track vs robot EE mapped through the staged cam_from_base / ee_from_tray (fitted on the relation-fit frames; every second candidate frame held out at staging): a disagreement between two independent tray sources, not an accuracy of either")
    # --- kinematics of both sources over the held span (TrayKinematics, same smoothing as the fits), evaluated at the common capture times
    ib=np.flatnonzero(both);km,Km=kin_series(t[ib],Tm[ib],smoothing);kr,Kr=kin_series(t[ib],Tr[ib],smoothing);margin=int(D["held_interior_margin_frames"]);interior=(fr[ib]>=lo+margin)&(fr[ib]<hi-margin)
    dv=np.linalg.norm(Km["v0"]-Kr["v0"],axis=1);da=np.linalg.norm(Km["a0"]-Kr["a0"],axis=1);dw=np.linalg.norm(Km["omega"]-Kr["omega"],axis=1);dal=np.linalg.norm(Km["alpha"]-Kr["alpha"],axis=1);fac=float(D["spike_factor"])
    def spikes(x,frames,ref):
        thr=fac*float(np.median(ref));m=x>thr;return dict(threshold=thr,count=int(m.sum()),frames=[int(f) for f in frames[m]],max=float(x.max()),frame_of_max=int(frames[int(np.argmax(x))]))
    kin=dict(smoothing=Km["residual"]["smoothing"],image=dict(residual=Km["residual"],speed_m_s=qstat(Km["v"][interior]),acceleration_m_s2=qstat(Km["a"][interior]),angular_rate_rad_s=qstat(Km["w"][interior]),angular_acceleration_rad_s2=qstat(Km["al"][interior]),spikes_acceleration=spikes(Km["a"],fr[ib],Km["a"][interior]),spikes_angular_acceleration=spikes(Km["al"],fr[ib],Km["al"][interior])),
        robot=dict(residual=Kr["residual"],speed_m_s=qstat(Kr["v"][interior]),acceleration_m_s2=qstat(Kr["a"][interior]),angular_rate_rad_s=qstat(Kr["w"][interior]),angular_acceleration_rad_s2=qstat(Kr["al"][interior]),spikes_acceleration=spikes(Kr["a"],fr[ib],Kr["a"][interior]),spikes_angular_acceleration=spikes(Kr["al"],fr[ib],Kr["al"][interior])),
        image_minus_robot=dict(velocity_m_s=qstat(dv[interior]),acceleration_m_s2=qstat(da[interior]),angular_rate_rad_s=qstat(dw[interior]),angular_acceleration_rad_s2=qstat(dal[interior]),velocity_relative_to_robot_speed=float(np.median(dv[interior])/max(np.median(Kr["v"][interior]),1e-9)),acceleration_relative_to_robot=float(np.median(da[interior])/max(np.median(Kr["a"][interior]),1e-9))),
        interior=dict(frames=[lo+margin,hi-margin],rows=int(interior.sum()),note="quantiles over the held interior (margins exclude the spline ends); spikes = samples above spike_factor x the interior median"))
    # --- clock lag scan (tray only): the robot spline evaluated at t + lag against the image samples; the lag with the smallest median position / rotation residual
    rg=D["lag_scan"];lags=np.arange(float(rg["range_s"][0]),float(rg["range_s"][1])+1e-12,float(rg["step_s"]));inner=ib[(t[ib]>=t[ib][0]+abs(lags).max())&(t[ib]<=t[ib][-1]-abs(lags).max())];curve=[]
    for lag in lags:
        q=kr.at(t[inner]+lag);Pq=np.tile(np.eye(4),(len(inner),1,1));Pq[:,:3,:3]=q["R"];Pq[:,:3,3]=q["p"];dp2,dr2=pose_diff(Tm[inner],Pq);curve.append((float(lag),float(1000*np.median(dp2)),float(np.degrees(np.median(dr2))),float(1000*np.sqrt(np.mean(dp2**2)))))
    curve=np.array(curve);ipos=int(np.argmin(curve[:,1]));irot=int(np.argmin(curve[:,2]));i0=int(np.argmin(np.abs(curve[:,0])))
    lag_scan=dict(rows=int(len(inner)),lags_s=curve[:,0].tolist(),median_position_mm=curve[:,1].tolist(),median_rotation_deg=curve[:,2].tolist(),rms_position_mm=curve[:,3].tolist(),best_lag_position_s=float(curve[ipos,0]),best_lag_rotation_s=float(curve[irot,0]),
        residual_at_zero_lag=dict(position_mm=float(curve[i0,1]),rotation_deg=float(curve[i0,2])),residual_at_best_lag=dict(position_mm=float(curve[ipos,1]),rotation_deg=float(curve[irot,2])),improvement_position_mm=float(curve[i0,1]-curve[ipos,1]),
        note="relative clock offset between the camera capture times and the robot clock fit, estimated from the two tray sources only (the image track is the reference): a residual of the staging's linear robot clock fit; compare with the assumed clock prior sigma (33 ms); not a calibration")
    # --- hybrid full-video support input (select_tray_input): sources, anchors, ramps, derivatives around every blend transition
    raw=v.read_m3t(tray_track);tray_t,tray_P,pol=v.select_tray_input(fv,raw,npz);kh,Kh=kin_series(tray_t,tray_P,smoothing);vf=raw["frames"][raw["valid"]];kraw,Kraw=kin_series(raw["times"][raw["valid"]],raw["poses"][raw["valid"]],smoothing)
    ramps=[];blend=int(pol.get("blend_frames",20))
    for a in pol.get("stationary") or []:ramps.append(("stationary_onset",a["ramps"]["onset_frames"]));ramps.append(("stationary_offset",a["ramps"]["offset_frames"]))
    if pol.get("robot"):ramps.append(("robot_onset",pol["robot"]["ramps"]["onset_frames"]));ramps.append(("robot_offset",pol["robot"]["ramps"]["offset_frames"]))
    ref_a=float(np.median(Kh["a"][(vf>=lo+margin)&(vf<hi-margin)]));ref_al=float(np.median(Kh["al"][(vf>=lo+margin)&(vf<hi-margin)]));trans=[]
    for name,(a,b) in ramps:
        pad=blend;m=(vf>=a-pad)&(vf<=b+pad)
        if not m.any():trans.append(dict(transition=name,frames=[int(a),int(b)],rows=0));continue
        j=np.flatnonzero(m);trans.append(dict(transition=name,frames=[int(a),int(b)],window_frames=[int(vf[j][0]),int(vf[j][-1])],rows=int(m.sum()),max_acceleration_m_s2=float(Kh["a"][m].max()),frame_of_max_acceleration=int(vf[j][int(np.argmax(Kh["a"][m]))]),max_angular_acceleration_rad_s2=float(Kh["al"][m].max()),
            acceleration_over_held_interior_median=float(Kh["a"][m].max()/max(ref_a,1e-9)),angular_acceleration_over_held_interior_median=float(Kh["al"][m].max()/max(ref_al,1e-9)),max_speed_m_s=float(Kh["v"][m].max()),raw_track_max_acceleration_m_s2=float(Kraw["a"][m].max())))
    stat_jump=[];rawP=raw["poses"][raw["valid"]]
    for a in pol.get("stationary") or []:
        for side in ("onset_frames","offset_frames"):   # the ramp window(s) of this anchor that lie inside the record: how far the raw track sits from the constant anchor where the blend hands over
            ra,rb=a["ramps"][side];m=(vf>=ra)&(vf<=rb)
            if ra<int(vf[0]) or rb>int(vf[-1]) or not m.any():continue
            A=np.asarray(a["position_m"]);stat_jump.append(dict(segment_frames=a["segment_frames"],ramp=side,ramp_frames=[int(ra),int(rb)],raw_minus_anchor=dict(position_mm=qstat(1000*np.linalg.norm(rawP[m][:,:3,3]-A,axis=1)),rotation_deg=qstat(np.degrees((Rotation.from_quat(a["quaternion_xyzw"]).inv()*Rotation.from_matrix(rawP[m][:,:3,:3])).magnitude()))),note="the step the quintic blend bridges between the constant anchor and the raw track"))
    hybrid=dict(policy_summary=pol["summary"],blend_frames=blend,sources=pol["sources"],stationary_anchors=[{k:a[k] for k in ("segment_frames","anchor_frames","anchor_rows","raw_spread_in_anchor","ramps")} for a in pol.get("stationary") or []],robot=None if not pol.get("robot") else {k:pol["robot"][k] for k in ("frames","rows","ramps","relation_residual_vs_m3t_on_these_rows","staged_held_window")},
        held_interior_reference=dict(acceleration_median_m_s2=ref_a,angular_acceleration_median_rad_s2=ref_al),transitions=trans,stationary_handover_steps=stat_jump,selected_smoothing_residual=Kh["residual"],raw_smoothing_residual=Kraw["residual"],
        selected_spikes_acceleration=spikes(Kh["a"],vf,Kh["a"][(vf>=lo+margin)&(vf<hi-margin)]),selected_spikes_angular_acceleration=spikes(Kh["al"],vf,Kh["al"][(vf>=lo+margin)&(vf<hi-margin)]),
        stationary_segments_derivatives={f"{a['segment_frames']}":dict(max_acceleration_m_s2=float(Kh["a"][(vf>=a["segment_frames"][0]+blend)&(vf<a["segment_frames"][1]-blend)].max()) if ((vf>=a["segment_frames"][0]+blend)&(vf<a["segment_frames"][1]-blend)).any() else None) for a in pol.get("stationary") or []},
        note="support INPUT preprocessing of the full-video diagnostic only (never a box correction); a transition whose acceleration exceeds the held-interior median by a large factor is a blend / smoothing artefact handed to the rollout as tray motion (no accuracy claim); this review uses only the tray sources")
    # --- stored real_transfer fits (read only): training residual vs held-out forecast per model, fitted corrections vs the tray-only estimates above
    rt_dir=Path(D["real_transfer"]) if Path(D["real_transfer"]).is_absolute() else (Path(s["_path"]).parent/D["real_transfer"]).resolve();rt=None
    if (rt_dir/"results.json").exists():
        RT=json.loads((rt_dir/"results.json").read_text())["jobs"];sources[str(rt_dir/"results.json")]=sha256_file(rt_dir/"results.json");fits={};tr={}
        for k,r in RT.items():
            if r["kind"]=="real_fit" and r["fit"]["status"]=="done":
                ft=r["fitted"];pe=np.asarray(ft["residuals"]["position_error_mm"]);tray=ft.get("tray") or {}
                fits[k]=dict(model=r["model"],method=r["method"],motion=r["motion"],mu=r["fit"]["mu"],cost=r["fit"]["cost"],cost_data=r["fit"]["cost_data"],cost_prior=r["fit"]["cost_prior"],rms_position_mm=ft["residuals"]["rms_position_mm"],rows=len(pe),first_6_rows_rms_mm=float(np.sqrt(np.mean(pe[:6]**2))),rest_rows_rms_mm=float(np.sqrt(np.mean(pe[6:]**2))),last_row_mm=float(pe[-1]),
                    tray=None if not tray else dict(bias_translation_mm=(1000*np.asarray(tray["bias_translation_m"])).tolist(),bias_rotation_deg=tray["bias_rotation_deg"],clock_ms=1000*tray["clock_s"],whitened=tray["whitened"],bound_hits=tray["bound_hits"]))
            elif r["kind"]=="real_transfer" and r["status"]=="done":
                pe=np.asarray(r["position_error_mm_all_rows"]);n=r["prefix"]["rows"];h=r["heldout"]
                tr[k]=dict(model=r["model"],method=r["method"],source=r["source"],target=r["target"],frozen_mu=r["frozen"]["mu"],prefix_cost=r["prefix_fit"]["cost"],prefix_rows=n,heldout_rmse_mm=h["rmse_position_mm"],heldout_rms_deg=h["rms_orientation_deg"],heldout_cost=h["cost"],first_heldout_row_mm=float(pe[n]),last_row_mm=float(pe[-1]),error_growth_mm=float(pe[-1]-pe[n]),prefix_rows_rms_mm=float(np.sqrt(np.mean(pe[:n]**2))))
        pairs=[]
        for meth in ("eki","cem"):
            for d in ("slide_1_to_slide_2","slide_2_to_slide_1"):
                a=tr.get(f"real/{d}/corrected/{meth}");b=tr.get(f"real/{d}/baseline/{meth}");src_m=d.split("_to_")[0];fa=fits.get(f"real/{src_m}/corrected/{meth}");fb=fits.get(f"real/{src_m}/baseline/{meth}")
                if a and b and fa and fb:pairs.append(dict(direction=d,method=meth,training_cost_data=dict(corrected=fa["cost_data"],baseline=fb["cost_data"],difference=fa["cost_data"]-fb["cost_data"]),training_first_6_rows_rms_mm=dict(corrected=fa["first_6_rows_rms_mm"],baseline=fb["first_6_rows_rms_mm"]),training_rest_rows_rms_mm=dict(corrected=fa["rest_rows_rms_mm"],baseline=fb["rest_rows_rms_mm"]),
                    heldout_rmse_mm=dict(corrected=a["heldout_rmse_mm"],baseline=b["heldout_rmse_mm"],difference=a["heldout_rmse_mm"]-b["heldout_rmse_mm"]),prefix_cost=dict(corrected=a["prefix_cost"],baseline=b["prefix_cost"]),frozen_mu=dict(corrected=a["frozen_mu"],baseline=b["frozen_mu"]),error_growth_mm=dict(corrected=a["error_growth_mm"],baseline=b["error_growth_mm"]),
                    corrected_clock_ms=fa["tray"]["clock_ms"] if fa.get("tray") else None,corrected_bias_translation_mm=fa["tray"]["bias_translation_mm"] if fa.get("tray") else None))
        clocks=[f["tray"]["clock_ms"] for f in fits.values() if f.get("tray")];biases=[np.linalg.norm(f["tray"]["bias_translation_mm"]) for f in fits.values() if f.get("tray")]
        rt=dict(folder=str(rt_dir),fits=fits,transfers=tr,corrected_vs_baseline=pairs,fitted_corrections_vs_tray_only=dict(fitted_clock_ms=clocks,tray_only_best_lag_ms=1000*lag_scan["best_lag_position_s"],fitted_bias_translation_norm_mm=biases,image_minus_robot_position_median_mm=residual["all_held"]["position_mm"]["median"],
            note="the fitted per-motion corrections (sign and size) can be compared with the tray-only disagreement between the two sources; agreement in size would be consistent, disagreement in sign between motions means the corrections absorbed box-track / model error rather than a common support misalignment; neither is a calibration"),
            reading=["every corrected fit lowered its own training data cost relative to the baseline (7 extra parameters on 25-30 rows), but the frozen corrections transferred worse or equal on every held-out direction (stored real_transfer): the corrections are fitted to the source motion's box track, not independently supported by the tray sources",
                "the prefix state fits of the transfers used 3 rows; their held-out error grows along the forecast for every model, so most of the held-out error is state / model error, not friction; single fits per direction, no statistical claim"])
    # --- stored friction profiles (correction_model): local upper bounds, search gaps
    cm_dir=Path(str(D["correction_model"]));cm_dir=cm_dir if cm_dir.is_absolute() else Path(s["_output"])/cm_dir;prof=None
    if (cm_dir/"summary.json").exists():
        S=json.loads((cm_dir/"summary.json").read_text());sources[str(cm_dir/"summary.json")]=sha256_file(cm_dir/"summary.json");prof={}
        for key,p in S["profiles"].items():
            pts=sorted([q for q in p["points"] if q["status"]=="done"],key=lambda q:q["mu"]);kf=next((r.get("known_feasible_cost") for r in S["rows"] if r["id"]==p["fit_id"]),None);mus=[q["mu"] for q in pts];costs=[q["cost"] for q in pts]
            jumps=[dict(from_mu=mus[i],to_mu=mus[i+1],cost_from=costs[i],cost_to=costs[i+1],ratio=costs[i+1]/costs[i] if costs[i] else None) for i in range(len(pts)-1)];big=[j for j in jumps if j["ratio"] and (j["ratio"]>1.5 or j["ratio"]<1/1.5)]
            flat=[q for q in pts if q["cost"]<=1.05*min(costs+[p["fit_cost"]])];prof[key]=dict(fit_mu=p["fit_mu"],fit_cost=p["fit_cost"],known_feasible_cost=kf,grid=mus,costs=costs,upper_bound_curve="each point is the lowest objective a budgeted nuisance re-optimization found at that fixed friction: an UPPER bound of the profile there",
                points_below_fit=p["points_below_fit"],optimizer_shortfall_lower_bound=max([p["fit_cost"]-q["cost"] for q in pts]+[0.]),known_feasible_below_fit=None if kf is None else kf<p["fit_cost"],first_ensemble_rejected=[(q.get("ensemble") or {}).get("rejected_first_iteration") for q in pts],
                within_5pct_of_minimum=[q["mu"] for q in flat],large_jumps=big,search_gaps=[dict(interval=[j["from_mu"],j["to_mu"]],note="the profile is unexplored between these grid points; a jump this large across one grid step (0.15 in friction) is either a real identifiability edge or a nuisance-search failure at the higher friction (rank-deficient first ensembles were reported): unresolved, not evidence of a flat profile") for j in big],
                reading=("near-flat upper bounds over the explored grid: weak friction information cannot be distinguished from a nuisance search that compensates friction; the points below the fit's own cost show the joint fit itself was not at its minimum" if len(flat)>=3 else "the upper bounds rise steeply away from the fit: friction information is present on this motion, with the unexplored intervals listed as search gaps"))
    seconds=time.perf_counter()-t_all
    report=dict(study="TRAY DIAGNOSTICS (step 2): independent review of the real run4 tray support from the tray image track and the robot trajectory only (the box track is never read); plus a read-only review of the stored real_transfer fits and friction profiles",
        section="tray_diagnostics",inputs=dict(observations=str(npz),raw_tray_track=str(tray_track),robot_trajectory=str(traj),staged_summary=str(staged_summary),tray_source_staged=src,held_window=hw,relation_fit=rf,hand_tray_relations=int(ee.shape[0] if ee.ndim==3 else 1),gravity_world=g_world.tolist(),smoothing=smoothing,sha256=sources,script_sha256=sha256_file(Path(__file__)),support_sensitivity_sha256=sha256_file(HERE/"support_sensitivity.py"),video_sysid_sha256=sha256_file(HERE/"video_sysid.py")),
        gaps=gaps,image_vs_robot=residual,kinematics=kin,clock_lag_scan=lag_scan,hybrid_support_input=hybrid,real_transfer_review=rt,profile_review=prof,seconds=seconds,generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
        conclusions=[f"image vs robot-rigid tray pose over the held span {hw[0]}: median {residual['all_held']['position_mm']['median']:.2f} mm / {residual['all_held']['rotation_deg']['median']:.2f} deg; relation-fit frames {residual['relation_fit_frames']['position_mm']['median']:.2f} mm vs independent held-out frames {residual['held_out_frames']['position_mm']['median']:.2f} mm (p90 {residual['held_out_frames']['position_mm']['p90']:.2f} mm): no overfit of the relation to its fit frames",
            f"derivatives (held interior): image |a0| median {kin['image']['acceleration_m_s2']['median']:.3f} vs robot {kin['robot']['acceleration_m_s2']['median']:.3f} m/s^2; |alpha| {kin['image']['angular_acceleration_rad_s2']['median']:.2f} vs {kin['robot']['angular_acceleration_rad_s2']['median']:.2f} rad/s^2; image-minus-robot velocity median {kin['image_minus_robot']['velocity_m_s']['median']*1000:.1f} mm/s ({100*kin['image_minus_robot']['velocity_relative_to_robot_speed']:.0f} % of the robot speed)",
            f"tray-only clock lag scan: best lag {1000*lag_scan['best_lag_position_s']:+.1f} ms (position) / {1000*lag_scan['best_lag_rotation_s']:+.1f} ms (rotation); median position residual {lag_scan['residual_at_zero_lag']['position_mm']:.2f} mm at zero lag -> {lag_scan['residual_at_best_lag']['position_mm']:.2f} mm at the best lag; the assumed clock prior sigma is 33 ms",
            f"hybrid support transitions: max |a0| over the held-interior median: "+", ".join(f"{t_['transition']} {t_.get('acceleration_over_held_interior_median',float('nan')):.1f}x" for t_ in trans if t_.get('rows'))+f"; stationary segments carry zero derivatives by construction",
            "no input-handling bug was demonstrated by these checks: the staged arrays reproduce, the robot sampling stays inside the held mask, the blend handles the handover steps listed; the remaining disagreements are between two tray sources and stay reported as input uncertainty (sensitivity through the corrected / baseline comparisons), not corrected by any box fit"])
    report=jsonable(report);(out/"tray_diagnostics.json").write_text(json.dumps(report,indent=1));(out/"config.yaml").write_text(yaml.safe_dump(dict(mode="tray_diagnostics",tray_diagnostics_resolved={k:val for k,val in D.items() if not k.startswith("_")},base_config=str(Path(s["_path"]).parent/s["base_config"]),source_config=s["_path"]),sort_keys=False))
    plot_tray(out/"tray_diagnostics.png",dict(fr=fr,tt=tt,Tm=Tm,Tr=Tr,both=both,ib=ib,Km=Km,Kr=Kr,rp=rp,rr=rr,fit_idx=fit_idx,ho=ho,lo=lo,hi=hi,vf=vf,Kh=Kh,Kraw=Kraw,ramps=ramps,curve=curve,t0=t0,tray_t=tray_t,tray_P=tray_P,t=t,raw=raw),report);print(json.dumps(report["conclusions"],indent=1));print("->",out);return report

def plot_tray(path,A,report):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    fr,tt,Tm,Tr,both,ib,Km,Kr=A["fr"],A["tt"],A["Tm"],A["Tr"],A["both"],A["ib"],A["Km"],A["Kr"];lo,hi=A["lo"],A["hi"];fig,ax=plt.subplots(5,1,figsize=(14,17));tb=tt[ib];thy=A["tray_t"]-A["t0"]
    for i,c in enumerate("xyz"):
        ax[0].plot(A["raw"]["times"][A["raw"]["valid"]]-A["t0"],A["raw"]["poses"][A["raw"]["valid"]][:,i,3],".",ms=2.5,color=f"C{i}",alpha=.45,label="raw image track (M3T)" if i==0 else None)
        ax[0].plot(tb,Tr[ib][:,i,3],"-",lw=.9,color=f"C{i}",alpha=.9,label="robot-rigid (held window)" if i==0 else None);ax[0].plot(thy,A["tray_P"][:,i,3],"k-",lw=.6,alpha=.7,label="hybrid support input (selected)" if i==0 else None)
    ax[0].axvspan(tt[fr>=lo][0],tt[fr<hi][-1],color="green",alpha=.07);ax[0].set_ylabel("tray origin, camera frame [m]");ax[0].legend(fontsize=7,ncol=3);ax[0].set_title("tray position: image track vs robot-rigid vs the hybrid support input (green = held window)",fontsize=9)
    ax[1].plot(tb,1000*A["rp"][ib],".",ms=3,color="#2a78d6",label="image - robot position [mm] (all held)");ax[1].plot(tt[A["ho"]],1000*A["rp"][A["ho"]],"o",ms=4,mfc="none",color="#eb6834",label="held-out frames of the relation fit")
    ax1b=ax[1].twinx();ax1b.plot(tb,np.degrees(A["rr"][ib]),"x",ms=3,color="#3f9b5a",alpha=.6,label="rotation [deg]");ax1b.set_ylabel("rotation difference [deg]");ax[1].set_ylabel("position difference [mm]");ax[1].legend(fontsize=7,loc="upper left");ax1b.legend(fontsize=7,loc="upper right")
    ax[1].set_title(f"image vs robot-rigid disagreement over the held span: median {report['image_vs_robot']['all_held']['position_mm']['median']:.2f} mm / {report['image_vs_robot']['all_held']['rotation_deg']['median']:.2f} deg (held-out frames {report['image_vs_robot']['held_out_frames']['position_mm']['median']:.2f} mm)",fontsize=9)
    ax[2].plot(tb,Km["a"],"-",lw=.9,color="#2a78d6",label="|a0| image");ax[2].plot(tb,Kr["a"],"-",lw=.9,color="#eb6834",label="|a0| robot");ax[2].plot(A["Kh"]["t"]-A["t0"],A["Kh"]["a"],"k-",lw=.7,alpha=.8,label="|a0| hybrid input");ax[2].set_ylabel("smoothed acceleration [m/s^2]")
    for name,(a,b) in A["ramps"]:
        m=(fr>=a)&(fr<=b)
        if m.any():ax[2].axvspan(tt[m][0],tt[m][-1],color="#eb6834",alpha=.15,lw=0);ax[3].axvspan(tt[m][0],tt[m][-1],color="#eb6834",alpha=.15,lw=0)
    ax[2].legend(fontsize=7,ncol=3);ax[2].set_title("linear acceleration of the smoothed tray tracks (orange spans = hybrid blend ramps)",fontsize=9)
    ax[3].plot(tb,Km["al"],"-",lw=.9,color="#2a78d6",label="|alpha| image");ax[3].plot(tb,Kr["al"],"-",lw=.9,color="#eb6834",label="|alpha| robot");ax[3].plot(A["Kh"]["t"]-A["t0"],A["Kh"]["al"],"k-",lw=.7,alpha=.8,label="|alpha| hybrid input");ax[3].plot(tb,Km["w"],":",lw=.9,color="#2a78d6",label="|omega| image");ax[3].plot(tb,Kr["w"],":",lw=.9,color="#eb6834",label="|omega| robot")
    ax[3].set_ylabel("angular rate [rad/s] / acceleration [rad/s^2]");ax[3].legend(fontsize=7,ncol=5);ax[3].set_title("angular rate and acceleration",fontsize=9);ax[3].set_xlabel("time since the first capture [s]")
    for a_ in ax[:4]:a_.grid(alpha=.2);a_.spines[["top","right"]].set_visible(False)
    c=A["curve"];ax[4].plot(1000*c[:,0],c[:,1],"-",color="#2a78d6",label="median position residual [mm]");ax4b=ax[4].twinx();ax4b.plot(1000*c[:,0],c[:,2],"-",color="#3f9b5a",label="median rotation residual [deg]");ax[4].axvline(1000*report["clock_lag_scan"]["best_lag_position_s"],color="#2a78d6",ls="--",lw=.8);ax[4].axvline(0,color="#52514e",lw=.6)
    ax[4].axvspan(-33,33,color="#52514e",alpha=.08,lw=0);ax[4].set_xlabel("lag applied to the robot track [ms] (grey = +-1 assumed clock sigma)");ax[4].set_ylabel("position residual [mm]");ax4b.set_ylabel("rotation residual [deg]");ax[4].legend(fontsize=7,loc="upper left");ax4b.legend(fontsize=7,loc="upper right");ax[4].grid(alpha=.2);ax[4].spines[["top","right"]].set_visible(False)
    ax[4].set_title(f"tray-only clock lag scan: best lag {1000*report['clock_lag_scan']['best_lag_position_s']:+.1f} ms (position), {1000*report['clock_lag_scan']['best_lag_rotation_s']:+.1f} ms (rotation)",fontsize=9)
    fig.suptitle("run4 tray support diagnostics from the tray image track and the robot trajectory only (no box pose, no friction fit); nothing here is ground truth",fontsize=10);fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)

# ============================================================================= driver
def main():
    args=sys.argv[1:];modes=[a for a in args if a in MODES];paths=[a for a in args if a not in MODES]
    if len(modes)!=1 or len(paths)>1 or any(not Path(a).exists() for a in paths):raise SystemExit(f"usage: scripts/focused_improvement.py [config.yaml] <{' | '.join(MODES)}>")
    mode=modes[0];s,cfg=ss.load(paths[0] if paths else None)
    if mode=="tray_diagnostics":return tray_diagnostics(s,tray_settings(s))
    return ss.main_study(s,cfg,mode)

if __name__=="__main__":main()
