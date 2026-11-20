"""Synthetic sensitivity + uncertainty PILOT for the moving-tray friction estimator (support.kind moving_tray, native SIMPLE, scalar CEM).

Usage: python scripts/support_sensitivity.py [configs/support_sensitivity.yaml] [joint]   (needs SIMPLE, pinocchio, coal and SysID/scripts like `fit`)
  default: the oracle known-state study below (unchanged, output folder untouched by the joint mode)
  joint:   `joint` section: focused pilot of the JOINT latent tray + object-initial-state estimator (video_sysid tray_uncertainty) on the same truth / paired
           error realizations -> child folder output/joint: stages friction_only (the old oracle control, labelled as such), object_state (mu + 12 states, measured
           support fixed) and object_and_tray (mu + 12 states + shared tray correction with zero-centred priors), CEM vs adaptive EKI, clean and combined errors;
           starts from the observations only (first pose, first-two-pose differences, minimal admissible lift), truth used for generation and post-hoc errors only;
           optional latent parametric bootstrap (default disabled). One results.json / summary.json / joint.png / config.yaml / truth.npz.
  confirmation: `confirmation` section: PAIRED comparison of joint CEM (population 128: elites > 26 parameters), joint adaptive EKI (ensemble 48) and an alternating
           block-coordinate EKI (state block 1:13 / shared block [0] + 13:26, 3 cycles) on the SAME full object_and_tray objective, bounds, observed start, priors and
           768 evaluations: 6 combined-error data cases (tilt / reversal x draws 0-2, seed 0) + ONE same-data seed control (reversal draw 0, seed 1) = 21 fits ->
           child folder output/confirmation (config.yaml, truth.npz, results.json, summary.json, comparison.png). Matching joint-pilot fits are reused only after
           snapshot-settings, identity, start and native residual-replay checks; a post-hoc known-feasible point (true mu / state / injected correction in the search
           coordinates) is evaluated outside the budget as a lower bound on the optimizer shortfall. No statistically powered winner claim (6 paired cases).
  latent_start: `latent_start` section (follow-up step 1): the confirmation design (6 paired combined-error cases, joint EKI 48 / CEM 128, 768 evaluations, seed 0)
           with the candidate START judged by the separate `latent_start_penetration_tolerance_m` (video_sysid.start_tolerance; near zero: an estimated latent start on
           the estimated support must be physical) instead of the legacy 8 mm measured-pose allowance; native clearance checks (truth starts, static rest penetration of
           the simulator, truth rollouts, floor / wall probes) are recorded next to the fits; every rejection / failed fit / EKI first-ensemble collapse is reported, the
           tolerance is never inflated. Child folder output/latent_start.
  correction_model: `correction_model` section (step 2): full 13-parameter tray correction (rigid 6 + clock + drift 6) vs rigid 6 + clock (no drift) on the SAME
           combined-error draw of both motions (drift present in the data: the 7-parameter model is intentionally misspecified), EKI primary + CEM control, then small
           friction profiles (fixed mu grid inside the existing bounds, nuisance re-optimized under the same objective): LOCAL UPPER BOUNDS of the profile, not
           confidence intervals. The Gaussian generator vs +-3 sigma bound mismatch is flagged per dataset, never widened on the truth. Child folder output/correction_model.
  latent_bootstrap: `latent_bootstrap` section (step 4): joint latent parametric bootstrap pilot: 6 outer combined-error datasets (new seed stream), adaptive EKI point fit
           per dataset (CEM point control), replicates generated at the FITTED latent box trajectory and FITTED latent support (never the truth) with an error generator
           chosen before any outcome (truncated at the bound sigmas by default), ALL parameters refitted from the replicate's own observations; failures kept, percentile /
           basic intervals unclipped, binomial coverage uncertainty. No EKI-spread posterior claim; a pilot cannot establish calibration. Child folder output/latent_bootstrap.
  real_transfer: `real_transfer` section (step 3, REAL run4 data through video_sysid.load_throws): the two accepted sliding motions on the finite convex tray geometry;
           per motion a joint fit of mu + 12 states + a supported low-dimensional tray correction (rigid bias + clock, ASSUMED prior widths) and a fixed-support baseline
           with the same criterion; then mu + the shared correction are FROZEN and the other motion's 12-state is fitted from its prefix rows only before the remaining
           rows are forecast and scored (both directions). Observations are M3T tracks with assumed weights, not ground truth. Output real_transfer.output.
  All follow-up modes: one resumable runner (atomic per-job results.json, config / source fingerprint, config.yaml snapshot, summary.json, one figure); phase-dependent
  jobs (profiles, replicates, transfers) are listed only once their prerequisite record exists.

Oracle design: the exact world initial state is KNOWN and injected into every friction candidate (never fitted, never corrected for a perturbed
support), the generating model is the estimator's own native model (identity model), one shared true friction, two 1.2 s synthetic tray motions.
Only measurement / support-registration errors are injected (stress assumptions, not calibrated noise). Parts: (1) sensitivity scenarios with
paired noise realizations, (2) same-data optimizer-seed controls, (3) a plug-in parametric-bootstrap coverage pilot with a conditional (observed
tray fixed) and a support-aware (re-perturbed plug-in support) protocol, both evaluated against the known true friction. Not a real-data
joint-state estimator and not a validation of state uncertainty. Reuses video_sysid.predict / sample / residual_factory (the exact fitting
objective) and SysID/scripts optimizers.optimize (CEM); nothing of the simulation path is duplicated.
Outputs (one folder): config.yaml snapshot, truth.npz, results.json (per-job records, atomic incremental writes, resumable under an unchanged
source/config fingerprint), summary.json, sensitivity.png, coverage.png."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"   # before numpy, parent and spawned workers alike
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import video_sysid as v
from support.moving_plane import TrayKinematics,read_collision_parts
TRAY=("translation","rotation","drift","timing")   # tray error components; "box" = box pose noise
MODEL_KEYS=("box","dt","gravity_m_s2","contact_penetration_tolerance_m","latent_start_penetration_tolerance_m","observation_weights","friction")   # numerical model identity (the latent tolerance only where a config carries it)
MODE_SECTIONS=("joint","confirmation","latent_start","correction_model","latent_bootstrap","real_transfer","init_robustness","tray_diagnostics","pooled_prefix","eki_feasible")   # one config section per non-default mode (the last four: scripts/focused_improvement.py)
SECTION_SKIP=("output","workers","reuse")   # provenance / scheduling keys of a mode section, never part of its fingerprint
EXTRA_SOURCES=[]   # further source files hashed into the fingerprint (scripts/focused_improvement.py registers itself here before main_study)

# ----------------------------------------------------------------------------- configuration, fingerprint
def load(path=None):
    path=Path(path).resolve() if path else HERE.parent/"configs/support_sensitivity.yaml";s=yaml.safe_load(path.read_text())
    if "resolved" in s:   # output snapshots carry the exact simulation assumptions, independent of later base-config edits
        z=s["resolved"];cfg=dict(z["model"],support=dict(z["support"]),sysid_scripts=z["sysid_scripts"])
    else:
        base=v.load_config(path.parent/s["base_config"] if not Path(s["base_config"]).is_absolute() else s["base_config"]);sup=base
        for key in s["base_support"].split("."):sup=sup[key]
        cfg={k:base[k] for k in ("box","dt","gravity_m_s2","contact_penetration_tolerance_m","observation_weights")}
        cfg.update(support=dict(sup,collision_geometry=str(v.resolve(base,sup["collision_geometry"]))),friction=dict(s["friction"]),sysid_scripts=str(v.resolve(base,base["sysid_scripts"])))
    e=s["expect"]
    if cfg["dt"]!=e["dt"] or cfg["observation_weights"]!=e["observation_weights"] or cfg["support"]["kind"]!=e["support_kind"]:raise SystemExit(f"base assumptions differ from `expect`: dt {cfg['dt']}, weights {cfg['observation_weights']}, kind {cfg['support']['kind']}")
    g=read_collision_parts(cfg["support"]["collision_geometry"]);want=cfg["support"].get("collision_geometry_sha256")
    if want and want!=g["parts_sha256"]:raise SystemExit("Frozen tray geometry hash no longer matches")
    cfg["support"].update(collision_geometry_sha256=g["parts_sha256"],collision_parts=int(g["part_count"]))
    s["_path"]=str(path);s["_output"]=str((path.parent/s["output"]).resolve());return s,cfg

def fingerprint(s,cfg,mode="default"):
    """Identity of the study: the model / optimizer sources actually used (optimizers.py and optimizer_extensions.py: EKI), the collision geometry hash and every numerical
    setting (not the output path or worker count); the default mode ignores every mode section, the joint mode includes `joint` only, every other mode includes its own
    section (without output / workers / reuse provenance) plus the parts of `joint` it uses (initial_state_bounds, tray_uncertainty, min_start_clearance_m). Snapshot-only
    keys (mode, resolved, *_resolved) are always excluded, so a saved config.yaml replays to the same hash. The real_transfer mode adds its observations hash and throw specs."""
    h=hashlib.sha256()
    for f in (HERE/"video_sysid.py",HERE/"support/moving_plane.py",Path(cfg["sysid_scripts"])/"optimizers.py",Path(cfg["sysid_scripts"])/"optimizer_extensions.py",Path(__file__).resolve(),*EXTRA_SOURCES):h.update(hashlib.sha256(Path(f).read_bytes()).digest())
    skip=("output","workers","base_config","resolved","mode")+MODE_SECTIONS+tuple(f"{m}_resolved" for m in MODE_SECTIONS);settings={k:val for k,val in s.items() if k not in skip and not k.startswith("_")}
    if mode=="joint":settings["joint"]=s["joint"]
    elif mode!="default":settings.update(joint_used={k:s["joint"][k] for k in ("initial_state_bounds","tray_uncertainty","min_start_clearance_m")},**{mode:{k:val for k,val in s[mode].items() if k not in SECTION_SKIP}})
    h.update(json.dumps(dict(settings=settings,model={k:cfg[k] for k in MODEL_KEYS if k in cfg},support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry_sha256")},data=cfg.get("observations_sha256"),throws=cfg.get("throws")),sort_keys=True,default=str).encode())
    return h.hexdigest()

KEYS={"sens":1,"cov":2,"boot":3,"joint":4,"lboot":5}   # named seed-stream slots (SeedSequence takes integers only); lboot = latent_bootstrap outer datasets (never the old coverage stream)
def rng(s,*key):return np.random.default_rng(np.random.SeedSequence([int(s["seed"])]+[KEYS[k] if isinstance(k,str) else int(k) for k in key]))

# ----------------------------------------------------------------------------- synthetic world: analytic support, known state, truth
def support_pose(s,m,t):
    """Analytic world_from_tray at times t: R = Rx(A sin(2 pi t / period)), p_x = sway amplitude sin(2 pi t / sway period)."""
    t=np.atleast_1d(np.asarray(t,float));P=np.tile(np.eye(4),(len(t),1,1));sw=s["sway"]
    P[:,:3,:3]=Rotation.from_rotvec(np.c_[np.deg2rad(m["amplitude_deg"])*np.sin(2*np.pi*t/m["period_s"]),np.zeros((len(t),2))]).as_matrix();P[:,0,3]=sw["amplitude_m"]*np.sin(2*np.pi*t/sw["period_s"]);return P

def record(cfg,name,t,p,q,tray_t,tray_poses):
    """Observation record in the layout video_sysid.predict / residual_factory expect (fresh dict: the per-record kinematics caches are per fit)."""
    sp=cfg["support"];return dict(name=name,index=0,frames=np.arange(len(t)),times=np.asarray(t,float),t_start=0.,positions=np.asarray(p,float),quaternions=np.asarray(q,float),rows=len(t),gaps=0,role="synthetic",diagnostic=True,
        tray_t=np.asarray(tray_t,float),tray_poses=np.asarray(tray_poses,float),gravity_world=np.array([0.,0.,-float(cfg["gravity_m_s2"])]),tray_source="synthetic",collision_geometry=sp["collision_geometry"],collision_geometry_sha256=sp["collision_geometry_sha256"],collision_parts=sp["collision_parts"])

def make_truth(s,cfg,name):
    """Nominal support samples, the known world state (local yaw / xy, z by bisection to clearance_m against the convex parts, relative twist mapped with kin.at(0)) and the clean trajectory at the true friction."""
    from support.moving_plane import load_collision_parts,tray_clearance
    m=s["motions"][name];i=s["initial_state"];tt=np.arange(*s["tray_sample_range"])/s["rate_hz"];P=support_pose(s,m,tt);t=np.arange(s["observed_poses"])/s["rate_hz"]
    k={key:val[0] for key,val in TrayKinematics(tt,P,**(cfg["support"].get("smoothing") or {})).at(0.).items()}
    Q=Rotation.from_euler("z",i["yaw_deg"],degrees=True).as_matrix();dims=cfg["box"]["dimensions_m"];parts=load_collision_parts(cfg["support"]["collision_geometry"]);lo,hi=i["z_bisection_m"];r=np.r_[np.asarray(i["xy_m"],float),0.]
    for _ in range(int(i["bisection_steps"])):
        r[2]=(lo+hi)/2;lo,hi=(r[2],hi) if tray_clearance(parts,r,Q,dims)<i["clearance_m"] else (lo,r[2])
    r[2]=hi;rel=np.asarray(i["relative_velocity_m_s"],float);relw=np.asarray(i["relative_angular_velocity_rad_s"],float)
    state=dict(position=k["p"]+k["R"]@r,quaternion=Rotation.from_matrix(k["R"]@Q).as_quat(),linear_velocity=k["v0"]+np.cross(k["omega"],k["R"]@r)+k["R"]@rel,angular_velocity=k["omega"]+k["R"]@relw)
    rec=record(cfg,name,t,np.zeros((len(t),3)),np.tile([0.,0.,0.,1.],(len(t),1)),tt,P);t0=time.perf_counter();times,qs=v.predict(cfg,rec,s["true_friction"],state);p,R=v.sample(times,qs,t)
    return dict(name=name,t=t,p=p,q=R.as_quat(),tray_t=tt,tray_poses=P,state=state,start_local_m=r.copy(),clearance_m=float(v.initial_clearance(cfg,rec,state)),rollout_seconds=time.perf_counter()-t0)

# ----------------------------------------------------------------------------- error model
def noisy_box(rg,e,p,q):
    """Box poses: positions iid N(0, box_position_m); orientations Exp(N(0, box_rotation_deg)) * R (world-left)."""
    return p+rg.normal(0,e["box_position_m"],np.shape(p)),(Rotation.from_rotvec(rg.normal(0,np.deg2rad(e["box_rotation_deg"]),(len(p),3)))*Rotation.from_quat(q)).as_quat()

def _draw(rg,sigma,size,truncate,redraws):
    """N(0, sigma) draw (size None = scalar, same stream consumption as rg.normal(0, sigma, size)); truncate = k: every component outside +-k sigma is redrawn until inside
    (truncated Gaussian generator; the number of redraws is counted). truncate None leaves the legacy Gaussian stream untouched."""
    x=np.atleast_1d(rg.normal(0,sigma,size)).astype(float)
    if truncate is not None:
        for _ in range(100000):
            bad=np.abs(x)>float(truncate)*sigma
            if not bad.any():break
            x[bad]=rg.normal(0,sigma,int(bad.sum()));redraws[0]+=int(bad.sum())
        else:raise ValueError("truncated draw did not converge")
    return x if size else float(x[0])

def perturb_support(rg,e,parts,tt,duration,latent,truncate=None):
    """Observed tray samples: shift time labels by -delta (equivalent to P_obs(t)=P_latent(t+delta)); retain ALL padded poses.
    latent(times, delta) returns shifted timestamps and unchanged latent poses. Bias = one constant world translation / orientation offset per record (about the
    tray's own origin) plus a linear drift from 0 to the drawn end value over [0, duration] (phase clipped outside the span). Every component is always drawn (paired
    realizations across scenarios) and zeroed when inactive. Never iid framewise tray jitter. truncate (default None = the legacy Gaussian generator of every existing
    dataset): k sigma truncation of every component, chosen BEFORE any outcome (latent_bootstrap.error_generator truncated), so the injected errors always lie inside the
    estimator's +- k sigma bounds; the redraw count is recorded in the draw."""
    n=[0];d=dict(translation_m=_draw(rg,e["tray_translation_m"],3,truncate,n),rotation_rad=_draw(rg,np.deg2rad(e["tray_rotation_deg"]),3,truncate,n),drift_translation_m=_draw(rg,e["tray_drift_translation_m"],3,truncate,n),
        drift_rotation_rad=_draw(rg,np.deg2rad(e["tray_drift_rotation_deg"]),3,truncate,n),clock_s=_draw(rg,e["tray_clock_s"],None,truncate,n))
    on={"translation":("translation_m",),"rotation":("rotation_rad",),"drift":("drift_translation_m","drift_rotation_rad"),"timing":("clock_s",)}
    for comp,keys in on.items():
        if comp not in parts:
            for key in keys:d[key]=np.zeros_like(d[key])
    tk,P=latent(np.asarray(tt,float),float(d["clock_s"]));phase=np.clip(tk/duration,0.,1.)[:,None];Q=np.array(P,float)
    Q[:,:3,3]+=d["translation_m"]+phase*d["drift_translation_m"];Q[:,:3,:3]=np.einsum("nij,njk->nik",Rotation.from_rotvec(d["rotation_rad"]+phase*d["drift_rotation_rad"]).as_matrix(),P[:,:3,:3])
    out={k:(np.round(val,7).tolist() if np.ndim(val) else float(val)) for k,val in d.items()}
    if truncate is not None:out.update(generator=f"truncated gaussian (|component| <= {float(truncate):g} sigma)",redraws=n[0])
    return tk,Q,out

def sampled_latent(tt,P,duration,min_samples=9):
    """Clock uncertainty shifts support TIMESTAMPS rather than dropping/resampling padded samples.
    Positive delta makes the support appear advanced: P_obs(t)=P_latent(t+delta).
    The same padded poses are retained; coverage of the simulation horizon is checked explicitly.
    """
    tt=np.asarray(tt,float);P=np.asarray(P,float)
    def latent(tq,delta):
        if not np.array_equal(tq,tt):raise ValueError("clock perturbation requires the original sampled timestamps")
        tk=tt-float(delta)
        if len(tk)<min_samples or tk[0]>0 or tk[-1]<duration+.002:raise ValueError("Clock shift leaves no padded support over the simulation horizon")
        return tk,P.copy()
    return latent

def dataset(s,cfg,truth,parts,key,truncate=None):
    """One observed record from the truth: box noise (rng key + [0]) and tray registration errors (rng key + [1]) for the active components (truncate: see perturb_support)."""
    e=s["error_model"];duration=float(truth["t"][-1]);m=s["motions"][truth["name"]];p,q=noisy_box(rng(s,*key,0),e,truth["p"],truth["q"])
    if "box" not in parts:p,q=truth["p"],truth["q"]
    tt,P,draw=perturb_support(rng(s,*key,1),e,parts,truth["tray_t"],duration,lambda tq,delta:(tq-delta,support_pose(s,m,tq)),truncate)
    return record(cfg,truth["name"],truth["t"],p,q,tt,P),draw

# ----------------------------------------------------------------------------- fitting (exact video_sysid objective, friction the only free coordinate)
def fit_friction(cfg,fit,rec,state,generating_mu,seed):
    """CEM over friction alone through video_sysid.residual_factory with guesses = [known state] and theta = [mu, 0 (pose), v_known, w_known]: identical objective and rejection
    rules as the real fits (deep initial penetration under a perturbed support -> REJECTED, never corrected). The generating friction is evaluated ONCE afterwards, outside the
    optimizer and its budget, as a feasibility / optimizer-gap diagnostic; it never enters the candidate set or the estimate."""
    from optimizers import optimize
    residual=v.residual_factory(cfg,[rec],[state]);x=np.r_[np.zeros(6),state["linear_velocity"],state["angular_velocity"]];inject=lambda th:np.r_[float(np.asarray(th).ravel()[0]),x]
    lo,hi=[float(b) for b in cfg["friction"]["bounds"]];t0=time.perf_counter()
    r=optimize(lambda th:residual(inject(th)),np.array([float(cfg["friction"]["initial"])]),(np.array([lo]),np.array([hi])),dict(fit,seed=int(seed)));sec=time.perf_counter()-t0
    rejected=bool(np.all(np.asarray(r.fun)==v.REJECTED));mu=float(r.x[0]);rg=residual(inject([generating_mu]));grej=bool(np.all(rg==v.REJECTED));gcost=0.5*float(rg@rg)
    return dict(status="failed" if rejected else "done",mu=None if rejected else mu,cost=float(r.cost),evaluations=int(r.nfev),seconds=sec,message=str(r.message),optimizer_seed=int(seed),
        bound_hit=bool(not rejected and min(mu-lo,hi-mu)<1e-6),generating_mu=float(generating_mu),generating_cost=None if grej else gcost,generating_rejected=grej,
        gap=None if (rejected or grej) else max(0.,float(r.cost-gcost)),diagnostic_calls=1)

def future_error(cfg,rec,mu,state,truth):
    """Predicted poses at mu from the KNOWN state on the record's support versus the clean ground truth (never the noisy observations)."""
    times,qs=v.predict(cfg,rec,mu,state);p,R=v.sample(times,qs,truth["t"]);dr=(R.inv()*Rotation.from_quat(truth["q"])).as_rotvec()
    return dict(rmse_position_mm=float(1000*np.sqrt(np.mean(np.sum((p-truth["p"])**2,1)))),rms_rotation_deg=float(np.degrees(np.sqrt(np.mean(np.sum(dr**2,1))))))

W={}
def _init(s,cfg,truth):
    W.update(s=s,cfg=cfg,truth=truth);sys.path.insert(0,cfg["sysid_scripts"])   # collision parts: load_collision_parts caches them per process on first use

def run_job(job):
    s,cfg=W["s"],W["cfg"];truth=W["truth"][job["motion"]];state=truth["state"];fit=s["fit"];mu0=float(s["true_friction"]);t0=time.perf_counter();out=dict(job)
    if job["kind"]in("sensitivity","seed_control"):
        rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],("sens",job["motion_index"],job["draw"]));f=fit_friction(cfg,fit,rec,state,mu0,job.get("optimizer_seed",fit["seed"]))
        out.update(draw=draw,fit=f,support_samples=int(len(rec["tray_t"])))
        if f["status"]=="done":out.update(future_observed_support=future_error(cfg,rec,f["mu"],state,truth),future_true_support=future_error(cfg,record(cfg,job["motion"],truth["t"],truth["p"],truth["q"],truth["tray_t"],truth["tray_poses"]),f["mu"],state,truth))
    else:   # coverage: outer dataset (combined model) -> point fit -> paired plug-in bootstrap refits
        cv=s["coverage"];rec,draw=dataset(s,cfg,truth,s["scenarios"]["combined"],("cov",job["outer"]));point=fit_friction(cfg,fit,rec,state,mu0,fit["seed"]);out.update(draw=draw,point=point,bootstrap=dict(conditional=[],support_aware=[]))
        if point["status"]=="done":
            out["point_future_observed_support"]=future_error(cfg,rec,point["mu"],state,truth);mu=point["mu"];times,qs=v.predict(cfg,rec,mu,state);pc,Rc=v.sample(times,qs,truth["t"]);qc=Rc.as_quat()
            duration=float(truth["t"][-1]);latent=sampled_latent(rec["tray_t"],rec["tray_poses"],duration);keep=("status","mu","cost","evaluations","seconds","gap","bound_hit","generating_rejected","message")
            for b in range(int(cv["bootstrap_replicates"])):   # latent centre = prediction on the outer OBSERVED support (before any new noise); the same noisy box sample serves both protocols
                pb,qb=noisy_box(rng(s,"cov",job["outer"],"boot",b,0),s["error_model"],pc,qc)
                fc=fit_friction(cfg,fit,record(cfg,job["motion"],truth["t"],pb,qb,rec["tray_t"],rec["tray_poses"]),state,mu,fit["seed"]);out["bootstrap"]["conditional"].append({k:fc[k] for k in keep})
                try:tt2,P2,_=perturb_support(rng(s,"cov",job["outer"],"boot",b,1),s["error_model"],TRAY,rec["tray_t"],duration,latent);fs=fit_friction(cfg,fit,record(cfg,job["motion"],truth["t"],pb,qb,tt2,P2),state,mu,fit["seed"])
                except ValueError as error:fs=dict(status="failed",mu=None,cost=None,evaluations=0,seconds=0.,gap=None,bound_hit=False,generating_rejected=None,message=str(error))
                out["bootstrap"]["support_aware"].append({k:fs[k] for k in keep})
                if (b+1)%4==0 or b+1==int(cv["bootstrap_replicates"]):print(f"  coverage outer{job['outer']:02d}: bootstrap {b+1}/{cv['bootstrap_replicates']}",flush=True)
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def job_list(s):
    cv,sc=s["coverage"],s["seed_control"];motions=list(s["motions"]);jobs=[dict(kind="coverage",id=f"coverage/outer{k:02d}",outer=k,motion=cv["motion"]) for k in range(int(cv["outer_datasets"]))]   # long jobs first
    jobs+=[dict(kind="seed_control",id=f"seed_control/seed{sd}",motion=sc["motion"],motion_index=motions.index(sc["motion"]),scenario="combined",draw=int(sc["draw"]),optimizer_seed=int(sd)) for sd in sc["seeds"]]
    for i,m in enumerate(motions):
        for name in s["scenarios"]:jobs+=[dict(kind="sensitivity",id=f"sensitivity/{m}/{name}/{d:02d}",motion=m,motion_index=i,scenario=name,draw=d) for d in range(int(s["clean_draws"] if name=="clean" else s["draws_per_scenario"]))]
    return jobs

# ----------------------------------------------------------------------------- summary and figures
def intervals(est,point,level):
    """Percentile and basic intervals with the formulas of SysID/scripts/experiments/cem_bootstrap.bootstrap_statistics (not imported: that module pulls in the cube SysID stack); never clipped."""
    est=np.asarray(est,float);a=(1-level)/2;lo,hi=np.quantile(est,[a,1-a])
    return dict(replicates=int(len(est)),mean=float(est.mean()),bootstrap_bias=float(est.mean()-point),standard_error=float(est.std(ddof=1)),percentile=[float(lo),float(hi)],basic=[float(2*point-hi),float(2*point-lo)])

def summarize(s,cfg,results,truth,version):
    from scipy.stats import binomtest
    R=results["jobs"];mu0=float(s["true_friction"]);jobs=job_list(s);st=lambda x:dict(mean=float(np.mean(x)),std=float(np.std(x,ddof=1)) if len(x)>1 else None,min=float(np.min(x)),max=float(np.max(x))) if len(x) else None
    sens={}
    for m in s["motions"]:
        sens[m]={}
        for name in s["scenarios"]:
            req=[j for j in jobs if j["kind"]=="sensitivity" and j["motion"]==m and j["scenario"]==name];recs=[R[j["id"]] for j in req if j["id"] in R];done=[r for r in recs if r["fit"]["status"]=="done"];mus=np.array([r["fit"]["mu"] for r in done])
            sens[m][name]=dict(requested=len(req),completed=len(recs),done=len(done),failed=len(recs)-len(done),mu=mus.tolist(),error=(mus-mu0).tolist(),bias=float(np.mean(mus-mu0)) if len(mus) else None,spread_std=float(np.std(mus,ddof=1)) if len(mus)>1 else None,
                abs_error_max=float(np.abs(mus-mu0).max()) if len(mus) else None,bound_hits=int(sum(r["fit"]["bound_hit"] for r in done)),gap=st([r["fit"]["gap"] for r in done if r["fit"]["gap"] is not None]),generating_rejected=int(sum(r["fit"]["generating_rejected"] for r in recs)),
                future_rmse_mm_observed_support=st([r["future_observed_support"]["rmse_position_mm"] for r in done]),future_rmse_mm_true_support=st([r["future_true_support"]["rmse_position_mm"] for r in done]),
                evaluations=st([r["fit"]["evaluations"] for r in recs]),fit_seconds=st([r["fit"]["seconds"] for r in recs]),messages=sorted({r["fit"]["message"] for r in recs}))
    cv=s["coverage"];B=int(cv["bootstrap_replicates"]);level=float(cv["level"]);outers=[]
    for j in [j for j in jobs if j["kind"]=="coverage"]:
        r=R.get(j["id"]);o=dict(id=j["id"],completed=r is not None,point=None,point_status="missing",protocols={})
        if r:
            o.update(point=r["point"]["mu"],point_status=r["point"]["status"],point_gap=r["point"]["gap"],point_bound_hit=r["point"]["bound_hit"],draw=r["draw"])
            for proto,lst in r["bootstrap"].items():
                est=[b["mu"] for b in lst if b["status"]=="done"];failed=len(lst)-len(est);complete=r["point"]["status"]=="done" and len(lst)==B and failed==0;p=dict(requested=B,returned=len(lst),failed=failed,complete=complete,estimates=est,bound_hits=int(sum(b["bound_hit"] for b in lst if b["status"]=="done")),gap=st([b["gap"] for b in lst if b.get("gap") is not None]))
                if complete:iv=intervals(est,r["point"]["mu"],level);p.update(iv,covers={k:bool(iv[k][0]<=mu0<=iv[k][1]) for k in ("percentile","basic")},width={k:float(iv[k][1]-iv[k][0]) for k in ("percentile","basic")})
                o["protocols"][proto]=p
        outers.append(o)
    cov={};n_req=len(outers)
    for proto in ("conditional","support_aware"):
        ps=[o["protocols"].get(proto) for o in outers];comp=[p for p in ps if p and p["complete"]];cov[proto]={}
        for k in ("percentile","basic"):
            hits=sum(p["covers"][k] for p in comp);ci=lambda h,n:[float(x) for x in binomtest(h,n).proportion_ci(confidence_level=.95)] if n else None
            cov[proto][k]=dict(nominal_level=level,hits=int(hits),requested_outer_datasets=n_req,complete_intervals=len(comp),incomplete_or_missing=n_req-len(comp),coverage_over_requested=hits/n_req if n_req else None,ci95_over_requested=ci(hits,n_req),
                coverage_conditional_on_completion=hits/len(comp) if comp else None,ci95_conditional_on_completion=ci(hits,len(comp)),mean_width=float(np.mean([p["width"][k] for p in comp])) if comp else None)
        cov[proto]["bootstrap_failures"]=int(sum(p["failed"] for p in ps if p));cov[proto]["point_failures"]=int(sum(o["point_status"]!="done" for o in outers if o["completed"]))
    sc=s["seed_control"];seeds=[R[j["id"]] for j in jobs if j["kind"]=="seed_control" and j["id"] in R];smu=[r["fit"]["mu"] for r in seeds if r["fit"]["status"]=="done"]
    seed_control=dict(motion=sc["motion"],dataset="fixed combined dataset = sensitivity/%s/combined/%02d (same noise realization for every seed)"%(sc["motion"],sc["draw"]),seeds=[r["optimizer_seed"] for r in seeds],mu=smu,failed=len(seeds)-len(smu),
        search_spread_std=float(np.std(smu,ddof=1)) if len(smu)>1 else None,search_range=float(np.ptp(smu)) if smu else None,measurement_spread_std_same_scenario=sens[sc["motion"]]["combined"]["spread_std"])
    done=sum(1 for j in jobs if j["id"] in R);fits=sum(r.get("fit",{}).get("evaluations",0)+r.get("point",{}).get("evaluations",0)+sum(b["evaluations"] for lst in r.get("bootstrap",{}).values() for b in lst) for r in R.values())
    return dict(study="synthetic sensitivity + uncertainty PILOT (oracle known state, native identity model)",status="complete" if done==len(jobs) else f"partial ({done}/{len(jobs)} jobs)",jobs_total=len(jobs),jobs_done=done,residual_evaluations_in_budget=int(fits),
        simple_version=version,dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")},
        friction=dict(true=mu0,search=cfg["friction"]),fit=s["fit"],data_seed_root=s["seed"],error_model=s["error_model"],motions=s["motions"],sway=s["sway"],
        truth={m:dict(start_local_m=truth[m]["start_local_m"].tolist(),clearance_m=truth[m]["clearance_m"],state=dict(position=truth[m]["state"]["position"].tolist(),quaternion_xyzw=truth[m]["state"]["quaternion"].tolist(),linear_velocity=truth[m]["state"]["linear_velocity"].tolist(),angular_velocity=truth[m]["state"]["angular_velocity"].tolist()),rollout_seconds=truth[m]["rollout_seconds"]) for m in truth},
        sensitivity=sens,seed_control=seed_control,coverage=dict(motion=cv["motion"],outer_datasets=n_req,bootstrap_replicates=B,nominal_level=level,protocols=cov,outer=outers),
        interpretation=["Oracle setting: the exact world initial state is known and injected; errors isolate measurement / support registration effects, nothing about state uncertainty.",
            "Identity model: data generated by the estimator's own native SIMPLE moving_tray model (butter-box dimensions, ASSUMED mass, fixed convex tray parts); two synthetic motions, one true friction 0.25; no model mismatch is tested.",
            "The error-model magnitudes are stress assumptions inspired by the real box-vs-tray disagreement, not measured standard deviations; biases are tray-only relative registration errors, not a common change of reference frame.",
            "Sensitivity error bars are the spread across injected noise realizations (paired across scenarios), not CEM sampling covariance; failed fits (rejected starts under a perturbed support) are counted, never dropped.",
            f"Coverage is a plug-in parametric bootstrap: {n_req} outer datasets x {B} replicates, nominal {100*level:g}% intervals; this small pilot cannot establish calibration (see binomial CIs). Support-aware resampling is tested, not presumed correct.",
            "The gentle tilt motion carries weak friction information (preflight: 3-5 mm separation between mu 0.1 and 0.4) and serves as a weak-excitation control; nothing was tuned on it.",
            "Remaining limitations: scalar friction only, one box start pose, no state estimation, no real tracker error structure, CEM budget 64 (the generating-friction cost gap reports what the optimizer left on the table)."])

def plot_sensitivity(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    motions=list(s["motions"]);names=list(s["scenarios"]);mu0=s["true_friction"];fig,axes=plt.subplots(1,len(motions),figsize=(5.2*len(motions),4.2),sharey=True,squeeze=False)
    for ax,m in zip(axes[0],motions):
        for i,name in enumerate(names):
            d=summary["sensitivity"][m][name];mus=np.array(d["mu"])
            if len(mus):ax.scatter(i+np.linspace(-.18,.18,len(mus)),mus,s=18,color="#2a78d6",alpha=.75,zorder=3)
            if len(mus)>1:ax.errorbar(i,mus.mean(),yerr=mus.std(ddof=1),fmt="_",color="#0b0b0b",capsize=5,lw=1.5,zorder=4)
            if d["failed"] or d["requested"]!=d["completed"]:ax.text(i,s["friction"]["bounds"][1],f"{d['failed']} failed\n{d['requested']-d['completed']} missing",ha="center",va="top",fontsize=7,color="#eb6834")
        ax.axhline(mu0,color="#52514e",ls="--",lw=1,label=f"true friction {mu0}");ax.set_xticks(range(len(names)));ax.set_xticklabels(names,rotation=35,ha="right",fontsize=8);ax.set_title(f"{m}: A {s['motions'][m]['amplitude_deg']} deg / T {s['motions'][m]['period_s']} s",fontsize=10)
        ax.set_ylim(s["friction"]["bounds"]);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    axes[0][0].set_ylabel("estimated friction (CEM, known state)");axes[0][0].legend(loc="lower left",fontsize=8,frameon=False)
    fig.suptitle("Sensitivity: points = fits per injected-noise realization, bars = mean +- std across realizations (not CEM covariance); stress assumptions, not calibrated noise",fontsize=9);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

def plot_coverage(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    cv=summary["coverage"];mu0=s["true_friction"];col={"conditional":"#2a78d6","support_aware":"#eb6834"};fig,ax=plt.subplots(figsize=(7.5,.55*len(cv["outer"])+2.2));lab=set()
    for y,o in enumerate(cv["outer"]):
        if o["point"] is not None:ax.plot(o["point"],y,"o",color="#0b0b0b",ms=5,zorder=4,label="point estimate" if "pt" not in lab else None);lab.add("pt")
        notes=[]
        for k,(proto,c) in enumerate(col.items()):
            p=o["protocols"].get(proto)
            if p and p["complete"]:
                for j,(iv,ls,lw) in enumerate((("percentile","-",2.2),("basic",":",1.6))):
                    key=f"{proto}/{iv}";ax.plot(p[iv],[y+(.22 if k else -.22)+(0.08 if j else -0.08)]*2,ls=ls,lw=lw,color=c,solid_capstyle="butt",label=f"{proto}: nominal {int(100*cv['nominal_level'])}% {iv}" if key not in lab else None);lab.add(key)
            else:notes.append(f"{proto}: "+("missing" if not o["completed"] else "point failed" if o["point_status"]!="done" else f"{p['failed']} bootstrap failures" if p else "no bootstrap"))
        if notes:ax.text(s["friction"]["bounds"][1],y,"; ".join(notes),fontsize=7,color="#52514e",va="center",ha="right")
    ax.axvline(mu0,color="#52514e",ls="--",lw=1,label=f"true friction {mu0}");ax.set_yticks(range(len(cv["outer"])));ax.set_yticklabels([o["id"].split("/")[-1] for o in cv["outer"]],fontsize=8);all_iv=[p[k] for o in cv["outer"] for p in o["protocols"].values() if p.get("complete") for k in ("percentile","basic")];lo=min([s["friction"]["bounds"][0]]+[x[0] for x in all_iv]);hi=max([s["friction"]["bounds"][1]]+[x[1] for x in all_iv]);ax.set_xlim(lo-.02,hi+.02);ax.set_xlabel("friction (basic intervals are not clipped)")
    ax.invert_yaxis();ax.grid(axis="x",alpha=.25);ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2)
    pr=cv["protocols"];txt="\n".join(f"{p}: "+", ".join(f"{iv} {pr[p][iv]['hits']}/{pr[p][iv]['requested_outer_datasets']} requested ({pr[p][iv]['complete_intervals']} complete)" for iv in ("percentile","basic")) for p in col)
    ax.set_title(f"Coverage pilot ({cv['motion']}, combined errors, {cv['bootstrap_replicates']} plug-in bootstrap replicates): intervals vs the true friction\n{txt}",fontsize=8);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ----------------------------------------------------------------------------- joint mode: latent tray + object initial state (second positional arg `joint`; child folder output/joint)
STAGES=("friction_only","object_state","object_and_tray");JOINT_METHODS=("cem","eki")

def joint_settings(s):
    """Resolved `joint` section: tray sigmas from the error model (sigma: error_model, the combined stress magnitudes in rad / s) or explicit numbers; the drift phase
    convention of the estimator must equal the generator's (perturb_support: phase = clip(t_obs / observed span)), so reference_time_s 0 and drift_duration_s = span are enforced."""
    j=dict(s["joint"]);e=s["error_model"];tu=dict(j["tray_uncertainty"]);sg=tu.get("sigma","error_model");span=(int(s["observed_poses"])-1)/float(s["rate_hz"])
    if sg=="error_model":sg=dict(translation_m=e["tray_translation_m"],rotation_rad=float(np.deg2rad(e["tray_rotation_deg"])),clock_s=e["tray_clock_s"],drift_translation_m=e["tray_drift_translation_m"],drift_rotation_rad=float(np.deg2rad(e["tray_drift_rotation_deg"])))
    tu["sigma"]={k:float(val) for k,val in sg.items()};d=tu.get("drift")
    if d and d.get("enabled",True) and (float(d["reference_time_s"])!=0. or abs(float(d["drift_duration_s"])-span)>1e-9):raise SystemExit(f"joint.tray_uncertainty.drift must use reference_time_s 0 and drift_duration_s {span} (the generator's phase convention)")
    j["tray_uncertainty"]=tu;bad=[x for x in j["stages"] if x not in STAGES]+[m for m in j["methods"] if m not in JOINT_METHODS]+[x for x in j["scenarios"] if x not in s["scenarios"]]
    if bad or j["motion"] not in s["motions"]:raise SystemExit(f"joint: unknown stages / methods / scenarios {bad} or motion {j['motion']}")
    b=dict(enabled=False,replicates=8,level=0.9,start="observed");b.update(j.get("bootstrap") or {});j["bootstrap"]=b
    if b["start"] not in ("observed","warm"):raise SystemExit("joint.bootstrap.start must be observed or warm")
    return j

def objective_cfg(s,cfg,tray=True,drift=True,tolerance=None):
    """Model config of one joint fit: the sensitivity model plus the REAL video_sysid initial_state bounds (copied into joint.initial_state_bounds), with `tray` the shared
    joint.tray_uncertainty correction (its drift block switched off for the rigid + clock model) and, when given, the latent start tolerance (video_sysid.start_tolerance;
    None = the legacy fallback to contact_penetration_tolerance_m, the behaviour of the joint and confirmation modes)."""
    j=joint_settings(s);c=dict(cfg,initial_state=dict(j["initial_state_bounds"]))
    if tray:
        tu=dict(j["tray_uncertainty"])
        if not drift:tu["drift"]=dict(tu.get("drift") or {},enabled=False)
        c["tray_uncertainty"]=tu
    if tolerance is not None:c["latent_start_penetration_tolerance_m"]=float(tolerance)
    return c

def joint_cfg(s,cfg,stage):
    """Model config of one joint stage: object_state = measured support fixed (no correction), object_and_tray = the full tray_uncertainty correction; legacy tolerance."""
    return objective_cfg(s,cfg,tray=stage=="object_and_tray")

def lift_start(cfg,rec,x,guesses,bounds,min_clearance,block=0):
    """Minimal admissible start shift: the state encoded in x (friction, 12 coordinates, optional zero corrections) is checked against the record's support (zero correction =
    the MEASURED support) with video_sysid.initial_clearance; below min_clearance its position is lifted along the smoothed tray's local +z at t_start (rec._kin0, populated by the
    clearance query) to the first clearing height by bisection inside [0, initial_state.position_m]. Only the position of the record's block changes (x[1:4] for the single-record
    fits: block 0, unchanged behaviour; x[1 + 12 block : 4 + 12 block] for record `block` of a pooled theta); observations, later predictions and the velocities are untouched; no
    truth. Raises ValueError (recorded as a failure) when nothing inside the bracket clears or a coordinate leaves the layout bounds (never widened)."""
    x=np.array(x,float);k=1+12*int(block);st=v.unpack(x,guesses)[1][int(block)];c0=float(v.initial_clearance(cfg,rec,st));n=rec["_kin0"]["R"][:,2].copy();lift=0.;c1=c0
    if c0<min_clearance:
        hmax=float(cfg["initial_state"]["position_m"]);clear=lambda h:float(v.initial_clearance(cfg,rec,dict(st,position=st["position"]+h*n)))
        if clear(hmax)<min_clearance:raise ValueError(f"start penetrates the support by {-c0*1000:.2f} mm and a {hmax*1000:.0f} mm lift along the tray normal does not clear it")
        a,b=0.,hmax
        for _ in range(25):m=.5*(a+b);a,b=(m,b) if clear(m)<min_clearance else (a,m)
        lift=b;x[k:k+3]+=lift*n;c1=clear(lift)
    lo,hi=bounds;bad=np.flatnonzero((x<lo)|(x>hi))
    if len(bad):raise ValueError(f"start coordinates {bad.tolist()} ({x[bad].tolist()}) leave the layout bounds; not clipped")
    return x,dict(clearance_before_m=c0,clearance_after_m=c1,lift_m=lift,lift_mm=1000*lift,lift_direction_world=n.tolist(),min_clearance_m=min_clearance,bisection_steps=25 if lift else 0,vector=x.tolist())

SEED_SOURCE="observed first pose + first-two-pose finite differences (video_sysid.layout), friction.initial, zero tray correction; lift along the measured tray normal only"

def seed_start(cfg,rec,min_clearance,feasibility=None):
    """Joint start from the observations only: video_sysid.layout (observed first pose, first-two-pose finite differences, friction.initial, zero tray correction), then lift_start.
    rec: one record (the single-record fits, unchanged) or a list of records (pooled fit: one 12-block per record, ONE shared correction block; every block is lifted against its own
    measured support). feasibility (start_feasibility settings, default None = off = the original procedure): when a lift fails and enabled is true, feasible_start runs the bounded
    feasibility-only search from the same observed seed instead of failing; the search report replaces the lift report in the returned info."""
    recs=list(rec) if isinstance(rec,(list,tuple)) else [rec];initial,bounds,guesses=v.layout(cfg,recs);x=initial.copy();infos=[];failed=[]
    for k,r in enumerate(recs):
        try:x,info=lift_start(cfg,r,x,guesses,bounds,min_clearance,k);infos.append(dict(info,block=k,status="ok"))
        except ValueError as error:failed.append(k);infos.append(dict(block=k,status="lift_failed",error=str(error)))
    if failed:
        if not (feasibility or {}).get("enabled",False):raise ValueError(infos[failed[0]]["error"] if len(recs)==1 else "; ".join(f"record {k} ({recs[k].get('name')}): {infos[k]['error']}" for k in failed))
        x,search=feasible_start(cfg,recs,initial,guesses,bounds,min_clearance,feasibility,failed)
        if search["status"]!="found":raise ValueError(search["message"])
        return x,bounds,guesses,dict(search,lift_attempts=infos,source=SEED_SOURCE+"; the legacy lift failed -> bounded feasibility-only search (start_feasibility)")
    info=infos[0] if len(recs)==1 else dict(vector=x.tolist(),blocks=infos,lift_mm=max(i["lift_mm"] for i in infos),clearance_before_m=min(i["clearance_before_m"] for i in infos),clearance_after_m=min(i["clearance_after_m"] for i in infos),min_clearance_m=min_clearance)
    return x,bounds,guesses,dict(info,source=SEED_SOURCE)

_PART_STATS={}   # collision JSON path -> part_stats (per process)

def deepest_part(cfg,rec,st):
    """Which convex tray part the start is deepest in (fresh coal.DistanceResult per part: the result object accumulates a running minimum otherwise): index, its z extent in the asset
    frame and a floor / wall label (parts whose top lies below `floor_top_m` are floor parts; higher ones are walls or the lip), plus the underside guard of tray_clearance."""
    import coal
    from support.moving_plane import load_collision_parts,world_to_tray_state,box_corners
    if "_kin0" not in rec:v.initial_clearance(cfg,rec,st)
    parts=load_collision_parts(rec["collision_geometry"]);dims=[float(x) for x in cfg["box"]["dimensions_m"]];r,Q,_,_=world_to_tray_state(st["position"],Rotation.from_quat(st["quaternion"]).as_matrix(),st["linear_velocity"],st["angular_velocity"],rec["_kin0"])
    Tf=getattr(coal,"Transform3s",None) or coal.Transform3f;box=coal.Box(*dims);tb=Tf(np.asarray(Q,float),np.asarray(r,float));ti=Tf();dist=[]
    for shape in parts["shapes"]:
        req=coal.DistanceRequest();res=coal.DistanceResult()
        if hasattr(req,"enable_signed_distance"):req.enable_signed_distance=True
        dist.append(float(coal.distance(box,tb,shape,ti,req,res)))
    dist=np.asarray(dist);i=int(np.argmin(dist));key=str(Path(rec["collision_geometry"]).resolve())
    if key not in _PART_STATS:_PART_STATS[key]=json.loads(Path(key).read_text())["part_stats"]
    meta=_PART_STATS[key][i];corners=box_corners(r,Q,dims);floor_top=0.008
    return dict(part=i,distance_m=float(dist[i]),part_z_min_m=float(meta["z_min"]),part_z_max_m=float(meta["z_max"]),kind="floor" if meta["z_max"]<=floor_top else "wall_or_lip",floor_top_rule_m=floor_top,
        underside_guard_m=float(corners[:,2].min()-parts["source_z_min"]),box_local_position_m=np.asarray(r,float).tolist(),box_tilt_deg=float(np.degrees(np.arccos(np.clip(Q[2,2],-1,1)))),corner_z_range_m=[float(corners[:,2].min()),float(corners[:,2].max())])

def feasible_start(cfg,recs,x0,guesses,bounds,min_clearance,fs,blocks):
    """Bounded FEASIBILITY-ONLY search for an admissible start when the legacy minimal lift fails (start_feasibility.enabled; default off, so the original procedure stays replayable).
    Variables: the latent pose (3 position + 3 rotation) of every record block in `blocks` (the ones whose lift failed) and, when a tray-correction layout exists and start_feasibility.tray
    is true, the shared rigid bias (6) + clock (1) [never the drift block]. The velocities (observed finite differences), every observation, the bounds and the tolerance are untouched.
    Objective: squared whitened displacement from the observed seed (position / observation_weights.position_m, rotation / observation_weights.rotation_rad, tray block / its prior sigma):
    the smallest move in the objective's own units. Constraint: the signed clearance of EVERY record's start against the corrected FULL convex tray geometry (video_sysid.initial_clearance:
    minimum over all parts) >= target, with the target tried in the order min_clearance (positive physical margin), 0 (exactly non-penetrating) and -latent tolerance (the simulator's own
    numerical contact band); the achieved level is reported. Search: deterministic directional bisections in the tray frame (+-x, +-y, +z, their diagonals, un-tilt to the yaw-only
    orientation, each alone and with a lift) followed by COBYLA refinements (the min-over-parts constraint is nonsmooth: multistart from the seed and the best directional candidates;
    every candidate is re-verified with a fresh clearance query; coordinates are never clipped, a point outside the bounds is discarded). A failed search means 'no admissible point FOUND
    within the bounds after N constraint evaluations', never 'none exists'. Returns (vector, report)."""
    from scipy.optimize import minimize
    t_all=time.perf_counter();lay=v.tray_correction_layout(cfg);nrec=len(recs);base=1+12*nrec;w=cfg["observation_weights"];tol=v.start_tolerance(cfg);lo,hi=[np.asarray(b,float) for b in bounds];x0=np.array(x0,float)
    use_tray=bool(lay is not None and fs.get("tray",True));idx=[];scale=[];blocks=sorted(int(b) for b in blocks)
    for k in blocks:idx+=list(range(1+12*k,7+12*k));scale+=[float(w["position_m"])]*3+[float(w["rotation_rad"])]*3
    if use_tray:idx+=list(range(base,base+7));scale+=np.asarray(lay["sigma"],float)[:7].tolist()
    idx=np.array(idx,int);scale=np.array(scale,float);seed=x0[idx].copy();lo_u=(lo[idx]-seed)/scale;hi_u=(hi[idx]-seed)/scale;calls=[0,0]
    states0=v.unpack(x0,guesses)[1]
    for r,st in zip(recs,states0):
        if "_kin0" not in r:v.initial_clearance(cfg,r,st)
    def theta_of(u):th=x0.copy();th[idx]=seed+np.asarray(u,float)*scale;return th
    def clearances(th):
        """Signed start clearance of every record (corrected support when the tray block is searched); -inf when the shifted samples no longer cover the horizon."""
        rs=recs
        if use_tray:
            try:rs=[v.corrected_tray_record(cfg,r,th[base:],lay) for r in recs];calls[1]+=1
            except ValueError:return np.full(nrec,-np.inf)
        calls[0]+=nrec;return np.array([float(v.initial_clearance(cfg,r,s)) for r,s in zip(rs,v.unpack(th,guesses)[1])])
    inside=lambda u:bool(np.all(u>=lo_u-1e-12) and np.all(u<=hi_u+1e-12))
    def snap(u):return np.minimum(np.maximum(np.asarray(u,float),lo_u),hi_u)   # only removes <= 1e-12 excursions (checked by inside() first): never a clip of a real violation
    before=clearances(x0);levels=[("target",float(min_clearance)),("physical",0.),("admissible",-tol)]
    # directional rays per failing block: tray-frame translations (unit, in whitened position units) and the un-tilt rotation towards the yaw-only orientation; combinations with a lift
    rays=[]
    for k in blocks:
        R=recs[k]["_kin0"]["R"];pk=np.flatnonzero(idx==1+12*k)[0];rk=pk+3;g=guesses[k];Qt=R.T@Rotation.from_quat(g["quaternion"]).as_matrix();yaw=np.arctan2(Qt[1,0],Qt[0,0])
        flat=(Rotation.from_matrix(R@Rotation.from_euler("z",yaw).as_matrix())*Rotation.from_quat(g["quaternion"]).inv()).as_rotvec()   # world-left rotation vector that lays the box flat on the tray
        T={"+x":R[:,0],"-x":-R[:,0],"+y":R[:,1],"-y":-R[:,1],"+z":R[:,2]};D={}
        for a in ("+x","-x","+y","-y"):D[a]=T[a];D[a+"+z"]=(T[a]+T["+z"])/np.sqrt(2)
        for a,b in (("+x","+y"),("+x","-y"),("-x","+y"),("-x","-y")):D[a+b]=(T[a]+T[b])/np.sqrt(2);D[a+b+"+z"]=(T[a]+T[b]+T["+z"])/np.sqrt(3)
        D["+z"]=T["+z"]
        for name,d in D.items():
            u=np.zeros(len(idx));u[pk:pk+3]=d/float(w["position_m"]);rays.append((f"block{k}:{name}",u))
        if np.linalg.norm(flat)>1e-6:
            uf=np.zeros(len(idx));uf[rk:rk+3]=flat/float(w["rotation_rad"]);rays.append((f"block{k}:untilt",uf))
            for name in ("+z","+x","+x+z","-x+z","+y+z","-y+z"):u=uf.copy();u[pk:pk+3]=D[name]/float(w["position_m"]);rays.append((f"block{k}:untilt{name}",u))
    nsteps=int(fs.get("directional_steps",8));nbis=int(fs.get("bisection_steps",20));report=dict(enabled=True,variables=int(len(idx)),blocks=blocks,tray_block=use_tray,scale=scale.tolist(),indices=idx.tolist(),
        clearance_before_m=before.tolist(),deepest_before=[deepest_part(cfg,recs[k],states0[k]) for k in blocks],levels=[],directional_rays=len(rays),directional_candidates=0,cobyla=[],status="not_found")
    found=None
    for level,target in levels:
        ok=lambda u:bool(inside(u) and np.min(clearances(theta_of(u)))>=target)
        cands=[]
        for name,d in rays:
            n=np.linalg.norm(d)
            if n==0:continue
            d=d/n;pos=d>0;neg=d<0;smax=min(np.min(np.where(pos,(hi_u-0.)/np.where(pos,d,1),np.inf)),np.min(np.where(neg,(lo_u-0.)/np.where(neg,d,-1),np.inf)))   # largest step inside the bounds along the ray from the seed (u = 0)
            if not np.isfinite(smax) or smax<=0:continue
            grid=np.linspace(0,smax,nsteps+1)[1:];hit=None;prev=0.
            for sgrid in grid:
                if ok(sgrid*d):hit=sgrid;break
                prev=sgrid
            if hit is None:continue
            a,b=prev,hit
            for _ in range(nbis):m=.5*(a+b);a,b=(a,m) if ok(m*d) else (m,b)
            cands.append((float(b),name,b*d))
        cands.sort(key=lambda c:c[0]);report["directional_candidates"]+=len(cands);starts=[("seed",np.zeros(len(idx)))]+[(name,u) for _,name,u in cands[:int(fs.get("multistart",3))]]
        best=min(cands,key=lambda c:c[0]) if cands else None;results=[] if best is None else [dict(start=best[1],u=best[2],norm=float(best[0]),method="directional bisection")]
        if fs.get("cobyla",True):
            cons=[dict(type="ineq",fun=lambda u:(np.min(clearances(theta_of(u)))-target)/1e-3)]+[dict(type="ineq",fun=lambda u,i=i:u[i]-lo_u[i]) for i in range(len(idx))]+[dict(type="ineq",fun=lambda u,i=i:hi_u[i]-u[i]) for i in range(len(idx))]
            for name,u0 in starts:
                t0=time.perf_counter();c_before=calls[0]
                try:r=minimize(lambda u:float(u@u),u0,method="COBYLA",constraints=cons,options=dict(rhobeg=float(fs.get("rhobeg",1.)),maxiter=int(fs.get("max_evaluations",300)),tol=1e-4,catol=0.))
                except Exception as error:report["cobyla"].append(dict(level=level,start=name,error=repr(error)));continue
                u=np.asarray(r.x,float);feasible=inside(u) and ok(snap(u))
                if feasible:u=snap(u);results.append(dict(start=name,u=u,norm=float(np.sqrt(u@u)),method="cobyla"))
                report["cobyla"].append(dict(level=level,start=name,nfev=int(r.nfev),constraint_evaluations=calls[0]-c_before,success=bool(r.success),message=str(r.message),feasible=bool(feasible),whitened_norm=float(np.sqrt(u@u)),seconds=time.perf_counter()-t0))
        report["levels"].append(dict(level=level,target_m=target,directional_candidates=len(cands),best_directional=None if best is None else dict(ray=best[1],whitened_norm=best[0]),feasible_results=len(results)))
        if results:
            win=min(results,key=lambda d:d["norm"]);u=win["u"]
            if not ok(u):continue   # re-verification failed (should not happen): keep searching the next level
            found=dict(level=level,target_m=target,winner=win["method"],start=win["start"],u=u);break
    report.update(constraint_evaluations=int(calls[0]),corrected_support_rebuilds=int(calls[1]),seconds=time.perf_counter()-t_all)
    if found is None:
        report.update(message=f"feasible-start search found no admissible point within the layout bounds (levels {[l for l,_ in levels]}, {calls[0]} constraint evaluations, {report['directional_candidates']} directional candidates, {len(report['cobyla'])} COBYLA runs); feasibility is not disproven, the fit is recorded as failed");return x0,report
    x=theta_of(found["u"]);after=clearances(x);states=v.unpack(x,guesses)[1];lo_,hi_=bounds;act=np.flatnonzero(np.minimum(x-lo_,hi_-x)<1e-9);ns=12*nrec
    vel_same=bool(all(np.array_equal(x[7+12*k:13+12*k],x0[7+12*k:13+12*k]) for k in range(nrec)));disp={}
    for k in blocks:
        b=1+12*k;disp[f"block{k}"]=dict(record=recs[k].get("name"),position_mm=float(1000*np.linalg.norm(x[b:b+3]-x0[b:b+3])),position_world_m=(x[b:b+3]-x0[b:b+3]).tolist(),rotation_deg=float(np.degrees(np.linalg.norm(x[b+3:b+6]-x0[b+3:b+6]))),rotation_vector_rad=(x[b+3:b+6]-x0[b+3:b+6]).tolist())
    if use_tray:c=x[base:base+7];disp["tray"]=dict(bias_translation_mm=(1000*c[:3]).tolist(),bias_rotation_deg=np.degrees(c[3:6]).tolist(),clock_ms=float(1000*c[6]),whitened=(c/np.asarray(lay["sigma"],float)[:7]).tolist())
    report.update(status="found",level=found["level"],target_m=found["target_m"],winner=found["winner"],winner_start=found["start"],whitened_displacement_norm=float(np.sqrt(found["u"]@found["u"])),displacement=disp,clearance_after_m=after.tolist(),
        min_clearance_after_m=float(after.min()),physical=bool(after.min()>=0.),admissible=bool(after.min()>=-tol),deepest_after=[deepest_part(cfg,(v.corrected_tray_record(cfg,recs[k],x[base:],lay) if use_tray else recs[k]),states[k]) for k in blocks],
        active_bounds=act.tolist(),velocities_unchanged=vel_same,tolerance_m=tol,min_clearance_m=float(min_clearance),vector=x.tolist(),lift_mm=None,clearance_before_m=before.tolist(),
        message=f"feasible start found at level {found['level']} (clearance {after.min()*1000:+.3f} mm) by {found['winner']} from {found['start']}: whitened displacement {np.sqrt(found['u']@found['u']):.3f}, {calls[0]} constraint evaluations")
    return x,report

def ensemble_feasibility(cfg,recs,x0,guesses,bounds,recipe,seed,tol,fs=None):
    """Clearance-only replay of the adaptive EKI FIRST ensemble (the exact draw of optimizer_extensions.search: unit-box normal(start, initial_std) clipped to [0, 1], global indices
    uniform, member 0 = the start; same seed): how many members are admissible (clearance >= -tolerance on their own corrected support) and physical (>= 0) BEFORE any rollout, hence
    whether the first ensemble-space update is rank-deficient (admissible <= parameters). Optional (fs given): how many rejected members the feasibility projection could make admissible
    (directional bisections only, no COBYLA) and their mean whitened displacement: a reported ALTERNATIVE ('small feasible initial ensemble'), never applied to a fit."""
    lo,hi=[np.asarray(b,float) for b in bounds];x0=np.asarray(x0,float);n=len(x0);count=int(recipe["ensemble_size"]);rng=np.random.default_rng(int(seed));start=np.clip((x0-lo)/(hi-lo),0,1)
    unit=np.clip(rng.normal(start,float(recipe.get("initial_std",.05)),size=(count,n)),0,1)
    for index in recipe.get("global_indices",[0]):unit[:,index]=rng.uniform(0,1,count)
    unit[0]=start;lay=v.tray_correction_layout(cfg);base=1+12*len(recs);clear=[]
    for u in unit:
        th=lo+u*(hi-lo)
        try:rs=[v.corrected_tray_record(cfg,r,th[base:],lay) for r in recs] if lay else recs
        except ValueError:clear.append(-np.inf);continue
        clear.append(min(float(v.initial_clearance(cfg,r,s)) for r,s in zip(rs,v.unpack(th,guesses)[1])))
    clear=np.array(clear);adm=int(np.sum(clear>=-tol));out=dict(ensemble_size=count,parameters=n,seed=int(seed),initial_std=float(recipe.get("initial_std",.05)),admissible_first_ensemble=adm,physical_first_ensemble=int(np.sum(clear>=0.)),rejected_first_ensemble=count-adm,
        rank_deficient_first_update=bool(adm<=n),member_clearance_m=clear.tolist(),member_clearance_quantiles_mm=dict(min=float(1000*clear[np.isfinite(clear)].min()),median=float(1000*np.median(clear[np.isfinite(clear)])),max=float(1000*clear[np.isfinite(clear)].max())) if np.isfinite(clear).any() else None,
        note="clearance queries only (no rollout); rejected members are replaced by the best member inside optimizer_extensions.search, so the first update spans at most the admissible members")
    if fs and fs.get("enabled",False) and count-adm>0:
        t0=time.perf_counter();proj=[];fs2=dict(fs,cobyla=False)
        for j in np.flatnonzero(clear<-tol):
            th=lo+unit[j]*(hi-lo)
            try:_,rep=feasible_start(cfg,recs,th,guesses,bounds,-tol,fs2,list(range(len(recs))))
            except Exception as error:rep=dict(status="error",error=repr(error))
            proj.append(dict(member=int(j),status=rep.get("status"),level=rep.get("level"),whitened_displacement_norm=rep.get("whitened_displacement_norm"),constraint_evaluations=rep.get("constraint_evaluations")))
        done=[p for p in proj if p["status"]=="found"]
        out["projection_alternative"]=dict(rejected_members=len(proj),made_admissible=len(done),not_found=len(proj)-len(done),mean_whitened_displacement=float(np.mean([p["whitened_displacement_norm"] for p in done])) if done else None,
            would_be_admissible=adm+len(done),would_be_rank_deficient=bool(adm+len(done)<=n),seconds=time.perf_counter()-t0,members=proj,note="directional-bisection projection of each rejected member to the -tolerance level (feasibility only): reported as an alternative first ensemble, NOT used by any fit here")
    return out

def feasibility_callback(cfg,recs,guesses,bounds):
    """Cheap boolean admissibility query of one ACTUAL candidate theta for the constrained EKI (optimizers.optimize feasible=): finite and inside the layout bounds, the corrected
    support covers every record's rollout horizon, and the signed start clearance of EVERY record on its own (corrected) support is >= -tolerance: exactly the rejection rules of
    video_sysid.residual_factory that need no rollout (a rollout can still fail, which the residual reports as REJECTED). Never snaps, clips or maps the vector; no observation is
    touched; no truth. Returns (query, counters) with counters = [queries, seconds]; the counters are reported next to, never inside, the residual evaluation budget."""
    lay=v.tray_correction_layout(cfg);lo,hi=[np.asarray(b,float) for b in bounds];tol=v.start_tolerance(cfg);slack=1e-12*np.maximum(1.,np.abs(hi-lo));counters=[0,0.]
    def query(theta):
        t0=time.perf_counter();counters[0]+=1
        try:
            th=np.asarray(theta,float)
            if th.shape!=lo.shape or not (np.isfinite(th).all() and np.all(th>=lo-slack) and np.all(th<=hi+slack)):return False
            rs=recs
            if lay:
                try:rs=[v.corrected_tray_record(cfg,r,v.split_tray_correction(th,guesses,lay),lay) for r in recs]
                except ValueError:return False
            return all(float(v.initial_clearance(cfg,r,st))>=-tol for r,st in zip(rs,v.unpack(th,guesses)[1]))
        finally:counters[1]+=time.perf_counter()-t0
    return query,counters

def warm_start(cfg,rec,mu,state,min_clearance):
    """Bootstrap refit start (joint.bootstrap.start warm): the fitted latent state (the replicate's generating centre, an estimator output, not the synthetic truth) re-expressed as a
    perturbation of the replicate's OWN first observed pose; corrections start at zero against the replicate's observed support; then lift_start. Bounds come from the replicate's layout."""
    initial,bounds,guesses=v.layout(cfg,[rec]);g=guesses[0];x=initial.copy();x[0]=mu;x[1:4]=state["position"]-g["position"]
    x[4:7]=(Rotation.from_quat(state["quaternion"])*Rotation.from_quat(g["quaternion"]).inv()).as_rotvec();x[7:10]=state["linear_velocity"];x[10:13]=state["angular_velocity"]
    x,info=lift_start(cfg,rec,x,guesses,bounds,min_clearance);return x,bounds,guesses,dict(info,source="fitted latent state re-expressed against the replicate's first observed pose, zero corrections")

def alternating_optimize(f,optimize,x0,bounds,opts,settings,state_size,calls):
    """Block-coordinate schedule around optimizers.optimize on the SAME full objective f (every candidate is a full-theta residual call; the prior entries that are constant inside
    a block stay in the vector). One charged evaluation of the start, then `cycles` x `order` sub-fits: state block = indices 1 : 1 + state_size, shared block = [0] + the rest
    (friction + shared tray correction); every other coordinate is held at the incumbent. The remaining budget - 1 new evaluations are split as evenly as possible over the block
    fits; the incumbent enters every sub-problem as its start through the stored residual (no extra rollout: the sub-fit's nfev counts it, the residual counter does not); the
    method's recipe is reused with global_indices mapped into the block ([] for the state block, [0] for the shared block), the subset's own box bounds (normalized inside
    optimizers) and a per-block seed derived from the base seed and the block number. A block result replaces the incumbent only when it is feasible and STRICTLY lowers the full
    objective; ties, rejections and failures keep the incumbent. Returns an OptimizeResult plus the per-block report; total actual residual calls <= budget (checked)."""
    from scipy.optimize import OptimizeResult
    method=opts["optimizer"];budget=int(opts["max_evaluations"]);cycles=int(settings.get("cycles",3));order=list(settings.get("order",("state","shared")));n=len(x0);lo,hi=[np.asarray(b,float) for b in bounds]
    blocks=dict(state=list(range(1,1+state_size)),shared=[0]+list(range(1+state_size,n)))
    if any(b not in blocks for b in order) or cycles<1 or budget<1+2*cycles*len(order):raise ValueError(f"alternating schedule: blocks {order} must be state / shared, cycles >= 1, budget {budget} too small")
    rej=lambda r:bool(np.all(np.asarray(r)==v.REJECTED));x=np.array(x0,float);r_inc=np.asarray(f(x),float);inc=np.inf if rej(r_inc) else .5*float(r_inc@r_inc);start_cost=inc
    nfits=cycles*len(order);share=budget-1;alloc=[share//nfits+(k<share%nfits) for k in range(nfits)];gi=list(opts.get(method,{}).get("global_indices",[0] if method=="eki" else []));report=[]
    for k in range(nfits):
        name=order[k%len(order)];idx=np.array(blocks[name]);z0=x[idx].copy();base=x.copy();r0=r_inc;before=inc;c0=list(calls)
        def g(z,base=base,idx=idx,z0=z0,r0=r0):
            if np.array_equal(z,z0):return r0   # the incumbent: stored residual, no rollout
            th=base.copy();th[idx]=z;return f(th)
        bseed=int(np.random.SeedSequence([int(opts.get("seed",0)),k]).generate_state(1)[0]);sub=dict(opts,seed=bseed,max_evaluations=alloc[k]+1);sub[method]=dict(opts.get(method,{}),global_indices=[int(np.flatnonzero(idx==i)[0]) for i in gi if i in idx])
        t0=time.perf_counter();r=optimize(g,z0,(lo[idx],hi[idx]),sub);sec=time.perf_counter()-t0;fun=np.asarray(r.fun,float);ok=bool(not rej(fun) and np.isfinite(r.cost) and r.cost<before)
        if ok:x=base.copy();x[idx]=r.x;r_inc=fun;inc=float(r.cost)
        report.append(dict(fit=k,cycle=k//len(order),block=name,variables=int(len(idx)),indices=idx.tolist(),global_indices=sub[method]["global_indices"],seed=bseed,new_evaluation_allowance=alloc[k],optimizer_max_evaluations=alloc[k]+1,optimizer_nfev=int(r.nfev),
            residual_calls=calls[0]-c0[0],rejected_calls=calls[1]-c0[1],cost_before=before if np.isfinite(before) else None,best_cost=float(r.cost),accepted=ok,improvement=(before-float(r.cost)) if ok and np.isfinite(before) else None,
            iterations=len(getattr(r,"ensemble_trace",None) or []),message=str(r.message),seconds=sec))
    if calls[0]>budget:raise RuntimeError(f"alternating schedule used {calls[0]} residual calls > budget {budget}")
    res=OptimizeResult(x=x,fun=r_inc,cost=inc if np.isfinite(inc) else .5*float(r_inc@r_inc),success=any(b["accepted"] for b in report),message=f"alternating {cycles} cycles x {order}: {sum(b['accepted'] for b in report)}/{nfits} block fits accepted")
    res.nfev=calls[0];res.population_size=opts.get(method,{}).get("ensemble_size",opts.get(method,{}).get("population_size"))
    return res,dict(cycles=cycles,order=order,budget=budget,start_cost=start_cost if np.isfinite(start_cost) else None,start_rejected=not np.isfinite(start_cost),new_evaluations_split=alloc,incumbent_from_stored_residual=True,blocks=report)

def joint_fit(cfg,rec,x0,bounds,guesses,method,seed,fitopts,schedule="joint",alternating=None,constrained=False):
    """One joint fit: video_sysid.residual_factory (the exact objective; prior block included for object_and_tray) through optimizers.optimize with the method's recipe from joint.fit.
    Counts every residual call and the all-REJECTED ones; the data / prior split comes from the stored best residual (no extra rollout). schedule: joint (default: one optimize over
    all of theta, unchanged) or alternating (alternating_optimize block schedule on the same objective, budget and counters). rec: one record (returns its fitted state dict, unchanged)
    or a list of records (pooled fit: ONE friction, one 12-block per record, ONE shared correction block, the prior appended once; returns the list of fitted states; every residual
    evaluation rolls out every record, recorded as rollouts_per_evaluation). constrained (opt-in, joint EKI only): the constrained EKI variant with feasibility_callback (the
    fit's own bounds / coverage / clearance rules) passed to optimizers.optimize; numeric settings from fitopts.eki.constrained; the query counters and the optimizer's
    constrained report are recorded; the objective, bounds, budget, seed and DMC step are the same. Default False = every existing call unchanged."""
    from optimizers import optimize
    recs=list(rec) if isinstance(rec,(list,tuple)) else [rec]
    if method=="eki" and int(fitopts["eki"]["ensemble_size"])<=len(x0):raise ValueError(f"EKI ensemble_size {fitopts['eki']['ensemble_size']} must exceed {len(x0)} parameters")
    if constrained and (method!="eki" or schedule!="joint"):raise ValueError("the constrained (feasibility-aware) variant exists for the joint EKI schedule only")
    residual=v.residual_factory(cfg,recs,guesses);lay=v.tray_correction_layout(cfg);nc=lay["size"] if lay else 0;calls=[0,0]
    def f(th):r=residual(th);calls[0]+=1;calls[1]+=int(np.all(r==v.REJECTED));return r
    opts={k:val for k,val in fitopts.items() if k not in JOINT_METHODS};opts.update(optimizer=method,seed=int(seed),**{method:dict(fitopts[method])});t0=time.perf_counter()
    query,counters=feasibility_callback(cfg,recs,guesses,bounds) if constrained else (None,None)
    if schedule=="joint":r=optimize(f,np.asarray(x0,float),bounds,opts,feasible=query);extra=None
    elif schedule=="alternating":r,extra=alternating_optimize(f,optimize,np.asarray(x0,float),bounds,opts,alternating or {},12*len(guesses),calls)
    else:raise ValueError(f"unknown fit schedule {schedule!r} (joint or alternating)")
    sec=time.perf_counter()-t0;con=getattr(r,"constrained",None)
    fun=np.asarray(r.fun,float);rej=bool(np.all(fun==v.REJECTED)) or bool(con and con.get("status")=="ensemble_failed");mu,states=v.unpack(r.x,guesses);st=states[0] if len(states)==1 else states;c=v.split_tray_correction(r.x,guesses,lay) if lay else None;data,prior=fun[:len(fun)-nc],fun[len(fun)-nc:];lo,hi=bounds;ns=1+12*len(guesses)
    out=dict(method=method,schedule=schedule,variant="constrained_eki" if constrained else method,status="failed" if rej else "done",optimizer_seed=int(seed),parameters=int(len(r.x)),evaluations=int(r.nfev),residual_calls=calls[0],rejected_calls=calls[1],seconds=sec,message=str(r.message),success=bool(r.success),
        cost=float(r.cost),cost_data=0.5*float(data@data),cost_prior=0.5*float(prior@prior),mu=None if rej else float(mu),bound_hit_mu=bool(not rej and min(mu-lo[0],hi[0]-mu)<1e-6),
        state_bound_hits=int(np.sum(np.minimum(r.x[1:ns]-lo[1:ns],hi[1:ns]-r.x[1:ns])<1e-9)),theta=r.x.tolist(),population_size=getattr(r,"population_size",None),records=len(recs),rollouts_per_evaluation=len(recs),
        tray=v.tray_correction_summary(c,lay) if lay else None,ensemble_trace=getattr(r,"ensemble_trace",None),start_tolerance_m=v.start_tolerance(cfg),
        ensemble=ensemble_diagnostics(getattr(r,"ensemble_trace",None),fitopts[method].get("ensemble_size"),len(x0),str(r.message),con) if method=="eki" and schedule=="joint" else None,
        constrained=con,feasibility_queries=None if counters is None else int(counters[0]),feasibility_seconds=None if counters is None else float(counters[1]))
    if extra is not None:out["alternating"]=extra
    return out,st,c

def ensemble_diagnostics(trace,ensemble,parameters,message,constrained=None):
    """EKI only (optimizer_extensions.search trace): rejected members per iteration. Default path: a rejected member (all-REJECTED residual: inadmissible start or failed rollout)
    is replaced by the best member in the first iteration and by its own previous state later, never re-drawn; when the admissible members of the FIRST ensemble do not exceed the
    parameter count, the ensemble-space update is rank-deficient (the 'invalid-start collapse'). Constrained variant (report given): the first ensemble is fully feasible by
    construction, its NUMERICAL rank (SVD of the scaled deviation matrix) is recorded, and the per-iteration backtracking / held / moved counts, the feasibility query cost and
    the explicit stop status replace the rank-deficiency reading. Reported transparently per fit; no tolerance moves in either path."""
    if not trace:return None
    rej=[int(t["rejected"]) for t in trace];early=str(message).startswith("Projected deterministic")
    if constrained:
        ens=constrained.get("ensemble") or {};rk=ens.get("rank")
        return dict(variant="constrained_eki",ensemble_size=int(ensemble),parameters=int(parameters),iterations=len(trace),default_proposal_feasible=ens.get("default_proposal_feasible"),resampled_members=ens.get("resampled_members"),draws=ens.get("draws"),
            rollout_rejected_redraws=ens.get("rollout_rejected_redraws"),first_ensemble_rank=rk,first_ensemble_full_rank=ens.get("full_rank"),singular_min_first=ens.get("singular_min"),rank_per_iteration=[t.get("rank") for t in trace],rank_min=min(t.get("rank",0) for t in trace),
            rejected_first_iteration=rej[0],rejected_total=int(sum(rej)),rejected_per_iteration=rej,new_evaluations_per_iteration=[t.get("new_evaluations") for t in trace],backtracked_total=int(sum(t.get("backtracked",0) for t in trace)),held_total=int(sum(t.get("held",0) for t in trace)),
            held_max=int(max(t.get("held",0) for t in trace)),moved_min=int(min(t.get("moved",0) for t in trace)),mean_infeasible_iterations=int(sum(not t.get("mean_feasible",True) for t in trace)),median_state_std_first=float(trace[0]["median_state_std"]),median_state_std_last=float(trace[-1]["median_state_std"]),
            feasibility_queries=constrained.get("feasibility_queries"),feasibility_seconds=constrained.get("feasibility_seconds"),stop_status=constrained.get("status"),stopped_by_update_tolerance=early,collapsed=False,
            handling="constrained EKI (optimizer_extensions.constrained_eki): infeasible first-ensemble members re-drawn from the same proposal, infeasible updates backtracked toward the member's previous feasible point, infeasible means not evaluated, explicit stall / failure stops; no best-member padding, no tolerance change")
    adm=int(ensemble)-rej[0]
    return dict(ensemble_size=int(ensemble),parameters=int(parameters),iterations=len(trace),rejected_first_iteration=rej[0],admissible_first_iteration=adm,rank_deficient_first_iteration=bool(adm<=parameters),
        rejected_total=int(sum(rej)),rejected_max=int(max(rej)),rejected_per_iteration=rej,median_state_std_first=float(trace[0]["median_state_std"]),median_state_std_last=float(trace[-1]["median_state_std"]),
        stopped_by_update_tolerance=early,collapsed=bool(adm<=parameters and early),
        handling="rejected members are replaced by the best member (iteration 1) or their previous state (later) inside optimizer_extensions.search; no re-draw, no tolerance change; reported only")

def injected_vector(draw,lay):
    """The injected registration errors of a perturb_support draw in the estimator's parameter order (same convention: observed = latent + errors)."""
    x=np.r_[draw["translation_m"],draw["rotation_rad"],draw["clock_s"]];return np.r_[x,draw["drift_translation_m"],draw["drift_rotation_rad"]] if lay["drift"] else x

def posthoc(cfg,rec_fit,mu,st,truth,mu0,c,lay,draw,tol):
    """Known truth AFTER the fit only: initial-state errors, the trajectory from the fitted state at mu on the FITTED support (corrected latent support for object_and_tray, the
    measured one otherwise) and on the TRUE support versus the clean truth, the fitted correction versus the injected draw, and the signed start clearance on the fitted support."""
    ts=truth["state"];dR=(Rotation.from_quat(st["quaternion"])*Rotation.from_quat(ts["quaternion"]).inv()).as_rotvec();clear=float(v.initial_clearance(cfg,rec_fit,st))
    out=dict(mu_error=float(mu-mu0),initial_state_error=dict(position_mm=float(1000*np.linalg.norm(st["position"]-ts["position"])),rotation_deg=float(np.degrees(np.linalg.norm(dR))),
        linear_velocity_m_s=float(np.linalg.norm(st["linear_velocity"]-ts["linear_velocity"])),angular_velocity_rad_s=float(np.linalg.norm(st["angular_velocity"]-ts["angular_velocity"]))),
        trajectory_fitted_support=future_error(cfg,rec_fit,mu,st,truth),trajectory_true_support=future_error(cfg,record(cfg,truth["name"],truth["t"],truth["p"],truth["q"],truth["tray_t"],truth["tray_poses"]),mu,st,truth),
        start_clearance_fitted_support_m=clear,start_physical=bool(clear>=0.),start_admissible=bool(clear>=-tol),
        fitted_state=dict(position=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity=st["linear_velocity"].tolist(),angular_velocity=st["angular_velocity"].tolist()))
    if c is not None:inj=injected_vector(draw,lay);out["tray_correction_error"]=dict(fitted=c.tolist(),injected=inj.tolist(),fitted_minus_injected=(c-inj).tolist(),whitened=((c-inj)/lay["sigma"]).tolist(),rms_whitened=float(np.sqrt(np.mean(((c-inj)/lay["sigma"])**2))),names=lay["names"])
    return out

def latent_bootstrap(s,cfg,j,job,rec_fit,mu,st,lay,keys):
    """Latent parametric bootstrap centred on the JOINT fit: the fitted latent support (corrected record) and the latent box prediction from the fitted state at mu are the centre; box noise
    and the combined tray registration errors are injected exactly as in dataset() (perturb_support on the latent sample times, phase from the new observed labels), and EVERY parameter
    (mu, 12 states, the corrections) is refitted with the same method / budget / seed from joint.bootstrap.start. Every failure is kept; an interval is reported only when all replicates finished."""
    b=j["bootstrap"];B=int(b["replicates"]);e=s["error_model"];duration=float(rec_fit["times"][-1]);times,qs=v.predict(cfg,rec_fit,mu,st);pc,Rc=v.sample(times,qs,rec_fit["times"]);qc=Rc.as_quat()
    latent=sampled_latent(rec_fit["tray_t"],rec_fit["tray_poses"],duration);reps=[];keep=("status","mu","cost","cost_data","cost_prior","evaluations","rejected_calls","seconds","message","bound_hit_mu","state_bound_hits","tray")
    for k in range(B):
        pb,qb=noisy_box(rng(s,*keys,"boot",k,0),e,pc,qc);rep=dict(replicate=k)
        try:
            tt2,P2,inj=perturb_support(rng(s,*keys,"boot",k,1),e,TRAY,rec_fit["tray_t"],duration,latent);r2=record(cfg,rec_fit["name"],rec_fit["times"],pb,qb,tt2,P2);rep["injected"]=inj
            x0,bounds,g2,start=(warm_start(cfg,r2,mu,st,j["min_start_clearance_m"]) if b["start"]=="warm" else seed_start(cfg,r2,j["min_start_clearance_m"]));rep["start"]=start
        except ValueError as error:rep.update(status="failed",mu=None,message=str(error));reps.append(rep);continue
        f,st2,c2=joint_fit(cfg,r2,x0,bounds,g2,job["method"],j["fit"]["seed"],j["fit"]);rep.update({key:f[key] for key in keep})
        if f["status"]=="done":iv=injected_vector(inj,lay);rep["correction_minus_injected"]=(c2-iv).tolist();rep["correction_minus_injected_whitened"]=((c2-iv)/lay["sigma"]).tolist()
        reps.append(rep);print(f"  {job['id']}: bootstrap {k+1}/{B} {f['status']} mu {f['mu']}",flush=True)
    est=[r["mu"] for r in reps if r.get("status")=="done"];complete=len(est)==B;mu0=float(s["true_friction"]);level=float(b["level"])
    out=dict(protocol="latent parametric bootstrap: centre = the joint fit's latent support and latent box prediction; box + combined tray errors re-injected (same generator, same phase convention); all parameters refitted",
        start=b["start"],requested=B,returned=len(reps),failed=B-len(est),complete=complete,level=level,estimates=est,replicates=reps,interval=None)
    if complete:iv=intervals(est,mu,level);out.update(interval=iv,covers_true={k:bool(iv[k][0]<=mu0<=iv[k][1]) for k in ("percentile","basic")},width={k:float(iv[k][1]-iv[k][0]) for k in ("percentile","basic")})
    else:out["note"]=f"{B-len(est)} of {B} replicates failed: no interval reported (never labelled valid)"
    return out

def run_joint_job(job):
    s,cfg=W["s"],W["cfg"];j=joint_settings(s);truth=W["truth"][job["motion"]];mu0=float(s["true_friction"]);tol=v.start_tolerance(cfg);t0=time.perf_counter();out=dict(job)
    rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],("sens",job["motion_index"],int(j["draw"])));out.update(draw=draw,support_samples=int(len(rec["tray_t"])),dataset=f"sensitivity/{job['motion']}/{job['scenario']}/{int(j['draw']):02d} (paired realization of the default mode)")
    if job["stage"]=="friction_only":   # the OLD oracle control: exact known state injected (never fitted), measured support fixed, scalar CEM from `fit`; a diagnostic, not an estimator
        f=fit_friction(cfg,s["fit"],rec,truth["state"],mu0,s["fit"]["seed"]);out.update(label="ORACLE CONTROL: exact known initial state injected, measured support fixed, scalar CEM (not an estimator)",fit=dict(f,method="cem_scalar",parameters=1,oracle_known_state=True,cost_data=f["cost"],cost_prior=0.,rejected_calls=None))
        if f["status"]=="done":out["posthoc"]=dict(mu_error=f["mu"]-mu0,trajectory_fitted_support=future_error(cfg,rec,f["mu"],truth["state"],truth),trajectory_true_support=future_error(cfg,record(cfg,job["motion"],truth["t"],truth["p"],truth["q"],truth["tray_t"],truth["tray_poses"]),f["mu"],truth["state"],truth),start_clearance_fitted_support_m=float(v.initial_clearance(cfg,rec,truth["state"])))
    else:
        c=joint_cfg(s,cfg,job["stage"]);lay=v.tray_correction_layout(c)
        try:x0,bounds,guesses,start=seed_start(c,rec,j["min_start_clearance_m"]);out["start"]=dict(start,status="ok")
        except ValueError as error:out.update(start=dict(status="failed",error=str(error)),fit=dict(status="failed",method=job["method"],mu=None,cost=None,cost_data=None,cost_prior=None,evaluations=0,rejected_calls=0,seconds=0.,message=f"no feasible start: {error}"))
        if "fit" not in out:
            try:f,st,cvec=joint_fit(c,rec,x0,bounds,guesses,job["method"],j["fit"]["seed"],j["fit"]);out["fit"]=f
            except Exception as error:out["fit"]=f=dict(status="failed",method=job["method"],mu=None,cost=None,cost_data=None,cost_prior=None,evaluations=0,rejected_calls=None,seconds=0.,message=f"fit raised {error!r}")   # recorded, the other jobs continue
            if f["status"]=="done":
                rec_fit=v.corrected_tray_record(c,rec,cvec,lay) if lay else rec;out["posthoc"]=posthoc(c,rec_fit,f["mu"],st,truth,mu0,cvec,lay,draw,tol)
                if lay and j["bootstrap"]["enabled"]:out["bootstrap"]=latent_bootstrap(s,c,j,job,rec_fit,f["mu"],st,lay,("joint",job["motion_index"],list(s["scenarios"]).index(job["scenario"]),JOINT_METHODS.index(job["method"])))
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def joint_job_list(s):
    """scenarios x (friction_only control + stages x methods); the longest fits first."""
    j=joint_settings(s);m=j["motion"];mi=list(s["motions"]).index(m);jobs=[]
    for sc in j["scenarios"]:
        for stage in j["stages"]:
            if stage=="friction_only":jobs.append(dict(kind="joint",id=f"joint/{sc}/friction_only/cem_scalar",motion=m,motion_index=mi,scenario=sc,stage=stage,method="cem"))
            else:jobs+=[dict(kind="joint",id=f"joint/{sc}/{stage}/{meth}",motion=m,motion_index=mi,scenario=sc,stage=stage,method=meth) for meth in j["methods"]]
    return sorted(jobs,key=lambda x:-STAGES.index(x["stage"]))

def summarize_joint(s,cfg,results,truth,version):
    j=joint_settings(s);R=results["jobs"];jobs=joint_job_list(s);mu0=float(s["true_friction"]);rows=[];tr=truth[j["motion"]]
    for job in jobs:
        r=R.get(job["id"]);row=dict(job,completed=r is not None)
        if r:
            f=r["fit"];ph=r.get("posthoc") or {};ise=ph.get("initial_state_error") or {};tce=ph.get("tray_correction_error") or {};bs=r.get("bootstrap")
            row.update(status=f["status"],label=r.get("label"),mu=f["mu"],mu_error=ph.get("mu_error"),cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),parameters=f.get("parameters"),evaluations=f["evaluations"],rejected_calls=f.get("rejected_calls"),
                seconds=f["seconds"],message=f["message"],bound_hit_mu=f.get("bound_hit_mu",f.get("bound_hit")),state_bound_hits=f.get("state_bound_hits"),start=r.get("start"),start_lift_mm=(r.get("start") or {}).get("lift_mm"),
                start_position_error_mm=ise.get("position_mm"),start_rotation_error_deg=ise.get("rotation_deg"),start_linear_velocity_error_m_s=ise.get("linear_velocity_m_s"),start_angular_velocity_error_rad_s=ise.get("angular_velocity_rad_s"),
                trajectory_rmse_mm_fitted_support=(ph.get("trajectory_fitted_support") or {}).get("rmse_position_mm"),trajectory_rmse_mm_true_support=(ph.get("trajectory_true_support") or {}).get("rmse_position_mm"),
                start_clearance_fitted_support_m=ph.get("start_clearance_fitted_support_m"),start_physical=ph.get("start_physical"),start_admissible=ph.get("start_admissible"),
                tray_estimate=(f.get("tray") or {}),tray_error_whitened_rms=tce.get("rms_whitened"),tray_fitted_minus_injected=tce.get("fitted_minus_injected"),injected=r["draw"],
                bootstrap=None if not bs else {k:bs[k] for k in ("start","requested","returned","failed","complete","interval","covers_true","width","note") if k in bs})
        else:row.update(status="missing")
        rows.append(row)
    done=sum(1 for job in jobs if job["id"] in R);table={sc:{st:{m:next((dict(mu=r.get("mu"),mu_error=r.get("mu_error"),status=r["status"],cost_data=r.get("cost_data"),cost_prior=r.get("cost_prior"),start_position_error_mm=r.get("start_position_error_mm"),
        trajectory_rmse_mm_true_support=r.get("trajectory_rmse_mm_true_support"),evaluations=r.get("evaluations"),rejected_calls=r.get("rejected_calls"),seconds=r.get("seconds"),start_lift_mm=r.get("start_lift_mm"),start_physical=r.get("start_physical")) for r in rows if r["scenario"]==sc and r["stage"]==st and r["method"]==m),None)
        for m in (("cem",) if st=="friction_only" else j["methods"])} for st in j["stages"]} for sc in j["scenarios"]}
    return dict(study="JOINT latent tray + object-initial-state PILOT (synthetic, native identity model): point fits only unless bootstrap enabled",status="complete" if done==len(jobs) else f"partial ({done}/{len(jobs)} jobs)",jobs_total=len(jobs),jobs_done=done,
        simple_version=version,motion=j["motion"],scenarios=j["scenarios"],draw=int(j["draw"]),dataset_note="each scenario = the paired realization sensitivity/<motion>/<scenario>/<draw> of the default mode (same seeds, same generator)",
        stages=dict(friction_only="ORACLE CONTROL: exact known initial state injected, measured support fixed, scalar CEM (the old diagnostic; not an estimator)",object_state="mu + 12 initial-state coordinates; measured support fixed (treated as exact)",
            object_and_tray=f"mu + 12 initial-state coordinates + {v.tray_correction_layout(joint_cfg(s,cfg,'object_and_tray'))['size']} shared tray correction parameters (zero-centred priors whitened by sigma, bounds +- {j['tray_uncertainty'].get('bound_sigmas',3)} sigma)"),
        methods=j["methods"],fit=j["fit"],initial_state_bounds=j["initial_state_bounds"],tray_uncertainty=j["tray_uncertainty"],min_start_clearance_m=j["min_start_clearance_m"],bootstrap=j["bootstrap"],friction=dict(true=mu0,search=cfg["friction"]),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")}),error_model=s["error_model"],
        truth=dict(start_local_m=tr["start_local_m"].tolist(),clearance_m=tr["clearance_m"],state=dict(position=tr["state"]["position"].tolist(),quaternion_xyzw=tr["state"]["quaternion"].tolist(),linear_velocity=tr["state"]["linear_velocity"].tolist(),angular_velocity=tr["state"]["angular_velocity"].tolist())),
        table=table,rows=rows,
        interpretation=["Starts use the observations only (first observed pose, first-two-pose finite differences, friction.initial, zero correction) plus a minimal lift along the measured tray normal when the observed start penetrates; no truth, no ballistic fit.",
            "Truth enters generation and the post-hoc error columns only; the friction_only rows are the old oracle control (known state) and are not estimates of anything.",
            "object_state treats the measured support as exact; object_and_tray estimates a shared rigid bias + clock (+ drift) of the tray track with zero-centred priors whitened by the error-model sigmas (stress magnitudes, not calibrated covariances).",
            "One realization per scenario, one optimizer seed, two methods: differences are single-dataset point comparisons, not calibration; EKI ensemble spread is not a posterior.",
            "Bootstrap (when enabled) is a latent parametric bootstrap centred on the joint fit; incomplete replicate sets never produce an interval."])

def plot_joint(s,summary,path):
    """One comparison figure: friction (true line), start position error and trajectory RMSE on the true support per stage / method, clean (hollow) vs combined (filled); failures annotated."""
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    j=joint_settings(s);rows=summary["rows"];cols=[(st,m) for st in j["stages"] for m in (("cem",) if st=="friction_only" else j["methods"])];color={"cem":"#2a78d6","eki":"#eb6834"};marker={"clean":"o","combined":"s"};mu0=s["true_friction"]
    panels=(("mu","estimated friction"),("start_position_error_mm","start position error vs truth [mm] (post hoc)"),("trajectory_rmse_mm_true_support","trajectory RMSE on the TRUE support vs clean truth [mm]"));fig,axes=plt.subplots(1,3,figsize=(15,4.4))
    for ax,(key,lab) in zip(axes,panels):
        for i,(st,m) in enumerate(cols):
            for k,sc in enumerate(j["scenarios"]):
                r=next((r for r in rows if r["stage"]==st and r["method"]==m and r["scenario"]==sc),None);x=i+(k-(len(j["scenarios"])-1)/2)*.22
                if r is None or r.get(key) is None:ax.text(x,.02,"failed" if r and r["status"]=="failed" else "n/a" if r and r["completed"] else "missing",rotation=90,fontsize=7,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform());continue
                ax.scatter(x,r[key],s=46,marker=marker.get(sc,"^"),facecolor=color.get(m,"#52514e") if sc!="clean" else "none",edgecolor=color.get(m,"#52514e"),lw=1.6,zorder=3)
        if key=="mu":ax.axhline(mu0,color="#52514e",ls="--",lw=1);ax.set_ylim(s["friction"]["bounds"])
        else:ax.set_ylim(bottom=0)
        ax.set_xticks(range(len(cols)));ax.set_xticklabels([f"{'oracle control' if st=='friction_only' else st}\n{m}" for st,m in cols],fontsize=7.5,rotation=20,ha="right");ax.set_ylabel(lab,fontsize=9);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker="o",ls="",mfc="none",mec="#52514e",label="clean"),Line2D([],[],marker="s",ls="",color="#52514e",label="combined errors")]+[Line2D([],[],marker="s",ls="",color=c,label=m) for m,c in color.items() if m in j["methods"]]+[Line2D([],[],ls="--",color="#52514e",label=f"true friction {mu0}")]
    axes[0].legend(handles=handles,fontsize=7,frameon=False,loc="upper left")
    fig.suptitle(f"Joint latent tray + initial-state pilot ({j['motion']}, draw {j['draw']}, budget {j['fit']['max_evaluations']}, one seed): point fits per stage / method; the oracle control injects the exact known state (not an estimator)",fontsize=9);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ----------------------------------------------------------------------------- confirmation mode: paired joint CEM vs joint EKI vs alternating EKI on the full object_and_tray objective (second positional arg `confirmation`; child folder output/confirmation)
# The same machinery serves the follow-up section `latent_start` (section argument): identical design with the separate latent-start tolerance, no seed control, clearance checks.
VARIANTS={"cem":("cem","joint"),"eki":("eki","joint"),"alternating_eki":("eki","alternating")}   # variant -> (optimizers.optimize method, joint_fit schedule)

def feasibility_settings(section):
    """start_feasibility of a mode section: explicit opt-in (enabled false by default = the original lift-only seeding, so every existing mode replays unchanged); the other keys tune
    feasible_start (tray: include the shared bias + clock block; cobyla: refine the directional candidates; max_evaluations per COBYLA start; multistart: directional candidates refined)."""
    return dict(dict(enabled=False,tray=True,cobyla=True,max_evaluations=300,multistart=3,directional_steps=8,bisection_steps=20,rhobeg=1.0),**((section or {}).get("start_feasibility") or {}))

def confirmation_settings(s,section="confirmation"):
    """Resolved `confirmation` (or `latent_start`) section: the object_and_tray objective of the joint section (initial_state_bounds, tray_uncertainty, min_start_clearance_m) plus the
    section's own latent_start_penetration_tolerance_m (None = legacy fallback), its recipes (dimension-aware CEM rule: elites must exceed the parameter count; EKI ensemble > parameters),
    the alternating schedule, the optional seed control and the reuse policy; bootstrap fixed off."""
    if section not in s:raise SystemExit(f"config has no `{section}` section")
    c=dict(s[section]);j=joint_settings(s);bad=[x for x in c["variants"] if x not in VARIANTS];sc=c.get("seed_control")
    if bad or c["scenario"] not in s["scenarios"] or any(m not in s["motions"] for m in c["cases"]) or (sc and sc["motion"] not in s["motions"]):raise SystemExit(f"{section}: unknown variants {bad}, scenario {c['scenario']} or motions")
    if (c.get("bootstrap") or {}).get("enabled",False):raise SystemExit(f"{section}.bootstrap must stay disabled")
    n=13+v.tray_correction_layout(dict(tray_uncertainty=j["tray_uncertainty"],support=dict(kind="moving_tray")))["size"];f=c["fit"];cem,eki=f["cem"],f["eki"];elites=int(np.ceil(float(cem["population_size"])*float(cem["elite_fraction"])))
    if elites<=n:raise SystemExit(f"{section}.fit.cem: {elites} elites (population {cem['population_size']} x {cem['elite_fraction']}) must exceed the {n} parameters: {c.get('cem_population_rule')}")
    if int(eki["ensemble_size"])<=n:raise SystemExit(f"{section}.fit.eki: ensemble_size {eki['ensemble_size']} must exceed the {n} parameters")
    tol=latent_tolerance(s,section) if section!="confirmation" else None   # the confirmation keeps the legacy fallback (its finished results were produced under it)
    c.update(section=section,parameters=n,cem_elites=elites,seed_control=sc,objective=dict(initial_state_bounds=j["initial_state_bounds"],tray_uncertainty=j["tray_uncertainty"],min_start_clearance_m=j["min_start_clearance_m"],latent_start_penetration_tolerance_m=tol),
        bootstrap=dict(enabled=False),alternating=dict(dict(cycles=3,order=["state","shared"]),**(c.get("alternating") or {})),reuse=dict(dict(enabled=section=="confirmation",source="joint",cost_tolerance=1e-6,start_tolerance=1e-9),**(c.get("reuse") or {})),start_feasibility=feasibility_settings(c))
    if section!="confirmation":c["clearance_checks"]=dict(dict(settle_s=0.5,sample_dt_s=0.01,rest_window_s=0.2,floor_probe_depths_m=[1e-5,1e-4,1e-3],wall_probe_step_m=0.001,wall_probe_max_m=0.3),**(c.get("clearance_checks") or {}))
    return c

def confirmation_job_list(s,section="confirmation",cfg=None):
    """cases x variants: the data cases (<section>.cases: motion x draw at fit.seed) then, when configured, ONE same-data seed control; ids <section>/<motion>/draw<dd>/seed<s>/<variant>;
    the dataset of a case is dataset(s, cfg, truth, scenarios[scenario], ("sens", motion_index, draw)) (paired realization of the default mode). With cfg every job carries its
    case signature (reuse by signature, prior_fits)."""
    c=confirmation_settings(s,section);motions=list(s["motions"]);sd=int(c["fit"]["seed"]);sc=c["seed_control"];cases=[(m,int(d),sd,False) for m in c["cases"] for d in c["cases"][m]];ctrl=[(sc["motion"],int(sc["draw"]),int(sc["optimizer_seed"]),True)] if sc else []
    if ctrl and ctrl[0][:3]+(False,) in cases:raise SystemExit(f"{section}.seed_control must use another optimizer seed than the data cases")
    oc=objective_cfg(s,cfg,tolerance=c["objective"]["latent_start_penetration_tolerance_m"]) if cfg is not None else None;jobs=[]
    for m,d,seed,control in cases+ctrl:
        for var in c["variants"]:
            meth,sched=VARIANTS[var];case=f"{m}/draw{d:02d}/seed{seed}";job=dict(kind="confirmation",section=section,id=f"{section}/{case}/{var}",case=case,motion=m,motion_index=motions.index(m),scenario=c["scenario"],draw=d,optimizer_seed=seed,variant=var,method=meth,schedule=sched,control=control,dataset_key=["sens",motions.index(m),d])
            if oc is not None:job["signature"]=case_signature(s,oc,c["fit"],meth,sched,job["dataset_key"],seed,c["objective"]["min_start_clearance_m"])
            jobs.append(job)
    return jobs

def numeric_settings(s,model,support,fit,method,bounds,tu,minc):
    """Every numerical setting one joint object_and_tray fit depends on, JSON-normalized for a field-by-field comparison between a saved snapshot and the current configuration."""
    return json.loads(json.dumps(dict(data={k:s[k] for k in ("seed","true_friction","friction","rate_hz","observed_poses","tray_sample_range","sway","motions","initial_state","error_model","scenarios")},model=model,support={k:support.get(k) for k in ("kind","smoothing","collision_geometry_sha256")},
        initial_state_bounds=bounds,tray_uncertainty=tu,min_start_clearance_m=minc,fit=dict(max_evaluations=fit["max_evaluations"],strict_budget=bool(fit.get("strict_budget",False)),seed=fit["seed"],method=method,recipe=fit[method])),sort_keys=True,default=float))

def flat_diff(a,b,prefix=""):
    if isinstance(a,dict) and isinstance(b,dict):return [d for k in sorted(set(a)|set(b)) for d in flat_diff(a.get(k,"<absent>"),b.get(k,"<absent>"),f"{prefix}{k}.")]
    return [] if a==b else [dict(key=prefix[:-1],saved=a,confirmation=b)]

def reuse_sources(s,cfg,cs):
    """Reuse candidates (main process, no native code, source folder read only): for every joint-schedule job whose case (motion, scenario, draw, optimizer seed, method) equals a record
    joint/<scenario>/object_and_tray/<method> of <output>/<reuse.source>, the identity comes from the saved snapshot's joint_resolved + the record (never the file name) and the
    saved numerical settings (data generator, model, support hash, bounds, tray priors, budget, seed, recipe) are compared field by field with the confirmation's. The observed-start
    comparison and the native full-theta residual replay run inside the job (verify_reuse)."""
    ru=cs["reuse"];src=Path(s["_output"])/str(ru["source"]);rp,cp=src/"results.json",src/"config.yaml";out={}
    if not ru.get("enabled",True):return out,"reuse disabled"
    if not (rp.exists() and cp.exists()):return out,f"no prior joint results at {src}"
    old=yaml.safe_load(cp.read_text());res=json.loads(rp.read_text());jr=old.get("joint_resolved");rz=old.get("resolved")
    if not (jr and rz) or old.get("mode")!="joint":return out,f"{cp} is not a joint-mode snapshot"
    if not res.get("fingerprint") or res["fingerprint"]!=rz.get("fingerprint"):return out,"saved joint snapshot/results fingerprint mismatch; refusing reuse"
    o=cs["objective"];new={m:numeric_settings(s,{k:cfg[k] for k in MODEL_KEYS},cfg["support"],cs["fit"],m,o["initial_state_bounds"],o["tray_uncertainty"],o["min_start_clearance_m"]) for m in JOINT_METHODS}
    for job in confirmation_job_list(s):
        rid=f"joint/{job['scenario']}/object_and_tray/{job['method']}";r=res["jobs"].get(rid)
        if job["schedule"]!="joint" or job["motion"]!=jr.get("motion") or int(jr.get("draw",-1))!=job["draw"] or job["scenario"] not in jr.get("scenarios",()) or not r or r["fit"].get("optimizer_seed")!=job["optimizer_seed"]:continue
        f=r["fit"];ident=dict(motion=(r.get("motion"),job["motion"]),scenario=(r.get("scenario"),job["scenario"]),stage=(r.get("stage"),"object_and_tray"),draw=(int(jr["draw"]),job["draw"]),optimizer_seed=(f.get("optimizer_seed"),job["optimizer_seed"]),method=(f.get("method"),job["method"]),
            schedule=(f.get("schedule","joint"),"joint"),status=(f.get("status"),"done"),parameters=(f.get("parameters"),cs["parameters"]),evaluations=(f.get("evaluations"),int(cs["fit"]["max_evaluations"])),theta_saved=(bool(f.get("theta")),True))
        diffs=flat_diff(numeric_settings(old,rz["model"],rz["support"],jr["fit"],job["method"],jr["initial_state_bounds"],jr["tray_uncertainty"],jr["min_start_clearance_m"]),new[job["method"]]);idd={k:val for k,val in ident.items() if val[0]!=val[1]}
        out[job["id"]]=dict(path=str(rp),record_id=rid,source=dict(snapshot=str(cp),fingerprint=rz.get("fingerprint"),results_fingerprint=res.get("fingerprint"),simple_version=rz.get("simple_version"),record_job_seconds=r.get("seconds"),record_fit_seconds=f.get("seconds")),
            identity={k:list(val) for k,val in ident.items()},identity_match=not idd,identity_mismatch={k:list(val) for k,val in idd.items()},settings_match=not diffs,settings_diffs=diffs,record=r)
    return out,f"{len(out)} candidate(s) in {src}"

def verify_reuse(cfg,rec,x0,guesses,cand,ru):
    """Inside the job: a prior fit is reused only when (1) its snapshot settings and identity matched in reuse_sources, (2) the confirmation's own observed start equals the saved start
    vector (same dataset, same lift) and (3) ONE native full-theta residual replay at the saved theta reproduces the saved total / data / prior costs within reuse.cost_tolerance.
    The replay is a diagnostic call outside any budget; on any mismatch the fit is run afresh and the reason recorded. Nothing is written to the source."""
    r=cand["record"];out={k:cand[k] for k in cand if k!="record"};out.update(eligible=True,reused=False,residual_calls=0)
    if not (cand["identity_match"] and cand["settings_match"]):
        out["reason"]="saved identity / numerical settings differ from the confirmation: "+"; ".join([f"{k}: saved {a} vs {b}" for k,(a,b) in cand["identity_mismatch"].items()]+[f"{d['key']}: saved {d['saved']} vs {d['confirmation']}" for d in cand["settings_diffs"]]);return out
    sv=np.asarray((r.get("start") or {}).get("vector",[]),float)
    if sv.shape!=np.shape(x0) or not np.allclose(sv,x0,rtol=0,atol=float(ru["start_tolerance"])):out.update(reason="saved start vector differs from the confirmation's observed start",start_max_abs_difference=None if sv.shape!=np.shape(x0) else float(np.max(np.abs(sv-x0))));return out
    recs=list(rec) if isinstance(rec,(list,tuple)) else [rec]
    th=np.asarray(r["fit"]["theta"],float);lay=v.tray_correction_layout(cfg);nc=lay["size"] if lay else 0;res=np.asarray(v.residual_factory(cfg,recs,guesses)(th),float);out["residual_calls"]=1;data,prior=res[:len(res)-nc],res[len(res)-nc:]
    rep=dict(cost=.5*float(res@res),cost_data=.5*float(data@data),cost_prior=.5*float(prior@prior),rejected=bool(np.all(res==v.REJECTED)));out["replay"]=rep;out["saved"]={k:r["fit"][k] for k in ("cost","cost_data","cost_prior")};tol=float(ru["cost_tolerance"])
    bad=[k for k in ("cost","cost_data","cost_prior") if rep["rejected"] or not np.isclose(rep[k],float(r["fit"][k]),rtol=tol,atol=tol)]
    if bad:out["reason"]=f"native residual replay of the saved theta does not reproduce {bad} (saved {out['saved']} vs replay {rep}, tolerance {tol})";return out
    out.update(reused=True,reason="identity, numerical settings, observed start and native residual replay all match",original=dict(path=cand["path"],record_id=cand["record_id"],fit_seconds=r["fit"]["seconds"],job_seconds=r.get("seconds")));return out

def known_feasible(cfg,rec,guesses,bounds,lay,truth,draw,mu0,tol,fit_cost):
    """Post-hoc diagnostic OUTSIDE every search budget: the generating friction, the true initial state and the injected tray draw encoded in the SAME observation-based coordinates
    (first-observed-pose perturbation, world velocities, correction = injected vector) and evaluated through the exact objective only when inside the layout bounds and admissible
    (support horizon covered, start clearance >= -tolerance on the inverted support). gap = fit cost - known cost: the true minimum is at most the known-feasible cost, so max(gap, 0)
    is a LOWER bound on the optimizer's shortfall (a negative gap means the optimizer found a better point than the known one). Never a candidate of any search."""
    g=guesses[0];ts=truth["state"];x=np.r_[mu0,ts["position"]-g["position"],(Rotation.from_quat(ts["quaternion"])*Rotation.from_quat(g["quaternion"]).inv()).as_rotvec(),ts["linear_velocity"],ts["angular_velocity"],injected_vector(draw,lay)]
    lo,hi=bounds;outside=np.flatnonzero((x<lo)|(x>hi));out=dict(vector=x.tolist(),within_bounds=not len(outside),outside_indices=outside.tolist(),admissible=None,cost=None,cost_data=None,cost_prior=None,gap=None,residual_calls=0,
        encoding="[true mu, true position - first observed position, Log(R_true R_obs0^-1), true world velocities, injected correction (observed = latent + correction)]")
    if len(outside):out["note"]=f"known point outside the layout bounds at indices {outside.tolist()}: not evaluated";return out
    try:rk=v.corrected_tray_record(cfg,rec,v.split_tray_correction(x,guesses,lay),lay);clear=float(v.initial_clearance(cfg,rk,v.unpack(x,guesses)[1][0]))
    except ValueError as error:out.update(admissible=False,note=f"inverted support invalid: {error}");return out
    out.update(start_clearance_m=clear,admissible=bool(clear>=-tol))
    if not out["admissible"]:out["note"]=f"known start penetrates the inverted support by {-clear*1000:.2f} mm (> tolerance): not evaluated";return out
    r=np.asarray(v.residual_factory(cfg,[rec],guesses)(x),float);out["residual_calls"]=1;nc=lay["size"]
    if np.all(r==v.REJECTED):out.update(rejected=True,note="rollout at the known point rejected");return out
    out.update(rejected=False,cost=.5*float(r@r),cost_data=.5*float(r[:-nc]@r[:-nc]),cost_prior=.5*float(r[-nc:]@r[-nc:]))
    if fit_cost is not None:out.update(gap=float(fit_cost-out["cost"]),optimizer_shortfall_lower_bound=max(0.,float(fit_cost-out["cost"])))
    return out

def run_confirmation_job(job):
    s,cfg=W["s"],W["cfg"];cs=confirmation_settings(s,job.get("section","confirmation"));truth=W["truth"][job["motion"]];mu0=float(s["true_friction"]);t0=time.perf_counter();out={k:val for k,val in job.items() if k!="signature"}
    rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],("sens",job["motion_index"],job["draw"]));out.update(draw=draw,support_samples=int(len(rec["tray_t"])),dataset=f"sensitivity/{job['motion']}/{job['scenario']}/{job['draw']:02d} (paired realization of the default mode, rng key ('sens', {job['motion_index']}, {job['draw']}))")
    c=objective_cfg(s,cfg,tolerance=cs["objective"]["latent_start_penetration_tolerance_m"]);tol=v.start_tolerance(c);cand=(s.get("_reuse") or {}).get(job["id"])
    r,st,cvec,bounds,guesses,lay=fit_case(c,rec,job["method"],job["optimizer_seed"],cs["fit"],cs["objective"]["min_start_clearance_m"],cand,cs["reuse"],job["schedule"],cs["alternating"],cs["start_feasibility"]);out.update(r)
    out.update(signature=case_signature(s,c,cs["fit"],job["method"],job["schedule"],job["dataset_key"],job["optimizer_seed"],cs["objective"]["min_start_clearance_m"]),injected_within_bounds=within_bounds(draw,lay),start_tolerance_m=tol)
    if out["fit"]["status"]=="done":out["posthoc"]=posthoc(c,v.corrected_tray_record(c,rec,cvec,lay),out["fit"]["mu"],st,truth,mu0,cvec,lay,draw,tol)
    out["known_feasible"]=known_feasible(c,rec,guesses,bounds,lay,truth,draw,mu0,tol,out["fit"]["cost"] if out["fit"]["status"]=="done" else None)
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def summarize_confirmation(s,cfg,results,truth,version,ran=(),section="confirmation"):
    cs=confirmation_settings(s,section);R=results["jobs"];jobs=confirmation_job_list(s,section);mu0=float(s["true_friction"]);V=list(cs["variants"]);rows=[]
    for job in jobs:
        r=R.get(job["id"]);row=dict(job,completed=r is not None,status="missing",reused=False)
        if r:
            f=r["fit"];ph=r.get("posthoc") or {};ise=ph.get("initial_state_error") or {};kf=r.get("known_feasible") or {};alt=f.get("alternating") or {};ru=r.get("reuse") or {}
            row.update(status=f["status"],reused=bool(f.get("reused")),reuse_reason=ru.get("reason"),mu=f["mu"],mu_error=ph.get("mu_error"),abs_mu_error=None if ph.get("mu_error") is None else abs(ph["mu_error"]),cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),
                evaluations=f["evaluations"],residual_calls=f.get("residual_calls"),rejected_calls=f.get("rejected_calls"),seconds=f["seconds"],message=f["message"],population_size=f.get("population_size"),bound_hit_mu=f.get("bound_hit_mu"),state_bound_hits=f.get("state_bound_hits"),tray_bound_hits=(f.get("tray") or {}).get("bound_hits"),
                start_lift_mm=(r.get("start") or {}).get("lift_mm"),start_clearance_before_m=(r.get("start") or {}).get("clearance_before_m"),start_error=(r.get("start") or {}).get("error"),start_position_error_mm=ise.get("position_mm"),start_rotation_error_deg=ise.get("rotation_deg"),start_linear_velocity_error_m_s=ise.get("linear_velocity_m_s"),start_angular_velocity_error_rad_s=ise.get("angular_velocity_rad_s"),
                start_clearance_fitted_support_m=ph.get("start_clearance_fitted_support_m"),start_physical=ph.get("start_physical"),start_admissible=ph.get("start_admissible"),start_tolerance_m=r.get("start_tolerance_m",f.get("start_tolerance_m")),injected_within_bounds=r.get("injected_within_bounds"),ensemble=f.get("ensemble"),
                trajectory_rmse_mm_true_support=(ph.get("trajectory_true_support") or {}).get("rmse_position_mm"),tray_error_whitened_rms=(ph.get("tray_correction_error") or {}).get("rms_whitened"),known_feasible_cost=kf.get("cost"),known_feasible_gap=kf.get("gap"),known_feasible_note=kf.get("note"),known_feasible_admissible=kf.get("admissible"),
                alternating=None if not alt else dict(accepted=int(sum(b["accepted"] for b in alt["blocks"])),block_fits=len(alt["blocks"]),start_cost=alt.get("start_cost"),new_evaluations_split=alt.get("new_evaluations_split"),
                    blocks=[{k:b[k] for k in ("fit","cycle","block","variables","global_indices","seed","new_evaluation_allowance","optimizer_nfev","residual_calls","rejected_calls","cost_before","best_cost","accepted","iterations")} for b in alt["blocks"]]))
        rows.append(row)
    data=[r for r in rows if not r["control"]];cases=list(dict.fromkeys(r["case"] for r in data));ctrl_case=next((r["case"] for r in rows if r["control"]),None);by=lambda var,case:next((r for r in rows if r["variant"]==var and r["case"]==case),None)
    def pair(a,b,key,tol):
        w=dict(a=a,b=b,metric=key,lower_is_better=True,tie_tolerance=tol,cases_compared=0,wins_a=0,wins_b=0,ties=0,not_compared=[])
        for case in cases:
            ra,rb=by(a,case),by(b,case)
            if not (ra and rb and ra["status"]=="done" and rb["status"]=="done" and ra.get(key) is not None and rb.get(key) is not None):w["not_compared"].append(case);continue
            d=ra[key]-rb[key];w["cases_compared"]+=1;w["ties" if abs(d)<=tol*max(1.,abs(ra[key]),abs(rb[key])) else "wins_a" if d<0 else "wins_b"]+=1
        return w
    pairs=[(a,b) for i,a in enumerate(V) for b in V[i+1:]];paired=dict(sample=f"{len(cases)} data cases (control excluded)",full_objective=[pair(a,b,"cost",1e-9) for a,b in pairs],abs_friction_error=[pair(a,b,"abs_mu_error",1e-6) for a,b in pairs])
    st=lambda x:dict(n=len(x),mean=float(np.mean(x)),max=float(np.max(x))) if len(x) else None;agg={}
    for var in V:
        rs=[r for r in data if r["variant"]==var];done=[r for r in rs if r["status"]=="done"];fresh=[r for r in rs if r["completed"] and not r["reused"]];col=lambda k,src=done:[r[k] for r in src if r.get(k) is not None]
        agg[var]=dict(method=VARIANTS[var][0],schedule=VARIANTS[var][1],requested=len(rs),completed=sum(r["completed"] for r in rs),done=len(done),failed=sum(r["status"]=="failed" for r in rs),missing=sum(not r["completed"] for r in rs),reused=sum(r["reused"] for r in rs),
            friction_mae=float(np.mean(col("abs_mu_error"))) if done else None,friction_bias=float(np.mean(col("mu_error"))) if done else None,friction_max_abs_error=float(np.max(col("abs_mu_error"))) if done else None,cost=st(col("cost")),cost_data=st(col("cost_data")),cost_prior=st(col("cost_prior")),
            start_position_error_mm=st(col("start_position_error_mm")),start_rotation_error_deg=st(col("start_rotation_error_deg")),start_linear_velocity_error_m_s=st(col("start_linear_velocity_error_m_s")),start_angular_velocity_error_rad_s=st(col("start_angular_velocity_error_rad_s")),
            tray_error_whitened_rms=st(col("tray_error_whitened_rms")),trajectory_rmse_mm_true_support=st(col("trajectory_rmse_mm_true_support")),rejected_calls_total=int(sum(r["rejected_calls"] or 0 for r in rs if r["completed"])),evaluations=st(col("evaluations",[r for r in rs if r["completed"]])),
            fit_seconds_fresh=st(col("seconds",fresh)),fit_seconds_fresh_total=float(sum(r["seconds"] for r in fresh)),known_feasible_gap=st(col("known_feasible_gap")),known_feasible_available=sum(r.get("known_feasible_cost") is not None for r in rs if r["completed"]),
            bound_hits=dict(mu=int(sum(bool(r.get("bound_hit_mu")) for r in done)),state=int(sum(r.get("state_bound_hits") or 0 for r in done)),tray=int(sum(r.get("tray_bound_hits") or 0 for r in done))),
            alternating_blocks_accepted=st([r["alternating"]["accepted"] for r in done if r.get("alternating")]) if var=="alternating_eki" else None,
            ensemble=ensemble_aggregate([r["ensemble"] for r in rs if r["completed"] and r.get("ensemble")]),starts=start_aggregate(rs,done))
    sc=cs["seed_control"];control=None
    if sc:
        ref_case=f"{sc['motion']}/draw{int(sc['draw']):02d}/seed{int(cs['fit']['seed'])}";control=dict(case=ctrl_case,reference_case=ref_case,note="ONE same-data optimizer-seed control per variant (search variability on one dataset): reported separately, not part of the paired sample",variants={})
        for var in V:
            a,b=by(var,ctrl_case),by(var,ref_case);g=lambda r,k:None if r is None else r.get(k)
            control["variants"][var]=dict(control=dict(status=g(a,"status"),mu=g(a,"mu"),cost=g(a,"cost"),optimizer_seed=g(a,"optimizer_seed")),reference=dict(status=g(b,"status"),mu=g(b,"mu"),cost=g(b,"cost"),optimizer_seed=g(b,"optimizer_seed")),
                mu_difference=None if None in (g(a,"mu"),g(b,"mu")) else float(a["mu"]-b["mu"]),cost_difference=None if None in (g(a,"cost"),g(b,"cost")) else float(a["cost"]-b["cost"]))
    fresh_all=[r for r in rows if r["completed"] and not r["reused"]];ran=list(ran);timing=dict(jobs_run_this_run=ran,fresh_fits_this_run=sum(1 for r in fresh_all if r["id"] in ran),fit_seconds_fresh_this_run=float(sum(r["seconds"] for r in fresh_all if r["id"] in ran)),
        fit_seconds_fresh_all_rows=float(sum(r["seconds"] for r in fresh_all)),fit_seconds_fresh_by_variant={var:float(sum(r["seconds"] for r in fresh_all if r["variant"]==var)) for var in V},reused_rows_excluded=[r["id"] for r in rows if r["reused"]],note="reused prior fits keep their original seconds in the row but are excluded from every timing aggregate")
    reuse={k:{kk:vv for kk,vv in (R[k].get("reuse") or {}).items()} for k in R if (R[k].get("reuse") or {}).get("eligible")};legacy=[]
    for jid,cand in (s.get("_reuse") or {}).items():
        ru=(R.get(jid) or {}).get("reuse") or {}
        if ru.get("reused"):continue
        f=cand["record"]["fit"];legacy.append(dict(confirmation_job=jid,record_id=cand["record_id"],path=cand["path"],method=f.get("method"),population_size=f.get("population_size"),recipe=f"{f.get('method')} population/ensemble {f.get('population_size')} (joint pilot)",mu=f.get("mu"),mu_error=None if f.get("mu") is None else f["mu"]-mu0,
            cost=f.get("cost"),cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),evaluations=f.get("evaluations"),seconds=f.get("seconds"),reason=ru.get("reason") or ("not run yet; settings "+("match" if cand["settings_match"] else f"differ: {[d['key'] for d in cand['settings_diffs']]}")),
            note="legacy context only (the pilot recipe): NOT part of the paired rankings or the 6-case sample"))
    done=sum(1 for job in jobs if job["id"] in R);tol_eff=v.start_tolerance(objective_cfg(s,cfg,tolerance=cs["objective"]["latent_start_penetration_tolerance_m"]))
    datasets={c:dict(injected_within_bounds=r.get("injected_within_bounds"),draw=r.get("draw")) for c in cases for r in [next((R[j["id"]] for j in jobs if j["case"]==c and j["id"] in R),None)] if r}
    study=("CONFIRMATION: paired joint CEM vs joint adaptive EKI vs alternating EKI on the full object_and_tray objective (synthetic, native identity model, observed starts)" if section=="confirmation" else
        f"LATENT START (step 1): the confirmation design re-run with the candidate start judged by latent_start_penetration_tolerance_m = {tol_eff:g} m instead of the legacy measured-pose allowance; synthetic identity model, observed starts, truth post hoc only")
    return dict(study=study,section=section,status="complete" if done==len(jobs) else f"partial ({done}/{len(jobs)} jobs)",jobs_total=len(jobs),jobs_done=done,
        simple_version=version,scenario=cs["scenario"],cases=dict(data=cases,control=ctrl_case,dataset_rule="dataset(s, cfg, truth, scenarios[scenario], ('sens', motion_index, draw)): the paired realization of the default mode",flags=datasets),variants={var:dict(method=VARIANTS[var][0],schedule=VARIANTS[var][1]) for var in V},
        parameters=cs["parameters"],fit=cs["fit"],cem_elites=cs["cem_elites"],cem_population_rule=cs.get("cem_population_rule"),alternating=cs["alternating"],objective=cs["objective"],bootstrap=cs["bootstrap"],friction=dict(true=mu0,search=cfg["friction"]),
        start_tolerance=dict(effective_m=tol_eff,source="latent_start_penetration_tolerance_m" if cs["objective"]["latent_start_penetration_tolerance_m"] is not None else "legacy fallback contact_penetration_tolerance_m",legacy_contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"]),
        clearance_checks=results.get("clearance_checks"),generator=dict(kind="gaussian (unbounded; the paired legacy datasets are retained and flagged per case under cases.flags)",tail=gaussian_tail(float(cs["objective"]["tray_uncertainty"].get("bound_sigmas",3)),cs["parameters"]-13)),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")}),error_model=s["error_model"],data_seed_root=s["seed"],
        truth={m:dict(start_local_m=truth[m]["start_local_m"].tolist(),clearance_m=truth[m]["clearance_m"],state=dict(position=truth[m]["state"]["position"].tolist(),quaternion_xyzw=truth[m]["state"]["quaternion"].tolist(),linear_velocity=truth[m]["state"]["linear_velocity"].tolist(),angular_velocity=truth[m]["state"]["angular_velocity"].tolist())) for m in truth},
        reuse=dict(policy=cs["reuse"],verification=reuse),legacy_context=legacy,rows=rows,aggregate=agg,paired=paired,seed_control=control,timing=timing,
        interpretation=[f"All {len(jobs)} fits share the objective (mu + 12 initial-state + {cs['parameters']-13} shared tray coordinates, zero-centred priors), bounds, observed start (first pose, finite differences, minimal lift) and {cs['fit']['max_evaluations']} evaluations; only the search differs.",
            f"CEM population {cs['fit']['cem']['population_size']} follows the dimension-aware rule ({cs['cem_elites']} elites > {cs['parameters']} parameters); the pilot's 48 is legacy context, not a ranked variant. The alternating schedule's {cs['alternating']['cycles']} cycles are a pilot choice, not tuned.",
            f"Paired wins / ties count the {len(cases)} data cases only"+("; the extra seed control is one same-data search-variability check" if control else "")+f". {len(cases)} paired cases cannot support a statistically powered winner or any uncertainty statement.",
            "The known-feasible point (true mu / state / injected correction in the search coordinates) is a post-hoc diagnostic outside every budget: max(gap, 0) bounds the optimizer shortfall from below; it never seeds or enters a search.",
            "Reused prior fits passed identity, numerical-settings, start-vector and native residual-replay checks; their original seconds are excluded from the timing aggregates. Failed / missing fits are counted, never dropped.",
            f"Candidate starts are admissible when their signed clearance on the candidate's own (corrected) support is >= -{tol_eff:g} m ({'latent-start tolerance; the observed start keeps only the minimal seed lift, no per-candidate snapping' if section!='confirmation' else 'legacy measured-pose allowance'}); rejections, EKI first-ensemble collapses and failed fits are reported, the tolerance is never inflated."])

def plot_confirmation(s,summary,path):
    """comparison.png: friction, full objective (log, x = known-feasible point) and start position error per case (6 data cases + the seed control, separated) for every variant; failures annotated."""
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt;from matplotlib.lines import Line2D
    rows=summary["rows"];V=list(summary["variants"]);cases=list(summary["cases"]["data"])+([summary["cases"]["control"]] if summary["cases"]["control"] else []);color={"cem":"#2a78d6","eki":"#eb6834","alternating_eki":"#3f9b5a"};mu0=s["true_friction"]
    panels=(("mu","estimated friction"),("cost","full objective (data + prior)"),("start_position_error_mm","start position error vs truth [mm] (post hoc)"));fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    for ax,(key,lab) in zip(axes,panels):
        vals=[]
        for i,case in enumerate(cases):
            for k,var in enumerate(V):
                r=next((r for r in rows if r["case"]==case and r["variant"]==var),None);x=i+(k-(len(V)-1)/2)*.22
                if r is None or r.get(key) is None:ax.text(x,.02,"failed" if r and r["status"]=="failed" else "missing" if not (r and r["completed"]) else "n/a",rotation=90,fontsize=7,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform());continue
                ax.scatter(x,r[key],s=40,marker="s" if r.get("reused") else "o",color=color.get(var,"#52514e"),zorder=3);vals.append(r[key])
            if key=="cost":
                kc=next((r["known_feasible_cost"] for r in rows if r["case"]==case and r.get("known_feasible_cost") is not None),None)
                if kc is not None:ax.scatter(i,kc,marker="x",s=44,color="#52514e",zorder=2);vals.append(kc)
        if key=="mu":ax.axhline(mu0,color="#52514e",ls="--",lw=1);ax.set_ylim(s["friction"]["bounds"])
        elif key=="cost" and vals and min(vals)>0:ax.set_yscale("log")
        else:ax.set_ylim(bottom=0)
        if summary["cases"]["control"]:ax.axvline(len(cases)-1.5,color="#52514e",lw=.8,ls=":")
        ax.set_xticks(range(len(cases)));ax.set_xticklabels([c+("\n(seed control)" if c==summary["cases"]["control"] else "") for c in cases],fontsize=7,rotation=25,ha="right");ax.set_ylabel(lab,fontsize=9);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    handles=[Line2D([],[],marker="o",ls="",color=color.get(var,"#52514e"),label=var) for var in V]+[Line2D([],[],marker="s",ls="",color="#52514e",label="reused prior fit (verified)"),Line2D([],[],marker="x",ls="",color="#52514e",label="known-feasible point (diagnostic)"),Line2D([],[],ls="--",color="#52514e",label=f"true friction {mu0}")]
    axes[0].legend(handles=handles,fontsize=7,frameon=False,loc="upper left")
    n=len(summary["cases"]["data"]);ctrl=" + 1 seed control" if summary["cases"]["control"] else "";tol=summary.get("start_tolerance",{}).get("effective_m")
    fig.suptitle(f"{summary.get('section','confirmation')} ({summary['scenario']} errors, budget {summary['fit']['max_evaluations']}, CEM {summary['fit']['cem']['population_size']} / EKI {summary['fit']['eki']['ensemble_size']}"+(f" / alternating {summary['alternating']['cycles']} cycles" if "alternating_eki" in summary["variants"] else "")+f", start tolerance {tol:g} m): paired point fits per case; {n} data cases{ctrl}, no powered winner claim",fontsize=9);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ----------------------------------------------------------------------------- follow-up modes (2026-11-14): shared helpers
DATA_KEYS=("seed","true_friction","friction","rate_hz","observed_poses","tray_sample_range","sway","motions","initial_state","error_model","scenarios")   # the synthetic data generator's identity

def latent_tolerance(s,section):
    """The latent-start tolerance of a follow-up section: its own latent_start_penetration_tolerance_m, else the latent_start section's (ONE experimental value shared by the follow-up modes)."""
    t=s[section].get("latent_start_penetration_tolerance_m",(s.get("latent_start") or {}).get("latent_start_penetration_tolerance_m"))
    if t is None:raise SystemExit(f"{section}: latent_start_penetration_tolerance_m missing (set it in the section or in latent_start)")
    t=float(t)
    if not np.isfinite(t) or t<0:raise SystemExit(f"{section}: latent_start_penetration_tolerance_m must be finite and >= 0, got {t}")
    return t

def gaussian_tail(k,n):
    """Gaussian generator vs the estimator's +- k sigma box: probability that one whitened component, and that any of n independent components, falls outside the bounds."""
    from scipy.stats import norm
    p=float(2*norm.sf(float(k)));return dict(bound_sigmas=float(k),components=int(n),per_component=p,any_component=float(1-(1-p)**int(n)),note="a Gaussian draw outside the box makes the generating correction unreachable for the search; such datasets are flagged, bounds are never widened on the truth")

def within_bounds(draw,lay):
    """Dataset flag: does the injected tray draw lie inside the estimator's +- bound_sigmas box (component-wise, in the layout's parameter order)?"""
    if not lay:return None
    z=injected_vector(draw,lay)/lay["sigma"];k=float(lay["bound_sigmas"]);bad=np.flatnonzero(np.abs(z)>k)
    return dict(within=not len(bad),bound_sigmas=k,max_abs_whitened=float(np.max(np.abs(z))),outside_indices=bad.tolist(),whitened=z.tolist())

def case_signature(s,c,fit,method,schedule,dataset_key,seed,min_clearance,data=True):
    """Every setting one fit's result depends on, JSON-normalized: dataset (generator settings + rng key; for real data the observations identity), model, latent start tolerance, support
    hash, state bounds, tray prior layout, seed lift, recipe / budget / seed. Equal signatures = the same fit; stored per record and matched exactly by prior_fits."""
    lay=v.tray_correction_layout(c)
    d=dict(dataset=dict(key=list(dataset_key),**({k:s[k] for k in DATA_KEYS} if data else {})),model={k:c[k] for k in MODEL_KEYS if k in c},latent_start_penetration_tolerance_m=v.start_tolerance(c),support={k:c["support"].get(k) for k in ("kind","smoothing","collision_geometry_sha256")},
        initial_state=c["initial_state"],tray_uncertainty=None if lay is None else dict(c["tray_uncertainty"],size=lay["size"]),min_start_clearance_m=float(min_clearance),fit=dict(method=method,schedule=schedule,seed=int(seed),max_evaluations=fit["max_evaluations"],strict_budget=bool(fit.get("strict_budget",False)),recipe=fit[method]))
    return json.loads(json.dumps(d,sort_keys=True,default=float))

def prior_fits(s,cs,jobs,root=None):
    """Signature-based reuse candidates (main process, source folder read only): for every job carrying a signature, a finished record of <root>/<reuse.source>/results.json with an
    identical `signature`, a saved theta and a saved start vector; the source's snapshot and results fingerprints must agree. Identity and numerical settings are matched by the
    signature itself (exact JSON equality); the observed-start comparison and the native residual replay run inside the job (verify_reuse)."""
    ru=cs.get("reuse") or {};out={}
    if not ru.get("enabled",False):return out,"reuse disabled"
    src=Path(root or s["_output"])/str(ru["source"]);rp,cp=src/"results.json",src/"config.yaml"
    if not (rp.exists() and cp.exists()):return out,f"no prior results at {src}"
    old=yaml.safe_load(cp.read_text());res=json.loads(rp.read_text());rz=old.get("resolved") or {}
    if not res.get("fingerprint") or res.get("fingerprint")!=rz.get("fingerprint"):return out,f"{src}: snapshot / results fingerprint mismatch; refusing reuse"
    recs=[(rid,r) for rid,r in res["jobs"].items() if r.get("signature") and (r.get("fit") or {}).get("status")=="done" and r["fit"].get("theta") and (r.get("start") or {}).get("vector")]
    for job in jobs:
        hits=[(rid,r) for rid,r in recs if job.get("signature") and r["signature"]==job["signature"]]
        if not hits:continue
        rid,r=hits[0];out[job["id"]]=dict(path=str(rp),record_id=rid,source=dict(snapshot=str(cp),fingerprint=rz.get("fingerprint"),results_fingerprint=res.get("fingerprint"),simple_version=rz.get("simple_version"),record_job_seconds=r.get("seconds"),record_fit_seconds=r["fit"].get("seconds")),
            identity={"signature":["equal","equal"]},identity_match=True,identity_mismatch={},settings_match=True,settings_diffs=[],record=r)
    return out,f"{len(out)} candidate(s) by signature in {src}"

def failed_fit(method,seed,msg,schedule="joint"):
    return dict(status="failed",method=method,schedule=schedule,optimizer_seed=int(seed),mu=None,cost=None,cost_data=None,cost_prior=None,evaluations=0,residual_calls=0,rejected_calls=0,seconds=0.,reused=False,message=msg,theta=None,ensemble=None)

def fit_case(c,rec,method,seed,fitopts,min_clearance,cand=None,policy=None,schedule="joint",alternating=None,feasibility=None,constrained=False):
    """One case: observed start (seed_start: first observed pose, first-two-pose finite differences, friction.initial, zero correction, minimal admissible lift along the measured tray
    normal; with `feasibility` enabled the bounded feasibility-only search when that lift fails) -> optional verified reuse of a prior fit (verify_reuse: start vector + native residual
    replay) -> joint_fit (constrained: the feasibility-aware EKI variant, opt-in). rec: one record or a list (pooled fit). Returns (record with start / reuse / fit, state(s), correction,
    bounds, guesses, layout); a failing start or a raised fit is recorded as status failed (never re-tried, never snapped)."""
    lay=v.tray_correction_layout(c);out={};st=cvec=None;recs=list(rec) if isinstance(rec,(list,tuple)) else [rec]
    try:x0,bounds,guesses,start=seed_start(c,rec,min_clearance,feasibility);out["start"]=dict(start,status="ok")
    except ValueError as error:
        _,bounds,guesses=v.layout(c,recs);out.update(start=dict(status="failed",error=str(error),feasibility_search=bool((feasibility or {}).get("enabled",False))),fit=failed_fit(method,seed,f"no feasible start: {error}",schedule),reuse=dict(eligible=False,reused=False,reason="no feasible start"));return out,st,cvec,bounds,guesses,lay
    out["reuse"]=verify_reuse(c,rec,x0,guesses,cand,policy) if cand else dict(eligible=False,reused=False,reason="no prior fit with this case signature")
    if out["reuse"]["reused"]:f=dict(cand["record"]["fit"],reused=True);th=np.asarray(f["theta"],float);st=v.unpack(th,guesses)[1][0];cvec=v.split_tray_correction(th,guesses,lay) if lay else None
    else:
        try:f,st,cvec=joint_fit(c,rec,x0,bounds,guesses,method,seed,fitopts,schedule,alternating,constrained);f["reused"]=False
        except Exception as error:f=failed_fit(method,seed,f"fit raised {error!r}",schedule)   # recorded, the other jobs continue
    out["fit"]=f
    if f["status"]!="done":st=cvec=None
    return out,st,cvec,bounds,guesses,lay

def fit_subset(c,rec,guesses,theta0,bounds,free,method,seed,fitopts,constrained=False):
    """Optimize theta[free] through the exact objective (video_sysid.residual_factory) with every other coordinate FIXED at theta0 and injected into each candidate (fixed friction for a
    profile point; frozen friction + shared correction for a transferred prefix state fit). The method's recipe comes from fitopts with global_indices mapped into the free block ([] when
    friction is fixed: nothing is searched globally); the EKI ensemble must exceed the free count. constrained (opt-in, eki): the constrained variant with feasibility_callback on the
    injected full theta. Returns the fit record (full theta, data / prior split, counters) and theta."""
    from optimizers import optimize
    residual=v.residual_factory(c,[rec],guesses);lay=v.tray_correction_layout(c);nc=lay["size"] if lay else 0;calls=[0,0];free=np.asarray(free,int);base=np.array(theta0,float);lo,hi=[np.asarray(b,float) for b in bounds]
    if method=="eki" and int(fitopts["eki"]["ensemble_size"])<=len(free):raise ValueError(f"EKI ensemble_size {fitopts['eki']['ensemble_size']} must exceed the {len(free)} free parameters")
    if constrained and method!="eki":raise ValueError("the constrained (feasibility-aware) variant exists for eki only")
    def inject(z):th=base.copy();th[free]=z;return th
    def f(z):r=residual(inject(z));calls[0]+=1;calls[1]+=int(np.all(r==v.REJECTED));return r
    recipe=dict(fitopts[method]);recipe["global_indices"]=[int(np.flatnonzero(free==i)[0]) for i in recipe.get("global_indices",[]) if i in free]
    query,counters=feasibility_callback(c,[rec],guesses,bounds) if constrained else (None,None)
    opts={k:val for k,val in fitopts.items() if k not in JOINT_METHODS};opts.update(optimizer=method,seed=int(seed),**{method:recipe});t0=time.perf_counter();r=optimize(f,base[free],(lo[free],hi[free]),opts,feasible=None if query is None else (lambda z:query(inject(z))));sec=time.perf_counter()-t0
    th=base.copy();th[free]=r.x;fun=np.asarray(r.fun,float);con=getattr(r,"constrained",None);rej=bool(np.all(fun==v.REJECTED)) or bool(con and con.get("status")=="ensemble_failed");data,prior=fun[:len(fun)-nc],fun[len(fun)-nc:]
    out=dict(method=method,variant="constrained_eki" if constrained else method,status="failed" if rej else "done",optimizer_seed=int(seed),free_parameters=int(len(free)),free_indices=free.tolist(),fixed_indices=[int(i) for i in range(len(base)) if i not in set(free.tolist())],evaluations=int(r.nfev),residual_calls=calls[0],rejected_calls=calls[1],
        seconds=sec,message=str(r.message),success=bool(r.success),cost=float(r.cost),cost_data=0.5*float(data@data),cost_prior=0.5*float(prior@prior),theta=th.tolist(),bound_hits=int(np.sum(np.minimum(th[free]-lo[free],hi[free]-th[free])<1e-9)),population_size=getattr(r,"population_size",None),
        ensemble=ensemble_diagnostics(getattr(r,"ensemble_trace",None),fitopts[method].get("ensemble_size"),len(free),str(r.message),con) if method=="eki" else None,start_tolerance_m=v.start_tolerance(c),
        constrained=con,feasibility_queries=None if counters is None else int(counters[0]),feasibility_seconds=None if counters is None else float(counters[1]))
    return out,th

def ensemble_aggregate(E):
    st=lambda x:dict(n=len(x),mean=float(np.mean(x)),max=float(np.max(x))) if len(x) else None
    return None if not E else dict(fits_with_trace=len(E),rejected_first_iteration=st([e["rejected_first_iteration"] for e in E]),admissible_first_iteration=st([e["admissible_first_iteration"] for e in E]),rank_deficient_first_iteration=int(sum(e["rank_deficient_first_iteration"] for e in E)),
        collapsed=int(sum(e["collapsed"] for e in E)),rejected_total=int(sum(e["rejected_total"] for e in E)),note="rejected EKI members are replaced inside the optimizer (best member / previous state), never re-drawn; a rank-deficient first ensemble is reported, not corrected")

def start_aggregate(rs,done):
    c=[r["start_clearance_fitted_support_m"] for r in done if r.get("start_clearance_fitted_support_m") is not None]
    return dict(completed=int(sum(r["completed"] for r in rs)),start_failed=int(sum(1 for r in rs if r["completed"] and r.get("start_error"))),lifted=int(sum(1 for r in rs if r["completed"] and (r.get("start_lift_mm") or 0)>0)),fitted_start_physical=int(sum(bool(r.get("start_physical")) for r in done)),
        fitted_start_admissible=int(sum(bool(r.get("start_admissible")) for r in done)),fitted_start_clearance_m=dict(n=len(c),min=float(np.min(c)),mean=float(np.mean(c)),max=float(np.max(c))) if c else None)

def save_truth(out,truth):
    np.savez_compressed(out/"truth.npz",**{f"{m}_{k}":(tr[k] if k!="state" else np.r_[tr["state"]["position"],tr["state"]["quaternion"],tr["state"]["linear_velocity"],tr["state"]["angular_velocity"]]) for m,tr in truth.items() for k in ("t","p","q","tray_t","tray_poses","state","start_local_m")},state_layout=np.array("position(3) quaternion_xyzw(4) world_linear_velocity(3) world_angular_velocity(3)"))

def truth_summary(truth):
    return {m:dict(start_local_m=tr["start_local_m"].tolist(),clearance_m=tr["clearance_m"],state=dict(position=tr["state"]["position"].tolist(),quaternion_xyzw=tr["state"]["quaternion"].tolist(),linear_velocity=tr["state"]["linear_velocity"].tolist(),angular_velocity=tr["state"]["angular_velocity"].tolist())) for m,tr in truth.items()}

def clearance_checks(s,cfg,truth,cc,tolerance):
    """Native sanity checks behind the latent-start tolerance (recorded in results.json / summary.json; never used to widen anything): (1) the truth starts' signed clearance, (2) a box
    released at the truth's local start (clearance_m above the floor) on a STATIC tray settles under SIMPLE: the signed clearance along the settling rollout tells how deep the simulator
    itself lets a resting box sit (a tolerance below that depth would reject the simulator's own resting states), (3) the minimum signed clearance along the clean truth rollouts of every
    motion (sliding on a moving tray), (4) floor probes: lowering the start by known depths must lower the clearance one-to-one, (5) wall probes: translating the start along +-x / +-y of
    the tray frame until the clearance turns negative must hit a wall at a finite distance (the query sees walls, not only the floor). The assessment compares the configured tolerance
    with the simulator's rest penetration and reports a verdict; the tolerance itself is not changed here."""
    from support.moving_plane import load_collision_parts,tray_clearance
    t_all=time.perf_counter();parts=load_collision_parts(cfg["support"]["collision_geometry"]);dims=cfg["box"]["dimensions_m"];mu0=float(s["true_friction"]);dt=float(cfg["dt"]);tol=float(tolerance)
    clr=lambda r,Q:float(tray_clearance(parts,np.asarray(r,float),np.asarray(Q,float),dims));stride=max(1,int(round(float(cc["sample_dt_s"])/dt)))
    tr=truth[list(truth)[0]];r0=np.asarray(tr["start_local_m"],float);Q0=Rotation.from_euler("z",float(s["initial_state"]["yaw_deg"]),degrees=True).as_matrix();c0=clr(r0,Q0)
    out=dict(tolerance_m=tol,settings=cc,collision_parts=int(parts["count"]),truth_start_clearance_m={m:float(truth[m]["clearance_m"]) for m in truth},start_local_clearance_m=c0,
        clearance_query="support.moving_plane.tray_clearance: minimum signed coal distance of the box against every convex tray part (negative = deepest penetration) plus the underside guard")
    tt=np.arange(*s["tray_sample_range"])/s["rate_hz"];P=np.tile(np.eye(4),(len(tt),1,1));T=float(cc["settle_s"]);t=np.arange(0,T+1e-9,dt*stride)
    rec=record(cfg,"static_rest",t,np.zeros((len(t),3)),np.tile([0.,0.,0.,1.],(len(t),1)),tt,P);state=dict(position=r0,quaternion=Rotation.from_matrix(Q0).as_quat(),linear_velocity=np.zeros(3),angular_velocity=np.zeros(3))
    t1=time.perf_counter();times,qs=v.predict(cfg,rec,mu0,state);idx=np.arange(0,len(times),stride);ts=times[idx];series=np.array([clr(qs[k,:3],Rotation.from_quat(qs[k,3:7]).as_matrix()) for k in idx])
    win=ts>=T-float(cc["rest_window_s"])-1e-9;rest=series[win];contact=np.flatnonzero(series<=0.)
    out["static_rest"]=dict(settle_s=T,samples=int(len(idx)),sample_dt_s=dt*stride,initial_clearance_m=float(series[0]),min_clearance_m=float(series.min()),time_of_min_s=float(ts[int(np.argmin(series))]),final_clearance_m=float(series[-1]),
        first_contact_time_s=None if not len(contact) else float(ts[contact[0]]),rest_window=f"last {cc['rest_window_s']} s",rest_window_clearance_m=dict(min=float(rest.min()),max=float(rest.max()),mean=float(rest.mean())),
        final_speed_m_s=float(np.linalg.norm(qs[-1,:3]-qs[-2,:3])/dt),series_t_s=ts.tolist(),series_clearance_m=series.tolist(),seconds=time.perf_counter()-t1,
        note="box released at the truth's local start on a STATIC tray (identity support samples, gravity -z of the asset frame) and stepped by SIMPLE at the true friction: how deep the simulator itself lets a resting box sit")
    roll={}
    for m,trm in truth.items():
        rr=record(cfg,m,trm["t"],trm["p"],trm["q"],trm["tray_t"],trm["tray_poses"]);times,qs=v.predict(cfg,rr,mu0,trm["state"]);tab=rr["_tab"];idx=np.arange(0,len(times),stride);ser=[]
        for k in idx:R=tab["R"][k];ser.append(clr(R.T@(qs[k,:3]-tab["p"][k]),R.T@Rotation.from_quat(qs[k,3:7]).as_matrix()))
        ser=np.array(ser);roll[m]=dict(samples=int(len(idx)),start_clearance_m=float(ser[0]),min_clearance_m=float(ser.min()),time_of_min_s=float(times[idx][int(np.argmin(ser))]),final_clearance_m=float(ser[-1]),fraction_negative=float(np.mean(ser<0)),series_t_s=times[idx].tolist(),series_clearance_m=ser.tolist())
    out["truth_rollouts"]=roll
    probes=[]
    for d in cc["floor_probe_depths_m"]:c=clr(r0-np.array([0.,0.,float(d)]),Q0);probes.append(dict(depth_m=float(d),clearance_m=c,expected_m=c0-float(d),deviation_m=c-(c0-float(d))))
    out["floor_probes"]=probes;walls={};step=float(cc["wall_probe_step_m"]);dmax=float(cc["wall_probe_max_m"]);deep=float(cc.get("wall_depth_m",1e-3))
    for name,dirn in (("+x",(1.,0.,0.)),("-x",(-1.,0.,0.)),("+y",(0.,1.,0.)),("-y",(0.,-1.,0.))):   # translate the start in the tray plane: sub-mm negatives = uneven convex floor parts; a wall drives the clearance below -wall_depth_m
        ser=[];first_neg=wall=None
        for k in range(1,int(round(dmax/step))+1):
            c=clr(r0+k*step*np.array(dirn),Q0);ser.append(c)
            if first_neg is None and c<0:first_neg=dict(distance_m=k*step,clearance_m=c)
            if c<-deep:wall=dict(distance_m=k*step,clearance_m=c,clearance_before_m=ser[-2] if len(ser)>1 else c0);break
        walls[name]=dict(wall=wall,first_negative=first_neg,min_clearance_before_wall_m=float(min(ser[:-1])) if wall and len(ser)>1 else (float(min(ser)) if ser else None),probed_m=len(ser)*step,note=None if wall else f"no clearance below -{deep:g} m within {dmax} m")
    out["wall_probes"]=dict(wall_depth_m=deep,directions=walls,deepest_clearance_before_wall_m=float(min([w["min_clearance_before_wall_m"] for w in walls.values() if w["min_clearance_before_wall_m"] is not None]+[c0])),
        first_negative_clearances_m={k:(w["first_negative"] or {}).get("clearance_m") for k,w in walls.items()},
        note="first_negative = first probe with negative clearance (sub-mm values come from the convex floor parts' uneven tops / wall feet, not from a wall proper); wall = first probe deeper than wall_depth_m; the probe just before it already touches the wall foot")
    rest_pen=max(0.,-float(rest.min()));roll_min=min(r["min_clearance_m"] for r in roll.values());sim_pen=max(rest_pen,-roll_min,0.);ok=bool(tol>=sim_pen-1e-12)
    rec_min=float(f"{1.2*sim_pen:.1e}") if sim_pen>0 else 1e-6   # rule fixed before any fit: >= 1.2 x the deepest penetration the simulator itself produces at rest or along the clean truth rollouts, one significant digit
    out["assessment"]=dict(configured_tolerance_m=tol,simulator_rest_penetration_m=rest_pen,truth_rollout_min_clearance_m=roll_min,simulator_penetration_m=sim_pen,tolerance_at_or_above_rest_penetration=bool(tol>=rest_pen-1e-12),tolerance_at_or_above_simulator_penetration=ok,
        recommended_minimum_m=rec_min,recommendation_rule="1.2 x max(static-rest penetration, -min clearance along the clean truth rollouts), rounded to one significant digit; chosen from these physics checks, never from a fit outcome",
        truth_starts_admissible=bool(all(truth[m]["clearance_m"]>=-tol for m in truth)),floor_probe_max_deviation_m=float(max(abs(p["deviation_m"]) for p in probes)),walls_detected=bool(all(w["wall"] is not None for w in walls.values())),
        wall_distances_m={k:(w["wall"] or {}).get("distance_m") for k,w in walls.items()},first_negative_clearances_m=out["wall_probes"]["first_negative_clearances_m"],
        verdict=(f"consistent: the tolerance {tol:g} m is at or above the deepest penetration the simulator itself produces ({sim_pen:.2e} m: rest {rest_pen:.2e}, truth rollouts {-roll_min:.2e}) and the truth starts are admissible; it remains {cfg['contact_penetration_tolerance_m']/tol:.0f}x below the legacy allowance" if ok else
            f"tolerance {tol:g} m is BELOW the deepest penetration the simulator itself produces ({sim_pen:.2e} m: rest {rest_pen:.2e}, truth rollouts {-roll_min:.2e}): the simulator's own resting / sliding states would be rejected as starts; a value >= {rec_min:g} is needed (not adjusted here)"),
        note="the tolerance is a configured assumption judged by these physics checks before any fit; it is never widened from a fit outcome")
    out["seconds"]=time.perf_counter()-t_all;return json.loads(json.dumps(out,default=float))

# ----------------------------------------------------------------------------- correction_model (step 2): full13 vs rigid_clock7 on the same combined draw, EKI + CEM, friction profiles
def model_settings(s):
    """Resolved `correction_model` section: tray-correction models on the SAME combined-error draw of both motions (full13 = rigid 6 + clock + drift 6, rigid_clock7 = the drift block off;
    the data contain drift, so the 7-parameter model is intentionally misspecified), EKI primary + CEM control (recipes from `fit`, dimension rules checked for every model), friction
    profiles (fixed mu grid inside the EXISTING bounds; nuisance coordinates re-optimized with profile.fit from the joint fit's nuisance values by default) and signature-based reuse
    of latent_start fits (identical objective for the full model at the same draw)."""
    if "correction_model" not in s:raise SystemExit("config has no `correction_model` section")
    M=dict(s["correction_model"]);j=joint_settings(s);tol=latent_tolerance(s,"correction_model")
    models={k:dict(drift=bool(val["drift"])) for k,val in (M.get("models") or {"full13":{"drift":True},"rigid_clock7":{"drift":False}}).items()}
    methods=list(M.get("methods",["eki","cem"]));motions=list(M.get("motions",list(s["motions"])));bad=[m for m in methods if m not in JOINT_METHODS]+[m for m in motions if m not in s["motions"]]
    if bad or M["scenario"] not in s["scenarios"]:raise SystemExit(f"correction_model: unknown methods / motions {bad} or scenario {M['scenario']}")
    params={};f=M["fit"]
    for name,spec in models.items():
        tu=dict(j["tray_uncertainty"]);tu["drift"]=dict(tu.get("drift") or {},enabled=spec["drift"]);n=13+v.tray_correction_layout(dict(tray_uncertainty=tu,support=dict(kind="moving_tray")))["size"];params[name]=n
        if "cem" in methods and int(np.ceil(float(f["cem"]["population_size"])*float(f["cem"]["elite_fraction"])))<=n:raise SystemExit(f"correction_model.fit.cem: elites must exceed the {n} parameters of {name}")
        if "eki" in methods and int(f["eki"]["ensemble_size"])<=n:raise SystemExit(f"correction_model.fit.eki: ensemble_size must exceed the {n} parameters of {name}")
    pf=dict(dict(points=5,grid="bounds",method="eki",start="fitted"),**(M.get("profile") or {}));lo,hi=[float(b) for b in s["friction"]["bounds"]];k=int(pf["points"])
    pf["grid_values"]=[float(x) for x in (np.linspace(lo,hi,k) if pf["grid"]=="bounds" else np.linspace(lo,hi,k+2)[1:-1])]
    if pf["method"] not in methods or pf["start"] not in ("fitted","observed") or "fit" not in pf:raise SystemExit("correction_model.profile needs method (one of the fitted methods), start (fitted / observed) and fit")
    if pf["method"]=="eki" and int(pf["fit"]["eki"]["ensemble_size"])<=max(params.values())-1:raise SystemExit(f"correction_model.profile.fit.eki: ensemble_size must exceed the {max(params.values())-1} nuisance parameters")
    M.update(section="correction_model",tolerance=tol,models=models,methods=methods,motions=motions,draw=int(M["draw"]),parameters=params,profile=pf,
        objective=dict(initial_state_bounds=j["initial_state_bounds"],tray_uncertainty=j["tray_uncertainty"],min_start_clearance_m=j["min_start_clearance_m"],latent_start_penetration_tolerance_m=tol),
        reuse=dict(dict(enabled=True,source="latent_start",cost_tolerance=1e-6,start_tolerance=1e-9),**(M.get("reuse") or {})),start_feasibility=feasibility_settings(M))
    return M

def model_jobs(s,cfg,M,results=None):
    """Phase A: motions x models x methods joint fits (with signature). Phase B (needs results): profile points of every finished profile-method fit (grid values inside the friction bounds)."""
    motions=list(s["motions"]);sd=int(M["fit"]["seed"]);d=M["draw"];jobs=[];pf=M["profile"]
    for m in M["motions"]:
        for name,spec in M["models"].items():
            c=objective_cfg(s,cfg,drift=spec["drift"],tolerance=M["tolerance"]);key=["sens",motions.index(m),d];base=f"correction_model/{m}/draw{d:02d}/{name}";case=f"{m}/draw{d:02d}"
            for meth in M["methods"]:jobs.append(dict(kind="model_fit",id=f"{base}/{meth}",case=case,motion=m,motion_index=motions.index(m),scenario=M["scenario"],draw=d,model=name,drift=spec["drift"],parameters=M["parameters"][name],method=meth,schedule="joint",optimizer_seed=sd,dataset_key=key,
                signature=case_signature(s,c,M["fit"],meth,"joint",key,sd,M["objective"]["min_start_clearance_m"])))
            r=((results or {}).get("jobs") or {}).get(f"{base}/{pf['method']}")
            if r and r["fit"]["status"]=="done":
                for k,mu in enumerate(pf["grid_values"]):jobs.append(dict(kind="model_profile",id=f"{base}/profile/mu{k:02d}",case=case,motion=m,motion_index=motions.index(m),scenario=M["scenario"],draw=d,model=name,drift=spec["drift"],method=pf["method"],optimizer_seed=int(pf["fit"]["seed"]),dataset_key=key,
                    fit_id=f"{base}/{pf['method']}",point=k,mu_fixed=float(mu),fit_theta=r["fit"]["theta"],fit_cost=r["fit"]["cost"],fit_mu=r["fit"]["mu"]))
    return jobs

def run_model_fit_job(job):
    s,cfg=W["s"],W["cfg"];M=model_settings(s);truth=W["truth"][job["motion"]];mu0=float(s["true_friction"]);t0=time.perf_counter();out={k:val for k,val in job.items() if k!="signature"}
    rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],tuple(job["dataset_key"]));c=objective_cfg(s,cfg,drift=job["drift"],tolerance=M["tolerance"]);tol=v.start_tolerance(c)
    r,st,cvec,bounds,guesses,lay=fit_case(c,rec,job["method"],job["optimizer_seed"],M["fit"],M["objective"]["min_start_clearance_m"],(s.get("_reuse") or {}).get(job["id"]),M["reuse"],feasibility=M["start_feasibility"]);out.update(r)
    out.update(draw=draw,support_samples=int(len(rec["tray_t"])),signature=job["signature"],injected_within_bounds=within_bounds(draw,lay),start_tolerance_m=tol,tray_layout=dict(size=lay["size"],names=lay["names"],drift=lay["drift"]),
        dataset=f"sensitivity/{job['motion']}/{job['scenario']}/{job['draw']:02d} (paired realization of the default mode, rng key {tuple(job['dataset_key'])})")
    if out["fit"]["status"]=="done":out["posthoc"]=posthoc(c,v.corrected_tray_record(c,rec,cvec,lay),out["fit"]["mu"],st,truth,mu0,cvec,lay,draw,tol)
    out["known_feasible"]=dict(known_feasible(c,rec,guesses,bounds,lay,truth,draw,mu0,tol,out["fit"]["cost"] if out["fit"]["status"]=="done" else None),point="true mu / true state / injected correction restricted to this model's blocks (the no-drift model's point omits the injected drift: a reference, not the generating point)")
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def run_profile_job(job):
    """One profile point: friction FIXED at the grid value, every nuisance coordinate (12 states + correction) re-optimized with profile.fit through the same objective; start = the joint
    fit's nuisance coordinates (an estimator output) or the observed start. The start's own objective value is one diagnostic residual call outside the profile budget."""
    s,cfg=W["s"],W["cfg"];M=model_settings(s);truth=W["truth"][job["motion"]];mu0=float(s["true_friction"]);t0=time.perf_counter();out=dict(job);pf=M["profile"]
    rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],tuple(job["dataset_key"]));c=objective_cfg(s,cfg,drift=job["drift"],tolerance=M["tolerance"]);tol=v.start_tolerance(c);lay=v.tray_correction_layout(c);_,bounds,guesses=v.layout(c,[rec])
    try:
        if pf["start"]=="fitted":theta0=np.array(job["fit_theta"],float);src="nuisance coordinates of the joint fit (an estimator output), friction replaced by the grid value"
        else:theta0,_,_,info=seed_start(c,rec,M["objective"]["min_start_clearance_m"]);src="observed start (first pose, finite differences, zero correction, minimal lift)";out["start"]=info
        theta0[0]=float(job["mu_fixed"]);lo,hi=bounds
        if not lo[0]<=theta0[0]<=hi[0]:raise ValueError("grid value outside the friction bounds")
        r0=np.asarray(v.residual_factory(c,[rec],guesses)(theta0),float);nc=lay["size"]
        out["start_cost"]=None if np.all(r0==v.REJECTED) else dict(cost=.5*float(r0@r0),cost_data=.5*float(r0[:len(r0)-nc]@r0[:len(r0)-nc]),cost_prior=.5*float(r0[len(r0)-nc:]@r0[len(r0)-nc:]),note="one diagnostic residual call outside the profile budget")
        f,th=fit_subset(c,rec,guesses,theta0,bounds,np.arange(1,len(theta0)),pf["method"],pf["fit"]["seed"],pf["fit"]);out.update(start_source=src,fit=f)
        if f["status"]=="done":st=v.unpack(th,guesses)[1][0];cvec=v.split_tray_correction(th,guesses,lay);out["posthoc"]=posthoc(c,v.corrected_tray_record(c,rec,cvec,lay),float(job["mu_fixed"]),st,truth,mu0,cvec,lay,draw,tol)
    except Exception as error:out["fit"]=dict(failed_fit(pf["method"],pf["fit"]["seed"],f"profile point failed: {error!r}"),free_parameters=None)
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def summarize_models(s,cfg,results,truth,version,M,ran=()):
    R=results["jobs"];jobs=model_jobs(s,cfg,M,results);mu0=float(s["true_friction"]);rows=[];profiles={};st=lambda x:dict(n=len(x),mean=float(np.mean(x)),max=float(np.max(x))) if len(x) else None
    for job in jobs:
        r=R.get(job["id"])
        if job["kind"]=="model_fit":
            row={k:job[k] for k in ("id","case","motion","draw","model","drift","parameters","method")};row.update(completed=r is not None,status="missing",reused=False)
            if r:
                f=r["fit"];ph=r.get("posthoc") or {};ise=ph.get("initial_state_error") or {};kf=r.get("known_feasible") or {};tce=ph.get("tray_correction_error") or {};tray=f.get("tray") or {}
                row.update(status=f["status"],reused=bool(f.get("reused")),reuse_reason=(r.get("reuse") or {}).get("reason"),mu=f["mu"],mu_error=ph.get("mu_error"),cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),evaluations=f["evaluations"],rejected_calls=f.get("rejected_calls"),seconds=f["seconds"],message=f["message"],
                    bound_hit_mu=f.get("bound_hit_mu"),state_bound_hits=f.get("state_bound_hits"),tray_bound_hits=tray.get("bound_hits"),start_lift_mm=(r.get("start") or {}).get("lift_mm"),start_error=(r.get("start") or {}).get("error"),start_clearance_fitted_support_m=ph.get("start_clearance_fitted_support_m"),start_physical=ph.get("start_physical"),start_admissible=ph.get("start_admissible"),
                    start_position_error_mm=ise.get("position_mm"),start_rotation_error_deg=ise.get("rotation_deg"),start_linear_velocity_error_m_s=ise.get("linear_velocity_m_s"),start_angular_velocity_error_rad_s=ise.get("angular_velocity_rad_s"),
                    trajectory_rmse_mm_true_support=(ph.get("trajectory_true_support") or {}).get("rmse_position_mm"),trajectory_rmse_mm_fitted_support=(ph.get("trajectory_fitted_support") or {}).get("rmse_position_mm"),
                    tray_estimate={k:tray.get(k) for k in ("bias_translation_m","bias_rotation_deg","clock_s","drift_translation_m","drift_rotation_deg","whitened","prior_cost") if k in tray},tray_error_whitened=tce.get("whitened"),tray_error_whitened_rms=tce.get("rms_whitened"),injected=r.get("draw"),
                    known_feasible_cost=kf.get("cost"),known_feasible_gap=kf.get("gap"),known_feasible_note=kf.get("note"),injected_within_bounds=r.get("injected_within_bounds"),ensemble=f.get("ensemble"))
            rows.append(row)
        else:
            key=f"{job['motion']}/{job['model']}";p=profiles.setdefault(key,dict(motion=job["motion"],model=job["model"],method=job["method"],fit_id=job["fit_id"],fit_mu=job["fit_mu"],fit_cost=job["fit_cost"],start=M["profile"]["start"],points=[]))
            pt=dict(point=job["point"],mu=job["mu_fixed"],completed=r is not None,status="missing")
            if r:
                f=r["fit"];pt.update(status=f["status"],cost=f.get("cost"),cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),delta_cost_vs_fit=None if f.get("cost") is None else f["cost"]-job["fit_cost"],evaluations=f.get("evaluations"),rejected_calls=f.get("rejected_calls"),seconds=f.get("seconds"),bound_hits=f.get("bound_hits"),
                    start_cost=(r.get("start_cost") or {}).get("cost"),trajectory_rmse_mm_true_support=((r.get("posthoc") or {}).get("trajectory_true_support") or {}).get("rmse_position_mm"),start_position_error_mm=((r.get("posthoc") or {}).get("initial_state_error") or {}).get("position_mm"),ensemble=f.get("ensemble"),message=f.get("message"))
            p["points"].append(pt)
    for p in profiles.values():
        done=[q for q in p["points"] if q["status"]=="done"];cand=done+([dict(point="fit",mu=p["fit_mu"],cost=p["fit_cost"])] if p["fit_cost"] is not None else [])
        p.update(requested=len(M["profile"]["grid_values"]),done=len(done),failed=sum(q["status"]=="failed" for q in p["points"]),missing=sum(not q["completed"] for q in p["points"]),lowest=min(cand,key=lambda q:q["cost"]) if cand else None,
            points_below_fit=[q["mu"] for q in done if q["delta_cost_vs_fit"] is not None and q["delta_cost_vs_fit"]<0],
            note="each point is the LOWEST objective found by a budgeted local re-optimization of the nuisance coordinates at the fixed friction: a local UPPER BOUND of the profile objective there. A point below the fit's own cost exposes the fit's optimizer shortfall. The curve defines no confidence interval (assumed weights and priors, local search).")
    comparison=[];names=list(M["models"])
    for m in M["motions"]:
        for meth in M["methods"]:
            by={row["model"]:row for row in rows if row["motion"]==m and row["method"]==meth}
            if len(names)==2 and all(by.get(n,{}).get("status")=="done" for n in names):
                a,b=by[names[0]],by[names[1]]
                comparison.append(dict(motion=m,method=meth,models={n:{k:by[n].get(k) for k in ("mu","mu_error","cost","cost_data","cost_prior","parameters","start_position_error_mm","trajectory_rmse_mm_true_support","tray_error_whitened_rms","reused")} for n in names},
                    data_cost_difference=dict(order=f"{names[1]} - {names[0]}",value=b["cost_data"]-a["cost_data"]),parameter_difference=a["parameters"]-b["parameters"],abs_mu_error_difference=dict(order=f"{names[1]} - {names[0]}",value=None if None in (a["mu_error"],b["mu_error"]) else abs(b["mu_error"])-abs(a["mu_error"])),
                    drift_estimate_full=dict(translation_m=a["tray_estimate"].get("drift_translation_m"),rotation_deg=a["tray_estimate"].get("drift_rotation_deg"),whitened=(a["tray_estimate"].get("whitened") or [])[7:]) if a["drift"] else None,
                    note="one realization per motion: a point comparison with intentional misspecification of the no-drift model (the data contain drift); no model-selection claim"))
    done_n=sum(1 for job in jobs if job["id"] in R);fresh=[r for r in rows if r["completed"] and not r["reused"]];prof_recs=[R[j["id"]] for j in jobs if j["kind"]=="model_profile" and j["id"] in R]
    timing=dict(jobs_run_this_run=list(ran),fit_seconds_fresh=st([r["seconds"] for r in fresh]),fit_seconds_fresh_total=float(sum(r["seconds"] for r in fresh)),profile_seconds=st([p["fit"]["seconds"] for p in prof_recs if p.get("fit")]),profile_seconds_total=float(sum(p["fit"]["seconds"] for p in prof_recs if p.get("fit"))),
        residual_calls=int(sum((R[j["id"]].get("fit") or {}).get("residual_calls") or 0 for j in jobs if j["id"] in R)),note="reused fits keep their original seconds in the row but are excluded from the timing aggregates")
    lay_full=v.tray_correction_layout(objective_cfg(s,cfg,tolerance=M["tolerance"]));flags={c:dict(injected_within_bounds=r.get("injected_within_bounds")) for c in dict.fromkeys(j["case"] for j in jobs) for r in [next((R[j["id"]] for j in jobs if j["case"]==c and j["id"] in R),None)] if r}
    return dict(study="CORRECTION MODEL (step 2): full 13-parameter tray correction (rigid 6 + clock + drift 6) vs rigid 6 + clock on the same combined-error draw of both motions (drift present in the data: the 7-parameter model is intentionally misspecified); EKI primary, CEM control; friction profiles = local upper bounds",
        section="correction_model",status="complete" if done_n==len(jobs) else f"partial ({done_n}/{len(jobs)} listed jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,draw=M["draw"],scenario=M["scenario"],motions=M["motions"],models=M["models"],parameters=M["parameters"],methods=M["methods"],fit=M["fit"],
        profile={k:M["profile"][k] for k in ("points","grid","grid_values","method","start","fit")},objective=M["objective"],start_tolerance_m=M["tolerance"],reuse=dict(policy=M["reuse"],verification={k:R[k]["reuse"] for k in R if (R[k].get("reuse") or {}).get("eligible")}),
        generator=dict(kind="gaussian (the legacy paired datasets of the default mode, retained and flagged per case)",tail=gaussian_tail(float(lay_full["bound_sigmas"]),lay_full["size"]),flags=flags),friction=dict(true=mu0,search=cfg["friction"]),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")}),error_model=s["error_model"],data_seed_root=s["seed"],
        truth=truth_summary(truth),rows=rows,profiles=profiles,comparison=comparison,timing=timing,
        interpretation=["Both models see the SAME noisy data (box noise + rigid bias + drift + clock injected); the rigid + clock model cannot represent the injected drift, so its residual absorbs it: misspecification is the test, not a mistake.",
            "A real tray correction should stay low-dimensional (one alignment + one clock); the drift block is justified only if independently supported, which this synthetic point comparison cannot establish (one draw per motion, one seed).",
            "Profile points are local upper bounds of the profile objective at fixed friction (budgeted nuisance re-optimization from the fit's nuisance values); they are NOT a likelihood profile and define NO confidence interval; the assumed weights and priors fix the objective's scale.",
            "The Gaussian generator can place an injected component outside the +- bound_sigmas box (tail probability reported); such datasets are flagged, their bounds are never widened on the truth; the latent_bootstrap mode uses an explicit truncated generator instead.",
            "Truth enters generation and the post-hoc error columns only; starts are observed (first pose, finite differences, minimal lift) under the latent-start tolerance; rejections and failures are counted, never dropped."])

def plot_models(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt;from matplotlib.lines import Line2D
    rows=summary["rows"];models=list(summary["models"]);methods=summary["methods"];motions=summary["motions"];mu0=s["true_friction"];color={"eki":"#eb6834","cem":"#2a78d6"};marker={models[0]:"o",models[-1]:"s"} if models else {}
    fig,axes=plt.subplots(1,3,figsize=(16,4.6));cols=[(m,n) for m in motions for n in models]
    for ax,(key,lab) in zip(axes[:2],(("mu","estimated friction"),("cost_data","data cost (prior cost hatched on top)"))):
        for i,(m,n) in enumerate(cols):
            for k,meth in enumerate(methods):
                r=next((r for r in rows if r["motion"]==m and r["model"]==n and r["method"]==meth),None);x=i+(k-(len(methods)-1)/2)*.22
                if r is None or r.get(key) is None:ax.text(x,.02,"failed" if r and r["status"]=="failed" else "missing",rotation=90,fontsize=7,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform());continue
                if key=="mu":ax.scatter(x,r["mu"],s=46,marker=marker.get(n,"^"),color=color.get(meth,"#52514e"),zorder=3)
                else:ax.bar(x,r["cost_data"],.2,color=color.get(meth,"#52514e"),lw=0);ax.bar(x,r["cost_prior"] or 0,.2,bottom=r["cost_data"],color=color.get(meth,"#52514e"),alpha=.35,hatch="//",lw=0)
        if key=="mu":ax.axhline(mu0,color="#52514e",ls="--",lw=1);ax.set_ylim(s["friction"]["bounds"])
        ax.set_xticks(range(len(cols)));ax.set_xticklabels([f"{m}\n{n}" for m,n in cols],fontsize=7.5);ax.set_ylabel(lab,fontsize=9);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax=axes[2];ls={models[0]:"-",models[-1]:":"} if models else {}
    for key,p in summary["profiles"].items():
        pts=sorted([q for q in p["points"] if q["status"]=="done"],key=lambda q:q["mu"]);c="#eb6834" if p["motion"]==motions[0] else "#2a78d6"
        if pts:ax.plot([q["mu"] for q in pts],[q["cost"] for q in pts],ls.get(p["model"],"--"),marker=marker.get(p["model"],"^"),ms=4,color=c,lw=1.3,label=key)
        if p["fit_cost"] is not None and p["fit_mu"] is not None:ax.scatter(p["fit_mu"],p["fit_cost"],marker="*",s=90,color=c,edgecolor="#0b0b0b",zorder=4)
    ax.axvline(mu0,color="#52514e",ls="--",lw=1);ax.set_xlabel("fixed friction (profile grid inside the bounds)");ax.set_ylabel("lowest objective found (local upper bound; star = joint fit)",fontsize=9);ax.grid(alpha=.25);ax.spines[["top","right"]].set_visible(False)
    if summary["profiles"]:ax.legend(fontsize=7,frameon=False)
    axes[0].legend(handles=[Line2D([],[],marker="o",ls="",color=color[m],label=m) for m in methods if m in color]+[Line2D([],[],marker=marker[n],ls="",color="#52514e",label=n) for n in models]+[Line2D([],[],ls="--",color="#52514e",label=f"true friction {mu0}")],fontsize=7,frameon=False,loc="upper left")
    fig.suptitle(f"correction_model (draw {summary['draw']}, {summary['scenario']} errors, budget {summary['fit']['max_evaluations']}, start tolerance {summary['start_tolerance_m']:g} m): {' vs '.join(models)}; one realization per motion, profiles are local upper bounds, not intervals",fontsize=9);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ----------------------------------------------------------------------------- latent_bootstrap (step 4): joint latent parametric bootstrap pilot at the FITTED latent box / support
def bootstrap_settings(s):
    """Resolved `latent_bootstrap` section: outer datasets from the NEW seed stream ("lboot", k) with the chosen error generator, adaptive EKI point fit per dataset (the generating centre) and
    CEM point controls, replicates = box noise + tray registration errors re-injected at the fitted latent trajectory / support, every parameter refitted from the replicate's own
    observations. error_generator truncated (default) draws every tray component inside +- bound_sigmas (chosen before any outcome); gaussian keeps the unbounded legacy generator."""
    if "latent_bootstrap" not in s:raise SystemExit("config has no `latent_bootstrap` section")
    B=dict(s["latent_bootstrap"]);j=joint_settings(s);tol=latent_tolerance(s,"latent_bootstrap")
    if B["motion"] not in s["motions"] or B["scenario"] not in s["scenarios"]:raise SystemExit(f"latent_bootstrap: unknown motion {B['motion']} or scenario {B['scenario']}")
    drift=bool(B.get("drift",True));tu=dict(j["tray_uncertainty"]);tu["drift"]=dict(tu.get("drift") or {},enabled=drift);lay=v.tray_correction_layout(dict(tray_uncertainty=tu,support=dict(kind="moving_tray")));n=13+lay["size"]
    point=dict(dict(method="eki"),**(B.get("point") or {}));controls=[m for m in B.get("controls",["cem"]) if m!=point["method"]];rep=B.get("replicate_method",point["method"]);used={point["method"],rep,*controls};f=B["fit"]
    if any(m not in JOINT_METHODS for m in used):raise SystemExit(f"latent_bootstrap: methods must be eki / cem, got {used}")
    if "cem" in used and int(np.ceil(float(f["cem"]["population_size"])*float(f["cem"]["elite_fraction"])))<=n:raise SystemExit(f"latent_bootstrap.fit.cem: elites must exceed the {n} parameters")
    if "eki" in used and int(f["eki"]["ensemble_size"])<=n:raise SystemExit(f"latent_bootstrap.fit.eki: ensemble_size must exceed the {n} parameters")
    gen=B.get("error_generator","truncated");k=float(tu.get("bound_sigmas",3));level=float(B["level"]);start=B.get("start","observed")
    if gen not in ("truncated","gaussian") or start not in ("observed","warm") or not 0<level<1:raise SystemExit("latent_bootstrap: error_generator truncated / gaussian, start observed / warm, 0 < level < 1")
    B.update(section="latent_bootstrap",tolerance=tol,drift=drift,parameters=n,point=point,controls=controls,replicate_method=rep,error_generator=gen,truncate=k if gen=="truncated" else None,tail=gaussian_tail(k,lay["size"]),start=start,
        outer_datasets=int(B["outer_datasets"]),replicates=int(B["replicates"]),level=level,objective=dict(initial_state_bounds=j["initial_state_bounds"],tray_uncertainty=tu,min_start_clearance_m=j["min_start_clearance_m"],latent_start_penetration_tolerance_m=tol),reuse=dict(dict(enabled=False),**(B.get("reuse") or {})),
        start_feasibility=feasibility_settings(B))
    return B

def bootstrap_jobs(s,cfg,B,results=None):
    """Phase A: per outer dataset the point fit (point.method) and the controls. Phase B (needs results): the replicates of every outer dataset whose point fit finished with an admissible
    generating start (the centre travels inside the job)."""
    motions=list(s["motions"]);mi=motions.index(B["motion"]);sd=int(B["fit"]["seed"]);c=objective_cfg(s,cfg,drift=B["drift"],tolerance=B["tolerance"]);jobs=[]
    for k in range(B["outer_datasets"]):
        key=["lboot",k];base=f"latent_bootstrap/outer{k:02d}"
        for meth in [B["point"]["method"]]+B["controls"]:jobs.append(dict(kind="boot_point",id=f"{base}/point/{meth}",outer=k,motion=B["motion"],motion_index=mi,scenario=B["scenario"],method=meth,schedule="joint",optimizer_seed=sd,dataset_key=key,role="point" if meth==B["point"]["method"] else "control",
            signature=case_signature(s,c,B["fit"],meth,"joint",key,sd,B["objective"]["min_start_clearance_m"])))
        r=((results or {}).get("jobs") or {}).get(f"{base}/point/{B['point']['method']}")
        if r and r["fit"]["status"]=="done" and (r.get("centre") or {}).get("generating_start_admissible"):
            for b in range(B["replicates"]):jobs.append(dict(kind="boot_replicate",id=f"{base}/replicate{b:02d}",outer=k,replicate=b,motion=B["motion"],motion_index=mi,scenario=B["scenario"],method=B["replicate_method"],schedule="joint",optimizer_seed=sd,point_id=f"{base}/point/{B['point']['method']}",centre=r["centre"]))
    return jobs

def run_boot_point_job(job):
    s,cfg=W["s"],W["cfg"];B=bootstrap_settings(s);truth=W["truth"][job["motion"]];mu0=float(s["true_friction"]);t0=time.perf_counter();out={k:val for k,val in job.items() if k!="signature"}
    rec,draw=dataset(s,cfg,truth,s["scenarios"][job["scenario"]],tuple(job["dataset_key"]),B["truncate"]);c=objective_cfg(s,cfg,drift=B["drift"],tolerance=B["tolerance"]);tol=v.start_tolerance(c)
    r,st,cvec,bounds,guesses,lay=fit_case(c,rec,job["method"],job["optimizer_seed"],B["fit"],B["objective"]["min_start_clearance_m"],feasibility=B["start_feasibility"]);out.update(r)
    out.update(draw=draw,support_samples=int(len(rec["tray_t"])),signature=job["signature"],injected_within_bounds=within_bounds(draw,lay),start_tolerance_m=tol,generator=B["error_generator"],dataset=f"outer dataset {job['outer']} (rng key {tuple(job['dataset_key'])}, {B['error_generator']} generator)")
    if out["fit"]["status"]=="done":
        f=out["fit"];rec_fit=v.corrected_tray_record(c,rec,cvec,lay);out["posthoc"]=posthoc(c,rec_fit,f["mu"],st,truth,mu0,cvec,lay,draw,tol)
        if job["role"]=="point":   # generating centre of the replicates: the fitted latent support and the latent box prediction from the fitted state at the fitted friction (estimator outputs, never the truth)
            times,qs=v.predict(c,rec_fit,f["mu"],st);pc,Rc=v.sample(times,qs,rec_fit["times"]);clear=float(v.initial_clearance(c,rec_fit,st));span=float(rec_fit["times"][-1])
            out["centre"]=dict(mu=f["mu"],theta=f["theta"],state=dict(position=st["position"].tolist(),quaternion=st["quaternion"].tolist(),linear_velocity=st["linear_velocity"].tolist(),angular_velocity=st["angular_velocity"].tolist()),times=rec_fit["times"].tolist(),positions=pc.tolist(),quaternions=Rc.as_quat().tolist(),
                tray_t=rec_fit["tray_t"].tolist(),tray_poses=rec_fit["tray_poses"].tolist(),tray_correction=cvec.tolist(),generating_start_clearance_m=clear,generating_start_admissible=bool(clear>=-tol),generating_start_physical=bool(clear>=0.),
                phase=dict(reference_time_s=lay["reference_time_s"],drift_duration_s=lay["drift_duration_s"],observed_span_s=span,consistent=bool((not lay["drift"]) or (float(lay["reference_time_s"])==0. and abs(float(lay["drift_duration_s"])-span)<1e-9)),
                    note="replicate drift phase = clip(new observed label / span) in perturb_support; the estimator's corrected_tray_record uses clip((t_obs - reference) / duration): identical convention when reference 0 and duration = span"),
                note="latent box trajectory = rollout of the fitted state at the fitted friction on the fitted latent support (corrected observed samples); replicates re-inject box noise and tray errors here")
    out["known_feasible"]=known_feasible(c,rec,guesses,bounds,lay,truth,draw,mu0,tol,out["fit"]["cost"] if out["fit"]["status"]=="done" else None)
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def run_boot_replicate_job(job):
    """One replicate: box noise (rng lboot/outer/boot/b/0) on the centre's latent trajectory and tray registration errors (rng .../1, chosen generator) on the centre's latent support
    samples (clock shifts the labels, drift phase from the new labels), then EVERY parameter refitted from the replicate's own observations (observed start) or a warm start; post-hoc
    errors are against the CENTRE (the replicate's generating truth), the injected errors against the fitted correction."""
    s,cfg=W["s"],W["cfg"];B=bootstrap_settings(s);ce=job["centre"];e=s["error_model"];t0=time.perf_counter();out={k:val for k,val in job.items() if k!="centre"}
    c=objective_cfg(s,cfg,drift=B["drift"],tolerance=B["tolerance"]);tol=v.start_tolerance(c);lay=v.tray_correction_layout(c);times=np.asarray(ce["times"],float);span=float(times[-1]);tt=np.asarray(ce["tray_t"],float);P=np.asarray(ce["tray_poses"],float)
    pb,qb=noisy_box(rng(s,"lboot",job["outer"],"boot",job["replicate"],0),e,np.asarray(ce["positions"],float),np.asarray(ce["quaternions"],float))
    try:tt2,P2,inj=perturb_support(rng(s,"lboot",job["outer"],"boot",job["replicate"],1),e,s["scenarios"][job["scenario"]],tt,span,sampled_latent(tt,P,span),B["truncate"])
    except ValueError as error:out.update(fit=failed_fit(job["method"],job["optimizer_seed"],f"replicate support invalid: {error}"),start=dict(status="failed",error=str(error)));out["seconds"]=time.perf_counter()-t0;return out
    r2=record(cfg,job["motion"],times,pb,qb,tt2,P2);out.update(injected=inj,injected_within_bounds=within_bounds(inj,lay),support_samples=int(len(tt2)),start_tolerance_m=tol,generator=B["error_generator"])
    if B["start"]=="warm":
        try:x0,bounds,guesses,start=warm_start(c,r2,float(ce["mu"]),{k:np.asarray(val,float) for k,val in ce["state"].items()},B["objective"]["min_start_clearance_m"]);out["start"]=dict(start,status="ok")
        except ValueError as error:out.update(start=dict(status="failed",error=str(error)),fit=failed_fit(job["method"],job["optimizer_seed"],f"no feasible warm start: {error}"));out["seconds"]=time.perf_counter()-t0;return out
        try:f,st,cvec=joint_fit(c,r2,x0,bounds,guesses,job["method"],job["optimizer_seed"],B["fit"]);f["reused"]=False
        except Exception as error:f,st,cvec=failed_fit(job["method"],job["optimizer_seed"],f"fit raised {error!r}"),None,None
        out["fit"]=f
    else:r,st,cvec,bounds,guesses,lay=fit_case(c,r2,job["method"],job["optimizer_seed"],B["fit"],B["objective"]["min_start_clearance_m"],feasibility=B["start_feasibility"]);out.update(r)
    if out["fit"]["status"]=="done":
        centre_truth=dict(name=job["motion"],t=times,p=np.asarray(ce["positions"],float),q=np.asarray(ce["quaternions"],float),tray_t=tt,tray_poses=P,state={k:np.asarray(val,float) for k,val in ce["state"].items()})
        out["vs_centre"]=posthoc(c,v.corrected_tray_record(c,r2,cvec,lay),out["fit"]["mu"],st,centre_truth,float(ce["mu"]),cvec,lay,inj,tol)
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def summarize_bootstrap(s,cfg,results,truth,version,B,ran=()):
    from scipy.stats import binomtest
    R=results["jobs"];jobs=bootstrap_jobs(s,cfg,B,results);mu0=float(s["true_friction"]);level=B["level"];N=B["replicates"];outers=[];st=lambda x:dict(n=len(x),mean=float(np.mean(x)),min=float(np.min(x)),max=float(np.max(x))) if len(x) else None
    for k in range(B["outer_datasets"]):
        base=f"latent_bootstrap/outer{k:02d}";pid=f"{base}/point/{B['point']['method']}";r=R.get(pid);o=dict(outer=k,point_id=pid,completed=r is not None,point_status="missing",point=None,controls={},replicates=None)
        if r:
            f=r["fit"];ph=r.get("posthoc") or {};ce=r.get("centre") or {}
            o.update(point=f["mu"],point_status=f["status"],point_mu_error=ph.get("mu_error"),point_cost=f["cost"],point_cost_data=f.get("cost_data"),point_cost_prior=f.get("cost_prior"),point_evaluations=f["evaluations"],point_rejected_calls=f.get("rejected_calls"),point_seconds=f["seconds"],point_message=f["message"],point_ensemble=f.get("ensemble"),
                point_start_lift_mm=(r.get("start") or {}).get("lift_mm"),point_start_error=(r.get("start") or {}).get("error"),point_start_position_error_mm=(ph.get("initial_state_error") or {}).get("position_mm"),point_trajectory_rmse_mm_true_support=(ph.get("trajectory_true_support") or {}).get("rmse_position_mm"),
                known_feasible_gap=(r.get("known_feasible") or {}).get("gap"),injected_within_bounds=r.get("injected_within_bounds"),draw=r.get("draw"),generating_start={key:ce.get(key) for key in ("generating_start_clearance_m","generating_start_admissible","generating_start_physical","phase")} if ce else None)
        for meth in B["controls"]:
            rc=R.get(f"{base}/point/{meth}");o["controls"][meth]=None if not rc else dict(status=rc["fit"]["status"],mu=rc["fit"]["mu"],mu_error=(rc.get("posthoc") or {}).get("mu_error"),cost=rc["fit"]["cost"],seconds=rc["fit"]["seconds"],rejected_calls=rc["fit"].get("rejected_calls"),mu_minus_point=None if None in (rc["fit"]["mu"],o["point"]) else rc["fit"]["mu"]-o["point"])
        reps=[R.get(f"{base}/replicate{b:02d}") for b in range(N)];got=[x for x in reps if x];done=[x for x in got if x["fit"]["status"]=="done"];est=[x["fit"]["mu"] for x in done];failed=len(got)-len(done);complete=bool(o["point_status"]=="done" and len(got)==N and failed==0)
        ens=[x["fit"]["ensemble"] for x in got if (x.get("fit") or {}).get("ensemble")]
        o["replicates"]=dict(requested=N,returned=len(got),done=len(done),failed=failed,missing=N-len(got),complete=complete,estimates=est,mu_minus_point=[m-o["point"] for m in est] if o["point"] is not None else None,
            bound_hits=dict(mu=int(sum(bool(x["fit"].get("bound_hit_mu")) for x in done)),state=int(sum(x["fit"].get("state_bound_hits") or 0 for x in done)),tray=int(sum((x["fit"].get("tray") or {}).get("bound_hits") or 0 for x in done))),
            start_lift_mm=st([(x.get("start") or {}).get("lift_mm") for x in got if (x.get("start") or {}).get("lift_mm") is not None]),start_failures=int(sum(1 for x in got if (x.get("start") or {}).get("status")=="failed")),rejected_calls_total=int(sum(x["fit"].get("rejected_calls") or 0 for x in got)),
            ensemble=ensemble_aggregate(ens),seconds=st([x["fit"]["seconds"] for x in got]),failure_messages=sorted({x["fit"]["message"] for x in got if x["fit"]["status"]!="done"}),injected_outside_bounds=int(sum(1 for x in got if (x.get("injected_within_bounds") or {}).get("within") is False)),
            vs_centre=dict(mu_error=st([x["vs_centre"]["mu_error"] for x in done if x.get("vs_centre")]),start_position_error_mm=st([x["vs_centre"]["initial_state_error"]["position_mm"] for x in done if x.get("vs_centre")]),tray_error_whitened_rms=st([x["vs_centre"]["tray_correction_error"]["rms_whitened"] for x in done if x.get("vs_centre")])))
        if complete:iv=intervals(est,o["point"],level);o.update(interval=iv,covers_true={key:bool(iv[key][0]<=mu0<=iv[key][1]) for key in ("percentile","basic")},width={key:float(iv[key][1]-iv[key][0]) for key in ("percentile","basic")})
        elif o["completed"]:o["interval_note"]=f"no interval: point {o['point_status']}, {len(got)}/{N} replicates returned, {failed} failed (an incomplete replicate set never yields an interval)"
        outers.append(o)
    n_req=len(outers);cov={}
    for key in ("percentile","basic"):
        comp=[o for o in outers if o.get("interval")];hits=int(sum(o["covers_true"][key] for o in comp));ci=lambda h,n:[float(x) for x in binomtest(h,n).proportion_ci(confidence_level=.95)] if n else None
        cov[key]=dict(nominal_level=level,hits=hits,requested_outer_datasets=n_req,complete_intervals=len(comp),incomplete_or_missing=n_req-len(comp),coverage_over_requested=hits/n_req if n_req else None,ci95_over_requested=ci(hits,n_req),
            coverage_conditional_on_completion=hits/len(comp) if comp else None,ci95_conditional_on_completion=ci(hits,len(comp)),width=st([o["width"][key] for o in comp]),intervals=[o["interval"][key] for o in comp])
    pts=[o for o in outers if o["point_status"]=="done"];ctrl={meth:[o["controls"][meth] for o in outers if (o["controls"].get(meth) or {}).get("status")=="done"] for meth in B["controls"]}
    points=dict(method=B["point"]["method"],done=len(pts),failed=sum(o["point_status"]=="failed" for o in outers),missing=sum(not o["completed"] for o in outers),mu=[o["point"] for o in pts],bias=float(np.mean([o["point_mu_error"] for o in pts])) if pts else None,mae=float(np.mean([abs(o["point_mu_error"]) for o in pts])) if pts else None,
        seconds=st([o["point_seconds"] for o in pts]),ensemble=ensemble_aggregate([o["point_ensemble"] for o in pts if o.get("point_ensemble")]),generating_start_physical=int(sum(bool((o.get("generating_start") or {}).get("generating_start_physical")) for o in pts)),
        controls={meth:dict(done=len(c),mu=[x["mu"] for x in c],bias=float(np.mean([x["mu_error"] for x in c])) if c else None,mae=float(np.mean([abs(x["mu_error"]) for x in c])) if c else None,mu_minus_point=st([x["mu_minus_point"] for x in c if x["mu_minus_point"] is not None]),seconds=st([x["seconds"] for x in c])) for meth,c in ctrl.items()})
    done_n=sum(1 for job in jobs if job["id"] in R);rep_recs=[R[j["id"]] for j in jobs if j["kind"]=="boot_replicate" and j["id"] in R]
    timing=dict(jobs_run_this_run=list(ran),point_fit_seconds_total=float(sum(o["point_seconds"] for o in pts)),control_seconds_total=float(sum(x["seconds"] for c in ctrl.values() for x in c)),replicate_seconds=st([x["fit"]["seconds"] for x in rep_recs]),replicate_seconds_total=float(sum(x["fit"]["seconds"] for x in rep_recs)),
        residual_calls=int(sum((R[j["id"]].get("fit") or {}).get("residual_calls") or 0 for j in jobs if j["id"] in R)))
    return dict(study="LATENT BOOTSTRAP PILOT (step 4): joint latent parametric bootstrap of mu + 12 states + shared tray correction; replicates generated at the FITTED latent box trajectory and FITTED latent support (never the truth), all parameters refitted; truth used post hoc only",
        section="latent_bootstrap",status="complete" if done_n==len(jobs) and all(o["completed"] for o in outers) else f"partial ({done_n}/{len(jobs)} listed jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,motion=B["motion"],scenario=B["scenario"],
        outer_datasets=B["outer_datasets"],replicates=N,nominal_level=level,point=B["point"],controls=B["controls"],replicate_method=B["replicate_method"],start=B["start"],drift=B["drift"],parameters=B["parameters"],fit=B["fit"],objective=B["objective"],start_tolerance_m=B["tolerance"],
        generator=dict(kind=B["error_generator"],truncate_sigmas=B["truncate"],gaussian_tail_if_unbounded=B["tail"],seed_stream="('lboot', outer) for the outer datasets, ('lboot', outer, 'boot', replicate, 0 / 1) for the replicates: never the old coverage stream",
            note="chosen before any outcome: the truncated generator keeps every injected component inside the estimator's bounds (the prior stays Gaussian); the redraw counts are recorded per draw"),
        friction=dict(true=mu0,search=cfg["friction"]),model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry","collision_geometry_sha256","collision_parts")}),
        error_model=s["error_model"],data_seed_root=s["seed"],truth=truth_summary(truth),points=points,coverage=cov,outer=outers,timing=timing,
        interpretation=[f"Each outer dataset: one {B['point']['method'].upper()} point fit (observed start) whose fitted latent state / support / friction define the generating centre; {N} replicates re-inject the error model there and refit EVERY parameter from the replicate's own observations; the synthetic truth enters generation of the outer datasets and the post-hoc coverage columns only.",
            "Intervals (percentile and basic, never clipped to the bounds) are reported only for complete replicate sets; failed / rejected replicates are counted, never dropped; bound hits and EKI first-ensemble collapses are listed per outer dataset.",
            f"Coverage of the true friction over {n_req} outer datasets carries its binomial 95% CI: this pilot cannot establish calibration, it screens for gross miscoverage and failure modes.",
            "The EKI ensemble spread is not used as an uncertainty estimate anywhere; the CEM point fits are same-data point controls of the estimator, not part of any interval.",
            "Generating starts are the fitted latent starts (clearance on the fitted support recorded); replicates are only generated when that start is admissible under the latent-start tolerance; the drift phase convention of generator and estimator is checked and recorded."])

def plot_bootstrap(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    mu0=s["true_friction"];O=summary["outer"];fig,ax=plt.subplots(figsize=(9,.6*len(O)+3.4));lab=set()
    for y,o in enumerate(O):
        if o["point"] is not None:ax.plot(o["point"],y,"o",color="#0b0b0b",ms=5,zorder=4,label=f"{summary['point']['method']} point fit" if "pt" not in lab else None);lab.add("pt")
        for meth,c in (o.get("controls") or {}).items():
            if c and c.get("mu") is not None:ax.plot(c["mu"],y,"x",color="#2a78d6",ms=7,zorder=4,label=f"{meth} point control" if meth not in lab else None);lab.add(meth)
        if o.get("interval"):
            for j,(iv,ls,lw) in enumerate((("percentile","-",2.4),("basic",":",1.6))):ax.plot(o["interval"][iv],[y+(0.1 if j else -0.1)]*2,ls=ls,lw=lw,color="#eb6834",solid_capstyle="butt",label=f"nominal {int(100*summary['nominal_level'])}% {iv}" if iv not in lab else None);lab.add(iv)
        else:ax.text(s["friction"]["bounds"][1],y,o.get("interval_note") or "missing",fontsize=7,color="#52514e",va="center",ha="right")
        rp=o.get("replicates") or {}
        if rp.get("estimates"):ax.scatter(rp["estimates"],np.full(len(rp["estimates"]),y+.28),s=8,color="#eb6834",alpha=.5,zorder=3,label="replicate estimates" if "rep" not in lab else None);lab.add("rep")
    ax.axvline(mu0,color="#52514e",ls="--",lw=1,label=f"true friction {mu0}");ax.set_yticks(range(len(O)));ax.set_yticklabels([f"outer{o['outer']:02d}" for o in O],fontsize=8);ivs=[o["interval"][k] for o in O if o.get("interval") for k in ("percentile","basic")]
    lo=min([s["friction"]["bounds"][0]]+[x[0] for x in ivs]);hi=max([s["friction"]["bounds"][1]]+[x[1] for x in ivs]);ax.set_xlim(lo-.02,hi+.02);ax.set_xlabel("friction (intervals are not clipped to the bounds)");ax.invert_yaxis();ax.grid(axis="x",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.3),ncol=3);cv=summary["coverage"]
    ax.set_title(f"latent_bootstrap pilot ({summary['motion']}, {summary['generator']['kind']} generator, {summary['replicates']} replicates, budget {summary['fit']['max_evaluations']})\n"+", ".join(f"{k} {cv[k]['hits']}/{cv[k]['requested_outer_datasets']} requested ({cv[k]['complete_intervals']} complete)" for k in ("percentile","basic"))+"\nreplicates generated at the FITTED latent box / support; a pilot cannot establish calibration",fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)

# ----------------------------------------------------------------------------- real_transfer (step 3): run4 sliding motions on the finite tray geometry, joint latent fits + frozen-correction prefix transfers
def real_settings(s):
    """Resolved `real_transfer` section: the video_sysid profile (support_models.<profile>.fit: staged run4 observations + convex tray geometry), two accepted sliding motions, models
    corrected (mu + 12 + rigid bias 6 + clock, ASSUMED prior widths given explicitly) and baseline (mu + 12, measured support fixed), the recipes (dimension rules), the transfer protocol
    (prefix rows, state_fit recipe and seeds; friction and the shared correction frozen) and the output folder (relative to this config)."""
    if "real_transfer" not in s:raise SystemExit("config has no `real_transfer` section")
    R=dict(s["real_transfer"]);tol=latent_tolerance(s,"real_transfer")
    models={k:dict(tray_correction=bool(val["tray_correction"])) for k,val in (R.get("models") or {"corrected":{"tray_correction":True},"baseline":{"tray_correction":False}}).items()}
    methods=list(R.get("methods",["eki","cem"]));motions=list(R["motions"])
    if len(motions)<2 or len(set(motions))!=len(motions) or any(m not in JOINT_METHODS for m in methods):raise SystemExit("real_transfer needs >= 2 distinct motions and methods among eki / cem")
    tu=dict(R["tray_uncertainty"]);sg=tu.get("sigma")
    if not isinstance(sg,dict) or any(k not in sg for k in ("translation_m","rotation_rad","clock_s")):raise SystemExit("real_transfer.tray_uncertainty.sigma must give translation_m, rotation_rad and clock_s explicitly (assumed prior widths, not measured accuracy)")
    lay=v.tray_correction_layout(dict(tray_uncertainty=tu,support=dict(kind="moving_tray")));params={k:(13+lay["size"] if spec["tray_correction"] else 13) for k,spec in models.items()};n=max(params.values());f=R["fit"]
    if "cem" in methods and int(np.ceil(float(f["cem"]["population_size"])*float(f["cem"]["elite_fraction"])))<=n:raise SystemExit(f"real_transfer.fit.cem: elites must exceed the {n} parameters")
    if "eki" in methods and int(f["eki"]["ensemble_size"])<=n:raise SystemExit(f"real_transfer.fit.eki: ensemble_size must exceed the {n} parameters")
    T=dict(dict(prefix_rows=3),**(R.get("transfer") or {}));sf=T.get("state_fit") or {}
    if sf.get("optimizer") not in JOINT_METHODS or not sf.get("seeds") or sf.get("optimizer") not in sf:raise SystemExit("real_transfer.transfer.state_fit needs optimizer (eki / cem), seeds and the method's recipe")
    if sf["optimizer"]=="eki" and int(sf["eki"]["ensemble_size"])<=12:raise SystemExit("real_transfer.transfer.state_fit.eki: ensemble_size must exceed the 12 state coordinates")
    if sf[sf["optimizer"]].get("global_indices"):raise SystemExit("real_transfer.transfer.state_fit must not declare global_indices: friction and the correction are frozen")
    R.update(section="real_transfer",tolerance=tol,models=models,methods=methods,motions=motions,tray_uncertainty=tu,tray_layout=dict(size=lay["size"],names=lay["names"],drift=lay["drift"]),parameters=params,min_start_clearance_m=float(R.get("min_start_clearance_m",1e-4)),transfer=T,
        reuse=dict(dict(enabled=False),**(R.get("reuse") or {})),start_feasibility=feasibility_settings(R),_out=str((Path(s["_path"]).parent/str(R["output"])).resolve()))
    return R

def real_cfg(s,R):
    """video_sysid config of the real profile (support_models.<profile>.fit merged over the top level) reduced to the fit model: box, dt, gravity, weights, state bounds, friction bounds,
    support (geometry path resolved, parts hash verified), observations (path + SHA-256), the motions' throw specs, the SysID scripts path and the latent start tolerance. Missing
    inputs are reported as blockers; nothing is written back to the video_sysid config or its outputs."""
    import hashlib
    bc=R.get("base_config",s["base_config"]);path=Path(bc) if Path(bc).is_absolute() else Path(s["_path"]).parent/bc
    if not path.exists():raise SystemExit(f"real_transfer: base config {path} missing")
    base=v.load_config(path);v.apply_profile(base,R["profile"]);missing=[m for m in R["motions"] if m not in base["throws"]]
    if missing:raise SystemExit(f"real_transfer: motions {missing} are not throws of support_models.{R['profile']}.fit")
    obs=v.resolve(base,base["observations"]);geo=v.resolve(base,base["support"]["collision_geometry"]);absent=[str(p) for p in (obs,geo) if not Path(p).exists()]
    if absent:raise SystemExit(f"real_transfer BLOCKER: missing inputs {absent} (stage them first: tray:{R['profile']} / tray_geometry)")
    g=read_collision_parts(geo);want=base["support"].get("collision_geometry_sha256")
    if want and want!=g["parts_sha256"]:raise SystemExit(f"real_transfer: collision geometry hash {g['parts_sha256'][:12]} differs from the frozen {want[:12]}")
    c={k:base[k] for k in ("box","dt","gravity_m_s2","contact_penetration_tolerance_m","observation_weights","initial_state","friction","min_rows_per_throw")}
    c.update(support=dict(base["support"],collision_geometry=str(geo),collision_geometry_sha256=g["parts_sha256"],collision_parts=int(g["part_count"])),observations=str(obs),observations_sha256=hashlib.sha256(Path(obs).read_bytes()).hexdigest(),
        throws={m:dict(base["throws"][m]) for m in R["motions"]},sysid_scripts=str(v.resolve(base,base["sysid_scripts"])),latent_start_penetration_tolerance_m=R["tolerance"],fit_profile=R["profile"],_dir=base["_dir"],_path=base["_path"])
    return c

def real_objective(c0,R,model):
    """Objective config of one real model: corrected = the shared rigid bias + clock correction with the ASSUMED prior widths; baseline = measured support fixed (no correction block)."""
    c={k:val for k,val in c0.items() if not k.startswith("_")};c["latent_start_penetration_tolerance_m"]=R["tolerance"]
    if R["models"][model]["tray_correction"]:c["tray_uncertainty"]=R["tray_uncertainty"]
    else:c.pop("tray_uncertainty",None)
    return c

def real_data(s,cfg,R,out):
    """The staged motions through video_sysid.load_throws (accepted rows only, tray samples with pad, geometry resolved); printed per motion with the observed start's signed clearance."""
    throws={t["name"]:t for t in v.load_throws(cfg)}
    for m in R["motions"]:
        th=throws[m];g=v.initial_guess(th);c=real_objective(cfg,R,next(iter(R["models"])))
        print(f"{m}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, {len(th['tray_t'])} tray samples ({th.get('tray_source')}), observed start clearance {v.initial_clearance(c,th,g)*1000:+.2f} mm, v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, role {th.get('role')}{' (diagnostic flag bypass, as in the geometry comparison)' if th.get('diagnostic') else ''}",flush=True)
    return throws

def real_jobs(s,cfg,R,results=None):
    """Phase A: motions x models x methods joint fits. Phase B (needs results): for every finished source fit, the transfer to every OTHER motion (frozen mu + correction, prefix-only state fit)."""
    sd=int(R["fit"]["seed"]);jobs=[];key=lambda m:["real",cfg["observations_sha256"][:16],m,list(cfg["throws"][m]["frames"])]
    for m in R["motions"]:
        for name,spec in R["models"].items():
            c=real_objective(cfg,R,name)
            for meth in R["methods"]:jobs.append(dict(kind="real_fit",id=f"real/{m}/{name}/{meth}",motion=m,model=name,tray_correction=spec["tray_correction"],parameters=R["parameters"][name],method=meth,schedule="joint",optimizer_seed=sd,dataset_key=key(m),signature=case_signature(s,c,R["fit"],meth,"joint",key(m),sd,R["min_start_clearance_m"],data=False)))
    if results is not None:
        for src in R["motions"]:
            for tgt in R["motions"]:
                if tgt==src:continue
                for name,spec in R["models"].items():
                    for meth in R["methods"]:
                        r=results["jobs"].get(f"real/{src}/{name}/{meth}")
                        if r and r["fit"]["status"]=="done":jobs.append(dict(kind="real_transfer",id=f"real/{src}_to_{tgt}/{name}/{meth}",source=src,target=tgt,model=name,tray_correction=spec["tray_correction"],method=meth,source_fit_id=f"real/{src}/{name}/{meth}",frozen=dict(mu=r["fit"]["mu"],theta=r["fit"]["theta"])))
    return jobs

def run_real_fit_job(job):
    s,c0=W["s"],W["cfg"];R=real_settings(s);rec=W["truth"][job["motion"]];t0=time.perf_counter();out={k:val for k,val in job.items() if k!="signature"};c=real_objective(c0,R,job["model"]);tol=v.start_tolerance(c)
    r,st,cvec,bounds,guesses,lay=fit_case(c,rec,job["method"],job["optimizer_seed"],R["fit"],R["min_start_clearance_m"],(s.get("_reuse") or {}).get(job["id"]),R["reuse"],feasibility=R["start_feasibility"]);out.update(r);g=guesses[0]
    out.update(signature=job["signature"],start_tolerance_m=tol,data=dict(frames=rec["frames"].tolist(),rows=int(rec["rows"]),gaps=int(rec["gaps"]),duration_s=float(rec["times"][-1]),t_start_s=float(rec["t_start"]),support_samples=int(len(rec["tray_t"])),tray_source=rec.get("tray_source"),role=rec.get("role"),diagnostic_flag_bypass=bool(rec.get("diagnostic"))),
        bounds=dict(lower=bounds[0].tolist(),upper=bounds[1].tolist()),observed_guess=dict(position_m=g["position"].tolist(),quaternion_xyzw=g["quaternion"].tolist(),linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist()),tray_layout=None if not lay else dict(size=lay["size"],names=lay["names"],sigma=lay["sigma"].tolist(),bound_sigmas=lay["bound_sigmas"]))
    if out["fit"]["status"]=="done":
        f=out["fit"];rec_fit=v.corrected_tray_record(c,rec,cvec,lay) if lay else rec;times,qs=v.predict(c,rec_fit,f["mu"],st);p,Rr=v.sample(times,qs,rec["times"]);dr=(Rr.inv()*Rotation.from_quat(rec["quaternions"])).as_rotvec();pe=np.linalg.norm(p-rec["positions"],axis=1);re=np.degrees(np.linalg.norm(dr,axis=1));clear=float(v.initial_clearance(c,rec_fit,st))
        out["fitted"]=dict(mu=f["mu"],state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),start_clearance_fitted_support_m=clear,start_physical=bool(clear>=0.),start_admissible=bool(clear>=-tol),
            residuals=dict(position_error_mm=(1000*pe).tolist(),rotation_error_deg=re.tolist(),rms_position_mm=float(1000*np.sqrt(np.mean(pe**2))),max_position_mm=float(1000*pe.max()),rms_rotation_deg=float(np.sqrt(np.mean(re**2))),max_rotation_deg=float(re.max()),normalized_mean_squared_whitened_residual=2*f["cost_data"]/(6*int(rec["rows"]))),
            tray=f.get("tray"),note="residuals vs the M3T track rows on the fitted (corrected) support: the track is an observation with assumed weights, not ground truth")
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def run_real_transfer_job(job):
    """Frozen mu + shared correction of the source fit; the target's 12-state fitted from its first prefix_rows accepted rows ONLY (observed prefix start lifted against the frozen
    corrected support, state_fit recipe, best admissible prefix cost over the seeds), then one rollout of the whole target motion scores the remaining rows (video_sysid.forecast)."""
    s,c0=W["s"],W["cfg"];R=real_settings(s);target=W["truth"][job["target"]];t0=time.perf_counter();out=dict(job);T=R["transfer"];n=int(T["prefix_rows"]);c=real_objective(c0,R,job["model"]);tol=v.start_tolerance(c);lay=v.tray_correction_layout(c)
    fz=job["frozen"];mu=float(fz["mu"]);cvec=np.asarray(fz["theta"][13:],float) if lay else None;out["frozen"]=dict(mu=mu,tray_correction=None if cvec is None else cvec.tolist(),tray=None if cvec is None else v.tray_correction_summary(cvec,lay),source_fit_id=job["source_fit_id"])
    try:
        pre,full,floor=v.prefix_record(c,target,n,None);initial,bounds,guesses=v.layout(c,[pre]);g=guesses[0];pre_c=v.corrected_tray_record(c,pre,cvec,lay) if lay else pre;x0=initial.copy();x0[0]=mu
        if lay:x0[13:]=cvec
        x0,info=lift_start(c,pre_c,x0,guesses,bounds,R["min_start_clearance_m"])   # observed prefix start, minimal lift against the FROZEN corrected support (the residual judges the start there)
        out.update(prefix=dict(rows=n,frames=pre["frames"].tolist(),times_s=pre["times"].tolist(),horizon_s=float(pre["times"][-1]),finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist()),start=info),
            heldout_frames=full["frames"][n:].tolist(),target_rows=int(full["rows"]),floor=floor,bounds=dict(lower=bounds[0].tolist(),upper=bounds[1].tolist()),start_tolerance_m=tol)
        runs=[];best=None
        for seed in T["state_fit"]["seeds"]:
            f,th=fit_subset(c,pre,guesses,x0,bounds,np.arange(1,13),T["state_fit"]["optimizer"],int(seed),T["state_fit"]);runs.append({k:f[k] for k in ("optimizer_seed","status","cost","cost_data","cost_prior","evaluations","residual_calls","rejected_calls","seconds","message","bound_hits","ensemble")})
            if f["status"]=="done" and (best is None or f["cost"]<best[0]["cost"]):best=(f,th)
        out["state_fits"]=runs
        if best is None:raise ValueError("no seed produced an admissible prefix state fit (every candidate start rejected)")
        f,th=best;st=v.unpack(th,guesses)[1][0];full_c=v.corrected_tray_record(c,full,cvec,lay) if lay else full;fc=v.forecast(c,full_c,n,mu,st)
        out.update(status="done",chosen_seed=f["optimizer_seed"],prefix_fit=f,state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),
            start_clearance_frozen_support_m=float(v.initial_clearance(c,pre_c,st)),prefix_cost_from_full_rollout=fc["prefix_cost_from_full_rollout"],heldout=fc["heldout"],position_error_mm_all_rows=fc["position_error_mm"].tolist(),orientation_error_deg_all_rows=fc["orientation_error_deg"].tolist())
    except Exception as error:out.update(status="failed",error=repr(error))
    out["seconds"]=time.perf_counter()-t0;return json.loads(json.dumps(out,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o)))

def summarize_real(s,cfg,results,throws,version,R,ran=()):
    R_=results["jobs"];jobs=real_jobs(s,cfg,R,results);fits=[];transfers=[];st=lambda x:dict(n=len(x),mean=float(np.mean(x)),min=float(np.min(x)),max=float(np.max(x))) if len(x) else None
    for job in jobs:
        r=R_.get(job["id"])
        if job["kind"]=="real_fit":
            row={k:job[k] for k in ("id","motion","model","tray_correction","parameters","method")};row.update(completed=r is not None,status="missing")
            if r:
                f=r["fit"];ft=r.get("fitted") or {};res=ft.get("residuals") or {};tray=ft.get("tray") or {}
                row.update(status=f["status"],reused=bool(f.get("reused")),mu=f["mu"],cost=f["cost"],cost_data=f.get("cost_data"),cost_prior=f.get("cost_prior"),evaluations=f["evaluations"],residual_calls=f.get("residual_calls"),rejected_calls=f.get("rejected_calls"),seconds=f["seconds"],message=f["message"],
                    bound_hit_mu=f.get("bound_hit_mu"),state_bound_hits=f.get("state_bound_hits"),tray_bound_hits=tray.get("bound_hits"),rows=(r.get("data") or {}).get("rows"),frames=(r.get("data") or {}).get("frames"),duration_s=(r.get("data") or {}).get("duration_s"),
                    start_lift_mm=(r.get("start") or {}).get("lift_mm"),start_clearance_before_m=(r.get("start") or {}).get("clearance_before_m"),start_error=(r.get("start") or {}).get("error"),start_clearance_fitted_support_m=ft.get("start_clearance_fitted_support_m"),start_physical=ft.get("start_physical"),
                    rms_position_mm=res.get("rms_position_mm"),max_position_mm=res.get("max_position_mm"),rms_rotation_deg=res.get("rms_rotation_deg"),max_rotation_deg=res.get("max_rotation_deg"),normalized_mean_squared_whitened_residual=res.get("normalized_mean_squared_whitened_residual"),
                    tray_estimate={k:tray.get(k) for k in ("bias_translation_m","bias_rotation_deg","clock_s","whitened","prior_cost") if k in tray},ensemble=f.get("ensemble"))
            fits.append(row)
        else:
            row={k:job[k] for k in ("id","source","target","model","tray_correction","method","source_fit_id")};row.update(completed=r is not None,status="missing")
            if r:
                h=r.get("heldout") or {};pf=r.get("prefix_fit") or {}
                row.update(status=r["status"],error=r.get("error"),frozen_mu=(r.get("frozen") or {}).get("mu"),frozen_tray=(r.get("frozen") or {}).get("tray"),prefix_rows=(r.get("prefix") or {}).get("rows"),prefix_frames=(r.get("prefix") or {}).get("frames"),prefix_start_lift_mm=((r.get("prefix") or {}).get("start") or {}).get("lift_mm"),
                    heldout_rows=h.get("rows"),heldout_frames=h.get("frames"),heldout_horizon_s=h.get("horizon_s"),heldout_rmse_position_mm=h.get("rmse_position_mm"),heldout_max_position_mm=h.get("max_position_mm"),heldout_rms_orientation_deg=h.get("rms_orientation_deg"),heldout_max_orientation_deg=h.get("max_orientation_deg"),
                    heldout_cost=h.get("cost"),heldout_normalized_msr=h.get("normalized_mean_squared_whitened_residual"),prefix_cost=pf.get("cost"),prefix_cost_data=pf.get("cost_data"),prefix_evaluations=pf.get("evaluations"),prefix_rejected_calls=pf.get("rejected_calls"),chosen_seed=r.get("chosen_seed"),
                    state_fit_seconds=float(sum(x["seconds"] for x in r.get("state_fits") or [])),start_clearance_frozen_support_m=r.get("start_clearance_frozen_support_m"),seconds=r.get("seconds"))
            transfers.append(row)
    comparison=[]
    for d in dict.fromkeys(f"{t['source']}_to_{t['target']}" for t in transfers):
        for meth in R["methods"]:
            by={t["model"]:t for t in transfers if f"{t['source']}_to_{t['target']}"==d and t["method"]==meth};names=[n for n in R["models"] if by.get(n,{}).get("status")=="done"]
            comparison.append(dict(direction=d,method=meth,models={n:dict(frozen_mu=by[n]["frozen_mu"],heldout_rmse_position_mm=by[n]["heldout_rmse_position_mm"],heldout_rms_orientation_deg=by[n]["heldout_rms_orientation_deg"],heldout_normalized_msr=by[n]["heldout_normalized_msr"],prefix_cost=by[n]["prefix_cost"]) for n in names},
                rmse_difference_mm=(lambda c,b:None if not (c and b) else by[c]["heldout_rmse_position_mm"]-by[b]["heldout_rmse_position_mm"])(next((n for n in names if R["models"][n]["tray_correction"]),None),next((n for n in names if not R["models"][n]["tray_correction"]),None)),
                note="corrected minus baseline held-out RMSE on the same target rows (negative = the frozen shared correction helped); one direction, one seed per fit, M3T track as reference"))
    done_n=sum(1 for job in jobs if job["id"] in R_);any_th=next(iter(throws.values()))
    timing=dict(jobs_run_this_run=list(ran),fit_seconds=st([f["seconds"] for f in fits if f["completed"] and not f.get("reused")]),fit_seconds_total=float(sum(f["seconds"] for f in fits if f["completed"] and not f.get("reused"))),transfer_seconds=st([t["seconds"] for t in transfers if t["completed"]]),
        residual_calls_fits=int(sum(f.get("residual_calls") or 0 for f in fits if f["completed"])))
    return dict(study="REAL run4 TRANSFER (step 3): joint latent fits (mu + 12 states + shared rigid bias + clock, assumed prior widths) vs fixed-support baseline on the two accepted sliding motions (finite convex tray geometry); frozen mu + correction forecast the other motion from its prefix rows only, both directions",
        section="real_transfer",status="complete" if done_n==len(jobs) else f"partial ({done_n}/{len(jobs)} listed jobs)",jobs_total=len(jobs),jobs_done=done_n,simple_version=version,profile=R["profile"],motions=R["motions"],models=R["models"],parameters=R["parameters"],methods=R["methods"],fit=R["fit"],transfer=R["transfer"],
        tray_uncertainty=dict(settings=R["tray_uncertainty"],layout=R["tray_layout"],note="prior widths are ASSUMPTIONS (staged robot-rigid vs image relation residual medians rounded, clock = half a 15 Hz frame), not measured accuracies"),start_tolerance_m=R["tolerance"],min_start_clearance_m=R["min_start_clearance_m"],
        data=dict(observations=cfg["observations"],observations_sha256=cfg["observations_sha256"],throws=cfg["throws"],tray_source=any_th.get("tray_source"),collision_geometry=dict(path=cfg["support"]["collision_geometry"],parts_sha256=cfg["support"]["collision_geometry_sha256"],parts=cfg["support"]["collision_parts"]),
            motions={m:dict(rows=int(t["rows"]),frames=[int(t["frames"][0]),int(t["frames"][-1])],gaps=int(t["gaps"]),duration_s=float(t["times"][-1]),t_start_s=float(t["t_start"]),support_samples=int(len(t["tray_t"])),role=t.get("role"),diagnostic_flag_bypass=bool(t.get("diagnostic"))) for m,t in throws.items()}),
        model=dict(dt=cfg["dt"],observation_weights=cfg["observation_weights"],box=cfg["box"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],initial_state_bounds=cfg["initial_state"],friction_bounds=cfg["friction"]["bounds"],support={k:cfg["support"][k] for k in ("kind","smoothing","collision_geometry_sha256","collision_parts")}),
        fits=fits,transfers=transfers,comparison=comparison,timing=timing,
        interpretation=["Observations are M3T pose tracks on the recorded stereo scale, whitened by ASSUMED weights (5 mm / 0.05 rad), not measured accuracies; no observation or calibration is invented; mass is assumed, floor and walls share one friction.",
            "corrected = mu + 12 initial-state coordinates + one shared rigid tray bias (6) + one clock (7 parameters, zero-centred priors with assumed widths); drift is not fitted on real data (not independently supported); baseline = the measured support treated as exact.",
            "Transfers freeze mu AND the shared correction of the source fit; the target's 12-state is fitted on its first prefix_rows accepted rows only (minimal lift against the frozen corrected support); every later row is forecast once and scored (future RMSE vs the track), never optimized on.",
            "Candidate starts are admissible under the latent-start tolerance; the observed start keeps only the minimal seed lift along the measured tray normal; rejections, lifts, clearances and failures are recorded.",
            "One short interval per motion, one seed per fit: these are point comparisons, not identifiability or accuracy claims; whole-video fits are deliberately not run here."])

def plot_real(s,summary,path):
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt;from matplotlib.lines import Line2D
    fits=summary["fits"];tr=summary["transfers"];models=list(summary["models"]);methods=summary["methods"];color={"eki":"#eb6834","cem":"#2a78d6"};marker={models[0]:"o",models[-1]:"s"} if models else {};fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    cols=[(m,n) for m in summary["motions"] for n in models];ax=axes[0]
    for i,(m,n) in enumerate(cols):
        for k,meth in enumerate(methods):
            r=next((r for r in fits if r["motion"]==m and r["model"]==n and r["method"]==meth),None);x=i+(k-(len(methods)-1)/2)*.22
            if r is None or r.get("mu") is None:ax.text(x,.02,"failed" if r and r["status"]=="failed" else "missing",rotation=90,fontsize=7,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform());continue
            ax.scatter(x,r["mu"],s=46,marker=marker.get(n,"^"),color=color.get(meth,"#52514e"),zorder=3)
    ax.set_xticks(range(len(cols)));ax.set_xticklabels([f"{m}\n{n}" for m,n in cols],fontsize=7.5);ax.set_ylabel("fitted friction (exploratory)");ax.set_ylim(summary["model"]["friction_bounds"]);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    ax.legend(handles=[Line2D([],[],marker="o",ls="",color=color[m],label=m) for m in methods if m in color]+[Line2D([],[],marker=marker[n],ls="",color="#52514e",label=n) for n in models],fontsize=7,frameon=False,loc="upper left")
    dirs=list(dict.fromkeys(f"{t['source']}_to_{t['target']}" for t in tr));cols2=[(d,n) for d in dirs for n in models]
    for ax,(key,lab) in zip(axes[1:],(("heldout_rmse_position_mm","held-out RMSE of COM position [mm] (vs M3T track)"),("heldout_normalized_msr","held-out normalized mean squared whitened residual"))):
        for i,(d,n) in enumerate(cols2):
            for k,meth in enumerate(methods):
                t=next((t for t in tr if f"{t['source']}_to_{t['target']}"==d and t["model"]==n and t["method"]==meth),None);x=i+(k-(len(methods)-1)/2)*.22
                if t is None or t.get(key) is None:ax.text(x,.02,"failed" if t and t["status"]=="failed" else "missing",rotation=90,fontsize=7,color="#52514e",ha="center",va="bottom",transform=ax.get_xaxis_transform());continue
                ax.bar(x,t[key],.2,color=color.get(meth,"#52514e"),lw=0,hatch=None if summary["models"][n]["tray_correction"] else "//",alpha=1 if summary["models"][n]["tray_correction"] else .6)
        ax.set_xticks(range(len(cols2)));ax.set_xticklabels([f"{d}\n{n}" for d,n in cols2],fontsize=7);ax.set_ylabel(lab,fontsize=9);ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
        if any(t.get(key) for t in tr):ax.set_yscale("log")
    fig.suptitle(f"real_transfer ({summary['profile']}, budget {summary['fit']['max_evaluations']}, prefix {summary['transfer']['prefix_rows']} rows, start tolerance {summary['start_tolerance_m']:g} m): joint latent fits and frozen-correction forecasts; M3T tracks with assumed weights, not ground truth",fontsize=9);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

# ----------------------------------------------------------------------------- generic resumable driver of the dedicated follow-up modes (phase-dependent job lists)
def synthetic_data(motions):
    def data(s,cfg,st,out):
        truth={m:make_truth(s,cfg,m) for m in motions(st)}
        for m,tr in truth.items():print(f"{m}: start local {np.round(tr['start_local_m'],4).tolist()} m, clearance {tr['clearance_m']*1000:+.3f} mm, truth rollout {tr['rollout_seconds']:.2f} s",flush=True)
        save_truth(out,truth);return truth
    return data

def _line_fit(r):
    f=r["fit"];ph=r.get("posthoc") or r.get("vs_centre") or {};en=f.get("ensemble") or {};ft=r.get("fitted") or {}
    return (f"{r['id']}: {f['status']}{' REUSED' if f.get('reused') else ''} mu {f['mu'] if f['mu'] is None else round(f['mu'],4)} cost {None if f['cost'] is None else round(f['cost'],3)} (data {None if f.get('cost_data') is None else round(f['cost_data'],3)}, prior {None if f.get('cost_prior') is None else round(f['cost_prior'],3)}) evals {f['evaluations']} rejected {f.get('rejected_calls')}"
        +(f" (first ensemble {en['rejected_first_iteration']}/{en['ensemble_size']} rejected{', COLLAPSED' if en['collapsed'] else ''})" if en else "")+(f" start err {round(ph['initial_state_error']['position_mm'],2)} mm" if ph.get("initial_state_error") else "")
        +(f" rms {round(ft['residuals']['rms_position_mm'],2)} mm / {round(ft['residuals']['rms_rotation_deg'],2)} deg" if ft.get("residuals") else "")+f" ({r['seconds']:.0f} s) {f['message']}")

def _line_transfer(r):
    h=r.get("heldout") or {};return f"{r['id']}: {r['status']} frozen mu {round(r['frozen']['mu'],4)} prefix cost {None if not r.get('prefix_fit') else round(r['prefix_fit']['cost'],3)} (seed {r.get('chosen_seed')}) held-out {None if h.get('rmse_position_mm') is None else round(h['rmse_position_mm'],2)} mm / {None if h.get('rms_orientation_deg') is None else round(h['rms_orientation_deg'],2)} deg over {h.get('rows')} rows ({r['seconds']:.0f} s) {r.get('error','')}"

def _line_profile(r):
    f=r["fit"];return f"{r['id']}: {f['status']} mu fixed {r['mu_fixed']} cost {None if f.get('cost') is None else round(f['cost'],3)} (fit cost {round(r['fit_cost'],3)}) evals {f.get('evaluations')} rejected {f.get('rejected_calls')} ({r['seconds']:.0f} s) {f.get('message')}"

RUNNERS=dict(confirmation=run_confirmation_job,model_fit=run_model_fit_job,model_profile=run_profile_job,boot_point=run_boot_point_job,boot_replicate=run_boot_replicate_job,real_fit=run_real_fit_job,real_transfer=run_real_transfer_job)
def run_any(job):return RUNNERS[job["kind"]](job)

STUDIES=dict(
    correction_model=dict(settings=model_settings,data=synthetic_data(lambda st:st["motions"]),jobs=model_jobs,summarize=summarize_models,plot=plot_models,figure="models.png",line=lambda r:_line_profile(r) if r["kind"]=="model_profile" else _line_fit(r),
        final=lambda S:[(c["motion"],c["method"],{n:(round(m["mu"],4),round(m["cost_data"],2)) for n,m in c["models"].items()}) for c in S["comparison"]]),
    latent_bootstrap=dict(settings=bootstrap_settings,data=synthetic_data(lambda st:[st["motion"]]),jobs=bootstrap_jobs,summarize=summarize_bootstrap,plot=plot_bootstrap,figure="coverage.png",line=_line_fit,
        final=lambda S:{k:f"{S['coverage'][k]['hits']}/{S['coverage'][k]['requested_outer_datasets']} requested ({S['coverage'][k]['complete_intervals']} complete)" for k in ("percentile","basic")}|dict(point_mu=S["points"]["mu"])),
    real_transfer=dict(settings=real_settings,cfg=real_cfg,data=real_data,jobs=real_jobs,summarize=summarize_real,plot=plot_real,figure="transfer.png",line=lambda r:_line_transfer(r) if r["kind"]=="real_transfer" else _line_fit(r),
        final=lambda S:[(c["direction"],c["method"],c["rmse_difference_mm"]) for c in S["comparison"]]))

def main_study(s,cfg,mode):
    """Dedicated follow-up modes: output child folder (config.yaml snapshot with <mode>_resolved + resolved, truth.npz for synthetic modes, results.json with one atomic entry per job,
    summary.json, one figure), resumable under the mode fingerprint; the job list is re-evaluated after every phase so that dependent jobs (profiles, replicates, transfers) run once
    their prerequisite record exists. Independent fits run in parallel (BLAS pinned to 1, no nested pools)."""
    M=STUDIES[mode];st=M["settings"](s);cfg=M["cfg"](s,st) if M.get("cfg") else cfg;out=Path(st["_out"]) if st.get("_out") else Path(s["_output"])/str(st.get("output",mode));out.mkdir(parents=True,exist_ok=True);fp=fingerprint(s,cfg,mode);sys.path.insert(0,cfg["sysid_scripts"])
    rpath=out/"results.json";results=json.loads(rpath.read_text()) if rpath.exists() else dict(fingerprint=fp,mode=mode,jobs={})
    if results["fingerprint"]!=fp:raise SystemExit(f"{rpath} was produced under a different source/config fingerprint ({results['fingerprint'][:12]} vs {fp[:12]}): refusing to mix; move it away to restart")
    import simple;version=str(simple.__version__);data=M["data"](s,cfg,st,out);jobs=M["jobs"](s,cfg,st,results)
    s["_reuse"],note=prior_fits(s,st,jobs);print("reuse candidates: "+note+"".join(f"\n  {k}: {c['record_id']} (signature equal; start vector + native replay inside the job)" for k,c in s["_reuse"].items()),flush=True)
    snap={k:val for k,val in s.items() if not k.startswith("_")};snap.update(base_config=str(Path(s["_path"]).parent/s["base_config"]),output=str(out),mode=mode,**{f"{mode}_resolved":{k:val for k,val in st.items() if not k.startswith("_")}},
        resolved=dict(model={k:cfg[k] for k in MODEL_KEYS if k in cfg},support=cfg["support"],sysid_scripts=cfg["sysid_scripts"],fingerprint=fp,simple_version=version,observations=cfg.get("observations"),observations_sha256=cfg.get("observations_sha256"),throws=cfg.get("throws")))
    (out/"config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(snap,default=float)),sort_keys=False))
    ran=[];started=time.perf_counter();phase=0;workers,cpus=usable_workers(st.get("workers","auto"),1)
    def keep(r):results["jobs"][r["id"]]=r;write_json(rpath,results);ran.append(r["id"]);print("  "+M["line"](r),flush=True)
    while True:
        jobs=M["jobs"](s,cfg,st,results);todo=[j for j in jobs if j["id"] not in results["jobs"]]
        if not todo:break
        phase+=1;workers,cpus=usable_workers(st.get("workers","auto"),len(todo));kinds=", ".join(f"{k}: {sum(j['kind']==k for j in todo)}" for k in dict.fromkeys(j["kind"] for j in todo))
        print(f"{mode} phase {phase}: {len(jobs)} job(s) listed ({kinds} to run), {len(jobs)-len(todo)} done, {workers} worker(s) ({cpus} usable CPUs), SIMPLE {version}, start tolerance {st['tolerance']:g} m -> {out}",flush=True)
        run_pool(s,cfg,data,todo,workers,run_any,keep)
    summary=M["summarize"](s,cfg,results,data,version,st,ran);summary.update(fingerprint=fp,run=dict(wall_seconds_this_run=time.perf_counter()-started,phases=phase,jobs_run_this_run=ran,workers=workers,usable_cpus=cpus));write_json(out/"summary.json",summary);M["plot"](s,summary,out/M["figure"])
    print(summary["status"],M["final"](summary),"->",out)

# ----------------------------------------------------------------------------- driver
def write_json(path,obj):tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=1,default=float));os.replace(tmp,path)

def run_pool(s,cfg,truth,todo,workers,run,keep):
    if workers==1:
        _init(s,cfg,truth)
        for job in todo:keep(run(job))
    else:
        import multiprocessing as mp;from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=_init,initargs=(s,cfg,truth)) as pool:
            for fut in as_completed([pool.submit(run,job) for job in todo]):keep(fut.result())

def main_joint(s,cfg):
    """Joint pilot: output/<joint.output> (child folder; the default-mode files are never touched), resumable under the joint fingerprint."""
    j=joint_settings(s);out=Path(s["_output"])/j.get("output","joint");out.mkdir(parents=True,exist_ok=True);fp=fingerprint(s,cfg,"joint");sys.path.insert(0,cfg["sysid_scripts"])
    rpath=out/"results.json";results=json.loads(rpath.read_text()) if rpath.exists() else dict(fingerprint=fp,mode="joint",jobs={})
    if results["fingerprint"]!=fp:raise SystemExit(f"{rpath} was produced under a different source/config fingerprint ({results['fingerprint'][:12]} vs {fp[:12]}): refusing to mix; move it away to restart")
    import simple;version=str(simple.__version__);truth={j["motion"]:make_truth(s,cfg,j["motion"])};tr=truth[j["motion"]]
    print(f"{j['motion']}: start local {np.round(tr['start_local_m'],4).tolist()} m, clearance {tr['clearance_m']*1000:+.3f} mm, truth rollout {tr['rollout_seconds']:.2f} s",flush=True)
    np.savez_compressed(out/"truth.npz",**{f"{j['motion']}_{k}":(tr[k] if k!="state" else np.r_[tr["state"]["position"],tr["state"]["quaternion"],tr["state"]["linear_velocity"],tr["state"]["angular_velocity"]]) for k in ("t","p","q","tray_t","tray_poses","state","start_local_m")},state_layout=np.array("position(3) quaternion_xyzw(4) world_linear_velocity(3) world_angular_velocity(3)"))
    snap={k:val for k,val in s.items() if not k.startswith("_")};snap.update(base_config=str(Path(s["_path"]).parent/s["base_config"]),output=str(Path(s["_output"])),mode="joint",joint_resolved=j,resolved=dict(model={k:cfg[k] for k in ("box","dt","gravity_m_s2","contact_penetration_tolerance_m","observation_weights","friction")},support=cfg["support"],sysid_scripts=cfg["sysid_scripts"],fingerprint=fp,simple_version=version))
    (out/"config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(snap,default=float)),sort_keys=False))
    jobs=joint_job_list(s);todo=[job for job in jobs if job["id"] not in results["jobs"]]
    try:cpus=len(os.sched_getaffinity(0))
    except AttributeError:cpus=os.cpu_count() or 1
    w=j.get("workers","auto");workers=min(max(1,cpus-2),10) if w=="auto" else int(w);workers=max(1,min(workers,len(todo) or 1))
    print(f"joint: {len(jobs)} jobs, {len(jobs)-len(todo)} already done (resume), {len(todo)} to run on {workers} worker(s) ({cpus} usable CPUs), SIMPLE {version}, budget {j['fit']['max_evaluations']} seed {j['fit']['seed']}, bootstrap {'on' if j['bootstrap']['enabled'] else 'off'} -> {out}",flush=True)
    def keep(r):
        results["jobs"][r["id"]]=r;write_json(rpath,results);f=r["fit"];ph=r.get("posthoc") or {};st=(r.get("start") or {})
        print(f"  {r['id']}: {f['status']} mu {f['mu'] if f['mu'] is None else round(f['mu'],4)} cost {f['cost']} (data {f.get('cost_data')}, prior {f.get('cost_prior')}) evals {f['evaluations']} rejected {f.get('rejected_calls')} lift {st.get('lift_mm')} mm start err {ph.get('initial_state_error',{}).get('position_mm')} mm ({r['seconds']:.0f} s) {f['message']}",flush=True)
    started=time.perf_counter();run_pool(s,cfg,truth,todo,workers,run_joint_job,keep)
    summary=summarize_joint(s,cfg,results,truth,version);summary.update(fingerprint=fp,wall_seconds_this_run=time.perf_counter()-started,workers=workers,usable_cpus=cpus);write_json(out/"summary.json",summary);plot_joint(s,summary,out/"joint.png")
    for sc,stages in summary["table"].items():print(sc,{f"{st}/{m}":(None if d is None else (d["status"],None if d["mu"] is None else round(d["mu"],4),d.get("start_position_error_mm") and round(d["start_position_error_mm"],2))) for st,ms in stages.items() for m,d in ms.items()})
    print("->",out)

def usable_workers(setting,todo):
    try:cpus=len(os.sched_getaffinity(0))
    except AttributeError:cpus=os.cpu_count() or 1
    workers=min(max(1,cpus-2),10) if setting in (None,"auto") else int(setting);return max(1,min(workers,todo or 1)),cpus

def main_confirmation(s,cfg,section="confirmation"):
    """Confirmation (or latent_start): output/<section.output> (child folder; joint and default-mode files never touched), resumable under the section fingerprint, one results.json
    entry per finished job. latent_start additionally records the native clearance checks (results.json / summary.json) before any fit."""
    cs=confirmation_settings(s,section);out=Path(s["_output"])/str(cs.get("output",section));out.mkdir(parents=True,exist_ok=True);fp=fingerprint(s,cfg,section);sys.path.insert(0,cfg["sysid_scripts"])
    rpath=out/"results.json";results=json.loads(rpath.read_text()) if rpath.exists() else dict(fingerprint=fp,mode=section,jobs={})
    if results["fingerprint"]!=fp:raise SystemExit(f"{rpath} was produced under a different source/config fingerprint ({results['fingerprint'][:12]} vs {fp[:12]}): refusing to mix; move it away to restart")
    import simple;version=str(simple.__version__);sc=cs["seed_control"];motions=[m for m in s["motions"] if m in cs["cases"] or (sc and m==sc["motion"])];truth={m:make_truth(s,cfg,m) for m in motions}
    for m,tr in truth.items():print(f"{m}: start local {np.round(tr['start_local_m'],4).tolist()} m, clearance {tr['clearance_m']*1000:+.3f} mm, truth rollout {tr['rollout_seconds']:.2f} s",flush=True)
    np.savez_compressed(out/"truth.npz",**{f"{m}_{k}":(tr[k] if k!="state" else np.r_[tr["state"]["position"],tr["state"]["quaternion"],tr["state"]["linear_velocity"],tr["state"]["angular_velocity"]]) for m,tr in truth.items() for k in ("t","p","q","tray_t","tray_poses","state","start_local_m")},state_layout=np.array("position(3) quaternion_xyzw(4) world_linear_velocity(3) world_angular_velocity(3)"))
    if cs.get("clearance_checks"):
        if not results.get("clearance_checks"):results["clearance_checks"]=clearance_checks(s,cfg,truth,cs["clearance_checks"],cs["objective"]["latent_start_penetration_tolerance_m"]);write_json(rpath,results)
        a=results["clearance_checks"]["assessment"];print(f"clearance checks ({results['clearance_checks']['seconds']:.0f} s): truth starts {[round(x*1000,4) for x in results['clearance_checks']['truth_start_clearance_m'].values()]} mm, static rest penetration {a['simulator_rest_penetration_m']*1000:.4f} mm (window {results['clearance_checks']['static_rest']['rest_window']}), truth rollout min {a['truth_rollout_min_clearance_m']*1000:+.4f} mm, floor probe deviation {a['floor_probe_max_deviation_m']:.1e} m, walls {'detected' if a['walls_detected'] else 'NOT detected'}, recommended minimum {a['recommended_minimum_m']:g} m -> {a['verdict']}",flush=True)
        if not a["tolerance_at_or_above_simulator_penetration"]:print("WARNING: the configured latent-start tolerance is below the simulator's own penetration; the fits below run under it unchanged (nothing is inflated), but their rejections must be read with this in mind",flush=True)
    jobs=confirmation_job_list(s,section,cfg)
    s["_reuse"],note=reuse_sources(s,cfg,cs) if section=="confirmation" else prior_fits(s,cs,jobs);print("reuse candidates: "+note+"".join(f"\n  {k}: {c['record_id']} settings {'match' if c['settings_match'] else 'DIFFER '+str([d['key'] for d in c['settings_diffs']])}, identity {'match' if c['identity_match'] else 'DIFFER '+str(c['identity_mismatch'])} (native replay inside the job)" for k,c in s["_reuse"].items()),flush=True)
    snap={k:val for k,val in s.items() if not k.startswith("_")};snap.update(base_config=str(Path(s["_path"]).parent/s["base_config"]),output=str(Path(s["_output"])),mode=section,**{f"{section}_resolved":cs},resolved=dict(model={k:cfg[k] for k in MODEL_KEYS if k in cfg},support=cfg["support"],sysid_scripts=cfg["sysid_scripts"],fingerprint=fp,simple_version=version))
    (out/"config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(snap,default=float)),sort_keys=False))
    todo=[job for job in jobs if job["id"] not in results["jobs"]];workers,cpus=usable_workers(cs.get("workers","auto"),len(todo))
    print(f"{section}: {len(jobs)} jobs, {len(jobs)-len(todo)} already done (resume), {len(todo)} to run on {workers} worker(s) ({cpus} usable CPUs), SIMPLE {version}, budget {cs['fit']['max_evaluations']}, CEM {cs['fit']['cem']['population_size']} ({cs['cem_elites']} elites > {cs['parameters']} parameters), EKI {cs['fit']['eki']['ensemble_size']}, alternating {cs['alternating']['cycles']} cycles, start tolerance {v.start_tolerance(objective_cfg(s,cfg,tolerance=cs['objective']['latent_start_penetration_tolerance_m'])):g} m -> {out}",flush=True)
    ran=[]
    def keep(r):
        results["jobs"][r["id"]]=r;write_json(rpath,results);ran.append(r["id"]);f=r["fit"];ph=r.get("posthoc") or {};kf=r.get("known_feasible") or {};alt=f.get("alternating");en=f.get("ensemble") or {}
        print(f"  {r['id']}: {f['status']}{' REUSED' if f.get('reused') else ''} mu {f['mu'] if f['mu'] is None else round(f['mu'],4)} cost {f['cost']} (data {f.get('cost_data')}, prior {f.get('cost_prior')}) evals {f['evaluations']} rejected {f.get('rejected_calls')}"+(f" (first ensemble {en['rejected_first_iteration']}/{en['ensemble_size']} rejected{', COLLAPSED' if en['collapsed'] else ''})" if en else "")+f" start err {ph.get('initial_state_error',{}).get('position_mm')} mm fitted start clearance {ph.get('start_clearance_fitted_support_m')} known gap {kf.get('gap')}"+(f" blocks accepted {sum(b['accepted'] for b in alt['blocks'])}/{len(alt['blocks'])}" if alt else "")+f" ({r['seconds']:.0f} s) {f['message']}"+(f" | reuse: {r['reuse']['reason']}" if (r.get('reuse') or {}).get('eligible') else ""),flush=True)
    started=time.perf_counter();run_pool(s,cfg,truth,todo,workers,run_confirmation_job,keep)
    summary=summarize_confirmation(s,cfg,results,truth,version,ran,section);summary["timing"].update(wall_seconds_this_run=time.perf_counter()-started,workers=workers,usable_cpus=cpus);summary["fingerprint"]=fp;write_json(out/"summary.json",summary);plot_confirmation(s,summary,out/"comparison.png")
    for var,a in summary["aggregate"].items():print(var,{k:a[k] for k in ("done","failed","missing","reused","friction_mae","rejected_calls_total")},"cost mean",a["cost"] and round(a["cost"]["mean"],3),"gap mean",a["known_feasible_gap"] and round(a["known_feasible_gap"]["mean"],3),"ensemble",a.get("ensemble") and {k:a["ensemble"][k] for k in ("rank_deficient_first_iteration","collapsed")})
    print("paired full objective:",[(p["a"],p["b"],p["wins_a"],p["wins_b"],p["ties"]) for p in summary["paired"]["full_objective"]],"| abs friction error:",[(p["a"],p["b"],p["wins_a"],p["wins_b"],p["ties"]) for p in summary["paired"]["abs_friction_error"]],"->",out)

def main():
    args=sys.argv[1:];modes=[a for a in args if a in MODE_SECTIONS];paths=[a for a in args if a not in MODE_SECTIONS]
    if len(modes)>1 or len(paths)>1 or any(not Path(a).exists() for a in paths):raise SystemExit(f"usage: scripts/support_sensitivity.py [config.yaml] [{' | '.join(MODE_SECTIONS)}]")
    mode=modes[0] if modes else "default";s,cfg=load(paths[0] if paths else None)
    if mode=="joint":return main_joint(s,cfg)
    if mode in ("confirmation","latent_start"):return main_confirmation(s,cfg,mode)
    if mode in STUDIES:return main_study(s,cfg,mode)
    if mode!="default":raise SystemExit(f"mode {mode} is run by scripts/focused_improvement.py (it registers its studies here before main_study)")
    out=Path(s["_output"]);out.mkdir(parents=True,exist_ok=True);fp=fingerprint(s,cfg);sys.path.insert(0,cfg["sysid_scripts"])
    rpath=out/"results.json";results=json.loads(rpath.read_text()) if rpath.exists() else dict(fingerprint=fp,jobs={})
    if results["fingerprint"]!=fp:raise SystemExit(f"{rpath} was produced under a different source/config fingerprint ({results['fingerprint'][:12]} vs {fp[:12]}): refusing to mix; move it away to restart")
    import simple;version=str(simple.__version__)
    truth={m:make_truth(s,cfg,m) for m in s["motions"]}
    for m,tr in truth.items():print(f"{m}: start local {np.round(tr['start_local_m'],4).tolist()} m, clearance {tr['clearance_m']*1000:+.3f} mm, truth rollout {tr['rollout_seconds']:.2f} s, v0 {np.round(tr['state']['linear_velocity'],3).tolist()}, w0 {np.round(tr['state']['angular_velocity'],3).tolist()}",flush=True)
    np.savez_compressed(out/"truth.npz",**{f"{m}_{k}":(tr[k] if k!="state" else np.r_[tr["state"]["position"],tr["state"]["quaternion"],tr["state"]["linear_velocity"],tr["state"]["angular_velocity"]]) for m,tr in truth.items() for k in ("t","p","q","tray_t","tray_poses","state","start_local_m")},
        state_layout=np.array("position(3) quaternion_xyzw(4) world_linear_velocity(3) world_angular_velocity(3)"))
    snap={k:val for k,val in s.items() if not k.startswith("_")};snap.update(base_config=str(Path(s["_path"]).parent/s["base_config"]),output=str(out),resolved=dict(model={k:cfg[k] for k in ("box","dt","gravity_m_s2","contact_penetration_tolerance_m","observation_weights","friction")},support=cfg["support"],sysid_scripts=cfg["sysid_scripts"],fingerprint=fp,simple_version=version))
    (out/"config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(snap,default=float)),sort_keys=False))
    jobs=job_list(s);todo=[j for j in jobs if j["id"] not in results["jobs"]]
    try:cpus=len(os.sched_getaffinity(0))
    except AttributeError:cpus=os.cpu_count() or 1
    workers=min(max(1,cpus-2),10) if s.get("workers","auto")=="auto" else int(s["workers"]);workers=max(1,min(workers,len(todo) or 1))
    print(f"{len(jobs)} jobs, {len(jobs)-len(todo)} already done (resume), {len(todo)} to run on {workers} worker(s) ({cpus} usable CPUs), SIMPLE {version}, fit {s['fit']['optimizer']} budget {s['fit']['max_evaluations']} seed {s['fit']['seed']} -> {out}",flush=True)
    def keep(r):results["jobs"][r["id"]]=r;write_json(rpath,results);f=r.get("fit") or r.get("point");print(f"  {r['id']}: {f['status']} mu {f['mu'] if f['mu'] is None else round(f['mu'],4)} cost {f['cost']:.4g} gap {f['gap']} evals {f['evaluations']} ({r['seconds']:.0f} s)"+(f", bootstrap failures {[sum(b['status']!='done' for b in l) for l in r['bootstrap'].values()]}" if "bootstrap" in r else ""),flush=True)
    started=time.perf_counter();run_pool(s,cfg,truth,todo,workers,run_job,keep)
    summary=summarize(s,cfg,results,truth,version);summary.update(fingerprint=fp,wall_seconds_this_run=time.perf_counter()-started,workers=workers,usable_cpus=cpus);write_json(out/"summary.json",summary)
    plot_sensitivity(s,summary,out/"sensitivity.png");plot_coverage(s,summary,out/"coverage.png")
    for m in s["motions"]:print(m,{n:(round(d["bias"],4) if d["bias"] is not None else None,round(d["spread_std"],4) if d["spread_std"] else None,f"{d['done']}/{d['requested']}") for n,d in summary["sensitivity"][m].items()})
    print("coverage:",{p:{k:f"{c['hits']}/{c['requested_outer_datasets']} requested, {c['complete_intervals']} complete" for k,c in pr.items() if k in ("percentile","basic")} for p,pr in summary["coverage"]["protocols"].items()},"seed control mu:",summary["seed_control"]["mu"],"->",out)

if __name__=="__main__":main()
