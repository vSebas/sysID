"""Real-video adapter: run11 box releases -> SIMPLE rectangular-box scene -> EKI over joint friction and per-toss initial state.

Usage (from Perception/, or wherever scripts/video_sysid.py was copied together with configs/video_sysid.yaml and the NPZ,
keeping the same folder structure; config paths are resolved relative to the config file's directory):
  python scripts/video_sysid.py validate   # load + validate observations; needs only numpy/scipy/yaml
  python scripts/video_sysid.py fit        # full fit with optimizer.optimizer (eki default; cem, differential_evolution, cem_least_squares use their `methods` recipe); needs SIMPLE, pinocchio, coal and SysID/scripts (optimizers.py)
  python scripts/video_sysid.py mass       # provisional box weighing from the run5 lift external wrench (mass_estimation section); needs h5py, no SIMPLE
  python scripts/video_sysid.py prepare    # stage integration candidates (integration_candidates section) into results/integration_candidates; no fits
  python scripts/video_sysid.py compare    # comparison section: every named method x fit case, sequentially, always re-run, self-contained outputs + one comparison JSON/CSV/figure
  python scripts/video_sysid.py compare:run11_throw08_retry   # a named group from `comparisons` (separate result folder; the master comparison is untouched)
  .venv/bin/python scripts/video_sysid.py tray:run4_tray      # support_models.<name>: stage the moving-tray observations (tray track, rigid hand relation, eligibility, intervals; no fit)
  python scripts/video_sysid.py fit:run4_tray                 # fit with the profile support_models.<name>.fit merged over the top-level keys (moving-plane rollout, same objective)
  .venv/bin/python scripts/video_sysid.py tray_geometry:run4_tray   # prep only: CoACD convex parts of the staged tray asset mesh -> support_models.<name>.geometry.output JSON (needs open3d + coacd; never run by a fit)
  python scripts/video_sysid.py fit:run4_tray_geometry        # support.kind moving_tray: the tray as fixed convex collision parts (floor + walls, one friction) instead of one shifted plane; same objective
  python scripts/video_sysid.py cross_validate:run4_tray_geometry   # cross_validations.<group> merged over cross_validation (cases / pairs / output replaced); training fits re-verified with the geometry physics
  python scripts/video_sysid.py full_video:run4               # full_video.<name>: whole-video DIAGNOSTIC on the raw M3T box track (tray support input per tray_input: raw_m3t or hybrid): initial state from the first rows, then FROZEN;
                                                              # one scalar friction over one continuous 54.7 s rollout (no resets), every structurally valid row scored; full_video_validate:run4 = inputs only
  python scripts/video_sysid.py transfer:run4_to_run1         # transfers.<name>: saved whole-video frictions (FIXED) + controls forecast on a held-out run1 record from a prefix pose-trend state; transfer_validate:<name> = inputs only
  python scripts/video_sysid.py cross_validate                # cross_validation section: held-out-motion forecasting with friction FIXED to a saved single-motion fit (run4 slide_1<->slide_2,
                                                              # run11 throw_04<->throw_09); only the first prefix_rows of the test motion fit its initial state, the rest is scored; training fits are never rewritten

Residual evaluation: `parallel.workers` (auto = usable CPUs - reserve_cpus, at least 1; or an integer) spawned workers each build the residual once
and evaluate ordered candidate batches through optimizers.optimize(evaluate_batch=...); workers: 1 keeps the native in-process path. The SIMPLE
stepping itself is unchanged; thread counts of the numerical libraries are pinned to 1 before numpy is imported (parent and workers).

Observations are the accepted rows of the table_releases output (valid_pose & post_release_candidate inside the reviewed
interval). Rejected rows are masked, never interpolated; the simulator runs at a fixed step and is sampled at the actual
capture times. The fitted quantities are one Coulomb friction coefficient shared by the configured throws and, per throw,
a 12-coordinate initial state (pose perturbation and world linear/angular velocity). Results are exploratory and
conditional on the recorded stereo scale, the uniform-density COM and the assumed residual weights.
Optional `tray_uncertainty` (support.kind moving_tray only): the observed tray track is treated as the latent support plus a shared low-dimensional
registration error (rigid bias 6 + clock 1, optionally linear drift 6) appended AFTER every initial state of theta, with zero-centred priors whitened by
the configured sigmas (tray_correction_layout / corrected_tray_record); without the key theta and the residual are unchanged.
Optional `latent_start_penetration_tolerance_m`: the admissibility tolerance of every candidate START (an estimated, latent state) separated from
`contact_penetration_tolerance_m` (the legacy allowance for a noisy measured first pose used as the start); absent = the legacy value (start_tolerance).
"""
import os,sys
_PREP=len(sys.argv)>1 and sys.argv[1].startswith("tray_geometry")   # geometry prep (CoACD, OpenMP): thread count from the environment only (VIDEO_SYSID_PREP_OMP_THREADS, default 10), never a config key
for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_key]=os.environ.get("VIDEO_SYSID_PREP_OMP_THREADS","10") if _PREP and _key=="OMP_NUM_THREADS" else "1"   # before numpy: one thread per process, overriding any inherited count (spawned workers re-import this module)
import json,time
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parents[1]   # Perception/ (this file lives in Perception/scripts/); default config is HERE/configs/video_sysid.yaml
REJECTED=1e6   # EKI treats an all-1e6 residual vector as a rejected candidate (see optimizer_extensions.search)

def load_config(path=None):
    path=Path(path) if path else HERE/"configs/video_sysid.yaml";cfg=yaml.safe_load(path.read_text());cfg["_dir"]=path.parent;cfg["_path"]=path;return cfg

def resolve(cfg,p):
    p=Path(p);return p if p.is_absolute() else (cfg["_dir"]/p).resolve()

MOVING=("moving_plane","moving_tray")   # moving_plane: one shifted plane per interval (z = 0 on the inner floor); moving_tray: the asset mesh as fixed convex collision parts, unshifted
def support_kind(cfg):return (cfg.get("support") or {}).get("kind","static_table")

def start_tolerance(cfg):
    """Admissibility tolerance of a candidate START: initial_clearance >= -tolerance, otherwise the candidate is REJECTED (never corrected). With the key
    `latent_start_penetration_tolerance_m` the tolerance applies to an ESTIMATED latent start on the (possibly corrected) support, which should be physical, so
    it can be near zero; without it the legacy `contact_penetration_tolerance_m` (the allowance for a noisy MEASURED first pose used as the start, 8 mm in the
    real configs) is used unchanged. Backward compatible: configs without the new key behave exactly as before."""
    t=cfg.get("latent_start_penetration_tolerance_m")
    t=cfg["contact_penetration_tolerance_m"] if t is None else t
    t=float(t)
    if not np.isfinite(t) or t<0:raise ValueError(f"start tolerance must be finite and >= 0, got {t}")
    return t

# ----------------------------------------------------------------------------- box mass from the recorded external wrench (mode: mass)
def frames_in(windows):
    return np.concatenate([np.arange(lo,hi) for lo,hi in windows])

def load_lift(cfg,mc):
    """run5 lift: joint state, EE position and the libfranka external-wrench estimate; EE acceleration by Savitzky-Golay over the actual timestamps."""
    import h5py
    from scipy.signal import savgol_filter
    with h5py.File(resolve(cfg,mc["trajectory"]),"r") as f:
        t=f["timestamps/robot_hw_seconds"][:];q=f["obs/joint_positions"][:];qd=f["obs/joint_velocities"][:];p=f["obs/ee_position"][:];F=f[mc["wrench_field"]][:]
        grasp=f["obs/gripper_is_grasped"][:].astype(int);width=f["obs/gripper_width"][:]
        meta=dict(file=str(resolve(cfg,mc["trajectory"])),started_at=str(f.attrs.get("started_at")),num_steps=int(f.attrs.get("num_steps",len(t))),fps=float(f.attrs.get("fps",np.nan)),
            configured_ee_mass_kg=np.unique(f["obs/ee_mass"][:]).tolist(),configured_load_mass_kg=np.unique(f["obs/load_mass"][:]).tolist(),
            grasp_flag_transitions=(np.where(np.diff(grasp)!=0)[0]+1).tolist())
    dt=float(np.median(np.diff(t)));sg=mc["acceleration_filter"]
    a=savgol_filter(p,sg["window"],sg["order"],deriv=2,delta=dt,axis=0)
    return dict(t=t,q=q,qd=qd,p=p,F=F,a=a,width=width,dt=dt,meta=meta)

def pair_frames(d,target,reference,radius,max_speed,max_dspeed,max_acc):
    """Nearest reference frame in joint space for each target frame; keep quasi-static, posture- and velocity-matched pairs. dF = F_target - F_reference."""
    D=np.linalg.norm(d["q"][target][:,None]-d["q"][reference][None],axis=2);j=D.argmin(1);dist=D[np.arange(len(target)),j]
    speed=np.linalg.norm(d["qd"][target],axis=1);dspeed=np.linalg.norm(d["qd"][target]-d["qd"][reference][j],axis=1);acc=np.linalg.norm(d["a"][target],axis=1)
    keep=(dist<radius)&(speed<max_speed)&(dspeed<max_dspeed)&(acc<max_acc)
    return dict(target=target[keep],ref=reference[j[keep]],dF=d["F"][target[keep]]-d["F"][reference[j[keep]]],dist=dist[keep],speed=speed[keep],dspeed=dspeed[keep],acc=acc[keep],a_z=d["a"][target[keep],2])

def blocks_of(frames,block_frames):
    """Contiguous runs of frame indices, split further into chunks of block_frames; the resampling unit of the block bootstrap."""
    if len(frames)==0:return []
    runs=np.split(np.arange(len(frames)),np.where(np.diff(frames)>1)[0]+1)
    return [r[i:i+block_frames] for r in runs for i in range(0,len(r),block_frames)]

def pair_stats(pr,g,sign,boot=None):
    n=len(pr["target"]);out=dict(pairs=n)
    if n==0:return out
    dFz=pr["dF"][:,2];s={"robot_on_environment":1.,"environment_on_robot":-1.}[sign]   # robot_on_environment: a hanging load adds +m*g to Fz; environment_on_robot: -m*g
    out.update(target_frames=[int(pr["target"].min()),int(pr["target"].max())],distinct_reference_frames=int(len(set(pr["ref"].tolist()))),
        contiguous_blocks=int(len(np.split(pr["target"],np.where(np.diff(pr["target"])>1)[0]+1))),
        posture_distance_rad=dict(mean=float(pr["dist"].mean()),max=float(pr["dist"].max())),speed_rad_s=dict(mean=float(pr["speed"].mean()),max=float(pr["speed"].max())),
        speed_difference_rad_s_max=float(pr["dspeed"].max()),ee_acceleration_m_s2=dict(mean=float(pr["acc"].mean()),max=float(pr["acc"].max())),
        dFz_N=dict(median=float(np.median(dFz)),mean=float(dFz.mean()),std=float(dFz.std(ddof=1)) if n>1 else None,min=float(dFz.min()),max=float(dFz.max())),
        dF_horizontal_N=dict(median_abs=float(np.median(np.linalg.norm(pr["dF"][:,:2],axis=1))),median_x=float(np.median(pr["dF"][:,0])),median_y=float(np.median(pr["dF"][:,1]))),
        mass_kg_median=float(s*np.median(dFz)/g),mass_kg_mean=float(s*dFz.mean()/g))
    if boot:
        bl=blocks_of(pr["target"],boot["block_frames"]);rng=np.random.default_rng(boot["seed"])
        if len(bl)>=3:
            med=[np.median(dFz[np.concatenate([bl[i] for i in rng.integers(0,len(bl),len(bl))])]) for _ in range(boot["samples"])]
            out["block_bootstrap"]=dict(blocks=len(bl),dFz_median_percentiles_5_50_95_N=np.percentile(med,[5,50,95]).tolist(),
                mass_kg_percentiles_5_50_95=sorted((s*np.percentile(med,[5,50,95])/g).tolist()),label="conditional on the selected pairing rule and the single reference block; not a calibrated confidence interval")
        else:out["block_bootstrap"]=dict(blocks=len(bl),label="fewer than 3 contiguous blocks; no resampling")
    return out

def estimate_mass(cfg):
    mc=cfg["mass_estimation"];g=float(cfg["gravity_m_s2"]);d=load_lift(cfg,mc);w=mc["windows"];sign=mc["wrench_sign"];other="environment_on_robot" if sign=="robot_on_environment" else "robot_on_environment"
    empty=frames_in(w["empty"]);loaded=frames_in(w["loaded"]);control=frames_in(w["empty_control"]);initial=np.arange(*w["empty"][0]);dsp=mc["max_speed_difference_rad_s"]
    grid=[];gr=mc["grid"]
    for r in gr["posture_radius_rad"]:
        for vmax in gr["max_speed_rad_s"]:
            for amax in gr["max_acceleration_m_s2"]:
                rule=dict(posture_radius_rad=r,max_speed_rad_s=vmax,max_acceleration_m_s2=amax)
                grid.append(dict(rule=rule,loaded_vs_empty=pair_stats(pair_frames(d,loaded,empty,r,vmax,dsp,amax),g,sign),
                    empty_control_vs_empty=pair_stats(pair_frames(d,control,initial,r,vmax,dsp,amax),g,sign)))
    sel=mc["selected"];pr=pair_frames(d,loaded,empty,sel["posture_radius_rad"],sel["max_speed_rad_s"],dsp,sel["max_acceleration_m_s2"])
    st=pair_stats(pr,g,sign,mc["block_bootstrap"]);st_other=pair_stats(pr,g,other)
    ctrl_wide=pair_stats(pair_frames(d,control,initial,max(gr["posture_radius_rad"]),sel["max_speed_rad_s"],dsp,sel["max_acceleration_m_s2"]),g,sign)
    # empty rest vs empty rest: both still, both unloaded, postures ~0.35 rad apart; any wrench difference here is posture-dependent estimator bias
    still=initial[np.linalg.norm(d["qd"][initial],axis=1)<0.02];moving=initial[np.linalg.norm(d["qd"][initial],axis=1)>0.3]
    rest=dict(initial_frames=[int(still.min()),int(still.max())],final_frames=[int(control.min()),int(control.max())],
        posture_distance_rad=float(np.linalg.norm(d["q"][still].mean(0)-d["q"][control].mean(0))),
        dF_final_minus_initial_N=(d["F"][control,:3].mean(0)-d["F"][still,:3].mean(0)).tolist(),
        motion_onset=dict(first_moving_frame=int(moving.min()),Fz_N=float(d["F"][moving.min(),2]),Fz_rest_N=float(d["F"][still,2].mean()),note="Fz change when the empty arm starts moving: velocity-dependent (friction) estimator bias, excluded from the estimate by the speed filters"))
    # secondary baselines at the selected pairs: 3-nearest reference mean and a global linear regression of the empty wrench on joint position (posture extrapolation; diagnostic only)
    alt={}
    if len(pr["target"]):
        D=np.linalg.norm(d["q"][pr["target"]][:,None]-d["q"][empty][None],axis=2);k3=np.argsort(D,axis=1)[:,:3]
        alt["knn3_dFz_median_N"]=float(np.median(d["F"][pr["target"],2]-d["F"][empty][k3][:,:,2].mean(1)))
        X=np.c_[np.ones(len(empty)),d["q"][empty]];beta=np.linalg.lstsq(X,d["F"][empty,2],rcond=None)[0]
        alt["linear_q_dFz_median_N"]=float(np.median(d["F"][pr["target"],2]-np.c_[np.ones(len(pr["target"])),d["q"][pr["target"]]]@beta))
    # dynamic model-error diagnostic: Fz regressed on EE vertical acceleration inside each window (not a payload measurement)
    def slope(fr):c=np.polyfit(d["a"][fr,2],d["F"][fr,2],1);return dict(N_per_m_s2=float(c[0]),intercept_N=float(c[1]),frames=int(len(fr)))
    dyn=dict(loaded=slope(loaded),empty=slope(empty),note="slope magnitudes of order 1 N per m/s^2 are robot-model error, not the payload; dynamic frames are excluded from the estimate")
    probe=np.arange(*w["contact_probe"]);i=probe[d["F"][probe,2].argmin()]
    sign_report=dict(configured_convention=sign,
        documentation="libfranka RobotState O_F_ext_hat_K: estimated external wrench on the stiffness frame in base coordinates; forces applied by the robot to the environment are positive, forces applied by the environment on the robot are negative (https://frankarobotics.github.io/libfranka/latest/structfranka_1_1RobotState.html)",
        physical_model="environment-on-robot force of a rigidly held object: F = m*(g_world - a_com), g_world = [0,0,-9.81] in base; the recorded field equals -F under robot_on_environment and +F under environment_on_robot",
        mass_rule=f"{sign}: m = {'+' if sign=='robot_on_environment' else '-'}dFz/g for quasi-static pairs; the opposite convention flips the sign of every mass below",
        metadata_states_convention=False,
        rest_bias_N=dict(initial_rest=d["F"][initial[:60],:3].mean(0).tolist(),final_rest=d["F"][control,:3].mean(0).tolist(),note="non-zero empty wrench at rest: configured ee_mass/load_mass are robot settings, not a measurement of the hand; a constant vertical bias cancels in matched differences only if the posture is matched"),
        contact_probe=dict(frames=w["contact_probe"],min_Fz_frame=int(i),min_Fz_N=float(d["F"][i,2]),window_median_Fz_N=float(np.median(d["F"][probe,2])),ee_z_m=float(d["p"][i,2]),
            note="single-frame transient near the lowest approach height; a table pushing the hand up reads negative under robot_on_environment and positive under environment_on_robot; weak evidence only (15 Hz, not verified as contact)"))
    n=st.get("pairs",0);m=st.get("mass_kg_median",np.nan);ctrl=ctrl_wide.get("dFz_N",{}).get("median",rest["dF_final_minus_initial_N"][2])
    reasons=[]
    if n<mc["min_pairs"]:reasons.append(f"only {n} pairs (min {mc['min_pairs']})")
    if n and st["distinct_reference_frames"]<5:reasons.append(f"only {st['distinct_reference_frames']} distinct reference frames, all from one contiguous empty block")
    if n and not m>0:reasons.append(f"signed mass {m:.4f} kg is not positive under the configured convention {sign}")
    if n and abs(ctrl)>=0.5*abs(st["dFz_N"]["median"]):reasons.append(f"empty-vs-empty control dFz {ctrl:.3f} N (rest vs rest, {rest['posture_distance_rad']:.2f} rad apart) is comparable to the loaded signal {st['dFz_N']['median']:.3f} N")
    if n and st["dF_horizontal_N"]["median_abs"]>abs(st["dFz_N"]["median"]):reasons.append(f"horizontal wrench change {st['dF_horizontal_N']['median_abs']:.3f} N exceeds the vertical change; a gravity load would be vertical")
    quality="not_identified" if reasons else "provisional"
    summary=dict(status="bounded analysis of the recorded external-wrench estimate; provisional, pending review; box.mass_kg in the config is unchanged",
        adopted=False,suggested_mass_kg=float(m) if quality=="provisional" else None,quality=quality,reasons=reasons,
        signed_mass_kg={sign:dict(median=st.get("mass_kg_median"),mean=st.get("mass_kg_mean")),other:dict(median=st_other.get("mass_kg_median"),mean=st_other.get("mass_kg_mean"))},
        sign=sign_report,selected_rule=dict(sel,max_speed_difference_rad_s=dsp,reference="nearest empty frame in joint space (Euclidean over 7 joints)",estimator="median of per-pair dFz"),
        selected=st,empty_control_paired_at_widest_radius=ctrl_wide,empty_control_rest_vs_rest=rest,secondary_baselines=alt,dynamic_regression=dyn,sensitivity_grid=grid,
        windows=w,gravity_m_s2=g,ee_acceleration_filter=mc["acceleration_filter"],provenance=dict(d["meta"],root_review_notes=mc.get("review_notes",[])),
        limits=["The external wrench is a model-based estimate from joint torques (robot dynamics, friction, configured hand inertia); its posture-dependent bias is of the order of the signal unless the comparison posture is matched.",
                "Loaded quasi-static frames come within 0.2 rad of only a handful of empty frames, all in the final rest block; there is no independent empty capture at the loaded postures.",
                "Pairs are serially correlated (15 Hz within one slow descent); the block-bootstrap spread is conditional on the rule and not a calibrated interval.",
                "A filled coffee-bean box of the configured dimensions is qualitatively light; this is a plausibility remark, not a prior or a measurement.",
                "For the passive table-release friction fit the mass scale cancels under the uniform-density Coulomb model, so an unidentified mass does not invalidate those fits."])
    out=resolve(cfg,mc["output"]);out.mkdir(parents=True,exist_ok=True);(out/"summary.json").write_text(json.dumps(summary,indent=1,default=float))
    np.savez_compressed(out/"pairs.npz",**{k:v for k,v in pr.items()},frames_empty=empty,frames_loaded=loaded)
    plot_mass(d,w,pr,grid,rest["dF_final_minus_initial_N"][2],sign,g,out/"mass_diagnostics.png");return summary

def plot_mass(d,w,pr,grid,ctrl_dFz,sign,g,path):
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    fig,ax=plt.subplots(2,2,figsize=(13,8));n=np.arange(len(d["t"]))
    a=ax[0,0];a.plot(n,d["F"][:,2],lw=.8,label="Fz recorded");a.plot(n,d["F"][:,0],lw=.5,alpha=.6,label="Fx");a.plot(n,d["F"][:,1],lw=.5,alpha=.6,label="Fy")
    for lo,hi in w["empty"]:a.axvspan(lo,hi,color="C2",alpha=.12)
    for lo,hi in w["loaded"]:a.axvspan(lo,hi,color="C3",alpha=.12)
    a.plot(pr["target"],d["F"][pr["target"],2],"k.",ms=4,label="paired loaded");a.plot(pr["ref"],d["F"][pr["ref"],2],"kx",ms=5,label="paired reference")
    a.set_xlabel("frame");a.set_ylabel("external wrench force [N], base frame");a.legend(fontsize=7,ncol=3);a.set_title("green: empty windows, red: loaded window",fontsize=9)
    a=ax[0,1]
    if len(pr["target"]):
        sc=a.scatter(pr["dist"],pr["dF"][:,2],c=pr["speed"],s=18,cmap="viridis");fig.colorbar(sc,ax=a,label="loaded |qdot| [rad/s]")
        a.axhline(np.median(pr["dF"][:,2]),color="k",lw=.8,ls="--",label="median dFz")
    a.axhline(ctrl_dFz,color="C1",lw=.8,ls=":",label="empty rest vs empty rest (control, unloaded)")
    a.axhline(0,color="gray",lw=.5);a.set_xlabel("joint-space posture distance to reference [rad]");a.set_ylabel("dFz = Fz_loaded - Fz_empty [N]");a.legend(fontsize=7);a.set_title("selected rule pairs",fontsize=9)
    a=ax[1,0]
    for i,c in enumerate(grid):
        lv,ce=c["loaded_vs_empty"],c["empty_control_vs_empty"];r=c["rule"]
        if lv.get("pairs"):a.errorbar(i,lv["mass_kg_median"],yerr=(lv["dFz_N"]["std"] or 0)/g,fmt="o",color="C3",ms=4,capsize=2)
        a.annotate(f"n={lv.get('pairs',0)}",(i,0),fontsize=6,ha="center",va="bottom",xytext=(0,2),textcoords="offset points")
    s={"robot_on_environment":1,"environment_on_robot":-1}[sign];a.axhline(s*ctrl_dFz/g,color="C1",lw=.8,ls=":",label="empty rest vs empty rest / g (control)")
    a.set_xticks(range(len(grid)));a.set_xticklabels([f"r{c['rule']['posture_radius_rad']}\nv{c['rule']['max_speed_rad_s']}\na{c['rule']['max_acceleration_m_s2']}" for c in grid],fontsize=6)
    a.axhline(0,color="gray",lw=.5);a.set_ylabel(f"signed mass [kg] under {sign}");a.legend(fontsize=7);a.set_title("sensitivity grid: loaded-vs-empty median (bar: pair std / g)",fontsize=8)
    a=ax[1,1]
    if len(pr["target"]):
        for i,c in enumerate("xyz"):a.plot(pr["target"],pr["dF"][:,i],".-",ms=4,lw=.6,label=f"dF{c}")
        a.plot(pr["target"],pr["a_z"],"--",lw=.6,color="gray",label="loaded a_z [m/s^2]")
    a.axhline(0,color="gray",lw=.5);a.set_xlabel("loaded frame");a.set_ylabel("matched wrench change [N]");a.legend(fontsize=7);a.set_title("per-pair components: a vertical load would change only dFz",fontsize=9)
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)

# ----------------------------------------------------------------------------- candidate staging for integration (mode: prepare; no fits)
def read_m3t(path):
    """Benchmark backend NPZ (frame_indices, times, poses_cam = top_from_object at the geometric centre, valid).
    valid_pose (structural) = backend valid & finite proper SE(3); returned = the NPZ `returned` flag if present, else finite poses. Neither is review acceptance."""
    with np.load(path,allow_pickle=True) as d:
        P=d["poses_cam"].astype(float);f=d["frame_indices"].astype(int);t=d["times"].astype(float);n=len(f)
        if P.shape!=(n,4,4) or t.shape!=(n,) or d["valid"].shape!=(n,):raise ValueError(f"{path}: inconsistent shapes {P.shape} {t.shape} {d['valid'].shape}")
        if len(np.unique(f))!=n or np.any(np.diff(f)<=0) or np.any(np.diff(t)<=0):raise ValueError(f"{path}: frame_indices must be strictly increasing and times increasing")
        fin=np.isfinite(P).all((1,2));R=P[fin,:3,:3]
        if fin.any() and np.abs(P[fin,3]-[0,0,0,1]).max()>1e-9:raise ValueError(f"{path}: homogeneous last row is not [0,0,0,1]")
        ok=fin.copy();ok[fin]=(np.abs(np.einsum("nji,njk->nik",R,R)-np.eye(3)).max((1,2))<1e-3)&(np.abs(np.linalg.det(R)-1)<1e-3)
        return dict(frames=f,times=t,poses=P,returned=d["returned"].astype(bool) if "returned" in d.files else fin,valid=d["valid"].astype(bool)&ok,
            status=d["status"].astype(str) if "status" in d.files else np.where(d["valid"],"returned","not returned"),settings=json.loads(str(d["settings"])),path=str(path))

def hardware_frames(root,clip):
    """Distinct top hardware captures of a benchmark clip: sorted frame ids and their capture times (duplicate encoded video frames are absent here)."""
    with np.load(root/clip/"timestamps.npz",allow_pickle=True) as t:ids=t["top_frame_ids"].astype(int);ts=t["top_times_s"].astype(float)
    if len(np.unique(ids))!=len(ids) or np.any(np.diff(ts)<=0):raise ValueError(f"{clip}: timestamps.npz has duplicate frames or non-increasing times")
    return ids,dict(zip(ids.tolist(),ts.tolist()))

def check_times(frames,times,hw):
    """Backend rows must be distinct hardware captures with exactly the hardware capture time; raises otherwise. Returns the max deviation."""
    ids,ref=hw
    if len(np.unique(frames))!=len(frames) or np.any(np.diff(times)<=0):raise ValueError("duplicate frames or non-increasing times in backend rows")
    unknown=[int(f) for f in frames if int(f) not in ref]
    if unknown:raise ValueError(f"backend frames not in hardware timestamps: {unknown}")
    err=np.array([abs(ref[int(f)]-tt) for f,tt in zip(frames,times)],dtype=float)
    if len(err) and err.max()>1e-6:raise ValueError(f"backend times deviate from hardware capture times by up to {err.max():.3e} s")
    return dict(max_abs_s=float(err.max()) if len(err) else 0.,rows=int(len(frames)))

def coverage(frames,valid,hw,lo,hi):
    """Frame bookkeeping over the video-frame window [lo, hi): expected distinct hardware frames, frames without a valid pose, hardware frames without a backend row, encoded duplicates."""
    ids=hw[0];expected=ids[(ids>=lo)&(ids<hi)];have=dict(zip(frames.tolist(),valid.tolist()))
    return dict(expected_hardware_frames=expected.tolist(),missing_pose_frames=[int(f) for f in expected if not have.get(int(f),False)],
        absent_backend_row_frames=[int(f) for f in expected if int(f) not in have],omitted_duplicate_video_frames=sorted(set(range(lo,hi))-set(expected.tolist())))

def media(cfg,ic,run,clip,keep=None):
    """Links to the existing videos and overlays (no copies); overlays optionally restricted to names containing one of `keep`."""
    out={"top_video":str(resolve(cfg,ic["dataset_root"])/run/"top_color.mp4"),"side_video":str(resolve(cfg,ic["dataset_root"])/run/"side_color.mp4")}
    ov=sorted(str(p) for p in (resolve(cfg,ic["benchmark_root"])/clip/"evaluation").glob("*.mp4"));out["overlays"]=[p for p in ov if keep is None or any(k in Path(p).name for k in keep)];return out

def file_entry(path,out):
    return dict(file=str(path),file_relative_to_manifest=str(path.relative_to(out)))

def quats(R):
    """xyzw per row; NaN where the matrix is not finite."""
    q=np.full((len(R),4),np.nan);fin=np.isfinite(R).all((1,2))
    if fin.any():q[fin]=Rotation.from_matrix(R[fin]).as_quat()
    return q

def to_table(P,origin,basis):
    """Static table frame: p_table = B^T (p_cam - origin), R_table = B^T R_cam (basis columns are the table axes in the top camera)."""
    p=(P[:,:3,3]-origin)@basis;return p,quats(np.einsum("ij,njk->nik",basis.T,P[:,:3,:3]))

def rows_in(frames,windows):
    m=np.zeros(len(frames),bool)
    for lo,hi in windows:m|=(frames>=lo)&(frames<hi)
    return m

def windows_of(w):
    """[lo, hi] or a list of [lo, hi] windows -> list of windows."""
    return [list(w)] if len(w)==2 and not isinstance(w[0],(list,tuple)) else [list(x) for x in w]

def interval_labels(frames,intervals):
    lab=np.array(["unreviewed"]*len(frames),dtype=object)
    for iv in intervals:lab[(frames>=iv["start"])&(frames<iv["end"])]=iv["status"]
    return lab.astype(str)

def prepare(cfg):
    ic=cfg["integration_candidates"];pb=yaml.safe_load(resolve(cfg,ic["pose_benchmark_config"]).read_text());root=resolve(cfg,ic["benchmark_root"]);out=resolve(cfg,ic["output"]);out.mkdir(parents=True,exist_ok=True)
    clip_of=lambda name:next(c for c in pb["clips"] if c["name"]==name);event_of=lambda clip,name:next(e for e in clip["events"] if e["name"]==name)
    manifest=dict(generated_by="scripts/video_sysid.py prepare",date="2026-11-09",purpose="candidate trajectories staged for integration; no pose optimisation, no SIMPLE fit was run",
        flag_semantics=dict(returned="backend NPZ `returned` flag (tracker produced a pose), else finite pose",valid_pose="structural: backend valid and finite proper SE(3); NOT review acceptance",
            fit_eligible="row is in a currently configured primary fit (box throws in video_sysid.yaml) and valid_pose; false for every staged-only dataset",
            missing_pose_frames="distinct hardware captures in the window without a valid pose",absent_backend_row_frames="hardware captures without a backend row",
            omitted_duplicate_video_frames="video frame ids that are duplicate encodings of a hardware capture (not physical capture loss)"),
        candidates={})
    active_idx={t["index"] for t in cfg["throws"].values()}
    # ---- butter box, static table (run11): primary fit candidate in the legacy load_throws schema
    bc=ic["box_table"];clip=clip_of(bc["clip"]);obj=pb["objects"][clip["object"]];hw=hardware_frames(root,bc["clip"])
    with np.load(resolve(cfg,bc["calibration"]),allow_pickle=True) as c:
        origin=c["table_origin_top_camera"].astype(float);basis=c["table_basis_top_camera"].astype(float);dims=c["box_dimensions_m"].astype(float);com=str(c["com_assumption"])
        cal=dict(frame_ids=c["frame_ids"].astype(int),face=c["poses_top_camera_face"].astype(float),pos_table=c["positions_table_com"].astype(float),q_table=c["orientations_table"].astype(float))
    basis_ok=bool(np.abs(basis.T@basis-np.eye(3)).max()<1e-9 and abs(np.linalg.det(basis)-1)<1e-9)
    shift=np.eye(4);shift[2,3]=dims[2]/2;com_cal=cal["face"]@shift;fin=np.isfinite(com_cal).all((1,2));pt,qt=to_table(com_cal[fin],origin,basis);qr=cal["q_table"][fin]
    roundtrip=dict(position_max_m=float(np.abs(pt-cal["pos_table"][fin]).max()),quaternion_max=float(np.minimum(np.linalg.norm(qt-qr,axis=1),np.linalg.norm(qt+qr,axis=1)).max()),rows=int(fin.sum()))
    if not (basis_ok and roundtrip["position_max_m"]<1e-9 and roundtrip["quaternion_max"]<1e-9):raise ValueError(f"table frame check failed: basis_ok={basis_ok}, roundtrip={roundtrip}")
    if not np.allclose(dims,obj["dimensions_m"],atol=1e-6):raise ValueError("box dimensions differ between calibration NPZ and pose_benchmark.yaml")
    cols={k:[] for k in ("frame_ids","capture_times_seconds","poses_top_camera","throw_index","valid_pose","returned","fit_eligible","event","role","review_status","m3t_status")};events=[];tmax=0.
    for name,role in bc["events"].items():
        ev=event_of(clip,name);m=read_m3t(root/bc["clip"]/"backends"/(bc.get("backend_overrides") or {}).get(name,bc["backend"].format(event=name)));idx=int(name.replace("throw",""))-1;active=idx in active_idx
        sel=rows_in(m["frames"],[[ev["start"],ev["fit_end"]]]);n=int(sel.sum());tmax=max(tmax,check_times(m["frames"][sel],m["times"][sel],hw)["max_abs_s"])
        j={f:i for i,f in enumerate(cal["frame_ids"].tolist())};shared=[(k,j[f]) for k,f in zip(np.where(sel&m["valid"])[0],m["frames"][sel&m["valid"]]) if f in j and np.isfinite(com_cal[j[f]]).all()]
        dcom=[float(np.linalg.norm(m["poses"][k,:3,3]-com_cal[i,:3,3])) for k,i in shared]
        for k,v in zip(("frame_ids","capture_times_seconds","poses_top_camera","valid_pose","returned","m3t_status"),(m["frames"][sel],m["times"][sel],m["poses"][sel],m["valid"][sel],m["returned"][sel],m["status"][sel])):cols[k].append(v)
        cols["fit_eligible"].append(m["valid"][sel]&active);cols["throw_index"].append(np.full(n,idx));cols["event"].append(np.full(n,name));cols["role"].append(np.full(n,role));cols["review_status"].append(np.full(n,ev["review"]["status"]))
        events.append(dict(event=name,legacy_throw_index=idx,role=role,fit_interval=[ev["start"],ev["fit_end"]],track_end=ev["track_end"],review=ev["review"],rows_in_fit_interval=n,
            frames_present=m["frames"][sel].tolist(),valid_rows=int((sel&m["valid"]).sum()),fit_eligible_rows=int((sel&m["valid"]).sum()) if active else 0,**coverage(m["frames"],m["valid"],hw,ev["start"],ev["fit_end"]),
            source=m["path"],init_frame=m["settings"]["init_frame"],in_active_fit=active,
            centre_disagreement_vs_table_releases_m=dict(shared_rows=len(dcom),median=float(np.median(dcom)) if dcom else None,max=float(max(dcom)) if dcom else None,
                note="disagreement between two related image fits (M3T vs textured-face stereo/PnP) at shared valid rows; not an accuracy measure")))
    C={k:np.concatenate(v) for k,v in cols.items()};p_tab,q_tab=to_table(C["poses_top_camera"],origin,basis)
    np.savez_compressed(out/"box_table.npz",frame_ids=C["frame_ids"],capture_times_seconds=C["capture_times_seconds"],positions_table_com=p_tab,orientations_table=q_tab,throw_index=C["throw_index"],
        valid_pose=C["valid_pose"],post_release_candidate=np.ones(len(C["frame_ids"]),bool),fit_eligible=C["fit_eligible"],box_dimensions_m=dims,com_assumption=com,poses_top_camera=C["poses_top_camera"],returned=C["returned"],
        event=C["event"].astype(str),role=C["role"].astype(str),review_status=C["review_status"].astype(str),m3t_status=C["m3t_status"].astype(str),table_origin_top_camera=origin,table_basis_top_camera=basis,
        coordinate_frame="static run11 table frame from table_releases calibration (origin/basis in top camera); conditional on the recorded stereo scale, not ground truth",
        pose_source="M3T textured top+side per event, geometric-centre origin; rows = event fit interval [start, fit_end) only, invalid rows kept as NaN, absent backend rows absent",
        review="root visual review 2026-11-09 (configs/pose_benchmark.yaml run11_events_30_439); candidate rows are conditional on that review, not certified noise; fit_eligible marks only the configured primary throws")
    manifest["candidates"]["box_table"]=dict(**file_entry(out/"box_table.npz",out),status="runnable_box_table_for_exploratory_fit",object=clip["object"],support=clip["support"],run=clip["run"],
        coordinate_frame="table (static, run11 calibration)",geometry=dict(dimensions_m=dims.tolist(),source=obj["dimension_source"],symmetry=obj["symmetry"]),com_assumption=com,
        rows=int(len(C["frame_ids"])),valid_rows=int(C["valid_pose"].sum()),fit_eligible_rows=int(C["fit_eligible"].sum()),events=events,
        active_fit=dict(config_throws=cfg["throws"],min_rows_per_throw=cfg["min_rows_per_throw"],output=str(resolve(cfg,cfg["output"])),observation_weights=dict(cfg["observation_weights"],note="assumed whitening scales, not calibration-derived")),
        checks=dict(table_basis_orthonormal_right_handed=basis_ok,calibration_roundtrip=dict(roundtrip,quaternion_metric="rowwise min(|q-ref|,|q+ref|), max over rows"),backend_times_vs_hardware=dict(max_abs_s=tmax,asserted_below_s=1e-6)),
        media=media(cfg,ic,clip["run"],bc["clip"],keep=list(bc["events"])),calibration=str(resolve(cfg,bc["calibration"])))
    # ---- butter box on the moving tray (runs 1-4): full M3T tracks, top-camera frame; needs a support-motion model before any fit
    for run,cname in ic["tray_runs"].items():
        clip=clip_of(cname);hw=hardware_frames(root,cname);m=read_m3t(root/cname/"backends/m3t_top_side.npz");tr=clip["tracking_review"];lab=interval_labels(m["frames"],tr["intervals"])
        tc=check_times(m["frames"],m["times"],hw);cov=coverage(m["frames"],m["valid"],hw,clip["start"],clip["end"]);views=m["settings"].get("views");tex=m["settings"].get("texture")
        np.savez_compressed(out/f"tray_{run}.npz",frame_ids=m["frames"],capture_times_seconds=m["times"],poses_top_camera=m["poses"],positions_top_camera=m["poses"][:,:3,3],orientations_top_camera=quats(m["poses"][:,:3,:3]),
            valid_pose=m["valid"],returned=m["returned"],fit_eligible=np.zeros(len(m["frames"]),bool),m3t_status=m["status"],review_interval_status=lab,box_dimensions_m=np.array(obj["dimensions_m"]),com_assumption=com,
            coordinate_frame="top camera (no static table plane: the refinement observations carry NaN table origin/basis for the moving tray)",
            pose_source=f"M3T {views}, texture={tex}, single initialisation from silhouette_v4 at frame {m['settings'].get('init_frame')}, no resets; valid_pose is structural (finite proper SE(3)), not review acceptance; no row is fit_eligible",
            review_status=tr["status"],review_accepted=False,active=False)
        manifest["candidates"][f"tray_{run}"]=dict(**file_entry(out/f"tray_{run}.npz",out),status="staged_requires_support_motion",object=clip["object"],support=clip["support"],run=run,coordinate_frame="top_camera",
            geometry=dict(dimensions_m=obj["dimensions_m"],source=obj["dimension_source"],symmetry=obj["symmetry"]),com_assumption=com,rows=int(len(m["frames"])),valid_rows=int(m["valid"].sum()),returned_rows=int(m["returned"].sum()),fit_eligible_rows=0,
            frame_range=[int(m["frames"].min()),int(m["frames"].max())],missing_pose_frames_count=len(cov["missing_pose_frames"]),absent_backend_row_frames=cov["absent_backend_row_frames"],omitted_duplicate_video_frames=cov["omitted_duplicate_video_frames"],
            tracking_review=tr,review_interval_rows={s:int((lab==s).sum()) for s in np.unique(lab)},checks=dict(backend_times_vs_hardware=tc,table_frame="unavailable (NaN origin/basis); tray motion must be modelled, not a stationary floor"),
            media=media(cfg,ic,run,cname),source=m["path"],arm=dict(texture=tex,views=views))
    # ---- red cube (run9): three provisional position tracks, top-camera frame, 24-fold symmetric orientation
    cc=ic["cube_table"];clip=clip_of(cc["clip"]);obj=pb["objects"][clip["object"]];hw=hardware_frames(root,cc["clip"]);parts=[];ev_out=[];tmax=0.;tex=None
    for name in cc["events"]:
        ev=event_of(clip,name);m=read_m3t(root/cc["clip"]/"backends"/cc["backend"].format(event=name));sel=rows_in(m["frames"],[[ev["start"],ev["fit_end"]]]);tmax=max(tmax,check_times(m["frames"][sel],m["times"][sel],hw)["max_abs_s"]);tex=m["settings"].get("texture")
        parts.append(dict(frame_ids=m["frames"][sel],capture_times_seconds=m["times"][sel],poses_top_camera=m["poses"][sel],valid_pose=m["valid"][sel],returned=m["returned"][sel],m3t_status=m["status"][sel],
            event=np.full(sel.sum(),name),review_status=np.full(sel.sum(),ev["review"]["status"])))
        ev_out.append(dict(event=name,fit_interval=[ev["start"],ev["fit_end"]],track_end=ev["track_end"],rows_in_fit_interval=int(sel.sum()),valid_rows=int((sel&m["valid"]).sum()),fit_eligible_rows=0,init_frame=m["settings"]["init_frame"],
            **coverage(m["frames"],m["valid"],hw,ev["start"],ev["fit_end"]),review=ev["review"],source=m["path"]))
    C={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(out/"cube_table.npz",**{k:(v.astype(str) if v.dtype.kind in "OU" else v) for k,v in C.items()},positions_top_camera=C["poses_top_camera"][:,:3,3],orientations_top_camera=quats(C["poses_top_camera"][:,:3,:3]),
        fit_eligible=np.zeros(len(C["frame_ids"]),bool),orientation_valid_for_full_SO3=False,symmetry=obj["symmetry"],cube_dimensions_m=np.array(obj["dimensions_m"]),com_assumption="uniform_density_geometric_center",active=False,review_accepted=False,
        coordinate_frame="top camera; no table transform applied (the old results/all_runs/run9 plane derives from a stale 25.77 mm geometry fit and is not promoted)",
        pose_source=f"M3T top+side, texture={tex}, per event from fixed-24 mm silhouette seeds; provisional position track, orientation is one of 24 equivalent representatives; no row is fit_eligible")
    manifest["candidates"]["cube_table"]=dict(**file_entry(out/"cube_table.npz",out),status="staged_requires_symmetry_handling",object=clip["object"],support=clip["support"],run=clip["run"],coordinate_frame="top_camera",
        geometry=dict(dimensions_m=obj["dimensions_m"],source=obj["dimension_source"],symmetry=obj["symmetry"],symmetry_note=obj["symmetry_note"]),com_assumption="uniform_density_geometric_center",
        rows=int(len(C["frame_ids"])),valid_rows=int(C["valid_pose"].sum()),fit_eligible_rows=0,events=ev_out,orientation_valid_for_full_SO3=False,
        checks=dict(backend_times_vs_hardware=dict(max_abs_s=tmax,asserted_below_s=1e-6),table_frame="not applied: stale-geometry plane in results/all_runs/run9 not promoted; an independent table transform is needed"),
        media=media(cfg,ic,clip["run"],cc["clip"],keep=list(cc["events"])),arm=dict(texture=tex))
    # ---- gray tape roll (run10): full M3T annulus track, top-camera frame; review status and arm come from pose_benchmark.yaml
    tc_=ic["tape_table"];clip=clip_of(tc_["clip"]);obj=pb["objects"][clip["object"]];arm=clip.get("selected_arm");backend=f"{arm}.npz" if arm else tc_["backend"];hw=hardware_frames(root,tc_["clip"])
    m=read_m3t(root/tc_["clip"]/"backends"/backend);tr=clip["tracking_review"];lab=interval_labels(m["frames"],tr["intervals"]);tcheck=check_times(m["frames"],m["times"],hw);cov=coverage(m["frames"],m["valid"],hw,clip["start"],clip["end"])
    pending=any(w in tr["status"] for w in ("awaiting","pending"));tex=m["settings"].get("texture");views=m["settings"].get("views")
    np.savez_compressed(out/"tape_table.npz",frame_ids=m["frames"],capture_times_seconds=m["times"],poses_top_camera=m["poses"],positions_top_camera=m["poses"][:,:3,3],axis_z_top_camera=m["poses"][:,:3,2],
        orientations_top_camera=quats(m["poses"][:,:3,:3]),valid_pose=m["valid"],returned=m["returned"],fit_eligible=np.zeros(len(m["frames"]),bool),m3t_status=m["status"],review_interval_status=lab,
        review_status=tr["status"],review_pending=pending,review_accepted=False,active=False,yaw_observable=False,
        annulus_m=json.dumps(obj["annulus"]),dimensions_m=np.array(obj["dimensions_m"]),geometry_status="provisional: outer dimensions from the old solid-cylinder silhouette fit, inner radius a visual proportion",
        coordinate_frame="top camera; no validated table transform (old results/all_runs/run10 plane not promoted)",
        pose_source=f"M3T {views}, texture={tex}, one initialisation at frame {m['settings'].get('init_frame')} from the old silhouette pose, no resets; valid_pose is structural availability, not acceptance; axial yaw unobservable; no row is fit_eligible")
    manifest["candidates"]["tape_table"]=dict(**file_entry(out/"tape_table.npz",out),status="staged_requires_ring_scene_and_validation",root_review_status=tr["status"],review_pending=pending,review_accepted=False,
        object=clip["object"],support=clip["support"],run=clip["run"],coordinate_frame="top_camera",
        geometry=dict(shape=obj["shape"],dimensions_m=obj["dimensions_m"],annulus=obj["annulus"],source=obj["dimension_source"],symmetry=obj["symmetry"]),com_assumption="uniform_density_geometric_center (annulus, provisional geometry)",
        rows=int(len(m["frames"])),valid_rows=int(m["valid"].sum()),returned_rows=int(m["returned"].sum()),fit_eligible_rows=0,frame_range=[int(m["frames"].min()),int(m["frames"].max())],
        missing_pose_frames_count=len(cov["missing_pose_frames"]),absent_backend_row_frames=cov["absent_backend_row_frames"],omitted_duplicate_video_frames=cov["omitted_duplicate_video_frames"],
        review_interval_rows={s:int((lab==s).sum()) for s in np.unique(lab)},tracking_review=tr,
        gaps=["current M3T track fails on the observable axis direction and on translation already before the hand pick-up (root review of both arms); no portion is promoted",
              "valid_pose/returned are tracker availability only; poses keep being returned after the pick-up although the track is lost",
              "tracking repair plus a ring contact model and an axis-aware (yaw-free) objective are needed before any fit","mass unknown; the blue tape asset's mass must not be reused"],
        checks=dict(backend_times_vs_hardware=tcheck),media=media(cfg,ic,clip["run"],tc_["clip"]),source=m["path"],
        arm=dict(selected_arm=arm,backend=backend,texture=tex,views=views,init_frame=m["settings"].get("init_frame")))
    # ---- robot lift (run5): mass source only
    ms=resolve(cfg,cfg["box"]["mass_source"]);mass=json.loads(ms.read_text()) if ms.exists() else {}
    clip=clip_of(f"{ic['robot_lift_run']}_box_full")
    manifest["candidates"]["robot_lift_run5"]=dict(status="mass_not_identified",run=ic["robot_lift_run"],object=clip["object"],support=clip["support"],no_trajectory_staged=True,
        reason="visual pose after the grasp is not accepted (tracking_review below); the lift is only a weighing attempt, which failed its controls",tracking_review=clip["tracking_review"],
        mass=dict(summary=str(ms),quality=mass.get("quality"),suggested_mass_kg=mass.get("suggested_mass_kg"),adopted=mass.get("adopted"),reasons=mass.get("reasons"),signed_mass_kg=mass.get("signed_mass_kg"),
            configured_box_mass_kg=cfg["box"]["mass_kg"],configured_status=cfg["box"]["mass_status"],note="0.25 kg is an assumption retained for the passive box model; the mass scale cancels in the uniform-density Coulomb friction fit"),
        media=media(cfg,ic,ic["robot_lift_run"],f"{ic['robot_lift_run']}_box_full"))
    manifest["dataset_review"]=pb.get("dataset_review",{})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=1,default=float));return manifest

# ----------------------------------------------------------------------------- moving-tray staging (mode: tray:<name>; no fits)
def robot_ee_at(path,times):
    """base_from_ee of the recorded robot state interpolated at the camera capture times (host clock). The robot hardware clock is mapped to the
    host clock by a linear fit to robot_read_time (jitter is reported); position linear, rotation slerp."""
    import h5py
    with h5py.File(path,"r") as f:thw=f["timestamps/robot_hw_seconds"][:];rr=f["timestamps/robot_read_time"][:];E=f["obs/ee_matrix"][:].reshape(-1,4,4);grasp=f["obs/gripper_is_grasped"][:].astype(int);width=f["obs/gripper_width"][:]
    keep=np.r_[True,np.diff(thw)>0];dup=int((~keep).sum());thw,rr,E=thw[keep],rr[keep],E[keep]   # repeated robot samples (frozen clock, e.g. run2 tail) are dropped, never interpolated across
    c=np.polyfit(thw,rr,1);te=np.polyval(c,thw);jit=rr-te;sl=Slerp(te,Rotation.from_matrix(E[:,:3,:3]));tq=np.clip(times,te[0],te[-1])
    T=np.tile(np.eye(4),(len(times),1,1));T[:,:3,:3]=sl(tq).as_matrix();T[:,:3,3]=np.column_stack([np.interp(tq,te,E[:,i,3]) for i in range(3)])
    return T,dict(clock_fit_slope=float(c[0]),read_time_jitter_s=dict(std=float(jit.std()),max_abs=float(abs(jit).max())),robot_samples=int(len(thw)),dropped_repeated_samples=dup,robot_clock_span=[float(te[0]),float(te[-1])],grasp_transitions=(np.where(np.diff(grasp)!=0)[0]+1).tolist(),gripper_width_m=dict(open=float(width.max()),closed=float(width.min())))

def stage_tray(cfg,name):
    """Stage the moving-tray observations of one run: tray 6-D track (image-based M3T of the asset mesh) and, if validated, the robot EE trajectory through
    a fitted camera-from-base correction and a rigid hand-from-tray relation (world_from_tray = cam_from_base @ base_from_ee @ ee_from_tray, held window
    only); box poses relative to the tray; eligibility masks (tray held, box structurally valid and review-clean, whole-box projection on the wall-free
    inner floor, resting); per-row tray-plane (xy) speed threshold flags; short candidate intervals; gravity in the camera frame.
    Two-sample screening: an interval is 'informative' only if it holds two consecutive rows above the sliding speed threshold whose source frame IDs are
    adjacent (frame difference 1). A lone threshold crossing (one row, or two crossings separated by a dropped frame) is treated as an isolated spike and
    screened out; the row-level 'sliding' flags are still saved unchanged. This is a screening heuristic on the smoothed in-plane relative speed (norm of the
    smoothed xy velocity of the box in the tray frame; the out-of-plane component is excluded as floor-clearance noise) (sustained
    crossing = candidate for relative motion), not a measurement of sliding or sticking and not proof of identifiability.
    Writes <output>/observations.npz (fit input, staged schema), summary.json, tray_fit.png, validation_overlays.jpg and one analysis video."""
    import cv2
    from support.moving_plane import TrayKinematics,fit_rigid_relation_multi,relation_residuals,FloorGeometry,box_corners,inv
    sm=cfg["support_models"][name];root=resolve(cfg,cfg["integration_candidates"]["benchmark_root"]);out=resolve(cfg,sm["output"]);out.mkdir(parents=True,exist_ok=True)
    pb=yaml.safe_load(resolve(cfg,cfg["integration_candidates"]["pose_benchmark_config"]).read_text());clip_of=lambda n:next(c for c in pb["clips"] if c["name"]==n)
    bclip=clip_of(sm["box_clip"]);tclip=clip_of(sm["tray_clip"]);obj=pb["objects"][bclip["object"]];dims=np.array(obj["dimensions_m"],float)
    box=read_m3t(root/sm["box_clip"]/"backends/m3t_top_side.npz");tray=read_m3t(root/sm["tray_clip"]/"backends/m3t_top_side.npz");hw=hardware_frames(root,sm["box_clip"])
    if not np.array_equal(box["frames"],tray["frames"]):raise ValueError("box and tray tracks must cover the same hardware captures")
    check_times(box["frames"],box["times"],hw);fr=box["frames"];t=box["times"];n=len(fr)
    cams=json.loads((root/sm["box_clip"]/"cameras.json").read_text());K=[np.array(cams["K_top"]),np.array(cams["K_side"])];Tside=np.array(cams["side_from_top"])
    minfo=json.loads((root/sm["tray_clip"]/"mesh"/f"{tclip['object']}.json").read_text());outline=np.array(minfo["outline_points"]);loops=minfo["loop_sizes"]
    floor=FloorGeometry(root/sm["tray_clip"]/"mesh"/f"{tclip['object']}.obj",**{k:float(v) for k,v in (sm.get("floor") or {}).items()})
    # ---- robot trajectory and rigid relation (validated against the image-based tray track)
    Tee,robot=robot_ee_at(resolve(cfg,sm["trajectory"]),t)
    robot_time_valid=(t>=robot["robot_clock_span"][0])&(t<=robot["robot_clock_span"][1])
    from support.calibration import load_cameras
    X0=inv(load_cameras(resolve(cfg,cfg["integration_candidates"]["dataset_root"])/sm["run"])[0]["top"]["T_base_camera"])   # recorded extrinsics: starting point only, never trusted silently
    rf=sm["relation_fit"];hw=windows_of(sm["held_window"]);rw=windows_of(rf["frames"])   # one held window per grasp; each grasp gets its own relation fit (a regrasp changes ee_from_tray)
    if len(rw)!=len(hw):raise ValueError("relation_fit.frames must give one window per held_window")
    held=rows_in(fr,hw);T_robot=np.full((n,4,4),np.nan);dpos=np.full(n,np.nan);drot=np.full(n,np.nan);fit_all=[];held_out=[];per_window=[]
    stat=lambda idx:dict(frames=int(len(idx)),position_mm=dict(median=float(1000*np.nanmedian(dpos[idx])),p90=float(1000*np.nanpercentile(dpos[idx],90)),max=float(1000*np.nanmax(dpos[idx]))),
        rotation_deg=dict(median=float(np.degrees(np.nanmedian(drot[idx]))),p90=float(np.degrees(np.nanpercentile(drot[idx],90))),max=float(np.degrees(np.nanmax(drot[idx]))))) if len(idx) else dict(frames=0)
    fits=[]
    for lo,hi in rw:
        cand=np.flatnonzero((fr>=lo)&(fr<hi)&tray["valid"]&robot_time_valid);ho=cand[::int(rf.get("holdout_stride",2))];fit_idx=np.setdiff1d(cand,ho);fits.append((fit_idx,ho));fit_all+=fit_idx.tolist();held_out+=ho.tolist()
    X,Ys=fit_rigid_relation_multi([(tray["poses"][fi],Tee[fi]) for fi,_ in fits],X0,weights=tuple(rf.get("weights",(0.005,0.02))))   # one camera-base extrinsic for the whole run, one hand-tray relation per grasp
    for (lo,hi),(hlo,hhi),(fit_idx,ho),Y in zip(rw,hw,fits,Ys):
        rows=np.flatnonzero((fr>=hlo)&(fr<hhi));dp,dr=relation_residuals(tray["poses"][rows],Tee[rows],X,Y);v=tray["valid"][rows];dpos[rows]=np.where(v,dp,np.nan);drot[rows]=np.where(v,dr,np.nan)
        T_robot[rows]=np.einsum("ij,njk->nik",X,Tee[rows])@Y   # the rigid relation holds only inside its held window: never extrapolated to free / released frames
        per_window.append(dict(held_window=[int(hlo),int(hhi)],relation_frames=[int(lo),int(hi)],fit_frames=stat(fit_idx),held_out_frames=stat(ho),
            ee_from_tray=dict(translation_m=Y[:3,3].tolist(),rotation_deg_xyz=np.degrees(Rotation.from_matrix(Y[:3,:3]).as_euler("xyz")).tolist())))
    fit_idx=np.array(fit_all,int);held_out=np.array(held_out,int);Y=Ys[0];dX=inv(X0)@X
    relation=dict(fit_frames=stat(fit_idx),held_out_frames=stat(held_out),windows=per_window,cam_from_base=X.tolist(),recorded_cam_from_base=X0.tolist(),robot=robot,
        extrinsic_correction_vs_recorded=dict(translation_mm=float(1000*np.linalg.norm(dX[:3,3])),rotation_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(dX[:3,:3]).as_rotvec())))),
        per_30_frames=[dict(start=int(a),position_mm_median=float(1000*np.nanmedian(dpos[(fr>=a)&(fr<a+30)])) if np.isfinite(dpos[(fr>=a)&(fr<a+30)]).any() else None,rotation_deg_median=float(np.degrees(np.nanmedian(drot[(fr>=a)&(fr<a+30)]))) if np.isfinite(drot[(fr>=a)&(fr<a+30)]).any() else None) for a in range(int(fr[0]),int(fr[-1])+1,30)],
        meaning="residual between the image-based tray track and the robot EE mapped through the fitted transforms (one cam_from_base for the run, one ee_from_tray per held window / grasp, fitted jointly); held-out frames were not used in the fit; the relation is rigid only while the tray is held and settled in the grasp")
    T_robot[~robot_time_valid]=np.nan   # no robot-driven support beyond the valid robot log
    src=sm.get("tray_source","robot_rigid");T_tray=(T_robot if src=="robot_rigid" else np.where(tray["valid"][:,None,None],tray["poses"],np.nan)).copy();T_tray[~held]=np.nan;tray_valid=held&np.isfinite(T_tray).all((1,2))
    # ---- gravity direction in the camera frame: robot base z (fitted extrinsic), run11 table normal and the M3T tray rest pose at its seed frame, all reported
    g=float(cfg["gravity_m_s2"]);g_robot=-X[:3,:3]@[0,0,1.];cal=np.load(resolve(cfg,cfg["integration_candidates"]["box_table"]["calibration"]));g_table=-cal["table_basis_top_camera"][:,2]
    first=int(np.flatnonzero(tray["valid"])[0]);g_rest=-tray["poses"][first,:3,2]   # actual M3T rest pose (two-view silhouette seed at the rest frame); the robot relation is never used outside the held window
    pre=np.flatnonzero(tray["valid"]&(fr<int(hw[0][0])));drift=np.degrees(np.arccos(np.clip(tray["poses"][pre,:3,2]@tray["poses"][first,:3,2],-1,1)))
    gsel={"robot_base_z":g_robot,"run11_table_normal":g_table,"tray_rest_normal":g_rest}[sm.get("gravity","robot_base_z")];gravity_world=g*gsel/np.linalg.norm(gsel)
    ang=lambda a,b:float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
    gravity=dict(selected=sm.get("gravity","robot_base_z"),vector_world=gravity_world.tolist(),robot_base_z_vs_run11_table_deg=ang(g_robot,g_table),robot_base_z_vs_tray_rest_deg=ang(g_robot,g_rest),tray_rest_vs_run11_table_deg=ang(g_rest,g_table),
        tray_rest=dict(frame=int(fr[first]),source="M3T image track at its seed frame (two-view silhouette fit of the tray at rest), not the robot relation"),
        m3t_track_normal_drift_before_grasp_deg=dict(frames=[int(fr[pre[0]]),int(fr[pre[-1]])+1],median=float(np.median(drift)),max=float(drift.max()),note="angle between the M3T tray normal and its seed-frame normal over the pre-grasp frames; context only, used nowhere"),
        note="direction only; the robot base is taken as vertical; disagreements of a few degrees are the extrinsic / tray-floor-slope / camera-stationarity uncertainty")
    # ---- box relative to the tray (asset frame), eligibility and sliding
    Rt=T_tray[:,:3,:3];pt=T_tray[:,:3,3];Pb=box["poses"];bv=box["valid"];r=np.full((n,3),np.nan);Q=np.full((n,3,3),np.nan)
    ok=bv&np.isfinite(T_tray).all((1,2));r[ok]=np.einsum("nji,nj->ni",Rt[ok],Pb[ok,:3,3]-pt[ok]);Q[ok]=np.einsum("nji,njk->nik",Rt[ok],Pb[ok,:3,:3])
    floor_z=np.full(n,np.nan);wall_free=np.zeros(n,bool);clear=np.full(n,np.nan)
    for k in np.flatnonzero(ok):
        c8=box_corners(r[k],Q[k],dims);c=c8[np.argsort(c8[:,2])[:4]];wall_free[k]=floor.footprint_free(c8);fz=floor.floor_z(c)   # wall test on the projection of all 8 corners (whole volume); clearance from the 4 lowest
        if np.isfinite(fz).any():floor_z[k]=float(np.nanmedian(fz));clear[k]=float(c[:,2].min()-floor_z[k])
    resting=np.isfinite(clear)&(np.abs(clear)<=float(sm["bottom_clearance_m"]))
    lab=interval_labels(fr,bclip["tracking_review"]["intervals"]);review_ok=np.array([not str(x).startswith(("caution","rejected","limited")) for x in lab])
    sgw,sgo=int(sm["smoothing"]["window"]),int(sm["smoothing"]["order"]);speed=np.full(n,np.nan)
    good=ok&tray_valid
    for run in np.split(np.flatnonzero(good),np.where(np.diff(np.flatnonzero(good))>1)[0]+1):   # contiguous runs only; no smoothing across gaps
        if len(run)>sgw:
            from scipy.signal import savgol_filter
            rs=savgol_filter(r[run,:2],sgw,sgo,axis=0);speed[run]=np.linalg.norm(np.gradient(rs,t[run],axis=0),axis=1)   # tray-plane (xy) speed only; z is floor-clearance noise, not sliding
    sliding=np.isfinite(speed)&(speed>float(sm["sliding_speed_m_s"]))
    eligible=ok&tray_valid&held&wall_free&resting&review_ok
    reason=np.array(["eligible" if e else ("no box pose" if not bv[k] else "tray not held" if not held[k] else "box review caution" if not review_ok[k] else "box projection off the free floor (wall/lip/outside)" if not wall_free[k] else "not resting on the floor" if not resting[k] else "tray pose unavailable") for k,e in enumerate(eligible)],dtype=object)
    # ---- intervals: each contiguous eligible run is one interval, kept if long enough; informative = two consecutive above-threshold rows with adjacent source frame IDs (lone crossings screened out)
    ivl=np.full(n,-1);intervals=[];mn=int(sm["min_interval_rows"])
    for chunk in np.split(np.flatnonzero(eligible),np.where(np.diff(np.flatnonzero(eligible))>1)[0]+1):
        if len(chunk)<mn:continue
        k=len(intervals);ivl[chunk]=k;sl=sliding[chunk];fz=float(np.nanmedian(floor_z[chunk]))
        pairs=int(np.sum(sl[:-1]&sl[1:]&(np.diff(fr[chunk])==1)));informative=pairs>0   # same threshold and saved per-row flag; two in a row on adjacent captures
        screening="sustained speed threshold" if informative else "isolated speed crossing" if sl.any() else "no speed crossing"
        intervals.append(dict(index=k,frames=[int(fr[chunk[0]]),int(fr[chunk[-1]])+1],rows=int(len(chunk)),duration_s=float(t[chunk[-1]]-t[chunk[0]]),sliding_rows=int(sl.sum()),adjacent_above_threshold_pairs=pairs,informative=bool(informative),screening=screening,
            plane_offset_m=fz,relative_speed_m_s=dict(median=float(np.nanmedian(speed[chunk])),max=float(np.nanmax(speed[chunk]))),relative_travel_mm=float(1000*np.linalg.norm(r[chunk[-1]]-r[chunk[0]])),
            tray_tilt_deg=dict(max=float(np.degrees(np.max(np.arccos(np.clip(-(Rt[chunk,:3,2]@gravity_world)/g,-1,1))))))))
    fit_eligible=eligible&np.array([ivl[k]>=0 and intervals[ivl[k]]["informative"] for k in range(n)])
    # ---- tray smoothing report over the held window (what the time-aware smoothing removes, peak derivatives, and the earlier index-based Savitzky-Golay peaks for comparison)
    from scipy.interpolate import CubicSpline;from scipy.signal import savgol_filter;from scipy.spatial.transform import RotationSpline
    smooth={}
    for key,P,v in (("selected_source",T_tray,tray_valid),("m3t_image_track",tray["poses"],tray["valid"]&held)):
        idx=np.flatnonzero(v);kin=TrayKinematics(t[idx],P[idx],sgw,sgo);smooth[key]=kin.residual_stats();dense=np.linspace(t[idx[0]],t[idx[-1]],4000);kd=kin.at(dense)
        R0=Rotation.from_matrix(P[idx[0],:3,:3]);old_r=RotationSpline(t[idx],R0*Rotation.from_rotvec(savgol_filter((R0.inv()*Rotation.from_matrix(P[idx,:3,:3])).as_rotvec(),sgw,sgo,axis=0)));old_p=CubicSpline(t[idx],savgol_filter(P[idx,:3,3],sgw,sgo,axis=0),axis=0)
        smooth[key]["peak_derivatives"]=dict(a0_m_s2=float(np.linalg.norm(kd["a0"],axis=1).max()),omega_rad_s=float(np.linalg.norm(kd["omega"],axis=1).max()),alpha_rad_s2=float(np.linalg.norm(kd["alpha"],axis=1).max()),
            previous_index_savgol=dict(a0_m_s2=float(np.linalg.norm(old_p(dense,2),axis=1).max()),alpha_rad_s2=float(np.linalg.norm(old_r(dense,2),axis=1).max())),note="time-aware smoothing on the irregular capture times vs the earlier sample-index Savitzky-Golay; real accelerations are not clamped")
    fin=np.isfinite(Q).all((1,2));qrel=np.full((n,4),np.nan);qrel[fin]=Rotation.from_matrix(Q[fin]).as_quat()
    settings=dict(sm,name=name,box_clip_review=bclip["tracking_review"]["status"],tray_clip_review=tclip["tracking_review"]["status"],generated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    np.savez_compressed(out/"observations.npz",frame_ids=fr,capture_times_seconds=t,poses_top_camera=Pb,positions_world_com=Pb[:,:3,3],orientations_world=quats(Pb[:,:3,:3]),
        throw_index=ivl,valid_pose=ok&tray_valid,post_release_candidate=eligible,fit_eligible=fit_eligible,box_dimensions_m=dims,com_assumption=str(obj.get("com_assumption","uniform_density_geometric_center")),
        support_kind="moving_plane",tray_source=src,tray_world_from_tray=T_tray,tray_world_from_tray_m3t=tray["poses"],tray_world_from_tray_robot=T_robot,tray_valid=tray_valid,tray_m3t_valid=tray["valid"],
        box_position_tray=r,box_orientation_tray=qrel,relative_speed_m_s=speed,sliding=sliding,floor_z_m=floor_z,bottom_clearance_m=clear,
        held=held,wall_free=wall_free,resting=resting,box_review_ok=review_ok,box_review_status=lab.astype(str),eligible=eligible,status=reason.astype(str),
        interval_index=np.array([i["index"] for i in intervals],int),interval_frames=np.array([i["frames"] for i in intervals],int).reshape(-1,2),interval_plane_offset_m=np.array([i["plane_offset_m"] for i in intervals],float),interval_informative=np.array([i["informative"] for i in intervals],bool),
        gravity_world=gravity_world,cam_from_base=X,ee_from_tray=np.array(Ys),held_windows=np.array(hw,int),relation_residual_position_m=dpos,relation_residual_rotation_rad=drot,settings=json.dumps(settings,default=float),
        coordinate_frame=f"world = top camera of {sm['run']}; tray_world_from_tray = world_from_(dustpan asset frame), NaN outside the held window (robot source = cam_from_base @ base_from_ee @ ee_from_tray, one pair per held window); the fit shifts each interval's tray frame by interval_plane_offset_m so that z = 0 is the inner floor under the box",
        review="tray track and relation checked by the agent on sampled overlays (2026-11-10), not root-reviewed; eligibility is geometric/structural, never accuracy")
    summary=dict(status="staged moving-tray observations; no fit run",run=sm["run"],tray_source=src,rows=int(n),
        interval_screening="two-sample heuristic: an interval is informative only if two consecutive rows above sliding_speed_m_s have adjacent source frame IDs; a lone crossing is screened out as a likely spike (screening of the smoothed tray-plane (xy) relative speed, out-of-plane component excluded; not measured sliding or sticking)",box_valid_rows=int(bv.sum()),tray_valid_rows=int(tray_valid.sum()),held_rows=int(held.sum()),eligible_rows=int(eligible.sum()),
        sliding_rows=int(sliding.sum()),fit_eligible_rows=int(fit_eligible.sum()),ineligible_reasons={str(k):int(v) for k,v in zip(*np.unique(reason[~eligible].astype(str),return_counts=True))},
        intervals=intervals,relation=relation,gravity=gravity,tray_smoothing=smooth,floor=dict(median_floor_z_m=floor.median_floor_z,floor_max_m=floor.floor_max,wall_margin_m=floor.margin,cell_m=floor.cell),
        box_review_intervals=bclip["tracking_review"]["intervals"],settings=settings,
        limitations=["The inner floor is sloped (about 1 to 4 mm back to front) and modelled as one plane per interval at the median floor height under the box; wall, lip and outside-footprint rows are excluded, not modelled.",
                     "Two-sample screening: interval.informative requires two consecutive rows above the sliding speed threshold with adjacent source frame IDs; an isolated crossing (one row, or crossings split by a dropped frame) is screened out as a likely spike. This screens the smoothed in-plane (tray xy) relative speed, it does not measure sliding or sticking, and a sustained crossing is a candidate for relative motion, not proof of identifiability. Intervals without a sustained crossing are not used for a friction fit and give no friction bound either: a lower bound would require verified sticking under known loads, which this screening does not establish.",
                     "Wall test: the convex hull of all 8 box corners projected on the tray floor map must lie on floor cells eroded by the wall margin (conservative for tilted boxes); the margin is not relaxed to gain rows.",
                     "Tray and box tracks are image fits conditional on the recorded stereo baseline; the robot-based tray trajectory is conditional on the fitted extrinsic correction and the rigid grasp.",
                     f"Box poses on the moving tray are the full-video M3T track ({bclip['tracking_review']['status']}); rows in caution / rejected / limited review intervals are excluded."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float))
    plot_tray(out/"tray_fit.png",fr,t,T_tray,tray["poses"],tray["valid"],T_robot,held,r,speed,eligible,intervals,ivl,sgw,sgo,src,sm["run"])
    frames_dir=root/sm["box_clip"]/"frames";tsn=np.load(root/sm["box_clip"]/"timestamps.npz");sids=tsn["side_frame_ids"];near=tsn["side_nearest_index"];tids=tsn["top_frame_ids"]
    edges=[(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)];bverts=np.array([[x,y,z] for x in (-dims[0]/2,dims[0]/2) for y in (-dims[1]/2,dims[1]/2) for z in (-dims[2]/2,dims[2]/2)])
    def proj(P,pose,Kk):x=P@pose[:3,:3].T+pose[:3,3];u=x@Kk.T;return u[:,:2]/u[:,2:],x[:,2]
    def draw(k,im,c,thick=1):
        cam=[np.eye(4),Tside][c];Kk=K[c]
        for P,col in ((tray["poses"][k],(0,200,255)),(T_tray[k],(0,255,0))):   # image track amber, selected (robot-rigid) green
            if np.isfinite(P).all():
                xy,z=proj(outline,cam@P,Kk);o=0
                if z.min()>0:
                    for m_ in loops:cv2.polylines(im,[np.rint(xy[o:o+m_]).astype(np.int32)],True,col,thick);o+=m_
        if np.isfinite(Pb[k]).all():
            xy,z=proj(bverts,cam@Pb[k],Kk);col=(0,255,0) if fit_eligible[k] else (255,200,0) if eligible[k] else (0,0,255)
            if z.min()>0:
                for a,b in edges:cv2.line(im,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),col,thick)
    writer=cv2.VideoWriter(str(out/f"{sm['run']}_tray_analysis.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),15/float(sm.get("video_slowdown",2)),(1280,560));lookup={int(f):i for i,f in enumerate(tids)}
    for k in range(n):
        f=int(fr[k]);sidx=int(sids[near[lookup[f]]]);ims=[cv2.imread(str(frames_dir/f"top/{f:05d}.png")),cv2.imread(str(frames_dir/f"side/{sidx:05d}.png"))]
        for c,im in enumerate(ims):draw(k,im,c);cv2.putText(im,f"{['top','side'][c]} f{[f,sidx][c]} t={t[k]-t[0]:.2f}s",(6,18),0,.5,(0,255,255),1)
        canvas=np.vstack([np.hstack(ims),np.zeros((80,1280,3),np.uint8)]);spd=f"{speed[k]:.3f} m/s" if np.isfinite(speed[k]) else "n/a"
        line=f"box: {reason[k]}"+(f" | motion {ivl[k]+1:02d} ({intervals[ivl[k]]['screening']}{'' if intervals[ivl[k]]['informative'] else ', screened out'})" if ivl[k]>=0 else "")+f" | in-plane speed {spd}"+(" above threshold" if sliding[k] else "")
        cv2.putText(canvas,line,(6,500),0,.5,(0,255,0) if fit_eligible[k] else (255,200,0) if eligible[k] else (0,0,255),1)
        cv2.putText(canvas,f"tray: amber = M3T track, green = {src} plane (held)"+(f" (res {1000*dpos[k]:.1f} mm / {np.degrees(drot[k]):.1f} deg)" if np.isfinite(dpos[k]) else "")+" | box: green = fit-eligible, blue = eligible, screened out, red = excluded",(6,522),0,.42,(0,255,255),1)
        cv2.putText(canvas,"eligibility = tray held + box structural/review-clean + whole-box projection on the free floor + resting; availability only, nothing is ground truth",(6,544),0,.42,(0,255,255),1)
        writer.write(canvas)
    writer.release()
    tiles=[]
    for f in sm.get("validation_frames",[]):   # held-out frames (not in the relation fit): both views, image track vs robot-rigid
        k=int(np.flatnonzero(fr==f)[0]);sidx=int(sids[near[lookup[f]]]);ims=[cv2.imread(str(frames_dir/f"top/{f:05d}.png")),cv2.imread(str(frames_dir/f"side/{sidx:05d}.png"))]
        for c,im in enumerate(ims):draw(k,im,c,2);cv2.putText(im,f"{['top','side'][c]} f{[f,sidx][c]} {'held-out' if k in held_out else 'in fit'} | residual {1000*dpos[k]:.1f} mm {np.degrees(drot[k]):.1f} deg",(6,18),0,.5,(0,255,255),1)
        tiles.append(np.hstack(ims))
    if tiles:cv2.imwrite(str(out/"validation_overlays.jpg"),np.vstack(tiles),[cv2.IMWRITE_JPEG_QUALITY,88])
    return summary

def plot_tray(path,fr,t,T_sel,T_m3t,m3t_valid,T_robot,held,r,speed,eligible,intervals,ivl,window,order,src,run="run4"):
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    from support.moving_plane import TrayKinematics
    tt=t-t[0];fig,ax=plt.subplots(4,1,figsize=(13,12),sharex=True);idx=np.flatnonzero(held&np.isfinite(T_sel).all((1,2)));kin=TrayKinematics(t[idx],T_sel[idx],window,order);dense=np.linspace(t[idx[0]],t[idx[-1]],2000);kd=kin.at(dense)   # one spline across all held windows: context plot only, the fit splines each interval separately
    for i,c in enumerate("xyz"):
        ax[0].plot(tt,np.where(m3t_valid,T_m3t[:,i,3],np.nan),".",ms=3,color=f"C{i}",alpha=.5,label=f"M3T image track {c}" if i==0 else None)
        ax[0].plot(tt,T_robot[:,i,3],"-",lw=.6,color=f"C{i}",alpha=.6,label="robot rigid (raw, held window only)" if i==0 else None);ax[0].plot(dense-t[0],kd["p"][:,i],"k-",lw=1,label=f"spline of {src}" if i==0 else None)
    ax[0].set_ylabel("tray origin, camera frame [m]");ax[0].legend(fontsize=7,ncol=3)
    R0=Rotation.from_matrix(T_robot[idx[0],:3,:3]);rv=lambda P:np.degrees((R0.inv()*Rotation.from_matrix(P)).as_rotvec())
    fm=m3t_valid&np.isfinite(T_m3t).all((1,2));a=np.full((len(fr),3),np.nan);a[fm]=rv(T_m3t[fm,:3,:3]);fh=np.isfinite(T_robot).all((1,2));b=np.full((len(fr),3),np.nan);b[fh]=rv(T_robot[fh,:3,:3]);d=rv(kd["R"])
    for i,c in enumerate("xyz"):ax[1].plot(tt,a[:,i],".",ms=3,color=f"C{i}",alpha=.5);ax[1].plot(tt,b[:,i],"-",lw=.6,color=f"C{i}",alpha=.6);ax[1].plot(dense-t[0],d[:,i],"k-",lw=1)
    ax[1].set_ylabel("tray rotation vector vs first held sample [deg]")
    ax[2].plot(dense-t[0],np.linalg.norm(kd["a0"],axis=1),label="|a0| tray origin [m/s^2]");ax[2].plot(dense-t[0],np.linalg.norm(kd["omega"],axis=1),label="|omega| [rad/s]");ax[2].plot(dense-t[0],np.linalg.norm(kd["alpha"],axis=1),label="|alpha| [rad/s^2]");ax[2].legend(fontsize=7);ax[2].set_ylabel("spline derivatives")
    for i,c in enumerate("xyz"):ax[3].plot(tt,r[:,i],".",ms=3,label=f"box in tray {c} [m]")
    ax3=ax[3].twinx();ax3.plot(tt,speed,"k-",lw=.7,label="tray-plane speed [m/s]");ax3.set_ylabel("tray-plane (xy) relative speed [m/s]");ax[3].set_ylabel("box position in the tray frame [m]");ax[3].legend(fontsize=7,loc="upper left");ax3.legend(fontsize=7,loc="upper right")
    for a_ in ax:
        for k in np.unique(ivl[ivl>=0]):m=ivl==k;a_.axvspan(tt[m].min(),tt[m].max(),color="green" if intervals[k]["informative"] else "orange",alpha=.12)
        a_.grid(alpha=.2)
    ax[3].set_xlabel("time since first capture [s]\ngreen spans = informative intervals (sustained speed threshold: two adjacent-frame rows above it); orange = eligible but screened out (isolated or no speed crossing)")
    fig.suptitle(f"{run} tray: raw samples vs smoothed spline ({src}, time-aware local polynomial {window}/{order} on a uniform grid, splines on the grid); nothing here is ground truth",fontsize=10);fig.tight_layout();fig.savefig(path,dpi=110);plt.close(fig)

# ----------------------------------------------------------------------------- observations
def load_throws(cfg):
    """One record per configured throw: actual times from the first valid post-release pose, table-frame COM positions, xyzw orientations."""
    if not cfg.get("throws"):raise ValueError("No accepted motion windows are configured for fitting.")
    with np.load(resolve(cfg,cfg["observations"]),allow_pickle=True) as d:
        dims=d["box_dimensions_m"];com=str(d["com_assumption"])
        if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6):raise ValueError(f"box dimensions differ: NPZ {dims.tolist()} vs config {cfg['box']['dimensions_m']}")
        if com!=cfg["box"]["com"]:raise ValueError(f"COM convention differs: NPZ '{com}' vs config '{cfg['box']['com']}'")
        out=[];kind=support_kind(cfg);moving=kind in MOVING;geom=None
        if moving and str(d["support_kind"])!="moving_plane":raise ValueError(f"config support.kind is {kind} but the NPZ is not a staged moving-plane file")
        if kind=="moving_tray":   # resolved HERE (parent), before any worker spawn: workers get the config without _dir and read the path from the throw record
            from support.moving_plane import read_collision_parts
            gpath=str(resolve(cfg,cfg["support"]["collision_geometry"]));g=read_collision_parts(gpath);want=cfg["support"].get("collision_geometry_sha256")
            if want and want!=g["parts_sha256"]:raise ValueError(f"collision geometry {gpath}: parts_sha256 {g['parts_sha256'][:12]} differs from the one frozen in the config ({want[:12]}); not the same geometry")
            geom=dict(collision_geometry=gpath,collision_geometry_sha256=g["parts_sha256"],collision_source=g["source"]["mesh"],collision_source_sha256=g["source"]["sha256"],collision_parts=int(g["part_count"]))
        for name,spec in cfg["throws"].items():
            lo,hi=spec["frames"];rows=(d["throw_index"]==spec["index"])&d["valid_pose"]&d["post_release_candidate"]&(d["frame_ids"]>=lo)&(d["frame_ids"]<hi)
            if "fit_eligible" in d.files and not spec.get("diagnostic",False):rows&=d["fit_eligible"].astype(bool)   # staged NPZs: only rows enabled for the configured primary fit; a diagnostic throw (compare mode) bypasses the flag locally, the NPZ is untouched
            frames=d["frame_ids"][rows];t=d["capture_times_seconds"][rows]
            p=d["positions_world_com"][rows] if moving else d["positions_table_com"][rows];q=d["orientations_world"][rows] if moving else d["orientations_table"][rows]
            if rows.sum()<spec.get("min_rows",cfg["min_rows_per_throw"]):raise ValueError(f"{name}: only {int(rows.sum())} accepted rows in frames [{lo},{hi})")
            if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(t).all()):raise ValueError(f"{name}: non-finite accepted observation")
            if np.any(np.diff(t)<=0):raise ValueError(f"{name}: capture times not strictly increasing")
            q=q/np.linalg.norm(q,axis=1,keepdims=True)
            rec=dict(name=name,index=int(spec["index"]),frames=frames,times=t-t[0],t_start=float(t[0]),positions=p,quaternions=q,
                gaps=int(np.sum(np.diff(frames)>1)),rows=int(rows.sum()),role=str(spec.get("role","primary")),diagnostic=bool(spec.get("diagnostic",False)))
            if "initial_linear_velocity_table" in d.files and not moving:   # optional (absent in every older NPZ): velocities of the first accepted row from a local fit, used as the start guess instead of finite differences
                v0,w0=d["initial_linear_velocity_table"][rows][0],d["initial_angular_velocity_table"][rows][0]
                if np.isfinite(v0).all() and np.isfinite(w0).all():rec.update(v0_fit=v0.astype(float),w0_fit=w0.astype(float))
            if moving:   # tray samples around the interval + gravity in the world (camera) frame; moving_plane: asset frame shifted to the interval's plane offset (z = 0 on the inner floor); moving_tray: UNshifted asset poses (the geometry carries the floor)
                pad=float((cfg["support"].get("tray_sample_pad_s",0.6)));ta=d["capture_times_seconds"];m=d["tray_valid"].astype(bool)&(ta>=t[0]-pad)&(ta<=t[-1]+pad)
                k=int(np.flatnonzero(d["interval_index"]==spec["index"])[0]);off=np.eye(4)
                if kind=="moving_plane":off[2,3]=float(d["interval_plane_offset_m"][k]);rec["plane_offset_m"]=float(d["interval_plane_offset_m"][k])
                else:rec.update(geom,staged_interval_plane_offset_m_unused=float(d["interval_plane_offset_m"][k]))
                rec.update(tray_t=ta[m],tray_poses=d["tray_world_from_tray"][m]@off,gravity_world=d["gravity_world"].astype(float),tray_source=str(d["tray_source"]))
            out.append(rec)
    return out

def initial_guess(throw):
    """Observed first pose, world velocities by finite differences of the first two accepted rows (or, when the NPZ provides them, the local-fit
    velocities of the first accepted row: v0_fit / w0_fit). Starting point only."""
    t,p,q=throw["times"],throw["positions"],throw["quaternions"];dt=t[1]-t[0]
    if "v0_fit" in throw:return dict(position=p[0].copy(),quaternion=q[0].copy(),linear_velocity=np.array(throw["v0_fit"],float),angular_velocity=np.array(throw["w0_fit"],float))
    v=(p[1]-p[0])/dt;R0,R1=Rotation.from_quat(q[0]),Rotation.from_quat(q[1]);w=(R1*R0.inv()).as_rotvec()/dt
    return dict(position=p[0].copy(),quaternion=q[0].copy(),linear_velocity=v,angular_velocity=w)

def layout(cfg,throws):
    """theta = [friction, (dpos3, drot3, v3, w3) per throw, (shared tray correction, only with cfg.tray_uncertainty)]; returns initial vector and (lower, upper) bounds."""
    s=cfg["initial_state"];initial=[cfg["friction"]["initial"]];lower=[cfg["friction"]["bounds"][0]];upper=[cfg["friction"]["bounds"][1]];guesses=[]
    for th in throws:
        g=initial_guess(th);guesses.append(g)
        centre=np.r_[np.zeros(3),np.zeros(3),g["linear_velocity"],g["angular_velocity"]]
        half=np.r_[np.full(3,s["position_m"]),np.full(3,s["rotation_rad"]),np.full(3,s["linear_velocity_m_s"]),np.full(3,s["angular_velocity_rad_s"])]
        initial+=centre.tolist();lower+=(centre-half).tolist();upper+=(centre+half).tolist()
    lay=tray_correction_layout(cfg)
    if lay:initial+=[0.]*lay["size"];lower+=lay["lower"].tolist();upper+=lay["upper"].tolist()   # zero-centred start, +- bound_sigmas sigma
    return np.array(initial),(np.array(lower),np.array(upper)),guesses

def unpack(theta,guesses):
    friction=float(theta[0]);states=[]
    for k,g in enumerate(guesses):
        x=theta[1+12*k:13+12*k];R=Rotation.from_rotvec(x[3:6])*Rotation.from_quat(g["quaternion"])
        states.append(dict(position=g["position"]+x[:3],quaternion=R.as_quat(),linear_velocity=x[6:9],angular_velocity=x[9:12]))
    return friction,states

# ----------------------------------------------------------------------------- optional shared latent-support correction (cfg.tray_uncertainty, support.kind moving_tray only)
TRAY_CORRECTION_NAMES=("bias_translation_m","bias_rotation_rad","clock_s","drift_translation_m","drift_rotation_rad")

def tray_correction_layout(cfg):
    """cfg.tray_uncertainty -> the shared correction block appended after every initial state, or None (absent / enabled: false: theta unchanged). The
    parameters are OBSERVED-minus-LATENT tray registration errors in the convention of support_sensitivity.perturb_support: bias_translation (3, world),
    bias_rotation (3, world-left rotation vector about the tray origin), clock (1: observed labels t_obs = t_latent - clock), and with `drift`
    drift_translation (3) + drift_rotation (3) reached linearly at phase = clip((t_obs - reference_time_s) / drift_duration_s, 0, 1); both times are
    explicit and absolute (same base as tray_t) so several windows share one phase convention. Priors: zero-centred, whitened by sigma; bounds +- bound_sigmas sigma."""
    tu=cfg.get("tray_uncertainty")
    if not tu or not tu.get("enabled",True):return None
    if support_kind(cfg)!="moving_tray":raise ValueError(f"tray_uncertainty needs support.kind moving_tray, not {support_kind(cfg)}")
    sg=tu["sigma"];sigma=[np.full(3,float(sg["translation_m"])),np.full(3,float(sg["rotation_rad"])),np.array([float(sg["clock_s"])])];names=list(TRAY_CORRECTION_NAMES[:3]);d=tu.get("drift");drift=bool(d and d.get("enabled",True));ref=dur=None
    if drift:
        ref,dur=float(d["reference_time_s"]),float(d["drift_duration_s"])
        if not (np.isfinite(ref) and np.isfinite(dur) and dur>0):raise ValueError("tray_uncertainty drift reference must be finite and duration positive and finite")
        sigma+=[np.full(3,float(sg["drift_translation_m"])),np.full(3,float(sg["drift_rotation_rad"]))];names+=list(TRAY_CORRECTION_NAMES[3:])
    sigma=np.concatenate(sigma);k=float(tu.get("bound_sigmas",3.))
    if not (np.isfinite(sigma).all() and np.all(sigma>0) and np.isfinite(k) and k>0):raise ValueError("tray_uncertainty sigmas and bound_sigmas must be positive and finite")
    return dict(size=int(len(sigma)),names=names,sigma=sigma,lower=-k*sigma,upper=k*sigma,bound_sigmas=k,drift=drift,reference_time_s=ref,drift_duration_s=dur)

def split_tray_correction(theta,guesses,lay):
    """The correction block of theta (everything after friction and the 12 coordinates per record); length checked against the layout (0 without one)."""
    c=np.asarray(theta,float)[1+12*len(guesses):];n=lay["size"] if lay else 0
    if len(c)!=n:raise ValueError(f"theta carries {len(c)} trailing coordinates but the tray correction layout has {n}")
    return c

def corrected_tray_record(cfg,throw,c,lay=None):
    """Latent-support record for the correction c: the exact inverse of support_sensitivity.perturb_support applied to the OBSERVED samples (never modified):
    latent times = t_obs + clock; phase = clip((t_obs - reference_time_s) / drift_duration_s, 0, 1) (0 without drift); latent position = observed -
    bias_translation - phase drift_translation; latent R = Exp(-(bias_rotation + phase drift_rotation)) R_obs. Returns a FRESH record without the _tab / _kin0
    kinematics caches (rebuilt for the corrected support). Raises ValueError when the shifted padded samples no longer cover the rollout horizon
    [t_start, t_start + (ceil(duration / dt) + 1) dt] (TrayKinematics clips instead of extrapolating). Without a layout the record is returned as is."""
    lay=lay or tray_correction_layout(cfg)
    if lay is None:return throw
    c=np.asarray(c,float);t_obs=np.asarray(throw["tray_t"],float);Q=np.asarray(throw["tray_poses"],float)
    phase=np.clip((t_obs-lay["reference_time_s"])/lay["drift_duration_s"],0.,1.)[:,None] if lay["drift"] else np.zeros((len(t_obs),1));dp,dr=(c[7:10],c[10:13]) if lay["drift"] else (np.zeros(3),np.zeros(3))
    P=Q.copy();P[:,:3,3]=Q[:,:3,3]-c[:3]-phase*dp;P[:,:3,:3]=np.einsum("nij,njk->nik",Rotation.from_rotvec(-(c[3:6]+phase*dr)).as_matrix(),Q[:,:3,:3])
    tk=t_obs+float(c[6]);dt=float(cfg["dt"]);t_end=float(throw["t_start"])+(int(np.ceil(throw["times"][-1]/dt))+1)*dt
    if tk[0]>throw["t_start"] or tk[-1]<t_end:raise ValueError(f"clock {c[6]:+.4f} s: shifted support samples [{tk[0]:.3f}, {tk[-1]:.3f}] s no longer cover the rollout horizon [{throw['t_start']:.3f}, {t_end:.3f}] s")
    rec={k:v for k,v in throw.items() if not k.startswith("_")};rec.update(tray_t=tk,tray_poses=P,tray_correction=c.copy());return rec

def tray_correction_summary(c,lay):
    """Estimated shared correction in physical units, its whitened prior residual c / sigma, the prior cost 0.5 |c / sigma|^2 and the bound hits."""
    c=np.asarray(c,float);z=c/lay["sigma"];blocks=dict(bias_translation_m=c[:3],bias_rotation_rad=c[3:6],bias_rotation_deg=np.degrees(c[3:6]),clock_s=c[6])
    if lay["drift"]:blocks.update(drift_translation_m=c[7:10],drift_rotation_rad=c[10:13],drift_rotation_deg=np.degrees(c[10:13]))
    return dict(convention="observed = latent + correction (support_sensitivity.perturb_support); latent support = corrected_tray_record(observed, c)",size=lay["size"],names=lay["names"],
        **{k:(v.tolist() if np.ndim(v) else float(v)) for k,v in blocks.items()},whitened=z.tolist(),prior_cost=0.5*float(z@z),sigma=lay["sigma"].tolist(),bound_sigmas=lay["bound_sigmas"],
        bound_hits=int(np.sum(np.minimum(c-lay["lower"],lay["upper"]-c)<1e-9)),drift=dict(reference_time_s=lay["reference_time_s"],drift_duration_s=lay["drift_duration_s"]) if lay["drift"] else None)

# ----------------------------------------------------------------------------- SIMPLE scene (imports deferred so validation runs without it)
def make_box_simulator(dims,mass,friction,gravity,support=None):
    """Free-flyer box against a static support: the z = 0 half-space (static table / moving plane) or, with `support` = load_collision_parts(...),
    one static geometry and one box-part collision pair per convex tray part (no half-space then). Same contact settings and friction cone everywhere."""
    import coal,pinocchio as pin,simple
    lx,ly,lz=[float(v) for v in dims];model=pin.Model();model.gravity.linear[:]=[0.,0.,-float(gravity)]
    joint=model.addJoint(0,pin.JointModelFreeFlyer(),pin.SE3.Identity(),"box_joint")
    model.appendBodyToJoint(joint,pin.Inertia.FromBox(float(mass),lx,ly,lz),pin.SE3.Identity())   # uniform density: COM at the geometric centre
    geometry=pin.GeometryModel()
    box_id=geometry.addGeometryObject(pin.GeometryObject("box",joint,pin.SE3.Identity(),coal.Box(lx,ly,lz)))
    if support is None:
        floor_id=geometry.addGeometryObject(pin.GeometryObject("table",0,pin.SE3.Identity(),coal.Halfspace(0.,0.,1.,0.)));geometry.addCollisionPair(pin.CollisionPair(box_id,floor_id))
    else:
        for k,shape in enumerate(support["shapes"]):   # one pair per part: SIMPLE keeps a single contact patch (one normal) per collision pair
            geometry.addCollisionPair(pin.CollisionPair(box_id,geometry.addGeometryObject(pin.GeometryObject(f"tray_part_{k}",0,pin.SE3.Identity(),shape))))
    sim=simple.Simulator(model,geometry);sim.constraints_problem.setMaxNumberOfContactsPerCollisionPair(4)
    for contact in sim.constraints_problem.frictional_point_constraint_models:contact.extract().set=pin.CoulombFrictionCone(float(friction))
    sim.admm_constraint_solver_settings.max_iter=1000;sim.admm_constraint_solver_settings.absolute_precision=1e-6;sim.admm_constraint_solver_settings.relative_precision=1e-6
    return model,sim

def lowest_vertex_z(position,quaternion,dims):
    R=Rotation.from_quat(quaternion).as_matrix();h=np.array(dims)/2
    corners=np.array([[sx*h[0],sy*h[1],sz*h[2]] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])
    return float((corners@R.T+position)[:,2].min())

def rollout(cfg,friction,state,duration):
    """Native SIMPLE stepping with zero applied wrench. Returns (times, q[N,7]) at the fixed step."""
    import pinocchio as pin
    model,sim=make_box_simulator(cfg["box"]["dimensions_m"],cfg["box"]["mass_kg"],friction,cfg["gravity_m_s2"])
    dt=float(cfg["dt"]);steps=int(np.ceil(duration/dt))+1
    q=np.r_[state["position"],state["quaternion"]];R=pin.Quaternion(q[3:7]).toRotationMatrix()
    v=np.r_[R.T@state["linear_velocity"],R.T@state["angular_velocity"]]   # free-flyer velocities live in the body frame
    qs=np.empty((steps+1,7));qs[0]=q;tau=np.zeros(model.nv)
    for k in range(steps):
        sim.step(q,v,tau,dt);q,v=sim.qnew.copy(),sim.vnew.copy();qs[k+1]=q
    return np.arange(steps+1)*dt,qs

def predict(cfg,throw,friction,state):
    """World-frame simulated trajectory (times, q[N,7]) for one throw from a world initial state: static table = fixed plane with the model
    gravity; moving plane = native stepping in the tray frame with zero model gravity and the fictitious wrench of support.moving_plane,
    mapped back to the world (camera) frame at the step times. The tray kinematics table is built once per throw and process. moving_tray: identical
    stepping in the (unshifted) asset frame against the cached convex tray parts instead of the plane."""
    kind=support_kind(cfg)
    if kind not in MOVING:return rollout(cfg,friction,state,throw["times"][-1])
    from support.moving_plane import TrayKinematics,world_to_tray_state,rollout_relative,box_inertia,tray_to_world,load_collision_parts
    geom=load_collision_parts(throw["collision_geometry"]) if kind=="moving_tray" else None
    dt=float(cfg["dt"]);steps=int(np.ceil(throw["times"][-1]/dt))+1
    if "_tab" not in throw:
        kin=TrayKinematics(throw["tray_t"],throw["tray_poses"],**(cfg["support"].get("smoothing") or {}));throw["_tab"]=kin.at(throw["t_start"]+np.arange(steps+1)*dt)
    tab=throw["_tab"];k0={k:tab[k][0] for k in ("R","p","v0","omega")};Rb=Rotation.from_quat(state["quaternion"]).as_matrix()
    r,Q,u,w=world_to_tray_state(state["position"],Rb,state["linear_velocity"],state["angular_velocity"],k0)
    model,sim=make_box_simulator(cfg["box"]["dimensions_m"],cfg["box"]["mass_kg"],friction,0.,geom)   # gravity enters through the wrench, rotated into the tray frame
    def step(q,v,tau,h):sim.step(q,v,tau,h);return sim.qnew.copy(),sim.vnew.copy()
    m=cfg["box"]["mass_kg"];qs,_=rollout_relative(step,np.r_[r,Rotation.from_matrix(Q).as_quat()],np.r_[u,w],tab,m,box_inertia(m,cfg["box"]["dimensions_m"]),throw["gravity_world"],dt,steps)
    p,R=tray_to_world(qs[:,:3],Rotation.from_quat(qs[:,3:7]).as_matrix(),tab);return np.arange(steps+1)*dt,np.c_[p,Rotation.from_matrix(R).as_quat()]

def initial_clearance(cfg,throw,state):
    """Lowest box vertex above the support plane at the initial state (table frame, or the tray/plane frame for a moving plane); moving_tray: signed coal
    distance between the box (asset-frame relative pose) and the nearest convex tray part (negative = deepest penetration), never the plane z."""
    kind=support_kind(cfg)
    if kind not in MOVING:return lowest_vertex_z(state["position"],state["quaternion"],cfg["box"]["dimensions_m"])
    from support.moving_plane import TrayKinematics,world_to_tray_state,load_collision_parts,tray_clearance
    if "_kin0" not in throw:throw["_kin0"]={k:v[0] for k,v in TrayKinematics(throw["tray_t"],throw["tray_poses"],**(cfg["support"].get("smoothing") or {})).at(throw["t_start"]).items()}
    r,Q,_,_=world_to_tray_state(state["position"],Rotation.from_quat(state["quaternion"]).as_matrix(),state["linear_velocity"],state["angular_velocity"],throw["_kin0"])
    if kind=="moving_tray":return tray_clearance(load_collision_parts(throw["collision_geometry"]),r,Q,cfg["box"]["dimensions_m"])
    return lowest_vertex_z(r,Rotation.from_matrix(Q).as_quat(),cfg["box"]["dimensions_m"])

def sample(times,qs,t_obs):
    """Simulator samples at the actual capture times: linear position interpolation and quaternion slerp."""
    p=np.column_stack([np.interp(t_obs,times,qs[:,i]) for i in range(3)])
    R=Slerp(times,Rotation.from_quat(qs[:,3:7]))(np.clip(t_obs,times[0],times[-1]));return p,R

def residual_factory(cfg,throws,guesses):
    """Whitened pose residual of every record (6 per observed row) and, only with cfg.tray_uncertainty, the whitened zero-centred prior c / sigma of the shared
    tray correction appended ONCE at the end; the corrected (latent) support is rebuilt per candidate from the unmodified observations. Any invalid candidate
    (penetrating start, failed / non-finite rollout, uncovered support horizon) returns the full-length all-REJECTED vector, prior block included."""
    w=cfg["observation_weights"];sizes=[6*len(th["times"]) for th in throws];lay=tray_correction_layout(cfg);nc=lay["size"] if lay else 0;total=sum(sizes)+nc;tol=start_tolerance(cfg)   # latent-start tolerance when configured, else the legacy contact tolerance
    def residual(theta):
        friction,states=unpack(theta,guesses);parts=[];recs=throws
        if lay:
            c=split_tray_correction(theta,guesses,lay)
            try:recs=[corrected_tray_record(cfg,th,c,lay) for th in throws]
            except ValueError:return np.full(total,REJECTED)
        for th,st in zip(recs,states):
            if initial_clearance(cfg,th,st)<-tol:return np.full(total,REJECTED)
            try:times,qs=predict(cfg,th,friction,st)
            except Exception:return np.full(total,REJECTED)
            if not np.isfinite(qs).all():return np.full(total,REJECTED)
            p,R=sample(times,qs,th["times"]);dp=(p-th["positions"])/w["position_m"]
            dr=(R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec()/w["rotation_rad"]   # relative SO(3) residual, body frame
            parts.append(np.c_[dp,dr].ravel())
        if lay:parts.append(c/lay["sigma"])
        r=np.concatenate(parts);return r if np.isfinite(r).all() else np.full(total,REJECTED)
    return residual

# ----------------------------------------------------------------------------- parallel residual evaluation (spawned workers, ordered batches)
_WORKER=None

def worker_count(cfg):
    """parallel.workers: 'auto' = usable CPUs (scheduler affinity, else cpu_count) minus parallel.reserve_cpus, at least 1; or a positive integer."""
    pc=cfg.get("parallel") or {};w=pc.get("workers","auto")
    try:cpus=len(os.sched_getaffinity(0))
    except AttributeError:cpus=os.cpu_count() or 1
    if w=="auto":w=max(1,cpus-int(pc.get("reserve_cpus",2)))
    if type(w) is not int or w<1:raise ValueError(f"parallel.workers must be 'auto' or a positive integer, got {w!r}")
    return w,cpus

def _init_worker(cfg,throws,guesses,initial,ready):
    """Worker start: build the residual once from plain data and warm it up on the initial vector (SIMPLE is imported inside rollout)."""
    global _WORKER
    try:_WORKER=residual_factory(cfg,throws,guesses);_WORKER(np.asarray(initial,dtype=float));ready.put((os.getpid(),None))
    except BaseException as error:ready.put((os.getpid(),repr(error)))

def _eval_worker(theta):return _WORKER(theta)

class ResidualPool:
    """Ordered candidate batches for optimizers.optimize(evaluate_batch=...): one spawned process per worker, each with its own residual
    (only the config dict, throws and guesses cross the process boundary). workers == 1 evaluates in-process, the native serial path."""
    def __init__(self,cfg,throws,guesses,initial,workers,startup_timeout=600):
        self.workers=workers;self.pool=None;self.batches=0;self.candidates=0;self.worker_pids=[os.getpid()];started=time.perf_counter()
        if workers==1:self.local=residual_factory(cfg,throws,guesses)
        else:
            import multiprocessing as mp
            ctx=mp.get_context("spawn");self.ready=ctx.Queue();plain={k:v for k,v in cfg.items() if not k.startswith("_")}
            self.pool=ctx.Pool(workers,initializer=_init_worker,initargs=(plain,[{k:v for k,v in th.items() if not k.startswith("_")} for th in throws],guesses,initial,self.ready))
            try:
                status=[self.ready.get(timeout=startup_timeout) for _ in range(workers)];failed=[e for _,e in status if e]
                if failed:raise RuntimeError(f"residual worker failed to start: {failed[0]}")
            except BaseException:self.close(failed=True);raise
            self.worker_pids=[p for p,_ in status]
        self.startup_seconds=time.perf_counter()-started
    def batch(self,candidates):
        cands=[np.asarray(c,dtype=float) for c in candidates];self.batches+=1;self.candidates+=len(cands)
        return self.pool.map(_eval_worker,cands,chunksize=1) if self.pool else [self.local(c) for c in cands]
    def residual(self,theta):return self.batch([theta])[0]
    def close(self,failed=False):
        if self.pool is not None:
            (self.pool.terminate if failed else self.pool.close)();self.pool.join();self.pool=None;self.ready.close();self.ready.join_thread()
    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):self.close(failed=exc_type is not None)

# ----------------------------------------------------------------------------- fit and report
def optimizer_options(cfg):
    """Effective optimizer settings: the named recipe methods[optimizer.optimizer] (if present) with every key of `optimizer` as an explicit
    override; a sub-dict override (e.g. optimizer.eki) is merged one level deep into the recipe's. Stored back as cfg['optimizer'] for the summary."""
    o=cfg["optimizer"];opts=dict((cfg.get("methods") or {}).get(o.get("optimizer"),{}))
    for k,v in o.items():opts[k]=dict(opts[k],**v) if isinstance(v,dict) and isinstance(opts.get(k),dict) else v
    cfg["optimizer"]=opts;return opts

def fit(cfg,throws):
    scripts=Path(os.environ.get("VIDEO_SYSID_SCRIPTS",resolve(cfg,cfg["sysid_scripts"])));sys.path.insert(0,str(scripts))
    from optimizers import optimize
    import simple
    initial,bounds,guesses=layout(cfg,throws)
    opts=optimizer_options(cfg);ens=opts.get("eki",{}).get("ensemble_size",32)
    if opts.get("optimizer")=="eki" and ens<=len(initial):raise ValueError(f"EKI ensemble_size {ens} must exceed {len(initial)} parameters")
    workers,cpus=worker_count(cfg);pc=cfg.get("parallel") or {};print(f"{opts.get('optimizer')}: {workers} residual worker(s), {cpus} usable CPUs",flush=True);started=time.perf_counter()
    with ResidualPool(cfg,throws,guesses,initial,workers) as pool:
        t0=time.perf_counter();result=optimize(pool.residual,initial,bounds,opts,evaluate_batch=pool.batch if workers>1 else None);optimizer_seconds=time.perf_counter()-t0
    seconds=time.perf_counter()-started
    result.parallel=dict(workers=workers,settings=dict(workers=pc.get("workers","auto"),reserve_cpus=pc.get("reserve_cpus",2)),cpu_count=os.cpu_count(),affinity_cpus=cpus,
        start_method="spawn" if workers>1 else "in-process",worker_pids=pool.worker_pids,pool_startup_seconds=pool.startup_seconds,optimizer_seconds=optimizer_seconds,total_fitting_seconds=seconds,
        batches=pool.batches,candidates_dispatched=pool.candidates,warmup_evaluations_per_worker=1 if workers>1 else 0,seed=opts.get("seed"))
    return result,guesses,seconds,simple.__version__

def report(cfg,throws,result,guesses,seconds,version,extra=None):
    out=resolve(cfg,cfg["output"]);out.mkdir(parents=True,exist_ok=True);friction,states=unpack(result.x,guesses);per_throw=[];w=cfg["observation_weights"];data_cost=0.
    lay=tray_correction_layout(cfg);corr=split_tray_correction(result.x,guesses,lay) if lay else None;recs=[corrected_tray_record(cfg,th,corr,lay) for th in throws] if lay else throws   # predictions on the fitted latent support
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:plt=None
    for th,rec,st,g in zip(throws,recs,states,guesses):
        times,qs=predict(cfg,rec,friction,st);p,R=sample(times,qs,th["times"]);dr=(R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec()
        rot_err=np.rad2deg(np.linalg.norm(dr,axis=1));pos_err=np.linalg.norm(p-th["positions"],axis=1);data_cost+=0.5*float(np.sum(((p-th["positions"])/w["position_m"])**2)+np.sum((dr/w["rotation_rad"])**2))
        per_throw.append(dict(name=th["name"],role=th.get("role","primary"),diagnostic=th.get("diagnostic",False),rows=th["rows"],frames=[int(th["frames"][0]),int(th["frames"][-1])],frame_gaps=th["gaps"],duration_s=float(th["times"][-1]),
            rms_position_m=float(np.sqrt(np.mean(pos_err**2))),max_position_m=float(pos_err.max()),rms_rotation_deg=float(np.sqrt(np.mean(rot_err**2))),max_rotation_deg=float(rot_err.max()),
            initial_state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),
            finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist())))
        np.savez_compressed(out/f"{th['name']}_fit.npz",times_sim=times,q_sim=qs,times_obs=th["times"],positions_obs=th["positions"],quaternions_obs=th["quaternions"],
            positions_sim_at_obs=p,quaternions_sim_at_obs=R.as_quat(),frames=th["frames"],**({"tray_t_latent":rec["tray_t"],"tray_poses_latent":rec["tray_poses"],"tray_correction":corr} if lay else {}))
        if plt is not None:
            fig,ax=plt.subplots(2,1,figsize=(8,7),sharex=True)
            for i,c in enumerate("xyz"):
                ax[0].plot(times,qs[:,i],"-",lw=1,label=f"sim {c}");ax[0].plot(th["times"],th["positions"][:,i],"o",ms=4,label=f"obs {c}")
            ax[0].set_ylabel("COM position, table frame [m]" if support_kind(cfg) not in MOVING else "COM position, top camera frame [m] (moving tray)");ax[0].legend(ncol=3,fontsize=8);ax[0].set_title(f"{th['name']}: friction {friction:.3f} (exploratory, conditional on calibration scale and assumed weights{'; prediction on the fitted latent tray support' if lay else ''})",fontsize=9)
            ax[1].plot(th["times"],rot_err,"o-",ms=4);ax[1].set_ylabel("rotation error sim vs obs [deg]");ax[1].set_xlabel("time since first accepted post-release pose [s]")
            fig.tight_layout();fig.savefig(out/f"{th['name']}_fit.png",dpi=120);plt.close(fig)
    summary=dict(status="exploratory calibration fit; conditional on recorded stereo scale, uniform-density COM and assumed residual weights; not a ground-truth friction claim",
        friction=friction,friction_bounds=cfg["friction"]["bounds"],cost=float(result.cost),evaluations=int(result.nfev),optimizer=result.method,message=str(result.message),
        population_size=getattr(result,"population_size",None),ensemble_trace=getattr(result,"ensemble_trace",None),throws=per_throw,
        mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),box_dimensions_m=cfg["box"]["dimensions_m"],dt=cfg["dt"],observation_weights=cfg["observation_weights"],
        initial_state_bounds=cfg["initial_state"],start_tolerance_m=start_tolerance(cfg),simple_version=version,seconds=seconds,seed=cfg["optimizer"].get("seed"),parallel=getattr(result,"parallel",None),support=cfg.get("support") or dict(kind="static_table"),
        collision_geometry=geometry_metadata(throws),
        tray_uncertainty=None if lay is None else dict(settings=cfg["tray_uncertainty"],parameters=lay["size"],estimated=tray_correction_summary(corr,lay),cost_data=data_cost,cost_prior=0.5*float(np.sum((corr/lay["sigma"])**2)),
            note="shared latent-support correction fitted jointly (observed = latent + correction); predictions, plots and errors above use the corrected support; priors are zero-centred and whitened by sigma, not measured covariances"),
        optimizer_settings=cfg["optimizer"],generated=time.strftime("%Y-%m-%dT%H:%M:%S"),**(extra or {}),
        notes=["Observations: valid_pose & post_release_candidate rows inside the reviewed intervals; rejected rows masked, no interpolation of observations.",
               "Simulator stepped at dt and sampled at the actual capture times (linear position interpolation, quaternion slerp).",
               "Initial state may be in contact; interpenetration beyond the tolerance is rejected rather than corrected.",
               "Mass is not identifiable from passive free motion and is fixed by assumption.",
               (f"{cfg.get('fit_profile','moving tray')}: butter box on a prescribed moving tray plane; no pooling with other runs." if support_kind(cfg)=="moving_plane" else
                f"{cfg.get('fit_profile','moving tray')}: butter box on the prescribed moving tray with its asset mesh as {throws[0].get('collision_parts')} fixed convex collision parts (floor and walls, unshifted asset frame); ASSUMPTION: floor and walls share the single fitted friction coefficient; no pooling with other runs." if support_kind(cfg)=="moving_tray" else
                "Same material and object for all fitted throws (run11 butter box on the static table); no pooling with other runs."),
               "A diagnostic throw (role != primary) is loaded with its configured interval overriding the staged fit_eligible flag locally; it never changes the primary fit."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"fit.npz",theta=result.x,history_x=result.history_x,history_cost=result.history_cost)
    return summary

def geometry_metadata(throws):
    """moving_tray provenance for summaries: the resolved collision JSON, its parts hash, the source mesh, part / vertex counts and the per-process load time."""
    th=next((t for t in throws if "collision_geometry" in t),None)
    if th is None:return None
    from support.moving_plane import load_collision_parts
    g=load_collision_parts(th["collision_geometry"]);return dict(path=g["path"],parts_sha256=g["sha256"],source_mesh=g["source"],source_sha256=g["source_sha256"],parts=g["count"],vertices=g["vertices"],load_seconds=g["load_seconds"],
        assumption="floor and wall parts share the one fitted Coulomb friction coefficient; one contact patch (one normal) per box-part pair")

# ----------------------------------------------------------------------------- optimizer comparison (mode: compare)
def compare(cfg):
    """Every method in comparison.methods on every comparison.cases entry, sequentially (one worker pool at a time). Each fit gets a self-contained
    config (absolute paths; `fit <config>` reproduces it), summary, fit NPZ and pose plots under <output>/<case>/<method>; one comparison JSON/CSV/figure
    is rewritten after every fit. Every fit is always run (an existing output is overwritten); the config SHA-256 is recorded for provenance only."""
    import hashlib
    cc=cfg["comparison"];root=resolve(cfg,cc["output"]);root.mkdir(parents=True,exist_ok=True);diag=cc.get("diagnostic_throws") or {};rows=[]
    fixed={k:cfg[k] for k in ("gravity_m_s2","dt","contact_penetration_tolerance_m","friction","initial_state","observation_weights","min_rows_per_throw")}
    if cfg.get("latent_start_penetration_tolerance_m") is not None:fixed["latent_start_penetration_tolerance_m"]=cfg["latent_start_penetration_tolerance_m"]   # frozen with the case config when the profile declares it
    fixed.update(observations=str(resolve(cfg,cfg["observations"])),sysid_scripts=str(resolve(cfg,cfg["sysid_scripts"])),box=dict(cfg["box"],mass_source=str(resolve(cfg,cfg["box"]["mass_source"]))),parallel=cfg.get("parallel") or {})
    if cfg.get("support"):fixed["support"]=dict(cfg["support"])   # moving profiles (compare:<group> with fit_profile): same support model and smoothing in every case config
    if cfg.get("tray_uncertainty"):fixed["tray_uncertainty"]=cfg["tray_uncertainty"]   # optional shared latent-support correction, same in every case config
    if fixed.get("support",{}).get("collision_geometry"):   # frozen configs carry the resolved JSON path and its parts hash; load_throws refuses a different geometry later (cross-validation reverification)
        from support.moving_plane import read_collision_parts
        gpath=str(resolve(cfg,cfg["support"]["collision_geometry"]));fixed["support"].update(collision_geometry=gpath,collision_geometry_sha256=read_collision_parts(gpath)["parts_sha256"])
    def pick(s):
        p=s.get("parallel") or {}
        return dict(friction=s["friction"],cost=s["cost"],evaluations=s["evaluations"],message=s["message"],population_size=s.get("population_size"),rows=sum(t["rows"] for t in s["throws"]),
            rms_position_mm={t["name"]:1000*t["rms_position_m"] for t in s["throws"]},rms_rotation_deg={t["name"]:t["rms_rotation_deg"] for t in s["throws"]},workers=p.get("workers"),
            pool_startup_seconds=p.get("pool_startup_seconds"),optimizer_seconds=p.get("optimizer_seconds"),total_fitting_seconds=p.get("total_fitting_seconds"),simple_version=s.get("simple_version"))
    for case,spec in cc["cases"].items():
        throws={}
        for name in spec["throws"]:
            if name in cfg["throws"]:throws[name]=dict(cfg["throws"][name],role="primary")
            elif name in diag:throws[name]=dict(diag[name],diagnostic=True)
            else:raise ValueError(f"compare case {case}: throw {name} is neither a primary throw nor a configured diagnostic throw")
        for method in cc["methods"]:
            out=root/case/method;out.mkdir(parents=True,exist_ok=True);path=out/"config.yaml"
            case_cfg=dict(fixed,output=str(out),throws=throws,optimizer=dict(optimizer=method,max_evaluations=cc["max_evaluations"],seed=cc["seed"],**cfg["methods"][method]),
                comparison_case=dict(case=case,method=method,source_config=str(cfg["_path"].resolve()),fit_profile=cfg.get("fit_profile"),note="self-contained copy with absolute paths; `video_sysid.py fit <this file>` reproduces the entry; diagnostic throws are never primary"))
            text=yaml.safe_dump(case_cfg,sort_keys=False);digest=hashlib.sha256(text.encode()).hexdigest()
            row=dict(case=case,method=method,throws=list(throws),roles={n:t.get("role") for n,t in throws.items()},config=str(path),config_sha256=digest)
            path.write_text(text);c=load_config(path);print(f"[run] {case}/{method}",flush=True)
            try:
                th=load_throws(c);result,guesses,seconds,version=fit(c,th)
                rows.append(dict(row,status="done",**pick(report(c,th,result,guesses,seconds,version,extra=dict(config_sha256=digest,comparison_case=case_cfg["comparison_case"])))))
            except Exception as error:rows.append(dict(row,status="failed",error=repr(error)))
            r=rows[-1];print(f"[{r['status']}] {case}/{method}: friction {r.get('friction')} cost {r.get('cost')} total {r.get('total_fitting_seconds')} s {r.get('error','')}",flush=True)
            write_comparison(root,rows,cc)
    return rows

def write_comparison(root,rows,cc):
    import csv
    (root/"comparison.json").write_text(json.dumps(dict(settings=dict(methods=cc["methods"],cases=cc["cases"],diagnostic_throws=cc.get("diagnostic_throws"),max_evaluations=cc["max_evaluations"],seed=cc["seed"]),
        rows=rows,note="exploratory optimizer comparison on identical staged observations; friction values are conditional on calibration scale, assumed weights and the short intervals, not ground truth; diagnostic cases are not primary fits"),indent=1,default=float))
    keys=list(dict.fromkeys(k for r in rows for k in r));flat=lambda v:json.dumps(v,default=float) if isinstance(v,(list,dict)) else v
    with open(root/"comparison.csv","w",newline="") as fh:w=csv.DictWriter(fh,fieldnames=keys);w.writeheader();[w.writerow({k:flat(r.get(k)) for k in keys}) for r in rows]
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    methods=list(cc["methods"]);cases=list(cc["cases"]);colour=dict(zip(methods,("#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#6250d6","#e34948")))   # fixed per method, never cycled
    labels=[c+("\n(diagnostic)" if any(r["case"]==c and "primary" not in set(r["roles"].values()) for r in rows) else "") for c in cases]
    fig,ax=plt.subplots(1,3,figsize=(15,4.4));x=np.arange(len(cases));wd=.8/len(methods)
    for j,m in enumerate(methods):
        rs={r["case"]:r for r in rows if r["method"]==m and r.get("friction") is not None};xs={c:i+(j-(len(methods)-1)/2)*wd for i,c in enumerate(cases)}
        for a,key in ((ax[0],"friction"),(ax[1],"cost")):a.plot([xs[c] for c in cases if c in rs],[rs[c][key] for c in cases if c in rs],"o",ms=6,color=colour[m],mec="white",mew=.8,label=m)
        start=[rs[c]["pool_startup_seconds"] or 0 for c in cases if c in rs];rest=[(rs[c]["total_fitting_seconds"] if rs[c].get("total_fitting_seconds") is not None else rs[c]["optimizer_seconds"]+st)-st for c,st in zip([c for c in cases if c in rs],start)]
        ax[2].bar([xs[c] for c in cases if c in rs],start,wd*.9,color=colour[m],alpha=.4,lw=0)
        ax[2].bar([xs[c] for c in cases if c in rs],rest,wd*.9,bottom=start,color=colour[m],lw=0,label=m)   # total - startup = optimizer + pool shutdown
    for a,t in zip(ax,("fitted friction (exploratory)","weighted residual cost J","fit time [s] (pale: worker startup)")):
        a.set_xticks(x);a.set_xticklabels(labels,fontsize=8);a.set_title(t,fontsize=9);a.grid(axis="y",lw=.4,alpha=.4);a.spines[["top","right"]].set_visible(False)
    if any(r.get("cost") for r in rows):ax[1].set_yscale("log")   # log axis only once a finished fit exists (every fit may still have failed)
    ax[0].legend(fontsize=8,frameon=False)
    fig.suptitle(f"{root.name}: {len(methods)} optimizers x {len(cases)} fit cases, budget {cc['max_evaluations']} evaluations, seed {cc['seed']}; no value here is a ground-truth friction",fontsize=9)
    fig.tight_layout();fig.savefig(root/"comparison.png",dpi=120);plt.close(fig)

# ----------------------------------------------------------------------------- cross-motion held-out validation (mode: cross_validate)
# Friction is FIXED to the value of an already saved single-motion training fit (eki and cem separately) or to a control value; on the held-out
# motion only the first `prefix_rows` accepted rows are fitted (12 initial-state coordinates, friction injected, EKI without a global index),
# every later row is forecast from that state without any update and scored. The optimizer never sees a held-out row, and the training friction is
# never refit. Moving tray: the plane height comes from floor_z_m at the prefix frames only; the tray motion itself is the measured support input
# over the whole interval, so a moving-tray forecast is a prediction conditional on the measured support motion. Observations are M3T tracks,
# not ground truth. Nothing under the training fit folders is rewritten.
CASE_PALETTE=("#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#6250d6","#e34948")   # fixed per friction case (methods first, then controls), never cycled

def frozen_config(path,cv,cfg):
    """A saved self-contained case config (absolute /workspace paths from the docker mount). Nothing is written back; when the mount does not exist on
    this host (e.g. a run outside docker) the mount prefix is remapped in memory to cross_validation.project_root."""
    c=load_config(path);mount=str(cv.get("workspace_mount","/workspace")).rstrip("/");root=resolve(cfg,cv.get("project_root","../.."))
    if not Path(mount).is_dir():
        fix=lambda p:str(root/Path(p).relative_to(mount)) if str(p)==mount or str(p).startswith(mount+"/") else p
        for k in ("observations","sysid_scripts","output"):c[k]=fix(c[k])
        c["box"]["mass_source"]=fix(c["box"]["mass_source"]);c["_remapped_from"]=mount
        if (c.get("support") or {}).get("collision_geometry"):c["support"]["collision_geometry"]=fix(c["support"]["collision_geometry"])
    return c

def verify_training_fit(cv,cfg,folder):
    """Saved single-motion fit folder -> dict(config, throw, theta, summary, ...). Raises unless the frozen config hash, the saved observations and the
    recorded cost are all reproduced from the current inputs (the saved theta is re-evaluated once, in-process); never silently reuses a mismatch."""
    import hashlib
    folder=Path(folder);text=(folder/"config.yaml").read_text();digest=hashlib.sha256(text.encode()).hexdigest();s=json.loads((folder/"summary.json").read_text())
    if s.get("config_sha256") and s["config_sha256"]!=digest:raise ValueError(f"{folder}: config.yaml hash {digest[:12]} differs from the one recorded in summary.json ({s['config_sha256'][:12]}); the frozen config was edited")
    c=frozen_config(folder/"config.yaml",cv,cfg)
    with np.load(folder/"fit.npz") as d:theta=d["theta"].astype(float)
    throws=load_throws(c)
    if len(throws)!=1:raise ValueError(f"{folder}: {len(throws)} throws in the saved fit; cross-motion validation reuses single-motion fits only, never joint fits")
    th=throws[0];atol=float(cv["verification"]["observation_atol"])
    with np.load(folder/f"{th['name']}_fit.npz") as d:
        same=np.array_equal(d["frames"],th["frames"]) and all(d[k].shape==th[j].shape and np.allclose(d[k],th[j],atol=atol,rtol=0) for k,j in (("times_obs","times"),("positions_obs","positions"),("quaternions_obs","quaternions")))
    if not same:raise ValueError(f"{folder}: the observations saved with the fit differ from the ones loaded now from {resolve(c,c['observations'])} (atol {atol}); not reused")
    if abs(float(theta[0])-float(s["friction"]))>1e-12:raise ValueError(f"{folder}: fit.npz theta[0] {theta[0]} differs from summary friction {s['friction']}")
    initial,_,guesses=layout(c,throws)
    if len(theta)!=len(initial):raise ValueError(f"{folder}: theta has {len(theta)} coordinates, the current layout {len(initial)}")
    r=residual_factory(c,throws,guesses)(theta);cost=0.5*float(r@r);tol=float(cv["verification"]["relative_cost_tolerance"])
    if not np.isfinite(cost) or abs(cost-float(s["cost"]))>tol*max(abs(float(s["cost"])),1e-12):raise ValueError(f"{folder}: saved theta recomputes cost {cost:.9g} vs recorded {s['cost']:.9g} (relative tolerance {tol}); not reused")
    return dict(folder=str(folder),config=c,config_sha256=digest,throw=th,theta=theta,friction=float(theta[0]),recorded_cost=float(s["cost"]),recomputed_cost=cost,optimizer=s.get("optimizer"),
        evaluations=s.get("evaluations"),generated=s.get("generated"),simple_version=s.get("simple_version"),observations=str(resolve(c,c["observations"])))

def check_same_model(train_cfg,test_cfg,keys=("box","dt","gravity_m_s2","observation_weights","initial_state","contact_penetration_tolerance_m","latent_start_penetration_tolerance_m","support")):
    """The fixed friction is only transferable under identical model assumptions (box, mass, dt, weights, state bounds, support model)."""
    diff=[k for k in keys if train_cfg.get(k)!=test_cfg.get(k)]
    if diff:raise ValueError(f"training and test configs differ in {diff}; the fixed friction is not transferable")

def check_distinct(train,test):
    """Train and test must be different motions: different names, and no shared frame of the same observations file."""
    a,b=train["throw"],test["throw"];same_file=train["observations"]==test["observations"]
    if a["name"]==b["name"] or (same_file and (a["index"]==b["index"] or np.intersect1d(a["frames"],b["frames"]).size)):
        raise ValueError(f"train {a['name']} and test {b['name']} are the same motion or share frames of {train['observations']}")

def prefix_record(cfg,throw,n,npz):
    """(prefix, full) records of one motion. prefix = the first n accepted rows only (times, positions, quaternions, frames sliced, gaps recounted,
    no simulation cache); full = the whole motion for the forecast, a separate dict so that its longer-horizon tray table is cached apart. Moving
    plane: the staged interval offset was the median floor height over the WHOLE interval (later box poses), so it is replaced by the median finite
    floor_z_m at the prefix frames alone, applied as a translation along the tray-local z to tray_poses of both records; the tray samples (tray_t,
    tray_poses over the interval +- pad) stay the full prescribed support input. Moving tray geometry: nothing is shifted, the fixed asset collision
    parts are the floor and walls (no height derived from any box pose). Returns the floor bookkeeping as the third value (None on a table)."""
    if throw["rows"]<=n:raise ValueError(f"{throw['name']}: {throw['rows']} accepted rows, need more than prefix_rows={n} for a held-out horizon")
    full={k:v for k,v in throw.items() if not k.startswith("_")};pre=dict(full)
    for k in ("times","positions","quaternions","frames"):pre[k]=throw[k][:n].copy()
    pre.update(rows=n,gaps=int(np.sum(np.diff(pre["frames"])>1)),name=f"{throw['name']}_prefix{n}");floor=None
    if (cfg.get("support") or {}).get("kind")=="moving_plane":
        with np.load(npz,allow_pickle=True) as d:fz=d["floor_z_m"][np.isin(d["frame_ids"],pre["frames"])]
        fz=fz[np.isfinite(fz)]
        if len(fz)==0:raise ValueError(f"{throw['name']}: no finite floor_z_m at the prefix frames {pre['frames'].tolist()}")
        old=float(throw["plane_offset_m"]);new=float(np.median(fz));off=np.eye(4);off[2,3]=new-old
        for rec in (pre,full):rec["tray_poses"]=throw["tray_poses"]@off;rec["plane_offset_m"]=new
        floor=dict(staged_interval_offset_m=old,prefix_offset_m=new,delta_m=new-old,prefix_floor_samples=int(len(fz)),prefix_frames=pre["frames"].tolist(),
            derivation="median of the finite floor_z_m rows (asset height map under the tracked box) at the prefix frames only; the staged interval offset (median over the whole interval, i.e. over later box poses) is replaced by shifting tray_poses along the tray-local z by delta_m",
            tray_motion="tray_t / tray_poses are the measured (robot-rigid or image) tray samples over the whole interval plus the pad, smoothed with support.smoothing: the forecast is conditional on the measured support motion, which is an input, not a box observation")
    elif support_kind(cfg)=="moving_tray":
        floor=dict(kind="moving_tray",collision_geometry=throw["collision_geometry"],parts_sha256=throw["collision_geometry_sha256"],parts=throw["collision_parts"],staged_interval_plane_offset_m_unused=throw.get("staged_interval_plane_offset_m_unused"),
            derivation="fixed asset collision geometry (convex parts) in the unshifted tray asset frame: no floor height from the prefix or any other box pose; the tray samples are the measured support input as above")
    return pre,full,floor

def fit_initial_state(cv,pool,initial,bounds,mu,optimize):
    """Optimise the 12 initial-state coordinates (initial[1:], bounds[1:], both from the prefix only) with friction fixed to mu, injected as the first
    coordinate of every candidate the pool evaluates. One run per cross_validation.seeds; the best FINITE prefix cost wins (held-out rows are not
    available here at all). Returns (chosen seed, result, per-seed records)."""
    lower,upper=bounds;opts=dict(cv["state_fit"]);runs=[];best=None;inject=lambda x:np.r_[mu,np.asarray(x,float)]
    for seed in cv["seeds"]:
        o=dict(opts,seed=int(seed));t0=time.perf_counter()
        result=optimize(lambda x:pool.residual(inject(x)),initial[1:],(lower[1:],upper[1:]),o,evaluate_batch=(lambda cands:pool.batch([inject(c) for c in cands])) if pool.workers>1 else None)
        sec=time.perf_counter()-t0;finite=bool(np.isfinite(result.cost) and result.cost<0.5*REJECTED**2)   # an all-REJECTED residual is finite but means the start was rejected
        runs.append(dict(seed=int(seed),prefix_cost=float(result.cost),finite=finite,evaluations=int(result.nfev),seconds=sec,message=str(result.message)))
        if finite and (best is None or result.cost<best[1].cost):best=(int(seed),result)
    if best is None:raise ValueError(f"friction {mu}: no seed produced a finite prefix cost (every candidate start rejected)")
    return best[0],best[1],runs

def forecast(cfg,full,n,mu,state):
    """One rollout of the whole test motion from the prefix-fitted state (no state update anywhere), sampled at the capture times. Rows [n:] are the
    held-out score: whitened cost J = 0.5 r'r, normalized mean squared whitened residual 2J / (6 rows), RMSE position, RMS orientation."""
    times,qs=predict(cfg,full,mu,state)
    if not np.isfinite(qs).all():raise ValueError("non-finite forecast rollout")
    p,R=sample(times,qs,full["times"]);w=cfg["observation_weights"];rel=R.inv()*Rotation.from_quat(full["quaternions"])
    r=np.c_[(p-full["positions"])/w["position_m"],rel.as_rotvec()/w["rotation_rad"]];J=lambda rows:0.5*float(np.sum(r[rows]**2))
    pos_err=np.linalg.norm(p-full["positions"],axis=1);rot_err=np.degrees(np.linalg.norm(rel.as_rotvec(),axis=1));ho=slice(n,None);m=len(full["times"])-n
    return dict(positions=p,quaternions=R.as_quat(),position_error_mm=1000*pos_err,orientation_error_deg=rot_err,prefix_cost_from_full_rollout=J(slice(0,n)),
        heldout=dict(rows=m,frames=[int(full["frames"][n]),int(full["frames"][-1])],horizon_s=float(full["times"][-1]-full["times"][n-1]),cost=J(ho),normalized_mean_squared_whitened_residual=2*J(ho)/(6*m),
            rmse_position_mm=float(1000*np.sqrt(np.mean(pos_err[ho]**2))),max_position_mm=float(1000*pos_err[ho].max()),rms_orientation_deg=float(np.sqrt(np.mean(rot_err[ho]**2))),max_orientation_deg=float(rot_err[ho].max()),
            per_row_position_error_mm=(1000*pos_err[ho]).tolist(),per_row_orientation_error_deg=rot_err[ho].tolist()))

def run_direction(cv,cfg,pair,train,test,out,optimize,workers,directions,write):
    """One train -> test direction: verify the saved training fits (one per method), load the full test motion through its saved config (fitted theta
    ignored), build the prefix, then per friction case fit the prefix state and forecast. The direction record is appended to `directions` as soon as
    it exists and `write` saves everything after every case; a failing case is recorded and the next one runs."""
    n=int(cv["prefix_rows"]);cases=cv["cases"];fits={m:verify_training_fit(cv,cfg,resolve(cfg,cases[train])/m) for m in cv["methods"]}
    loader=resolve(cfg,cases[test])/cv.get("test_loader_method","eki");test_cfg=frozen_config(loader/"config.yaml",cv,cfg);tt=load_throws(test_cfg)
    if len(tt)!=1:raise ValueError(f"{loader}: {len(tt)} throws in the test config, expected one motion")
    test_rec=dict(throw=tt[0],observations=str(resolve(test_cfg,test_cfg["observations"])))
    for f in fits.values():check_same_model(f["config"],test_cfg);check_distinct(f,test_rec)
    pre,full,floor=prefix_record(test_cfg,tt[0],n,resolve(test_cfg,test_cfg["observations"]))
    initial,bounds,guesses=layout(test_cfg,[pre]);g=guesses[0]   # guess and bounds from the prefix rows only
    mus=[(f"train_{m}",f["friction"],dict(friction_source=f"{m} training fit on {train}",training_folder=f["folder"])) for m,f in fits.items()]
    mus+=[(f"control_{c:.2f}",float(c),dict(friction_source="fixed control value",training_folder=None)) for c in cv["control_frictions"]]
    direction=dict(pair=pair,train=train,test=test,label=f"{train}_to_{test}",status="running",output=str(out),support=(test_cfg.get("support") or {}).get("kind","static_table"),
        test_motion=dict(name=tt[0]["name"],config=str(loader/"config.yaml"),fitted_theta_used=False,observations=test_rec["observations"],rows=tt[0]["rows"],frames=[int(tt[0]["frames"][0]),int(tt[0]["frames"][-1])],frame_gaps=tt[0]["gaps"],duration_s=float(tt[0]["times"][-1]),t_start_s=tt[0]["t_start"]),
        prefix=dict(rows=n,frames=pre["frames"].tolist(),times_s=pre["times"].tolist(),frame_gaps=pre["gaps"],horizon_s=float(pre["times"][-1]),rows_supplied_to_optimizer=n,
            finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist()),lowest_vertex_z_at_guess_m=float(initial_clearance(test_cfg,pre,g))),
        heldout=dict(rows=tt[0]["rows"]-n,frames=tt[0]["frames"][n:].tolist(),horizon_s=float(tt[0]["times"][-1]-tt[0]["times"][n-1])),floor=floor,
        training={m:{k:v for k,v in f.items() if k not in ("config","throw","theta")}|dict(rows=f["throw"]["rows"],frames=[int(f["throw"]["frames"][0]),int(f["throw"]["frames"][-1])]) for m,f in fits.items()},
        model=dict(box=test_cfg["box"],dt=test_cfg["dt"],gravity_m_s2=test_cfg["gravity_m_s2"],observation_weights=test_cfg["observation_weights"],initial_state_bounds=test_cfg["initial_state"],
            contact_penetration_tolerance_m=test_cfg["contact_penetration_tolerance_m"],start_tolerance_m=start_tolerance(test_cfg),support=test_cfg.get("support") or dict(kind="static_table")),cases=[])
    npz=dict(frames=full["frames"],times_obs=full["times"],t_start_s=full["t_start"],positions_obs=full["positions"],quaternions_obs=full["quaternions"],prefix_count=n,heldout_mask=np.arange(full["rows"])>=n,
        case_labels=np.array([m[0] for m in mus]),case_friction=np.array([m[1] for m in mus]),
        readme="positions_obs / quaternions_obs = M3T track rows (observations, not ground truth); pred_* = forecast from the prefix-fitted state with fixed friction, sampled at the capture times; rows with heldout_mask were never given to the optimizer")
    directions.append(direction)
    with ResidualPool(test_cfg,[pre],guesses,initial,workers) as pool:   # one pool per direction: the same prefix residual serves every friction case and seed
        direction["parallel"]=dict(workers=workers,start_method="spawn" if workers>1 else "in-process",pool_startup_seconds=pool.startup_seconds)
        for label,mu,src in mus:
            case=dict(label=label,friction=mu,**src)
            try:
                seed,result,runs=fit_initial_state(cv,pool,initial,bounds,mu,optimize);st=unpack(np.r_[mu,result.x],guesses)[1][0];fc=forecast(test_cfg,full,n,mu,st)
                case.update(status="done",chosen_seed=seed,seeds=runs,prefix_cost=float(result.cost),prefix_evaluations=int(result.nfev),prefix_seconds=sum(r["seconds"] for r in runs),
                    prefix_cost_from_full_rollout=fc["prefix_cost_from_full_rollout"],heldout=fc["heldout"],
                    initial_state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()))
                npz[f"pred_positions_{label}"]=fc["positions"];npz[f"pred_quaternions_{label}"]=fc["quaternions"];npz[f"position_error_mm_{label}"]=fc["position_error_mm"];npz[f"orientation_error_deg_{label}"]=fc["orientation_error_deg"]
            except Exception as error:case.update(status="failed",error=repr(error))
            direction["cases"].append(case);direction["pool_batches"]=pool.batches;direction["candidates_dispatched"]=pool.candidates
            h=case.get("heldout",{});print(f"  [{case['status']}] {direction['label']} {label}: friction {mu:.4f}, prefix cost {case.get('prefix_cost')} (seed {case.get('chosen_seed')}), held-out {h.get('rmse_position_mm')} mm / {h.get('rms_orientation_deg')} deg {case.get('error','')}",flush=True)
            write(direction,npz)
    done=[c for c in direction["cases"] if c["status"]=="done"]
    direction["best_prefix_case"]=min(done,key=lambda c:c["prefix_cost"])["label"] if done else None   # reported only: nothing is selected on it
    direction["status"]="done" if len(done)==len(mus) else "partial" if done else "failed";write(direction,npz);return direction

def plot_forecast(path,direction,npz,spans=(),title=None,xlabel=None):
    """spans: extra (t_lo, t_hi, colour) shadings; title / xlabel override the cross-validation wording (full-video mode)."""
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    t=npz["times_obs"];n=int(npz["prefix_count"]);P=npz["positions_obs"];labels=[str(l) for l in npz["case_labels"]];colour=dict(zip(labels,CASE_PALETTE));done=[c for c in direction["cases"] if c["status"]=="done"]
    fig,ax=plt.subplots(5,1,figsize=(10,13),sharex=True)
    for i,c in enumerate("xyz"):
        ax[i].plot(t,P[:,i],"ko",ms=4,label="observed (M3T track; not ground truth)" if i==0 else None)
        for case in done:ax[i].plot(t,npz[f"pred_positions_{case['label']}"][:,i],"-",lw=1.2,color=colour[case["label"]],label=f"{case['label']} (friction {case['friction']:.3f})" if i==0 else None)
        ax[i].set_ylabel(f"COM {c} [m]")
    for case in done:
        ax[3].plot(t,npz[f"position_error_mm_{case['label']}"],"o-",ms=3,lw=1,color=colour[case["label"]]);ax[4].plot(t,npz[f"orientation_error_deg_{case['label']}"],"o-",ms=3,lw=1,color=colour[case["label"]])
    for a in ax:
        a.axvspan(t[0],t[n-1],color="grey",alpha=.15);a.grid(alpha=.2);a.spines[["top","right"]].set_visible(False)
        for lo,hi,c in spans:a.axvspan(lo,hi,color=c,alpha=.12,lw=0)
    ax[0].legend(fontsize=7,ncol=2,frameon=False);ax[3].set_ylabel("position error [mm]");ax[4].set_ylabel("orientation error [deg]")
    ax[4].set_xlabel(xlabel or f"Time from first accepted pose [s]"+chr(10)+f"Shaded: {n} initialization poses; remaining points: held-out predictions")
    ax[3].set_yscale("log")
    frame=f"top camera frame (moving tray{', convex collision parts' if direction['support']=='moving_tray' else ''}; conditional on the measured tray motion)" if direction["support"] in MOVING else "table frame (static table)"
    fig.suptitle(title or f"{direction['pair']}: {direction['train']} -> {direction['test']} | fixed friction"+chr(10)+f"{frame}; observations: M3T tracks",fontsize=9)
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)

def write_cross_validation(out,cv,directions,cfg):
    """summary.json (settings, provenance and every direction/case), summary.csv (one row per direction x friction case) and comparison.png."""
    import csv
    notes=["Held-out protocol: friction fixed to a saved single-motion training fit (eki, cem separately) or a control value; the first prefix_rows accepted rows of the test motion fit the 12 initial-state coordinates (prefix-only guess and bounds, best finite prefix cost across seeds), every later row is forecast from that state without any state update and scored.",
        "The held-out rows are never supplied to the state optimizer and never influence seed selection; the training friction is not refit and the test fit's own theta is not read.",
        "Moving tray: the plane height is the median floor_z_m at the prefix frames only; the tray trajectory (robot-rigid or image track, smoothed) over the whole interval is the measured support input, so these forecasts are conditional on the measured support motion.",
        "Moving tray geometry (support.kind moving_tray): the tray asset mesh as fixed convex collision parts (floor and walls, one shared friction) in the unshifted asset frame; no plane height is derived from any box pose; training fits are geometry fits re-verified with the same geometry (parts hash frozen in their configs), never reused plane fits.",
        "Observations are M3T pose tracks (conditional on the recorded stereo scale), not ground truth; errors are forecast-vs-track discrepancies.",
        "Model assumptions retained from the training fits: box mass assumed (not identified), uniform-density COM, assumed whitening weights, native SIMPLE stepping at dt, interpolation at the capture times.",
        "Normalized mean squared whitened residual = 2 J / (6 held-out rows) with J = 0.5 r'r over the whitened position/SO(3) residuals; 1 would mean residuals at the assumed weights."]
    rows=[]
    for d in directions:
        base=dict(pair=d["pair"],train=d["train"],test=d["test"],direction=d["label"],direction_status=d["status"],support=d.get("support"),test_rows=(d.get("test_motion") or {}).get("rows"),
            prefix_rows=(d.get("prefix") or {}).get("rows"),heldout_rows=(d.get("heldout") or {}).get("rows"),heldout_horizon_s=(d.get("heldout") or {}).get("horizon_s"),best_prefix_case=d.get("best_prefix_case"),error=d.get("error"))
        for c in d.get("cases") or [dict(label=None,status=d["status"])]:
            h=c.get("heldout") or {};rows.append(dict(base,case=c.get("label"),friction=c.get("friction"),friction_source=c.get("friction_source"),status=c.get("status"),chosen_seed=c.get("chosen_seed"),
                prefix_cost=c.get("prefix_cost"),prefix_evaluations=c.get("prefix_evaluations"),prefix_seconds=c.get("prefix_seconds"),per_seed_prefix_cost={r["seed"]:r["prefix_cost"] for r in c.get("seeds",[])},
                heldout_rmse_position_mm=h.get("rmse_position_mm"),heldout_rms_orientation_deg=h.get("rms_orientation_deg"),heldout_cost=h.get("cost"),heldout_normalized_msr=h.get("normalized_mean_squared_whitened_residual"),plane_domain_exit_frame=(c.get("plane_domain") or {}).get("first_heldout_outside_frame"),case_error=c.get("error")))
    (out/"summary.json").write_text(json.dumps(dict(status="exploratory held-out-motion forecasting with fixed friction; conditional on the recorded stereo scale, the assumed mass and weights, and (moving tray) the measured support motion; not a ground-truth claim",
        settings={k:v for k,v in cv.items()},source_config=str(cfg["_path"].resolve()),dt=cfg["dt"],generated=time.strftime("%Y-%m-%dT%H:%M:%S"),directions=directions,notes=notes),indent=1,default=float))
    keys=list(dict.fromkeys(k for r in rows for k in r));flat=lambda v:json.dumps(v,default=float) if isinstance(v,(list,dict)) else v
    with open(out/"summary.csv","w",newline="") as fh:w=csv.DictWriter(fh,fieldnames=keys);w.writeheader();[w.writerow({k:flat(r.get(k)) for k in keys}) for r in rows]
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    labels=[f"train_{m}" for m in cv["methods"]]+[f"control_{c:.2f}" for c in cv["control_frictions"]];colour=dict(zip(labels,CASE_PALETTE));dirs=[d["label"] for d in directions]
    fig,ax=plt.subplots(1,3,figsize=(15,4.6));x=np.arange(len(dirs));wd=.8/len(labels)
    for j,lab in enumerate(labels):
        xs=[];vals={k:[] for k in ("rmse_position_mm","rms_orientation_deg","normalized_mean_squared_whitened_residual")}
        for i,d in enumerate(directions):
            c=next((c for c in d.get("cases",[]) if c["label"]==lab and c["status"]=="done"),None)
            if c:xs.append(i+(j-(len(labels)-1)/2)*wd);[vals[k].append(c["heldout"][k]) for k in vals]
        if xs:[a.bar(xs,vals[k],wd*.9,color=colour[lab],lw=0,label=lab) for a,k in zip(ax,vals)]   # a case without any finished direction gets no bar and no legend entry
    for a,t in zip(ax,("held-out RMSE of COM position [mm]","held-out RMS orientation error [deg]","held-out normalized mean squared whitened residual 2J/(6n)")):
        a.set_xticks(x);a.set_xticklabels(dirs,fontsize=8,rotation=15);a.set_title(t,fontsize=9);a.grid(axis="y",lw=.4,alpha=.4);a.spines[["top","right"]].set_visible(False)
    if any(c["status"]=="done" for d in directions for c in d.get("cases",[])):
        ax[0].set_yscale("log");ax[2].set_yscale("log")
    ax[0].legend(fontsize=8,frameon=False)
    fig.suptitle(f"cross-motion held-out forecasts with fixed friction: {cv['prefix_rows']}-row prefix state fit, later rows scored; observations are M3T tracks, not ground truth",fontsize=9)
    fig.tight_layout();fig.savefig(out/"comparison.png",dpi=120);plt.close(fig)

def cross_validate(cfg):
    """cross_validation section: every configured pair in both directions. Per direction the saved training fits (methods) are verified and their
    frictions reused, the test motion is loaded through its own saved config, and each friction case (training values + controls) gets a prefix
    state fit and a scored forecast. Outputs: <output>/<pair>/<train>_to_<test>/{forecast.npz,forecast.png,direction.json} and
    <output>/summary.{json,csv} + comparison.png, rewritten after every case. Training fit folders are read only."""
    cv=cfg["cross_validation"];out=resolve(cfg,cv["output"]);out.mkdir(parents=True,exist_ok=True)
    scripts=Path(os.environ.get("VIDEO_SYSID_SCRIPTS",resolve(cfg,cfg["sysid_scripts"])));sys.path.insert(0,str(scripts))
    from optimizers import optimize
    import simple
    sf=cv["state_fit"];ens=sf.get(sf.get("optimizer"),{}).get("ensemble_size",32)
    if sf.get("optimizer")=="eki" and ens<=12:raise ValueError(f"state_fit EKI ensemble_size {ens} must exceed the 12 initial-state coordinates")
    if sf.get(sf.get("optimizer"),{}).get("global_indices"):raise ValueError("state_fit must not declare global_indices: friction is fixed, nothing is searched globally")
    workers,cpus=worker_count(cfg);print(f"cross_validate: {workers} residual worker(s), {cpus} usable CPUs, SIMPLE {simple.__version__}, output {out}",flush=True);directions=[]
    def write(direction,npz):
        d_out=Path(direction["output"]);d_out.mkdir(parents=True,exist_ok=True);np.savez_compressed(d_out/"forecast.npz",**npz);(d_out/"direction.json").write_text(json.dumps(direction,indent=1,default=float))
        plot_forecast(d_out/"forecast.png",direction,npz);write_cross_validation(out,cv,directions,cfg)
    for pair,(a,b) in cv["pairs"].items():
        for train,test in ((a,b),(b,a)):
            label=f"{train}_to_{test}";print(f"[run] {pair}/{label}",flush=True)
            try:run_direction(cv,cfg,pair,train,test,out/pair/label,optimize,workers,directions,write)
            except Exception as error:
                if not directions or directions[-1]["label"]!=label or directions[-1]["pair"]!=pair:directions.append(dict(pair=pair,train=train,test=test,label=label,status="failed",cases=[]))
                directions[-1].update(status="failed",error=repr(error));write_cross_validation(out,cv,directions,cfg)
            d=directions[-1];print(f"[{d['status']}] {pair}/{label}: {sum(c['status']=='done' for c in d['cases'])}/{len(d['cases'])} friction cases {d.get('error','')}",flush=True)
    return directions

# ----------------------------------------------------------------------------- whole-video conditional friction fit (mode: full_video:<name>)
REJECTED_FULL=1e12   # full-video friction fit only: an all-REJECTED residual (dynamics failure for that friction) is amplified so that it can never beat a finite rollout with large errors

def tray_diagnostics(frames,times,poses,first_held,smoothing,source,limitation):
    """One tray support track over the WHOLE record (every structurally valid row): what TrayKinematics smoothing removes, the smoothed derivative
    norms, the normal drift relative to the first sample and the displacement from the first sample, split at the first held frame. Called for the
    raw M3T track (baseline) and for the SELECTED tray input (select_tray_input; the same track in raw_m3t mode). Before the pickup the tray is
    physically at rest, so drift / displacement / acceleration there is support-INPUT error that the simulator receives as tray motion; it is
    reported, never corrected here, and nothing here is an accuracy claim."""
    from support.moving_plane import TrayKinematics
    t,P,fr=times,poses,frames;kin=TrayKinematics(t,P,**smoothing);k=kin.at(t)
    drift=np.degrees(np.arccos(np.clip(P[:,:3,2]@P[0,:3,2],-1,1)));disp=1000*np.linalg.norm(P[:,:3,3]-P[0,:3,3],axis=1)
    norms={"smoothed_acceleration_m_s2":np.linalg.norm(k["a0"],axis=1),"smoothed_angular_rate_rad_s":np.linalg.norm(k["omega"],axis=1),"smoothed_angular_acceleration_rad_s2":np.linalg.norm(k["alpha"],axis=1)}
    q=lambda x,m:dict(median=float(np.median(x[m])),p90=float(np.percentile(x[m],90)),max=float(x[m].max()))
    seg=lambda m:dict(rows=int(m.sum()),frames=[int(fr[m][0]),int(fr[m][-1])],normal_drift_vs_first_sample_deg=q(drift,m),displacement_from_first_sample_mm=q(disp,m),**{n:q(x,m) for n,x in norms.items()})
    return dict(source=source,rows=int(len(fr)),smoothing=kin.residual_stats(),opening_10_seconds=seg(t<t[0]+10),before_first_held_frame=seg(fr<first_held),from_first_held_frame=seg(fr>=first_held),whole_record=seg(np.ones(len(fr),bool)),known_limitation=limitation)

RAW_TRAY_LIMITATION="the raw tray normal drifts (reported above) while the tray is still at rest on the table: this is support-track error passed to the rollout as tray motion, not real motion and not corrected; the lift itself starts before the first held frame (robot grasp ~284, lift ~295 per pose_benchmark.yaml), so the tail of before_first_held_frame contains real motion"

def quintic(s):s=np.clip(s,0.,1.);return s**3*(10-15*s+6*s*s)

def select_tray_input(fv,tray,staged):
    """full_video tray INPUT policy (full_video.<name>.tray_input): preprocessing of the prescribed SUPPORT trajectory only. It is never a box-pose
    correction and never a fit-interval mask: every accepted box row stays in the objective, one continuous rollout, no resets, no box pose is read.
    raw_m3t (default when the key is absent, e.g. old snapshots): every structurally valid raw M3T tray sample. hybrid = manually reviewed support
    annotation: (a) stationary segments [lo,hi) replaced by one constant anchor pose = mean position and Rotation.mean over the valid raw rows of
    anchor_frames [lo,hi) (inside the segment; frame 0 alone is the image-seeded rest pose); (b) robot_frames [lo,hi): the staged
    tray_world_from_tray_robot rows (held-window rigid relation, calibration NOT refit) at weight 1 on [lo+blend, hi-blend], never sampled or
    extrapolated outside [lo,hi) or the staged held mask; (c) raw M3T everywhere else. Weights ramp over blend_frames with a quintic smoothstep in
    ACTUAL capture time (endpoints = the nearest recorded frames; stationary ramps lie outside the segment, robot ramps inside robot_frames; a ramp cut
    by the record edge keeps weight 1). Blend: p = (1-w) p_raw + w p_target, R = R_raw Exp(w log(R_raw^-1 R_target)); the blend plus TrayKinematics
    smoothing leave small non-zero derivatives near the segment boundaries (no accuracy claim). Raw arrays are untouched, no row is dropped (the
    selected rows are exactly the raw valid rows). Returns (tray_t, tray_poses, policy report)."""
    pol=fv.get("tray_input") or {};mode=pol.get("mode","raw_m3t");fr,t,P,v=tray["frames"],tray["times"],tray["poses"],tray["valid"];n=len(fr)
    if not np.isfinite(t).all():raise ValueError("tray capture times must be finite")
    if mode=="raw_m3t":return t[v],P[v].copy(),dict(mode=mode,rows=int(v.sum()),summary="raw M3T tray track (region-only, seeded at the rest frame 0), every structurally valid sample; the robot-rigid relation is NOT used",short="raw M3T tray input",
        role="SUPPORT input only: no box pose is read or corrected, no fit-interval mask, every accepted box row stays in the objective, one continuous rollout",sources={"raw":dict(rows=int(v.sum()),frames=[int(fr[v][0]),int(fr[v][-1])])})
    if mode!="hybrid":raise ValueError(f"tray_input.mode {mode!r}: raw_m3t or hybrid")
    blend=int(pol.get("blend_frames",20));T=np.full((n,4,4),np.nan);w=np.zeros(n);src=np.full(n,"raw",object);tt=lambda f:float(t[np.argmin(np.abs(fr-f))]);anchors=[];robot=None
    if blend<1:raise ValueError("tray_input.blend_frames must be >= 1")
    def support(label,lo,hi,target,ramp_in,ramp_out):   # weight 1 on [lo,hi); quintic ramps over frames a..b (times of the nearest recorded frames) rising over ramp_in, falling over ramp_out
        wk=((fr>=lo)&(fr<hi)).astype(float)
        for (a,b),rise in ((ramp_in,True),(ramp_out,False)):
            m=(fr>=a)&(fr<=b);s=quintic((t[m]-tt(a))/(tt(b)-tt(a))) if (a>=fr[0] and b<=fr[-1]) else np.ones(int(m.sum()));wk[m]=np.maximum(wk[m],s if rise else 1-s)
        on=wk>0
        if not on.any():raise ValueError(f"tray_input: {label} support [{lo}, {hi}) selects no recorded frame")
        if (w[on]>0).any():raise ValueError(f"tray_input: {label} support (frames {fr[on][0]}-{fr[on][-1]} incl. ramps) overlaps {sorted(set(src[on])-{'raw'})}")
        w[on]=wk[on];src[on]=label;T[on]=target[on] if target.ndim==3 else target
    for k,seg in enumerate(pol.get("stationary") or []):
        (lo,hi),(a0,a1)=[int(x) for x in seg["frames"]],[int(x) for x in seg["anchor_frames"]]
        if not (lo<=a0<a1<=hi):raise ValueError(f"tray_input: anchor_frames {[a0,a1]} must lie inside the stationary segment {[lo,hi]}")
        rows=v&(fr>=a0)&(fr<a1)
        if not rows.any():raise ValueError(f"tray_input: no structurally valid raw tray row in anchor_frames {[a0,a1]}")
        Ra=Rotation.from_matrix(P[rows,:3,:3]);A=np.eye(4);A[:3,:3]=Ra.mean().as_matrix();A[:3,3]=P[rows,:3,3].mean(0)
        support(f"stationary_{k}",lo,hi,A,(lo-blend,lo),(hi,hi+blend))
        anchors.append(dict(segment_frames=[lo,hi],anchor_frames=[a0,a1],anchor_rows=int(rows.sum()),position_m=A[:3,3].tolist(),quaternion_xyzw=Ra.mean().as_quat().tolist(),
            raw_spread_in_anchor=dict(max_position_mm=float(1000*np.linalg.norm(P[rows,:3,3]-A[:3,3],axis=1).max()),max_rotation_deg=float(np.degrees((Ra.mean().inv()*Ra).magnitude().max()))),
            ramps=dict(onset_frames=[lo-blend,lo],offset_frames=[hi,hi+blend]),source="mean position and Rotation.mean of the structurally valid raw M3T rows of anchor_frames (frame 0 = image-seeded rest pose); no box pose involved"))
    if pol.get("robot_frames"):
        lo,hi=[int(x) for x in pol["robot_frames"]]
        if hi-lo<=2*blend:raise ValueError(f"tray_input: robot_frames {[lo,hi]} must be longer than 2 * blend_frames")
        with np.load(staged,allow_pickle=True) as d:
            sf=d["frame_ids"].astype(int);st=d["capture_times_seconds"].astype(float);Rb=d["tray_world_from_tray_robot"].astype(float);held=d["held"].astype(bool);rp=d["relation_residual_position_m"].astype(float);rr=d["relation_residual_rotation_rad"].astype(float)
            settings=json.loads(str(d["settings"]));staged_src=str(d["tray_source"])
        sel=np.flatnonzero((fr>=lo)&(fr<hi));j=np.minimum(np.searchsorted(sf,fr[sel]),len(sf)-1)
        if not (len(sel) and np.array_equal(sf[j],fr[sel]) and np.isfinite(st[j]).all() and np.abs(st[j]-t[sel]).max()<=1e-6):raise ValueError("tray_input: staged frame ids / capture times do not match the raw tray track on robot_frames")
        R=Rb[j];fin=np.isfinite(R).all((1,2))
        if not (fin.all() and held[j].all()):raise ValueError(f"tray_input: no finite staged robot tray pose inside the held mask at frames {fr[sel][~(fin&held[j])].tolist()}: robot_frames must lie inside the staged held window; nothing is extrapolated")
        if np.abs(R[:,3]-[0,0,0,1]).max()>1e-9 or np.abs(np.einsum("nji,njk->nik",R[:,:3,:3],R[:,:3,:3])-np.eye(3)).max()>1e-6 or np.abs(np.linalg.det(R[:,:3,:3])-1).max()>1e-6:raise ValueError("tray_input: staged robot tray poses are not proper SE(3)")
        target=np.full((n,4,4),np.nan);target[sel]=R;support("robot",lo+blend,hi-blend,target,(lo,lo+blend),(hi-blend,hi))
        robot=dict(file=str(staged),key="tray_world_from_tray_robot",staged_tray_source=staged_src,frames=[lo,hi],rows=int(len(sel)),staged_held_frames=[int(sf[held][0]),int(sf[held][-1])+1],relation_fit=settings.get("relation_fit"),staged_held_window=settings.get("held_window"),
            ramps=dict(onset_frames=[lo,lo+blend],offset_frames=[hi-blend,hi]),relation_residual_vs_m3t_on_these_rows=dict(median_position_mm=float(1000*np.nanmedian(rp[j])),median_rotation_deg=float(np.degrees(np.nanmedian(rr[j])))),
            note="robot EE mapped through the staged cam_from_base / ee_from_tray (fitted inside the held window at staging, not refit here); sampled ONLY at recorded frames inside robot_frames and the staged held mask, never extrapolated")
    on=np.flatnonzero(v&(w>0));Rr=Rotation.from_matrix(P[on,:3,:3]);Rt=Rotation.from_matrix(T[on,:3,:3]);S=P.copy()
    S[on,:3,:3]=(Rr*Rotation.from_rotvec(w[on,None]*(Rr.inv()*Rt).as_rotvec())).as_matrix();S[on,:3,3]=(1-w[on,None])*P[on,:3,3]+w[on,None]*T[on,:3,3]
    if not np.isfinite(S[v]).all():raise ValueError("tray_input: the selected tray poses are not finite")
    dp=np.full(n,np.nan);dr=np.full(n,np.nan);dp[v]=1000*np.linalg.norm(S[v,:3,3]-P[v,:3,3],axis=1);dr[v]=np.degrees((Rotation.from_matrix(P[v,:3,:3]).inv()*Rotation.from_matrix(S[v,:3,:3])).magnitude())
    lab=np.array([l if wi in (0.,1.) else f"{l}_ramp" for l,wi in zip(src,w)]);q=lambda x:dict(median=float(np.nanmedian(x)),p90=float(np.nanpercentile(x,90)),max=float(np.nanmax(x)))
    sources={l:dict(rows=int((m:=(lab==l)&v).sum()),frames=[int(fr[m][0]),int(fr[m][-1])],mean_target_weight=float(w[m].mean()),selected_minus_raw=dict(position_mm=q(dp[m]),rotation_deg=q(dr[m]))) for l in dict.fromkeys(lab)}
    st_fr=[a["segment_frames"] for a in anchors];rb_fr=robot["frames"] if robot else None
    return t[v],S[v],dict(mode=mode,rows=int(v.sum()),blend_frames=blend,stationary=anchors,robot=robot,sources=sources,target_weight_rows=dict(one=int((w==1).sum()),ramp=int(((w>0)&(w<1)).sum()),zero=int((w==0).sum())),
        selected_minus_raw_all_rows=dict(position_mm=q(dp),rotation_deg=q(dr)),blend="quintic smoothstep in capture time (endpoints = nearest recorded frames); p linear, R = R_raw Exp(w log(R_raw^-1 R_target))",
        summary=f"hybrid tray input: constant stationary anchors on {st_fr}, "+(f"staged robot-rigid tray poses on {rb_fr} (weight 1 on [{rb_fr[0]+blend}, {rb_fr[1]-blend}]), " if rb_fr else "")+f"raw M3T elsewhere; {blend}-frame quintic ramps in capture time; manually reviewed support annotation (not fit interval masks)",
        short=f"hybrid tray input (stationary anchors {st_fr} / robot-rigid {rb_fr} / raw M3T elsewhere)",
        role="SUPPORT preprocessing of the prescribed tray trajectory only: no box pose is read or corrected, no fit-interval mask, every accepted box row stays in the objective, one continuous rollout; the staged robot relation / calibration is not refit")

def full_video_inputs(cfg,name):
    """full_video.<name>: both RAW M3T tracks over the whole record, structural screening only (no sliding / speed / wall / rest / review / held gates),
    the full observation record, its first initialization_rows prefix, report-only masks (review caution, held window) and the support diagnostics
    (raw baseline + selected tray input). No physics is run here. The staged observations file supplies box size, COM convention and gravity direction,
    and in tray_input.mode hybrid the robot-rigid tray poses on robot_frames only."""
    from support.moving_plane import read_collision_parts
    fv=cfg["full_video"][name];cfg.update(output=fv["output"],support=fv["support"],friction=fv["friction"],fit_profile=f"full_video:{name}")
    if support_kind(cfg)!="moving_tray":raise ValueError("full_video expects support.kind moving_tray (fixed convex tray parts in the unshifted asset frame)")
    ic=cfg["integration_candidates"];root=resolve(cfg,ic["benchmark_root"]);box=read_m3t(resolve(cfg,fv["box_track"]));tray=read_m3t(resolve(cfg,fv["tray_track"]))
    if not (np.array_equal(box["frames"],tray["frames"]) and np.allclose(box["times"],tray["times"],atol=1e-6,rtol=0)):raise ValueError("box and tray tracks must list the same hardware captures at the same times")
    hw=hardware_frames(root,fv["clips"]["box"]);times=check_times(box["frames"],box["times"],hw);fr=box["frames"];t=box["times"]   # read_m3t already rejects duplicate / non-increasing timestamps and non-proper rotations
    with np.load(resolve(cfg,fv["staged_metadata"]),allow_pickle=True) as d:dims=d["box_dimensions_m"].astype(float);com=str(d["com_assumption"]);g_world=d["gravity_world"].astype(float)
    if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6) or com!=cfg["box"]["com"]:raise ValueError(f"staged box dimensions {dims.tolist()} / COM '{com}' differ from the config")
    q=quats(box["poses"][:,:3,:3]);qok=np.isfinite(q).all(1)&(np.abs(np.linalg.norm(q,axis=1)-1)<1e-6);ok=box["valid"]&tray["valid"]&qok
    screening=dict(rows=int(len(fr)),accepted=int(ok.sum()),rejected=int((~ok).sum()),box_invalid_frames=fr[~box["valid"]].tolist(),tray_invalid_frames=fr[~tray["valid"]].tolist(),bad_quaternion_frames=fr[~qok].tolist(),rejected_frames=fr[~ok].tolist(),
        duplicate_or_nonincreasing_time_rows=0,capture_time_check=times,gates="structural only: finite proper SE(3) for box AND tray, unit quaternion; no sliding / speed / wall / rest / review / held / manual interval gate")
    gpath=str(resolve(cfg,fv["support"]["collision_geometry"]));g=read_collision_parts(gpath);want=fv["support"].get("collision_geometry_sha256")
    if want and want!=g["parts_sha256"]:raise ValueError(f"collision geometry {gpath}: parts_sha256 {g['parts_sha256'][:12]} differs from the one frozen in the config ({want[:12]})")
    idx=np.flatnonzero(ok);t0=float(t[idx[0]]);qn=q[idx]/np.linalg.norm(q[idx],axis=1,keepdims=True)
    tray_t,tray_poses,pol=select_tray_input(fv,tray,resolve(cfg,fv["staged_metadata"]))   # tray INPUT policy (raw_m3t / hybrid): support preprocessing only, chosen BEFORE prefix_record; the raw track stays untouched
    full=dict(name=f"{name}_full",index=0,frames=fr[idx],times=t[idx]-t0,t_start=t0,positions=box["poses"][idx,:3,3].copy(),quaternions=qn,gaps=int(np.sum(np.diff(fr[idx])>1)),rows=int(len(idx)),role="full_video",diagnostic=False,
        tray_t=tray_t,tray_poses=tray_poses,gravity_world=g_world,tray_source=f"{pol['mode']}_full_record",   # every valid tray row of the selected input, unshifted asset frame (the geometry carries the floor)
        collision_geometry=gpath,collision_geometry_sha256=g["parts_sha256"],collision_source=g["source"]["mesh"],collision_source_sha256=g["source"]["sha256"],collision_parts=int(g["part_count"]))
    n0=int(fv["initialization_rows"]);pre,full,floor=prefix_record(cfg,full,n0,None)
    pb=yaml.safe_load(resolve(cfg,ic["pose_benchmark_config"]).read_text());clips={c["name"]:c for c in pb["clips"]};rev=clips[fv["clips"]["box"]]["tracking_review"]
    lab=interval_labels(full["frames"],rev["intervals"]);caution=np.array([str(s).startswith(("caution","rejected","limited")) for s in lab])
    hwin=windows_of(cfg["support_models"][fv["report_held_window_from"]]["held_window"]);held=rows_in(full["frames"],hwin)
    masks=dict(initialization=np.arange(full["rows"])<n0,review_caution=caution,held=held,before_held=full["frames"]<hwin[0][0],after_held=full["frames"]>=hwin[-1][1])
    review=dict(box_clip=fv["clips"]["box"],box_review_status=rev["status"],tray_clip=fv["clips"]["tray"],tray_review_status=clips[fv["clips"]["tray"]]["tracking_review"]["status"],intervals=rev["intervals"],
        rows_per_review_status={str(s):int(c) for s,c in zip(*np.unique(lab,return_counts=True))},caution_rows=int(caution.sum()),caution_frames=[int(f) for f in full["frames"][caution]],
        held_window=hwin,rows=dict(before_held=int(masks["before_held"].sum()),held=int(held.sum()),after_held=int(masks["after_held"].sum())),use="REPORTING ONLY: nothing here gates, resets or weights the primary objective")
    cov=coverage(fr,ok,hw,int(fr[0]),int(fr[-1])+1)
    return dict(full=full,prefix=pre,floor=floor,masks=masks,screening=screening,review=review,coverage=dict(expected_hardware_frames=len(cov["expected_hardware_frames"]),missing_pose_frames=cov["missing_pose_frames"],absent_backend_row_frames=cov["absent_backend_row_frames"],
        omitted_duplicate_video_frames=cov["omitted_duplicate_video_frames"],source_frames=[int(fr[0]),int(fr[-1])+1],note="frames absent from both tracks (encoded duplicates / dropped captures) have no observation and are not fabricated; the rollout runs continuously across them"),
        support=support_diagnostics(tray,tray_t,tray_poses,pol,hwin[0][0],fv["support"].get("smoothing") or {}))

def support_diagnostics(tray,tray_t,tray_poses,pol,first_held,smoothing):
    """Raw baseline AND the selected tray input (identical in raw_m3t mode) through the same tray_diagnostics, plus the policy report."""
    v=tray["valid"];raw=tray_diagnostics(tray["frames"][v],tray["times"][v],tray["poses"][v],first_held,smoothing,"raw M3T tray track (region-only, seeded at the rest frame 0), all structurally valid rows, smoothed by TrayKinematics: BASELINE diagnostics"+(" = the support input of this run" if pol["mode"]=="raw_m3t" else ", NOT the support input of this run"),RAW_TRAY_LIMITATION)
    sel=raw if pol["mode"]=="raw_m3t" else tray_diagnostics(tray["frames"][v],tray_t,tray_poses,first_held,smoothing,f"SELECTED support input, smoothed by TrayKinematics: {pol['summary']}",
        "stationary segments carry a constant anchor (their raw drift is removed by the reviewed annotation, not measured away); the pickup (robot grasp ~284, lift ~295 per pose_benchmark.yaml) lies in the raw / ramp region between the first stationary segment and the robot support, so motion reported before the first held frame there is partly real tray motion, not an error; the blend and the TrayKinematics smoothing leave non-zero derivatives near the segment boundaries; no accuracy claim")
    return dict(policy=pol,input_used="selected",selected=sel,raw_baseline=raw)

def full_video_snapshot(cfg,name):
    """Compact self-contained config snapshot (absolute paths) of everything the full-video fit reads."""
    fv=cfg["full_video"][name];f=dict(fv,**{k:str(resolve(cfg,fv[k])) for k in ("output","box_track","tray_track","staged_metadata")});f["support"]=dict(fv["support"],collision_geometry=str(resolve(cfg,fv["support"]["collision_geometry"])))
    f["initialization_strategy"]=fv.get("initialization_strategy","prefix_eki");f["tray_input"]=fv.get("tray_input") or {"mode":"raw_m3t"};f["report_held_window"]=cfg["support_models"][fv["report_held_window_from"]]["held_window"];snap={k:cfg[k] for k in ("box","dt","gravity_m_s2","contact_penetration_tolerance_m","initial_state","observation_weights","parallel")}
    snap.update(sysid_scripts=str(resolve(cfg,cfg["sysid_scripts"])),pose_benchmark_config=str(resolve(cfg,cfg["integration_candidates"]["pose_benchmark_config"])),full_video={name:f},source_config=str(cfg["_path"].resolve()))
    from support.moving_plane import read_collision_parts
    f["support"]["collision_geometry_sha256"]=read_collision_parts(f["support"]["collision_geometry"])["parts_sha256"]
    snap["integration_candidates"]={k:str(resolve(cfg,cfg["integration_candidates"][k])) for k in ("benchmark_root","pose_benchmark_config")}
    source=fv["report_held_window_from"];snap["support_models"]={source:{"held_window":cfg["support_models"][source]["held_window"]}}
    snap["box"]=dict(cfg["box"],mass_source=str(resolve(cfg,cfg["box"]["mass_source"])))
    return yaml.safe_dump(json.loads(json.dumps(snap,default=float)),sort_keys=False)

def pose_trend(pre):
    """initialization_strategy pose_trend, data part (pure numpy, no simulation): linear least-squares trend in time over the prefix rows.
    Positions: p(t) ~ p0 + v0 t (world COM). Rotations: world-relative logs (R_i R_ref^-1).as_rotvec() ~ a + w0 t, R0 = Exp(a) R_ref, w0 world.
    A local pose trend of the first observed rows; not a ballistic model and not a zero-velocity assumption."""
    t=pre["times"];A=np.c_[np.ones(len(t)),t];cp=np.linalg.lstsq(A,pre["positions"],rcond=None)[0];Rref=Rotation.from_quat(pre["quaternions"][0])
    rel=(Rotation.from_quat(pre["quaternions"])*Rref.inv()).as_rotvec();cr=np.linalg.lstsq(A,rel,rcond=None)[0];R0=Rotation.from_rotvec(cr[0])*Rref
    fit_p=1000*np.linalg.norm(pre["positions"]-A@cp,axis=1);fit_r=np.degrees(np.linalg.norm(rel-A@cr,axis=1))
    return dict(position=cp[0],quaternion=R0.as_quat(),linear_velocity=cp[1],angular_velocity=cr[1],rows=int(len(t)),span_s=float(t[-1]),
        trend_residual=dict(position_mm=dict(rms=float(np.sqrt(np.mean(fit_p**2))),max=float(fit_p.max())),rotation_deg=dict(rms=float(np.sqrt(np.mean(fit_r**2))),max=float(fit_r.max()))),rotation_reference="first prefix row")

def admissible_trend_state(cfg,pre,g,bounds,min_clearance=1e-4):
    """pose_trend, admissibility part: the trend pose checked in the SAME collision geometry (initial_clearance). If its signed clearance is below
    min_clearance the position is shifted UP along the smoothed tray's local +z at t_start (pre['_kin0'], populated by initial_clearance) to the first
    feasible height: bracket [0, initial_state.position_m], 20 bisection steps; refuses if even the bracket top does not clear. Only the initial latent
    pose moves; velocities, the rollout and every later row are untouched. Returns the 12-coordinate state vector in the existing layout (no friction
    coordinate) plus the record; raises if any coordinate leaves the layout bounds instead of clipping."""
    tr=pose_trend(pre);st={k:tr[k] for k in ("position","quaternion","linear_velocity","angular_velocity")};c0=float(initial_clearance(cfg,pre,st));n=pre["_kin0"]["R"][:,2].copy();lift=0.;c1=c0
    if c0<min_clearance:
        hmax=float(cfg["initial_state"]["position_m"]);clear=lambda h:float(initial_clearance(cfg,pre,dict(st,position=tr["position"]+h*n)))
        if clear(hmax)<min_clearance:raise ValueError(f"pose_trend: the trend pose penetrates the tray by {-c0*1000:.2f} mm and lifting {hmax*1000:.0f} mm along the tray normal still does not clear it")
        lo,hi=0.,hmax
        for _ in range(20):mid=.5*(lo+hi);lo,hi=(mid,hi) if clear(mid)<min_clearance else (lo,mid)
        lift=hi;st["position"]=tr["position"]+lift*n;c1=clear(lift)
    x=np.r_[st["position"]-g["position"],(Rotation.from_quat(st["quaternion"])*Rotation.from_quat(g["quaternion"]).inv()).as_rotvec(),st["linear_velocity"],st["angular_velocity"]]
    lower,upper=bounds[0][1:],bounds[1][1:];bad=np.flatnonzero((x<lower)|(x>upper))
    if len(bad):raise ValueError(f"pose_trend: state coordinates {bad.tolist()} ({x[bad].tolist()}) leave the initial_state layout bounds; not clipped")
    rec=dict(method="linear pose trend over the prefix rows (least squares in time, world frame; no optimization, no simulation), initial pose lifted along the tray normal only if it penetrates the collision geometry",
        trend=dict(position_m=tr["position"].tolist(),quaternion_xyzw=tr["quaternion"].tolist(),linear_velocity_m_s=tr["linear_velocity"].tolist(),angular_velocity_rad_s=tr["angular_velocity"].tolist(),rows=tr["rows"],span_s=tr["span_s"],residual=tr["trend_residual"],rotation_reference=tr["rotation_reference"]),
        admissibility=dict(min_clearance_m=min_clearance,clearance_before_m=c0,clearance_after_m=c1,lift_m=lift,lift_direction_world=n.tolist(),lift_direction="smoothed tray local +z at t_start (pre._kin0)",bracket_m=[0.,float(cfg["initial_state"]["position_m"])],bisection_iterations=20 if lift else 0,
            note="only the initial latent pose is moved; velocities, later rows and the rollout are untouched; no future pose is used"),state_vector=x.tolist(),bounds_checked=True)
    return x,st,rec

def full_video(cfg,name,validate=False):
    """Mode `full_video:<name>`: SIMPLE whole-video diagnostic. (1) initialization (initialization_strategy): pose_trend = linear pose trend over the first
    initialization_rows accepted poses, lifted along the tray normal only if it penetrates the collision geometry (no optimization); prefix_eki = EKI over the 12
    initial-state coordinates on those rows with friction FIXED at initialization_friction (one run per seed, lowest PREFIX cost wins, never a full cost);
    (2) that 12-vector is frozen and injected into every candidate of a scalar friction fit (fit.methods in order, same frozen state) whose residual is the
    FULL record: one continuous rollout per candidate from the first to the last accepted pose, no resets, every structurally valid row scored in
    J = 0.5 r'r. This is a conditional estimator, not the joint 13-D fit. The tray support input follows full_video.<name>.tray_input (raw_m3t
    or hybrid, select_tray_input): support preprocessing only, never a box-pose correction or an interval mask. Outputs: <output>/config.yaml,
    summary.json and per method <output>/<method>/{summary.json, fit.npz, full_video_fit.npz, full_video_fit.png}."""
    fv=cfg["full_video"][name];inp=full_video_inputs(cfg,name);full,pre,masks=inp["full"],inp["prefix"],inp["masks"];out=resolve(cfg,fv["output"]);n0=pre["rows"]
    initial,bounds,guesses=layout(cfg,[pre]);g=guesses[0]   # guess and bounds from the prefix rows only; initial[0] is irrelevant (friction is injected)
    try:clear=f"signed distance to the tray parts at the guess {initial_clearance(cfg,pre,g):+.4f} m"
    except ImportError as error:clear=f"clearance not computed ({error})"
    s=inp["screening"];print(f"full_video:{name}: {full['rows']}/{s['rows']} rows accepted (structural only; rejected frames {s['rejected_frames']}), frames {full['frames'][0]}-{full['frames'][-1]} ({full['gaps']} gaps; source frames without a hardware capture {inp['coverage']['omitted_duplicate_video_frames']}, captures without a valid pose {inp['coverage']['missing_pose_frames']}), {full['times'][-1]:.2f} s",flush=True)
    print(f"  prefix {n0} rows ({pre['times'][-1]:.3f} s), v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, {clear}; review caution rows {inp['review']['caution_rows']} (kept in the primary score); held/before/after {inp['review']['rows']}",flush=True)
    pol=inp["support"]["policy"];print(f"  tray input [{pol['mode']}]: {pol['summary']}"+(f"; selected - raw median {pol['selected_minus_raw_all_rows']['position_mm']['median']:.1f} mm / {pol['selected_minus_raw_all_rows']['rotation_deg']['median']:.1f} deg, max {pol['selected_minus_raw_all_rows']['position_mm']['max']:.1f} mm / {pol['selected_minus_raw_all_rows']['rotation_deg']['max']:.1f} deg; rows at target weight 1 / ramp / raw {pol['target_weight_rows']}" if pol["mode"]=="hybrid" else ""),flush=True)
    for lab in ("raw_baseline","selected"):
        d=inp["support"][lab];print(f"  {lab.replace('_',' ')} tray support: normal drift in opening 10 s median {d['opening_10_seconds']['normal_drift_vs_first_sample_deg']['median']:.1f} / max {d['opening_10_seconds']['normal_drift_vs_first_sample_deg']['max']:.1f} deg; smoothed |a0| opening 10 s max {d['opening_10_seconds']['smoothed_acceleration_m_s2']['max']:.2f}, whole record max {d['whole_record']['smoothed_acceleration_m_s2']['max']:.2f} m/s^2 (diagnostic)",flush=True)
    strategy=fv.get("initialization_strategy","prefix_eki")
    if strategy not in ("pose_trend","prefix_eki"):raise ValueError(f"unknown initialization_strategy {strategy!r}: pose_trend or prefix_eki")
    if validate:
        tr=pose_trend(pre);print(f"  pose trend (numpy only): p0 {np.round(tr['position'],4).tolist()} m, v0 {np.round(tr['linear_velocity'],3).tolist()} m/s, w0 {np.round(tr['angular_velocity'],2).tolist()} rad/s, trend residual rms {tr['trend_residual']['position_mm']['rms']:.2f} mm / {tr['trend_residual']['rotation_deg']['rms']:.2f} deg; strategy {strategy}",flush=True)
        try:_,_,rec=admissible_trend_state(cfg,pre,g,bounds);a=rec["admissibility"];print(f"  admissibility: clearance {a['clearance_before_m']*1000:+.2f} mm -> {a['clearance_after_m']*1000:+.2f} mm, lift {a['lift_m']*1000:.2f} mm along the tray normal; state within layout bounds",flush=True)
        except ImportError as error:print(f"  admissibility not checked ({error})",flush=True)
        print("full-video inputs OK (no simulation run)");return inp
    out.mkdir(parents=True,exist_ok=True);(out/"config.yaml").write_text(full_video_snapshot(cfg,name))
    scripts=Path(os.environ.get("VIDEO_SYSID_SCRIPTS",resolve(cfg,cfg["sysid_scripts"])));sys.path.insert(0,str(scripts))
    from optimizers import optimize
    import simple
    mu_init=float(fv["initialization_friction"]);workers,cpus=worker_count(cfg);timeout=float(fv.get("worker_startup_timeout_s",3600));started=time.perf_counter()
    base=dict(strategy=strategy,rows=n0,frames=pre["frames"].tolist(),horizon_s=float(pre["times"][-1]),friction_fixed=mu_init,finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist()))
    if strategy=="prefix_eki":   # previous attempt, reproducible: EKI over the 12 state coordinates on the prefix with friction fixed, one run per seed, lowest PREFIX cost wins
        init=fv["initialization"];cv=dict(state_fit={k:v for k,v in init.items() if k!="seeds"},seeds=init["seeds"]);sf=cv["state_fit"]
        if sf.get(sf.get("optimizer"),{}).get("global_indices"):raise ValueError("initialization must not search friction: global_indices must be empty")
        if sf.get("optimizer")=="eki" and sf["eki"].get("ensemble_size",32)<=12:raise ValueError("initialization EKI ensemble must exceed the 12 state coordinates")
        print(f"initialization [prefix_eki]: {sf.get('optimizer')} over 12 state coordinates on the {n0}-row prefix, friction fixed at {mu_init} (declared assumption), {sf['max_evaluations']} evaluations per seed, seeds {cv['seeds']}; {workers} workers, {cpus} usable CPUs, SIMPLE {simple.__version__}",flush=True)
        with ResidualPool(cfg,[pre],guesses,initial,workers,startup_timeout=timeout) as pool:
            seed,res0,runs=fit_initial_state(cv,pool,initial,bounds,mu_init,optimize);init_pool=dict(startup_seconds=pool.startup_seconds,batches=pool.batches,candidates=pool.candidates)
        x_state=np.asarray(res0.x,float);state=unpack(np.r_[mu_init,x_state],guesses)[1][0]
        for r in runs:print(f"  seed {r['seed']}: prefix cost {r['prefix_cost']:.6g} ({'finite' if r['finite'] else 'REJECTED'}), {r['evaluations']} evaluations, {r['seconds']:.1f} s",flush=True)
        print(f"  chosen seed {seed} by the lowest PREFIX cost only; this 12-vector is frozen for every friction candidate and method",flush=True)
        init_desc=f"EKI state fit on the first {n0} accepted poses with friction fixed at {mu_init}";init_short=f"EKI state fit, friction fixed at {mu_init}"
        initialization=dict(base,method=init_desc,friction_fixed_status="declared assumption for the prefix state fit, not a known truth",optimizer=sf,seeds=runs,chosen_seed=seed,prefix_cost=float(res0.cost),prefix_evaluations=int(sum(r["evaluations"] for r in runs)),
            selection="lowest finite PREFIX cost across seeds; the full record plays no part",pool=init_pool)
    else:   # pose_trend: data-based, no optimization; friction enters only the diagnostic prefix cost below
        print(f"initialization [pose_trend]: linear pose trend over the {n0}-row prefix, admissibility in the collision geometry; {workers} workers, {cpus} usable CPUs, SIMPLE {simple.__version__}",flush=True)
        x_state,state,rec=admissible_trend_state(cfg,pre,g,bounds);r=residual_factory(cfg,[pre],guesses)(np.r_[mu_init,x_state]);rej=bool(np.all(r==REJECTED));pc=0.5*float(r@r)
        a=rec["admissibility"];print(f"  trend v0 {np.round(state['linear_velocity'],3).tolist()} m/s, w0 {np.round(state['angular_velocity'],2).tolist()} rad/s; clearance {a['clearance_before_m']*1000:+.2f} -> {a['clearance_after_m']*1000:+.2f} mm (lift {a['lift_m']*1000:.2f} mm); diagnostic prefix cost at friction {mu_init}: {pc:.6g}{' (REJECTED rollout)' if rej else ''}",flush=True)
        init_desc=f"linear pose trend over the first {n0} accepted poses, lifted to admissibility (no state optimization)";init_short="pose trend, no state fit"
        initialization=dict(base,**rec,friction_fixed_status=f"friction {mu_init} is used ONLY for the diagnostic prefix cost, not for the trend or the lift",seeds=[],chosen_seed=None,prefix_cost=pc,prefix_cost_rejected=rej,prefix_evaluations=0,
            selection="none: no optimization in this strategy",pool=dict(startup_seconds=0.,batches=0,candidates=0))
    state=unpack(np.r_[mu_init,x_state],guesses)[1][0]   # exactly the same parameter reconstruction used by every worker
    t_init=time.perf_counter()-started;initialization.update(state_vector=x_state.tolist(),seconds=t_init,
        initial_state=dict(position_m=state["position"].tolist(),quaternion_xyzw=state["quaternion"].tolist(),linear_velocity_m_s=state["linear_velocity"].tolist(),angular_velocity_rad_s=state["angular_velocity"].tolist()))
    def write_top(status,methods):
        (out/"summary.json").write_text(json.dumps(dict(status=status,estimator=f"conditional whole-video friction fit (frozen initial state: {init_desc}); see <method>/summary.json",initialization_strategy=strategy,methods=methods,initialization=initialization,
            observations=dict(screening=inp["screening"],coverage=inp["coverage"]),review=inp["review"],support_diagnostics=inp["support"],config_snapshot=str(out/"config.yaml"),generated=time.strftime("%Y-%m-%dT%H:%M:%S")),indent=1,default=float))
    write_top("fitting",{})   # checkpoint before the full-record pool starts: the initialization survives a later failure
    fit=fv["fit"];mu0=float(fv["friction"]["initial"]);lo,hi=[float(v) for v in fv["friction"]["bounds"]];inject=lambda mu:np.r_[float(mu),x_state];methods={};w=cfg["observation_weights"]
    with ResidualPool(cfg,[full],guesses,inject(mu0),workers,startup_timeout=timeout) as pool:   # the FULL record: one continuous rollout per candidate; the same state in every candidate
        for method in fit["methods"]:
            opts=dict(fv["methods"][method],optimizer=method,max_evaluations=int(fit["max_evaluations"]),seed=int(fit["seed"]));count=[0];rejected=[];log=[];t0=time.perf_counter();mdir=out/method;mdir.mkdir(parents=True,exist_ok=True)
            (mdir/"config.yaml").write_text(full_video_snapshot(cfg,name))
            print(f"friction fit [{method}]: {opts['max_evaluations']} candidates, seed {opts['seed']}, mu0 {mu0}, bounds [{lo}, {hi}], full record {full['rows']} rows / {full['times'][-1]:.2f} s per rollout",flush=True)
            def batch(cands):
                tb=time.perf_counter();rs=pool.batch([inject(c[0]) for c in cands]);sec=time.perf_counter()-tb;outp=[]
                for c,r in zip(cands,rs):
                    rej=bool(np.all(r==REJECTED));r=np.full_like(r,REJECTED_FULL) if rej and method!="eki" else r;count[0]+=1;cost=0.5*float(r@r);outp.append(r);log.append(dict(mu=float(c[0]),cost=cost,rejected=rej))
                    if rej:rejected.append(float(c[0]))
                    print(f"  [{method} {count[0]:3d}/{opts['max_evaluations']}] mu {float(c[0]):.4f}  cost {cost:.6g}{'  REJECTED (dynamics failure)' if rej else ''}  batch of {len(cands)} in {sec:.1f} s, {time.perf_counter()-t0:.0f} s elapsed",flush=True)
                return outp
            # EKI must retain the exact 1e6 rejection marker: its existing member recycling excludes failed residuals from covariance/tempering updates. Other methods receive the larger penalty.
            result=optimize(lambda th:batch([th])[0],np.array([mu0]),(np.array([lo]),np.array([hi])),opts,evaluate_batch=batch if workers>1 else None);t_fit=time.perf_counter()-t0
            mu=float(result.x[0]);failed=mu in rejected or count[0]==0;status="failed: best candidate rejected (dynamics failure); not a fit" if failed else "done"
            summary=dict(status=status,estimator=f"conditional whole-video friction fit: ONE shared Coulomb friction (floor and walls) over one continuous rollout from a FROZEN initial state ({init_desc}); NOT the joint 13-D friction + initial-state fit",initialization_strategy=strategy,
                friction=mu,friction_bounds=[lo,hi],friction_initial=mu0,cost=float(result.cost),evaluations=int(result.nfev),optimizer=method,message=str(result.message),population_size=getattr(result,"population_size",None),ensemble_trace=getattr(result,"ensemble_trace",None),
                candidates=dict(evaluated=count[0],rejected=len(rejected),rejected_friction_values=rejected,rejection_sentinel=dict(residual=REJECTED,returned_residual=REJECTED if method=="eki" else REJECTED_FULL,eki_failure_handling="existing rejected-member recycling before ensemble update" if method=="eki" else None),log=log),
                initialization=initialization,initial_state_source=f"frozen: {init_desc} (same vector for every candidate); never a ground-truth or staged release state",
                observations=dict(source=dict(box_track=str(resolve(cfg,fv["box_track"])),tray_track=str(resolve(cfg,fv["tray_track"])),staged_metadata_fields_used=["box_dimensions_m","com_assumption","gravity_world"]),screening=inp["screening"],coverage=inp["coverage"],
                    rows=full["rows"],frames=[int(full["frames"][0]),int(full["frames"][-1])],frame_gaps=full["gaps"],duration_s=float(full["times"][-1]),t_start_s=full["t_start"],scoring="all accepted rows, J = 0.5 r'r on the whitened position / SO(3) residuals; review-caution rows INCLUDED"),
                review=inp["review"],support_diagnostics=inp["support"],floor=inp["floor"],gravity_world=full["gravity_world"].tolist(),
                model=dict(box=cfg["box"],mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),dt=cfg["dt"],gravity_m_s2=cfg["gravity_m_s2"],observation_weights=w,initial_state_bounds=cfg["initial_state"],contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support=cfg["support"],collision_geometry=geometry_metadata([full])),
                optimizer_settings=opts,parallel=dict(workers=workers,affinity_cpus=cpus,cpu_count=os.cpu_count(),settings=cfg.get("parallel"),start_method="spawn" if workers>1 else "in-process",worker_pids=pool.worker_pids,pool_startup_seconds=pool.startup_seconds,worker_startup_timeout_s=timeout,blas_threads=os.environ.get("OPENBLAS_NUM_THREADS")),
                timings=dict(initialization_seconds=t_init,friction_fit_seconds=t_fit,report_seconds=None,total_seconds=None),simple_version=simple.__version__,config_snapshot=str(mdir/"config.yaml"),generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
                assumptions=[f"Initial state: {init_desc}, then frozen; the friction fit cannot move it.",
                    f"Support: {pol['summary']} (smoothed). {pol['role']}. The raw track drifts while the tray is at rest (support_diagnostics.raw_baseline); the robot-rigid relation (validated 330-720 only) is never extrapolated.",
                    "Observations are M3T tracks, not ground truth; review-caution rows are scored like every other row and only reported separately.",
                    "Mass assumed, uniform-density COM, assumed whitening weights, one friction for floor and walls, native SIMPLE stepping at dt sampled at the capture times; no resets anywhere.",
                    "Missing source frames carry no observation and are not interpolated; the rollout runs through them."])
            np.savez_compressed(mdir/"fit.npz",theta=np.r_[mu,x_state],friction_history=result.history_x[:,0],history_cost=result.history_cost,initial_state_vector=x_state,initialization_friction=mu_init,
                candidate_mu=np.array([l["mu"] for l in log]),candidate_cost=np.array([l["cost"] for l in log]),candidate_rejected=np.array([l["rejected"] for l in log]))
            if not failed:
                tr=time.perf_counter();times,qs=predict(cfg,full,mu,state);p,R=sample(times,qs,full["times"]);rel=R.inv()*Rotation.from_quat(full["quaternions"]);rv=rel.as_rotvec()
                r=np.c_[(p-full["positions"])/w["position_m"],rv/w["rotation_rad"]];pe=1000*np.linalg.norm(p-full["positions"],axis=1);oe=np.degrees(np.linalg.norm(rv,axis=1))
                met=lambda m:dict(rows=int(m.sum()),frames=[int(full["frames"][m][0]),int(full["frames"][m][-1])],cost=0.5*float(np.sum(r[m]**2)),rmse_position_mm=float(np.sqrt(np.mean(pe[m]**2))),max_position_mm=float(pe[m].max()),rms_orientation_deg=float(np.sqrt(np.mean(oe[m]**2))),max_orientation_deg=float(oe[m].max())) if m.any() else dict(rows=0)
                allm=np.ones(full["rows"],bool);summary["metrics"]=dict(primary_all_rows=met(allm),after_initialization=met(~masks["initialization"]),initialization_rows=met(masks["initialization"]),review_caution_rows=met(masks["review_caution"]),without_review_caution=met(~masks["review_caution"]),
                    before_held=met(masks["before_held"]),held=met(masks["held"]),after_held=met(masks["after_held"]),note="primary = every accepted row; the other entries re-slice the SAME rollout for reporting (known held window and review flags), nothing is refit or reset")
                summary["cost_recomputed_in_parent"]=summary["metrics"]["primary_all_rows"]["cost"]
                if not np.isclose(summary["cost_recomputed_in_parent"],result.cost,rtol=1e-9,atol=1e-6):raise RuntimeError("Winning full-video cost does not reproduce in the reporting rollout")
                summary["timings"]["report_seconds"]=time.perf_counter()-tr
                np.savez_compressed(mdir/"full_video_fit.npz",times_sim=times,q_sim=qs,t_start_s=full["t_start"],times_obs=full["times"],frames=full["frames"],positions_obs=full["positions"],quaternions_obs=full["quaternions"],positions_sim_at_obs=p,quaternions_sim_at_obs=R.as_quat(),
                    position_error_mm=pe,orientation_error_deg=oe,friction=mu,initial_state_vector=x_state,rejected_frames=np.array(s["rejected_frames"],int),**{f"mask_{k}":v for k,v in masks.items()},
                    tray_times=full["tray_t"],tray_poses=full["tray_poses"],tray_input_mode=pol["mode"],
                    readme=f"observations = raw M3T rows (not ground truth) at the capture times with their original frame ids; q_sim = one continuous rollout at dt from the frozen initial state ({init_desc}) with the fitted friction; masks are report-only; tray_times / tray_poses = the SELECTED tray support input ({pol['short']}, absolute capture times, unsmoothed samples)")
                lab=f"{method}_fit";runs_c=np.flatnonzero(np.diff(np.r_[0,masks["review_caution"].astype(int),0]));spans=[(full["times"][a],full["times"][b-1],"#e34948") for a,b in zip(runs_c[::2],runs_c[1::2])]
                plot_forecast(mdir/"full_video_fit.png",dict(pair=f"full_video:{name}",train="frozen prefix state",test=full["name"],support="moving_tray",cases=[dict(label=lab,status="done",friction=mu)]),
                    dict(times_obs=full["times"],prefix_count=n0,positions_obs=full["positions"],case_labels=np.array([lab]),**{f"pred_positions_{lab}":p,f"position_error_mm_{lab}":pe,f"orientation_error_deg_{lab}":oe}),spans=spans,
                    title=f"{name}: whole-video fit [{method}], friction {mu:.3f} | {full['times'][-1]:.1f} s, {full['rows']} poses"+chr(10)+f"Top camera frame; {pol['short']}; initial state estimated once; observations are tracks",
                    xlabel=f"Time from first accepted pose [s]"+chr(10)+f"grey: {n0} initialization poses ({init_short}); red: review-caution frames (scored, reported separately)")
            summary["timings"]["total_seconds"]=time.perf_counter()-started;(mdir/"summary.json").write_text(json.dumps(summary,indent=1,default=float));methods[method]=dict(status=status,friction=mu,cost=float(result.cost),evaluations=int(result.nfev),rejected=len(rejected),folder=str(mdir),metrics=summary.get("metrics",{}).get("primary_all_rows"))
            print(f"  [{status}] {method}: friction {mu:.4f}, cost {result.cost:.6g}, {result.nfev} evaluations, {len(rejected)} rejected, {t_fit:.0f} s"+(f"; all rows RMSE {summary['metrics']['primary_all_rows']['rmse_position_mm']:.1f} mm / {summary['metrics']['primary_all_rows']['rms_orientation_deg']:.1f} deg" if not failed else ""),flush=True)
            write_top("done" if all(m["status"]=="done" for m in methods.values()) else "failed",methods)
    return methods

def transfer(cfg,name,validate=False):
    """Mode `transfer:<name>` (transfers.<name>): the whole-run4 full-video frictions (eki / cem, FIXED, read from the saved training folders) and fixed
    controls forecast on a HELD-OUT run1 record: every structurally valid raw M3T box row in `frames` (the first grasp sequence incl. approach /
    settling; no sliding / review / wall / rest gate), the tray support input through select_tray_input (robot-rigid poses inside the validated
    relation only, raw M3T elsewhere) cropped to the same span, the initial state = pose trend over the first prefix_rows (lifted along the tray
    normal ONLY if it penetrates; no optimization, no downward shift), frozen for every case; rows [prefix_rows:] are scored, never fitted. Training
    fits are reused through their recorded replay guard (cost == cost_recomputed_in_parent) and the model / geometry checks; the 55 s training rollout
    is not repeated and the training folders are never written. transfer_validate = inputs and checks only (no SIMPLE). Observations are tracks, not truth."""
    from support.moving_plane import read_collision_parts
    tc=cfg["transfers"][name];lo,hi=[int(x) for x in tc["frames"]];n=int(tc["prefix_rows"]);out=resolve(cfg,tc["output"]);gpath=str(resolve(cfg,tc["support"]["collision_geometry"]));staged=resolve(cfg,tc["staged_metadata"])
    cfg.update(support=dict(tc["support"],collision_geometry=gpath),fit_profile=f"transfer:{name}");g=read_collision_parts(gpath);want=tc["support"].get("collision_geometry_sha256")
    if want and want!=g["parts_sha256"]:raise ValueError(f"collision geometry {gpath}: parts_sha256 {g['parts_sha256'][:12]} differs from the one frozen in the config ({want[:12]})")
    box=read_m3t(resolve(cfg,tc["box_track"]));tray=read_m3t(resolve(cfg,tc["tray_track"]));fr,t=box["frames"],box["times"]
    if not (np.array_equal(fr,tray["frames"]) and np.allclose(t,tray["times"],atol=1e-6,rtol=0)):raise ValueError("box and tray tracks must list the same hardware captures at the same times")
    with np.load(staged,allow_pickle=True) as d:dims=d["box_dimensions_m"].astype(float);com=str(d["com_assumption"]);g_world=d["gravity_world"].astype(float)
    if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6) or com!=cfg["box"]["com"]:raise ValueError(f"staged box dimensions {dims.tolist()} / COM '{com}' differ from the config")
    q=quats(box["poses"][:,:3,:3]);qok=np.isfinite(q).all(1)&(np.abs(np.linalg.norm(q,axis=1)-1)<1e-6);span=(fr>=lo)&(fr<hi);ok=span&box["valid"]&tray["valid"]&qok;idx=np.flatnonzero(ok)
    if len(idx)<=n:raise ValueError(f"{name}: {len(idx)} structurally valid rows in frames [{lo},{hi}), need more than prefix_rows={n}")
    screening=dict(span_frames=[lo,hi],captures_in_span=int(span.sum()),accepted=int(len(idx)),rejected_frames=fr[span&~ok].tolist(),gates="structural only: finite proper SE(3) for box AND tray, unit quaternion; no sliding / speed / wall / rest / review / held / manual interval gate",
        staged_metadata_fields_used=["box_dimensions_m","com_assumption","gravity_world","tray_world_from_tray_robot (robot_frames only)"])
    tray_t,tray_poses,pol=select_tray_input(tc,tray,staged);keep=(vf:=fr[tray["valid"]])>=lo;keep&=vf<hi   # support preprocessing on the whole raw track, then cropped to the configured test span (same samples as the earlier 96-row test)
    t0=float(t[idx[0]]);full=dict(name=f"{name}_test",index=0,frames=fr[idx],times=t[idx]-t0,t_start=t0,positions=box["poses"][idx,:3,3].copy(),quaternions=q[idx]/np.linalg.norm(q[idx],axis=1,keepdims=True),gaps=int(np.sum(np.diff(fr[idx])>1)),rows=int(len(idx)),role="held_out_recording",diagnostic=True,
        tray_t=tray_t[keep],tray_poses=tray_poses[keep],gravity_world=g_world,tray_source=f"{pol['mode']}_test_span",collision_geometry=gpath,collision_geometry_sha256=g["parts_sha256"],collision_source=g["source"]["mesh"],collision_source_sha256=g["source"]["sha256"],collision_parts=int(g["part_count"]))
    pre,full,floor=prefix_record(cfg,full,n,None);initial,bounds,guesses=layout(cfg,[pre]);gs=guesses[0];fits={}
    for m,folder in tc["training"].items():   # saved whole-video fits: status, friction consistency, recorded replay guard and the same model / geometry; nothing is re-run or rewritten
        f=resolve(cfg,folder);s=json.loads((f/"summary.json").read_text());md=s["model"]
        with np.load(f/"fit.npz") as d:theta0=float(d["theta"][0])
        same=dict(box_dimensions=bool(np.allclose(md["box"]["dimensions_m"],cfg["box"]["dimensions_m"],atol=1e-9)),mass_kg=md["box"]["mass_kg"]==cfg["box"]["mass_kg"],dt=md["dt"]==cfg["dt"],gravity_m_s2=md["gravity_m_s2"]==cfg["gravity_m_s2"],
            observation_weights=md["observation_weights"]==cfg["observation_weights"],geometry_sha256=md["collision_geometry"]["parts_sha256"]==g["parts_sha256"]);bad=[k for k,v in same.items() if not v]
        guard=bool(np.isclose(float(s["cost"]),float(s.get("cost_recomputed_in_parent",np.nan)),rtol=1e-9,atol=1e-6))
        if s.get("status")!="done" or bad or abs(theta0-float(s["friction"]))>1e-12 or not guard:
            raise ValueError(f"{f}: status {s.get('status')!r}, model mismatch {bad}, fit.npz theta[0] {theta0} vs summary friction {s['friction']}, recorded cost {s['cost']} vs replay {s.get('cost_recomputed_in_parent')}; training fit not reused")
        fits[m]=dict(folder=str(f),friction=theta0,cost=float(s["cost"]),cost_recomputed_in_parent=float(s["cost_recomputed_in_parent"]),evaluations=s.get("evaluations"),generated=s.get("generated"),simple_version=s.get("simple_version"),
            training_tray_input=(s.get("support_diagnostics") or {}).get("policy",{}).get("short"),training_gravity_world=s.get("gravity_world"),checks=dict(same,status_done=True,theta0_equals_summary_friction=True,recorded_cost_equals_parent_replay=guard),
            replay_guard="the recorded cost equals the training run's own reporting rollout (cost_recomputed_in_parent); the 55 s training rollout is not repeated here; gravity_world differs by camera frame (run4 vs run1), both are the robot base vertical")
    print(f"transfer:{name}: {full['rows']}/{screening['captures_in_span']} captures in frames [{lo},{hi}) accepted (structural only; rejected {screening['rejected_frames']}), {full['times'][-1]:.2f} s, {full['gaps']} gaps; prefix {n} rows, held out {full['rows']-n}",flush=True)
    print(f"  tray input [{pol['mode']}]: {pol['summary']}; {int(keep.sum())} support samples in the span"+(f"; robot rows {pol['robot']['rows']} (staged held {pol['robot']['staged_held_frames']}, relation residual on these rows median {pol['robot']['relation_residual_vs_m3t_on_these_rows']['median_position_mm']:.1f} mm / {pol['robot']['relation_residual_vs_m3t_on_these_rows']['median_rotation_deg']:.1f} deg)" if pol.get("robot") else ""),flush=True)
    print("  training: "+"; ".join(f"{m} friction {f['friction']:.4f} (cost {f['cost']:.6g} == replay)" for m,f in fits.items())+f"; geometry {g['parts_sha256'][:12]} ({g['part_count']} parts)",flush=True)
    tcs=dict(tc,**{k:str(resolve(cfg,tc[k])) for k in ("output","box_track","tray_track","staged_metadata")},training={m:f["folder"] for m,f in fits.items()},support=dict(cfg["support"],collision_geometry_sha256=g["parts_sha256"]))
    snapshot=yaml.safe_dump(json.loads(json.dumps({k:cfg[k] for k in ("dt","gravity_m_s2","contact_penetration_tolerance_m","friction","initial_state","observation_weights")}|dict(box=dict(cfg["box"],mass_source=str(resolve(cfg,cfg["box"]["mass_source"]))),transfers={name:tcs},source_config=str(cfg["_path"].resolve())),default=float)),sort_keys=False)
    if validate:
        tr=pose_trend(pre);print(f"  pose trend (numpy only): v0 {np.round(tr['linear_velocity'],3).tolist()} m/s, w0 {np.round(tr['angular_velocity'],2).tolist()} rad/s, residual rms {tr['trend_residual']['position_mm']['rms']:.2f} mm / {tr['trend_residual']['rotation_deg']['rms']:.2f} deg",flush=True)
        try:_,_,rec=admissible_trend_state(cfg,pre,gs,bounds);a=rec["admissibility"];print(f"  admissibility: clearance {a['clearance_before_m']*1000:+.2f} -> {a['clearance_after_m']*1000:+.2f} mm (lift {a['lift_m']*1000:.2f} mm)",flush=True)
        except ImportError as error:print(f"  admissibility not checked ({error})",flush=True)
        print("transfer inputs OK (no simulation run)");return None
    import simple
    out.mkdir(parents=True,exist_ok=True);(out/"config.yaml").write_text(snapshot)
    x,st,rec=admissible_trend_state(cfg,pre,gs,bounds);state=unpack(np.r_[cfg["friction"]["initial"],x],guesses)[1][0];a=rec["admissibility"]   # the same reconstruction as every fit; friction coordinate irrelevant here
    print(f"  initial state [pose_trend]: v0 {np.round(state['linear_velocity'],3).tolist()} m/s, w0 {np.round(state['angular_velocity'],2).tolist()} rad/s; clearance {a['clearance_before_m']*1000:+.2f} -> {a['clearance_after_m']*1000:+.2f} mm (lift {a['lift_m']*1000:.2f} mm); frozen for every case",flush=True)
    cases=[(f"train_{m}",f["friction"],f["folder"]) for m,f in fits.items()]+[(f"control_{c:.2f}",float(c),None) for c in tc["control_frictions"]];results=[];started=time.perf_counter()
    arrays=dict(frames=full["frames"],times_obs=full["times"],t_start_s=full["t_start"],prefix_count=n,positions_obs=full["positions"],quaternions_obs=full["quaternions"],case_labels=np.array([c[0] for c in cases]),case_frictions=np.array([c[1] for c in cases]),
        initial_state_vector=x,tray_times=full["tray_t"],tray_poses=full["tray_poses"],tray_input_mode=pol["mode"],gravity_world=g_world)
    for label,mu,src in cases:
        case=dict(label=label,friction=mu,training_folder=src);case_started=time.perf_counter()
        try:
            fc=forecast(cfg,full,n,mu,state);arrays.update({f"pred_positions_{label}":fc["positions"],f"pred_quaternions_{label}":fc["quaternions"],f"position_error_mm_{label}":fc["position_error_mm"],f"orientation_error_deg_{label}":fc["orientation_error_deg"]})
            case.update(status="done",prefix_cost=fc["prefix_cost_from_full_rollout"],heldout={k:v for k,v in fc["heldout"].items() if not k.startswith("per_row")});h=case["heldout"]
            print(f"  [done] {label}: friction {mu:.3f}; held-out {h['rows']} rows: RMSE {h['rmse_position_mm']:.1f} mm (max {h['max_position_mm']:.1f}), RMS {h['rms_orientation_deg']:.1f} deg (max {h['max_orientation_deg']:.1f}), cost {h['cost']:.5g}",flush=True)
        except Exception as error:case.update(status="failed",error=repr(error)[:400]);print(f"  [failed] {label}: friction {mu:.3f}: {repr(error)[:200]}",flush=True)
        case["seconds"]=time.perf_counter()-case_started;results.append(case)
    status="done" if all(c["status"]=="done" for c in results) else "diagnostic_with_failures"
    summary=dict(status=status,estimator="held-out transfer: run4 whole-video frictions FIXED (training summaries) and fixed controls, one forecast each of the run1 record from ONE prefix-derived state; no friction fit, no initial-state optimization",
        test=dict(record="run1 first grasp sequence incl. approach / settling (the robot grasp begins ~377; the rigid relation is validated 380-450 only)",box_track=str(resolve(cfg,tc["box_track"])),tray_track=str(resolve(cfg,tc["tray_track"])),staged_metadata=str(staged),
            frames=[int(full["frames"][0]),int(full["frames"][-1])],rows=full["rows"],prefix_rows=n,heldout_rows=full["rows"]-n,duration_s=float(full["times"][-1]),t_start_s=t0,frame_gaps=full["gaps"],screening=screening,
            selection="every structurally valid row of the configured span (not a selected sliding interval, not a shorter friction window); rows after the prefix are HELD OUT: never fitted, never used for the state"),
        initialization=dict(strategy="pose_trend",rows=n,frames=pre["frames"].tolist(),horizon_s=float(pre["times"][-1]),**rec,initial_state=dict(position_m=state["position"].tolist(),quaternion_xyzw=state["quaternion"].tolist(),linear_velocity_m_s=state["linear_velocity"].tolist(),angular_velocity_rad_s=state["angular_velocity"].tolist()),
            same_initial_state_for_all_cases=True,policy="minimal lift along the tray normal ONLY on penetration; no arbitrary downward shift, no floor offset, no optimization"),
        support=dict(policy=pol,samples_in_span=int(keep.sum()),sample_frames=[int(vf[keep][0]),int(vf[keep][-1])],smoothing=cfg["support"].get("smoothing"),floor=floor,
            role="measured support INPUT (robot-rigid inside the validated relation, raw M3T before / after, ramps inside); conditional, not a free prediction; support errors are input errors, not corrected"),
        training=fits,model=dict(box=cfg["box"],mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),dt=cfg["dt"],gravity_m_s2=cfg["gravity_m_s2"],observation_weights=cfg["observation_weights"],initial_state_bounds=cfg["initial_state"],
            contact_penetration_tolerance_m=cfg["contact_penetration_tolerance_m"],support=cfg["support"],collision_geometry=geometry_metadata([full])),gravity_world=g_world.tolist(),cases=results,
        limitations=["One held-out recording (run1 first grasp sequence incl. approach / settling), not friction ground truth; observations are M3T tracks.",
            "The robot-rigid tray input is used only inside the validated relation frames with raw M3T before / after and ramps inside; remaining support errors are input errors, not corrected.",
            "Fixed prefix-derived state (pose trend, minimal up-lift only on penetration), no state optimization; pose, geometry and gravity-direction errors remain.",
            "Training gravity_world (run4 camera frame) and test gravity_world (run1 camera frame) differ by construction: each is the robot base vertical in its own camera frame."],
        seconds=time.perf_counter()-started,simple_version=simple.__version__,config_snapshot=str(out/"config.yaml"),rerun=f"python scripts/video_sysid.py transfer:{name} {out/'config.yaml'}",generated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"forecast.npz",**arrays)
    plot_forecast(out/"forecast.png",dict(pair=f"transfer:{name}",train="run4 whole video (hybrid tray input)",test=full["name"],support="moving_tray",cases=results),arrays,
        title=f"Run4 friction transferred to run1: {full['rows']} poses, no parameter fitting"+chr(10)+f"{pol['mode']} tray input; same state from the first {n} poses; observations are M3T tracks",
        xlabel=f"Time from first test pose [s]"+chr(10)+f"grey: {n} initialization poses (pose trend, no state fit); every later pose is held out")
    print(f"[{status}] -> {out}");return results

def tray_geometry(cfg,name):
    """Mode `tray_geometry:<name>`: CoACD convex decomposition of the staged tray asset mesh (support_models.<name>.tray_clip, same file FloorGeometry
    reads in `tray`) into support_models.<name>.geometry.output. Prep only: nothing here is invoked by a fit; the fit profiles reference the JSON."""
    from support.moving_plane import decompose_tray_mesh
    sm=cfg["support_models"][name];gc=sm["geometry"];root=resolve(cfg,cfg["integration_candidates"]["benchmark_root"])
    pb=yaml.safe_load(resolve(cfg,cfg["integration_candidates"]["pose_benchmark_config"]).read_text());obj=next(c for c in pb["clips"] if c["name"]==sm["tray_clip"])["object"]
    mesh=resolve(cfg,gc["mesh"]) if gc.get("mesh") else root/sm["tray_clip"]/"mesh"/f"{obj}.obj";out=resolve(cfg,gc["output"])
    d=decompose_tray_mesh(mesh,out,dict(gc["coacd"]));return d,out

def apply_profile(cfg,name):
    """support_models.<name>.fit: keys merged over the top level (observations, output, throws, support, ...); paths stay relative to the config file."""
    prof=(cfg.get("support_models") or {}).get(name)
    if not prof or "fit" not in prof:raise SystemExit(f"no fit profile support_models.{name}.fit in the config")
    cfg.update(prof["fit"]);cfg["fit_profile"]=name;return cfg

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "fit";cfg=load_config(sys.argv[2] if len(sys.argv)>2 else None);mode,_,arg=mode.partition(":")
    if mode=="tray":
        s=stage_tray(cfg,arg or "run4_tray");print(json.dumps({k:s[k] for k in ("tray_source","rows","eligible_rows","sliding_rows","intervals")},default=float,indent=1));return
    if mode=="tray_geometry":
        d,out=tray_geometry(cfg,arg or "run4_tray");c=d["coacd"]
        print(f"{d['part_count']} convex parts ({sum(s['vertices'] for s in d['part_stats'])} vertices) in {c['seconds']:.1f} s, coacd {c['version']}, OMP {c['omp_num_threads']}, settings {json.dumps(c['settings'])}")
        print(f"part volume {d['total_part_volume_m3']*1e6:.1f} cm^3 vs source {d['source_volume_m3']*1e6:.1f} cm^3; individual part dimensions are stored in the JSON")
        print(f"-> {out} (parts_sha256 {d['parts_sha256'][:12]}, source {d['source']['sha256'][:12]})");return
    if mode=="cross_validate" and arg:   # named override group: its keys (cases, pairs, output, ...) replace the corresponding cross_validation keys, everything else is inherited
        if arg not in (cfg.get("cross_validations") or {}):raise SystemExit(f"unknown cross-validation group {arg}; configured: {list(cfg.get('cross_validations') or {})}")
        cfg["cross_validation"]=dict(cfg["cross_validation"],**cfg["cross_validations"][arg],group=arg)
    if mode in ("fit","validate") and arg:apply_profile(cfg,arg)
    if mode in ("full_video","full_video_validate"):   # whole-video conditional friction fit (frozen prefix state); full_video_validate = inputs and diagnostics only, no simulation
        if arg not in (cfg.get("full_video") or {}):raise SystemExit(f"unknown full_video case {arg}; configured: {list(cfg.get('full_video') or {})}")
        r=full_video(cfg,arg,validate=mode=="full_video_validate")
        if mode=="full_video":print(json.dumps({m:{k:v for k,v in r[m].items() if k!="metrics"} for m in r},default=float),"->",resolve(cfg,cfg["full_video"][arg]["output"]))
        return
    if mode in ("transfer","transfer_validate"):   # held-out transfer of saved whole-video frictions (fixed) to another record; transfer_validate = inputs and training checks only, no simulation
        if arg not in (cfg.get("transfers") or {}):raise SystemExit(f"unknown transfer {arg}; configured: {list(cfg.get('transfers') or {})}")
        transfer(cfg,arg,validate=mode=="transfer_validate");return
    if mode=="compare" and arg:
        if arg not in (cfg.get("comparisons") or {}):raise SystemExit(f"unknown comparison group {arg}; configured: {list(cfg.get('comparisons') or {})}")
        cfg["comparison"]=cfg["comparisons"][arg]
        if cfg["comparison"].get("fit_profile"):apply_profile(cfg,cfg["comparison"]["fit_profile"])
    if mode=="mass":
        s=estimate_mass(cfg);st=s["selected"]
        print(f"quality {s['quality']}; suggested_mass_kg {s['suggested_mass_kg']}; pairs {st.get('pairs',0)}, distinct refs {st.get('distinct_reference_frames')}, "
              f"dFz median {st.get('dFz_N',{}).get('median')} N; signed mass {json.dumps(s['signed_mass_kg'],default=float)}")
        for r in s["reasons"]:print(" -",r)
        return
    if mode=="prepare":
        m=prepare(cfg)
        for k,c in m["candidates"].items():print(f"{k}: {c['status']}; rows {c.get('rows','-')}, valid {c.get('valid_rows','-')}, frame {c.get('coordinate_frame','-')}")
        print("manifest:",resolve(cfg,cfg["integration_candidates"]["output"])/"manifest.json");return
    if mode=="compare":
        rows=compare(cfg);print(f"{sum(r['status']!='failed' for r in rows)}/{len(rows)} fits available -> {resolve(cfg,cfg['comparison']['output'])}/comparison.{{json,csv,png}}");return
    if mode=="cross_validate":
        ds=cross_validate(cfg);print(f"{sum(d['status']=='done' for d in ds)}/{len(ds)} directions complete -> {resolve(cfg,cfg['cross_validation']['output'])}/summary.{{json,csv}} + comparison.png");return
    throws=load_throws(cfg)
    print(f"box mass {cfg['box']['mass_kg']} kg: {cfg['box'].get('mass_status','assumed')} (source: {cfg['box'].get('mass_source','none')})")
    initial,(lower,upper),guesses=layout(cfg,throws)
    for th,g in zip(throws,guesses):
        try:clear=f"{'signed distance to the tray parts' if support_kind(cfg)=='moving_tray' else 'lowest vertex z'} {initial_clearance(cfg,th,g):+.4f} m"
        except ImportError as error:clear=f"clearance not computed ({error})"   # validate on a host without coal: the moving_tray clearance is a coal query
        print(f"{th['name']}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, "
              f"v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, {clear}"+(f", {th['collision_parts']} tray parts" if "collision_parts" in th else ""))
    lay=tray_correction_layout(cfg);print(f"parameters: {len(initial)} (1 friction + 12 x {len(throws)} initial-state coordinates"+(f" + {lay['size']} shared tray correction: {lay['names']}" if lay else "")+f"); bounds finite: {np.all(np.isfinite(lower))and np.all(upper>lower)}")
    if mode=="validate":print("validation OK (no simulation run)");return
    if mode!="fit":raise SystemExit("usage: scripts/video_sysid.py [validate|fit[:profile]|mass|prepare|compare[:group]|tray[:name]|tray_geometry[:name]|cross_validate[:group]|full_video[_validate]:<name>|transfer[_validate]:<name>] [config.yaml]")
    result,guesses,seconds,version=fit(cfg,throws);summary=report(cfg,throws,result,guesses,seconds,version)
    print(json.dumps({k:summary[k] for k in ("friction","cost","evaluations","message","seconds")}|{k:summary["parallel"][k] for k in ("workers","pool_startup_seconds","optimizer_seconds")},default=float))
    for th in summary["throws"]:print(th["name"],f"rms pos {th['rms_position_m']*1000:.1f} mm, rms rot {th['rms_rotation_deg']:.1f} deg")

if __name__=="__main__":main()
