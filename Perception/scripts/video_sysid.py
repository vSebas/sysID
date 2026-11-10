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

Residual evaluation: `parallel.workers` (auto = usable CPUs - reserve_cpus, at least 1; or an integer) spawned workers each build the residual once
and evaluate ordered candidate batches through optimizers.optimize(evaluate_batch=...); workers: 1 keeps the native in-process path. The SIMPLE
stepping itself is unchanged; thread counts of the numerical libraries are pinned to 1 before numpy is imported (parent and workers).

Observations are the accepted rows of the table_releases output (valid_pose & post_release_candidate inside the reviewed
interval). Rejected rows are masked, never interpolated; the simulator runs at a fixed step and is sampled at the actual
capture times. The fitted quantities are one Coulomb friction coefficient shared by the configured throws and, per throw,
a 12-coordinate initial state (pose perturbation and world linear/angular velocity). Results are exploratory and
conditional on the recorded stereo scale, the uniform-density COM and the assumed residual weights.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_key]="1"   # before numpy: one thread per process, overriding any inherited count (spawned workers re-import this module)
import json,sys,time
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parents[1]   # Perception/ (this file lives in Perception/scripts/); default config is HERE/configs/video_sysid.yaml
REJECTED=1e6   # EKI treats an all-1e6 residual vector as a rejected candidate (see optimizer_extensions.search)

def load_config(path=None):
    path=Path(path) if path else HERE/"configs/video_sysid.yaml";cfg=yaml.safe_load(path.read_text());cfg["_dir"]=path.parent;cfg["_path"]=path;return cfg

def resolve(cfg,p):
    p=Path(p);return p if p.is_absolute() else (cfg["_dir"]/p).resolve()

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
    c=np.polyfit(thw,rr,1);te=np.polyval(c,thw);jit=rr-te;sl=Slerp(te,Rotation.from_matrix(E[:,:3,:3]));tq=np.clip(times,te[0],te[-1])
    T=np.tile(np.eye(4),(len(times),1,1));T[:,:3,:3]=sl(tq).as_matrix();T[:,:3,3]=np.column_stack([np.interp(tq,te,E[:,i,3]) for i in range(3)])
    return T,dict(clock_fit_slope=float(c[0]),read_time_jitter_s=dict(std=float(jit.std()),max_abs=float(abs(jit).max())),robot_samples=int(len(thw)),grasp_transitions=(np.where(np.diff(grasp)!=0)[0]+1).tolist(),gripper_width_m=dict(open=float(width.max()),closed=float(width.min())))

def stage_tray(cfg,name):
    """Stage the moving-tray observations of one run: tray 6-D track (image-based M3T of the asset mesh) and, if validated, the robot EE trajectory through
    a fitted camera-from-base correction and a rigid hand-from-tray relation (world_from_tray = cam_from_base @ base_from_ee @ ee_from_tray, held window
    only); box poses relative to the tray; eligibility masks (tray held, box structurally valid and review-clean, whole-box projection on the wall-free
    inner floor, resting); sliding detection; short candidate intervals ('informative' = contains rows above the sliding speed threshold: a relative-motion
    flag, not proof of identifiability); gravity in the camera frame.
    Writes <output>/observations.npz (fit input, staged schema), summary.json, tray_fit.png, validation_overlays.jpg and one analysis video."""
    import cv2
    from support.moving_plane import TrayKinematics,fit_rigid_relation,relation_residuals,FloorGeometry,box_corners,inv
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
    from support.calibration import load_cameras
    X0=inv(load_cameras(resolve(cfg,cfg["integration_candidates"]["dataset_root"])/sm["run"])[0]["top"]["T_base_camera"])   # recorded extrinsics: starting point only, never trusted silently
    rf=sm["relation_fit"];lo,hi=rf["frames"];cand=np.flatnonzero((fr>=lo)&(fr<hi)&tray["valid"]);held_out=cand[::int(rf.get("holdout_stride",2))];fit_idx=np.setdiff1d(cand,held_out)
    X,Y,_,_=fit_rigid_relation(tray["poses"][fit_idx],Tee[fit_idx],X0,weights=tuple(rf.get("weights",(0.005,0.02))))
    dpos,drot=relation_residuals(tray["poses"],Tee,X,Y);dpos=np.where(tray["valid"],dpos,np.nan);drot=np.where(tray["valid"],drot,np.nan)
    stat=lambda idx:dict(frames=int(len(idx)),position_mm=dict(median=float(1000*np.nanmedian(dpos[idx])),p90=float(1000*np.nanpercentile(dpos[idx],90)),max=float(1000*np.nanmax(dpos[idx]))),
        rotation_deg=dict(median=float(np.degrees(np.nanmedian(drot[idx]))),p90=float(np.degrees(np.nanpercentile(drot[idx],90))),max=float(np.degrees(np.nanmax(drot[idx])))))
    dX=inv(X0)@X;relation=dict(fit_frames=stat(fit_idx),held_out_frames=stat(held_out),extrinsic_correction_vs_recorded=dict(translation_mm=float(1000*np.linalg.norm(dX[:3,3])),rotation_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(dX[:3,:3]).as_rotvec())))),
        ee_from_tray=dict(translation_m=Y[:3,3].tolist(),rotation_deg_xyz=np.degrees(Rotation.from_matrix(Y[:3,:3]).as_euler("xyz")).tolist()),cam_from_base=X.tolist(),recorded_cam_from_base=X0.tolist(),robot=robot,
        per_30_frames=[dict(start=int(a),position_mm_median=float(1000*np.nanmedian(dpos[(fr>=a)&(fr<a+30)])) if np.isfinite(dpos[(fr>=a)&(fr<a+30)]).any() else None,rotation_deg_median=float(np.degrees(np.nanmedian(drot[(fr>=a)&(fr<a+30)]))) if np.isfinite(drot[(fr>=a)&(fr<a+30)]).any() else None) for a in range(int(fr[0]),int(fr[-1])+1,30)],
        meaning="residual between the image-based tray track and the robot EE mapped through the fitted transforms; held-out frames were not used in the fit; the relation is rigid only while the tray is held and settled in the grasp")
    held=rows_in(fr,[sm["held_window"]]);T_robot=np.einsum("ij,njk->nik",X,Tee)@Y;T_robot[~held]=np.nan   # the rigid relation holds only inside the held window: never extrapolated to free / released frames
    src=sm.get("tray_source","robot_rigid");T_tray=(T_robot if src=="robot_rigid" else np.where(tray["valid"][:,None,None],tray["poses"],np.nan)).copy();T_tray[~held]=np.nan;tray_valid=held&np.isfinite(T_tray).all((1,2))
    # ---- gravity direction in the camera frame: robot base z (fitted extrinsic), run11 table normal and the M3T tray rest pose at its seed frame, all reported
    g=float(cfg["gravity_m_s2"]);g_robot=-X[:3,:3]@[0,0,1.];cal=np.load(resolve(cfg,cfg["integration_candidates"]["box_table"]["calibration"]));g_table=-cal["table_basis_top_camera"][:,2]
    first=int(np.flatnonzero(tray["valid"])[0]);g_rest=-tray["poses"][first,:3,2]   # actual M3T rest pose (two-view silhouette seed at the rest frame); the robot relation is never used outside the held window
    pre=np.flatnonzero(tray["valid"]&(fr<int(sm["held_window"][0])));drift=np.degrees(np.arccos(np.clip(tray["poses"][pre,:3,2]@tray["poses"][first,:3,2],-1,1)))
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
            rs=savgol_filter(r[run],sgw,sgo,axis=0);speed[run]=np.linalg.norm(np.gradient(rs,t[run],axis=0),axis=1)
    sliding=np.isfinite(speed)&(speed>float(sm["sliding_speed_m_s"]))
    eligible=ok&tray_valid&held&wall_free&resting&review_ok
    reason=np.array(["eligible" if e else ("no box pose" if not bv[k] else "tray not held" if not held[k] else "box review caution" if not review_ok[k] else "box projection off the free floor (wall/lip/outside)" if not wall_free[k] else "not resting on the floor" if not resting[k] else "tray pose unavailable") for k,e in enumerate(eligible)],dtype=object)
    # ---- intervals: contiguous eligible runs, chunked to max_interval_s, kept if long enough; informative = contains sliding
    ivl=np.full(n,-1);intervals=[];mx=float(sm["max_interval_s"]);mn=int(sm["min_interval_rows"])
    for run in np.split(np.flatnonzero(eligible),np.where(np.diff(np.flatnonzero(eligible))>1)[0]+1):
        if not len(run):continue
        start=0
        while start<len(run):
            end=start;
            while end<len(run) and t[run[end]]-t[run[start]]<=mx:end+=1
            chunk=run[start:end];start=end
            if len(chunk)<mn:continue
            k=len(intervals);ivl[chunk]=k;sl=sliding[chunk];fz=float(np.nanmedian(floor_z[chunk]))
            intervals.append(dict(index=k,frames=[int(fr[chunk[0]]),int(fr[chunk[-1]])+1],rows=int(len(chunk)),duration_s=float(t[chunk[-1]]-t[chunk[0]]),sliding_rows=int(sl.sum()),informative=bool(sl.any()),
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
        gravity_world=gravity_world,cam_from_base=X,ee_from_tray=Y,relation_residual_position_m=dpos,relation_residual_rotation_rad=drot,settings=json.dumps(settings,default=float),
        coordinate_frame="world = top camera of run4; tray_world_from_tray = world_from_(dustpan asset frame), NaN outside the held window (robot source = cam_from_base @ base_from_ee @ ee_from_tray); the fit shifts each interval's tray frame by interval_plane_offset_m so that z = 0 is the inner floor under the box",
        review="tray track and relation checked by the agent on sampled overlays (2026-11-10), not root-reviewed; eligibility is geometric/structural, never accuracy")
    summary=dict(status="staged moving-tray observations; no fit run",run=sm["run"],tray_source=src,rows=int(n),box_valid_rows=int(bv.sum()),tray_valid_rows=int(tray_valid.sum()),held_rows=int(held.sum()),eligible_rows=int(eligible.sum()),
        sliding_rows=int(sliding.sum()),fit_eligible_rows=int(fit_eligible.sum()),ineligible_reasons={str(k):int(v) for k,v in zip(*np.unique(reason[~eligible].astype(str),return_counts=True))},
        intervals=intervals,relation=relation,gravity=gravity,tray_smoothing=smooth,floor=dict(median_floor_z_m=floor.median_floor_z,floor_max_m=floor.floor_max,wall_margin_m=floor.margin,cell_m=floor.cell),
        box_review_intervals=bclip["tracking_review"]["intervals"],settings=settings,
        limitations=["The inner floor is sloped (about 1 to 4 mm back to front) and modelled as one plane per interval at the median floor height under the box; wall, lip and outside-footprint rows are excluded, not modelled.",
                     "Sticking rows only bound friction from below; interval.informative only flags rows above the sliding speed threshold (a single exceedance can be noise): a candidate for relative motion, not proof of identifiability.",
                     "Wall test: the convex hull of all 8 box corners projected on the tray floor map must lie on floor cells eroded by the wall margin (conservative for tilted boxes); the margin is not relaxed to gain rows.",
                     "Tray and box tracks are image fits conditional on the recorded stereo baseline; the robot-based tray trajectory is conditional on the fitted extrinsic correction and the rigid grasp.",
                     "Box poses on the moving tray are the full-video M3T track (candidate_tracking_with_tilt_caution); rows in the caution interval are excluded."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float))
    plot_tray(out/"tray_fit.png",fr,t,T_tray,tray["poses"],tray["valid"],T_robot,held,r,speed,eligible,sliding,ivl,sgw,sgo,src)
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
        line=f"box: {reason[k]}"+(f" | interval {ivl[k]} ({'informative: sliding' if intervals[ivl[k]]['informative'] else 'stick only: friction lower bound'})" if ivl[k]>=0 else "")+f" | relative speed {spd}"+(" SLIDING" if sliding[k] else "")
        cv2.putText(canvas,line,(6,500),0,.5,(0,255,0) if fit_eligible[k] else (255,200,0) if eligible[k] else (0,0,255),1)
        cv2.putText(canvas,f"tray: amber = M3T image track (context), green = {src} prescribed plane (held window only)"+(f" (residual {1000*dpos[k]:.1f} mm / {np.degrees(drot[k]):.1f} deg)" if np.isfinite(dpos[k]) else "")+" | box: green = fit-eligible, blue = eligible (stick), red = excluded",(6,522),0,.42,(0,255,255),1)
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

def plot_tray(path,fr,t,T_sel,T_m3t,m3t_valid,T_robot,held,r,speed,eligible,sliding,ivl,window,order,src):
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:return
    from support.moving_plane import TrayKinematics
    tt=t-t[0];fig,ax=plt.subplots(4,1,figsize=(13,12),sharex=True);idx=np.flatnonzero(held&np.isfinite(T_sel).all((1,2)));kin=TrayKinematics(t[idx],T_sel[idx],window,order);dense=np.linspace(t[idx[0]],t[idx[-1]],2000);kd=kin.at(dense)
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
    ax3=ax[3].twinx();ax3.plot(tt,speed,"k-",lw=.7,label="relative speed [m/s]");ax3.set_ylabel("relative speed [m/s]");ax[3].set_ylabel("box position in the tray frame [m]");ax[3].legend(fontsize=7,loc="upper left");ax3.legend(fontsize=7,loc="upper right")
    for a_ in ax:
        for k in np.unique(ivl[ivl>=0]):m=ivl==k;a_.axvspan(tt[m].min(),tt[m].max(),color="green" if sliding[m].any() else "orange",alpha=.12)
        a_.grid(alpha=.2)
    ax[3].set_xlabel("time since first capture [s]; green spans = informative intervals (sliding), orange = eligible stick-only")
    fig.suptitle(f"run4 tray: raw samples vs smoothed spline ({src}, time-aware local polynomial {window}/{order} on a uniform grid, splines on the grid); nothing here is ground truth",fontsize=10);fig.tight_layout();fig.savefig(path,dpi=110);plt.close(fig)

# ----------------------------------------------------------------------------- observations
def load_throws(cfg):
    """One record per configured throw: actual times from the first valid post-release pose, table-frame COM positions, xyzw orientations."""
    with np.load(resolve(cfg,cfg["observations"]),allow_pickle=True) as d:
        dims=d["box_dimensions_m"];com=str(d["com_assumption"])
        if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6):raise ValueError(f"box dimensions differ: NPZ {dims.tolist()} vs config {cfg['box']['dimensions_m']}")
        if com!=cfg["box"]["com"]:raise ValueError(f"COM convention differs: NPZ '{com}' vs config '{cfg['box']['com']}'")
        out=[];moving=(cfg.get("support") or {}).get("kind")=="moving_plane"
        if moving and str(d["support_kind"])!="moving_plane":raise ValueError("config support.kind is moving_plane but the NPZ is not a staged moving-plane file")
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
            if moving:   # tray samples around the interval (asset frame shifted to the interval's plane offset: z = 0 on the inner floor) + gravity in the world (camera) frame
                pad=float((cfg["support"].get("tray_sample_pad_s",0.6)));ta=d["capture_times_seconds"];m=d["tray_valid"].astype(bool)&(ta>=t[0]-pad)&(ta<=t[-1]+pad)
                k=int(np.flatnonzero(d["interval_index"]==spec["index"])[0]);off=np.eye(4);off[2,3]=float(d["interval_plane_offset_m"][k])
                rec.update(tray_t=ta[m],tray_poses=d["tray_world_from_tray"][m]@off,gravity_world=d["gravity_world"].astype(float),plane_offset_m=float(d["interval_plane_offset_m"][k]),tray_source=str(d["tray_source"]))
            out.append(rec)
    return out

def initial_guess(throw):
    """Observed first pose, world velocities by finite differences of the first two accepted rows. Starting point only."""
    t,p,q=throw["times"],throw["positions"],throw["quaternions"];dt=t[1]-t[0]
    v=(p[1]-p[0])/dt;R0,R1=Rotation.from_quat(q[0]),Rotation.from_quat(q[1]);w=(R1*R0.inv()).as_rotvec()/dt
    return dict(position=p[0].copy(),quaternion=q[0].copy(),linear_velocity=v,angular_velocity=w)

def layout(cfg,throws):
    """theta = [friction, (dpos3, drot3, v3, w3) per throw]; returns initial vector and (lower, upper) bounds."""
    s=cfg["initial_state"];initial=[cfg["friction"]["initial"]];lower=[cfg["friction"]["bounds"][0]];upper=[cfg["friction"]["bounds"][1]];guesses=[]
    for th in throws:
        g=initial_guess(th);guesses.append(g)
        centre=np.r_[np.zeros(3),np.zeros(3),g["linear_velocity"],g["angular_velocity"]]
        half=np.r_[np.full(3,s["position_m"]),np.full(3,s["rotation_rad"]),np.full(3,s["linear_velocity_m_s"]),np.full(3,s["angular_velocity_rad_s"])]
        initial+=centre.tolist();lower+=(centre-half).tolist();upper+=(centre+half).tolist()
    return np.array(initial),(np.array(lower),np.array(upper)),guesses

def unpack(theta,guesses):
    friction=float(theta[0]);states=[]
    for k,g in enumerate(guesses):
        x=theta[1+12*k:13+12*k];R=Rotation.from_rotvec(x[3:6])*Rotation.from_quat(g["quaternion"])
        states.append(dict(position=g["position"]+x[:3],quaternion=R.as_quat(),linear_velocity=x[6:9],angular_velocity=x[9:12]))
    return friction,states

# ----------------------------------------------------------------------------- SIMPLE scene (imports deferred so validation runs without it)
def make_box_simulator(dims,mass,friction,gravity):
    import coal,pinocchio as pin,simple
    lx,ly,lz=[float(v) for v in dims];model=pin.Model();model.gravity.linear[:]=[0.,0.,-float(gravity)]
    joint=model.addJoint(0,pin.JointModelFreeFlyer(),pin.SE3.Identity(),"box_joint")
    model.appendBodyToJoint(joint,pin.Inertia.FromBox(float(mass),lx,ly,lz),pin.SE3.Identity())   # uniform density: COM at the geometric centre
    geometry=pin.GeometryModel()
    box_id=geometry.addGeometryObject(pin.GeometryObject("box",joint,pin.SE3.Identity(),coal.Box(lx,ly,lz)))
    floor_id=geometry.addGeometryObject(pin.GeometryObject("table",0,pin.SE3.Identity(),coal.Halfspace(0.,0.,1.,0.)))
    geometry.addCollisionPair(pin.CollisionPair(box_id,floor_id))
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
    mapped back to the world (camera) frame at the step times. The tray kinematics table is built once per throw and process."""
    if (cfg.get("support") or {}).get("kind")!="moving_plane":return rollout(cfg,friction,state,throw["times"][-1])
    from support.moving_plane import TrayKinematics,world_to_tray_state,rollout_relative,box_inertia,tray_to_world
    dt=float(cfg["dt"]);steps=int(np.ceil(throw["times"][-1]/dt))+1
    if "_tab" not in throw:
        kin=TrayKinematics(throw["tray_t"],throw["tray_poses"],**(cfg["support"].get("smoothing") or {}));throw["_tab"]=kin.at(throw["t_start"]+np.arange(steps+1)*dt)
    tab=throw["_tab"];k0={k:tab[k][0] for k in ("R","p","v0","omega")};Rb=Rotation.from_quat(state["quaternion"]).as_matrix()
    r,Q,u,w=world_to_tray_state(state["position"],Rb,state["linear_velocity"],state["angular_velocity"],k0)
    model,sim=make_box_simulator(cfg["box"]["dimensions_m"],cfg["box"]["mass_kg"],friction,0.)   # gravity enters through the wrench, rotated into the tray frame
    def step(q,v,tau,h):sim.step(q,v,tau,h);return sim.qnew.copy(),sim.vnew.copy()
    m=cfg["box"]["mass_kg"];qs,_=rollout_relative(step,np.r_[r,Rotation.from_matrix(Q).as_quat()],np.r_[u,w],tab,m,box_inertia(m,cfg["box"]["dimensions_m"]),throw["gravity_world"],dt,steps)
    p,R=tray_to_world(qs[:,:3],Rotation.from_quat(qs[:,3:7]).as_matrix(),tab);return np.arange(steps+1)*dt,np.c_[p,Rotation.from_matrix(R).as_quat()]

def initial_clearance(cfg,throw,state):
    """Lowest box vertex above the support plane at the initial state (table frame, or the tray/plane frame for a moving plane)."""
    if (cfg.get("support") or {}).get("kind")!="moving_plane":return lowest_vertex_z(state["position"],state["quaternion"],cfg["box"]["dimensions_m"])
    from support.moving_plane import TrayKinematics,world_to_tray_state
    if "_kin0" not in throw:throw["_kin0"]={k:v[0] for k,v in TrayKinematics(throw["tray_t"],throw["tray_poses"],**(cfg["support"].get("smoothing") or {})).at(throw["t_start"]).items()}
    r,Q,_,_=world_to_tray_state(state["position"],Rotation.from_quat(state["quaternion"]).as_matrix(),state["linear_velocity"],state["angular_velocity"],throw["_kin0"])
    return lowest_vertex_z(r,Rotation.from_matrix(Q).as_quat(),cfg["box"]["dimensions_m"])

def sample(times,qs,t_obs):
    """Simulator samples at the actual capture times: linear position interpolation and quaternion slerp."""
    p=np.column_stack([np.interp(t_obs,times,qs[:,i]) for i in range(3)])
    R=Slerp(times,Rotation.from_quat(qs[:,3:7]))(np.clip(t_obs,times[0],times[-1]));return p,R

def residual_factory(cfg,throws,guesses):
    w=cfg["observation_weights"];sizes=[6*len(th["times"]) for th in throws];total=sum(sizes);tol=cfg["contact_penetration_tolerance_m"]
    def residual(theta):
        friction,states=unpack(theta,guesses);parts=[]
        for th,st in zip(throws,states):
            if initial_clearance(cfg,th,st)<-tol:return np.full(total,REJECTED)
            try:times,qs=predict(cfg,th,friction,st)
            except Exception:return np.full(total,REJECTED)
            if not np.isfinite(qs).all():return np.full(total,REJECTED)
            p,R=sample(times,qs,th["times"]);dp=(p-th["positions"])/w["position_m"]
            dr=(R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec()/w["rotation_rad"]   # relative SO(3) residual, body frame
            parts.append(np.c_[dp,dr].ravel())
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
    def __init__(self,cfg,throws,guesses,initial,workers):
        self.workers=workers;self.pool=None;self.batches=0;self.candidates=0;self.worker_pids=[os.getpid()];started=time.perf_counter()
        if workers==1:self.local=residual_factory(cfg,throws,guesses)
        else:
            import multiprocessing as mp
            ctx=mp.get_context("spawn");self.ready=ctx.Queue();plain={k:v for k,v in cfg.items() if not k.startswith("_")}
            self.pool=ctx.Pool(workers,initializer=_init_worker,initargs=(plain,[{k:v for k,v in th.items() if not k.startswith("_")} for th in throws],guesses,initial,self.ready))
            try:
                status=[self.ready.get(timeout=600) for _ in range(workers)];failed=[e for _,e in status if e]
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
    out=resolve(cfg,cfg["output"]);out.mkdir(parents=True,exist_ok=True);friction,states=unpack(result.x,guesses);per_throw=[]
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:plt=None
    for th,st,g in zip(throws,states,guesses):
        times,qs=predict(cfg,th,friction,st);p,R=sample(times,qs,th["times"])
        rot_err=np.rad2deg(np.linalg.norm((R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec(),axis=1));pos_err=np.linalg.norm(p-th["positions"],axis=1)
        per_throw.append(dict(name=th["name"],role=th.get("role","primary"),diagnostic=th.get("diagnostic",False),rows=th["rows"],frames=[int(th["frames"][0]),int(th["frames"][-1])],frame_gaps=th["gaps"],duration_s=float(th["times"][-1]),
            rms_position_m=float(np.sqrt(np.mean(pos_err**2))),max_position_m=float(pos_err.max()),rms_rotation_deg=float(np.sqrt(np.mean(rot_err**2))),max_rotation_deg=float(rot_err.max()),
            initial_state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),
            finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist())))
        np.savez_compressed(out/f"{th['name']}_fit.npz",times_sim=times,q_sim=qs,times_obs=th["times"],positions_obs=th["positions"],quaternions_obs=th["quaternions"],
            positions_sim_at_obs=p,quaternions_sim_at_obs=R.as_quat(),frames=th["frames"])
        if plt is not None:
            fig,ax=plt.subplots(2,1,figsize=(8,7),sharex=True)
            for i,c in enumerate("xyz"):
                ax[0].plot(times,qs[:,i],"-",lw=1,label=f"sim {c}");ax[0].plot(th["times"],th["positions"][:,i],"o",ms=4,label=f"obs {c}")
            ax[0].set_ylabel("COM position, table frame [m]" if (cfg.get("support") or {}).get("kind")!="moving_plane" else "COM position, top camera frame [m] (moving tray)");ax[0].legend(ncol=3,fontsize=8);ax[0].set_title(f"{th['name']}: friction {friction:.3f} (exploratory, conditional on calibration scale and assumed weights)",fontsize=9)
            ax[1].plot(th["times"],rot_err,"o-",ms=4);ax[1].set_ylabel("rotation error sim vs obs [deg]");ax[1].set_xlabel("time since first accepted post-release pose [s]")
            fig.tight_layout();fig.savefig(out/f"{th['name']}_fit.png",dpi=120);plt.close(fig)
    summary=dict(status="exploratory calibration fit; conditional on recorded stereo scale, uniform-density COM and assumed residual weights; not a ground-truth friction claim",
        friction=friction,friction_bounds=cfg["friction"]["bounds"],cost=float(result.cost),evaluations=int(result.nfev),optimizer=result.method,message=str(result.message),
        population_size=getattr(result,"population_size",None),ensemble_trace=getattr(result,"ensemble_trace",None),throws=per_throw,
        mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),box_dimensions_m=cfg["box"]["dimensions_m"],dt=cfg["dt"],observation_weights=cfg["observation_weights"],
        initial_state_bounds=cfg["initial_state"],simple_version=version,seconds=seconds,seed=cfg["optimizer"].get("seed"),parallel=getattr(result,"parallel",None),support=cfg.get("support") or dict(kind="static_table"),
        optimizer_settings=cfg["optimizer"],generated=time.strftime("%Y-%m-%dT%H:%M:%S"),**(extra or {}),
        notes=["Observations: valid_pose & post_release_candidate rows inside the reviewed intervals; rejected rows masked, no interpolation of observations.",
               "Simulator stepped at dt and sampled at the actual capture times (linear position interpolation, quaternion slerp).",
               "Initial state may be in contact; interpenetration beyond the tolerance is rejected rather than corrected.",
               "Mass is not identifiable from passive free motion and is fixed by assumption.",
               ("Run4 butter box on a prescribed moving tray plane; no pooling with other runs." if (cfg.get("support") or {}).get("kind")=="moving_plane" else "Same material and object for all fitted throws (run11 butter box on the static table); no pooling with other runs."),
               "A diagnostic throw (role != primary) is loaded with its configured interval overriding the staged fit_eligible flag locally; it never changes the primary fit."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"fit.npz",theta=result.x,history_x=result.history_x,history_cost=result.history_cost)
    return summary

# ----------------------------------------------------------------------------- optimizer comparison (mode: compare)
def compare(cfg):
    """Every method in comparison.methods on every comparison.cases entry, sequentially (one worker pool at a time). Each fit gets a self-contained
    config (absolute paths; `fit <config>` reproduces it), summary, fit NPZ and pose plots under <output>/<case>/<method>; one comparison JSON/CSV/figure
    is rewritten after every fit. Every fit is always run (an existing output is overwritten); the config SHA-256 is recorded for provenance only."""
    import hashlib
    cc=cfg["comparison"];root=resolve(cfg,cc["output"]);root.mkdir(parents=True,exist_ok=True);diag=cc.get("diagnostic_throws") or {};rows=[]
    fixed={k:cfg[k] for k in ("gravity_m_s2","dt","contact_penetration_tolerance_m","friction","initial_state","observation_weights","min_rows_per_throw")}
    fixed.update(observations=str(resolve(cfg,cfg["observations"])),sysid_scripts=str(resolve(cfg,cfg["sysid_scripts"])),box=dict(cfg["box"],mass_source=str(resolve(cfg,cfg["box"]["mass_source"]))),parallel=cfg.get("parallel") or {})
    if cfg.get("support"):fixed["support"]=cfg["support"]   # moving-plane profiles (compare:<group> with fit_profile): same support model and smoothing in every case config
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
    for a,t in zip(ax,("fitted friction (exploratory, conditional)","final cost 0.5 r'r (whitened residuals)","fit wall time [s]: pale = pool startup, solid = optimization + pool shutdown")):
        a.set_xticks(x);a.set_xticklabels(labels,fontsize=8);a.set_title(t,fontsize=9);a.grid(axis="y",lw=.4,alpha=.4);a.spines[["top","right"]].set_visible(False)
    if any(r.get("cost") for r in rows):ax[1].set_yscale("log")   # log axis only once a finished fit exists (every fit may still have failed)
    ax[0].legend(fontsize=8,frameon=False)
    fig.suptitle(f"{root.name}: {len(methods)} optimizers x {len(cases)} fit cases, budget {cc['max_evaluations']} evaluations, seed {cc['seed']}; no value here is a ground-truth friction",fontsize=9)
    fig.tight_layout();fig.savefig(root/"comparison.png",dpi=120);plt.close(fig)

def apply_profile(cfg,name):
    """support_models.<name>.fit: keys merged over the top level (observations, output, throws, support, ...); paths stay relative to the config file."""
    prof=(cfg.get("support_models") or {}).get(name)
    if not prof or "fit" not in prof:raise SystemExit(f"no fit profile support_models.{name}.fit in the config")
    cfg.update(prof["fit"]);cfg["fit_profile"]=name;return cfg

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "fit";cfg=load_config(sys.argv[2] if len(sys.argv)>2 else None);mode,_,arg=mode.partition(":")
    if mode=="tray":
        s=stage_tray(cfg,arg or "run4_tray");print(json.dumps({k:s[k] for k in ("tray_source","rows","eligible_rows","sliding_rows","intervals")},default=float,indent=1));return
    if mode in ("fit","validate") and arg:apply_profile(cfg,arg)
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
    throws=load_throws(cfg)
    print(f"box mass {cfg['box']['mass_kg']} kg: {cfg['box'].get('mass_status','assumed')} (source: {cfg['box'].get('mass_source','none')})")
    initial,(lower,upper),guesses=layout(cfg,throws)
    for th,g in zip(throws,guesses):
        print(f"{th['name']}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, "
              f"v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, "
              f"lowest vertex z {initial_clearance(cfg,th,g):+.4f} m")
    print(f"parameters: {len(initial)} (1 friction + 12 x {len(throws)} initial-state coordinates); bounds finite: {np.all(np.isfinite(lower))and np.all(upper>lower)}")
    if mode=="validate":print("validation OK (no simulation run)");return
    if mode!="fit":raise SystemExit("usage: scripts/video_sysid.py [validate|fit[:profile]|mass|prepare|compare[:group]|tray[:name]] [config.yaml]")
    result,guesses,seconds,version=fit(cfg,throws);summary=report(cfg,throws,result,guesses,seconds,version)
    print(json.dumps({k:summary[k] for k in ("friction","cost","evaluations","message","seconds")}|{k:summary["parallel"][k] for k in ("workers","pool_startup_seconds","optimizer_seconds")},default=float))
    for th in summary["throws"]:print(th["name"],f"rms pos {th['rms_position_m']*1000:.1f} mm, rms rot {th['rms_rotation_deg']:.1f} deg")

if __name__=="__main__":main()
