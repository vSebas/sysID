"""Real-video adapter: run11 box releases -> SIMPLE rectangular-box scene -> EKI over joint friction and per-toss initial state.

Usage (from Perception/, or wherever scripts/video_sysid.py was copied together with configs/video_sysid.yaml and the NPZ,
keeping the same folder structure; config paths are resolved relative to the config file's directory):
  python scripts/video_sysid.py validate   # load + validate observations; needs only numpy/scipy/yaml
  python scripts/video_sysid.py fit        # full EKI fit; needs SIMPLE, pinocchio, coal and SysID/scripts (optimizers.py)
  python scripts/video_sysid.py mass       # provisional box weighing from the run5 lift external wrench (mass_estimation section); needs h5py, no SIMPLE
  python scripts/video_sysid.py prepare    # stage integration candidates (integration_candidates section) into results/integration_candidates; no fits

Observations are the accepted rows of the table_releases output (valid_pose & post_release_candidate inside the reviewed
interval). Rejected rows are masked, never interpolated; the simulator runs at a fixed step and is sampled at the actual
capture times. The fitted quantities are one Coulomb friction coefficient shared by the configured throws and, per throw,
a 12-coordinate initial state (pose perturbation and world linear/angular velocity). Results are exploratory and
conditional on the recorded stereo scale, the uniform-density COM and the assumed residual weights.
"""
import json,os,sys,time
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parents[1]   # Perception/ (this file lives in Perception/scripts/); default config is HERE/configs/video_sysid.yaml
REJECTED=1e6   # EKI treats an all-1e6 residual vector as a rejected candidate (see optimizer_extensions.search)

def load_config(path=None):
    path=Path(path) if path else HERE/"configs/video_sysid.yaml";cfg=yaml.safe_load(path.read_text());cfg["_dir"]=path.parent;return cfg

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
        ev=event_of(clip,name);m=read_m3t(root/bc["clip"]/"backends"/bc["backend"].format(event=name));idx=int(name.replace("throw",""))-1;active=idx in active_idx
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

# ----------------------------------------------------------------------------- observations
def load_throws(cfg):
    """One record per configured throw: actual times from the first valid post-release pose, table-frame COM positions, xyzw orientations."""
    with np.load(resolve(cfg,cfg["observations"]),allow_pickle=True) as d:
        dims=d["box_dimensions_m"];com=str(d["com_assumption"])
        if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6):raise ValueError(f"box dimensions differ: NPZ {dims.tolist()} vs config {cfg['box']['dimensions_m']}")
        if com!=cfg["box"]["com"]:raise ValueError(f"COM convention differs: NPZ '{com}' vs config '{cfg['box']['com']}'")
        out=[]
        for name,spec in cfg["throws"].items():
            lo,hi=spec["frames"];rows=(d["throw_index"]==spec["index"])&d["valid_pose"]&d["post_release_candidate"]&(d["frame_ids"]>=lo)&(d["frame_ids"]<hi)
            if "fit_eligible" in d.files:rows&=d["fit_eligible"].astype(bool)   # staged NPZs: only rows enabled for the configured primary fit; legacy NPZs lack the key
            frames=d["frame_ids"][rows];t=d["capture_times_seconds"][rows];p=d["positions_table_com"][rows];q=d["orientations_table"][rows]
            if rows.sum()<cfg["min_rows_per_throw"]:raise ValueError(f"{name}: only {int(rows.sum())} accepted rows in frames [{lo},{hi})")
            if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(t).all()):raise ValueError(f"{name}: non-finite accepted observation")
            if np.any(np.diff(t)<=0):raise ValueError(f"{name}: capture times not strictly increasing")
            q=q/np.linalg.norm(q,axis=1,keepdims=True)
            out.append(dict(name=name,index=int(spec["index"]),frames=frames,times=t-t[0],t_start=float(t[0]),positions=p,quaternions=q,
                gaps=int(np.sum(np.diff(frames)>1)),rows=int(rows.sum())))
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

def sample(times,qs,t_obs):
    """Simulator samples at the actual capture times: linear position interpolation and quaternion slerp."""
    p=np.column_stack([np.interp(t_obs,times,qs[:,i]) for i in range(3)])
    R=Slerp(times,Rotation.from_quat(qs[:,3:7]))(np.clip(t_obs,times[0],times[-1]));return p,R

def residual_factory(cfg,throws,guesses):
    w=cfg["observation_weights"];sizes=[6*len(th["times"]) for th in throws];total=sum(sizes);tol=cfg["contact_penetration_tolerance_m"]
    def residual(theta):
        friction,states=unpack(theta,guesses);parts=[]
        for th,st in zip(throws,states):
            if lowest_vertex_z(st["position"],st["quaternion"],cfg["box"]["dimensions_m"])<-tol:return np.full(total,REJECTED)
            try:times,qs=rollout(cfg,friction,st,th["times"][-1])
            except Exception:return np.full(total,REJECTED)
            if not np.isfinite(qs).all():return np.full(total,REJECTED)
            p,R=sample(times,qs,th["times"]);dp=(p-th["positions"])/w["position_m"]
            dr=(R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec()/w["rotation_rad"]   # relative SO(3) residual, body frame
            parts.append(np.c_[dp,dr].ravel())
        r=np.concatenate(parts);return r if np.isfinite(r).all() else np.full(total,REJECTED)
    return residual

# ----------------------------------------------------------------------------- fit and report
def fit(cfg,throws):
    scripts=Path(os.environ.get("VIDEO_SYSID_SCRIPTS",resolve(cfg,cfg["sysid_scripts"])));sys.path.insert(0,str(scripts))
    from optimizers import optimize
    import simple
    initial,bounds,guesses=layout(cfg,throws);residual=residual_factory(cfg,throws,guesses)
    opts=dict(cfg["optimizer"]);ens=opts.get("eki",{}).get("ensemble_size",32)
    if opts.get("optimizer")=="eki" and ens<=len(initial):raise ValueError(f"EKI ensemble_size {ens} must exceed {len(initial)} parameters")
    started=time.perf_counter();result=optimize(residual,initial,bounds,opts);seconds=time.perf_counter()-started
    return result,guesses,seconds,simple.__version__

def report(cfg,throws,result,guesses,seconds,version):
    out=resolve(cfg,cfg["output"]);out.mkdir(parents=True,exist_ok=True);friction,states=unpack(result.x,guesses);per_throw=[]
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:plt=None
    for th,st,g in zip(throws,states,guesses):
        times,qs=rollout(cfg,friction,st,th["times"][-1]);p,R=sample(times,qs,th["times"])
        rot_err=np.rad2deg(np.linalg.norm((R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec(),axis=1));pos_err=np.linalg.norm(p-th["positions"],axis=1)
        per_throw.append(dict(name=th["name"],rows=th["rows"],frames=[int(th["frames"][0]),int(th["frames"][-1])],frame_gaps=th["gaps"],duration_s=float(th["times"][-1]),
            rms_position_m=float(np.sqrt(np.mean(pos_err**2))),max_position_m=float(pos_err.max()),rms_rotation_deg=float(np.sqrt(np.mean(rot_err**2))),max_rotation_deg=float(rot_err.max()),
            initial_state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),
            finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist())))
        np.savez_compressed(out/f"{th['name']}_fit.npz",times_sim=times,q_sim=qs,times_obs=th["times"],positions_obs=th["positions"],quaternions_obs=th["quaternions"],
            positions_sim_at_obs=p,quaternions_sim_at_obs=R.as_quat(),frames=th["frames"])
        if plt is not None:
            fig,ax=plt.subplots(2,1,figsize=(8,7),sharex=True)
            for i,c in enumerate("xyz"):
                ax[0].plot(times,qs[:,i],"-",lw=1,label=f"sim {c}");ax[0].plot(th["times"],th["positions"][:,i],"o",ms=4,label=f"obs {c}")
            ax[0].set_ylabel("COM position, table frame [m]");ax[0].legend(ncol=3,fontsize=8);ax[0].set_title(f"{th['name']}: friction {friction:.3f} (exploratory, conditional on calibration scale and assumed weights)",fontsize=9)
            ax[1].plot(th["times"],rot_err,"o-",ms=4);ax[1].set_ylabel("rotation error sim vs obs [deg]");ax[1].set_xlabel("time since first accepted post-release pose [s]")
            fig.tight_layout();fig.savefig(out/f"{th['name']}_fit.png",dpi=120);plt.close(fig)
    summary=dict(status="exploratory calibration fit; conditional on recorded stereo scale, uniform-density COM and assumed residual weights; not a ground-truth friction claim",
        friction=friction,friction_bounds=cfg["friction"]["bounds"],cost=float(result.cost),evaluations=int(result.nfev),optimizer=result.method,message=str(result.message),
        population_size=getattr(result,"population_size",None),ensemble_trace=getattr(result,"ensemble_trace",None),throws=per_throw,
        mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),box_dimensions_m=cfg["box"]["dimensions_m"],dt=cfg["dt"],observation_weights=cfg["observation_weights"],
        initial_state_bounds=cfg["initial_state"],simple_version=version,seconds=seconds,
        notes=["Observations: valid_pose & post_release_candidate rows inside the reviewed intervals; rejected rows masked, no interpolation of observations.",
               "Simulator stepped at dt and sampled at the actual capture times (linear position interpolation, quaternion slerp).",
               "Initial state may be in contact; interpenetration beyond the tolerance is rejected rather than corrected.",
               "Mass is not identifiable from passive free motion and is fixed by assumption.",
               "Same material and object for all fitted throws (run11 butter box on the static table); no pooling with other runs."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"fit.npz",theta=result.x,history_x=result.history_x,history_cost=result.history_cost)
    return summary

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "fit";cfg=load_config(sys.argv[2] if len(sys.argv)>2 else None)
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
    throws=load_throws(cfg)
    print(f"box mass {cfg['box']['mass_kg']} kg: {cfg['box'].get('mass_status','assumed')} (source: {cfg['box'].get('mass_source','none')})")
    initial,(lower,upper),guesses=layout(cfg,throws)
    for th,g in zip(throws,guesses):
        print(f"{th['name']}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, "
              f"v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, "
              f"lowest vertex z {lowest_vertex_z(g['position'],g['quaternion'],cfg['box']['dimensions_m']):+.4f} m")
    print(f"parameters: {len(initial)} (1 friction + 12 x {len(throws)} initial-state coordinates); bounds finite: {np.all(np.isfinite(lower))and np.all(upper>lower)}")
    if mode=="validate":print("validation OK (no simulation run)");return
    if mode!="fit":raise SystemExit("usage: scripts/video_sysid.py [validate|fit|mass|prepare] [config.yaml]")
    result,guesses,seconds,version=fit(cfg,throws);summary=report(cfg,throws,result,guesses,seconds,version)
    print(json.dumps({k:summary[k] for k in ("friction","cost","evaluations","message","seconds")},default=float))
    for th in summary["throws"]:print(th["name"],f"rms pos {th['rms_position_m']*1000:.1f} mm, rms rot {th['rms_rotation_deg']:.1f} deg")

if __name__=="__main__":main()
