"""Real-video adapter: run11 box releases -> SIMPLE rectangular-box scene -> EKI over joint friction and per-toss initial state.

Usage (from Perception/, or wherever scripts/video_sysid.py was copied together with configs/video_sysid.yaml and the NPZ,
keeping the same folder structure; config paths are resolved relative to the config file's directory):
  python scripts/video_sysid.py validate   # load + validate observations; needs only numpy/scipy/yaml
  python scripts/video_sysid.py fit        # full EKI fit; needs SIMPLE, pinocchio, coal and SysID/scripts (optimizers.py)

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
        mass_kg_assumed=cfg["box"]["mass_kg"],box_dimensions_m=cfg["box"]["dimensions_m"],dt=cfg["dt"],observation_weights=cfg["observation_weights"],
        initial_state_bounds=cfg["initial_state"],simple_version=version,seconds=seconds,
        notes=["Observations: valid_pose & post_release_candidate rows inside the reviewed intervals; rejected rows masked, no interpolation of observations.",
               "Simulator stepped at dt and sampled at the actual capture times (linear position interpolation, quaternion slerp).",
               "Initial state may be in contact; interpenetration beyond the tolerance is rejected rather than corrected.",
               "Mass is not identifiable from passive free motion and is fixed by assumption.",
               "Same material and object for all fitted throws (run11 butter box on the static table); no pooling with other runs."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"fit.npz",theta=result.x,history_x=result.history_x,history_cost=result.history_cost)
    return summary

def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "fit";cfg=load_config(sys.argv[2] if len(sys.argv)>2 else None);throws=load_throws(cfg)
    initial,(lower,upper),guesses=layout(cfg,throws)
    for th,g in zip(throws,guesses):
        print(f"{th['name']}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, "
              f"v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, "
              f"lowest vertex z {lowest_vertex_z(g['position'],g['quaternion'],cfg['box']['dimensions_m']):+.4f} m")
    print(f"parameters: {len(initial)} (1 friction + 12 x {len(throws)} initial-state coordinates); bounds finite: {np.all(np.isfinite(lower))and np.all(upper>lower)}")
    if mode=="validate":print("validation OK (no simulation run)");return
    if mode!="fit":raise SystemExit("usage: scripts/video_sysid.py [validate|fit] [config.yaml]")
    result,guesses,seconds,version=fit(cfg,throws);summary=report(cfg,throws,result,guesses,seconds,version)
    print(json.dumps({k:summary[k] for k in ("friction","cost","evaluations","message","seconds")},default=float))
    for th in summary["throws"]:print(th["name"],f"rms pos {th['rms_position_m']*1000:.1f} mm, rms rot {th['rms_rotation_deg']:.1f} deg")

if __name__=="__main__":main()
