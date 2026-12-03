"""SIMPLE rectangular-box scene -> one Coulomb friction coefficient shared by the configured throws + a 12-coordinate initial state per throw,
fitted to observed box poses with the optimizers of SysID/scripts (optimizers.py: EKI, CEM).

Usage (paths in the config are resolved relative to the config file; scripts/friction.py writes the configs):
  python scripts/video_sysid.py validate CONFIG   # load + validate observations; needs only numpy/scipy/yaml
  python scripts/video_sysid.py fit CONFIG        # full fit with optimizer.optimizer (its `methods` recipe + overrides); needs SIMPLE, pinocchio, coal

Supports: static_table (the z = 0 half-space of the table frame, gravity -z) and moving_plane (the box on a prescribed moving plane: native
stepping in the plane frame with zero model gravity and the fictitious wrench of support.moving_plane, mapped back to the world frame).
Body: the box (default) or, with box.shape {kind: cylinder, radius_m, height_m}, an upright cylinder (axis z, 8 contact points; static_table only).
Observations: accepted rows (valid_pose & post_release_candidate & fit_eligible inside each throw's frame interval); rejected rows are masked,
never interpolated. The simulator runs at the fixed step dt and is sampled at the actual capture times. Optional NPZ keys
initial_linear_velocity_table / initial_angular_velocity_table give the start velocities of the first accepted row (local fits); without them
the start guess is the finite difference of the first two rows. Residual evaluation: `parallel.workers` spawned workers evaluate ordered
candidate batches; thread counts of the numerical libraries are pinned to 1 before numpy is imported.
Units: metres, seconds, radians; quaternions xyzw; world velocities.
"""
import os,sys
for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_key]="1"   # before numpy: one thread per process (parent and workers)
import json,time
from pathlib import Path
import numpy as np,yaml
from scipy.spatial.transform import Rotation,Slerp

REJECTED=1e6   # EKI treats an all-1e6 residual vector as a rejected candidate (see optimizer_extensions.search)
MOVING=("moving_plane","moving_tray")

def load_config(path):
    path=Path(path);cfg=yaml.safe_load(path.read_text());cfg["_dir"]=path.parent;cfg["_path"]=path;return cfg

def resolve(cfg,p):
    p=Path(p);return p if p.is_absolute() else (cfg["_dir"]/p).resolve()

def support_kind(cfg):return (cfg.get("support") or {}).get("kind","static_table")

def start_tolerance(cfg):
    """Admissibility tolerance of a candidate START: initial_clearance >= -tolerance, otherwise the candidate is REJECTED (never corrected)."""
    t=float(cfg["contact_penetration_tolerance_m"])
    if not np.isfinite(t) or t<0:raise ValueError(f"start tolerance must be finite and >= 0, got {t}")
    return t

# ----------------------------------------------------------------------------- observations and the parameter vector
def load_throws(cfg):
    """One record per configured throw: times from the first accepted row, positions (table frame, or world for a moving plane), xyzw orientations."""
    if not cfg.get("throws"):raise ValueError("No accepted motion windows are configured for fitting.")
    with np.load(resolve(cfg,cfg["observations"]),allow_pickle=True) as d:
        dims=d["box_dimensions_m"];com=str(d["com_assumption"])
        if not np.allclose(dims,cfg["box"]["dimensions_m"],atol=1e-6):raise ValueError(f"box dimensions differ: NPZ {dims.tolist()} vs config {cfg['box']['dimensions_m']}")
        if com!=cfg["box"]["com"]:raise ValueError(f"COM convention differs: NPZ '{com}' vs config '{cfg['box']['com']}'")
        out=[];kind=support_kind(cfg);moving=kind in MOVING;geom=None
        if moving and str(d["support_kind"])!="moving_plane":raise ValueError(f"config support.kind is {kind} but the NPZ is not a staged moving-plane file")
        if kind=="moving_tray":   # the tray as fixed convex collision parts (floor, walls, lip) in the asset frame
            from support.moving_plane import read_collision_parts
            gpath=str(resolve(cfg,cfg["support"]["collision_geometry"]));g=read_collision_parts(gpath);want=cfg["support"].get("collision_geometry_sha256")
            if want and want!=g["parts_sha256"]:raise ValueError(f"collision geometry {gpath}: parts_sha256 differs from the one in the config")
            geom=dict(collision_geometry=gpath,collision_geometry_sha256=g["parts_sha256"],collision_parts=int(g["part_count"]))
        for name,spec in cfg["throws"].items():
            lo,hi=spec["frames"];rows=(d["throw_index"]==spec["index"])&d["valid_pose"]&d["post_release_candidate"]&(d["frame_ids"]>=lo)&(d["frame_ids"]<hi)
            if "fit_eligible" in d.files:rows&=d["fit_eligible"].astype(bool)
            frames=d["frame_ids"][rows];t=d["capture_times_seconds"][rows]
            p=d["positions_world_com"][rows] if moving else d["positions_table_com"][rows];q=d["orientations_world"][rows] if moving else d["orientations_table"][rows]
            if rows.sum()<spec.get("min_rows",cfg["min_rows_per_throw"]):raise ValueError(f"{name}: only {int(rows.sum())} accepted rows in frames [{lo},{hi})")
            if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(t).all()):raise ValueError(f"{name}: non-finite accepted observation")
            if np.any(np.diff(t)<=0):raise ValueError(f"{name}: capture times not strictly increasing")
            q=q/np.linalg.norm(q,axis=1,keepdims=True)
            rec=dict(name=name,index=int(spec["index"]),frames=frames,times=t-t[0],t_start=float(t[0]),positions=p,quaternions=q,gaps=int(np.sum(np.diff(frames)>1)),rows=int(rows.sum()))
            if "initial_linear_velocity_table" in d.files and not moving:   # optional: velocities of the first accepted row from a local fit, used as the start guess
                v0,w0=d["initial_linear_velocity_table"][rows][0],d["initial_angular_velocity_table"][rows][0]
                if np.isfinite(v0).all() and np.isfinite(w0).all():rec.update(v0_fit=v0.astype(float),w0_fit=w0.astype(float))
            if moving:   # tray samples around the interval + gravity in the world frame; tray frame shifted to the interval's plane offset (z = 0 on the floor)
                pad=float((cfg["support"].get("tray_sample_pad_s",0.6)));ta=d["capture_times_seconds"];m=d["tray_valid"].astype(bool)&(ta>=t[0]-pad)&(ta<=t[-1]+pad)
                k=int(np.flatnonzero(d["interval_index"]==spec["index"])[0]);off=np.eye(4)
                if kind=="moving_plane":off[2,3]=float(d["interval_plane_offset_m"][k]);rec["plane_offset_m"]=float(d["interval_plane_offset_m"][k])
                else:rec.update(geom)   # moving_tray: unshifted asset poses (the geometry carries the floor)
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
def make_box_simulator(dims,mass,friction,gravity,support=None,shape=None):
    """Free-flyer box against a static support: the z = 0 half-space (static table / moving plane) or, with `support` = load_collision_parts(...),
    one static geometry and one box-part collision pair per convex tray part (no half-space then). Same contact settings and friction cone everywhere.
    shape = box.shape of the config: {kind: cylinder, radius_m, height_m} makes the body an upright cylinder (coal.Cylinder, axis z) with 8 contact points
    (4 leave it sinking and tilting at rest); None = the box."""
    import coal,pinocchio as pin,simple
    lx,ly,lz=[float(v) for v in dims];model=pin.Model();model.gravity.linear[:]=[0.,0.,-float(gravity)]
    joint=model.addJoint(0,pin.JointModelFreeFlyer(),pin.SE3.Identity(),"box_joint")
    cyl=bool(shape) and shape.get("kind")=="cylinder";r_h=(float(shape["radius_m"]),float(shape["height_m"])) if cyl else None
    model.appendBodyToJoint(joint,pin.Inertia.FromCylinder(float(mass),*r_h) if cyl else pin.Inertia.FromBox(float(mass),lx,ly,lz),pin.SE3.Identity())   # uniform density: COM at the geometric centre
    geometry=pin.GeometryModel()
    box_id=geometry.addGeometryObject(pin.GeometryObject("box",joint,pin.SE3.Identity(),coal.Cylinder(*r_h) if cyl else coal.Box(lx,ly,lz)))
    if support is None:
        floor_id=geometry.addGeometryObject(pin.GeometryObject("table",0,pin.SE3.Identity(),coal.Halfspace(0.,0.,1.,0.)));geometry.addCollisionPair(pin.CollisionPair(box_id,floor_id))
    else:
        for k,shape in enumerate(support["shapes"]):   # one pair per part: SIMPLE keeps a single contact patch (one normal) per collision pair
            geometry.addCollisionPair(pin.CollisionPair(box_id,geometry.addGeometryObject(pin.GeometryObject(f"tray_part_{k}",0,pin.SE3.Identity(),shape))))
    sim=simple.Simulator(model,geometry);sim.constraints_problem.setMaxNumberOfContactsPerCollisionPair(8 if cyl else 4)
    for contact in sim.constraints_problem.frictional_point_constraint_models:contact.extract().set=pin.CoulombFrictionCone(float(friction))
    sim.admm_constraint_solver_settings.max_iter=1000;sim.admm_constraint_solver_settings.absolute_precision=1e-6;sim.admm_constraint_solver_settings.relative_precision=1e-6
    return model,sim

def lowest_vertex_z(position,quaternion,dims,shape=None):
    R=Rotation.from_quat(quaternion).as_matrix();h=np.array(dims)/2
    if shape and shape.get("kind")=="cylinder":   # lowest point of the rim: half height along the tilted axis plus the radius times the axis tilt
        az=abs(float(R[2,2]));return float(position[2]-float(shape["height_m"])/2*az-float(shape["radius_m"])*np.sqrt(max(0.,1.-az*az)))
    corners=np.array([[sx*h[0],sy*h[1],sz*h[2]] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])
    return float((corners@R.T+position)[:,2].min())

def rollout(cfg,friction,state,duration,velocities=False):
    """Native SIMPLE stepping with zero applied wrench. Returns (times, q[N,7]) at the fixed step; with velocities=True also v[N,6], the world-frame
    linear and angular velocity at every step (the free-flyer velocities live in the body frame and are rotated out)."""
    import pinocchio as pin
    model,sim=make_box_simulator(cfg["box"]["dimensions_m"],cfg["box"]["mass_kg"],friction,cfg["gravity_m_s2"],shape=cfg["box"].get("shape"))
    dt=float(cfg["dt"]);steps=int(np.ceil(duration/dt))+1
    q=np.r_[state["position"],state["quaternion"]];R=pin.Quaternion(q[3:7]).toRotationMatrix()
    v=np.r_[R.T@state["linear_velocity"],R.T@state["angular_velocity"]]   # free-flyer velocities live in the body frame
    qs=np.empty((steps+1,7));qs[0]=q;tau=np.zeros(model.nv);vs=np.empty((steps+1,6));vs[0]=v
    for k in range(steps):
        sim.step(q,v,tau,dt);q,v=sim.qnew.copy(),sim.vnew.copy();qs[k+1]=q;vs[k+1]=v
    times=np.arange(steps+1)*dt
    if not velocities:return times,qs
    Rw=Rotation.from_quat(qs[:,3:7]).as_matrix()
    return times,qs,np.c_[np.einsum("nij,nj->ni",Rw,vs[:,:3]),np.einsum("nij,nj->ni",Rw,vs[:,3:])]

def predict(cfg,throw,friction,state):
    """World-frame simulated trajectory (times, q[N,7]) for one throw from a world initial state: static table = fixed plane with the model
    gravity; moving plane = native stepping in the tray frame with zero model gravity and the fictitious wrench of support.moving_plane,
    mapped back to the world (camera) frame at the step times. The tray kinematics table is built once per throw and process. moving_tray: identical
    stepping in the (unshifted) asset frame against the cached convex tray parts instead of the plane."""
    kind=support_kind(cfg)
    if kind not in MOVING:return rollout(cfg,friction,state,throw["times"][-1])
    if cfg["box"].get("shape"):raise ValueError("box.shape (cylinder) is supported with support.kind static_table only")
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
    if kind not in MOVING:return lowest_vertex_z(state["position"],state["quaternion"],cfg["box"]["dimensions_m"],cfg["box"].get("shape"))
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
    """Whitened pose residual of every throw (6 per observed row: position / observation_weights.position_m, relative SO(3) rotation vector /
    rotation_rad). Any invalid candidate (penetrating start, failed / non-finite rollout) returns the full-length all-REJECTED vector."""
    w=cfg["observation_weights"];total=sum(6*len(th["times"]) for th in throws);tol=start_tolerance(cfg)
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
    """Effective optimizer settings: the named recipe methods[optimizer.optimizer] with every key of `optimizer` as an explicit override; a sub-dict
    override (e.g. optimizer.eki) is merged one level deep into the recipe's. Stored back as cfg['optimizer'] for the summary."""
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

def report(cfg,throws,result,guesses,seconds,version):
    """summary.json + fit.npz (theta, every evaluated candidate and its cost) + per throw <name>_fit.npz / .png in the configured output folder."""
    out=resolve(cfg,cfg["output"]);out.mkdir(parents=True,exist_ok=True);friction,states=unpack(result.x,guesses);per_throw=[]
    try:
        import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    except ImportError:plt=None
    for th,st,g in zip(throws,states,guesses):
        times,qs=predict(cfg,th,friction,st);p,R=sample(times,qs,th["times"]);dr=(R.inv()*Rotation.from_quat(th["quaternions"])).as_rotvec()
        rot_err=np.rad2deg(np.linalg.norm(dr,axis=1));pos_err=np.linalg.norm(p-th["positions"],axis=1)
        per_throw.append(dict(name=th["name"],rows=th["rows"],frames=[int(th["frames"][0]),int(th["frames"][-1])],frame_gaps=th["gaps"],duration_s=float(th["times"][-1]),
            rms_position_m=float(np.sqrt(np.mean(pos_err**2))),max_position_m=float(pos_err.max()),rms_rotation_deg=float(np.sqrt(np.mean(rot_err**2))),max_rotation_deg=float(rot_err.max()),
            initial_state=dict(position_m=st["position"].tolist(),quaternion_xyzw=st["quaternion"].tolist(),linear_velocity_m_s=st["linear_velocity"].tolist(),angular_velocity_rad_s=st["angular_velocity"].tolist()),
            finite_difference_guess=dict(linear_velocity_m_s=g["linear_velocity"].tolist(),angular_velocity_rad_s=g["angular_velocity"].tolist())))   # the start guess (local-fit velocities when the NPZ has them)
        np.savez_compressed(out/f"{th['name']}_fit.npz",times_sim=times,q_sim=qs,times_obs=th["times"],positions_obs=th["positions"],quaternions_obs=th["quaternions"],
            positions_sim_at_obs=p,quaternions_sim_at_obs=R.as_quat(),frames=th["frames"])
        if plt is not None:
            fig,ax=plt.subplots(2,1,figsize=(8,7),sharex=True)
            for i,c in enumerate("xyz"):
                ax[0].plot(times,qs[:,i],"-",lw=1,label=f"sim {c}");ax[0].plot(th["times"],th["positions"][:,i],"o",ms=4,label=f"obs {c}")
            ax[0].set_ylabel("COM position, table frame [m]" if support_kind(cfg) not in MOVING else "COM position, world frame [m] (moving plane)");ax[0].legend(ncol=3,fontsize=8)
            ax[0].set_title(f"{th['name']}: friction {friction:.3f}",fontsize=9)
            ax[1].plot(th["times"],rot_err,"o-",ms=4);ax[1].set_ylabel("rotation error sim vs obs [deg]");ax[1].set_xlabel("time since first accepted pose [s]")
            fig.tight_layout();fig.savefig(out/f"{th['name']}_fit.png",dpi=120);plt.close(fig)
    summary=dict(status="calibration fit; conditional on the recorded stereo scale, uniform-density COM and the assumed residual weights",
        friction=friction,friction_bounds=cfg["friction"]["bounds"],cost=float(result.cost),evaluations=int(result.nfev),optimizer=result.method,message=str(result.message),
        population_size=getattr(result,"population_size",None),ensemble_trace=getattr(result,"ensemble_trace",None),throws=per_throw,
        mass_kg_assumed=cfg["box"]["mass_kg"],mass_status=cfg["box"].get("mass_status","assumed"),box_dimensions_m=cfg["box"]["dimensions_m"],shape=cfg["box"].get("shape"),dt=cfg["dt"],observation_weights=cfg["observation_weights"],
        initial_state_bounds=cfg["initial_state"],start_tolerance_m=start_tolerance(cfg),simple_version=version,seconds=seconds,seed=cfg["optimizer"].get("seed"),parallel=getattr(result,"parallel",None),
        support=cfg.get("support") or dict(kind="static_table"),optimizer_settings=cfg["optimizer"],generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
        notes=["Observations: accepted rows inside the configured intervals; rejected rows masked, no interpolation of observations.",
               "Simulator stepped at dt and sampled at the actual capture times (linear position interpolation, quaternion slerp).",
               "Initial state may be in contact; interpenetration beyond the tolerance is rejected rather than corrected.",
               "Mass does not change passive Coulomb sliding and is fixed by the configuration."])
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));np.savez_compressed(out/"fit.npz",theta=result.x,history_x=result.history_x,history_cost=result.history_cost)
    return summary

def main():
    if len(sys.argv)!=3 or sys.argv[1] not in ("fit","validate"):raise SystemExit("usage: scripts/video_sysid.py fit|validate CONFIG")
    cfg=load_config(sys.argv[2]);throws=load_throws(cfg)
    print(f"box mass {cfg['box']['mass_kg']} kg: {cfg['box'].get('mass_status','assumed')} (source: {cfg['box'].get('mass_source','none')})")
    initial,(lower,upper),guesses=layout(cfg,throws)
    for th,g in zip(throws,guesses):
        try:clear=f"lowest vertex z {initial_clearance(cfg,th,g):+.4f} m"
        except ImportError as error:clear=f"clearance not computed ({error})"
        print(f"{th['name']}: {th['rows']} rows, frames {th['frames'][0]}-{th['frames'][-1]} ({th['gaps']} gaps), {th['times'][-1]:.3f} s, "
              f"v0 {np.round(g['linear_velocity'],3).tolist()} m/s, w0 {np.round(g['angular_velocity'],2).tolist()} rad/s, {clear}")
    print(f"parameters: {len(initial)} (1 friction + 12 x {len(throws)} initial-state coordinates); bounds finite: {np.all(np.isfinite(lower)) and np.all(upper>lower)}")
    if sys.argv[1]=="validate":print("validation OK (no simulation run)");return
    result,guesses,seconds,version=fit(cfg,throws);summary=report(cfg,throws,result,guesses,seconds,version)
    print(json.dumps({k:summary[k] for k in ("friction","cost","evaluations","message","seconds")}|{k:summary["parallel"][k] for k in ("workers","pool_startup_seconds","optimizer_seconds")},default=float))
    for th in summary["throws"]:print(th["name"],f"rms pos {th['rms_position_m']*1000:.1f} mm, rms rot {th['rms_rotation_deg']:.1f} deg")

if __name__=="__main__":main()
