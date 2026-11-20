"""Moving (robot-held) support plane for the run4 butter-box observations: tray kinematics from pose samples, rigid hand-tray relation,
floor/wall eligibility from the asset mesh, and the equivalent rotating/accelerating-frame dynamics for native SIMPLE stepping.

Frames. world = top camera frame of the run (poses_cam of the benchmark outputs). Tray (plane) frame = the dustpan asset frame shifted
by floor_z so that z = 0 is the inner floor top; R(t), p(t) = world_from_tray rotation / origin; omega, alpha = tray angular velocity and
acceleration in WORLD coordinates; v0, a0 = origin velocity / acceleration in world coordinates. The relative box state that SIMPLE
integrates is r (position in the tray frame), Q (body -> tray rotation) and the relative twist [u, w] in the BODY frame (free-flyer
convention). The plane stays at z = 0; gravity, the frame acceleration and the Coriolis / Euler / centrifugal terms enter as the
body-frame generalised force tau = [force, torque] of the free-flyer joint at every step:
  force  = m Q^T [ R^T g - R^T a0 - 2 Om_t x (Q u) - Al_t x r - Om_t x (Om_t x r) ],   Om_t = R^T omega,  Al_t = R^T alpha
  torque = -I Al + I (w x Om) - (w + Om) x I (w + Om) + w x (I w),                        Om = Q^T Om_t,   Al = Q^T Al_t
which is the exact rigid-body Newton-Euler system rewritten for the relative twist (derivation: omega_abs = w + Om in body coordinates,
d(Om)/dt = Al - w x Om; the simulator integrates I dw/dt = tau - w x I w and m (du/dt + w x u) = f). Contact forces depend on relative
velocities only, so Coulomb friction is unchanged. Nothing here constrains the box to the tray: the tray track never uses the box.
"""
import json,os
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,RotationSpline

def T_of(rotvec,t):M=np.eye(4);M[:3,:3]=Rotation.from_rotvec(rotvec).as_matrix();M[:3,3]=t;return M

def inv(T):M=np.eye(4);M[:3,:3]=T[:3,:3].T;M[:3,3]=-T[:3,:3].T@T[:3,3];return M

# ----------------------------------------------------------------------------- tray kinematics
class TrayKinematics:
    """Smoothed, twice-differentiable tray trajectory from irregular pose samples (t_i, world_from_tray_i): capture jitter and dropped frames are
    handled in time, never by sample index. Smoothing = local least-squares polynomial of `order` in time (time-aware Savitzky-Golay: the samples
    within +-(window-1)/2 grid steps of each grid point, at least `window` nearest samples) evaluated on a uniform grid of step grid_dt (default:
    median sample spacing) for the position and for the rotation vectors relative to the first sample; a cubic spline / RotationSpline on that grid
    gives v0, a0 and the angular rate / acceleration (scipy returns them in the tray body frame; rotated to world here). Uniform, gap-free samples
    reproduce the classic index Savitzky-Golay filter. Nothing is clamped. Samples must be dense enough that relative rotation vectors stay far from pi."""
    def __init__(self,t,poses,window=9,order=3,grid_dt=None):
        t=np.asarray(t,float);P=np.asarray(poses,float);n=len(t)
        if n<window:raise ValueError(f"need at least {window} samples, got {n}")
        if np.any(np.diff(t)<=0):raise ValueError("sample times must be strictly increasing")
        R0=Rotation.from_matrix(P[0,:3,:3]);rel=(R0.inv()*Rotation.from_matrix(P[:,:3,:3])).as_rotvec()
        if np.linalg.norm(rel,axis=1).max()>2.5:raise ValueError("relative rotations approach pi; split the interval")
        self.raw_p=P[:,:3,3].copy();self.raw_R=P[:,:3,:3].copy();self.t=t;dts=np.diff(t);self.sample_dt=float(np.median(dts))
        self.grid_dt=float(grid_dt) if grid_dt else self.sample_dt;ng=int(round((t[-1]-t[0])/self.grid_dt))+1;self.tg=np.linspace(t[0],t[-1],max(ng,2))
        half=(window-1)/2*self.grid_dt;Y=np.hstack([self.raw_p,rel]);S=np.empty((len(self.tg),6));self.window,self.order=window,order
        for i,tq in enumerate(self.tg):
            d=t-tq;idx=np.flatnonzero(np.abs(d)<=half+1e-9)
            if len(idx)<window:idx=np.argsort(np.abs(d))[:window]
            A=np.vander(d[idx],order+1);S[i]=np.linalg.lstsq(A,Y[idx],rcond=None)[0][-1]   # polynomial value at the grid time
        self.p_g=S[:,:3];self.R_g=(R0*Rotation.from_rotvec(S[:,3:])).as_matrix()
        self.pos=CubicSpline(self.tg,self.p_g,axis=0);self.rot=RotationSpline(self.tg,Rotation.from_matrix(self.R_g))
        self.spacing=dict(median_s=self.sample_dt,min_s=float(dts.min()),max_s=float(dts.max()),std_s=float(dts.std()),gaps_over_1p5_median=int((dts>1.5*self.sample_dt).sum()))
    def at(self,tq):
        """Arrays at query times: R (n,3,3), p, v0, a0, omega, alpha (n,3), world coordinates; queries are clipped to the sample span."""
        tq=np.clip(np.atleast_1d(np.asarray(tq,float)),self.t[0],self.t[-1]);R=self.rot(tq).as_matrix()
        wb=self.rot(tq,1);ab=self.rot(tq,2)   # body-frame rate and its time derivative; omega_w = R wb, alpha_w = R d(wb)/dt (R wb x wb = 0)
        return dict(t=tq,R=R,p=self.pos(tq),v0=self.pos(tq,1),a0=self.pos(tq,2),omega=np.einsum("nij,nj->ni",R,wb),alpha=np.einsum("nij,nj->ni",R,ab))
    def residual_stats(self):
        """Raw-minus-smoothed deviation at the sample times (mm, deg): what the smoothing removed, i.e. measurement noise plus any real
        high-frequency motion; plus the smoothing / grid parameters and the actual sample spacing."""
        dp=np.linalg.norm(self.raw_p-self.pos(self.t),axis=1);da=np.degrees(np.linalg.norm((self.rot(self.t).inv()*Rotation.from_matrix(self.raw_R)).as_rotvec(),axis=1))
        return dict(position_mm=dict(median=float(1000*np.median(dp)),p90=float(1000*np.percentile(dp,90)),max=float(1000*dp.max())),rotation_deg=dict(median=float(np.median(da)),p90=float(np.percentile(da,90)),max=float(da.max())),
            smoothing=dict(method="time-aware local polynomial on a uniform grid, then cubic / rotation splines",window=self.window,order=self.order,window_s=float((self.window-1)*self.grid_dt),grid_dt_s=self.grid_dt,grid_points=int(len(self.tg))),sample_spacing=self.spacing)

# ----------------------------------------------------------------------------- rigid hand-tray relation
def fit_rigid_relation(T_obs,T_ee,X0,weights=(0.005,0.02),f_scale=2.):
    """X = cam_from_base and Y = ee_from_tray such that world_from_tray ~ X @ base_from_ee @ Y: minimises inv(T_obs_k) X T_ee_k Y over the given
    frames (robust soft-L1 on whitened position / rotation-vector residuals). T_obs: image-based world_from_tray; T_ee: base_from_ee at the same
    capture times. Returns X, Y, per-frame position (m) and rotation (rad) residuals."""
    from scipy.optimize import least_squares
    T_obs=np.asarray(T_obs,float);T_ee=np.asarray(T_ee,float);Y0=inv(X0@T_ee[0])@T_obs[0]
    x0=np.r_[Rotation.from_matrix(X0[:3,:3]).as_rotvec(),X0[:3,3],Rotation.from_matrix(Y0[:3,:3]).as_rotvec(),Y0[:3,3]]
    Ti=np.array([inv(T) for T in T_obs])
    def D(x):X=T_of(x[:3],x[3:6]);Y=T_of(x[6:9],x[9:]);return np.einsum("nij,njk->nik",Ti@X,T_ee@Y)
    def res(x):d=D(x);return np.concatenate([(d[:,:3,3]/weights[0]).ravel(),(Rotation.from_matrix(d[:,:3,:3]).as_rotvec()/weights[1]).ravel()])
    fit=least_squares(res,x0,loss="soft_l1",f_scale=f_scale);d=D(fit.x)
    return T_of(fit.x[:3],fit.x[3:6]),T_of(fit.x[6:9],fit.x[9:]),np.linalg.norm(d[:,:3,3],axis=1),np.linalg.norm(Rotation.from_matrix(d[:,:3,:3]).as_rotvec(),axis=1)

def fit_rigid_relation_multi(groups,X0,weights=(0.005,0.02),f_scale=2.):
    """Several grasps of the same tray: one shared X = cam_from_base and one Y_k = ee_from_tray per group (T_obs_k, T_ee_k). Same residual and
    robust loss as fit_rigid_relation. Returns X and the list of Y_k."""
    from scipy.optimize import least_squares
    groups=[(np.asarray(a,float),np.asarray(b,float)) for a,b in groups];Ti=[np.array([inv(T) for T in a]) for a,_ in groups]
    Y0=[inv(X0@b[0])@a[0] for a,b in groups];x0=np.r_[Rotation.from_matrix(X0[:3,:3]).as_rotvec(),X0[:3,3]]
    for Y in Y0:x0=np.r_[x0,Rotation.from_matrix(Y[:3,:3]).as_rotvec(),Y[:3,3]]
    def res(x):
        X=T_of(x[:3],x[3:6]);out=[]
        for k,((a,b),ti) in enumerate(zip(groups,Ti)):
            Y=T_of(x[6+6*k:9+6*k],x[9+6*k:12+6*k]);d=np.einsum("nij,njk->nik",ti@X,b@Y)
            out+=[(d[:,:3,3]/weights[0]).ravel(),(Rotation.from_matrix(d[:,:3,:3]).as_rotvec()/weights[1]).ravel()]
        return np.concatenate(out)
    fit=least_squares(res,x0,loss="soft_l1",f_scale=f_scale);x=fit.x
    return T_of(x[:3],x[3:6]),[T_of(x[6+6*k:9+6*k],x[9+6*k:12+6*k]) for k in range(len(groups))]

def relation_residuals(T_obs,T_ee,X,Y):
    d=np.array([inv(To)@X@Te@Y for To,Te in zip(T_obs,T_ee)]);return np.linalg.norm(d[:,:3,3],axis=1),np.linalg.norm(Rotation.from_matrix(d[:,:3,:3]).as_rotvec(),axis=1)

# ----------------------------------------------------------------------------- floor / wall geometry from the asset mesh
class FloorGeometry:
    """Height map of the tray mesh (asset frame, cell metres): floor cells = inside the footprint with max height below floor_max; free cells =
    floor eroded by `margin`. footprint_free(points) = the convex hull of the points' xy projection rasterised on the grid lies entirely on free
    cells (with all 8 box corners this covers the whole box volume, tilted or not: walls / lip only rise over non-floor cells, so no part of the
    box can be above or inside them). floor_z(xy) = local floor height at the given points."""
    def __init__(self,mesh_path,cell=0.002,floor_max=0.006,margin=0.004):
        import cv2,open3d as o3d
        m=o3d.io.read_triangle_mesh(str(mesh_path));v=np.asarray(m.vertices);F=np.asarray(m.triangles);self.cell=cell;self.lo=v[:,:2].min(0)-cell;n=np.ceil((v[:,:2].max(0)-self.lo)/cell).astype(int)+2
        hm=np.zeros((n[1],n[0]),np.float32);tri=(v[F][:,:,:2]-self.lo)/cell;zmax=v[F][:,:,2].max(1)   # triangles rasterised in increasing max-z order: the last paint is the column maximum
        for k in np.argsort(zmax):cv2.fillPoly(hm,[np.rint(tri[k]).astype(np.int32)],float(zmax[k]))
        hm=hm.astype(float);self.hm=hm;self.floor=(hm>0)&(hm<floor_max);k=2*int(np.ceil(margin/cell))+1;self.free=cv2.erode(self.floor.astype(np.uint8),np.ones((k,k),np.uint8)).astype(bool)
        self.floor_max,self.margin=floor_max,margin;self.median_floor_z=float(np.median(hm[self.floor]))
    def _ij(self,xy):ij=np.rint((np.asarray(xy,float)[:,:2]-self.lo)/self.cell).astype(int);ok=(ij[:,0]>=0)&(ij[:,1]>=0)&(ij[:,0]<self.hm.shape[1])&(ij[:,1]<self.hm.shape[0]);return ij,ok
    def footprint_free(self,pts):
        import cv2
        ij,ok=self._ij(pts)
        if not ok.all():return False
        hull=cv2.convexHull(ij.astype(np.int32)).reshape(-1,1,2);m=np.zeros(self.hm.shape,np.uint8);cv2.fillPoly(m,[hull],1);cv2.polylines(m,[hull],True,1,1)
        return bool(self.free[m.astype(bool)].all())
    def floor_z(self,xy):
        ij,ok=self._ij(xy);z=np.full(len(ij),np.nan);m=ok.copy();m[ok]=self.floor[ij[ok,1],ij[ok,0]];z[m]=self.hm[ij[m,1],ij[m,0]];return z

def box_corners(r,Q,dims):
    """All 8 box corners in the tray frame for the relative pose r, Q (COM at the geometric centre)."""
    l,w,h=dims;c=np.array([[sx*l/2,sy*w/2,sz*h/2] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]);return c@Q.T+r

def box_bottom_corners(r,Q,dims):
    """The four lowest corners (tray frame): the lowest face when the box rests flat; used for the floor clearance only, never for the wall test."""
    pts=box_corners(r,Q,dims);return pts[np.argsort(pts[:,2])[:4]]

# ----------------------------------------------------------------------------- relative <-> world state
def world_to_tray_state(p,Rb,v,w,kin):
    """Box world pose/velocity (p, Rb, world linear velocity v of the COM, world angular velocity w) -> relative state at one kinematics sample
    kin (R, p, v0, omega): r, Q and the body-frame relative twist [u, wb]."""
    R,pt,v0,om=kin["R"],kin["p"],kin["v0"],kin["omega"];r=R.T@(p-pt);Q=R.T@Rb
    u=Rb.T@(v-v0-np.cross(om,p-pt));wb=Rb.T@(w-om);return r,Q,u,wb

def tray_to_world(r,Q,kin):
    """Relative poses (n,3) / (n,3,3) at kinematics samples kin -> world positions and rotations."""
    return kin["p"]+np.einsum("nij,nj->ni",kin["R"],r),np.einsum("nij,njk->nik",kin["R"],Q)

def _cross3(a,b):
    """Cross product of two (3,) float vectors; same component formulas as np.cross without its per-call overhead."""
    return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])

def fictitious_tau(mass,I,g_world,R,a0,omega,alpha,r,Q,u,w):
    """Body-frame generalised force [force, torque] making the relative motion in the tray frame equivalent to inertial Newton-Euler with
    gravity g_world (the simulator's own gravity must be zero). I = body inertia matrix about the COM in the body frame."""
    Om_t=R.T@omega;Al_t=R.T@alpha;vrel=Q@u
    f_t=mass*(R.T@g_world-R.T@a0-2*_cross3(Om_t,vrel)-_cross3(Al_t,r)-_cross3(Om_t,_cross3(Om_t,r)))
    Om=Q.T@Om_t;Al=Q.T@Al_t;wa=w+Om
    tau=-I@Al+I@_cross3(w,Om)-_cross3(wa,I@wa)+_cross3(w,I@w)
    return np.r_[Q.T@f_t,tau]

def box_inertia(mass,dims):
    lx,ly,lz=dims;return mass/12*np.diag([ly**2+lz**2,lx**2+lz**2,lx**2+ly**2])

def rollout_relative(step_fn,q0,v0,tab,mass,I,g_world,dt,steps):
    """Native stepping in the tray frame: step_fn(q, v, tau, dt) -> (q_new, v_new) with the simulator's gravity set to zero; tau from
    fictitious_tau at every step. q = [r, quat xyzw of Q], v = [u, w] (body frame). Returns q (steps+1, 7) and v (steps+1, 6)."""
    q=np.asarray(q0,float).copy();v=np.asarray(v0,float).copy();qs=np.empty((steps+1,7));vs=np.empty((steps+1,6));qs[0]=q;vs[0]=v
    for k in range(steps):
        Q=Rotation.from_quat(q[3:7]).as_matrix()
        tau=fictitious_tau(mass,I,g_world,tab["R"][k],tab["a0"][k],tab["omega"][k],tab["alpha"][k],q[:3],Q,v[:3],v[3:])
        q,v=step_fn(q,v,tau,dt);qs[k+1]=q;vs[k+1]=v
    return qs,vs

# ----------------------------------------------------------------------------- tray collision geometry: convex parts in the native asset frame (support.kind moving_tray)
# SIMPLE (Simple/include/simple/core/constraints-problem.hxx, "For the moment, we consider only one contact patch per collision pair. All the contact
# points of the patch share the same normal.") keeps ONE contact patch per collision pair, so a single concave tray mesh cannot carry a floor and a
# wall contact at the same time. The tray is therefore split into several CONVEX parts (CoACD approximate convex decomposition), each added as its
# own static geometry with its own box-part collision pair; the whole tray is never convex-hulled (that would fill the cavity). Prep needs open3d +
# coacd (host .venv); the runtime loader needs numpy, json and coal only. The parts share the fitted friction coefficient (floor and walls alike).
TRAY_COLLISION_SCHEMA="tray_collision_convex_parts_v1"

def parts_digest(d):
    """SHA-256 over the source mesh hash and every part's vertices / triangles (canonical JSON): the identity of the collision geometry."""
    import hashlib
    return hashlib.sha256(json.dumps(dict(source_sha256=d["source"]["sha256"],parts=d["parts"]),sort_keys=True,separators=(",",":")).encode()).hexdigest()

def read_collision_parts(path):
    """Collision JSON -> dict (numpy / json only; no coal). Raises if the stored parts hash does not match the part data or the schema is unknown."""
    d=json.loads(Path(path).read_text())
    if d.get("schema")!=TRAY_COLLISION_SCHEMA:raise ValueError(f"{path}: unknown collision schema {d.get('schema')!r}")
    if parts_digest(d)!=d["parts_sha256"]:raise ValueError(f"{path}: parts_sha256 does not match the part data (file edited?)")
    return d

def decompose_tray_mesh(mesh_path,out_path,coacd_settings):
    """Prep only (never called during fitting): watertight asset mesh -> CoACD convex parts -> ONE JSON (native asset frame, metres) with the source
    path + SHA-256, the CoACD version, every setting actually passed, the OpenMP thread count and each part's vertices and triangle faces. Every key of
    coacd_settings must exist in the installed coacd.run_coacd signature (e.g. real_metric), otherwise this raises instead of silently dropping it."""
    import hashlib,inspect,time
    from importlib import metadata
    import open3d as o3d   # before coacd: the reverse import order crashes on the host .venv
    import coacd
    mesh_path=Path(mesh_path);src=mesh_path.read_bytes();m=o3d.io.read_triangle_mesh(str(mesh_path));v=np.asarray(m.vertices,float);F=np.asarray(m.triangles,np.int32)
    if not m.is_watertight():raise ValueError(f"{mesh_path}: not watertight; CoACD needs a closed mesh")
    allowed=inspect.signature(coacd.run_coacd).parameters;bad=[k for k in coacd_settings if k not in allowed]
    if bad:raise ValueError(f"coacd.run_coacd does not accept {bad}; installed parameters: {list(allowed)}")
    settings={k:allowed[k].default for k in allowed if k!="mesh"};settings.update(coacd_settings)
    t0=time.perf_counter();parts=coacd.run_coacd(coacd.Mesh(v,F),**coacd_settings);seconds=time.perf_counter()-t0
    if len(parts)<2:raise ValueError(f"CoACD returned {len(parts)} part(s): a single convex part would be the filled cavity, not a tray")
    vol=lambda P,T:float(abs(np.einsum("ij,ij->i",P[T[:,0]],np.cross(P[T[:,1]],P[T[:,2]])).sum())/6)
    out_parts=[];stats=[]
    for P,T in parts:
        P=np.asarray(P,float);T=np.asarray(T,np.int64)
        if T.min()<0 or T.max()>=len(P):raise ValueError("CoACD face index out of range")
        out_parts.append(dict(vertices=P.tolist(),triangles=T.tolist()));stats.append(dict(vertices=int(len(P)),triangles=int(len(T)),volume_m3=vol(P,T),z_min=float(P[:,2].min()),z_max=float(P[:,2].max())))
    try:version=metadata.version("coacd")
    except metadata.PackageNotFoundError:version=getattr(coacd,"__version__",None)
    d=dict(schema=TRAY_COLLISION_SCHEMA,frame="native asset frame of the source mesh (metres), i.e. the frame of tray_world_from_tray in the staged observations; no floor shift",
        source=dict(mesh=str(mesh_path.resolve()),sha256=hashlib.sha256(src).hexdigest(),vertices=int(len(v)),triangles=int(len(F)),watertight=True,bbox_min=v.min(0).tolist(),bbox_max=v.max(0).tolist()),
        coacd=dict(version=version,settings=settings,requested=dict(coacd_settings),omp_num_threads=os.environ.get("OMP_NUM_THREADS"),seconds=seconds,generated=time.strftime("%Y-%m-%dT%H:%M:%S")),
        part_count=len(parts),part_stats=stats,total_part_volume_m3=float(sum(s["volume_m3"] for s in stats)),source_volume_m3=vol(v,F),
        note="one coal.Convex per part, one static geometry and one box-part collision pair each (SIMPLE: one contact patch per pair); never the hull of the whole tray",parts=out_parts)
    d["parts_sha256"]=parts_digest(d);out_path=Path(out_path);out_path.parent.mkdir(parents=True,exist_ok=True);out_path.write_text(json.dumps(d,separators=(",",":")));return d

_CONVEX_CACHE={}

def load_collision_parts(path):
    """Cached per process (absolute path -> immutable coal.Convex shapes + metadata; the simulator that uses them is rebuilt per rollout and never cached).
    Uses the installed coal API (StdVec_Vec3s / Transform3s in coal 3, the *3f names in hpp-fcl 2). No whole-mesh fallback."""
    key=str(Path(path).resolve())
    if key in _CONVEX_CACHE:return _CONVEX_CACHE[key]
    import time,coal
    t0=time.perf_counter();d=read_collision_parts(key);Vec=getattr(coal,"StdVec_Vec3s",None) or coal.StdVec_Vec3f;shapes=[]
    for part in d["parts"]:
        pts=Vec();tris=coal.StdVec_Triangle()
        for p in part["vertices"]:pts.append(np.asarray(p,float))
        for a,b,c in part["triangles"]:tris.append(coal.Triangle(int(a),int(b),int(c)))
        shapes.append(coal.Convex(pts,tris))
    _CONVEX_CACHE[key]=dict(shapes=shapes,path=key,sha256=d["parts_sha256"],source=d["source"]["mesh"],source_sha256=d["source"]["sha256"],count=len(shapes),
        vertices=int(sum(len(p["vertices"]) for p in d["parts"])),source_z_min=float(d["source"]["bbox_min"][2]),load_seconds=time.perf_counter()-t0);return _CONVEX_CACHE[key]

def tray_clearance(parts,r,Q,dims):
    """Signed distance (m) between the box at the relative pose (r, Q) in the asset frame and the nearest convex part: negative = deepest penetration.
    coal 3 reports penetration as negative distance. Also guards the box corners against starting below the tray underside; this is an initial-state admissibility check, not an added collision plane."""
    import coal
    Tf=getattr(coal,"Transform3s",None) or coal.Transform3f;box=coal.Box(*[float(x) for x in dims]);tb=Tf(np.asarray(Q,float),np.asarray(r,float));ti=Tf()
    req=coal.DistanceRequest();res=coal.DistanceResult()
    if hasattr(req,"enable_signed_distance"):req.enable_signed_distance=True
    best=np.inf
    for s in parts["shapes"]:res.clear();best=min(best,float(coal.distance(box,tb,s,ti,req,res)))
    # Keep candidate corners from starting below the tray underside (a finite shell also has a nonphysical below-tray side).
    if "source_z_min" in parts:best=min(best,float(box_corners(r,Q,dims)[:,2].min()-parts["source_z_min"]))
    return best
