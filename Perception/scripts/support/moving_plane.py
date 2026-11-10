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

def fictitious_tau(mass,I,g_world,R,a0,omega,alpha,r,Q,u,w):
    """Body-frame generalised force [force, torque] making the relative motion in the tray frame equivalent to inertial Newton-Euler with
    gravity g_world (the simulator's own gravity must be zero). I = body inertia matrix about the COM in the body frame."""
    Om_t=R.T@omega;Al_t=R.T@alpha;vrel=Q@u
    f_t=mass*(R.T@g_world-R.T@a0-2*np.cross(Om_t,vrel)-np.cross(Al_t,r)-np.cross(Om_t,np.cross(Om_t,r)))
    Om=Q.T@Om_t;Al=Q.T@Al_t;wa=w+Om
    tau=-I@Al+I@np.cross(w,Om)-np.cross(wa,I@wa)+np.cross(w,I@w)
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
