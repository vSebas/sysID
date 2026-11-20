"""Moving support plane for scripts/video_sysid.py (support.kind moving_plane): tray kinematics from pose samples and the equivalent
rotating / accelerating-frame dynamics for native SIMPLE stepping.

Frames. world = robot base (z up). Plane (tray) frame = the floor plane under the box, z = 0 on the floor; R(t), p(t) = world_from_tray rotation /
origin; omega, alpha = tray angular velocity and acceleration in WORLD coordinates; v0, a0 = origin velocity / acceleration in world coordinates.
The relative box state that SIMPLE integrates is r (position in the tray frame), Q (body -> tray rotation) and the relative twist [u, w] in the
BODY frame (free-flyer convention). The plane stays at z = 0; gravity, the frame acceleration and the Coriolis / Euler / centrifugal terms enter
as the body-frame generalised force tau = [force, torque] of the free-flyer joint at every step:
  force  = m Q^T [ R^T g - R^T a0 - 2 Om_t x (Q u) - Al_t x r - Om_t x (Om_t x r) ],   Om_t = R^T omega,  Al_t = R^T alpha
  torque = -I Al + I (w x Om) - (w + Om) x I (w + Om) + w x (I w),                        Om = Q^T Om_t,   Al = Q^T Al_t
which is the exact rigid-body Newton-Euler system rewritten for the relative twist (omega_abs = w + Om in body coordinates, d(Om)/dt = Al - w x Om;
the simulator integrates I dw/dt = tau - w x I w and m (du/dt + w x u) = f). Contact forces depend on relative velocities only, so Coulomb
friction is unchanged. Units: metres, seconds, radians.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,RotationSpline

def inv(T):M=np.eye(4);M[:3,:3]=T[:3,:3].T;M[:3,3]=-T[:3,:3].T@T[:3,3];return M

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
