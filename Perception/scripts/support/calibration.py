"""Recorded camera models, capture times and provisional two-view face geometry."""
from pathlib import Path
import cv2
import h5py
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def load_cameras(dataset, mode="stream"):
    meta=yaml.safe_load((Path(dataset)/"metadata.yml").read_text())
    anchor=meta["calibration"]["world_anchoring"]
    cameras={}
    for name in ("top","side"):
        info=meta["camera_info"][name];intr=info["color_intrinsics"]
        if np.any(np.asarray(intr["coeffs"])!=0):
            raise ValueError("Nonzero inverse-Brown distortion needs an explicit camera-model adapter")
        K=np.array([[intr["fx"],0,intr["ppx"]],[0,intr["fy"],intr["ppy"]],[0,0,1.]])
        if mode=="scaled_calibration":
            original=meta["calibration"]["cameras"][name]["intrinsics"]
            K=np.diag([info["color_width"]/original["width"],info["color_height"]/original["height"],1.])@np.array(original["K"])
        elif mode!="stream":raise ValueError("Unknown intrinsic model")
        observation=next(x for x in meta["calibration"]["cameras"][name]["observations"] if x["pattern_id"]==anchor["anchor_pattern_id"])
        T=np.asarray(anchor["anchor_to_base"])@np.linalg.inv(observation["pattern_to_camera"])
        cameras[name]=dict(K=K,T_base_camera=T,width=info["color_width"],height=info["color_height"])
    return cameras,meta["active_calibration_id"]


def capture_times(dataset,camera):
    with h5py.File(Path(dataset)/"trajectory.hdf5") as f:
        return f[f"timestamps/cam_{camera}_color_hw_ts"][:]/1000.


def read_frame(dataset,camera,index):
    cap=cv2.VideoCapture(str(Path(dataset)/f"{camera}_color.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=cap.read();cap.release()
    if not ok:raise ValueError(f"Cannot decode {camera} frame {index}")
    return image


def project(points,camera):
    pose=np.linalg.inv(camera["T_base_camera"])
    local=points@pose[:3,:3].T+pose[:3,3]
    pixels=local@camera["K"].T
    return pixels[:,:2]/pixels[:,2:],local[:,2]


def face_geometry(dataset,options,cameras):
    pixels=[np.asarray(options[f"{name}_corners"],dtype=float) for name in ("top","side")]
    if any(x.shape!=(4,2) for x in pixels):raise ValueError("Four corresponding top-face corners per view are required")
    Ps=[cameras[name]["K"]@np.linalg.inv(cameras[name]["T_base_camera"])[:3] for name in ("top","side")]
    points=cv2.triangulatePoints(Ps[0],Ps[1],pixels[0].T,pixels[1].T)
    points=(points[:3]/points[3]).T
    residual=[];positive=True
    for name,xy in zip(("top","side"),pixels):
        prediction,depth=project(points,cameras[name]);residual.append(np.linalg.norm(prediction-xy,axis=1))
        positive=positive and bool(np.all(depth>0))
    # Rectangular face: orthogonalize averaged edge directions; retain raw diagnostics.
    vx=.5*((points[1]-points[0])+(points[2]-points[3]))
    vy=.5*((points[3]-points[0])+(points[2]-points[1]))
    length=np.linalg.norm(vx);width=np.linalg.norm(vy);ex=vx/length
    ey=vy-ex*np.dot(vy,ex);ey/=np.linalg.norm(ey);R=np.column_stack((ex,ey,np.cross(ex,ey)))
    object_points=np.array([[-length/2,-width/2,0],[length/2,-width/2,0],[length/2,width/2,0],[-length/2,width/2,0]])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=points.mean(axis=0)
    # Jointly fit the rectangular face to both views; camera calibration stays fixed.
    def rectangle(values):
        local=object_points.copy();local[:,0]*=np.exp(values[6]);local[:,1]*=np.exp(values[7])
        rotation=Rotation.from_rotvec(values[:3]).as_matrix()@R
        return local@rotation.T+T[:3,3]+values[3:6]
    def rectangle_residual(values):
        return np.concatenate([(project(rectangle(values),cameras[name])[0]-xy).ravel()
            for name,xy in zip(("top","side"),pixels)])
    initial_rectangle_error=float(np.linalg.norm(rectangle_residual(np.zeros(8)).reshape(-1,2),axis=1).max())
    fit=least_squares(rectangle_residual,np.zeros(8),method="lm",max_nfev=100)
    if not fit.success or not np.isfinite(fit.x).all():raise ValueError("Two-view rectangular-face fit failed")
    rectangle_errors=np.linalg.norm(rectangle_residual(fit.x).reshape(-1,2),axis=1)
    length*=np.exp(fit.x[6]);width*=np.exp(fit.x[7])
    object_points[:,0]*=np.exp(fit.x[6]);object_points[:,1]*=np.exp(fit.x[7])
    T[:3,:3]=Rotation.from_rotvec(fit.x[:3]).as_matrix()@R;T[:3,3]+=fit.x[3:6]
    a=capture_times(dataset,"top")[options["top_frame"]];b=capture_times(dataset,"side")[options["side_frame"]]
    maximum=float(max(np.max(v) for v in residual));rectangle_max=float(max(rectangle_errors));dt=1000*abs(a-b)
    valid=positive and max(maximum,rectangle_max)<=options["max_reference_reprojection_px"] and dt<=options["max_reference_time_offset_ms"]
    diagnostics=dict(intrinsics=options["intrinsics"],face_length_m=float(length),face_width_m=float(width),height_m=None,
        maximum_corner_reprojection_px=maximum,maximum_rectangle_reprojection_px=rectangle_max,
        initial_rectangle_reprojection_px=initial_rectangle_error,rectangle_rms_reprojection_px=float(np.sqrt(np.mean(rectangle_errors**2))),
        reference_camera_time_offset_ms=float(dt),positive_depth=positive,calibration_consistent=bool(valid),
        edge_lengths_m=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1).tolist(),
        origin="visible top-face centre; not centre of mass",geometry_status="provisional: visual corners and camera calibration need independent validation")
    return object_points,T,diagnostics


def epipolar(a,b,cameras):
    first,second=cameras["top"],cameras["side"]
    T=np.linalg.inv(second["T_base_camera"])@first["T_base_camera"];t=T[:3,3]
    skew=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
    F=np.linalg.inv(second["K"]).T@skew@T[:3,:3]@np.linalg.inv(first["K"])
    ah=np.c_[a,np.ones(len(a))];bh=np.c_[b,np.ones(len(b))]
    lb=ah@F.T;la=bh@F
    error=np.abs(np.sum(bh*lb,axis=1))
    return .5*error*(1/np.linalg.norm(la[:,:2],axis=1)+1/np.linalg.norm(lb[:,:2],axis=1))

def face_to_com(poses,height):
    """Uniform-density cuboid: local +z points into the box from its tracked face."""
    result=np.array(poses,copy=True)
    result[..., :3,3]+=height/2*result[..., :3,2]
    return result
