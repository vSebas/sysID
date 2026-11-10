"""All-run camera audit: metadata, fixed-background stability, and stereo consistency on held-out correspondences.

Nothing here refits a calibration. Every number is a diagnostic of the recorded or refined models
against image evidence that was not used to produce them. A low background-alignment error only
shows that a camera did not move; it says nothing about stereo geometry or metric scale.

Exception: `camera_audit.py wrist` (wrist_audit) does fit one diagnostic candidate, a constant run11 wrist_from_top SE3 from
two resting poses, purely to size the recorded-chain error against held-out poses. It is written only into
results/all_runs/calibration_audit/wrist/{summary.json,overview.jpg}, is never promoted, and never touches assets/calibration.
"""
import json,time
from pathlib import Path
import cv2,h5py,numpy as np,yaml
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.spatial.transform import Rotation
from support.calibration import load_cameras,capture_times,epipolar
from support.tracking import FaceTracker

ROOT=Path(__file__).resolve().parents[2]   # Perception/ (this file lives in Perception/scripts/support/)
RUNS=[f"run{i}" for i in range(1,12)]
CAMERAS=("top","side")
# Frames whose resting poses entered the refined stereo fit or its reference geometry; not independent evidence.
FIT_INPUT_POSES={"run1":[(380,820)],"run11":[(80,100),(397,439)]}

def distinct_captures(dataset,camera):
    times=capture_times(dataset,camera);ids=np.flatnonzero(np.r_[True,np.diff(times)>0]);return ids,times

def read_samples(dataset,camera,wanted):
    """Sequential decode; returns the requested frame indices as a dict."""
    wanted=set(int(w) for w in wanted);cap=cv2.VideoCapture(str(dataset/f"{camera}_color.mp4"));frames={};index=0
    while wanted:
        ok,image=cap.read()
        if not ok:break
        if index in wanted:frames[index]=image;wanted.discard(index)
        index+=1
    cap.release()
    if wanted:raise ValueError(f"{dataset.name} {camera}: frames {sorted(wanted)[:5]} missing from video")
    return frames

def gray(image):return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

def static_model(frames):
    """Temporal median background plus a mask of pixels that ever moved during the sampled frames.

    Thresholds tolerate shadows cast on the cloth; occluders (robot, tray, people, objects) are excluded.
    """
    stack=np.stack([gray(f) for f in frames]);background=np.median(stack,axis=0).astype(np.uint8)
    moved=(np.abs(stack.astype(np.int16)-background.astype(np.int16))>28).mean(axis=0)
    activity=cv2.dilate((moved>.25).astype(np.uint8),np.ones((21,21),np.uint8))
    colour=np.median(np.stack(frames),axis=0).astype(np.uint8)
    return background,colour,activity==0

def frame_static_mask(image_gray,background,static):
    changed=cv2.dilate((cv2.absdiff(image_gray,background)>28).astype(np.uint8),np.ones((25,25),np.uint8))
    return static&(changed==0)

_SIFT=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.015,edgeThreshold=12)

def features(image_gray,mask):
    keys,desc=_SIFT.detectAndCompute(image_gray,(mask.astype(np.uint8)*255))
    if desc is None:return np.zeros((0,2)),None
    return np.array([k.pt for k in keys]),desc

def flow_correspondences(source,target,mask,maximum=1500):
    """Weak-texture static points (cloth wrinkles, curtain folds) tracked source->target with a forward-backward check.

    Small expected motion makes pyramidal LK far more productive than descriptor matching on these scenes.
    """
    points=cv2.goodFeaturesToTrack(source,maxCorners=maximum,qualityLevel=.004,minDistance=8,mask=mask.astype(np.uint8)*255,blockSize=5)
    if points is None or len(points)<6:return np.zeros((0,2)),np.zeros((0,2))
    options=dict(winSize=(21,21),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,1e-3))
    forward,ok,_=cv2.calcOpticalFlowPyrLK(source,target,points,None,**options)
    backward,ok2,_=cv2.calcOpticalFlowPyrLK(target,source,forward,None,**options)
    keep=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm(backward[:,0]-points[:,0],axis=1)<.5)
    keep&=(forward[:,0,0]>=0)&(forward[:,0,1]>=0)&(forward[:,0,0]<source.shape[1])&(forward[:,0,1]<source.shape[0])
    # Only points whose destination is also static background in the target frame.
    dest=np.rint(forward[keep,0]).astype(int);keep[np.flatnonzero(keep)[~mask[np.clip(dest[:,1],0,source.shape[0]-1),np.clip(dest[:,0],0,source.shape[1]-1)]]]=False
    return points[keep,0].astype(float),forward[keep,0].astype(float)

def mutual_matches(da,db,ratio=.75):
    if da is None or db is None or len(da)<2 or len(db)<2:return np.zeros((0,2),int)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    ab={m[0].queryIdx:m[0].trainIdx for m in matcher.knnMatch(da,db,k=2) if len(m)==2 and m[0].distance<ratio*m[1].distance}
    ba={m[0].queryIdx:m[0].trainIdx for m in matcher.knnMatch(db,da,k=2) if len(m)==2 and m[0].distance<ratio*m[1].distance}
    return np.array([(i,j) for i,j in ab.items() if ba.get(j)==i],int).reshape(-1,2)

def support(points,shape):
    """Spatial spread of a point set: hull area fraction and occupied image quadrants."""
    if len(points)<3:return dict(hull_fraction=0.,quadrants=0,count=int(len(points)))
    hull=cv2.convexHull(points.astype(np.float32));area=abs(cv2.contourArea(hull))/(shape[0]*shape[1])
    quadrants=len(set(zip((points[:,0]>shape[1]/2).tolist(),(points[:,1]>shape[0]/2).tolist())))
    return dict(hull_fraction=float(area),quadrants=int(quadrants),count=int(len(points)))

def alignment(a,b,shape,seed=0,threshold=1.5):
    """Rigid-plus-scale image alignment between matched point sets a->b with a disjoint held-out half.

    Raw displacement statistics use all matches without any model. The similarity fit uses only
    the fit half; its residuals are evaluated on the other half. Identity is the expectation for a fixed camera.
    """
    n=len(a);result=dict(matches=int(n))
    if n<6:result.update(status="insufficient matches",verdict="no evidence");return result
    d=b-a;result.update(raw_median_dx_dy_px=np.median(d,axis=0).tolist(),raw_median_displacement_px=float(np.median(np.linalg.norm(d,axis=1))))
    rng=np.random.default_rng(seed);order=rng.permutation(n);fit,held=order[:n//2],order[n//2:]
    M,inl=cv2.estimateAffinePartial2D(a[fit].astype(np.float32),b[fit].astype(np.float32),method=cv2.RANSAC,ransacReprojThreshold=threshold,confidence=.999,refineIters=20)
    if M is None:result.update(status="no consistent similarity",verdict="no evidence");return result
    scale=float(np.hypot(M[0,0],M[0,1]));angle=float(np.degrees(np.arctan2(M[1,0],M[0,0])))
    predicted=a[held]@M[:,:2].T+M[:,2];residual=np.linalg.norm(predicted-b[held],axis=1)
    consistent=residual<threshold
    centre=np.array([shape[1]/2,shape[0]/2]);centre_shift=float(np.linalg.norm(centre@M[:,:2].T+M[:,2]-centre))
    corners=np.array([[0,0],[shape[1],0],[0,shape[0]],[shape[1],shape[0]]],float)
    corner_shift=float(np.max(np.linalg.norm(corners@M[:,:2].T+M[:,2]-corners,axis=1)))
    inlier_points=np.vstack([a[fit][inl.ravel()>0],a[held][consistent]])
    result.update(status="fitted",fit_inliers=int(inl.sum()),fit_points=int(len(fit)),heldout_points=int(len(held)),
        heldout_median_residual_px=float(np.median(residual)),heldout_consistent_fraction=float(consistent.mean()),
        similarity=dict(dx_dy_px=M[:,2].tolist(),rotation_deg=angle,scale=scale,image_centre_shift_px=centre_shift,max_corner_shift_px=corner_shift),
        support=support(inlier_points,shape))
    s=result["support"]
    strong=s["quadrants"]>=3 and s["count"]>=20 and s["hull_fraction"]>=.15 and result["heldout_consistent_fraction"]>=.6
    if not strong:result["verdict"]="weak support"
    elif corner_shift<=1.5:result["verdict"]="stable (<=1.5 px over the image)"
    elif corner_shift<=4:result["verdict"]="small shift (1.5-4 px)"
    else:result["verdict"]="camera moved (>4 px)"
    return result

def draw_alignment(image,a,b,text,static=None):
    canvas=image.copy()
    if static is not None:canvas[~static]=(canvas[~static]*.45).astype(np.uint8)
    for p,q in zip(a,b):
        shift=np.linalg.norm(q-p);colour=(0,220,0) if shift<1.5 else (0,165,255) if shift<4 else (0,0,255)
        cv2.circle(canvas,tuple(np.rint(p).astype(int)),2,colour,-1)
        cv2.line(canvas,tuple(np.rint(p).astype(int)),tuple(np.rint(p+8*(q-p)).astype(int)),colour,1)
    cv2.putText(canvas,text,(6,16),0,.45,(0,255,255),1);return canvas

def within_run(dataset,camera,ids,times,n_background=36,n_checks=12):
    sample_ids=ids[np.linspace(0,len(ids)-1,n_background).astype(int)]
    check_ids=ids[np.linspace(0,len(ids)-1,n_checks+2).astype(int)[1:-1]]
    frames=read_samples(dataset,camera,np.union1d(sample_ids,check_ids))
    background,colour,static=static_model([frames[i] for i in sample_ids])
    kb,db=features(background,static);checks=[];tiles=[]
    for k,i in enumerate(check_ids):
        g=gray(frames[i]);mask=frame_static_mask(g,background,static);a,b=flow_correspondences(background,g,mask)
        rep=alignment(a,b,g.shape,seed=k);rep.update(frame=int(i),capture_time_s=float(times[i]-times[ids[0]]),segment=["beginning","middle","end"][min(3*k//n_checks,2)],static_fraction=float(mask.mean()))
        checks.append(rep)
        if k%(n_checks//3)==0:tiles.append(draw_alignment(frames[i],a,b,f"{dataset.name} {camera} f{i} {rep['verdict']}",mask))
    return dict(background=background,colour=colour,static=static,keypoints=kb,descriptors=db,checks=checks,tiles=tiles,shape=background.shape)

def between_runs(models,camera):
    out=[];tiles=[]
    names=list(models)
    for i,name in enumerate(names):
        for ref in ({names[0]} if i else set())|({names[i-1]} if i else set()):
            A,B=models[ref],models[name];a,b=flow_correspondences(A["background"],B["background"],A["static"]&B["static"])
            rep=alignment(a,b,A["shape"],seed=i);rep.update(reference=ref,run=name,camera=camera);out.append(rep)
            if ref==names[0]:tiles.append(draw_alignment(B["colour"],b,a,f"{name} vs {ref} {camera}: {rep['verdict']}",B["static"]))
    return out,tiles

def stereo_models(dataset,refined):
    cameras,calibration_id=load_cameras(dataset,"stream")
    original={c:dict(K=cameras[c]["K"],T_base_camera=cameras[c]["T_base_camera"]) for c in CAMERAS}
    T=np.eye(4);T[:3,:3]=refined["relative_R"];T[:3,3]=refined["relative_t"]
    refined_cams={"top":dict(K=cameras["top"]["K"],T_base_camera=np.eye(4)),"side":dict(K=cameras["side"]["K"],T_base_camera=np.linalg.inv(T))}
    return {"metadata_extrinsics":original,"refined_relative_pose":refined_cams},calibration_id

def epipolar_report(a,b,models):
    out={}
    for name,cams in models.items():
        if len(a)==0:out[name]=dict(points=0,status="no correspondences");continue
        e=epipolar(a,b,cams)
        out[name]=dict(points=int(len(e)),median_px=float(np.median(e)),p90_px=float(np.percentile(e,90)),within_2px=int((e<=2).sum()),within_5px=int((e<=5).sum()))
    return out

def cross_view_static(top,side,models):
    pairs=mutual_matches(top["descriptors"],side["descriptors"],ratio=.8)
    a=top["keypoints"][pairs[:,0]] if len(pairs) else np.zeros((0,2));b=side["keypoints"][pairs[:,1]] if len(pairs) else np.zeros((0,2))
    report=dict(tentative_static_matches=int(len(pairs)),epipolar=epipolar_report(a,b,models),
        note="Automatic wide-baseline matches between static backgrounds; unverified matches may be wrong. Review the overlay before reading residuals.")
    canvas=np.hstack([top["colour"],side["colour"]])
    e=epipolar(a,b,models["refined_relative_pose"]) if len(a) else np.zeros(0)
    for p,q,err in zip(a,b,e):
        colour=(0,220,0) if err<=2 else (0,165,255) if err<=5 else (0,0,255)
        cv2.line(canvas,tuple(np.rint(p).astype(int)),tuple(np.rint(q+[top["shape"][1],0]).astype(int)),colour,1)
    cv2.putText(canvas,f"static cross-view matches {len(pairs)} (colour: refined-model epipolar residual)",(6,16),0,.45,(0,255,255),1)
    return report,canvas

def face_trackers(reference):
    """Printed butter-box face templates from the run11 reference views used by the active calibration."""
    dataset=ROOT/"data/collection216/run11";frames={c:read_samples(dataset,c,[reference["frame"]])[reference["frame"]] for c in CAMERAS}
    return {c:FaceTracker(frames[c],reference[c+"_corners"]) for c in CAMERAS}

def face_cross_view(dataset,name,ids,times,trackers,models,n_checks=12):
    """Face correspondences at sampled frames: locate the printed face in each view, match texture, score epipolar residuals.

    Correspondences come from SIFT between the two face patches; the calibration is only evaluated, never fitted.
    Frames are evenly spaced, not rest-gated; each report carries the capture offset and a motion caveat.
    """
    check_ids=ids[np.linspace(0,len(ids)-1,n_checks+2).astype(int)[1:-1]];side_times=capture_times(dataset,"side")
    nearest={int(i):int(np.argmin(abs(side_times-times[i]))) for i in check_ids}
    frames={"top":read_samples(dataset,"top",check_ids),"side":read_samples(dataset,"side",list(nearest.values()))}
    reports=[];tiles=[]
    for i in check_ids:
        j=nearest[int(i)];located={};images={"top":frames["top"][i],"side":frames["side"][j]}
        for c in CAMERAS:
            found=trackers[c].locate(images[c],refine=True)
            if found is not None and found[1]["inliers"]>=10:located[c]=found
        rep=dict(top_frame=int(i),side_frame=j,capture_offset_ms=float(1000*abs(side_times[j]-times[i])),
            fit_input_pose=any(lo<=i<hi for lo,hi in FIT_INPUT_POSES.get(name,[])),
            caveat="Sampled frames are not gated for object rest; with the quoted capture offset a moving face adds residual unrelated to calibration.")
        if len(located)<2:rep.update(status="face not located in both views",located=list(located));reports.append(rep);continue
        patches={};keys={}
        for c in CAMERAS:
            H=located[c][0];patch=cv2.warpPerspective(images[c],np.linalg.inv(H),trackers[c].size)
            k,d=features(gray(patch),np.ones(patch.shape[:2],bool));patches[c]=(k,d,H)
        pairs=mutual_matches(patches["top"][1],patches["side"][1],ratio=.8)
        if len(pairs)<8:rep.update(status=f"only {len(pairs)} face texture matches",located=list(located));reports.append(rep);continue
        a=cv2.perspectiveTransform(patches["top"][0][pairs[:,0]][None].astype(np.float32),patches["top"][2])[0]
        b=cv2.perspectiveTransform(patches["side"][0][pairs[:,1]][None].astype(np.float32),patches["side"][2])[0]
        # Reject gross texture mismatches with a planar homography between the two image patches (no stereo model involved).
        _,inl=cv2.findHomography(a,b,cv2.RANSAC,3.);keep=inl.ravel()>0 if inl is not None else np.zeros(len(a),bool)
        if keep.sum()<8:rep.update(status="face texture matches not planar-consistent",located=list(located));reports.append(rep);continue
        a,b=a[keep],b[keep];rep.update(status="evaluated",correspondences=int(len(a)),epipolar=epipolar_report(a,b,models),
            located_inliers={c:located[c][1]["inliers"] for c in CAMERAS},
            face_motion_px=None)
        reports.append(rep)
        canvas=np.hstack([images["top"].copy(),images["side"].copy()]);e=epipolar(a,b,models["refined_relative_pose"])
        for p,q,err in zip(a,b,e):
            colour=(0,220,0) if err<=2 else (0,165,255) if err<=5 else (0,0,255)
            cv2.circle(canvas,tuple(np.rint(p).astype(int)),2,colour,-1);cv2.circle(canvas,tuple(np.rint(q+[640,0]).astype(int)),2,colour,-1)
        for c,off in zip(CAMERAS,(0,640)):
            poly=trackers[c].project(located[c][0])+[off,0];cv2.polylines(canvas,[np.rint(poly).astype(np.int32)],True,(255,200,0),1)
        med=rep["epipolar"]["refined_relative_pose"]["median_px"];med0=rep["epipolar"]["metadata_extrinsics"]["median_px"]
        cv2.putText(canvas,f"{name} top f{i} side f{j} | {len(a)} face pts | epipolar median refined {med:.2f}px, metadata {med0:.2f}px"+(" | fit-input pose" if rep["fit_input_pose"] else ""),(6,16),0,.42,(0,255,255),1)
        tiles.append(canvas)
    return reports,tiles

def metadata_summary(dataset):
    meta=yaml.safe_load((dataset/"metadata.yml").read_text());cal=meta["calibration"]
    with_times={c:capture_times(dataset,c) for c in CAMERAS}
    return dict(active_calibration_id=meta["active_calibration_id"],calibration_created_at=cal["created_at"],calibration_name=cal["name"],
        recorded_started_at=meta["started_at"],recorded_ended_at=meta["ended_at"],
        serials={c:meta["camera_info"][c]["serial"] for c in CAMERAS},
        stream_intrinsics={c:{k:meta["camera_info"][c]["color_intrinsics"][k] for k in ("fx","fy","ppx","ppy")}|dict(width=meta["camera_info"][c]["color_width"],height=meta["camera_info"][c]["color_height"]) for c in CAMERAS},
        calibration_intrinsics_K={c:cal["cameras"][c]["intrinsics"]["K"] for c in CAMERAS},
        calibration_resolution={c:[cal["cameras"][c]["intrinsics"]["width"],cal["cameras"][c]["intrinsics"]["height"]] for c in CAMERAS},
        anchor_pattern=cal["world_anchoring"]["anchor_pattern_id"],
        frames={c:int(len(with_times[c])) for c in CAMERAS},distinct_captures={c:int(len(np.unique(with_times[c]))) for c in CAMERAS},
        duration_s={c:float(with_times[c][-1]-with_times[c][0]) for c in CAMERAS},
        top_side_start_offset_ms=float(1000*(with_times["top"][0]-with_times["side"][0])))

def sheet(tiles,path,columns=3,width=640):
    if not tiles:return None
    tiles=[cv2.resize(t,(width,int(t.shape[0]*width/t.shape[1]))) for t in tiles]
    rows=[np.hstack(tiles[i:i+columns]+[np.zeros_like(tiles[0])]*(columns-len(tiles[i:i+columns]))) for i in range(0,len(tiles),columns)]
    cv2.imwrite(str(path),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,82]);return path.name

def classify(checks):
    """Only well-supported alignments count as evidence; weak or missing support is inconclusive, never a shift."""
    counts=dict(stable=0,small_shift=0,moved=0,inconclusive=0)
    for c in checks:
        v=c["verdict"]
        counts["stable" if v.startswith("stable") else "small_shift" if v.startswith("small") else "moved" if v.startswith("camera moved") else "inconclusive"]+=1
    n=len(checks)
    if counts["moved"]:status="shift evidence (>4 px)"
    elif counts["small_shift"]:status="small-shift evidence (1.5-4 px)"
    elif counts["stable"]>=max(3,n//2):status="stable"
    elif counts["stable"]:status="inconclusive (few supported checks, all stable)"
    else:status="inconclusive (insufficient static support)"
    return dict(status=status,**counts,checks=n)

def verdict_for_run(within,between,face):
    evaluated=[f for f in face if f["status"]=="evaluated"];independent=[f for f in evaluated if not f["fit_input_pose"]]
    def summary(items):
        if not items:return None
        return {m:dict(median_of_medians_px=float(np.median([f["epipolar"][m]["median_px"] for f in items])),frames=len(items)) for m in ("metadata_extrinsics","refined_relative_pose")}
    return dict(within_run_background={cam:classify(checks) for cam,checks in within.items()},
        between_run_verdicts={f"{b['camera']} vs {b['reference']}":b["verdict"] for b in between},
        face_stereo_all_frames=summary(evaluated),face_stereo_independent_frames=summary(independent),
        stereo_status=("independent face correspondences available (see sync/motion caveat per frame)" if independent else "evaluated poses overlap fit inputs" if evaluated else "no new cross-view face correspondences obtained" if face else "no textured object for a cross-view check"),
        metric_scale="not validated by this audit (epipolar residuals are scale-free)")

# ---------------- wrist-camera alignment diagnostic (`camera_audit.py wrist`) ----------------
WRIST_REFS=[39,90,125,165,215,260,295,340,375,410]   # run11 top frames: selected resting reference frames; no hardware sync with the wrist stream
WRIST_FIT_REFS=(90,295);WRIST_HOLDOUT_REFS=(375,410)
WRIST_SEED_RUNS=("run1","run2","run3","run4","run5")
YELLOW,RED,GREEN=(0,255,255),(0,0,255),(0,220,0)

def wrist_chain(dataset,rows=()):
    """Recorded top->wrist camera chain per hdf5 row: inv(base_from_ee @ ee_from_wrist) @ base_from_top, stream wrist intrinsics.

    obs.ee_matrix is stored row-major; the run is rejected if its translation column disagrees with obs.ee_position
    or if the wrist stream reports nonzero distortion (no distortion adapter here).
    """
    meta=yaml.safe_load((dataset/"metadata.yml").read_text());intr=meta["camera_info"]["wrist"]["color_intrinsics"];wrist=meta["calibration"]["wrist"]
    if np.any(np.asarray(intr["coeffs"])!=0):raise ValueError(f"{dataset.name}: nonzero wrist distortion coefficients {intr['coeffs']}")
    K=np.array([[intr["fx"],0,intr["ppx"]],[0,intr["fy"],intr["ppy"]],[0,0,1.]]);ee_from_wrist=np.asarray(wrist["cached_cam_to_ee"])
    cams,_=load_cameras(dataset,"stream")
    with h5py.File(dataset/"trajectory.hdf5") as f:ee=f["obs/ee_matrix"][:].reshape(-1,4,4);pos=f["obs/ee_position"][:]
    if not np.allclose(ee[:,:3,3],pos,atol=1e-6):raise ValueError(f"{dataset.name}: obs.ee_matrix row-major translation disagrees with obs.ee_position")
    angles=Rotation.from_matrix(ee[:,:3,:3]);angular_range=float(np.degrees(np.max((angles[0].inv()*angles).magnitude())))
    return dict(K=K,top=cams["top"],chains={int(r):np.linalg.inv(ee[r]@ee_from_wrist)@cams["top"]["T_base_camera"] for r in rows},
        ee_speed_m_per_row=np.r_[0,np.linalg.norm(np.diff(pos,axis=0),axis=1)],
        inventory=dict(calibration_id=meta["active_calibration_id"],calibration_created_at=meta["calibration"]["created_at"],
            cached_cam_to_ee_translation_m=ee_from_wrist[:3,3].tolist(),handeye_residual_mm=wrist["cached_residual_mm"],handeye_residual_deg=wrist["cached_residual_deg"],
            ee_matrix_row_major_matches_ee_position=True,ee_motion_range_m=np.ptp(pos,axis=0).tolist(),ee_angular_range_deg=angular_range,
            robot_static=bool(np.ptp(pos,axis=0).max()<1e-3 and angular_range<.1),wrist_stream_intrinsics={k:intr[k] for k in ("fx","fy","ppx","ppy")}))

def project_K(points,T,K):
    local=points@T[:3,:3].T+T[:3,3];pix=local@K.T;return pix[:,:2]/pix[:,2:],local[:,2]

def se3(v):T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(v[:3]).as_matrix();T[:3,3]=v[3:];return T

def locate_face(tracker,image):
    """Template location with explicit status: located / lost / clipped (polygon leaves the image). Corners in template order."""
    found=tracker.locate(image,refine=True)
    if found is None:return dict(status="lost: template not located")
    H,info=found;corners=tracker.project(H);rep=dict(H=H,corners=corners,inliers=info["inliers"],matches=info["matches"],correlation=info["correlation"])
    if info["inliers"]<10 or (info["correlation"] or 0)<.7:rep["status"]=f"lost: inliers {info['inliers']} (>=10 needed), correlation {info['correlation']} (>=0.7 needed)"
    elif np.any(corners<0) or np.any(corners[:,0]>image.shape[1]-1) or np.any(corners[:,1]>image.shape[0]-1):rep["status"]="clipped: face polygon leaves the image"
    else:rep["status"]="located"
    return rep

def located_summary(rep):return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in rep.items() if k!="H"}

REST_SHIFT_PX=2.

def neighbour_captures(ids,index):
    """Previous and next distinct captures of a frame index (repeated video frames with the same capture time are skipped)."""
    k=int(np.searchsorted(ids,index));return [int(ids[k+d]) for d in (-1,1) if 0<=k+d<len(ids)]

def local_motion(tracker,frames,neighbours,corners):
    """Image-stability heuristic: max corner displacement of the face located in neighbouring distinct captures.

    Only neighbours where the face is located count. Resting requires >=1 located neighbour and a shift <= REST_SHIFT_PX;
    it is an image heuristic, not a hardware-synchronised rest measurement.
    """
    shifts=[]
    for n in neighbours:
        rep=locate_face(tracker,frames[n]) if n in frames else {}
        if rep.get("status")=="located":shifts.append(float(np.linalg.norm(rep["corners"]-corners,axis=1).max()))
    return dict(heuristic="image stability of the located face in +-1 distinct captures",neighbours_checked=len(neighbours),neighbours_located=len(shifts),
        max_corner_shift_px=max(shifts) if shifts else None,resting=bool(shifts) and max(shifts)<=REST_SHIFT_PX)

def npz_face_corners(npz,frame):
    """Four physical face corners (L,W,0 plane) of the cached top-camera pose, in top-camera coordinates."""
    i=np.flatnonzero(npz["frame_ids"]==frame)
    if not len(i):return None,"frame absent from the textured face cache"
    if not npz["valid_pose"][i[0]]:return None,f"cached pose invalid: {npz['status'][i[0]]}"
    L,W,_=npz["box_dimensions_m"];pose=npz["poses_top_camera_face"][i[0]]
    local=np.array([[-L/2,-W/2,0],[L/2,-W/2,0],[L/2,W/2,0],[-L/2,W/2,0]]);return local@pose[:3,:3].T+pose[:3,3],"valid"

def order_corners(points,projected,observed):
    """Assign projected physical corners to template-located corners (toss references differ by the face's symmetry)."""
    cost=np.linalg.norm(projected[:,None]-observed[None],axis=2);r,c=linear_sum_assignment(cost);perm=np.empty(4,int);perm[c]=r
    return points[perm],float(np.sqrt(np.mean(cost[r,c]**2)))

def face_texture_pairs(tracker,a_image,a_H,b_image,b_H):
    """Image-plane correspondences between two located printed faces: SIFT between rectified patches, planar-consistency gate."""
    pts=[]
    for image,H in ((a_image,a_H),(b_image,b_H)):
        patch=cv2.warpPerspective(image,np.linalg.inv(H),tracker.size);k,d=features(gray(patch),np.ones(patch.shape[:2],bool));pts.append((k,d,H))
    pairs=mutual_matches(pts[0][1],pts[1][1],ratio=.8)
    if len(pairs)<8:return np.zeros((0,2)),np.zeros((0,2))
    a=cv2.perspectiveTransform(pts[0][0][pairs[:,0]][None].astype(np.float32),pts[0][2])[0];b=cv2.perspectiveTransform(pts[1][0][pairs[:,1]][None].astype(np.float32),pts[1][2])[0]
    _,inl=cv2.findHomography(a,b,cv2.RANSAC,3.);keep=inl.ravel()>0 if inl is not None else np.zeros(len(a),bool)
    return a[keep],b[keep]

def draw_poly(canvas,poly,colour,offset=(0,0)):cv2.polylines(canvas,[np.rint(np.asarray(poly)+offset).astype(np.int32)],True,colour,1)

def nearest_wrist(dataset,top_frames):
    """{top frame: (nearest distinct wrist capture index, wrist-minus-top capture offset ms)}."""
    tt=capture_times(dataset,"top");wids,wt=distinct_captures(dataset,"wrist");out={}
    for f in top_frames:j=int(wids[np.argmin(abs(wt[wids]-tt[f]))]);out[int(f)]=(j,float(1000*(wt[j]-tt[f])))
    return out

def wrist_run11(tracker,npz):
    """Independent face location in top and wrist at the reference frames, recorded-chain corner errors, and a held-out constant SE3 candidate."""
    dataset=ROOT/"data/collection216/run11";nearest=nearest_wrist(dataset,WRIST_REFS);chain=wrist_chain(dataset,[j for j,_ in nearest.values()]);K=chain["K"]
    tids,_=distinct_captures(dataset,"top");wids,_=distinct_captures(dataset,"wrist")
    tneigh={f:neighbour_captures(tids,f) for f in WRIST_REFS};wneigh={j:neighbour_captures(wids,j) for j,_ in nearest.values()}
    top_frames=read_samples(dataset,"top",[f for f in WRIST_REFS]+[n for v in tneigh.values() for n in v]);wrist_frames=read_samples(dataset,"wrist",[j for j,_ in nearest.values()]+[n for v in wneigh.values() for n in v])
    refs=[];eligible={}
    for f in WRIST_REFS:
        j,dt=nearest[f];top=locate_face(tracker,top_frames[f]);wr=locate_face(tracker,wrist_frames[j])
        rest={c:local_motion(tracker,fr,nb,r["corners"]) if r.get("status")=="located" else None for c,fr,nb,r in (("top",top_frames,tneigh[f],top),("wrist",wrist_frames,wneigh[j],wr))}
        rep=dict(top_frame=f,wrist_frame=j,capture_offset_ms=dt,split="fit" if f in WRIST_FIT_REFS else "holdout" if f in WRIST_HOLDOUT_REFS else "report only",
            top=located_summary(top),wrist=located_summary(wr),rest_check=rest)
        points,status=npz_face_corners(npz,f);rep["cached_top_pose"]=status;reasons=[]
        if points is not None and top["status"]=="located":
            projected,_=project_K(points,np.eye(4),chain["top"]["K"]);points,rms=order_corners(points,projected,top["corners"]);rep["top_corner_rms_px"]=rms
            if rms>4:reasons.append(f"top corner RMS {rms:.1f} px > 4 px")
            if wr["status"]=="located":
                predicted,depth=project_K(points,chain["chains"][j],K);err=np.linalg.norm(predicted-wr["corners"],axis=1)
                rep["recorded_chain"]=dict(corner_errors_px=err.tolist(),rms_px=float(np.sqrt(np.mean(err**2))),positive_depth=bool(np.all(depth>0)),projected_corners=predicted.tolist())
                if not rep["recorded_chain"]["positive_depth"]:reasons.append("recorded chain places face corners behind the wrist camera")
            else:reasons.append("wrist face "+wr["status"])
        else:reasons+=([] if points is not None else [status])+([] if top["status"]=="located" else ["top face "+top["status"]])
        for c in ("top","wrist"):
            if rest[c] is not None and not rest[c]["resting"]:reasons.append(f"{c} face not image-stable in neighbouring captures (shift {rest[c]['max_corner_shift_px']}, located neighbours {rest[c]['neighbours_located']})")
        rep["eligible"]=not reasons and "recorded_chain" in rep
        if reasons:rep["ineligible_because"]=reasons
        if rep["eligible"]:eligible[f]=(points,wr["corners"])
        rep["_images"]=(top_frames[f],wrist_frames[j],top,wr);refs.append(rep)
    fit_frames=[f for f in WRIST_FIT_REFS if f in eligible];holdout=[f for f in WRIST_HOLDOUT_REFS if f in eligible];candidate=dict(fit_frames=fit_frames,holdout_frames=holdout)
    T=None
    if len(fit_frames)!=2:candidate.update(status=f"not fitted: both training poses must be eligible, got {fit_frames}")
    else:
        X=np.vstack([eligible[f][0] for f in fit_frames]);U=np.vstack([eligible[f][1] for f in fit_frames])
        ok,rvec,tvec=cv2.solvePnP(X.astype(np.float64),U.astype(np.float64),K,None,flags=cv2.SOLVEPNP_SQPNP)
        if not ok:candidate.update(status="not fitted: PnP initialisation failed")
    if T is None and len(fit_frames)==2 and ok:
        residual=lambda v:(project_K(X,se3(v),K)[0]-U).ravel();v0=np.r_[rvec.ravel(),tvec.ravel()]
        sol=least_squares(residual,v0,loss="soft_l1",f_scale=2.);T=se3(sol.x);errors={}
        for f,(P,obs) in eligible.items():
            predicted,depth=project_K(P,T,K);e=np.linalg.norm(predicted-obs,axis=1)
            errors[f]=dict(split="fit" if f in fit_frames else "holdout" if f in holdout else "report only",corner_errors_px=e.tolist(),rms_px=float(np.sqrt(np.mean(e**2))),positive_depth=bool(np.all(depth>0)))
        fitted=bool(sol.success and np.isfinite(sol.x).all() and all(v["positive_depth"] for v in errors.values()))
        candidate.update(status="fitted (diagnostic only)" if fitted else "fit failed or non-positive depth; candidate not usable",
            wrist_from_top=T.tolist(),pnp_initial_rms_px=float(np.sqrt(np.mean(residual(v0)**2))),
            fit_rms_px=float(np.sqrt(np.mean(np.concatenate([np.square(errors[f]["corner_errors_px"]) for f in fit_frames])))),
            holdout_rms_px=float(np.sqrt(np.mean(np.concatenate([np.square(errors[f]["corner_errors_px"]) for f in holdout])))) if holdout else None,
            per_frame=errors,rotation_vs_recorded_deg={int(j):float(np.degrees(np.linalg.norm(Rotation.from_matrix((T@np.linalg.inv(chain["chains"][j]))[:3,:3]).as_rotvec()))) for j,_ in nearest.values()},
            translation_vs_recorded_m={int(j):float(np.linalg.norm(T[:3,3]-chain["chains"][j][:3,3])) for j,_ in nearest.values()},
            meaning="Constant run11 wrist_from_top fitted to two resting poses with robust reprojection of the cached top-camera 3D corners onto independently located wrist corners. "
                "Held-out frames are other resting poses of the same static robot configuration, not ground truth. It does not separate wrist hand-eye error from top-camera world anchoring, "
                "cannot transfer to runs with a moving robot, and its metric scale is conditional on the current box dimensions and the top-camera baseline.")
        if not fitted:T=None   # never drawn
    tiles=[]
    for rep in refs:
        top_img,wr_img,top,wr=rep.pop("_images");canvas=np.hstack([top_img.copy(),wr_img.copy()]);f=rep["top_frame"]
        if top.get("corners") is not None:draw_poly(canvas,top["corners"],YELLOW)
        if wr.get("corners") is not None:draw_poly(canvas,wr["corners"],YELLOW,(640,0))
        if "recorded_chain" in rep:draw_poly(canvas,rep["recorded_chain"]["projected_corners"],RED,(640,0))
        if T is not None and f in eligible:draw_poly(canvas,project_K(eligible[f][0],T,K)[0],GREEN,(640,0))
        text=f"run11 top f{f} wrist f{rep['wrist_frame']} dt {rep['capture_offset_ms']:+.1f}ms | {rep['split']} | top {top['status'].split(':')[0]} wrist {wr['status'].split(':')[0]}"
        if "recorded_chain" in rep:text+=f" | recorded {rep['recorded_chain']['rms_px']:.1f}px"
        if T is not None and f in eligible:text+=f" candidate {candidate['per_frame'][f]['rms_px']:.1f}px"
        cv2.putText(canvas,text,(6,16),0,.42,YELLOW,1);tiles.append(canvas)
    return dict(reference_frames=refs,candidate_wrist_from_top=candidate,chain=chain["inventory"]),tiles

def wrist_seed_runs(tracker,cfg):
    """Runs 1-5 at their configured top seed frame: locate the printed face in top and wrist; if both are found, score the recorded chain by epipolar residuals."""
    reports={};tiles=[]
    for name in WRIST_SEED_RUNS:
        dataset=ROOT/f"data/collection216/{name}";f=int(cfg["runs"][name]["seeds"]["top"][0]["frame"]);(j,dt),=nearest_wrist(dataset,[f]).values();chain=wrist_chain(dataset,[j])
        top_img=read_samples(dataset,"top",[f])[f];wr_img=read_samples(dataset,"wrist",[j])[j];top=locate_face(tracker,top_img);wr=locate_face(tracker,wr_img)
        rep=dict(top_frame=f,wrist_frame=j,capture_offset_ms=dt,top=located_summary(top),wrist=located_summary(wr),
            ee_speed_m_per_row_at_wrist_frame=float(chain["ee_speed_m_per_row"][j]),caveat="Moving robot: the chain uses the hdf5 row of the wrist frame; robot/camera timing is not hardware synchronised.")
        canvas=np.hstack([top_img.copy(),wr_img.copy()])
        for r,off in ((top,(0,0)),(wr,(640,0))):
            if r.get("corners") is not None:draw_poly(canvas,r["corners"],YELLOW,off)
        if top["status"]=="located" and wr["status"]=="located":
            a,b=face_texture_pairs(tracker,top_img,top["H"],wr_img,wr["H"]);a=np.vstack([top["corners"],a]);b=np.vstack([wr["corners"],b])
            cams={"top":dict(K=chain["top"]["K"],T_base_camera=np.eye(4)),"side":dict(K=chain["K"],T_base_camera=np.linalg.inv(chain["chains"][j]))}
            e=epipolar(a,b,cams);rep.update(status="evaluated",correspondences=int(len(a)),recorded_chain_epipolar=dict(median_px=float(np.median(e)),p90_px=float(np.percentile(e,90)),corner_px=e[:4].tolist()),
                note="Epipolar residuals only (no 3D fit here); scale-free, so they constrain relative rotation and baseline direction only.")
            for p,q,err in zip(a,b,e):
                colour=GREEN if err<=2 else (0,165,255) if err<=5 else RED;cv2.circle(canvas,tuple(np.rint(p).astype(int)),2,colour,-1);cv2.circle(canvas,tuple(np.rint(q+[640,0]).astype(int)),2,colour,-1)
            text=f"{name} top f{f} wrist f{j} dt {dt:+.1f}ms | {len(a)} pts | recorded-chain epipolar median {np.median(e):.1f}px"
        else:rep.update(status="inconclusive: printed face not located in both views");text=f"{name} top f{f} wrist f{j} | top {top['status'].split(':')[0]} wrist {wr['status'].split(':')[0]} | inconclusive"
        cv2.putText(canvas,text,(6,16),0,.42,YELLOW,1);tiles.append(canvas);reports[name]=rep
    return reports,tiles

def wrist_audit():
    out=ROOT/"results/all_runs/calibration_audit/wrist";out.mkdir(parents=True,exist_ok=True);started=time.perf_counter();cv2.setRNGSeed(0)
    refined=json.loads((ROOT/"assets/collection216/calibration.json").read_text());tracker=face_trackers(refined["sharp_face_alignment"][0])["top"]
    cfg=yaml.safe_load((ROOT/"configs/all_runs.yaml").read_text());npz=np.load(ROOT/cfg["runs"]["run11"]["textured_face_cache"])
    inventory={}
    for name in RUNS:
        dataset=ROOT/f"data/collection216/{name}";chain=wrist_chain(dataset);times={c:capture_times(dataset,c) for c in ("top","wrist")};wids,_=distinct_captures(dataset,"wrist")
        inventory[name]=dict(chain["inventory"],wrist_frames=int(len(times["wrist"])),wrist_distinct_captures=int(len(wids)),wrist_duration_s=float(times["wrist"][-1]-times["wrist"][0]),
            wrist_minus_top_start_ms=float(1000*(times["wrist"][0]-times["top"][0])),ee_matrix_rows=int(len(chain["ee_speed_m_per_row"])))
    print("WRIST run11",flush=True);run11,tiles=wrist_run11(tracker,npz)
    print("WRIST seed runs",flush=True);seeds,seed_tiles=wrist_seed_runs(tracker,cfg)
    summary=dict(scope="Wrist-camera alignment diagnostic (not a calibration update): printed-face template from run11 top f90 (calibration.json sharp_face_alignment) located independently in top and wrist images; "
            "recorded chain inv(base_from_ee @ ee_from_wrist) @ base_from_top with cached_cam_to_ee and stream wrist intrinsics; run11 cached top-camera face poses from "+cfg["runs"]["run11"]["textured_face_cache"],
        caveats=["Reference frames are selected resting frames; top and wrist streams are not hardware synchronised (capture offsets reported; +-1 frame rest check where the face is located).",
            "Recorded-chain and candidate errors are image-plane corner errors against template-located corners, not ground-truth accuracy.",
            "The candidate transform is a diagnostic only: not promoted, not written to assets/, not applicable to runs with a moving robot; it does not identify whether the wrist hand-eye or the top-camera world anchoring is at fault.",
            "Metric scale is conditional on the current box dimensions and the recorded top/side baseline.",
            "Lost (template not located / weak match) and clipped (polygon leaves the image) faces are reported separately and excluded; no success is inferred from them."],
        wrist_metadata_inventory=inventory,run11=run11,seed_runs=seeds,overview="overview.jpg (observed yellow, recorded chain red, candidate green)",seconds=time.perf_counter()-started)
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item() if isinstance(o,np.generic) else str(o)))
    sheet(tiles+seed_tiles,out/"overview.jpg",columns=2,width=1280)
    c=run11["candidate_wrist_from_top"];print(json.dumps(dict(candidate_status=c["status"],fit_frames=c["fit_frames"],holdout_frames=c["holdout_frames"],fit_rms_px=c.get("fit_rms_px"),holdout_rms_px=c.get("holdout_rms_px"),
        seed_runs={k:v["status"] for k,v in seeds.items()},seconds=round(summary["seconds"],1)),indent=1))

def main():
    import sys
    if sys.argv[1:2]==["wrist"]:return wrist_audit()
    runs=sys.argv[1].split(",") if len(sys.argv)>1 else RUNS
    out=ROOT/"results/all_runs/calibration_audit";out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    cv2.setRNGSeed(0);refined=json.loads((ROOT/"assets/collection216/calibration.json").read_text())
    camera=next(r for r in refined["rigid_box_holdout"] if r["intrinsics"]=="stream")
    trackers=face_trackers(refined["sharp_face_alignment"][0])
    models={c:{} for c in CAMERAS};per_run={}
    for name in runs:
        dataset=ROOT/f"data/collection216/{name}";print("AUDIT",name,flush=True)
        meta=metadata_summary(dataset);stereo,_=stereo_models(dataset,camera);within={};tiles=[]
        ids={};times={}
        for c in CAMERAS:
            ids[c],times[c]=distinct_captures(dataset,c);m=within_run(dataset,c,ids[c],times[c]);models[c][name]=m;within[c]=m["checks"];tiles+=m["tiles"]
        face,face_tiles=face_cross_view(dataset,name,ids["top"],times["top"],trackers,stereo) if name in ("run1","run2","run3","run4","run5","run11") else ([],[])
        static_report,static_canvas=cross_view_static(models["top"][name],models["side"][name],stereo)
        per_run[name]=dict(metadata=meta,within_run_background=within,cross_view_static=static_report,box_face_cross_view=face,
            sheets=dict(within=sheet(tiles,out/f"{name}_background_checks.jpg"),face=sheet(face_tiles,out/f"{name}_face_stereo.jpg",columns=2,width=1280),
                static_cross_view=sheet([static_canvas],out/f"{name}_static_cross_view.jpg",columns=1,width=1280)))
    between={c:between_runs(models[c],c) for c in CAMERAS}
    for c in CAMERAS:sheet(between[c][1],out/f"between_runs_{c}.jpg")
    RUNS[:]=runs
    previous=json.loads((ROOT/refined["source_report"]).read_text()) if (ROOT/refined["source_report"]).exists() else {}
    holdout=next((r for r in previous.get("rigid_box_holdout",[]) if r["intrinsics"]=="stream"),{})
    summary=dict(audit_scope=f"{len(runs)} collection216 runs audited: {runs}; stream intrinsics; metadata extrinsics versus the refined relative pose from assets/collection216/calibration.json",
        previous_evidence=dict(source=refined["source_report"],
            heldout_visual_corner_checks=[c for c in holdout.get("checks",[]) if not c.get("training")],
            fixed_camera_table_checks=previous.get("fixed_camera_table_checks"),
            note="Earlier diagnostics on image-derived (correlated, partly manual) box corners from run1/run11. Held-out from the camera refit but not independent metric truth; reproduced here for reference, not as new passes."),
        metadata_consistency=dict(calibration_ids=sorted({per_run[r]["metadata"]["active_calibration_id"] for r in RUNS}),
            calibration_created_at=sorted({per_run[r]["metadata"]["calibration_created_at"] for r in RUNS}),
            recording_window=[per_run[RUNS[0]]["metadata"]["recorded_started_at"],per_run[RUNS[-1]]["metadata"]["recorded_ended_at"]],
            identical_stream_intrinsics=len({json.dumps(per_run[r]["metadata"]["stream_intrinsics"],sort_keys=True) for r in RUNS})==1,
            identical_serials=len({json.dumps(per_run[r]["metadata"]["serials"],sort_keys=True) for r in RUNS})==1,
            refined_vs_metadata_relative_rotation_deg=holdout.get("relative_rotation_adjustment_deg"),
            note="One calibration set, recorded about a month before these runs, is attached to every run. The refined relative pose differs from it by the quoted rotation; which one is physically right is not decided by metadata."),
        runs={r:dict(verdict=verdict_for_run(per_run[r]["within_run_background"],[b for c in CAMERAS for b in between[c][0] if b["run"]==r],per_run[r]["box_face_cross_view"]),
                     cross_view_static_matches=per_run[r]["cross_view_static"]["tentative_static_matches"],diagnostics=f"{r}.json",sheets=per_run[r]["sheets"]) for r in RUNS},
        between_runs={c:between[c][0] for c in CAMERAS},
        reading_guide=["within_run_background: per-camera similarity alignment of static-background features against the run's own temporal-median background; held-out half residuals; identity expected.",
            "between_runs: the same test between run backgrounds (each run versus run1 and versus the previous run). Weak support means too few well-spread static features, not stability.",
            "box_face_cross_view: SIFT correspondences between the printed box face seen by both cameras, scored against each stereo model. Frames marked fit_input_pose share a resting pose with the refined fit's inputs.",
            "Epipolar residuals constrain relative rotation and baseline direction only. Baseline length and all metric dimensions remain conditional on the recorded 0.8019 m value."],
        seconds=time.perf_counter()-started)
    for r in RUNS:(out/f"{r}.json").write_text(json.dumps(per_run[r],indent=1,default=float))
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float))
    print(json.dumps({r:summary["runs"][r]["verdict"] for r in RUNS},indent=1,default=float));print("seconds",round(summary["seconds"],1))

if __name__=="__main__":main()
