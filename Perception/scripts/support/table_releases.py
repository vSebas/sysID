"""Two-view table-throw poses, conditional on the recorded stereo scale."""
import json,time,tempfile,shutil
from pathlib import Path
import cv2,numpy as np,torch,yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from support.calibration import capture_times,read_frame,load_cameras,epipolar,face_to_com
from support.tracking import segment,queries,track

ROOT=Path(__file__).resolve().parents[2]   # Perception/ (this file lives in Perception/scripts/support/)

def project(points,pose,K):
    xyz=points@pose[:3,:3].T+pose[:3,3]
    pixels=xyz@K.T
    return pixels[:,:2]/pixels[:,2,None],xyz[:,2]

def supported(obj,xy,visible):
    keep=visible&np.isfinite(xy).all(axis=1)
    if keep.sum()<8:return np.zeros(len(obj),bool)
    _,inliers=cv2.findHomography(obj[keep,:2],xy[keep],cv2.RANSAC,2.)
    result=np.zeros(len(obj),bool)
    if inliers is not None:result[np.flatnonzero(keep)[inliers.ravel()>0]]=True
    return result

def fit_stereo(obj,pixels,keep,K,T):
    if min(k.sum() for k in keep)<8:return None
    ok,rs,ts,*_=cv2.solvePnPGeneric(obj[keep[0]],pixels[0][keep[0]],K[0],None,flags=cv2.SOLVEPNP_IPPE)
    if not ok:return None
    def unpack(x):
        pose=np.eye(4);pose[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix();pose[:3,3]=x[3:]
        return pose
    def residual(x):
        pose=unpack(x)
        return np.concatenate([(project(obj[k],cam@pose,key)[0]-xy[k]).ravel()
            for xy,k,key,cam in zip(pixels,keep,K,[np.eye(4),T])])
    choices=[]
    for r,t in zip(rs,ts):
        fit=least_squares(residual,np.r_[r.ravel(),t.ravel()],loss="soft_l1",f_scale=1.5,max_nfev=80)
        pose=unpack(fit.x)
        if not fit.success or any(np.min(project(obj,cam@pose,key)[1])<=0 for cam,key in zip([np.eye(4),T],K)):continue
        choices.append((np.sum(np.log1p(residual(fit.x)**2)),pose))
    if not choices:return None
    pose=min(choices,key=lambda x:x[0])[1]
    error=[np.linalg.norm(project(obj,cam@pose,key)[0]-xy,axis=1) for xy,key,cam in zip(pixels,K,[np.eye(4),T])]
    return pose,error

def height_from_masks(face,pose,K,T,masks):
    heights=np.linspace(0,.05,101);scores=[]
    for height in heights:
        vertices=np.vstack([face,face+[0,0,height]])
        overlap=[]
        for camera,key,mask in zip([np.eye(4),T],K,masks):
            xy,_=project(vertices,camera@pose,key);raster=np.zeros(mask.shape,np.uint8)
            cv2.fillConvexPoly(raster,cv2.convexHull(np.rint(xy).astype(np.int32)),1)
            overlap.append(np.count_nonzero((raster>0)&mask)/max(np.count_nonzero((raster>0)|mask),1))
        scores.append(overlap)
    scores=np.array(scores);best=int(np.argmax(scores.mean(axis=1)))
    return float(heights[best]),heights,scores

def run_clip(cfg):
    out=ROOT/cfg["output"];out.mkdir(parents=True,exist_ok=True)
    frozen=out/"config.yaml"
    if frozen.exists() and yaml.safe_load(frozen.read_text())!=cfg:raise ValueError("Config changed; choose another output folder")
    cached=None
    if (out/"observations.npz").exists():
        with np.load(out/"observations.npz") as saved:cached={k:saved[k].copy() for k in saved.files}
    mask_cache={} if cached is None else {tuple(k):v for k,v in zip(cached.get("validation_mask_frame_camera",[]),cached.get("validation_masks",[]))}
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    started=time.perf_counter();torch.set_num_threads(4);torch.manual_seed(0);cv2.setRNGSeed(0)
    dataset=ROOT/cfg["dataset"];validation=json.loads((ROOT/cfg.get("calibration_file",cfg.get("calibration_report"))).read_text())
    camera=next(r for r in validation["rigid_box_holdout"] if r["intrinsics"]==cfg["intrinsics"])
    if "reference_corners" in cfg:reference={c+"_corners":cfg["reference_corners"][c] for c in ["top","side"]}
    else:reference=next(r for r in validation["sharp_face_alignment"] if r["frame"]==cfg["reference_frame"])
    cameras,_=load_cameras(dataset,cfg["intrinsics"]);K=[cameras[c]["K"] for c in ["top","side"]]
    T=np.eye(4);T[:3,:3]=camera["relative_R"];T[:3,3]=camera["relative_t"]
    L,W=camera["conditional_box_face_m"];face=np.array([[-L/2,-W/2,0],[L/2,-W/2,0],[L/2,W/2,0],[-L/2,W/2,0]])
    streams=[];masks=[];refcorners=[np.array(reference[c+"_corners"],np.float32) for c in ["top","side"]]
    for c,(name,corners) in enumerate(zip(["top","side"],refcorners)):
        times=capture_times(dataset,name);ids=np.arange(cfg["start"],min(cfg["end"],len(times)))
        ids=ids[np.r_[True,np.diff(times[ids])>0]];ref=int(np.flatnonzero(ids==cfg["reference_frame"])[0])
        images=np.stack([read_frame(dataset,name,int(i)) for i in ids])
        low=np.maximum(np.floor(corners.min(axis=0)-10),[0,0]);high=np.minimum(np.ceil(corners.max(axis=0)+15),[640,480])
        mask=cached["reference_masks"][c] if cached is not None else segment(images[ref],dict(cfg["segmentation"],box_xyxy=[*low.tolist(),*high.tolist()]));masks.append(mask)
        streams.append(dict(ids=ids,times=times[ids],images=images,reference=ref))
    if cfg.get("query_layout","features")=="grid":
        size=int(np.sqrt(cfg["max_points"]));u,v=np.meshgrid(np.linspace(.05,.95,size),np.linspace(.05,.95,size))
        obj=np.c_[(u.ravel()-.5)*L,(v.ravel()-.5)*W,np.zeros(u.size)]
        points=cv2.perspectiveTransform(obj[:,:2].astype(np.float32)[None],cv2.getPerspectiveTransform(face[:,:2].astype(np.float32),refcorners[0]))[0]
        pixel=np.rint(points).astype(int);inside=(pixel[:,0]>=0)&(pixel[:,0]<640)&(pixel[:,1]>=0)&(pixel[:,1]<480)
        inside[inside]=masks[0][pixel[inside,1],pixel[inside,0]]
        points,obj=points[inside],obj[inside]
    else:
        points,obj=queries(streams[0]["images"][streams[0]["reference"]],masks[0],refcorners[0],face,cfg["max_points"])
    side=cv2.perspectiveTransform(obj[:,:2].astype(np.float32)[None],
        cv2.getPerspectiveTransform(face[:,:2].astype(np.float32),refcorners[1]))[0]
    for name,s,query in zip(["top","side"],streams,[points,side]):
        print("Tracking",name,len(s["ids"]),"frames",len(query),"points",flush=True)
        if cached is None:
            s["xy"],s["visible"]=track(s["images"][:,:,:,::-1].copy(),query,"cuda",s["reference"])
        else:
            np.testing.assert_allclose(cached["object_points_m"],obj,atol=1e-8)
            np.testing.assert_array_equal(cached["frame_ids"] if name=="top" else cached["side_frame_ids"],s["ids"])
            s["xy"]=cached[name+"_pixels"];s["visible"]=cached[name+"_visible"]
        s["visible"] &= np.isfinite(s["xy"]).all(axis=2)&(s["xy"][:,:,0]>=0)&(s["xy"][:,:,0]<640)&(s["xy"][:,:,1]>=0)&(s["xy"][:,:,1]<480)
    a,b=streams;n=len(a["ids"]);poses=np.full((n,4,4),np.nan);valid=np.zeros(n,bool)
    rms=np.full((n,2),np.nan);epi=np.full(n,np.nan);counts=np.zeros((n,2),int);coverage=np.zeros((n,2))
    side_index=np.full(n,-1);side_bracket=np.full((n,2),-1);maxgap=.1
    sync=np.full(n,"unmatched",dtype="U24");nearest_offset=np.full(n,np.nan)
    relative_cameras={"top":dict(K=K[0],T_base_camera=np.eye(4)),"side":dict(K=K[1],T_base_camera=np.linalg.inv(T))}
    for i,t in enumerate(a["times"]):
        j=int(np.searchsorted(b["times"],t))
        nearest=int(np.argmin(abs(b["times"]-t)));nearest_offset[i]=b["times"][nearest]-t
        if 0<j<len(b["times"]) and b["times"][j]-b["times"][j-1]<=maxgap:
            fraction=(t-b["times"][j-1])/(b["times"][j]-b["times"][j-1])
            xy=(1-fraction)*b["xy"][j-1]+fraction*b["xy"][j]
            visible=b["visible"][j-1]&b["visible"][j];side_bracket[i]=[j-1,j];sync[i]="interpolated pixels"
        elif abs(nearest_offset[i])<=.010:
            xy=b["xy"][nearest];visible=b["visible"][nearest]
            side_bracket[i]=[nearest,nearest];sync[i]="nearby actual capture"
        else:continue
        side_index[i]=nearest
        pixels=[a["xy"][i],xy]
        keep=[supported(obj,pixels[0],a["visible"][i]),supported(obj,xy,visible)]
        fitted=fit_stereo(obj,pixels,keep,K,T)
        if fitted is None:continue
        pose,error=fitted
        # Refit after geometric outlier rejection; keep an independent epipolar diagnostic.
        keep=[k&(e<=cfg["max_reprojection_px"]) for k,e in zip(keep,error)]
        refined=fit_stereo(obj,pixels,keep,K,T)
        if refined is None:continue
        pose,error=refined;poses[i]=pose
        for c,k in enumerate(keep):
            counts[i,c]=int(k.sum());rms[i,c]=np.sqrt(np.mean(error[c][k]**2))
            coverage[i,c]=abs(cv2.contourArea(cv2.convexHull(obj[k,:2].astype(np.float32))))/(L*W)
        shared=keep[0]&keep[1]
        if shared.sum()>=8:epi[i]=np.median(epipolar(pixels[0][shared],pixels[1][shared],relative_cameras))
        valid[i]=bool(min(counts[i])>=8 and min(coverage[i])>=.3 and max(rms[i])<=cfg["max_reprojection_px"] and np.isfinite(epi[i]) and epi[i]<=cfg["max_epipolar_px"])
    reference_i=int(np.flatnonzero(a["ids"]==cfg["reference_frame"])[0])
    if np.isfinite(poses[reference_i]).all():height,heights,ious=height_from_masks(face,poses[reference_i],K,T,masks)
    else:height=0.;heights=np.linspace(0,.05,101);ious=np.full((101,2),np.nan)
    height=validation.get("box_height",{}).get("height_m",height)
    normal=np.mean([r["normal"] for r in camera["table_plane_consistency"]["poses"]],axis=0);normal/=np.linalg.norm(normal)
    top_origin=np.mean([r["position_top_camera_m"] for r in camera["table_plane_consistency"]["poses"]],axis=0)
    plane_origin=top_origin+height*normal;up=-normal
    x=np.array(cfg.get("table_x_axis",poses[reference_i,:3,0])).copy()
    if not np.isfinite(x).all():x=np.array([1.,0.,0.])
    x=x-up*np.dot(x,up);x/=np.linalg.norm(x);basis=np.column_stack([x,np.cross(up,x),up])
    table_positions=(poses[:,:3,3]-plane_origin)@basis;clearance=np.full(n,np.nan)
    vertices=np.vstack([face,face+[0,0,height]])
    for i in range(n):
        if np.isfinite(poses[i]).all():clearance[i]=np.min((vertices@poses[i,:3,:3].T+poses[i,:3,3]-plane_origin)@up)
    silhouette_checks=[];validation_masks=[];mask_labels=[]
    for frame in cfg.get("validation_frames",[]):
        found=np.flatnonzero(a["ids"]==frame)
        if not len(found):continue
        i=int(found[0])
        if not np.isfinite(poses[i]).all():continue
        j=int(np.argmin(abs(b["times"]-a["times"][i])))
        for c,stream_index in enumerate([i,j]):
            image=streams[c]["images"][stream_index]
            xy,_=project(vertices,([np.eye(4),T][c])@poses[i],K[c])
            low=np.maximum(np.floor(xy.min(axis=0)-8),[0,0]);high=np.minimum(np.ceil(xy.max(axis=0)+8),[640,480])
            mask=mask_cache.get((int(frame),c))
            if mask is None:mask=segment(image,dict(cfg["segmentation"],box_xyxy=[*low.tolist(),*high.tolist()]))
            raster=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(raster,cv2.convexHull(np.rint(xy).astype(np.int32)),1)
            iou=np.count_nonzero((raster>0)&mask)/max(np.count_nonzero((raster>0)|mask),1)
            silhouette_checks.append(dict(top_frame=int(frame),camera=["top","side"][c],image_frame=int(streams[c]["ids"][stream_index]),silhouette_iou=float(iou)))
            validation_masks.append(mask);mask_labels.append([int(frame),c])
    writer=cv2.VideoWriter(str(out/"overlay.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),1/np.median(np.diff(a["times"])),(1280,480))
    if not writer.isOpened():raise RuntimeError("Cannot open video output")
    edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i in range(n):
        j=side_index[i];j=int(np.argmin(abs(b["times"]-a["times"][i]))) if j<0 else j
        images=[a["images"][i].copy(),b["images"][j].copy()]
        for c,im in enumerate(images):
            if np.isfinite(poses[i]).all():
                xy,_=project(vertices,([np.eye(4),T][c])@poses[i],K[c])
                if np.isfinite(xy).all() and np.max(abs(xy))<10000:
                    for u,v in edges:cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),(0,220,0) if valid[i] else (0,0,255),1)
            cv2.putText(im,f"{['top','side'][c]} frame {[a['ids'][i],b['ids'][j]][c]} | {'accepted' if valid[i] else 'rejected'}",(8,22),0,.5,(0,255,255),1)
            cv2.putText(im,"Conditional scale | face origin | side image nearest capture",(8,45),0,.42,(0,255,255),1)
        writer.write(np.hstack(images))
    writer.release()
    orientations=np.full((n,4),np.nan);finite=np.isfinite(poses).all(axis=(1,2));orientations[finite]=Rotation.from_matrix(poses[finite,:3,:3]).as_quat()
    com=face_to_com(poses,height);com_positions_table=(com[:,:3,3]-plane_origin)@basis
    orientations_table=np.full_like(orientations,np.nan)
    if finite.any():orientations_table[finite]=Rotation.from_matrix(basis.T@poses[finite,:3,:3]).as_quat()
    np.savez(out/"observations.npz",frame_ids=a["ids"],capture_times_seconds=a["times"],times=a["times"]-a["times"][0],
        positions=poses[:,:3,3],orientations=orientations,poses_top_camera_face=poses,positions_table_face=table_positions,
        camera_intrinsics=np.array(K),side_from_top=T,box_dimensions_m=[L,W,height],
        positions_top_camera_com=com[:,:3,3],positions_table_com=com_positions_table,orientations_table=orientations_table,
        com_offset_face_m=[0,0,height/2],com_assumption="uniform_density_geometric_center",
        valid_pose=valid,reprojection_px=rms,epipolar_px=epi,inlier_count=counts,face_coverage=coverage,
        signed_bottom_clearance_m=clearance,object_points_m=obj,
        top_pixels=a["xy"],top_visible=a["visible"],side_pixels=b["xy"],side_visible=b["visible"],
        side_frame_ids=b["ids"],side_capture_times_seconds=b["times"],side_bracket_indices=side_bracket,synchronization=sync,side_nearest_offset_seconds=nearest_offset,
        reference_masks=np.array(masks),validation_masks=np.array(validation_masks),validation_mask_frame_camera=np.array(mask_labels),
        height_grid_m=heights,height_iou=ious,
        table_origin_top_camera=plane_origin,table_basis_top_camera=basis)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(10,10),constrained_layout=True);times=a["times"]-a["times"][0]
    for c,label in enumerate(["x","y","z"]):axes[0].plot(times,np.where(valid,com_positions_table[:,c]*100,np.nan),"o",label=label)
    axes[0].set_ylabel("Assumed COM position [cm]");axes[0].legend();axes[0].set_title("Accepted two-view poses | conditional scale | observed points only")
    angles=np.full(n,np.nan)
    if valid.any():
        angle_reference=reference_i if np.isfinite(poses[reference_i]).all() else int(np.flatnonzero(valid)[0])
        angles[valid]=np.rad2deg((Rotation.from_matrix(poses[angle_reference,:3,:3]).inv()*Rotation.from_matrix(poses[valid,:3,:3])).magnitude())
    axes[1].plot(times,angles,"o");axes[1].set_ylabel("Rotation from resting pose [deg]")
    for c,label in enumerate(["top","side"]):axes[2].plot(times,rms[:,c],".-",label=label)
    axes[2].plot(times,epi,".-",label="epipolar");axes[2].axhline(cfg["max_reprojection_px"],color="gray",ls="--");axes[2].set_ylabel("Pixel error");axes[2].legend()
    axes[3].plot(times,np.where(valid,clearance*1000,np.nan),"o");axes[3].axhline(0,color="gray",ls="--");axes[3].set_ylabel("Bottom / inferred plane [mm]");axes[3].set_xlabel("Seconds from clip start")
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/"trajectory.png",dpi=140);plt.close(fig)
    summary=dict(frames=n,accepted_frames=a["ids"][valid].tolist(),rejected_frames=a["ids"][~valid].tolist(),
        conditional_box_dimensions_m=[L,W,height],com_assumption="uniform_density_geometric_center",com_offset_face_m=[0,0,height/2],reference_mask_iou=ious[int(np.argmin(abs(heights-height)))].tolist(),
        table_plane="Estimated from two previously reconstructed resting face poses plus silhouette-derived height; not independently surveyed",
        pose_origin="printed top-face centre, not COM",orientation_convention="xyzw; object to top camera",
        scale_status=validation["scale_status"],metric_scale_independently_validated=False,ready_for_sysid=False,
        seconds=time.perf_counter()-started,points=len(obj),moving_silhouette_checks=silhouette_checks,
        synchronization=sync.tolist(),nearest_side_offset_ms=(1000*nearest_offset).tolist(),
        per_frame=[dict(frame=int(a["ids"][i]),accepted=bool(valid[i]),rms_px=rms[i].tolist(),epipolar_px=float(epi[i]),counts=counts[i].tolist(),coverage=coverage[i].tolist(),bottom_clearance_m=float(clearance[i])) for i in range(n)],
        note="Offline tracking; side pixels interpolated over capture gaps <=100ms, otherwise an actual nearest capture is allowed within10ms. Explicit offsets saved; the latter is approximate timing, not exposure synchronization. Overlay uses nearest side image. No friction model used to create poses.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps({k:summary[k] for k in ["frames","accepted_frames","rejected_frames","conditional_box_dimensions_m","reference_mask_iou","moving_silhouette_checks","seconds"]},indent=2),flush=True)




def run_all(cfg):
    out=ROOT/cfg["output"];out.mkdir(parents=True,exist_ok=True);cache=out/"cache";cache.mkdir(exist_ok=True)
    previous_summary=json.loads((out/"summary.json").read_text()) if (out/"summary.json").exists() else {}
    frozen=out/"config.yaml"
    if frozen.exists() and yaml.safe_load(frozen.read_text())!=cfg:raise ValueError("Batch config changed; choose a new output")
    frozen.write_text(yaml.safe_dump(cfg,sort_keys=False));started=time.perf_counter()
    dataset=ROOT/cfg["dataset"];top_times=capture_times(dataset,"top");side_times=capture_times(dataset,"side")
    ids=np.flatnonzero(np.r_[True,np.diff(top_times)>0]);lookup={int(f):i for i,f in enumerate(ids)};n=len(ids)
    poses=np.full((n,4,4),np.nan);positions=np.full((n,3),np.nan);orientations=np.full((n,4),np.nan)
    valid=np.zeros(n,bool);eligible=np.zeros(n,bool);labels=np.full(n,-1,int)
    errors=np.full((n,2),np.nan);epi=np.full(n,np.nan);clearance=np.full(n,np.nan);angles=np.full(n,np.nan)
    status=np.full(n,"outside reviewed throw windows",dtype="U64");reports=[];snapshot=None
    common={k:v for k,v in cfg.items() if k!="clips"}
    for number,clip in enumerate(cfg["clips"]):
        report={k:clip[k] for k in ["name","start","end","reference_frame","post_release"]}
        print("PROCESSING",clip["name"],clip["start"],clip["end"],flush=True)
        region=(ids>=clip["start"])&(ids<clip["end"]);labels[region]=number
        if clip.get("unavailable_reason"):
            report.update(accepted=0,moving=0,eligible=0,status=clip["unavailable_reason"])
            status[region]="no usable two-view reference";reports.append(report);continue
        path=cache/(clip["name"]+".npz")
        try:
            with tempfile.TemporaryDirectory(prefix="sia_run11_") as temporary:
                working=Path(temporary);options=dict(common,**clip,output=str(working))
                if path.exists():shutil.copyfile(path,working/"observations.npz")
                run_clip(options)
                with np.load(working/"observations.npz") as saved:data={k:saved[k].copy() for k in saved.files}
                summary=json.loads((working/"summary.json").read_text())
                np.savez_compressed(path,**data)
            indices=np.array([lookup[int(f)] for f in data["frame_ids"]])
            poses[indices]=data["poses_top_camera_face"];positions[indices]=data["positions_table_face"];orientations[indices]=data["orientations"]
            valid[indices]=data["valid_pose"];errors[indices]=data["reprojection_px"];epi[indices]=data["epipolar_px"];clearance[indices]=data["signed_bottom_clearance_m"]
            stage=(data["frame_ids"]>=clip["post_release"][0])&(data["frame_ids"]<clip["post_release"][1])
            eligible[indices]=data["valid_pose"]&stage
            for local,global_i in enumerate(indices):
                if data["valid_pose"][local]:status[global_i]="accepted geometric candidate"
                elif data["synchronization"][local]=="unmatched":status[global_i]="no usable timestamp association"
                elif not np.isfinite(data["positions"][local]).all():status[global_i]="insufficient tracks or stereo fit failed"
                elif min(data["face_coverage"][local])<.3:status[global_i]="insufficient face coverage"
                else:status[global_i]="cross-view error or shared-track gate failed"
            ref=np.flatnonzero(data["frame_ids"]==clip["reference_frame"]);reference=int(ref[0])
            if not np.isfinite(data["positions"][reference]).all() and data["valid_pose"].any():reference=int(np.flatnonzero(data["valid_pose"])[-1])
            local_angles=np.full(len(indices),np.nan);finite=np.isfinite(data["poses_top_camera_face"]).all(axis=(1,2))
            if finite.any() and finite[reference]:
                local_angles[finite]=np.rad2deg((Rotation.from_matrix(data["poses_top_camera_face"][reference,:3,:3]).inv()*Rotation.from_matrix(data["poses_top_camera_face"][finite,:3,:3])).magnitude())
            angles[indices]=local_angles
            moving=data["valid_pose"]&stage&((np.linalg.norm(data["positions_top_camera_com"]-data["positions_top_camera_com"][reference],axis=1)>.01)|(local_angles>5.))
            report.update(accepted=int(data["valid_pose"].sum()),accepted_frames=data["frame_ids"][data["valid_pose"]].tolist(),moving=int(moving.sum()),moving_frames=data["frame_ids"][moving].tolist(),eligible=int((data["valid_pose"]&stage).sum()),status="processed",reference_note=clip.get("reference_note",""),mask_checks=summary["moving_silhouette_checks"])
            snapshot=data
            print("COMPLETED",clip["name"],"accepted",report["accepted"],"moving",report["moving"],flush=True)
        except (ValueError,RuntimeError,cv2.error) as error:
            report.update(accepted=0,moving=0,eligible=0,status=str(error));status[region]="reference/tracking failed"
            print("FAILED",clip["name"],str(error),flush=True)
        reports.append(report)
    if snapshot is None:raise RuntimeError("No trajectory could be processed")
    K=snapshot["camera_intrinsics"];T=snapshot["side_from_top"];L,W,height=snapshot["box_dimensions_m"]
    face=np.array([[-L/2,-W/2,0],[L/2,-W/2,0],[L/2,W/2,0],[-L/2,W/2,0]]);vertices=np.vstack([face,face+[0,0,height]])
    com=face_to_com(poses,height);com_positions_table=(com[:,:3,3]-snapshot["table_origin_top_camera"])@snapshot["table_basis_top_camera"]
    finite=np.isfinite(poses).all(axis=(1,2));orientations_table=np.full_like(orientations,np.nan)
    if finite.any():orientations_table[finite]=Rotation.from_matrix(snapshot["table_basis_top_camera"].T@poses[finite,:3,:3]).as_quat()
    np.savez_compressed(out/"observations.npz",frame_ids=ids,capture_times_seconds=top_times[ids],times=top_times[ids]-top_times[ids[0]],
        positions_top_camera_face=poses[:,:3,3],positions_table_face=positions,orientations=orientations,poses_top_camera_face=poses,
        valid_pose=valid,post_release_candidate=eligible,throw_index=labels,status=status,reprojection_px=errors,epipolar_px=epi,
        signed_bottom_clearance_m=clearance,rotation_from_reference_deg=angles,camera_intrinsics=K,side_from_top=T,box_dimensions_m=[L,W,height],
        positions_top_camera_com=com[:,:3,3],positions_table_com=com_positions_table,orientations_table=orientations_table,
        com_offset_face_m=[0,0,height/2],com_assumption="uniform_density_geometric_center",
        table_origin_top_camera=snapshot["table_origin_top_camera"],table_basis_top_camera=snapshot["table_basis_top_camera"])
    top=cv2.VideoCapture(str(dataset/"top_color.mp4"));side=cv2.VideoCapture(str(dataset/"side_color.mp4"))
    side_images=[]
    while True:
        ok,im=side.read()
        if not ok:break
        side_images.append(im)
    side.release()
    fps=top.get(cv2.CAP_PROP_FPS);writer=cv2.VideoWriter(str(out/"overlay.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1280,480))
    if not writer.isOpened():raise RuntimeError("Cannot create full-run overlay")
    edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)];written=0
    for frame,t in enumerate(top_times):
        ok,image=top.read()
        if not ok:raise RuntimeError("Video ended before recorded timestamps")
        ix=int(np.searchsorted(top_times[ids],t));ix=min(ix,n-1)
        if top_times[ids[ix]]!=t:raise RuntimeError("Unexpected non-monotone capture time")
        nearest=int(np.argmin(abs(side_times-t)));pair=[image,side_images[nearest].copy()]
        name=cfg["clips"][labels[ix]]["name"] if labels[ix]>=0 else "between throws"
        repeated=frame!=ids[ix];color=(0,220,0) if valid[ix] and not repeated else (0,0,255)
        for c,im in enumerate(pair):
            if np.isfinite(poses[ix]).all():
                xy,depth=project(vertices,([np.eye(4),T][c])@poses[ix],K[c])
                if np.all(depth>0) and np.isfinite(xy).all() and np.max(abs(xy))<10000:
                    for u,v in edges:cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),color,1)
            message="repeated capture; not extra observation" if repeated else status[ix]
            cv2.putText(im,f"{['top','side'][c]} frame {[frame,nearest][c]} | {name}",(8,22),0,.5,(0,255,255),1)
            cv2.putText(im,str(message),(8,45),0,.43,(0,255,255),1)
            cv2.putText(im,"Conditional scale | " + ("post-release candidate" if eligible[ix] else "excluded from fitting window"),(8,67),0,.42,(0,255,255),1)
        writer.write(np.hstack(pair));written+=1
    writer.release();top.release()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(12,10),constrained_layout=True);times=top_times[ids]-top_times[ids[0]]
    for c,label in enumerate(["x","y","z"]):axes[0].plot(times,np.where(valid,com_positions_table[:,c]*100,np.nan),".",label=label)
    axes[0].set_ylabel("Assumed COM position [cm]");axes[0].legend();axes[0].set_title("All run11 throws | common camera, geometry and table frame")
    axes[1].plot(times,np.where(valid,angles,np.nan),".");axes[1].set_ylabel("Rotation from clip reference [deg]")
    for c,label in enumerate(["top","side"]):axes[2].plot(times,np.where(valid,errors[:,c],np.nan),".",label=label)
    axes[2].set_ylabel("Reprojection RMS [px]");axes[2].legend()
    axes[3].plot(times,np.where(valid,clearance*1000,np.nan),".");axes[3].axhline(0,color="gray",ls="--");axes[3].set_ylabel("Bottom / inferred plane [mm]");axes[3].set_xlabel("Capture time [s]")
    for ax in axes:
        for clip in cfg["clips"]:ax.axvspan(top_times[clip["post_release"][0]]-top_times[ids[0]],top_times[min(clip["post_release"][1],len(top_times)-1)]-top_times[ids[0]],alpha=.07,color="green")
        ax.grid(alpha=.2)
    fig.savefig(out/"trajectory.png",dpi=140);plt.close(fig)
    summary=dict(source_frames=len(top_times),distinct_top_captures=n,overlay_frames=written,overlay_nominal_fps=fps,
        accepted_poses=int(valid.sum()),post_release_candidates=int(eligible.sum()),throws=reports,conditional_box_dimensions_m=[L,W,height],com_assumption="uniform_density_geometric_center",com_offset_face_m=[0,0,height/2],
        seconds=time.perf_counter()-started,ready_for_sysid=False,
        note="All ten reviewed attempts included in the full video. Tracking uses independent per-throw references; gaps are not filled. Post-release windows are conservative visual annotations, not ground-truth release states or contact labels. More than1cm of assumed COM displacement or5deg from the clip reference defines descriptive non-rest candidates; this is not a velocity or contact estimate. Partial/occluded manual references are not independent calibration validation. Scale remains conditional on recorded stereo baseline.")
    summary["recommended_throws"]=cfg.get("recommended_throws",[])
    for key in ["motion_review","motion_review_candidates"]:
        if key in previous_summary:summary[key]=previous_summary[key]
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print("BATCH RESULT",json.dumps(summary),flush=True)

def main():
    cfg=yaml.safe_load((ROOT/"configs/table_releases.yaml").read_text())
    if "clips" in cfg:run_all(cfg)
    else:run_clip(cfg)

if __name__=="__main__":main()
