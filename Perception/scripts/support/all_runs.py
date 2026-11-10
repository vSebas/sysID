"""All-run object tracking: SAM2 silhouettes per view and silhouette-fitted primitive poses where observable.

Usage (from Perception/): PYTHONPATH=scripts .venv/bin/python -m support.all_runs [run1,run9,...]   (default: every run in configs/all_runs.yaml)

Per run and camera the full video is processed in bounded SAM2 windows with resumable, fingerprinted caches.
Every window is conditioned on the camera's first configured seed (its exact image plus its box/clicks, decoded
once), on the neighbouring window's boundary mask when that mask is usable, and on every seed inside the window,
so each prompt belongs to the exact image it annotates and a lost object can be re-acquired from its reference
appearance. The reference frame is conditioning memory only; it is never stored as a later observation. No point
tracker is used in this path. 3D poses come from fitting the configured
primitive (box or cylinder) to both silhouettes under the recorded stereo model; the reported position is the
primitive's geometric centre (COM only under the explicit uniform-density assumption). Orientation is only as
observable as the primitive's symmetry allows and is flagged accordingly. Dimensions of non-box objects are
fitted only from a complete, unclipped two-view rest silhouette; otherwise 3D geometry is reported unavailable
and the run keeps its 2D masks. Nothing is interpolated or smoothed; rejected frames keep a reason string.
"""
import gc,hashlib,json,os,sys,tempfile,time
os.environ.setdefault("TQDM_DISABLE","1");os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
from pathlib import Path
import cv2,numpy as np,torch,yaml
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from support.calibration import capture_times,load_cameras

ROOT=Path(__file__).resolve().parents[2]   # Perception/ (this file lives in Perception/scripts/support/)
CAMERAS=("top","side");W,H=640,480
ALGORITHM="sam2-anchor-carry-v5"   # bump when the mask pipeline changes; invalidates window caches (v5: the first seed's image+prompt conditions every window; empty anchors no longer skip SAM2)

# ----------------------------------------------------------------------------- video and models
def distinct(dataset,camera):
    times=capture_times(dataset,camera);ids=np.flatnonzero(np.r_[True,np.diff(times)>0]);return ids,times

class Video:
    """Sequential decoder with random access to distinct captures; keeps only the current window in memory."""
    def __init__(self,path):self.cap=cv2.VideoCapture(str(path));self.index=0
    def frames(self,ids):
        ids=[int(i) for i in ids];out=[];
        if ids and ids[0]<self.index:self.cap.set(cv2.CAP_PROP_POS_FRAMES,ids[0]);self.index=ids[0]
        for i in ids:
            while self.index<i:
                if not self.cap.grab():raise ValueError("Video ended early")
                self.index+=1
            ok,image=self.cap.read();self.index+=1
            if not ok:raise ValueError(f"Cannot decode frame {i}")
            out.append(image)
        return out
    def close(self):self.cap.release()

class Models:
    def __init__(self,cfg):
        from sam2.build_sam import build_sam2_video_predictor
        self.sam=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",str(ROOT/cfg["segmentation"]["checkpoint"]),device="cuda")
        self.offload_from=int(cfg["segmentation"].get("offload_state_from_frames",32))
        # Native autocast dtype: BF16 only where the GPU supports it in hardware (RTX 2060, capability 7.5, does not; emulated BF16 is several times slower than FP16).
        self.dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    def masks(self,images,prompts=(),seed_mask=None,seed_index=0,seed_box=None):
        """Register every prompt on the exact image it annotates, then propagate over the given images.

        prompts: list of dicts with 'index' into images and a 'box' [x0,y0,x1,y1] and/or 'positive'/'negative' click lists [[x,y],...].
        seed_mask: optional carried mask annotating images[seed_index] (anchor frame). seed_box: legacy single box at seed_index.
        All prompt frames are conditioning frames of the same object and all of them stay in memory for every propagated frame;
        prompt frames keep the mask predicted from their own prompt. Propagation runs forward from the first prompt frame
        when frames follow it and backward from the first prompt frame when frames precede it."""
        prompts=[dict(p) for p in prompts]
        if seed_box is not None:prompts.append(dict(index=seed_index,box=seed_box))
        indices=[int(p["index"]) for p in prompts]+([int(seed_index)] if seed_mask is not None else [])
        if not indices:raise ValueError("SAM2 needs at least one prompt or a carried mask")
        if len(set(indices))!=len(indices):raise ValueError(f"repeated prompt frame indices {sorted(indices)}")
        if min(indices)<0 or max(indices)>=len(images):raise ValueError(f"prompt index outside the {len(images)} given images: {sorted(indices)}")
        first=min(indices)
        with tempfile.TemporaryDirectory(prefix="sia_sam2_") as folder:
            for k,im in enumerate(images):cv2.imwrite(f"{folder}/{k:05d}.jpg",im,[cv2.IMWRITE_JPEG_QUALITY,95])
            offload=len(images)>=self.offload_from
            with torch.inference_mode(),torch.autocast("cuda",dtype=self.dtype):
                state=self.sam.init_state(video_path=folder,offload_video_to_cpu=True,offload_state_to_cpu=offload)
                out=np.zeros((len(images),H,W),bool)
                if seed_mask is not None:
                    _,_,logits=self.sam.add_new_mask(state,int(seed_index),1,torch.from_numpy(np.ascontiguousarray(seed_mask,dtype=bool)));out[int(seed_index)]=(logits[0,0]>0).cpu().numpy()
                for p in prompts:
                    pos=[list(map(float,c)) for c in (p.get("positive") or [])];neg=[list(map(float,c)) for c in (p.get("negative") or [])];clicks=pos+neg
                    points=np.array(clicks,dtype=np.float32).reshape(-1,2) if clicks else None;labels=np.array([1]*len(pos)+[0]*len(neg),dtype=np.int32) if clicks else None
                    box=None if p.get("box") is None else np.array(p["box"],dtype=np.float32).reshape(4)
                    if box is None and not pos:raise ValueError(f"prompt at index {p['index']} needs a box or a positive click")
                    _,_,logits=self.sam.add_new_points_or_box(state,int(p["index"]),1,points=points,labels=labels,box=box)
                    out[int(p["index"])]=(logits[0,0]>0).cpu().numpy()   # prompt frames come from the prompt itself: with a single image neither propagation loop runs
                if first<len(images)-1:
                    for idx,_,logits in self.sam.propagate_in_video(state,start_frame_idx=first):out[idx]=(logits[0,0]>0).cpu().numpy()
                if first>0:
                    for idx,_,logits in self.sam.propagate_in_video(state,start_frame_idx=first,reverse=True):out[idx]=(logits[0,0]>0).cpu().numpy()
                self.sam.reset_state(state)
            del state
        gc.collect();torch.cuda.empty_cache();return out

def pack(masks):return np.packbits(masks.reshape(len(masks),-1),axis=1)
def unpack(bits,n):return np.unpackbits(bits,axis=1,count=H*W).reshape(n,H,W).astype(bool)

def seed_prompts(seeds):
    """Normalise the seed list of one camera: {video frame: dict(box, positive, negative)}. Each seed needs a distinct
    frame and a box or at least one positive click; clicks are [[x,y],...] pixel coordinates in that frame."""
    out={}
    for s in seeds:
        frame=int(s["frame"]);box=s.get("box");pos=s.get("positive") or [];neg=s.get("negative") or []
        if frame in out:raise ValueError(f"seed frame {frame} listed twice; merge its prompts into one entry")
        if box is not None and len(box)!=4:raise ValueError(f"seed frame {frame}: box must be [x0,y0,x1,y1]")
        if any(len(c)!=2 for c in [*pos,*neg]):raise ValueError(f"seed frame {frame}: clicks must be [x,y] pairs")
        if box is None and not pos:raise ValueError(f"seed frame {frame}: needs a box or at least one positive click")
        out[frame]=dict(box=None if box is None else [float(v) for v in box],positive=[[float(x),float(y)] for x,y in pos],negative=[[float(x),float(y)] for x,y in neg])
    if not out:raise ValueError("no seeds configured")
    return out

def fingerprint(cfg,run,name):
    """Cache key over everything that changes the masks: algorithm version, every prompt (frame, box, clicks), window size, checkpoint, gates used by carry."""
    prompts=[dict(frame=f,**p) for f,p in sorted(seed_prompts(run["seeds"][name]).items())]
    key=dict(algorithm=ALGORITHM,seeds=prompts,window=cfg["window_frames"],checkpoint=cfg["segmentation"]["checkpoint"],min_mask_px=cfg["gates"]["min_mask_px"])
    return hashlib.sha1(json.dumps(key,sort_keys=True).encode()).hexdigest()[:10]

def segment_camera(cfg,run,name,dataset,out,models):
    """Windowed SAM2 masks for one camera. Each window's SAM2 context is, in capture order, the union of: the reference
    frame (the camera's first configured seed, decoded once, always registered with its own box/clicks), the anchor frame
    shared with the already-processed neighbour when its carried mask is usable, and the window frames themselves, each
    seed among them registered as a prompt on its own exact image. A frame that is both anchor and seed is conditioned
    by its manual prompt, not by the carried mask. Only the window frames' masks are stored; the reference and anchor are
    conditioning memory, not observations. Backward windows are anchored at the first seed window, never at the video end."""
    ids,times=distinct(dataset,name);cache=out/"cache";cache.mkdir(parents=True,exist_ok=True);video=Video(dataset/f"{name}_color.mp4")
    seeds=seed_prompts(run["seeds"][name]);n=len(ids);size=cfg["window_frames"];fp=fingerprint(cfg,run,name);known=set(int(f) for f in ids)
    missing=[f for f in seeds if f not in known]
    if missing:raise ValueError(f"{name} seed frames {missing} are not distinct captures of this video; prompts are never attached to a different image")
    masks=np.zeros((n,H,W),bool);log=[];edge={}   # edge[frame index] = mask of a processed window's boundary frame
    reference=min(seeds);start_index=int(np.searchsorted(ids,reference));ref_image=video.frames([reference])[0]   # decoded once, reused by every window
    order=[(s,min(s+size,n)) for s in range(start_index,n,size)]+[(max(s-size,0),s) for s in range(start_index,0,-size)]
    for lo,hi in order:
        forward=lo>=start_index;path=cache/f"{name}_{fp}_w{lo:05d}_{hi:05d}.npz";wids=ids[lo:hi]
        if path.exists():
            with np.load(path) as d:m=unpack(d["masks"],hi-lo);status=str(d["status"])
            masks[lo:hi]=m;edge[lo]=m[0];edge[hi-1]=m[-1];log.append(dict(window=[int(lo),int(hi)],status=status,cached=True));continue
        anchor=lo-1 if forward else hi   # index whose mask is known from the neighbouring window (absent for the first seed window)
        carried=edge.get(anchor);anchor_frame=int(ids[anchor]) if 0<=anchor<n else None
        if carried is not None and carried.sum()<cfg["gates"]["min_mask_px"]:carried=None
        context=sorted({*map(int,wids),reference,*([anchor_frame] if carried is not None else [])})   # chronological, duplicates merged
        at={f:k for k,f in enumerate(context)};decoded=iter(video.frames([f for f in context if f!=reference]))
        images=[ref_image if f==reference else next(decoded) for f in context]
        prompts=[dict(seeds[f],index=at[f]) for f in context if f in seeds]   # reference, in-window corrections, and a seeded anchor
        use_mask=carried is not None and anchor_frame not in seeds   # a seeded anchor keeps its manual prompt instead of the carried mask
        m=models.masks(images,prompts=prompts,seed_mask=carried if use_mask else None,seed_index=at[anchor_frame] if use_mask else 0)[[at[int(f)] for f in wids]]
        corrections=[f for f in context if f in seeds and f!=reference]
        status=f"reference prompt at frame {reference}"+(" inside window" if lo<=start_index<hi else "")
        if corrections:status+=f"; correction prompt(s) at frame(s) {corrections}"
        if use_mask:status+=f"; carried through anchor frame {anchor_frame}"
        elif carried is not None:status+=f"; anchor frame {anchor_frame} conditioned by its own prompt"
        elif anchor_frame is not None and anchor in edge:status+="; empty anchor mask: attempting recovery from reference appearance"
        masks[lo:hi]=m;edge[lo]=m[0];edge[hi-1]=m[-1]
        np.savez_compressed(path,masks=pack(m),status=status,frame_ids=wids,algorithm=ALGORITHM)
        log.append(dict(window=[int(lo),int(hi)],status=status,cached=False));print(f"  {name} window {lo}-{hi}: {status}",flush=True)
    video.close();return dict(ids=ids,times=times[ids],masks=masks,windows=log)

# ----------------------------------------------------------------------------- primitives and silhouette fit
def body_points(shape,dims):
    if shape=="box":
        l,w,h=dims;return np.array([[x,y,z] for x in (-l/2,l/2) for y in (-w/2,w/2) for z in (-h/2,h/2)])
    r,h=dims;a=np.linspace(0,2*np.pi,24,endpoint=False)
    ring=np.c_[r*np.cos(a),r*np.sin(a),np.zeros(24)];return np.vstack([ring-[0,0,h/2],ring+[0,0,h/2]])

def project(points,pose,K):
    xyz=points@pose[:3,:3].T+pose[:3,3];px=xyz@K.T;return px[:,:2]/px[:,2,None],xyz[:,2]

def iou(points,pose,K,mask_small,scale):
    xy,depth=project(points,pose,K)
    if np.any(depth<=0) or not np.isfinite(xy).all() or np.max(abs(xy))>1e4:return 0.
    raster=np.zeros(mask_small.shape,np.uint8);cv2.fillConvexPoly(raster,cv2.convexHull(np.rint(xy*scale).astype(np.int32)),1)
    inter=np.count_nonzero((raster>0)&mask_small);union=np.count_nonzero((raster>0)|mask_small)
    return inter/union if union else 0.

def unpack_pose(x):
    T=np.eye(4);T[:3,:3]=Rotation.from_rotvec(x[3:6]).as_matrix();T[:3,3]=x[:3];return T

def fit_pose(points,masks_small,K,cams,scale,x0,maxfev,fit_dims=None,shape=None):
    """Maximise mean silhouette IoU across views. Optional joint dimension fit (cube: 1 log-scale, cylinder: 2)."""
    def cost(x):
        pts=points
        if fit_dims=="cube":pts=body_points(shape,np.exp(x[6])*np.ones(3))
        elif fit_dims=="cylinder":pts=body_points(shape,np.exp(x[6:8]))
        pose=unpack_pose(x);return 1-np.mean([iou(pts,c@pose,k,m,scale) for c,k,m in zip(cams,K,masks_small)])
    res=minimize(cost,x0,method="Powell",options=dict(maxfev=maxfev,xtol=1e-4,ftol=1e-5))
    return res.x,1-res.fun

def centroid_ray_init(masks,K,T):
    """Initial position guess only: triangulate the two silhouette centroids. Not a measurement of any material point."""
    cents=[]
    for m in masks:
        ys,xs=np.nonzero(m)
        if len(xs)==0:return None
        cents.append([xs.mean(),ys.mean()])
    P1=K[0]@np.eye(4)[:3];P2=K[1]@T[:3]
    X=cv2.triangulatePoints(P1,P2,np.array(cents[0],float).reshape(2,1),np.array(cents[1],float).reshape(2,1));X=(X[:3]/X[3]).ravel()
    return X if X[2]>0 else None

def rotation_candidates(up):
    """Body z along the table normal, several yaws, plus axis-horizontal variants for lying cylinders/boxes."""
    z=up/np.linalg.norm(up);x=np.cross(z,[0,1,0]);x/=np.linalg.norm(x);y=np.cross(z,x);base=np.column_stack([x,y,z])
    out=[]
    for yaw in np.deg2rad([0,30,60,90,120,150]):out.append(base@Rotation.from_euler("z",yaw).as_matrix())
    for yaw in np.deg2rad([0,45,90,135]):out.append(base@Rotation.from_euler("z",yaw).as_matrix()@Rotation.from_euler("x",np.pi/2).as_matrix())
    return out

def small(mask,scale):return cv2.resize(mask.astype(np.uint8),None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)>0

def touches_border(mask,px):return bool(mask[:px].any() or mask[-px:].any() or mask[:,:px].any() or mask[:,-px:].any())

def solidity(mask):
    """Mask area over its convex-hull area; a clipped or occluded convex primitive silhouette falls well below 1."""
    ys,xs=np.nonzero(mask)
    if len(xs)<3:return 0.
    hull=cv2.contourArea(cv2.convexHull(np.c_[xs,ys].astype(np.int32)));return float(len(xs)/hull) if hull>0 else 0.

def reference_ok(masks,offset,speed,g):
    """A geometry reference needs complete, unclipped silhouettes in both views, synchronous or at rest."""
    if min(int(m.sum()) for m in masks)<g["min_mask_px"]:return "silhouette missing in a view"
    if any(touches_border(m,g["border_px"]) for m in masks):return "silhouette clipped by the image border"
    if min(solidity(m) for m in masks)<g["min_reference_solidity"]:return "silhouette not convex-complete (occlusion or fragmentation)"
    if abs(offset)*1000>g["max_capture_offset_ms"] and not (np.isfinite(speed) and speed<=g["rest_speed_px_per_frame"]):return "views not synchronous while moving"
    return None

# ----------------------------------------------------------------------------- per-run pipeline
def process_run(cfg,name,models):
    run=cfg["runs"][name];obj=cfg["objects"][run["object"]];dataset=ROOT/cfg["dataset_root"]/name;out=ROOT/cfg["output_root"]/name;out.mkdir(parents=True,exist_ok=True)
    local={k:v for k,v in cfg.items() if k!="runs"}|dict(run=run,algorithm=ALGORITHM);(out/"config.yaml").write_text(yaml.safe_dump(local,sort_keys=False))
    started=time.perf_counter();print("RUN",name,run["object"],run["support"],flush=True)
    calib=json.loads((ROOT/cfg["calibration_file"]).read_text());cam=next(r for r in calib["rigid_box_holdout"] if r["intrinsics"]==cfg["intrinsics"])
    cameras,_=load_cameras(dataset,cfg["intrinsics"]);K=[cameras[c]["K"] for c in CAMERAS];T=np.eye(4);T[:3,:3]=cam["relative_R"];T[:3,3]=cam["relative_t"];cams=[np.eye(4),T]
    normal=np.mean([p["normal"] for p in cam["table_plane_consistency"]["poses"]],axis=0);normal/=np.linalg.norm(normal);up=-normal
    streams={c:segment_camera(cfg,run,c,dataset,out,models) for c in CAMERAS}
    a,b=streams["top"],streams["side"];n=len(a["ids"]);g=cfg["gates"];scale=cfg["render_scale"]
    # Per-frame view association and 2D descriptors (always available, independent of 3D).
    side_index=np.array([int(np.argmin(abs(b["times"]-t))) for t in a["times"]]);offset=b["times"][side_index]-a["times"]
    area=np.array([[int(a["masks"][i].sum()),int(b["masks"][side_index[i]].sum())] for i in range(n)])
    cents=np.full((n,2),np.nan)
    for i in range(n):
        ys,xs=np.nonzero(a["masks"][i])
        if len(xs):cents[i]=[xs.mean(),ys.mean()]
    speed=np.r_[np.nan,np.linalg.norm(np.diff(cents,axis=0),axis=1)]
    def pair(i):return [a["masks"][i],b["masks"][side_index[i]]]
    # Geometry (conditional on the recorded baseline): fixed for the box, fitted from a gated rest reference otherwise.
    shape=obj["shape"];dims=list(obj["dimensions_m"]);dims_note="configured";geometry_report=None;geometry_status="configured dimensions"
    if obj.get("fit_dimensions"):
        gf=int(run["geometry_frame"]);i0=int(np.flatnonzero(a["ids"]==gf)[0]);chosen=None;reasons={}
        rest=lambda i:np.all(np.nan_to_num(speed[max(i-2,0):i+3],nan=np.inf)<=g["rest_speed_px_per_frame"])
        for i in sorted(range(n),key=lambda i:abs(i-i0)):   # configured frame first, then nearest alternatives at rest
            if abs(i-i0)>g["reference_search_frames"]:break
            why=reference_ok(pair(i),offset[i],speed[i],g) or (None if (i==i0 or rest(i)) else "object not at rest")
            if why is None:chosen=i;break
            reasons.setdefault(why,0);reasons[why]+=1
        if chosen is None:
            dims=None;geometry_status="unavailable: no complete two-view rest silhouette near the configured reference";dims_note=geometry_status
            geometry_report=dict(configured_frame=gf,rejections=reasons,note="dimensions not inferred from clipped or occluded reference masks; 2D masks only")
        else:
            m=pair(chosen);ms=[small(x,scale) for x in m];X=centroid_ray_init(m,K,T);best=None
            for R in rotation_candidates(up):
                x0=np.r_[X,Rotation.from_matrix(R).as_rotvec(),np.log(dims[:1] if obj["fit_dimensions"]=="cube" else dims[:2])]
                x,score=fit_pose(body_points(shape,dims),ms,K,cams,scale,x0,cfg["fit"]["restart_maxfev"],fit_dims=obj["fit_dimensions"],shape=shape)
                if best is None or score>best[1]:best=(x,score)
            fitted=(np.exp(best[0][6])*np.ones(3)).tolist() if obj["fit_dimensions"]=="cube" else np.exp(best[0][6:8]).tolist()
            if best[1]<g["min_reference_iou"]:
                dims=None;geometry_status=f"unavailable: reference silhouette fit IoU {best[1]:.2f} below {g['min_reference_iou']}";dims_note=geometry_status
                geometry_report=dict(configured_frame=gf,used_frame=int(a["ids"][chosen]),mean_iou=float(best[1]),rejected_dimensions_m=fitted,rejections=reasons)
            else:
                dims=fitted;geometry_status="fitted from gated two-view rest silhouette"
                dims_note=f"fitted from silhouettes at top frame {int(a['ids'][chosen])} (mean IoU {best[1]:.3f}); conditional on recorded baseline and primitive approximation"
                geometry_report=dict(configured_frame=gf,used_frame=int(a["ids"][chosen]),mean_iou=float(best[1]),dimensions_m=dims,solidity=[solidity(x) for x in m],rejections=reasons,note=dims_note)
        print(f"  geometry: {geometry_status}",flush=True)
    poses=np.full((n,4,4),np.nan);ious=np.full((n,2),np.nan);valid=np.zeros(n,bool);status=np.full(n,"",dtype="U96")
    if dims is None:status[:]="3D geometry unavailable; 2D masks only"
    else:
        points=body_points(shape,dims);previous=None;last_fit=-10;f=cfg["fit"]
        for i in range(n):
            m=pair(i)
            if min(area[i])<g["min_mask_px"]:status[i]="no silhouette in both views";continue
            border=any(touches_border(x,g["border_px"]) for x in m);ms=[small(x,scale) for x in m]
            X=centroid_ray_init(m,K,T)
            def restarts():
                if X is None:return None
                best=None
                for R in rotation_candidates(up):
                    x,score=fit_pose(points,ms,K,cams,scale,np.r_[X,Rotation.from_matrix(R).as_rotvec()],f["restart_maxfev"])
                    if best is None or score>best[1]:best=(x,score)
                return best
            best=None
            if previous is not None:
                x0=previous.copy()
                if i-last_fit>1 and X is not None:x0[:3]=X   # after a gap, re-centre translation; keep the last orientation
                best=fit_pose(points,ms,K,cams,scale,x0,f["track_maxfev"])
                if best[1]<f["restart_below_mean_iou"]:   # continuation failed: one full restart set
                    alt=restarts()
                    if alt is not None and alt[1]>best[1]:best=alt
            else:best=restarts()
            if best is None:status[i]="centroid rays do not triangulate";continue
            pose=unpack_pose(best[0]);poses[i]=pose;ious[i]=[iou(points,c@pose,k,mm,scale) for c,k,mm in zip(cams,K,ms)]
            previous=best[0] if best[1]>=f["keep_previous_mean_iou"] else None;last_fit=i
            async_motion=abs(offset[i])*1000>g["max_capture_offset_ms"] and (np.isnan(speed[i]) or speed[i]>g["rest_speed_px_per_frame"])
            if ious[i,0]<g["min_iou"]["top"] or ious[i,1]<g["min_iou"]["side"]:status[i]=f"silhouette fit below IoU gate ({ious[i,0]:.2f},{ious[i,1]:.2f})"
            elif border:status[i]="silhouette touches image border"
            elif async_motion:status[i]=f"views {1000*abs(offset[i]):.0f} ms apart while moving"
            else:status[i]="accepted silhouette pose";valid[i]=True
            if i%100==0:print(f"  pose {i}/{n} {status[i]}",flush=True)
    # Table frame only for static supports; moving-tray runs stay camera-relative.
    basis=np.full((3,3),np.nan);origin=np.full(3,np.nan);positions_table=np.full((n,3),np.nan)
    if run["support"]=="static_table":
        top_origin=np.mean([p["position_top_camera_m"] for p in cam["table_plane_consistency"]["poses"]],axis=0);origin=top_origin+calib["box_height"]["height_m"]*normal
        x=np.array(cfg["table_x_axis"],float);x-=up*np.dot(x,up);x/=np.linalg.norm(x);basis=np.column_stack([x,np.cross(up,x),up])
        positions_table=(poses[:,:3,3]-origin)@basis
    # Motion episodes from accepted poses: first reliable moving pose until rest.
    v=np.full(n,np.nan);idx=np.flatnonzero(valid)
    for p,q in zip(idx[:-1],idx[1:]):v[q]=np.linalg.norm(poses[q,:3,3]-poses[p,:3,3])/(a["times"][q]-a["times"][p])
    moving=np.nan_to_num(v)>.05;episodes=[];k=0
    while k<n:
        if moving[k]:
            s=k;rest=0
            while k<n and rest<5:
                rest=0 if moving[k] else rest+1;k+=1
            episodes.append(dict(start_frame=int(a["ids"][s]),end_frame=int(a["ids"][min(k,n-1)]),accepted_poses=int(valid[s:k].sum())))
        else:k+=1
    # Optional textured 6-D poses from the existing run11 pipeline (primary 6-D source there; not recomputed here).
    textured=None
    if run.get("textured_face_cache"):
        with np.load(ROOT/run["textured_face_cache"]) as d:
            textured=dict(frame_ids=d["frame_ids"].copy(),positions_top_camera_com=d["positions_top_camera_com"].copy(),orientations=d["orientations"].copy(),
                valid_pose=d["valid_pose"].copy(),post_release_candidate=d["post_release_candidate"].copy(),status=d["status"].copy())
    orientations=np.full((n,4),np.nan);fin=np.isfinite(poses).all(axis=(1,2))
    if fin.any():orientations[fin]=Rotation.from_matrix(poses[fin,:3,:3]).as_quat()
    np.savez_compressed(out/"observations.npz",frame_ids=a["ids"],capture_times_seconds=a["times"],
        times=a["times"]-a["times"][0],side_frame_ids=b["ids"],side_index=side_index,side_capture_offset_seconds=offset,
        poses_top_camera=poses,positions_top_camera=poses[:,:3,3],orientations=orientations,axis_top_camera=np.where(fin[:,None],poses[:,:3,2],np.nan),
        valid_pose=valid,status=status,silhouette_iou=ious,mask_area_px=area,top_centroid_px=cents,top_centroid_speed_px=speed,speed_m_s=v,
        positions_table=positions_table,table_origin_top_camera=origin,table_basis_top_camera=basis,
        top_masks=pack(a["masks"]),side_masks=pack(b["masks"]),
        camera_intrinsics=np.array(K),side_from_top=T,shape=shape,dimensions_m=np.array(dims if dims is not None else [np.nan]*len(obj["dimensions_m"])),
        geometry_status=geometry_status,orientation_identifiability=obj["symmetry"],object=run["object"],support=run["support"],
        **({f"textured_{k}":v for k,v in textured.items()} if textured else {}))
    write_overlay(out,dataset,a,b,side_index,poses,valid,status,body_points(shape,dims) if dims is not None else None,K,cams,name,run)
    summary=dict(run=name,object=run["object"],shape=shape,support=run["support"],dimensions_m=dims,dimension_note=dims_note,geometry_status=geometry_status,geometry_fit=geometry_report,
        symmetry=obj["symmetry"],frames=int(n),distinct_side_captures=int(len(b["ids"])),accepted_poses=int(valid.sum()),
        rejection_reasons={r:int(c) for r,c in zip(*np.unique(status[~valid],return_counts=True))},
        mask_coverage={c:int((streams[c]["masks"].reshape(len(streams[c]["ids"]),-1).sum(axis=1)>=g["min_mask_px"]).sum()) for c in CAMERAS},
        windows={c:streams[c]["windows"] for c in CAMERAS},motion_episodes=episodes,
        position_convention="primitive geometric centre in the top-camera frame; COM only under the explicit uniform-density assumption",
        orientation_convention="xyzw body-to-top-camera; identifiable only modulo the stated symmetry; silhouette-only orientations are not a friction-fitting input",
        table_frame="static table plane from calibration.json" if run["support"]=="static_table" else f"none: support '{run['support']}' moves or is uncertain; camera-relative trajectory only",
        textured_face_rows=int(textured["valid_pose"].sum()) if textured else None,
        primary_6d_source=run.get("textured_face_cache") or "none: silhouette poses only",
        wrist_camera="not used by this top/side pipeline: recorded hand-eye and robot poses exist, but their alignment is only provisionally checked (camera_audit.py wrist), not verified",
        scale_status=calib["scale_status"],ready_for_sysid=False,seconds=time.perf_counter()-started)
    (out/"summary.json").write_text(json.dumps(summary,indent=1,default=float));print("DONE",name,json.dumps({k:summary[k] for k in ("geometry_status","accepted_poses","rejection_reasons","mask_coverage","motion_episodes")},default=float),flush=True)
    return summary

def write_overlay(out,dataset,a,b,side_index,poses,valid,status,points,K,cams,name,run):
    edges=[] if points is None else [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)] if len(points)==8 else [(i,(i+1)%24) for i in range(24)]+[(24+i,24+(i+1)%24) for i in range(24)]+[(i,24+i) for i in range(0,24,6)]
    fps=1/np.median(np.diff(a["times"]));writer=cv2.VideoWriter(str(out/"overlay.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1280,480))
    vt=Video(dataset/"top_color.mp4");vs=Video(dataset/"side_color.mp4")
    for i in range(len(a["ids"])):
        j=side_index[i];ims=[vt.frames([a["ids"][i]])[0],vs.frames([b["ids"][j]])[0]]
        for c,(im,m) in enumerate(zip(ims,(a["masks"][i],b["masks"][j]))):
            contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,contours,-1,(255,160,0),1)
            if points is not None and np.isfinite(poses[i]).all():
                xy,depth=project(points,cams[c]@poses[i],K[c])
                if np.all(depth>0) and np.max(abs(xy))<1e4:
                    for u,v in edges:cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),(0,220,0) if valid[i] else (0,0,255),1)
            cv2.putText(im,f"{name} {['top','side'][c]} f{[a['ids'][i],b['ids'][j]][c]} {run['object']} on {run['support']}",(6,18),0,.45,(0,255,255),1)
            cv2.putText(im,str(status[i]),(6,38),0,.42,(0,255,255),1)
        writer.write(np.hstack(ims))
    writer.release();vt.close();vs.close()

def main():
    cfg=yaml.safe_load((ROOT/"configs/all_runs.yaml").read_text());names=sys.argv[1].split(",") if len(sys.argv)>1 else list(cfg["runs"])
    torch.set_num_threads(4);torch.manual_seed(0);cv2.setRNGSeed(0);models=Models(cfg);results={}
    for name in names:
        try:results[name]=process_run(cfg,name,models)
        except Exception as error:
            results[name]=dict(run=name,status=f"failed: {type(error).__name__}: {error}");print("FAILED",name,error,flush=True)
        gc.collect();torch.cuda.empty_cache()
    batch=ROOT/cfg["output_root"]/"summary.json";previous=json.loads(batch.read_text()) if batch.exists() else {}
    previous.update({k:v for k,v in results.items()});batch.write_text(json.dumps(previous,indent=1,default=float))

if __name__=="__main__":main()
