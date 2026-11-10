"""Small real-data 6-D pose benchmark on short top/side clips: materialise inputs, then check backend outputs.

Usage (from Perception/):
  .venv/bin/python scripts/pose_benchmark.py prepare  [--config configs/pose_benchmark.yaml] [--clips name,name]
  .venv/bin/python scripts/pose_benchmark.py evaluate [--config configs/pose_benchmark.yaml] [--clips name,name] [--also-baselines]
  .venv/bin/python scripts/pose_benchmark.py review   [--config configs/pose_benchmark.yaml] [--output path.mp4]   # one final run11 overlay (review_video section)

prepare writes, per clip, results/pose_benchmark/<clip>/: frames/{top,side}/<frame>.png (distinct captures only), cameras.json
(stream intrinsics, side_from_top from the active calibration), timestamps.npz (actual hardware capture times in seconds),
mesh/<object>.obj (metres, origin at the primitive centre), baseline/<source>.npz subsets of the existing accepted observations
in the backend NPZ convention, optional masks.npz (SAM2 silhouettes copied from the silhouette baseline run) and init_pose.json
(the first accepted baseline pose inside the clip, or an explicit missing-init record). Nothing is fitted or interpolated here
and no simulation state is used.

evaluate reads <clip>/backends/<name>.npz with keys frame_indices (top video frame ids), times (s), poses_cam (N,4,4
top_from_object, origin at the mesh centre), valid (bool) and runtime_s, then writes evaluation/<name>.json, <name>.mp4 and
<name>_perframe.npz. The checks are descriptive (structural output coverage and gaps, finiteness, orthogonality, positive
depth, symmetry-reduced temporal steps, deviation from the baseline subsets, silhouette overlap; in-image visibility is a
per-view diagnostic and never a gate, since a clipped or single-view object still has a pose). None of them is an
accuracy measurement: there is no ground truth, the baselines are themselves image fits conditional on the recorded stereo
baseline, and a pose that passes every gate can still be wrong.
"""
import argparse,itertools,json,time
from pathlib import Path
import cv2,numpy as np,yaml
from scipy.spatial.transform import Rotation
from support.calibration import capture_times,load_cameras

ROOT=Path(__file__).resolve().parents[1]   # Perception/ (this file lives in Perception/scripts/)
CAMERAS=("top","side");W,H=640,480
BACKEND_KEYS=("frame_indices","times","poses_cam","valid","runtime_s")
EDGES=[(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]   # vertex index = 4*ix+2*iy+iz (all_runs.body_points order)

# ----------------------------------------------------------------------------- shared conventions
def distinct_captures(dataset,camera):
    """Video frame ids whose hardware timestamp is a new capture (duplicated frames dropped), with times in seconds."""
    times=capture_times(dataset,camera);ids=np.flatnonzero(np.r_[True,np.diff(times)>0]);return ids,times[ids]

def stereo(cfg,dataset):
    calib=json.loads((ROOT/cfg["calibration_file"]).read_text());cam=next(r for r in calib["rigid_box_holdout"] if r["intrinsics"]==cfg["intrinsics"])
    cameras,calibration_id=load_cameras(dataset,cfg["intrinsics"]);K=[cameras[c]["K"] for c in CAMERAS]
    T=np.eye(4);T[:3,:3]=cam["relative_R"];T[:3,3]=cam["relative_t"]
    return K,T,dict(baseline_m=cam["baseline_m"],scale_status=calib["scale_status"],active_calibration_id=calibration_id)

def read_frames(path,ids):
    """Sequential decode of the requested video frame ids (sorted, grab-skipped), returned as {id: BGR image}."""
    cap=cv2.VideoCapture(str(path));out={};index=0
    for i in sorted(set(int(i) for i in ids)):
        while index<i:
            if not cap.grab():raise ValueError(f"{path.name} ended before frame {i}")
            index+=1
        ok,image=cap.read();index+=1
        if not ok:raise ValueError(f"Cannot decode {path.name} frame {i}")
        out[i]=image
    cap.release();return out

def box_vertices(dims):
    l,w,h=dims;return np.array([[x,y,z] for x in (-l/2,l/2) for y in (-w/2,w/2) for z in (-h/2,h/2)])

def project(points,pose,K):
    xyz=points@pose[:3,:3].T+pose[:3,3];px=xyz@K.T;return px[:,:2]/px[:,2,None],xyz[:,2]

def symmetry_group(kind):
    """Proper rotations mapping the primitive onto itself, expressed in the object frame."""
    if kind=="box4":return np.array([np.diag(d) for d in ([1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1])],float)
    if kind=="cube24":
        out=[]
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1,-1),repeat=3):
                M=np.zeros((3,3));M[range(3),perm]=signs
                if np.linalg.det(M)>0:out.append(M)
        return np.array(out)
    if kind=="none":return np.eye(3)[None]
    if kind=="axial":return "axial"   # marker: reduced_rotation uses the exact axis angle acos|zA.zB| (yaw about the axis unobservable, flip-invariant)
    raise ValueError(f"unknown symmetry kind {kind}")

def rotation_angle(R):return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))

def reduced_rotation(Ra,Rb,group):
    """Smallest rotation angle between two orientations modulo the symmetry group, and the group element that achieves it.
    Axial objects (group == "axial"): the reduced angle is the exact axis angle acos|zA.zB| (z = roll axis), branch always 0; the raw
    angle is still reported but yaw about the axis is not observable, so only the axis angle is a diagnostic."""
    if isinstance(group,str):
        za,zb=Ra[:,2],Rb[:,2];return float(np.degrees(np.arccos(np.clip(abs(float(za@zb)),0,1)))),0,rotation_angle(Ra.T@Rb)
    rel=Ra.T@Rb;angles=[rotation_angle(rel@S) for S in group];k=int(np.argmin(angles));return angles[k],k,rotation_angle(rel)

def write_box_obj(path,dims,name,note):
    v=box_vertices(dims);quads=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]   # outward counter-clockwise
    normals=[(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
    lines=[f"# {name}: axis-aligned box {dims[0]:.6f} x {dims[1]:.6f} x {dims[2]:.6f} m, units metres, origin at the box centre",f"# {note}",f"o {name}"]
    lines+=[f"v {x:.7f} {y:.7f} {z:.7f}" for x,y,z in v]+[f"vn {a} {b} {c}" for a,b,c in normals]
    for f,(a,b,c,d) in enumerate(quads,1):lines+=[f"f {a+1}//{f} {b+1}//{f} {c+1}//{f}",f"f {a+1}//{f} {c+1}//{f} {d+1}//{f}"]
    path.write_text("\n".join(lines)+"\n")

def annulus_points(ro,ri,h,n=36):
    """Sampled edge loops of an annular cylinder (roll axis = z, origin at the centre): outer top, outer bottom, inner top, inner bottom (n each)."""
    a=np.linspace(0,2*np.pi,n,endpoint=False);c,s=np.cos(a),np.sin(a)
    return np.concatenate([np.stack([r*c,r*s,np.full(n,z)],1) for r in (ro,ri) for z in (h/2,-h/2)])

def shape_points(info):
    """Points used for projection / convex-hull overlap / overlays. Box: 8 corners. Annulus: 4 edge loops (the convex hull is the OUTER
    silhouette; the hole is never certified by the overlap metric). Mesh: the outline loops stored by prepare (footprint and rim rings)."""
    if info.get("shape")=="annulus":a=info["annulus"];return annulus_points(float(a["outer_radius"]),float(a["inner_radius"]),float(a["height"]))
    if info.get("shape")=="mesh":return np.array(info["outline_points"],float)
    return box_vertices(info["dimensions_m"])

def shape_edges(info,vertices=None):
    """Wireframe edges for shape_points(info): box corners -> EDGES, annulus -> four closed loops, mesh -> the stored closed outline loops."""
    if info.get("shape")=="mesh":
        out=[];k=0
        for n in info["loop_sizes"]:out+=[(k+i,k+(i+1)%n) for i in range(n)];k+=n
        return out
    if info.get("shape")!="annulus":return EDGES
    n=36;return [(r*n+i,r*n+(i+1)%n) for r in range(4) for i in range(n)]

def mesh_outline(path,cell=0.002,rim_min=0.015):
    """Closed outline rings of a mesh for overlays: the xy footprint contour (z = 0) and the rim contour (cells whose max z exceeds rim_min, at
    their max z). Occupancy raster in the mesh's own frame; a drawing aid only, never used for any fit."""
    import open3d as o3d
    m=o3d.io.read_triangle_mesh(str(path));v=np.asarray(m.vertices);lo=v[:,:2].min(0)-cell;n=np.ceil((v[:,:2].max(0)-lo)/cell).astype(int)+2
    hm=np.zeros((n[1],n[0]));ij=((v[:,:2]-lo)/cell).astype(int);np.maximum.at(hm,(ij[:,1],ij[:,0]),v[:,2]);occ=np.zeros_like(hm,bool);occ[ij[:,1],ij[:,0]]=True
    occ=cv2.morphologyEx(occ.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    loops=[]
    for mask,z in ((occ,None),((hm>rim_min).astype(np.uint8),"max")):
        cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cs:continue
        c=max(cs,key=cv2.contourArea)[:,0,:];pts=np.c_[lo[0]+c[:,0]*cell,lo[1]+c[:,1]*cell,np.zeros(len(c)) if z is None else hm[c[:,1],c[:,0]]];loops.append(pts)
    return np.concatenate(loops),[len(l) for l in loops]

def face_corner_pose(ct,cs,K,T,dims):
    """Box pose from the four corners of the printed L x W face (object z = -h/2) seen in top and side: IPPE on the top view, then a 6-DOF
    least-squares refinement on both views. Corner order is the same physical texture corner in both views, counter-clockwise on the face as
    (-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2); the mirrored order is a reflection and fails the fit. Returns pose and per-view corner RMS /
    max error: a 2D image fit conditional on the recorded cameras and box size, not ground truth."""
    from scipy.optimize import least_squares
    l,w,h=dims;face=np.array([[-l/2,-w/2,-h/2],[l/2,-w/2,-h/2],[l/2,w/2,-h/2],[-l/2,w/2,-h/2]]);ct=np.asarray(ct,float);cs=np.asarray(cs,float)
    ok,rs,ts,_=cv2.solvePnPGeneric(face,ct,K[0],None,flags=cv2.SOLVEPNP_IPPE)
    if not ok:return None
    P0=np.eye(4);P0[:3,:3]=cv2.Rodrigues(rs[0])[0];P0[:3,3]=ts[0].ravel()
    def unpack(x):P=np.eye(4);P[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix()@P0[:3,:3];P[:3,3]=P0[:3,3]+x[3:];return P
    def res(x):P=unpack(x);return np.concatenate([(project(face,P,K[0])[0]-ct).ravel(),(project(face,T@P,K[1])[0]-cs).ravel()])
    fit=least_squares(res,np.zeros(6),method="lm");P=unpack(fit.x);e=np.linalg.norm(res(fit.x).reshape(-1,2),axis=1);v=box_vertices(dims)
    return P,dict(rms_top_px=float(np.sqrt((e[:4]**2).mean())),rms_side_px=float(np.sqrt((e[4:]**2).mean())),max_corner_px=float(e.max()),per_corner_px=e.round(2).tolist(),
        ippe_top_only_rms_px=float(np.sqrt(((project(face,P0,K[0])[0]-ct)**2).sum(1).mean())),positive_depth=bool(project(v,P,K[0])[1].min()>0 and project(v,T@P,K[1])[1].min()>0))

def write_annulus_obj(path,ro,ri,h,name,note,n=48):
    """Annular cylinder mesh in metres, origin at the centre, roll axis z, outward normals, counter-clockwise faces seen from outside."""
    a=np.linspace(0,2*np.pi,n,endpoint=False);c,s=np.cos(a),np.sin(a);V=[];N=[]
    for r,z in ((ro,h/2),(ro,-h/2),(ri,h/2),(ri,-h/2)):V+=[(r*c[i],r*s[i],z) for i in range(n)]
    N=[(c[i],s[i],0) for i in range(n)]*2+[(-c[i],-s[i],0) for i in range(n)]*2+[(0,0,1)]*n*2+[(0,0,-1)]*n*2   # per-vertex normals: outer side, inner side, top, bottom
    OT,OB,IT,IB=0,n,2*n,3*n;F=[]   # wall normals share the vertex index; top normals 4n.., bottom normals 6n.. (outer i, inner n+i)
    for i in range(n):
        j=(i+1)%n
        F+=[((OT+i,OT+i),(OB+i,OB+i),(OB+j,OB+j)),((OT+i,OT+i),(OB+j,OB+j),(OT+j,OT+j))]            # outer wall, normal outward (CCW from outside)
        F+=[((IT+i,IT+i),(IB+j,IB+j),(IB+i,IB+i)),((IT+i,IT+i),(IT+j,IT+j),(IB+j,IB+j))]            # inner wall, normal towards the axis
        F+=[((OT+i,4*n+i),(OT+j,4*n+j),(IT+j,5*n+j)),((OT+i,4*n+i),(IT+j,5*n+j),(IT+i,5*n+i))]      # top annulus, normal +z
        F+=[((OB+i,6*n+i),(IB+j,7*n+j),(OB+j,6*n+j)),((OB+i,6*n+i),(IB+i,7*n+i),(IB+j,7*n+j))]      # bottom annulus, normal -z
    lines=[f"# {name}: annular cylinder outer r {ro:.6f} inner r {ri:.6f} height {h:.6f} m, units metres, origin at the centre, roll axis z",f"# {note}",f"o {name}"]
    lines+=[f"v {x:.7f} {y:.7f} {z:.7f}" for x,y,z in V]+[f"vn {a:.6f} {b:.6f} {c_:.6f}" for a,b,c_ in N]
    lines+=[f"f {p+1}//{pn+1} {q+1}//{qn+1} {r+1}//{rn+1}" for (p,pn),(q,qn),(r,rn) in F]
    path.write_text("\n".join(lines)+"\n")

# ----------------------------------------------------------------------------- existing observations
def load_baseline(spec,obj):
    """Existing accepted observations as top_from_object with the origin at the primitive centre, plus geometry consistency flags.

    kind silhouette: all_runs.py schema (poses_top_camera, centre origin, dimensions_m).
    kind textured_face: table_releases.py schema (poses_top_camera_face, printed-face origin with +z into the box; shifted by
    half the stored height to the centre, the same convention as calibration.face_to_com). Rotation is unchanged."""
    path=ROOT/spec["path"]
    if not path.exists():return dict(available=False,reason=f"{spec['path']} not found")
    with np.load(path) as d:
        ids=d["frame_ids"].astype(int);times=d["capture_times_seconds"].astype(float);valid=d["valid_pose"].astype(bool)
        if spec["kind"]=="silhouette":
            poses=d["poses_top_camera"].astype(float);dims=d["dimensions_m"].astype(float).tolist();status=d["status"].astype(str) if "status" in d.files else None
            extra=dict(geometry_status=str(d["geometry_status"]) if "geometry_status" in d.files else None,pose_key="poses_top_camera",origin_conversion="none: primitive centre already")
            masks={k:d[k].copy() for k in ("top_masks","side_masks","side_frame_ids","side_index") if k in d.files}
        elif spec["kind"]=="textured_face":
            face=d["poses_top_camera_face"].astype(float);dims=d["box_dimensions_m"].astype(float).tolist();shift=np.eye(4);shift[2,3]=dims[2]/2
            poses=np.einsum("nij,jk->nik",face,shift);status=d["status"].astype(str) if "status" in d.files else None
            extra=dict(pose_key="poses_top_camera_face",origin_conversion=f"face pose @ Trans(0,0,{dims[2]/2:.4f}) (printed-face centre to box centre, uniform-density assumption not needed for geometry)",
                post_release_candidate=d["post_release_candidate"].astype(bool) if "post_release_candidate" in d.files else None)
            masks={}
        else:raise ValueError(f"unknown baseline kind {spec['kind']}")
    configured=[float(x) for x in obj["dimensions_m"]]
    if len(dims)==2 and obj.get("shape")=="annulus":   # all_runs cylinder fit stores [radius, height]; compare on [2r, 2r, h] (outer dims only; the old fit was a SOLID cylinder)
        dims=[2*dims[0],2*dims[0],dims[1]];extra["origin_conversion"]=extra.get("origin_conversion","")+"; cylinder [radius,height] -> [2r,2r,h]; solid-cylinder fit approximates the annulus with the same outer dimensions (hole not fitted)"
    consistent=len(dims)==3 and np.all(np.isfinite(dims)) and np.allclose(dims,configured,atol=1e-6)
    stale=bool(spec.get("stale_geometry",False)) or not consistent
    reason=spec.get("stale_reason") if spec.get("stale_geometry") else (None if consistent else f"stored dimensions {dims} differ from configured {configured}")
    return dict(available=True,name=spec["name"],path=spec["path"],kind=spec["kind"],frame_ids=ids,times=times,poses=poses,valid=valid,status=status,
        dimensions_in_file_m=dims,configured_dimensions_m=configured,stale_geometry=stale,stale_reason=reason,masks=masks,**extra)

# ----------------------------------------------------------------------------- prepare
def prepare_clip(cfg,clip):
    name=clip["name"];run=clip["run"];obj=cfg["objects"][clip["object"]];dataset=ROOT/cfg["dataset_root"]/run;out=ROOT/cfg["output_root"]/name
    for sub in ("frames/top","frames/side","mesh","baseline","backends","evaluation"):(out/sub).mkdir(parents=True,exist_ok=True)
    print("PREPARE",name,run,clip["object"],clip["start"],clip["end"],flush=True);started=time.perf_counter()
    from pose_backends import clip_events;events=clip_events(clip)   # validates configured events (integers, ordering, clip bounds) before any export
    if events:print(f"  {len(events)} configured events validated: {[e['name'] for e in events]}")
    K,T,scale=stereo(cfg,dataset)
    top_ids,top_times=distinct_captures(dataset,"top");side_ids,side_times=distinct_captures(dataset,"side");n_video=len(capture_times(dataset,"top"))
    sel=(top_ids>=clip["start"])&(top_ids<clip["end"]);tids=top_ids[sel];tt=top_times[sel]
    if len(tids)==0:raise ValueError(f"{name}: no distinct top captures in [{clip['start']},{clip['end']})")
    margin=float(cfg.get("side_margin_s",0.05));ssel=(side_times>=tt[0]-margin)&(side_times<=tt[-1]+margin);sids=side_ids[ssel];st=side_times[ssel]
    if len(sids)==0:raise ValueError(f"{name}: no side captures within {margin} s of the top window")
    nearest=np.array([int(np.argmin(abs(st-t))) for t in tt]);offset=st[nearest]-tt
    for cam,ids in (("top",tids),("side",sids)):
        images=read_frames(dataset/f"{cam}_color.mp4",ids)
        for i in ids:cv2.imwrite(str(out/f"frames/{cam}/{int(i):05d}.png"),images[int(i)])
    np.savez(out/"timestamps.npz",top_frame_ids=tids,top_times_s=tt,side_frame_ids=sids,side_times_s=st,side_nearest_index=nearest,side_offset_s=offset,
        note="hardware capture timestamps (ms in trajectory.hdf5, here seconds, duplicates removed); side_nearest_index indexes side_frame_ids; no exposure synchronisation")
    (out/"cameras.json").write_text(json.dumps(dict(intrinsics_model=cfg["intrinsics"],image_size=[W,H],K_top=K[0].tolist(),K_side=K[1].tolist(),distortion="none recorded",
        side_from_top=T.tolist(),pose_convention="poses are top_from_object (4x4, metres); side view uses side_from_top @ pose",
        **scale,note="relative pose and scale are the recorded/accepted calibration, conditional on the metadata baseline, not independently validated"),indent=1))
    dims=[float(x) for x in obj["dimensions_m"]];mesh=out/"mesh"/f"{clip['object']}.obj";mesh_info={}
    if obj["shape"]=="annulus":an=obj["annulus"];write_annulus_obj(mesh,float(an["outer_radius"]),float(an["inner_radius"]),float(an["height"]),clip["object"],obj.get("dimension_source",""))
    elif obj["shape"]=="mesh":   # measured asset mesh in its own frame (origin NOT the centre); decimated copy for the tracker, outline rings for overlays
        import open3d as o3d
        src=ROOT/obj["mesh"];m=o3d.io.read_triangle_mesh(str(src));faces_in=len(m.triangles)
        if obj.get("decimate_triangles") and faces_in>int(obj["decimate_triangles"]):m=m.simplify_quadric_decimation(target_number_of_triangles=int(obj["decimate_triangles"]))
        m.compute_vertex_normals();o3d.io.write_triangle_mesh(str(mesh),m,write_vertex_normals=True);ext=(m.get_max_bound()-m.get_min_bound()).tolist()
        if not np.allclose(ext,dims,atol=2e-3):raise ValueError(f"{name}: mesh extent {ext} differs from configured dimensions_m {dims}")
        pts,sizes=mesh_outline(mesh);mesh_info=dict(mesh_source=str(obj["mesh"]),faces_source=faces_in,faces=len(m.triangles),bounds_m=[m.get_min_bound().tolist(),m.get_max_bound().tolist()],outline_points=pts.tolist(),loop_sizes=sizes,origin=obj.get("origin","asset frame"))
    else:write_box_obj(mesh,dims,clip["object"],obj.get("dimension_source",""))
    (out/"mesh"/f"{clip['object']}.json").write_text(json.dumps(dict(object=clip["object"],shape=obj["shape"],annulus=obj.get("annulus"),dimensions_m=dims,units="m",origin=mesh_info.pop("origin","primitive centre"),
        axes="x along dimensions_m[0], y along [1], z along [2]; the run11 textured face is the -z face" if obj["shape"]!="mesh" else obj.get("axes"),dimension_source=obj.get("dimension_source"),symmetry=obj["symmetry"],symmetry_note=obj.get("symmetry_note"),**mesh_info),indent=1))
    # Baseline subsets, masks and the single image-derived initial pose.
    reports=[];init=None;masks_written=False;lookup={int(f):k for k,f in enumerate(tids)}
    for spec in clip.get("baselines",[]):
        b=load_baseline(spec,obj)
        if not b["available"]:reports.append(dict(name=spec["name"],path=spec["path"],available=False,reason=b["reason"]));print("  baseline",spec["name"],"missing:",b["reason"]);continue
        rows=np.flatnonzero(np.isin(b["frame_ids"],tids));fi=b["frame_ids"][rows];fin=np.isfinite(b["poses"][rows]).all(axis=(1,2))
        clip_times=tt[[lookup[int(f)] for f in fi]];dt=float(np.max(abs(b["times"][rows]-clip_times))) if len(rows) else 0.
        if dt>1e-6:raise ValueError(f"{name}: baseline {spec['name']} capture times differ from the dataset by {dt:.3e} s")
        extra={}
        if b.get("post_release_candidate") is not None:extra["post_release_candidate"]=b["post_release_candidate"][rows]
        if b["status"] is not None:extra["status"]=b["status"][rows]
        np.savez_compressed(out/"baseline"/f"{spec['name']}.npz",frame_indices=fi,times=b["times"][rows],poses_cam=b["poses"][rows],valid=b["valid"][rows]&fin,runtime_s=np.nan,
            source_rows=rows,source_path=spec["path"],kind=spec["kind"],stale_geometry=b["stale_geometry"],dimensions_in_file_m=np.array(b["dimensions_in_file_m"]),**extra)
        accepted=int((b["valid"][rows]&fin).sum())
        report=dict(name=spec["name"],path=spec["path"],kind=spec["kind"],available=True,rows_in_clip=int(len(rows)),accepted_in_clip=accepted,
            accepted_frames=fi[b["valid"][rows]&fin].tolist(),pose_key=b["pose_key"],origin_conversion=b["origin_conversion"],dimensions_in_file_m=b["dimensions_in_file_m"],
            stale_geometry=b["stale_geometry"],stale_reason=b["stale_reason"],
            role="image-fit reference subset; deviation from it is disagreement between two image fits, not error" if not b["stale_geometry"] else
                 "STALE GEOMETRY: fitted with dimensions that differ from the current configuration; not a metric reference and not an initial pose; needs a geometric re-fit before use")
        if b["masks"] and not masks_written and spec.get("export_masks",True):
            top_masks=np.unpackbits(b["masks"]["top_masks"][rows],axis=1,count=H*W).reshape(len(rows),H,W).astype(bool)
            side_rows=np.array([int(np.flatnonzero(b["masks"]["side_frame_ids"]==s)[0]) if np.any(b["masks"]["side_frame_ids"]==s) else -1 for s in sids])
            side_masks=np.zeros((len(sids),H,W),bool);have=side_rows>=0
            if have.any():side_masks[have]=np.unpackbits(b["masks"]["side_masks"][side_rows[have]],axis=1,count=H*W).reshape(have.sum(),H,W).astype(bool)
            np.savez_compressed(out/"masks.npz",top_frame_ids=fi,top_masks=np.packbits(top_masks.reshape(len(rows),-1),axis=1),side_frame_ids=sids,side_masks=np.packbits(side_masks.reshape(len(sids),-1),axis=1),
                side_available=have,source=spec["path"],note="SAM2 silhouettes copied from the silhouette baseline run; packed bits (np.unpackbits(...,count=640*480)); mask presence is not mask accuracy and these masks were the input of the silhouette baseline fit")
            masks_written=True;report["masks_exported"]=True
        if init is None and not b["stale_geometry"] and accepted:
            r=int(rows[np.flatnonzero(b["valid"][rows]&fin)[0]]);frame=int(b["frame_ids"][r])
            init=dict(available=True,top_frame=frame,clip_index=lookup[frame],time_s=float(b["times"][r]),top_from_object=b["poses"][r].tolist(),
                source=dict(name=spec["name"],path=spec["path"],row=r,frame_id=frame,pose_key=b["pose_key"],origin_conversion=b["origin_conversion"],
                    post_release_candidate=bool(b["post_release_candidate"][r]) if b.get("post_release_candidate") is not None else None),
                note="first accepted baseline pose inside the clip; an image fit conditional on the recorded baseline, not ground truth; orientation defined modulo the object symmetry only")
        reports.append(report);print(f"  baseline {spec['name']}: {accepted}/{len(rows)} accepted rows in clip"+(" (STALE GEOMETRY)" if b["stale_geometry"] else ""),flush=True)
    if init is None:
        why="no baseline configured" if not clip.get("baselines") else "no accepted, geometry-consistent baseline pose inside the clip (stale-geometry sources are excluded on purpose)"
        init=dict(available=False,reason=why,note="backends needing an initial pose cannot start from this clip without a new, documented initialisation; nothing is fabricated here")
    for spec in clip.get("image_initializations",[]):   # configured image-derived seeds -> baseline/<name>.npz; initialization only, never a validation reference
        from pose_backends import _proper
        sd=[float(x) for x in spec["dimensions_m"]]
        if not np.allclose(sorted(sd),sorted(dims),atol=1e-6):raise ValueError(f"{name} image_initializations {spec['name']}: dimensions_m {sd} differ from the clip mesh {dims}")
        poses=list(spec.get("poses",[]));corner_reports=[]
        for cp in spec.get("corner_poses",[]):   # four printed-face corners in top and side (prior annotation / FaceTracker output) -> two-view pose; rejected seeds are kept as invalid rows
            f=int(cp["top_frame"]);ci=lookup.get(f);s=int(sids[nearest[ci]]) if ci is not None else None;fit=face_corner_pose(cp["top_corners"],cp["side_corners"],K,T,dims) if obj["shape"]=="box" and ci is not None else None
            rep=dict(top_frame=f,side_frame=int(cp["side_frame"]),nearest_side_frame=s,side_minus_top_offset_ms=None if ci is None else float(1000*offset[ci]),provenance=cp.get("provenance"))
            mx=float(spec.get("max_corner_px",3.));why=[]
            if fit is None:why.append("not a box clip or top frame not a distinct capture in the clip")
            else:
                P,q=fit;rep.update(q)
                if s!=int(cp["side_frame"]):why.append(f"annotated side frame {cp['side_frame']} is not the nearest side capture {s}")
                if not q["positive_depth"]:why.append("vertices behind a camera")
                if q["max_corner_px"]>mx:why.append(f"max corner error {q['max_corner_px']:.2f} px > {mx}")
            rep["valid"]=not why;rep["rejected_reason"]=why or None;corner_reports.append(rep)
            poses.append(dict(top_frame=f,top_from_object=P.tolist() if not why else np.full((4,4),np.nan).tolist(),valid=not why,corner_fit=rep))
            print(f"  corner pose {spec['name']} frame {f}: "+("valid, rms top %.2f side %.2f px"%(rep["rms_top_px"],rep["rms_side_px"]) if not why else "REJECTED: "+"; ".join(why)))
        fr=[int(p["top_frame"]) for p in poses]
        if len(set(fr))!=len(fr):raise ValueError(f"{name} image_initializations {spec['name']}: duplicate top_frame {fr}")
        bad=[f for f in fr if f not in lookup]
        if bad:raise ValueError(f"{name} image_initializations {spec['name']}: frames {bad} are not distinct top captures inside [{clip['start']},{clip['end']})")
        P=np.array([p["top_from_object"] for p in poses],float);ok_=np.array([bool(p.get("valid",True)) for p in poses])
        notse3=[f for f,T_,v in zip(fr,P,ok_) if v and not _proper(T_)]
        if notse3:raise ValueError(f"{name} image_initializations {spec['name']}: invalid SE(3) at frames {notse3}")
        np.savez_compressed(out/"baseline"/f"{spec['name']}.npz",frame_indices=np.array(fr),times=np.array([tt[lookup[f]] for f in fr]),poses_cam=P,valid=ok_,runtime_s=np.nan,
            stale_geometry=False,dimensions_m=np.array(sd),source=spec["source"],role="image-derived initialization only, not validation reference",
            rois=json.dumps([p.get("rois") for p in poses]),silhouette_iou=json.dumps([p.get("silhouette_iou") for p in poses]),corner_fits=json.dumps(corner_reports,default=float))
        reports.append(dict(name=spec["name"],kind="image_initialization",frames=fr,valid_frames=[f for f,v in zip(fr,ok_) if v],role="image-derived initialization only, not validation reference",source=spec["source"],stale_geometry=False,dimensions_m=sd,corner_fits=corner_reports or None))
        print(f"  image initialization {spec['name']}: {int(ok_.sum())}/{len(fr)} seeds valid -> baseline/{spec['name']}.npz")
    (out/"init_pose.json").write_text(json.dumps(init,indent=1))
    summary=dict(clip=name,run=run,object=clip["object"],shape=obj["shape"],annulus=obj.get("annulus"),support=clip.get("support"),purpose=clip.get("note"),requested_window=[clip["start"],clip["end"]],
        top_frames=int(len(tids)),top_frame_range=[int(tids[0]),int(tids[-1])],side_frames=int(len(sids)),duration_s=float(tt[-1]-tt[0]),median_dt_s=float(np.median(np.diff(tt))) if len(tt)>1 else None,
        max_side_offset_ms=float(1000*np.max(abs(offset))),dropped_duplicate_top_frames=int(min(clip["end"],n_video)-clip["start"]-len(tids)),
        mesh=str(mesh.relative_to(ROOT)),dimensions_m=dims,symmetry=obj["symmetry"],baselines=reports,init_pose=init,masks_exported=masks_written,**{k:mesh_info[k] for k in ("outline_points","loop_sizes","faces") if k in mesh_info},
        backend_npz_convention=dict(keys=list(BACKEND_KEYS),frame_indices="top video frame ids from timestamps.npz top_frame_ids",times="seconds, must equal top_times_s at those frames",
            poses_cam="(N,4,4) top_from_object with the mesh origin (primitive centre)",valid="bool per row",runtime_s="scalar wall time of the backend run"),
        simulation_state_used=False,seconds=time.perf_counter()-started)
    (out/"clip.json").write_text(json.dumps(summary,indent=1,default=float));print("  wrote",out.relative_to(ROOT),flush=True);return summary

# ----------------------------------------------------------------------------- evaluate
def load_backend(path,tids,tt):
    with np.load(path,allow_pickle=False) as d:
        missing=[k for k in BACKEND_KEYS if k not in d.files]
        if missing:return None,f"missing keys {missing}"
        fi=d["frame_indices"].astype(int);times=d["times"].astype(float);poses=d["poses_cam"].astype(float);valid=d["valid"].astype(bool);runtime=float(np.asarray(d["runtime_s"]).ravel()[0]) if np.asarray(d["runtime_s"]).size else np.nan
        meta={k:(str(d[k]) if d[k].ndim==0 else None) for k in d.files if k not in BACKEND_KEYS and d[k].dtype.kind in "US"}
    if poses.shape!=(len(fi),4,4) or len(times)!=len(fi) or len(valid)!=len(fi):return None,f"shape mismatch: frame_indices {fi.shape} times {times.shape} poses {poses.shape} valid {valid.shape}"
    if len(np.unique(fi))!=len(fi):return None,"repeated frame indices"
    lookup={int(f):k for k,f in enumerate(tids)};known=np.array([int(f) in lookup for f in fi])
    time_error=np.array([abs(times[k]-tt[lookup[int(f)]]) if known[k] else np.nan for k,f in enumerate(fi)])
    return dict(frame_indices=fi,times=times,poses=poses,valid=valid,runtime_s=runtime,known=known,time_error=time_error,meta={k:v for k,v in meta.items() if v}),None

def pose_checks(poses,K,T,vertices,tol):
    """Per-row structural checks: finite, right-handed orthonormal rotation, all vertices in front of both cameras. Image visibility
    (per-view fraction of projected vertices inside the image) is returned as a diagnostic only: a clipped object or one visible in a
    single camera still has a pose."""
    n=len(poses);finite=np.isfinite(poses).all(axis=(1,2));ortho=np.zeros(n);det=np.full(n,np.nan);depth_ok=np.zeros(n,bool);inside=np.full((n,2),np.nan)
    for i in np.flatnonzero(finite):
        R=poses[i,:3,:3];ortho[i]=np.max(abs(R.T@R-np.eye(3)));det[i]=np.linalg.det(R);ok=True
        for c,cam in enumerate((np.eye(4),T)):
            xy,z=project(vertices,cam@poses[i],K[c]);ok=ok and bool(np.all(z>0))
            inside[i,c]=float(np.mean((xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H))) if np.all(z>0) else 0.
        depth_ok[i]=ok
    rotation_ok=finite&(ortho<=tol)&(abs(det-1)<=tol)
    return dict(finite=finite,orthogonality_error=ortho,determinant=det,rotation_ok=rotation_ok,positive_depth=depth_ok,inside_fraction=inside,structural_ok=finite&rotation_ok&depth_ok)

def gaps(tids,covered):
    """Maximal runs of clip frames without a structurally usable pose, as [first_frame,last_frame,length]."""
    out=[];k=0;n=len(tids)
    while k<n:
        if not covered[k]:
            s=k
            while k<n and not covered[k]:k+=1
            out.append([int(tids[s]),int(tids[k-1]),int(k-s)])
        else:k+=1
    return out

def temporal(fi,times,poses,ok,group):
    """Steps between consecutive structurally usable rows: translation, raw rotation, symmetry-reduced rotation and the chosen branch."""
    idx=np.flatnonzero(ok);rows=[]
    for p,q in zip(idx[:-1],idx[1:]):
        dt=float(times[q]-times[p]);dtr=float(np.linalg.norm(poses[q,:3,3]-poses[p,:3,3]));red,k,raw=reduced_rotation(poses[p,:3,:3],poses[q,:3,:3],group)
        rows.append(dict(from_frame=int(fi[p]),to_frame=int(fi[q]),dt_s=dt,translation_m=dtr,speed_m_s=dtr/dt if dt>0 else np.nan,rotation_deg=raw,reduced_rotation_deg=red,branch=k))
    if not rows:return dict(steps=0),rows
    tr=np.array([r["translation_m"] for r in rows]);rr=np.array([r["reduced_rotation_deg"] for r in rows]);raw=np.array([r["rotation_deg"] for r in rows]);branch=np.array([r["branch"] for r in rows])
    return dict(steps=len(rows),translation_step_m=dict(median=float(np.median(tr)),p95=float(np.percentile(tr,95)),max=float(tr.max())),
        reduced_rotation_step_deg=dict(median=float(np.median(rr)),p95=float(np.percentile(rr,95)),max=float(rr.max())),raw_rotation_step_deg=dict(median=float(np.median(raw)),max=float(raw.max())),
        branch_changes=int((branch!=0).sum()),branch_note="a non-identity branch is an ambiguous symmetry-equivalent step: the raw rotation between consecutive reported orientations is best explained by a symmetry element, which may be a real physical rotation (e.g. a cube turning 90 deg between captures) or merely another equivalent representative; silhouettes at about 15 Hz cannot distinguish or unwrap the two. Raw and minimum-over-symmetry rotation steps are both reported; do not estimate angular velocity from the symmetry-reduced differences alone"),rows

def baseline_deviation(backend,ok,base,group,stale):
    """Disagreement between a backend and an existing image fit on frames both accept. Not an error: the baseline is not ground truth."""
    common=[(k,int(np.flatnonzero(base["frame_indices"]==f)[0])) for k,f in enumerate(backend["frame_indices"]) if ok[k] and np.any(base["frame_indices"]==f)]
    common=[(k,j) for k,j in common if base["valid"][j]]
    out=dict(baseline=base["name"],stale_geometry=stale,common_accepted_frames=len(common))
    if stale:out["note"]="baseline fitted with stale geometry: deviations are descriptive only and must not be read as a metric reference"
    if not common:return out
    tr=np.array([np.linalg.norm(backend["poses"][k,:3,3]-base["poses_cam"][j,:3,3]) for k,j in common])
    rot=np.array([reduced_rotation(base["poses_cam"][j,:3,:3],backend["poses"][k,:3,:3],group)[0] for k,j in common])
    out.update(translation_deviation_m=dict(median=float(np.median(tr)),p95=float(np.percentile(tr,95)),max=float(tr.max())),reduced_rotation_deviation_deg=dict(median=float(np.median(rot)),p95=float(np.percentile(rot,95)),max=float(rot.max())),
        wording="deviation from an image-fit baseline that is itself conditional on the recorded stereo baseline; not accuracy")
    return out

def silhouette_overlap(backend,ok,masks,tids,sids,nearest,K,T,vertices):
    """Image-side consistency, computed separately from any fit: IoU between the projected convex hull and the exported SAM2 mask per view."""
    if masks is None:return dict(available=False,reason="masks.npz not exported for this clip"),None
    top_lookup={int(f):k for k,f in enumerate(masks["top_frame_ids"])};iou=np.full((len(backend["frame_indices"]),2),np.nan);reference_missing=np.zeros((len(ok),2),bool)
    for k in np.flatnonzero(ok):
        f=int(backend["frame_indices"][k]);ci=int(np.flatnonzero(tids==f)[0]);s=nearest[ci]
        pair=[(masks["top"][top_lookup[f]],np.eye(4),K[0]) if f in top_lookup else None,(masks["side"][s],T,K[1]) if masks["side_available"][s] else None]
        for c,item in enumerate(pair):
            if item is None or not item[0].any():reference_missing[k,c]=True;continue   # no or empty SAM2 mask: missing reference evidence, not a pose failure; IoU stays NaN
            mask,cam,key=item;xy,z=project(vertices,cam@backend["poses"][k],key)
            if np.any(z<=0) or np.max(abs(xy))>1e4:iou[k,c]=0.;continue
            raster=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(raster,cv2.convexHull(np.rint(xy).astype(np.int32)),1)
            union=np.count_nonzero((raster>0)|mask);iou[k,c]=np.count_nonzero((raster>0)&mask)/union if union else np.nan
    have=np.isfinite(iou)
    summary=dict(available=True,frames_with_mask={c:int(have[:,i].sum()) for i,c in enumerate(CAMERAS)},
        frames_with_nonempty_reference_mask={c:int(have[:,i].sum()) for i,c in enumerate(CAMERAS)},
        frames_with_empty_or_missing_reference_mask={c:int(reference_missing[ok,i].sum()) for i,c in enumerate(CAMERAS)},
        iou={c:dict(median=float(np.nanmedian(iou[:,i])),p10=float(np.nanpercentile(iou[:,i],10)),min=float(np.nanmin(iou[:,i]))) for i,c in enumerate(CAMERAS) if have[:,i].any()},
        note="overlap with SAM2 silhouettes copied from the silhouette baseline run, computed only where a non-empty reference mask exists; frames with an empty or missing mask are missing reference evidence (e.g. the run11 top dropout), not pose failures, and are left NaN. The IoU is independent of the backend, not of that baseline; a non-empty mask can still be wrong, so overlap is consistency, not accuracy")
    return summary,iou

def overlay(path,frames_dir,tids,sids,nearest,backend,ok,base,K,T,info,fps,label,review=None):
    vertices=shape_points(info)
    """Generic overlay. `review` (clip.tracking_review) only adds the configured interval status as an approximate manual review guide; it is never a confidence."""
    ivs=(review or {}).get("intervals") or []
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(2*W,H))
    if not writer.isOpened():raise RuntimeError(f"cannot open {path}")
    rows={int(f):k for k,f in enumerate(backend["frame_indices"])};brows={} if base is None else {int(f):j for j,f in enumerate(base["frame_indices"]) if base["valid"][j]}
    for ci,f in enumerate(tids):
        s=int(sids[nearest[ci]]);images=[cv2.imread(str(frames_dir/f"top/{int(f):05d}.png")),cv2.imread(str(frames_dir/f"side/{s:05d}.png"))]
        k=rows.get(int(f));text="no pose returned" if k is None else ("reported mesh (finite, well-formed; NOT validated)" if ok[k] else ("reported mesh, failed structural check" if backend["valid"][k] else "backend reports invalid"))
        for c,(im,cam) in enumerate(zip(images,(np.eye(4),T))):
            if base is not None and int(f) in brows:
                xy,z=project(vertices,cam@base["poses_cam"][brows[int(f)]],K[c])
                if np.all(z>0) and np.max(abs(xy))<1e4:
                    for u,v in shape_edges(info):cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),(200,120,0),1)
            if k is not None and np.isfinite(backend["poses"][k]).all():
                xy,z=project(vertices,cam@backend["poses"][k],K[c])
                if np.all(z>0) and np.max(abs(xy))<1e4:
                    for u,v in shape_edges(info):cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),(255,0,255) if ok[k] else (0,0,255),1)
            cv2.putText(im,f"{label} {CAMERAS[c]} f{[int(f),s][c]} | {text}",(6,18),0,.45,(0,255,255),1)
            iv=next((x for x in ivs if int(x["start"])<=int(f)<int(x["end"])),None)
            if iv:cv2.putText(im,f"review guide [{iv['name']} {iv['start']}-{iv['end']}]: {iv['status']} (approximate manual review, not confidence; "+("NOT accepted 6-D" if str(iv["status"]).startswith(("rejected","limited")) else "no automatic acceptance")+")",(6,H-10),0,.38,(0,0,255) if str(iv["status"]).startswith(("rejected","limited","caution")) else (0,255,255),1)
            cv2.putText(im,"magenta = reported mesh (finite != validated, no accuracy implied), red = malformed, blue = earlier image fit only; nothing is ground truth",(6,38),0,.38,(0,255,255),1)
            if c==1:cv2.putText(im,"nearest side capture, not synchronised with top",(6,56),0,.4,(0,255,255),1)
        writer.write(np.hstack(images))
    writer.release()

def manual_control(mc,path,backend,ok,tids,sids,nearest,offset,K,T,vertices,dims):
    """2D consistency inside the hand-annotated window: projected box IoU against the checked top box, and against a checked box on
    the ACTUAL nearest side capture where one exists (with its time offset; the views are not synchronised, so this is not accuracy).
    Availability denominators are reported separately from IoU statistics. Boxes are image annotations, never 6-D truth."""
    from pose_backends import _box_iou,_proj_box
    # `ok` here is the INDEPENDENT structural+time+known mask (no backend.valid): recovery arms gate their own `valid` on the top box,
    # so using it would silently drop failed-but-returned poses from the statistics.
    w0,w1=int(mc["start"]),int(mc["end"]);top={int(k):v for k,v in (mc.get("boxes_top") or {}).items()};side={int(k):v for k,v in (mc.get("boxes_side") or {}).items()}
    fi=backend["frame_indices"];n=len(fi);inwin=(fi>=w0)&(fi<w1);iou=np.full((n,2),np.nan);side_dt=np.full(n,np.nan);bvalid=backend["valid"]
    for k in np.flatnonzero(inwin&ok):
        f=int(fi[k]);ci=int(np.flatnonzero(tids==f)[0]);s=int(sids[nearest[ci]])
        if top.get(f):b=_proj_box(backend["poses"][k],K[0],vertices);iou[k,0]=_box_iou(b,top[f]) if b else 0.
        if side.get(s):b=_proj_box(T@backend["poses"][k],K[1],vertices);iou[k,1]=_box_iou(b,side[s]) if b else 0.;side_dt[k]=float(offset[ci])
    with np.load(path,allow_pickle=False) as d:extra={k:(d[k].tolist() if k!="events" else json.loads(str(d[k]))) for k in ("status","events","box_consistent") if k in d.files}
    mt=float(mc.get("min_track_box_iou",.5));have=np.isfinite(iou)
    def block(lo,hi):
        """Denominator = ALL configured checked top frames in [lo,hi); a missing or unusable pose is missing coverage, never zero error."""
        frames=tids[(tids>=lo)&(tids<hi)];checked=[int(f) for f in frames if top.get(int(f))];sel=inwin&(fi>=lo)&(fi<hi);m=sel&have[:,0];v=iou[m,0]
        consistent=int((v>=mt).sum());ms=sel&have[:,1];vs=iou[ms,1]
        return dict(window=[int(lo),int(hi)],frames=int(len(frames)),checked_top_frames=len(checked),rows=int(sel.sum()),returned_structural_rows=int((sel&ok).sum()),backend_valid_rows=int((sel&bvalid).sum()),
            top_measured_rows=int(m.sum()),top_consistent_rows=consistent,top_consistent_coverage=consistent/len(checked) if checked else None,
            top_missing_or_unusable_checked_frames=len(checked)-int(m.sum()),
            top_box_iou=dict(median=float(np.median(v)),p10=float(np.percentile(v,10)),min=float(v.min())) if len(v) else None,
            side_checked_rows=int(ms.sum()),side_consistent_rows=int((vs>=mt).sum()),side_box_iou=dict(median=float(np.median(vs)),min=float(vs.min())) if len(vs) else None,
            side_minus_top_offset_ms=dict(max_abs=float(1000*np.nanmax(abs(side_dt[ms])))) if ms.any() else None)
    out=dict(**block(w0,w1),min_track_box_iou=mt,recovery_events=extra.get("events"),
        status_counts={s:int(c) for s,c in zip(*np.unique(np.array(extra["status"])[inwin],return_counts=True))} if "status" in extra else None,
        meaning="IoU between the projected box of every returned, structurally valid pose (backend valid flag ignored) and the hand-checked 2D box; consistent = IoU >= min_track_box_iou; "
                "coverage divides by all checked frames, so missing poses lower it; 2D consistency, not pose accuracy; side rows use the nearest unsynchronised capture")
    rf=mc.get("reference_face")
    if rf:out["reference_face"]=[reference_face(r,backend,ok,tids,sids,nearest,offset,K,T,dims) for r in (rf if isinstance(rf,list) else [rf])]
    segs=[dict(name=sg["name"],**block(int(sg["start"]),int(sg["end"]))) for sg in mc.get("segments") or []]
    if segs:out["segments"]=segs;out["segments_note"]="approximate visual labels from the raw images; settled frames dominate the window, so per-segment numbers keep the few moving frames visible; not ground-truth motion labels"
    return out,iou,extra

def reference_face(rf,backend,ok,tids,sids,nearest,offset,K,T,dims):
    """Corner reprojection RMS of the two L x W faces (z = +-h/2) against hand-clicked corners in top and side at one frame, the SAME corner
    permutation in both views, conditional on the recorded cameras and box size. 2D consistency at one instant, not 3D ground truth."""
    f=int(rf["top_frame"]);rows=np.flatnonzero((backend["frame_indices"]==f)&ok)
    ci=int(np.flatnonzero(tids==f)[0]);s=int(sids[nearest[ci]]);base=dict(top_frame=f,annotated_side_frame=int(rf["side_frame"]),nearest_side_frame=s,side_minus_top_offset_ms=float(1000*offset[ci]),
        source=rf.get("source"),meaning="hand-clicked image corners from a prior annotation; 2D consistency only, not 3D ground truth and not a calibration validation")
    if not len(rows):return dict(**base,available=False,reason="no structurally usable pose at the reference frame")
    if s!=int(rf["side_frame"]):return dict(**base,available=False,reason="annotated side frame is not the nearest side capture of the top frame")
    pose=backend["poses"][rows[0]];l,w,h=dims;ct=np.array(rf["top_corners"],float);cs=np.array(rf["side_corners"],float);best=None
    facing=[]
    for fz,z0 in (("z=-h/2",-h/2),("z=+h/2",h/2)):
        face=np.array([[x,y,z0] for x in (-l/2,l/2) for y in (-w/2,w/2)]);normal=np.array([0,0,np.sign(z0)]);centre=np.array([0,0,z0])
        visible=all(np.dot(P[:3,:3]@normal,-(P[:3,:3]@centre+P[:3,3]))>0 for P in (pose,T@pose))   # outward normal towards BOTH camera origins
        if not visible:continue
        facing.append(fz);pt,zt=project(face,pose,K[0]);ps,zs=project(face,T@pose,K[1])
        if np.any(zt<=0) or np.any(zs<=0):continue
        for perm in itertools.permutations(range(4)):
            et=((pt[list(perm)]-ct)**2).sum(1);es=((ps[list(perm)]-cs)**2).sum(1);joint=float(np.sqrt((et.sum()+es.sum())/8))
            if best is None or joint<best["rms_joint_px"]:best=dict(face=fz,corner_permutation=list(perm),rms_top_px=float(np.sqrt(et.mean())),rms_side_px=float(np.sqrt(es.mean())),rms_joint_px=joint)
    if best is None:return dict(**base,available=False,faces_facing_both_cameras=facing,reason="no L x W face of the reported pose faces both cameras (the annotated printed face is visible in both), so the pose cannot be matched to the annotation; a back face is never used to hide a wrong depth")
    return dict(**base,available=True,faces_facing_both_cameras=facing,**best,note="only faces whose outward normal points at both camera origins are candidates; 24 permutations, same permutation in both views; the side view uses the same top pose despite the capture offset")

def manual_overlay(path,frames_dir,tids,sids,nearest,offset,backend,ok,mc,iou,extra,K,T,info,fps,label):
    vertices=shape_points(info)
    """Short comparison clip over the manual window: input RGB, checked 2D box (yellow), reported 6-D wireframe coloured by 2D agreement with
    the current view's checked box (green >= min_track, red below, grey = no reference / unverified), status and magenta re-init borders."""
    w0,w1=int(mc["start"]),int(mc["end"]);top={int(k):v for k,v in (mc.get("boxes_top") or {}).items()};side={int(k):v for k,v in (mc.get("boxes_side") or {}).items()};mt=float(mc.get("min_track_box_iou",.5))
    rows={int(f):k for k,f in enumerate(backend["frame_indices"])};status=extra.get("status");writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(2*W,H))
    for ci in np.flatnonzero((tids>=w0)&(tids<w1)):
        f=int(tids[ci]);s=int(sids[nearest[ci]]);k=rows.get(f);images=[cv2.imread(str(frames_dir/f"top/{f:05d}.png")),cv2.imread(str(frames_dir/f"side/{s:05d}.png"))]
        st="no row" if k is None else (status[k] if status else ("structural ok" if ok[k] else "not structurally usable"))
        phase=next((sg["name"] for sg in mc.get("segments") or [] if int(sg["start"])<=f<int(sg["end"])),None)
        if phase:st=f"[{phase}] {st}"
        for c,(im,cam,box) in enumerate(zip(images,(np.eye(4),T),(top.get(f),side.get(s)))):
            if box:cv2.rectangle(im,(int(box[0]),int(box[1])),(int(box[2]),int(box[3])),(0,255,255),1)
            measured=k is not None and np.isfinite(iou[k,c]);colour=(160,160,160) if not measured else ((0,220,0) if iou[k,c]>=mt else (0,0,255))
            if k is not None and np.isfinite(backend["poses"][k]).all():
                xy,z=project(vertices,cam@backend["poses"][k],K[c])
                if np.all(z>0) and np.max(abs(xy))<1e4:
                    for u,v in shape_edges(info):cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),colour,1)
            if k is not None and "reinit" in str(st):cv2.rectangle(im,(0,0),(W-1,H-1),(255,0,255),4)
            txt=f"{label} {CAMERAS[c]} f{[f,s][c]} | {st}"+(f" | 2D box IoU {iou[k,c]:.2f}" if measured else " | no checked box: unverified" if not box else "")+(f" | side-top dt {1000*offset[ci]:+.0f} ms" if c==1 else "")
            cv2.putText(im,txt,(6,18),0,.45,(0,255,255),1)
            cv2.putText(im,f"2D only, not 3D accuracy: yellow = checked box; green = IoU >= {mt:.2f} with THIS view's box, red = below, grey = no reference; magenta = re-init",(6,38),0,.36,(0,255,255),1)
        writer.write(np.hstack(images))
    writer.release()

def evaluate_clip(cfg,clip,also_baselines):
    name=clip["name"];out=ROOT/cfg["output_root"]/name;obj=cfg["objects"][clip["object"]];ev=cfg.get("evaluate",{})
    if not (out/"clip.json").exists():raise FileNotFoundError(f"{name}: run prepare first")
    info=json.loads((out/"clip.json").read_text());cams=json.loads((out/"cameras.json").read_text());K=[np.array(cams["K_top"]),np.array(cams["K_side"])];T=np.array(cams["side_from_top"])
    with np.load(out/"timestamps.npz") as d:tids=d["top_frame_ids"];tt=d["top_times_s"];sids=d["side_frame_ids"];nearest=d["side_nearest_index"];offset=d["side_offset_s"]
    mc=clip.get("manual_control")
    vertices=shape_points(info);group=symmetry_group(obj["symmetry"]);fps=1/np.median(np.diff(tt)) if len(tt)>1 else 15.
    masks=None
    if (out/"masks.npz").exists():
        with np.load(out/"masks.npz") as d:
            masks=dict(top_frame_ids=d["top_frame_ids"],top=np.unpackbits(d["top_masks"],axis=1,count=H*W).reshape(-1,H,W).astype(bool),
                side=np.unpackbits(d["side_masks"],axis=1,count=H*W).reshape(-1,H,W).astype(bool),side_available=d["side_available"])
    bases=[]
    for p in sorted((out/"baseline").glob("*.npz")):
        with np.load(p) as d:bases.append(dict(name=p.stem,frame_indices=d["frame_indices"],times=d["times"],poses_cam=d["poses_cam"],valid=d["valid"],stale=bool(d["stale_geometry"])))
    targets=[(p,"backend") for p in sorted((out/"backends").glob("*.npz"))]+([(out/"baseline"/f"{b['name']}.npz","baseline") for b in bases] if also_baselines else [])
    if not targets:print(f"EVALUATE {name}: no backend NPZ in {out/'backends'} (pass --also-baselines to exercise the checks on the baseline subsets)");return {}
    results={}
    for path,role in targets:
        label=f"{role}:{path.stem}";print("EVALUATE",name,label,flush=True)
        backend,problem=load_backend(path,tids,tt)
        if backend is None:results[label]=dict(loadable=False,problem=problem);print("  ",problem);continue
        checks=pose_checks(backend["poses"],K,T,vertices,float(ev.get("orthogonality_tol",1e-3)))
        ok=backend["valid"]&backend["known"]&checks["structural_ok"]&(np.nan_to_num(backend["time_error"],nan=np.inf)<=float(ev.get("time_tol_s",1e-3)))
        bset=json.loads(backend["meta"]["settings"]) if "settings" in backend["meta"] else {};bev=bset.get("event")
        win=(int(bev["start"]),int(bev["track_end"])) if bev else None   # event runs: every denominator, gap and overlay is the event window, not the full source clip
        wt=tids[(tids>=win[0])&(tids<win[1])] if win else tids
        if win:ok&=(backend["frame_indices"]>=win[0])&(backend["frame_indices"]<win[1])
        covered=np.zeros(len(wt),bool);lookup={int(f):k for k,f in enumerate(wt)}
        for k in np.flatnonzero(ok):covered[lookup[int(backend["frame_indices"][k])]]=True
        g=gaps(wt,covered);tsum,steps=temporal(backend["frame_indices"],backend["times"],backend["poses"],ok,group)
        comparisons=[baseline_deviation(backend,ok,b,group,b["stale"]) for b in bases if not (role=="baseline" and b["name"]==path.stem)]
        overlap,iou=silhouette_overlap(backend,ok,masks,tids,sids,nearest,K,T,vertices)
        reference=next((b for b in bases if not b["stale"] and b["name"]!=path.stem),None)
        manual,miou=None,None
        if not bev:overlay(out/"evaluation"/f"{path.stem}.mp4",out/"frames",tids,sids,nearest,backend,ok,reference,K,T,info,fps,path.stem,clip.get("tracking_review"))   # event runs get ONE event-window mp4 below, not a full-clip video
        if mc or bev:
            sok=backend["known"]&checks["structural_ok"]&(np.nan_to_num(backend["time_error"],nan=np.inf)<=float(ev.get("time_tol_s",1e-3)))   # independent of backend.valid
            emc=mc
            if bev:   # event-wise control: scope window/segments/reference to the event the backend was run on (manual boxes only if that run used them)
                from pose_backends import event_control
                emc=event_control(clip,bev["name"],manual=bool(bset.get("manual_check",True)))
            manual,miou,mextra=manual_control(emc,path,backend,sok,tids,sids,nearest,offset,K,T,vertices,info["dimensions_m"])
            if bev:
                fr=bev["fit_range"];infit=(backend["frame_indices"]>=fr[0])&(backend["frame_indices"]<fr[1]);motion=(backend["frame_indices"]>=bev["start"])&(backend["frame_indices"]<bev["settled_frame"])
                manual["event"]=dict(bev,fit_frames=int(((tids>=fr[0])&(tids<fr[1])).sum()),fit_usable_rows=int((infit&sok).sum()),missing_motion_frames=[int(f) for f in tids[(tids>=bev["start"])&(tids<bev["settled_frame"])] if not np.any((backend["frame_indices"]==f)&sok)],
                    motion_usable_rows=int((motion&sok).sum()),note="fit window metrics are the segment '<event>_fit' above; frames before the actual init frame are missing data; settled context frames are pose checks only, not SysID fit data")
            manual_overlay(out/"evaluation"/f"{path.stem}_manual.mp4",out/"frames",tids,sids,nearest,offset,backend,sok,emc,miou,mextra,K,T,info,fps,path.stem)
        summary=dict(manual_control=manual,clip=name,target=label,loadable=True,runtime_s=backend["runtime_s"],metadata=backend["meta"],rows=int(len(backend["frame_indices"])),rows_outside_clip=int((~backend["known"]).sum()),
            max_time_error_s=float(np.nanmax(backend["time_error"])) if backend["known"].any() else None,
            reported_valid=int(backend["valid"].sum()),finite=int(checks["finite"].sum()),rotation_ok=int(checks["rotation_ok"].sum()),max_orthogonality_error=float(np.nanmax(np.where(checks["finite"],checks["orthogonality_error"],np.nan))) if checks["finite"].any() else None,
            positive_depth_both_views=int(checks["positive_depth"].sum()),
            visibility_diagnostic=dict(fully_inside={c:int((np.nan_to_num(checks["inside_fraction"][ok,i])>=1).sum()) for i,c in enumerate(CAMERAS)},
                median_inside_fraction={c:float(np.nanmedian(checks["inside_fraction"][ok,i])) if ok.any() else None for i,c in enumerate(CAMERAS)},
                note="per-view fraction of projected box vertices inside the image, for usable rows; diagnostic only, never a gate: clipped or single-view objects keep their pose"),
            structurally_usable=int(ok.sum()),structural_output_coverage=float(covered.mean()),clip_frames=int(len(wt)),evaluation_window=list(win) if win else None,evaluation_window_frames=int(len(wt)),source_clip_frames=int(len(tids)),
            gaps=g,longest_gap_frames=max([x[2] for x in g],default=0),
            temporal=tsum,baseline_deviation=comparisons,silhouette_overlap=overlap,symmetry=obj["symmetry"],symmetry_note=obj.get("symmetry_note"),
            structurally_usable_meaning="backend-valid, inside the clip, timestamp matches, finite right-handed rotation, all vertices in front of both cameras; says a pose exists and is well formed, not that tracking is correct",
            no_ground_truth="all numbers are descriptive or disagreement between image fits conditional on the recorded stereo baseline; none is an accuracy claim")
        (out/"evaluation"/f"{path.stem}.json").write_text(json.dumps(summary,indent=1,default=float))
        np.savez_compressed(out/"evaluation"/f"{path.stem}_perframe.npz",frame_indices=backend["frame_indices"],structurally_usable=ok,**{k:v for k,v in checks.items()},time_error_s=backend["time_error"],
            silhouette_iou=iou if iou is not None else np.full((len(ok),2),np.nan),manual_box_iou=miou if miou is not None else np.full((len(ok),2),np.nan),steps=json.dumps(steps,default=float))
        results[label]=summary;print(f"  structurally usable {summary['structurally_usable']}/{summary['clip_frames']} output coverage {summary['structural_output_coverage']:.2f} gaps {len(g)} longest {summary['longest_gap_frames']} branch changes {tsum.get('branch_changes')}",flush=True)
    (out/"evaluation"/"index.json").write_text(json.dumps({k:{f:v[f] for f in ("loadable","structurally_usable","structural_output_coverage","longest_gap_frames","runtime_s") if f in v} for k,v in results.items()},indent=1,default=float))
    return results

def event_coverage(cfg,clips):
    """One row per configured event x m3t_event output (or one row with no output): expected fit / moving frames, structural and backend-valid
    counts, missing frames, actual init frame, side offsets, reference-face metrics (from evaluation/<name>.json when present), provenance and the
    configured manual review. Backend-valid, structural-return and independent checks are separate columns; nothing here grades accuracy."""
    import csv
    from pose_backends import clip_events
    rows=[];ev=cfg.get("evaluate",{})
    for clip in clips:
        out=ROOT/cfg["output_root"]/clip["name"];obj=cfg["objects"][clip["object"]];ready=(out/"clip.json").exists()
        if ready:
            info=json.loads((out/"clip.json").read_text());cams=json.loads((out/"cameras.json").read_text());K=[np.array(cams["K_top"]),np.array(cams["K_side"])];T=np.array(cams["side_from_top"])
            with np.load(out/"timestamps.npz") as d:tids=d["top_frame_ids"].astype(int);tt=d["top_times_s"];offset=d["side_offset_s"]
            vertices=shape_points(info)
        for e in clip_events(clip):
            s,sf,fe,te=(int(e[k]) for k in ("start","settled_frame","fit_end","track_end"))
            base=dict(record_kind="event",run=clip["run"],object=clip["object"],support=obj.get("support",clip.get("support")),clip=clip["name"],event=e["name"],start=s,settled_frame=sf,fit_end=fe,track_end=te,
                review_status=(e.get("review") or {}).get("status"),review_reason=(e.get("review") or {}).get("reason"),event_note=e.get("note"),prepared=ready,
                review_provenance=clip.get("review_provenance"),review_date=str(clip.get("events_review_date")) if clip.get("events_review_date") else None,
                references_note="reference corners and image seeds are prior annotations / image fits consumed by the initializer, not independent validation")
            if not ready:rows.append(dict(base,output=None,problem="clip not prepared"));continue
            fitf=tids[(tids>=s)&(tids<fe)];movf=tids[(tids>=s)&(tids<sf)];ctxf=tids[(tids>=fe)&(tids<te)]
            base.update(expected_fit_frames=int(len(fitf)),expected_moving_frames=int(len(movf)),context_frames=int(len(ctxf)),moving_definition="start <= f < settled_frame, visual interval, not an inferred contact label",
                side_minus_top_offset_ms_fit=[round(float(1000*offset[int(np.flatnonzero(tids==f)[0])]),1) for f in fitf])
            outs=[p for p in sorted((out/"backends").glob(f"m3t_event_{e['name']}_*.npz")) if not p.stem.endswith("_SMOKE")]
            if not outs:rows.append(dict(base,output=None,problem="no m3t_event output"));continue
            for p in outs:
                b,problem=load_backend(p,tids,tt)
                if b is None:rows.append(dict(base,output=p.stem,problem=problem));continue
                checks=pose_checks(b["poses"],K,T,vertices,float(ev.get("orthogonality_tol",1e-3)));sok=b["known"]&checks["structural_ok"]&(np.nan_to_num(b["time_error"],nan=np.inf)<=float(ev.get("time_tol_s",1e-3)))
                fi=b["frame_indices"];infit=(fi>=s)&(fi<fe);inmov=(fi>=s)&(fi<sf);bset=json.loads(b["meta"]["settings"]) if "settings" in b["meta"] else {};bev=bset.get("event") or {}
                evaljs=out/"evaluation"/f"{p.stem}.json";rf=None
                if evaljs.exists():rf=((json.loads(evaljs.read_text()).get("manual_control") or {}).get("reference_face"))
                rows.append(dict(base,output=p.stem,problem=None,init_frame=bev.get("init_frame"),init_source=bev.get("candidate_source"),manual_check=bset.get("manual_check"),views=bset.get("views"),texture=bset.get("texture"),
                    returned_fit=int((infit&np.isfinite(b["poses"]).all(axis=(1,2))).sum()),structural_fit=int((infit&sok).sum()),backend_valid_fit=int((infit&b["valid"]).sum()),
                    returned_moving=int((inmov&np.isfinite(b["poses"]).all(axis=(1,2))).sum()),structural_moving=int((inmov&sok).sum()),backend_valid_moving=int((inmov&b["valid"]).sum()),
                    structural_fit_frames=[int(f) for f in fi[infit&sok]],backend_valid_fit_frames=[int(f) for f in fi[infit&b["valid"]]],missing_fit_frames=[int(f) for f in fitf if not np.any((fi==f)&sok)],
                    missing_moving_frames=[int(f) for f in movf if not np.any((fi==f)&sok)],rows_outside_event_window=int(((fi<s)|(fi>=te)).sum()),
                    reference_face=rf,reference_face_note=None if rf is None else "2D corner RMS at settled reference frames against corners that the stereo/PnP initializer itself consumed (reused prior annotation, NOT an independent test); conditional image consistency, not 3D truth",
                    validation_provenance=dict(structural_checks="finite, proper rotation, positive depth, time match (independent of the backend valid flag)",
                        consistency_checks="optional 2D reference-face / manual-box agreement; the reference corners are reused by the geometric initializer, so they are not independent",
                        manual_review="event.review in the config, if any: a raw-video review rationale with provenance, not a measured accuracy",no_automatic_grade="finite poses or high IoU are never promoted to 'accurate' or 'usable' here; no accuracy claim is made"),
                    runtime_s=b["runtime_s"]))
    for clip in clips:   # continuous full-video tracking audits (tracking_review): record_kind=tracking, event=full_recording, no event labels
        tr=clip.get("tracking_review")
        if not tr:continue
        out=ROOT/cfg["output_root"]/clip["name"];obj=cfg["objects"][clip["object"]];ready=(out/"clip.json").exists()
        base=dict(record_kind="tracking",run=clip["run"],object=clip["object"],support=clip.get("support"),clip=clip["name"],event="full_recording",start=int(clip["start"]),track_end=int(clip["end"]),
            review_status=tr.get("status"),review_reason=tr.get("reason"),review_provenance=clip.get("review_provenance"),prepared=ready,
            references_note="SAM2 mask overlap and baseline deviation are conditional on the same calibration and are image-fit consistency, not 6-D accuracy; nothing is auto-accepted from IoU")
        if not ready:rows.append(dict(base,output=None,problem="clip not prepared"));continue
        with np.load(out/"timestamps.npz") as d:tids=d["top_frame_ids"].astype(int);tt=d["top_times_s"]
        outs=[p for p in sorted((out/"backends").glob("m3t_*.npz")) if not p.stem.endswith("_SMOKE")]
        if not outs:rows.append(dict(base,output=None,problem="no m3t output"));continue
        for p in outs:
            b,problem=load_backend(p,tids,tt)
            if b is None:rows.append(dict(base,output=p.stem,problem=problem));continue
            bset=json.loads(b["meta"]["settings"]) if "settings" in b["meta"] else {};fi=b["frame_indices"];pf=out/"evaluation"/f"{p.stem}_perframe.npz";ej=out/"evaluation"/f"{p.stem}.json"
            row=dict(base,output=p.stem,problem=None,init_frame=bset.get("init_frame"),init_source=(bset.get("init_source") or {}).get("path") if isinstance(bset.get("init_source"),dict) else bset.get("init_from"),
                views=bset.get("views"),texture=bset.get("texture"),rows=int(len(fi)),returned=int(np.isfinite(b["poses"]).all(axis=(1,2)).sum()),backend_valid=int(b["valid"].sum()),source_frames=int(len(tids)),runtime_s=b["runtime_s"])
            if ej.exists():   # per-top-frame reference counts (nearest side capture per TOP frame) come from the evaluation, not from raw side capture counts
                so=(json.loads(ej.read_text()).get("silhouette_overlap") or {})
                row.update(mask_reference_frames=so.get("frames_with_nonempty_reference_mask"),missing_mask_reference_frames=so.get("frames_with_empty_or_missing_reference_mask"),
                    mask_reference_note="counted per usable top frame with its nearest side capture; mask_iou.n below is the evaluated paired-sample count, kept separate")
            if pf.exists():
                with np.load(pf,allow_pickle=False) as d:
                    sok=d["structurally_usable"].astype(bool);iou=d["silhouette_iou"].astype(float);pdp=d["positive_depth"].astype(bool);terr=d["time_error_s"].astype(float)
                row.update(structural=int(sok.sum()),positive_depth_both=int(pdp.sum()),timestamp_ok=int((np.nan_to_num(terr,nan=np.inf)<=float(ev.get("time_tol_s",1e-3))).sum()),
                    structural_coverage=float(sok.sum()/len(tids)),
                    mask_iou={c:dict(n=int(np.isfinite(iou[:,i]).sum()),median=float(np.nanmedian(iou[:,i])),p10=float(np.nanpercentile(iou[:,i],10))) if np.isfinite(iou[:,i]).any() else dict(n=0) for i,c in enumerate(CAMERAS)})
                blocks=[]
                for lo in range(int(tids[0]),int(tids[-1])+1,20):
                    hi=min(lo+20,int(clip["end"]));m=(fi>=lo)&(fi<hi);nf=int(((tids>=lo)&(tids<hi)).sum())
                    blocks.append(dict(start=lo,end=hi,frames=nf,structural=int((m&sok).sum()),top_iou_median=float(np.nanmedian(iou[m,0])) if np.isfinite(iou[m,0]).any() else None,side_iou_median=float(np.nanmedian(iou[m,1])) if np.isfinite(iou[m,1]).any() else None))
                row["blocks_20"]=blocks
                row["intervals"]=[dict(iv,frames=int(((tids>=int(iv["start"]))&(tids<int(iv["end"]))).sum()),structural=int((((fi>=int(iv["start"]))&(fi<int(iv["end"])))&sok).sum()),
                    top_iou_median=float(np.nanmedian(iou[(fi>=int(iv["start"]))&(fi<int(iv["end"])),0])) if np.isfinite(iou[(fi>=int(iv["start"]))&(fi<int(iv["end"])),0]).any() else None) for iv in tr.get("intervals") or []]
                low=np.flatnonzero(sok&np.isfinite(iou[:,0])&(iou[:,0]<0.3));row["gross_mismatch_candidates_top_iou_lt_0.3"]=dict(first_frame=int(fi[low[0]]) if len(low) else None,count=int(len(low)),frames_head=[int(f) for f in fi[low[:20]]],
                    note="raw candidate list at an arbitrary 0.3 IoU threshold for locating drift/occlusion; not a scientific ground-truth criterion")
            if ej.exists():
                e=json.loads(ej.read_text());row["baseline_deviation"]=e.get("baseline_deviation");row["gaps"]=e.get("gaps");row["longest_gap_frames"]=e.get("longest_gap_frames")
                row["baseline_note"]="deviation from the earlier silhouette image fit on frames both accept: disagreement between two image fits, not ground truth"
            rows.append(row)
    root=ROOT/cfg["output_root"];root.mkdir(parents=True,exist_ok=True)
    (root/"event_coverage.json").write_text(json.dumps(dict(dataset_review=cfg.get("dataset_review"),rows=rows,note="one row per configured event and m3t_event output; counts are availability, not accuracy"),indent=1,default=float))
    keys=sorted({k for r in rows for k in r});flat=lambda v:json.dumps(v,default=float) if isinstance(v,(list,dict)) else v
    with open(root/"event_coverage.csv","w",newline="") as fh:w=csv.DictWriter(fh,fieldnames=keys);w.writeheader();[w.writerow({k:flat(r.get(k)) for k in keys}) for r in rows]
    print(f"event coverage: {len(rows)} rows -> {root/'event_coverage.json'} / .csv");return rows

def review_video(cfg,output=None):
    """Mode review: ONE chronological top+side overlay of the prepared clip (run11 frames 30..438 = the whole source run minus the pre-release prefix
    0..29) from the canonical per-event backend NPZ only. A mesh is drawn only on rows that are backend-valid, structurally usable and inside the
    event tracking window: nothing is interpolated, no pose is carried across a gap, no baseline is drawn. Colour = configured role (PRIMARY green,
    DIAGNOSTIC amber, everything else REJECTED red, labelled as not accepted). Writes the mp4 and a JSON sidecar with the per-event drawn frames."""
    rv=cfg["review_video"];clip=next(c for c in cfg["clips"] if c["name"]==rv["clip"]);out=ROOT/cfg["output_root"]/clip["name"];ev=cfg.get("evaluate",{});tol=float(ev.get("time_tol_s",1e-3))
    info=json.loads((out/"clip.json").read_text());cams=json.loads((out/"cameras.json").read_text());K=[np.array(cams["K_top"]),np.array(cams["K_side"])];T=np.array(cams["side_from_top"])
    with np.load(out/"timestamps.npz") as d:tids=d["top_frame_ids"].astype(int);tt=d["top_times_s"];sids=d["side_frame_ids"];nearest=d["side_nearest_index"]
    vertices=shape_points(info);fps=1/np.median(np.diff(tt)) if len(tt)>1 else 15.;slow=float(rv.get("slowdown",3))
    from pose_backends import clip_events
    events=clip_events(clip);roles={n:"PRIMARY" for n in rv["primary"]}|{n:"DIAGNOSTIC" for n in rv["diagnostic"]};colour=dict(PRIMARY=(0,200,0),DIAGNOSTIC=(0,191,255),REJECTED=(0,0,255))
    poses={};records=[]
    for e in events:
        name=e["name"];role=roles.get(name,"REJECTED");s,fe,te=int(e["start"]),int(e["fit_end"]),int(e["track_end"]);path=out/"backends"/(rv.get("backend_overrides") or {}).get(name,rv["backend"].format(event=name))
        rec=dict(event=name,role=role,review_status=(e.get("review") or {}).get("status"),review_reason=(e.get("review") or {}).get("reason"),tracking_window=[s,te],fit_window=[s,fe],
            backend=path.name if path.exists() else None,drawn_frames=[],problem=None if path.exists() else "no canonical backend output")
        if path.exists():
            b,problem=load_backend(path,tids,tt)
            if b is None:rec["problem"]=problem
            else:
                fi=b["frame_indices"];ok=b["valid"]&b["known"]&pose_checks(b["poses"],K,T,vertices,float(ev.get("orthogonality_tol",1e-3)))["structural_ok"]&(np.nan_to_num(b["time_error"],nan=np.inf)<=tol)&(fi>=s)&(fi<te)
                for k in np.flatnonzero(ok):poses[int(fi[k])]=(name,role,b["poses"][k])
                rec["drawn_frames"]=[int(f) for f in fi[ok]]
        fit_frames=[int(f) for f in tids[(tids>=s)&(tids<fe)]];drawn=set(rec["drawn_frames"])
        rec.update(fit_frames=fit_frames,fit_frames_drawn=[f for f in fit_frames if f in drawn],missing_fit_frames=[f for f in fit_frames if f not in drawn],context_frames_drawn=[f for f in rec["drawn_frames"] if f>=fe])
        records.append(rec)
    output=Path(output) if output else ROOT/rv["output"];output.parent.mkdir(parents=True,exist_ok=True)
    FH=100;writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),fps/slow,(2*W,H+FH))   # black footer below the full images: no text over the objects
    if not writer.isOpened():raise RuntimeError(f"cannot open {output}")
    def wrap(text,width,scale):
        lines,cur=[],""
        for w in text.split():
            t=(cur+" "+w).strip()
            if cur and cv2.getTextSize(t,0,scale,1)[0][0]>width:lines.append(cur);cur=w
            else:cur=t
        return lines+([cur] if cur else [])
    short=lambda names:", ".join(n.replace("throw","") for n in names)
    white=(255,255,255);key=[(f"green = PRIMARY fit event ({short(rv['primary'])})",colour["PRIMARY"]),(f"   amber = DIAGNOSTIC only ({short(rv['diagnostic'])})",colour["DIAGNOSTIC"]),("   red = REJECTED, not accepted",colour["REJECTED"]),("   no mesh = no usable row",white)]
    note=wrap(f"frames {int(tids[0])}-{int(tids[-1])} of run11 rendered (0-{int(tids[0])-1} skipped: before the first release); nothing interpolated or carried across gaps; baselines not drawn; a drawn mesh is availability only, no accuracy claim",2*W-12,.42)
    for ci,f in enumerate(tids):
        f=int(f);s_=int(sids[nearest[ci]]);images=[cv2.imread(str(out/f"frames/top/{f:05d}.png")),cv2.imread(str(out/f"frames/side/{s_:05d}.png"))];e=next((x for x in events if int(x["start"])<=f<int(x["track_end"])),None);row=poses.get(f)
        if e is None:line,col="no event: handling / between releases, nothing tracked",(200,200,200)
        else:
            role=roles.get(e["name"],"REJECTED");phase="fit window" if f<int(e["fit_end"]) else "settled context, not fit data";col=colour[role]
            line=f"{e['name']} {role} ({(e.get('review') or {}).get('status')}) | {phase} | "+(("mesh = backend row, structural checks only"+(", NOT accepted" if role=="REJECTED" else "")) if row else "no mesh: missing or unusable row, nothing carried over")
        for c,(im,cam) in enumerate(zip(images,(np.eye(4),T))):
            if row is not None:
                xy,z=project(vertices,cam@row[2],K[c])
                if np.all(z>0) and np.max(abs(xy))<1e4:
                    for u,v in shape_edges(info):cv2.line(im,tuple(np.rint(xy[u]).astype(int)),tuple(np.rint(xy[v]).astype(int)),colour[row[1]],2)
            cv2.putText(im,f"{CAMERAS[c]} f{[f,s_][c]} t={tt[ci]-tt[0]:.2f}s"+(" (nearest capture, unsynced)" if c else ""),(6,18),0,.45,(0,255,255),1)
        canvas=np.vstack([np.hstack(images),np.zeros((FH,2*W,3),np.uint8)]);y=H+20
        for text in wrap(line,2*W-12,.45):cv2.putText(canvas,text,(6,y),0,.45,col,1);y+=18
        x=6
        for text,kc in key:cv2.putText(canvas,text,(x,y),0,.42,kc,1);x+=cv2.getTextSize(text,0,.42,1)[0][0]
        y+=18
        for text in note:cv2.putText(canvas,text,(6,y),0,.42,white,1);y+=18
        writer.write(canvas)
    writer.release();cap=cv2.VideoCapture(str(output));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    meta=dict(output=str(output),clip=clip["name"],source="prepared clip PNGs (distinct hardware captures) of run11; whole source run except the pre-release prefix",rendered_frame_range=[int(tids[0]),int(tids[-1])],
        frames_written=int(len(tids)),frame_count_in_file=count,frame_count_verified=count==len(tids),frame_size=[2*W,H+FH],playback_fps=fps/slow,slowdown=slow,canonical_backend=rv["backend"],backend_overrides=rv.get("backend_overrides"),roles=roles,
        review_provenance=clip.get("review_provenance"),events=records,
        meaning="drawn = backend-valid, structurally usable row inside the event tracking window; PRIMARY/DIAGNOSTIC/REJECTED are the configured review roles; a drawn mesh is availability, never accuracy; baselines are not drawn")
    output.with_suffix(".json").write_text(json.dumps(meta,indent=1,default=float))
    print(f"review video {output}: {len(tids)} frames written, {count} in file (verified {meta['frame_count_verified']}), {fps/slow:.2f} fps playback")
    for r in records:print(f"  {r['event']} {r['role']}: fit frames drawn {len(r['fit_frames_drawn'])}/{len(r['fit_frames'])} {r['fit_frames_drawn']}, missing {r['missing_fit_frames']}, context drawn {len(r['context_frames_drawn'])}"+(f" [{r['problem']}]" if r['problem'] else ""))
    return meta

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode",choices=("prepare","evaluate","coverage","review"));parser.add_argument("--config",default=str(ROOT/"configs/pose_benchmark.yaml"))
    parser.add_argument("--clips",default=None,help="comma-separated clip names (default: all)");parser.add_argument("--also-baselines",action="store_true",help="evaluate the baseline subsets through the same checks")
    parser.add_argument("--output",default=None,help="review mode: mp4 path override (default review_video.output)")
    args=parser.parse_args();cfg=yaml.safe_load(Path(args.config).read_text())
    if args.mode=="review":review_video(cfg,args.output);return
    wanted=args.clips.split(",") if args.clips else [c["name"] for c in cfg["clips"]]
    clips=[c for c in cfg["clips"] if c["name"] in wanted]
    if len(clips)!=len(wanted):raise SystemExit(f"unknown clips: {sorted(set(wanted)-{c['name'] for c in clips})}")
    if args.mode=="coverage":event_coverage(cfg,clips);return
    root=ROOT/cfg["output_root"];root.mkdir(parents=True,exist_ok=True);batch=root/f"{args.mode}_summary.json";previous=json.loads(batch.read_text()) if batch.exists() else {}
    for clip in clips:previous[clip["name"]]=prepare_clip(cfg,clip) if args.mode=="prepare" else evaluate_clip(cfg,clip,args.also_baselines)
    batch.write_text(json.dumps(previous,indent=1,default=float))

if __name__=="__main__":main()
