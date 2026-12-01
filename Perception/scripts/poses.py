"""FoundationPose register on every row of a prepared clip, each camera of poses.views (both in every stored run): one independent registration
per row from that row's SAM2 mask and aligned depth, textured LIBERO mesh, identity symmetry. Outputs per clip and camera in the clip folder's
poses/ (layout: common.CLIP_FILES):
poses/<view>.npz (rows, times, poses_cam = camera_from_object 4x4 in metres, completed, selected, per_frame_s, errors, config, mode; with
poses.table_filter on also table_filter_px and table_filter_status, see table_filter) and poses/<view>.json, a progress report. A rerun
resumes: rows already completed are kept when the recorded config (mesh content, inputs digest, rows, table filter) matches, otherwise the
job stops. With depth_lag on (config) the input depth is prepare/depth_lag.npz and the outputs are poses/<view>_lag.npz and .json, next to the
as-recorded ones; a new lag output takes the as-recorded pose of every row whose depth the correction left unchanged (<view>_lag_changed false),
when poses/<view>.npz exists and its recorded config matches the as-recorded inputs, and registers only the changed rows (rows_reused in the
progress report).

Container side (inside sia-foundationpose, from its working folder /perception = Perception/):
  python -u scripts/poses.py run --mesh assets/libero_butter_s0.01/libero_butter_visual.obj CLIP_DIR [CLIP_DIR ...]
Host side: estimate() runs that command under the GPU lock with an in-container kill timeout (scripts/pipeline.py poses).
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from common import CFG, CLIP_FILES, ROOT, VIEWS, clip_file, depth_key, lag_on, path, poses_key, rel, write_image   # also inside the container (Python 3.8)


def save_atomic(path, write):
    """Write through path.part and a rename, so an interrupted write never leaves a truncated output."""
    part = path.with_name(path.name + '.part')
    with open(part, 'wb') as f:
        write(f)
    os.replace(part, path)


def asset_files(mesh_path):
    """SHA-1 of an OBJ and of every MTL and texture map it references; a missing reference raises instead of rendering untextured."""
    out = dict(mesh=hashlib.sha1(mesh_path.read_bytes()).hexdigest(), mtl={}, textures={})
    for name in [l.split(None, 1)[1].strip() for l in mesh_path.read_text(errors='replace').splitlines() if l.startswith('mtllib ')]:
        mtl = mesh_path.parent / name
        out['mtl'][name] = hashlib.sha1(mtl.read_bytes()).hexdigest()
        for tex in [l.split()[-1] for l in mtl.read_text(errors='replace').splitlines() if l.strip().startswith('map_')]:
            out['textures'][tex] = hashlib.sha1((mtl.parent / tex).read_bytes()).hexdigest()
    return out


def view_inputs(clip, view, mesh_path, mesh_sha1, asset, key=None):
    """What FoundationPose sees for one camera of one clip (rows, times, K, BGR images, masks, depth in metres, depth validity) and the config
    recorded with its output; a resumed output must have the same config (the mesh path may differ when the mesh content is the same). key =
    the depth file (CLIP_FILES key; default: depth_lag with config depth_lag on, else depth), recorded in the config when it is not depth."""
    key = key or depth_key()
    meta = json.loads(clip_file(clip, 'record').read_text())
    data, depth_data = np.load(clip_file(clip, 'images')), np.load(clip_file(clip, key))
    rows, times = data['rows'], data['times']
    if not np.array_equal(depth_data['rows'], rows) or not np.allclose(depth_data['times'], times, rtol=0, atol=1e-9):
        raise ValueError(f'{clip.name}: depth rows/times do not match RGB')
    depth_scale = float(depth_data['scale_m_per_unit'])
    depths = depth_data[view].astype(np.float32) * depth_scale
    depth_ok = depth_data[f'{view}_depth_valid'].astype(bool) if f'{view}_depth_valid' in depth_data.files else None
    K = np.asarray(meta['cameras'][view]['K'], dtype=float).reshape(3, 3)
    images = data[view]
    bits = np.load(clip_file(clip, 'masks', view))['bits']
    masks = np.unpackbits(bits, axis=1, count=480 * 640).reshape(len(bits), 480, 640)
    digest = hashlib.sha1()   # everything the estimator sees for this view; a resumed output must have seen the same
    for a in (rows, times, K, images, bits) + tuple(a for a in (depths, depth_ok) if a is not None):
        digest.update(np.ascontiguousarray(a).tobytes())
    config = dict(run=clip.name, view=view, model='foundationpose', mode='register', frame_stride=1, limit=None, rows=len(rows),
                  mesh=os.path.relpath(mesh_path, ROOT), mesh_sha1=mesh_sha1, depth_scale_m_per_unit=depth_scale,
                  input_sha1=digest.hexdigest(), asset_files=asset, symmetry='identity', label=mesh_path.stem)
    tf = CFG['poses'].get('table_filter') or {}
    if tf.get('enabled'):   # recorded only when on, so the outputs of earlier runs (no filter) stay resumable
        config['table_filter'] = dict(margin_mm=tf['margin_mm'], min_pixels=tf['min_pixels'])
    if key != 'depth':   # likewise: the lag-corrected depth (config depth_lag)
        config['depth'] = CLIP_FILES[key]
    return dict(rows=rows, times=times, K=K, W=np.asarray(meta['cameras'][view]['W'], dtype=float), images=images, masks=masks, depths=depths,
                depth_ok=depth_ok, depth_scale=depth_scale), json.loads(json.dumps(config))


def table_plane(masks, depths, K, W):
    """The table under one camera of a clip, from the clip's own raw depth: one plane in the base frame (W), fitted to the raw depth of every row
    on the table area (x 0.30-1.0 m, |y| < 0.45 m, as series.depth_vs_plane) at 4 px steps outside the masks dilated by 25 px: start from the
    median height (points within 30 mm), then four trimmed least-squares refits (|residual| < max(3 sigma, 3 mm)). Raw depth reads too far by a
    per-camera range offset (11-23 mm), so this plane lies below the true table; heights of raw points measured from it are true heights, since
    the box carries the same offset. Returns dict(normal, d_m, sigma_mm, table_points, inliers); dict(table_points) alone below 1000 points."""
    import cv2
    v, u = np.mgrid[2:480:4, 2:640:4]
    u, v = u.ravel(), v.ravel()
    ray, kern, X = np.linalg.inv(K) @ np.stack([u, v, np.ones(u.size)]), np.ones((51, 51), np.uint8), []
    for m, z in zip(masks, depths):
        zz = z[v, u]
        keep = (zz > 0) & ~cv2.dilate(m.astype(np.uint8), kern)[v, u].astype(bool)
        X.append((W[:3, :3] @ (ray[:, keep] * zz[keep])).T + W[:3, 3])
    X = np.concatenate(X)
    X = X[(X[:, 0] > 0.30) & (X[:, 0] < 1.0) & (np.abs(X[:, 1]) < 0.45)]
    if len(X) < 1000:
        return dict(table_points=int(len(X)))
    sel = np.abs(X[:, 2] - np.median(X[:, 2])) < 0.03
    for _ in range(4):
        c = np.linalg.lstsq(np.c_[X[sel, :2], np.ones(sel.sum())], X[sel, 2], rcond=None)[0]
        res = X[:, 2] - np.c_[X[:, :2], np.ones(len(X))] @ c
        sigma = 1.4826 * np.median(np.abs(res[sel]))
        sel = np.abs(res) < max(3 * sigma, 0.003)
    nrm = np.array([-c[0], -c[1], 1.0]) / np.linalg.norm([-c[0], -c[1], 1.0])
    return dict(normal=nrm.tolist(), d_m=float(c[2] * nrm[2]), sigma_mm=round(float(sigma * nrm[2]) * 1000, 2), table_points=int(len(X)), inliers=int(sel.sum()))


def tray_plane(tray_mask, box_mask, depth, K, W, shift_mm, P, seed=0, pixels=False):
    """The tray floor in one depth image (base frame W), from the depth inside the tray mask: pixels of the tray mask eroded by P['erode_px'],
    away from the box mask (dilated by P['box_margin_px']), every P['pixel_step'] px; each point moved toward the camera by shift_mm (the same
    range shift as the box, series.shift_positions). RANSAC (P['ransac_iterations'] planes through three points, normal within
    P['max_tilt_deg'] of base z, so a wall or the handle cannot win while the floor is tilted less than that) then three trimmed least-squares
    refits (|residual| < max(3 sigma, P['inlier_mm'])). The footprint: the rays of every pixel of the tray and box masks cut with that plane, its
    centroid, long axis (in-plane principal axis, pointing to the handle side: the side with the longer tail, third moment) and extent (2nd and
    98th percentile along base x projected on the floor and across it). Returns dict (normal (z up), d_m with normal . x = d_m, points, inliers, sigma_mm, centroid,
    axis, axis_ratio, extent; with pixels=True also the pixels used and their inlier flags) or dict(points) when fewer than P['min_points']
    points or inliers."""
    import cv2
    k = P['pixel_step']
    t = cv2.erode(tray_mask.astype(np.uint8), np.ones((2 * P['erode_px'] + 1,) * 2, np.uint8)).astype(bool)
    t &= ~cv2.dilate(box_mask.astype(np.uint8), np.ones((2 * P['box_margin_px'] + 1,) * 2, np.uint8)).astype(bool)
    vv, uu = np.nonzero(t[::k, ::k])
    vv, uu = vv * k, uu * k
    z = depth[vv, uu]
    vv, uu, z = vv[z > 0], uu[z > 0], z[z > 0]
    if len(z) < P['min_points']:
        return dict(points=int(len(z)))
    ray = np.linalg.inv(K) @ np.stack([uu, vv, np.ones(len(uu))])
    X = (W[:3, :3] @ (ray * z)).T + W[:3, 3]
    u = X - W[:3, 3]
    X = X - shift_mm / 1000 * u / np.linalg.norm(u, axis=1, keepdims=True)
    rng, best, cos_max = np.random.default_rng(seed), None, np.cos(np.radians(P['max_tilt_deg']))
    for _ in range(P['ransac_iterations']):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n) * np.sign(n[2] or 1)
        if n[2] < cos_max:
            continue
        inl = np.abs((X - a) @ n) < P['inlier_mm'] / 1000
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < P['min_points']:
        return dict(points=int(len(X)))
    sel = best
    for _ in range(3):
        c = X[sel].mean(0)
        n = np.linalg.svd(X[sel] - c, full_matrices=False)[2][-1]
        n = n * np.sign(n[2])
        r = (X - c) @ n
        sigma = 1.4826 * np.median(np.abs(r[sel]))
        sel = np.abs(r) < max(3 * sigma, P['inlier_mm'] / 1000)
    out = dict(normal=n, d_m=float(n @ c), points=int(len(X)), inliers=int(sel.sum()), sigma_mm=float(sigma * 1000))
    if pixels:   # for the check image: the pixels used and which of them lie on the floor
        out['pixels'] = (uu, vv, sel)
    fv, fu = np.nonzero((tray_mask | box_mask)[::2, ::2])   # footprint: every pixel of both masks (2 px steps) cut with the plane
    ray = W[:3, :3] @ (np.linalg.inv(K) @ np.stack([fu * 2, fv * 2, np.ones(len(fu))]))
    s = (out['d_m'] - n @ W[:3, 3]) / (n @ ray)
    F = (W[:3, 3][:, None] + ray * s).T[s > 0]
    if len(F) >= P['min_points']:
        m = F.mean(0)
        w, V = np.linalg.eigh(np.cov((F - m).T))
        axis = V[:, -1] - (V[:, -1] @ n) * n
        axis /= np.linalg.norm(axis)
        axis *= np.sign(np.mean(((F - m) @ axis) ** 3)) or 1
        xw = np.array([1., 0, 0]) - n[0] * n   # extent along base x on the floor and across it (the camera tray frame's axes)
        xw /= np.linalg.norm(xw)
        a, b = (F - m) @ xw, (F - m) @ np.cross(n, xw)
        out.update(centroid=m, axis=axis, axis_ratio=float(np.sqrt(w[-1] / max(w[-2], 1e-12))),
                   extent=np.percentile(np.c_[a, b], [2, 98], axis=0).T.ravel())   # [x_lo, x_hi, y_lo, y_hi] m
    return out


def plane_heights(depth, K, W, plane, vv, uu):
    """Height (m) above table_plane() of the raw-depth points of the pixels (vv, uu) of one depth image; NaN where the depth is missing (0)."""
    z = depth[vv, uu]
    P = (W[:3, :3] @ (np.linalg.inv(K) @ np.stack([uu, vv, np.ones(uu.size)]) * z)).T + W[:3, 3]
    return np.where(z > 0, P @ np.array(plane['normal']) - plane['d_m'], np.nan)


def table_filter(masks, depths, K, W, margin_mm, min_pixels):
    """Mask pixels whose depth lies on the table, removed before FoundationPose sees a row (poses.table_filter in configs/pipeline.yaml; the
    stored masks in prepare/ stay unchanged). The table is table_plane(), from the clip's own raw depth, so the raw-depth range offset (11-23 mm
    per camera and calibration) needs no correction: the box and the table carry the same offset. A mask pixel with depth whose point lies less
    than margin_mm above that plane is removed. Tolerance, measured on six clips of four calibrations: plane residual sigma 2.0-3.5 mm, top face
    of a box at rest 21-28 mm above the plane (box 24-26 mm thick), so margin_mm 8 removes the table (about 2.3-4 sigma) and keeps the top face
    and the upper part of the sides. A row left with fewer than min_pixels mask pixels keeps its unfiltered mask (fallback). Returns the masks
    given to FoundationPose, per row [mask pixels, removed pixels] and status ('filtered' or 'fallback: ...'), and the plane."""
    plane = table_plane(masks, depths, K, W)
    px, status = np.zeros((len(masks), 2), int), []
    if 'normal' not in plane:
        return masks, px, ['fallback: no table plane (%d table points)' % plane['table_points']] * len(masks), plane
    out = masks.copy()
    for i, (m, z) in enumerate(zip(masks, depths)):
        vv, uu = np.nonzero(m & (z > 0))
        low = plane_heights(z, K, W, plane, vv, uu) < margin_mm / 1000
        px[i] = int(m.sum()), int(low.sum())
        if px[i, 0] - px[i, 1] < min_pixels:
            status.append('fallback: %d px left (< %d)' % (px[i, 0] - px[i, 1], min_pixels))
            continue
        out[i][vv[low], uu[low]] = 0
        status.append('filtered')
    return out, px, status, plane


def same_config(recorded, config):
    """A recorded run config matches this one. The mesh is compared by content (mesh_sha1, asset_files), not by its path, and the clip by what
    FoundationPose saw (input_sha1, rows), not by its folder name (run), so a renamed clip folder or a moved mesh still resumes."""
    return {k: v for k, v in recorded.items() if k not in ('mesh', 'run')} == {k: v for k, v in config.items() if k not in ('mesh', 'run')}


def reuse_recorded(clip, view, mesh_path, mesh_sha1, asset, n, rows, times):
    """depth_lag on, a new lag output: the as-recorded poses (poses/<view>.npz) of the rows whose depth the correction left unchanged, when that
    output saw exactly the as-recorded inputs (its config matches view_inputs on depth.npz) and has the same rows; None otherwise."""
    f = clip_file(clip, 'poses', view)
    if not f.exists():
        return None
    _, cfg0 = view_inputs(clip, view, mesh_path, mesh_sha1, asset, key='depth')
    with np.load(f, allow_pickle=False) as old:
        if not same_config(json.loads(str(old['config'])), cfg0) or not (np.array_equal(old['rows'], rows) and np.array_equal(old['times'], times)):
            print(clip.name, view, f'{rel(f)} does not match the as-recorded inputs: every row is registered on the lag-corrected depth', flush=True)
            return None
        changed = np.load(clip_file(clip, 'depth_lag'))[f'{view}_lag_changed'].astype(bool)
        keep = np.flatnonzero(~changed & old['completed'].astype(bool))
        return dict(rows=keep, poses=old['poses_cam'].copy(), per_frame_s=old['per_frame_s'].copy(), errors=[str(e) for e in old['errors']], mode=[str(m) for m in old['mode']],
                    file=rel(f), note=dict(rows=int(len(keep)), changed_rows=int(changed.sum()), source=rel(f),
                                           rule='rows whose lag-corrected depth equals the recorded depth keep the as-recorded pose'))


def register_view(model, clip, view, mesh_path, mesh_sha1, asset, model_load_s):
    """All rows of one camera of one clip, checkpointed after every row."""
    import torch
    d, config = view_inputs(clip, view, mesh_path, mesh_sha1, asset)
    rows, times, K, images, masks, depths, depth_ok, depth_scale = (d[k] for k in ('rows', 'times', 'K', 'images', 'masks', 'depths', 'depth_ok', 'depth_scale'))
    n = len(rows)
    table = {}   # per-row record of the table filter, written with the poses when it is on
    if 'table_filter' in config:
        masks, px, status, plane = table_filter(masks, depths, K, d['W'], config['table_filter']['margin_mm'], config['table_filter']['min_pixels'])
        table = dict(table_filter_px=px, table_filter_status=np.array(status))
        print(clip.name, view, f'table filter: plane sigma {plane.get("sigma_mm")} mm, {status.count("filtered")}/{n} rows filtered, '
              f'{int(px[:, 1].sum())} of {int(px[:, 0].sum())} mask pixels removed', flush=True)
    out, side = clip_file(clip, poses_key(), view, make=True), clip_file(clip, poses_key(log=True), view)
    selected = np.ones(n, bool)
    poses, per_frame_s, completed, errors, mode, invocations = np.full((n, 4, 4), np.nan), np.full(n, np.nan), np.zeros(n, bool), [''] * n, [''] * n, []
    reused = None
    if lag_on() and not out.exists():
        reused = reuse_recorded(clip, view, mesh_path, mesh_sha1, asset, n, rows, times)
        if reused is not None:
            k = reused['rows']
            poses[k], per_frame_s[k], completed[k] = reused['poses'][k], reused['per_frame_s'][k], True
            for i in k:
                errors[i], mode[i] = reused['errors'][i], reused['mode'][i]
            print(clip.name, view, f"lag-corrected depth: {len(k)} of {n} rows unchanged, their as-recorded poses taken over from {reused['file']}", flush=True)
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            if not same_config(json.loads(str(old['config'])), config) or not (np.array_equal(old['rows'], rows) and np.array_equal(old['times'], times)):
                raise SystemExit(f'{out}: recorded config or rows/times differ from this invocation; refusing to mix outputs')
            poses, per_frame_s, completed = old['poses_cam'].copy(), old['per_frame_s'].copy(), old['completed'].copy()
            errors, mode = [str(e) for e in old['errors']], [str(m) for m in old['mode']]
        invocations = (json.loads(side.read_text()) if side.exists() else {}).get('invocations', [])
    todo = [i for i in range(n) if not completed[i]]

    def checkpoint():
        failed = completed & (np.array(errors) != '')
        save_atomic(out, lambda f: np.savez_compressed(f, rows=rows, times=times, poses_cam=poses, completed=completed, selected=selected, per_frame_s=per_frame_s,
                                                       errors=np.array(errors), config=np.array(json.dumps(config)), mode=np.array(mode), **table))
        report = dict(model='foundationpose', depth_scale_m_per_unit=depth_scale, source_view=view, model_load_s=model_load_s, fp_mode='register', config=config,
                      depth=config.get('depth', CLIP_FILES['depth']),
                      status='in_progress' if (~completed).any() else 'complete', rows=n, selected=n, pending=int((~completed).sum()), failed=int(failed.sum()),
                      finite_poses=int((completed & ~failed & np.isfinite(poses).all(axis=(1, 2))).sum()), invocations=invocations,
                      note='completed counts rows that were run, failed ones included; finite_poses is availability only')
        if reused is not None or (side.exists() and 'rows_reused' in json.loads(side.read_text())):
            report['rows_reused'] = reused['note'] if reused is not None else json.loads(side.read_text())['rows_reused']
        if table:
            report['table_filter'] = dict(plane=plane, rows_filtered=status.count('filtered'), rows_fallback=n - status.count('filtered'),
                                          mask_px=int(px[:, 0].sum()), removed_px=int(px[:, 1].sum()))
        save_atomic(side, lambda f: f.write(json.dumps(report, indent=2).encode()))

    if not todo:
        if not out.exists():   # every row taken over from the as-recorded poses: write the lag output anyway
            checkpoint()
        print(clip.name, view, f'nothing to do: all {n} rows of {out.parent.name}/{out.name} are completed', flush=True)
        return
    invocations.append(dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), model_load_s=model_load_s, evaluated=0))
    started = time.perf_counter()
    for k, i in enumerate(todo, 1):
        poses[i], per_frame_s[i], errors[i], mode[i] = np.nan, np.nan, '', ''
        if depth_ok is not None and not depth_ok[i]:
            errors[i] = ('DepthInvalid: depth frame zeroed at preparation (RGB-depth capture offset over its limit); not estimated' if 'depth' not in config else
                         'DepthInvalid: no depth (zeroed at preparation, or the lag correction\'s shifted depth frame was never saved); not estimated')
        else:
            t0 = time.perf_counter()
            try:
                rgb = np.ascontiguousarray(images[i][..., ::-1])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                mode[i] = 'register'
                if not masks[i].any():
                    raise ValueError('empty SAM2 mask')
                poses[i] = model.estimate(rgb, K, masks[i], depths[i])
                torch.cuda.synchronize()
            except Exception as e:
                poses[i] = np.nan
                errors[i] = f'{type(e).__name__}: {e}'
            per_frame_s[i] = time.perf_counter() - t0
        completed[i] = True
        invocations[-1]['evaluated'] += 1
        checkpoint()
        each = (time.perf_counter() - started) / k   # progress on one line: frames done, pace and time left for this camera
        print(f'\r{clip.name} {view}: frame {k}/{len(todo)}, {each:.1f} s per frame, about {each * (len(todo) - k):.0f} s left   ', end='', flush=True)
    print(flush=True)
    print(clip.name, view, f'evaluated {len(todo)} now; completed {int(completed.sum())}/{n} rows, {int((completed & (np.array(errors) != "")).sum())} with errors '
          f'-> {out.parent.name}/{out.name}', flush=True)


def run(mesh, clips, threads=4, seed=0):
    """Container side: load FoundationPose once, then register every row of each camera of poses.views (both in every stored run) of each clip
    folder."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    import torch
    from pose_backends import FoundationPoseRGBD
    mesh_path = Path(mesh) if Path(mesh).is_absolute() else ROOT / mesh
    mesh_sha1, asset = hashlib.sha1(mesh_path.read_bytes()).hexdigest(), asset_files(mesh_path)
    model = FoundationPoseRGBD(mesh_path, symmetry_tfs=np.eye(4)[None])   # textured mesh: identity symmetry, no hypothesis pruning
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print('loading the FoundationPose model (about half a minute, no progress shown) ...', flush=True)
    t0 = time.perf_counter()
    model._load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    print(f'model loaded in {load_s:.0f} s', flush=True)
    for c in clips:
        for view in CFG['poses']['views']:
            register_view(model, Path(c) if Path(c).is_absolute() else ROOT / c, view, mesh_path, mesh_sha1, asset, load_s)


def pose_check(clip):
    """The pose check image of a clip (CLIP_FILES pose_check), to review the FoundationPose registrations by eye: one tile per row (left | right), each a 3x crop
    around the mask, brightened for viewing only, with the box of the estimated pose projected into the image in green (its long +x axis in red,
    which shows a 180 degree flip between rows) and the SAM2 mask outline in thin yellow. NO POSE in red where the row was not completed."""
    import cv2
    clip = Path(clip)
    meta = json.loads(clip_file(clip, 'record').read_text())
    inp = dict(np.load(clip_file(clip, 'images')))   # read once: each access of an npz member decompresses it again
    ext = np.array(meta['dimensions_m']) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * ext
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.count_nonzero(corners[a] != corners[b]) == 1]
    from clips import drawn_rows
    half, zoom, font, tiles = 70, 3, cv2.FONT_HERSHEY_SIMPLEX, []
    est = {v: np.load(clip_file(clip, poses_key(), v)) for v in VIEWS if clip_file(clip, poses_key(), v).exists()}
    bits = {v: np.load(clip_file(clip, 'masks', v))['bits'] for v in VIEWS}
    for i in drawn_rows(len(inp['rows'])):
        row, pair = inp['rows'][i], []
        for v in VIEWS:
            K = np.array(meta['cameras'][v]['K'])
            mask = np.unpackbits(bits[v][i], count=480 * 640).reshape(480, 640)
            ys, xs = np.nonzero(mask)
            cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (320, 240)
            cx, cy = min(max(cx, half), 640 - half), min(max(cy, half), 480 - half)
            box = np.s_[cy - half:cy + half, cx - half:cx + half]
            crop = cv2.resize(cv2.convertScaleAbs(inp[v][i][box], alpha=2), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(cv2.resize(mask[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(crop, cs, -1, (0, 255, 255), 1)
            ok = v in est and bool(est[v]['completed'][i]) and np.isfinite(est[v]['poses_cam'][i]).all()
            if ok:
                T = est[v]['poses_cam'][i]
                pts = np.vstack([corners, [[0, 0, 0], [ext[0], 0, 0]]]) @ T[:3, :3].T + T[:3, 3]
                ok = bool((pts[:, 2] > 0.05).all())
            if ok:
                uv = pts @ K.T
                uv = np.round(((uv[:, :2] / uv[:, 2:]) - [cx - half, cy - half]) * zoom).astype(int)
                for a, b in edges:
                    cv2.line(crop, tuple(uv[a]), tuple(uv[b]), (0, 255, 0), 1, cv2.LINE_AA)
                cv2.line(crop, tuple(uv[8]), tuple(uv[9]), (0, 0, 255), 2, cv2.LINE_AA)
                text, colour = f'{v} z {T[2, 3]:.3f} m', (0, 255, 255)
            else:
                text, colour = f'{v} NO POSE', (0, 0, 255)
            cv2.putText(crop, text, (4, crop.shape[0] - 6), font, 0.45, colour, 1)
            pair.append(crop)
        tile = np.hstack(pair)
        cv2.putText(tile, f'{i}: row {row}  {inp["step_start_s"][i]:.3f} s', (4, 14), font, 0.45, (0, 255, 255), 1)
        tiles.append(tile)
    per, (h, w) = 4, tiles[0].shape[:2]
    sheet = np.zeros((-(-len(tiles) // per) * h, per * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        sheet[(k // per) * h:(k // per + 1) * h, (k % per) * w:(k % per + 1) * w] = t
    return write_image(clip_file(clip, 'pose_check', make=True), sheet)


def pose_checks(clip):
    """Pose checks of one clip from its files (host side; thresholds: checks in the config): rows without a pose per camera, and rest rows (after
    the last motion row) whose box lies below the table, i.e. whose lowest corner is more than checks.below_table_rest_mm under table_plane() of
    the clip's own raw depth (raw poses and that plane carry the same depth offset, so no correction is needed). With depth_lag on: the lag
    poses; rows that lost their depth to the lag correction's frame shift are counted apart from the rows without a pose, and the slide rows
    whose lowest corner lies more than analysis.below_table_mm under that plane are compared between the lag poses and the as-recorded ones."""
    from common import check
    K_, clip = CFG['checks'], Path(clip)
    meta, dz = json.loads(clip_file(clip, 'record').read_text()), np.load(clip_file(clip, depth_key()))
    mot = sorted({int(k) for ix in (meta.get('motion_review') or {}).get('clip_indices', []) for k in ix})
    ext = np.array(CFG['assets']['mesh_extents_m'])
    missing, below, lowest, rest_n, lost, slide_below = {}, {}, {}, {}, {}, {}
    if lag_on():
        dz0 = np.load(clip_file(clip, 'depth'))
        from series import phases
        from clips import motion_of
        im = np.load(clip_file(clip, 'images'))
        ph = phases(meta, im['step_start_s'], len(im['rows']), motion_of(meta['clip']))
    for v in [v for v in VIEWS if clip_file(clip, poses_key(), v).exists()]:
        q = np.load(clip_file(clip, poses_key(), v))
        ok = q['selected'].astype(bool) & q['completed'].astype(bool) & np.isfinite(q['poses_cam']).all((1, 2))
        gone = np.zeros(len(ok), bool)
        if lag_on():   # rows whose depth the lag correction's frame shift took away (no shifted frame saved): not estimated by design
            gone = dz0[f'{v}_depth_valid'].astype(bool) & ~dz[f'{v}_depth_valid'].astype(bool)
            lost[v] = int(gone.sum())
        missing[v] = int((~ok & ~gone).sum())
        rest = [k for k in range(len(ok)) if k > (mot[-1] if mot else -1) and ok[k]]
        masks = np.unpackbits(np.load(clip_file(clip, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
        K, W = np.array(meta['cameras'][v]['K'], float), np.array(meta['cameras'][v]['W'], float)
        plane = table_plane(masks, dz[v].astype(np.float32) * float(dz['scale_m_per_unit']), K, W)
        if 'normal' not in plane or not rest:
            continue
        n, T = np.array(plane['normal']), np.einsum('ij,njk->nik', W, q['poses_cam'][rest])
        h = (T[:, :3, 3] @ n - plane['d_m'] - 0.5 * np.abs(np.einsum('i,nij->nj', n, T[:, :3, :3])) @ ext) * 1000   # lowest corner above the plane, mm
        below[v], lowest[v], rest_n[v] = int((h < -K_['below_table_rest_mm']).sum()), round(float(h.min()), 1), len(rest)
        if lag_on() and clip_file(clip, 'poses', v).exists():   # slide rows below the table: lag poses against the as-recorded poses
            cnt = {}
            for name, qq in (('lag', q), ('recorded', np.load(clip_file(clip, 'poses', v)))):
                okk = qq['completed'].astype(bool) & np.isfinite(qq['poses_cam']).all((1, 2))
                ks = [k for k in range(len(okk)) if ph[k] == 'slide' and okk[k]]
                if ks:
                    Ts = np.einsum('ij,njk->nik', W, qq['poses_cam'][ks])
                    hs = (Ts[:, :3, 3] @ n - plane['d_m'] - 0.5 * np.abs(np.einsum('i,nij->nj', n, Ts[:, :3, :3])) @ ext) * 1000
                    cnt[name] = (int((hs < -CFG['analysis']['below_table_mm']).sum()), len(ks))
            if len(cnt) == 2:
                slide_below[v] = cnt
    n_rows, look = len(ok), f"{rel(clip_file(clip, 'pose_check'))} (poses --pose-check)"
    out = [check('rows without a pose', max(missing.values()) <= K_['rows_without_pose'],
                 ', '.join(f'{v} {k} of {n_rows}' + (f' (and {lost[v]} without depth after the lag frame shift)' if lost.get(v) else '') for v, k in missing.items()),
                 f"at most {K_['rows_without_pose']} per camera" if K_['rows_without_pose'] else 'none', f"{look} and the errors in {rel(clip_file(clip, poses_key(log=True), 'left'))} / right",
                 clip.name, x=dict(missing=missing, lost_to_lag_frame_shift=lost) if lost else missing)]
    for v, cnt in slide_below.items():
        out.append(check(f'{v}: slide poses below the table, lag-corrected against as recorded', cnt['lag'][0] <= cnt['recorded'][0],
                         f"{cnt['lag'][0]} of {cnt['lag'][1]} against {cnt['recorded'][0]} of {cnt['recorded'][1]} slide rows",
                         f"no more than as recorded (lowest corner more than {CFG['analysis']['below_table_mm']} mm under the clip's own table)", look, clip.name, x=cnt))
    if below:
        out.append(check('poses below the table at rest', not any(below.values()),
                         ', '.join(f'{v} {below[v]} of {rest_n[v]} rest rows (lowest corner {lowest[v]:+.1f} mm)' for v in below),
                         f"no lowest corner more than {K_['below_table_rest_mm']} mm under the clip's own table", look, clip.name, x=lowest))
    else:
        out.append(check('poses below the table at rest', True, 'not checked (no rest row with a pose, or no table plane)', 'rest rows with poses', item=clip.name))
    return out


def estimate(clip_dirs):
    """Host side: run() in the FoundationPose container under the shared GPU lock, killed (whole process group) after poses.timeout_s; leftovers
    of this script are killed in the container before the lock is released. Starts the container if needed and stops it again if it started it."""
    c, P = CFG['containers'], CFG['poses']
    name = c['foundationpose']
    cfg = os.environ.get('PERCEPTION_CONFIG')   # the container reads the same config (poses.table_filter): a path under Perception/
    if cfg and rel(path(cfg)).startswith('..'):
        raise SystemExit(f'PERCEPTION_CONFIG {cfg} is outside Perception/, which the container does not see')
    env = f"-e {c['python_env']}" + (f' -e PERCEPTION_CONFIG={rel(path(cfg))}' if cfg else '')
    running = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name], capture_output=True, text=True).stdout.strip() == 'true'
    if not running:
        subprocess.run(['docker', 'start', name], check=True, capture_output=True)
    args = ' '.join(rel(Path(d)) for d in clip_dirs)
    inner = (f"docker exec {env} {name} timeout -s KILL {P['timeout_s']} python -u scripts/poses.py run --mesh {CFG['assets']['mesh']} "
             f"--threads {P['threads']} --seed {P['seed']} {args}; rc=$?; docker exec {name} pkill -KILL -f 'scripts/poses.py run' >/dev/null 2>&1; exit $rc")
    try:
        return subprocess.run(['flock', CFG['paths']['gpu_lock'], 'bash', '-c', inner]).returncode
    finally:
        if not running:
            subprocess.run(['docker', 'stop', name], capture_output=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['run'])
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('clips', nargs='+')
    a = ap.parse_args()
    run(a.mesh, a.clips, a.threads, a.seed)
