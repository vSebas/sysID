"""Depth-colour gap correction (config depth_lag). The depth image lags its colour image by a few milliseconds, so on a moving box the depth sits
behind the colour mask. One stage, between prepare and poses, in two steps:

  pipeline.py correct --set NAME [--clips a,b]  1. measures the gap per run and camera from the set's own throws (measure): writes
                                                <set folder>/lag_<set>.json and prints the values;
                                                2. writes prepare/depth_lag.npz next to prepare/depth.npz (never over it) and the two check images
                                                (check_images), with the values of depth_lag.values where the config has an entry for the clip,
                                                run or clip set (or the explicit opt-out `recorded`: the recorded depth is kept), else with the
                                                values just measured. A throw with neither stops the stage before anything is written.

Lag method (first measured in the archived test depth_lag): per row and camera, the colour mask and the box in the depth image (pixels within 60 px of the mask that lie
8-60 mm above the clip's own raw table plane, poses.table_plane; the connected blob overlapping the mask's 45 px surroundings most, 0.3-3x the
mask area) are both cut by the plane 13 mm above the table along their camera rays; offset = blob centroid minus mask centroid on that plane,
minus the clip's rest offset (median over at least 3 rest rows; a clip whose rest offset exceeds 30 mm is not measured: the blob is another
object); along = its part along the box's motion (the mask centroid's velocity on that plane, central differences on the camera's capture
times); lag = -along / speed on slide rows faster than depth_lag.min_speed_m_s (|along| over 60 mm: another object, left out). Rows whose depth
belongs to another capture (> 5 ms), whose mask touches the border or that repeat the camera's previous capture are not measured. Per run and
camera: the median lag and the two-part fit along = a + b x speed (time part -b ms, constant part a mm), on the recorded depth and, for a camera
whose median lag exceeds half its capture interval, also on the depth frame one capture later (the frame counter).

Correction, one form for both cameras and every row of depth_lag.phases that has a mask: optionally the camera's depth frame frame_shift
captures later (the frame counter; a frame never saved or past the end leaves the row without depth, flagged in <view>_depth_valid), then the
pixels within region_px of the box mask and of its shifted copy are moved by the box's 3D displacement over the lag from the two-camera track
(two_view_centroids: lag_ms x the velocity of the two cameras' mask-centroid crossing, minus const_mm along it when faster than min_speed_m_s),
vertical part included, each moved depth value moved by the displacement's part along the camera axis (move_3d). A row without a crossing
velocity (the other camera's mask missing or more than 50 ms away, or a velocity above V_MAX_M_S) gets the same shift from the mask centroid's
velocity on the plane 13 mm above the clip's own table plane, table-parallel, each moved depth value scaled so that its point keeps its height:
z_new = z_old (n . R K^-1 p_src) / (n . R K^-1 p_dst) (move_height_preserving). Rest and pre-release rows keep their recorded depth unless listed
in depth_lag.phases. depth_lag.npz has the keys of depth.npz
(depth_rows and depth_valid of the corrected depth) plus <view>_lag_changed (rows whose depth differs from depth.npz) and lag_correction (JSON
per camera: values and where they came from, rows moved (3D form / table-parallel form), rows left without depth, and the lag method's
measurements before and after: median lag, misalignment along the motion and share of the mask at table depth on fast slide rows).

Check images (check_images, written by correct and refreshed by poses), per camera: prepare/stage_check_<view>.jpg, one row per frame with the
full frames at half size: colour with the mask outline (green) | recorded depth | corrected depth (dark = near; black = no depth) | colour with
the registered object drawn in magenta (once the poses exist); and prepare/lag_check_<view>.jpg, the flight and slide frames zoomed around the
box, the depth drawn as height above the clip's own table plane (colour scale of clips.depth_check): colour | recorded depth | corrected depth,
mask outline green, the registered object in magenta. A gap that is corrected shows as the depth's box moving from behind the mask onto it."""
import json
from pathlib import Path
import numpy as np
from common import CFG, VIEWS, check, clip_file, motion_of, path, rel, write_image, write_json

RECORDED = 'recorded'   # depth_lag.values entry: explicit opt-out, the recorded depth is kept
MEASURED = {}           # the values `correct` measured on its clip set, per run and per clip set: used where depth_lag.values has no entry

H_MID, H_LO, H_HI, MARGIN = 0.013, 0.008, 0.060, 60   # m, m, m, px (the lag method's planes and window)
PAIR_MS, BIAS_MAX_MM, OUTLIER_MM = 5.0, 30.0, 60.0
V_MAX_M_S = 4.0         # a two-camera crossing velocity above this is not a throw (hand throws reach 3 m/s; faster values come from two captures a few
                        # milliseconds apart or a bad crossing) and counts as no crossing velocity: the row takes the table-parallel shift


def settings():
    return CFG.get('depth_lag') or {}


def plane_points(K, W, plane, uu, vv, h):
    """World points where the camera rays of pixels (uu, vv) cut the plane h above the table plane."""
    n, d = np.array(plane['normal']), plane['d_m'] + h
    ray = W[:3, :3] @ (np.linalg.inv(K) @ np.stack([uu, vv, np.ones(len(uu))]))
    s = (d - n @ W[:3, 3]) / (n @ ray)
    return (W[:3, 3][:, None] + ray * s).T


def depth_blob(depth, K, W, plane, mask):
    """Pixels of the box in the depth image: 8-60 mm above the table within MARGIN px of the mask's box, the connected blob that overlaps the
    mask's 45 px surroundings most, 0.3-3x the mask area (None otherwise)."""
    import cv2
    from poses import plane_heights
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(ys.min() - MARGIN, 0), min(ys.max() + MARGIN, 479), max(xs.min() - MARGIN, 0), min(xs.max() + MARGIN, 639)
    vv, uu = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    h = plane_heights(depth, K, W, plane, vv.ravel(), uu.ravel()).reshape(vv.shape)
    n, lab, _, _ = cv2.connectedComponentsWithStats(((h > H_LO) & (h < H_HI)).astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    near = cv2.dilate(mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8), np.ones((91, 91), np.uint8)).astype(bool)
    k = 1 + int(np.argmax([np.sum(near & (lab == j)) for j in range(1, n)]))
    by, bx = np.nonzero(lab == k)
    if not 0.3 <= len(bx) / mask.sum() <= 3:
        return None
    return bx + x0, by + y0


def project(K, W, X):
    Xc = (X - W[:3, 3]) @ W[:3, :3]
    p = Xc @ K.T
    return p[..., :2] / p[..., 2:3]


def shifted(mask, dx, dy):
    out = np.zeros_like(mask)
    h, w = mask.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def move_height_preserving(dep, mask, d, K, W, nrm, region_px):
    """The depth pixels within region_px of the mask and of its copy shifted back by d, moved by the whole-pixel shift d; each moved value
    scaled so that its point keeps its height above the table plane (normal nrm). Missing depth (0) stays missing."""
    import cv2
    dx, dy = int(round(d[0])), int(round(d[1]))
    if dx == 0 and dy == 0:
        return dep
    region = cv2.dilate((mask | shifted(mask, -dx, -dy)).astype(np.uint8), np.ones((2 * region_px + 1,) * 2, np.uint8)).astype(bool)
    ys, xs = np.nonzero(region)
    sy, sx = ys - dy, xs - dx
    ok = (sy >= 0) & (sy < dep.shape[0]) & (sx >= 0) & (sx < dep.shape[1])
    ys, xs, sy, sx = ys[ok], xs[ok], sy[ok], sx[ok]
    M = W[:3, :3] @ np.linalg.inv(K)
    ratio = (nrm @ (M @ np.stack([sx, sy, np.ones(len(sx))]))) / (nrm @ (M @ np.stack([xs, ys, np.ones(len(xs))])))
    vals = dep[sy, sx].astype(np.float64)
    out = dep.copy()
    out[ys, xs] = np.where(vals > 0, np.round(vals * ratio), 0).astype(dep.dtype)
    return out


def move_3d(dep, mask, d, dz_raw, region_px):
    """The depth pixels within region_px of the mask and of its copy shifted back by d, moved by the whole-pixel shift d, each value moved by
    dz_raw (raw units) along the camera axis: the box's 3D displacement over the lag, vertical part included."""
    import cv2
    dx, dy = int(round(d[0])), int(round(d[1]))
    region = cv2.dilate((mask | shifted(mask, -dx, -dy)).astype(np.uint8), np.ones((2 * region_px + 1,) * 2, np.uint8)).astype(bool)
    ys, xs = np.nonzero(region)
    sy, sx = ys - dy, xs - dx
    ok = (sy >= 0) & (sy < dep.shape[0]) & (sx >= 0) & (sx < dep.shape[1])
    ys, xs, sy, sx = ys[ok], xs[ok], sy[ok], sx[ok]
    vals = dep[sy, sx].astype(np.float64)
    out = dep.copy()
    out[ys, xs] = np.where(vals > 0, np.clip(np.round(vals + dz_raw), 1, np.iinfo(dep.dtype).max), 0).astype(dep.dtype)
    return out


def two_view_centroids(L):
    """Per camera and row, without depth and without a pose: the crossing of the two cameras' mask-centroid rays (the other camera's ray
    interpolated in time between its bracketing rows, at most 50 ms apart), at the row's capture time plus the row time of the centroid's
    image row (friction.row_time_ms_per_row); its velocity (central differences within 0.1 s, else one-sided within 0.07 s).
    Returns {camera: dict(X [n,3] m, miss [n] m, t [n] s, vel [n,3] m/s)}; None without both cameras' masks."""
    F = CFG['friction']
    n, geo = L['n'], {}
    for v in VIEWS:
        K, W = np.array(L['meta']['cameras'][v]['K'], float), np.array(L['meta']['cameras'][v]['W'], float)
        px, t = np.full((n, 2), np.nan), np.full(n, np.nan)
        for k in range(n):
            if L['masks'][v][k].any():
                ys, xs = np.nonzero(L['masks'][v][k])
                px[k] = xs.mean(), ys.mean()
                t[k] = L['times'][v][k] + F['row_time_ms_per_row'] * 1e-3 * (px[k, 1] - F['row_time_reference_row'])
        dirs = np.full((n, 3), np.nan)
        fin = np.isfinite(px).all(1)
        if fin.any():
            d = (W[:3, :3] @ (np.linalg.inv(K) @ np.c_[px[fin], np.ones(fin.sum())].T)).T
            dirs[fin] = d / np.linalg.norm(d, axis=1, keepdims=True)
        geo[v] = dict(c=W[:3, 3], t=t, dirs=dirs)
    if not all(np.isfinite(geo[v]['t']).sum() >= 2 for v in VIEWS):
        return None
    out = {}
    for v in VIEWS:
        w = 'right' if v == 'left' else 'left'
        A, B = geo[v], geo[w]
        okB = np.isfinite(B['t']) & np.isfinite(B['dirs']).all(1)
        tB, dB = B['t'][okB], B['dirs'][okB]
        order = np.argsort(tB)
        tB, dB = tB[order], dB[order]
        X, miss = np.full((n, 3), np.nan), np.full(n, np.nan)
        for k in range(n):
            if not np.isfinite(A['t'][k]):
                continue
            j = np.searchsorted(tB, A['t'][k])
            if j == 0 or j >= len(tB) or tB[j] - tB[j - 1] > 0.05:
                continue
            wgt = (A['t'][k] - tB[j - 1]) / (tB[j] - tB[j - 1])
            d2 = (1 - wgt) * dB[j - 1] + wgt * dB[j]
            d2 /= np.linalg.norm(d2)
            d1 = A['dirs'][k]
            wv = A['c'] - B['c']
            a, b, cc = d1 @ d1, d1 @ d2, d2 @ d2
            dd, e = d1 @ wv, d2 @ wv
            den = a * cc - b * b
            if abs(den) < 1e-12:
                continue
            s1, s2 = (b * e - cc * dd) / den, (a * e - b * dd) / den
            p1, p2 = A['c'] + s1 * d1, B['c'] + s2 * d2
            X[k], miss[k] = 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))
        vel = np.full((n, 3), np.nan)
        for k in range(n):
            a_, b_ = k - 1, k + 1
            if a_ >= 0 and b_ < n and np.isfinite(X[[a_, b_]]).all() and A['t'][b_] - A['t'][a_] < 0.1:
                vel[k] = (X[b_] - X[a_]) / (A['t'][b_] - A['t'][a_])
            else:
                for p_, q_ in ((k, k + 1), (k - 1, k)):
                    if 0 <= p_ and q_ < n and np.isfinite(X[[p_, q_]]).all() and 0 < A['t'][q_] - A['t'][p_] < 0.07:
                        vel[k] = (X[q_] - X[p_]) / (A['t'][q_] - A['t'][p_])
                        break
        out[v] = dict(X=X, miss=miss, t=A['t'], vel=vel)
    return out


def load(o):
    """A prepared clip: record, images (times only), recorded depth and masks of both cameras, phases."""
    from series import phases
    meta = json.loads(clip_file(o, 'record').read_text())
    im, dz = np.load(clip_file(o, 'images')), np.load(clip_file(o, 'depth'))
    n = len(im['rows'])
    masks = {v: np.unpackbits(np.load(clip_file(o, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640).astype(bool) for v in VIEWS}
    return dict(o=o, meta=meta, rows=im['rows'], times={'left': im['times'], 'right': im['right_capture_s']}, n=n,
                ph=phases(meta, im['step_start_s'], n, 'hand throw'), dz={k: dz[k] for k in dz.files}, masks=masks)


def motion(L, v):
    """Per row of one camera: the mask centroid on the plane 13 mm above the clip's own raw table plane (Xm), its velocity along the table
    (central differences within 0.1 s; vel_fill also takes a one-sided difference within 0.07 s where the central one is missing), the plane."""
    from poses import table_plane
    meta, n, t, masks = L['meta'], L['n'], L['times'][v], L['masks'][v]
    K, W = np.array(meta['cameras'][v]['K'], float), np.array(meta['cameras'][v]['W'], float)
    plane = table_plane(masks, L['dz'][v].astype(np.float32) * float(L['dz']['scale_m_per_unit']), K, W)
    if 'normal' not in plane:
        return None
    nrm = np.array(plane['normal'])
    Xm = np.full((n, 3), np.nan)
    for k in range(n):
        if masks[k].any():
            ys, xs = np.nonzero(masks[k])
            Xm[k] = plane_points(K, W, plane, xs, ys, H_MID).mean(0)
    vel, vel_fill = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        for k in range(n):
            a, b = max(k - 1, 0), min(k + 1, n - 1)
            if b > a and np.isfinite(Xm[[a, b]]).all() and t[b] - t[a] < 0.1:
                vel[k] = (Xm[b] - Xm[a]) / (t[b] - t[a])
            vel[k] -= (vel[k] @ nrm) * nrm
            vel_fill[k] = vel[k]
            if not np.isfinite(vel[k]).all():
                for p, q in ((k, k + 1), (k - 1, k)):
                    if 0 <= p and q < n and np.isfinite(Xm[[p, q]]).all() and 0 < t[q] - t[p] < 0.07:
                        w = (Xm[q] - Xm[p]) / (t[q] - t[p])
                        vel_fill[k] = w - (w @ nrm) * nrm
                        break
    return dict(K=K, W=W, plane=plane, nrm=nrm, Xm=Xm, vel=vel, vel_fill=vel_fill)


def usable_rows(L, v, valid=None):
    """Rows the lag method measures: depth of the same capture (<= 5 ms), mask present and off the border, not a repeat of the previous capture."""
    masks, t = L['masks'][v], L['times'][v]
    border = np.array([bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()) for m in masks])
    use = (np.abs(L['dz'][f'{v}_rgb_depth_offset_ms']) <= PAIR_MS) & ~border & ~np.r_[False, np.diff(t) <= 0] & masks.reshape(L['n'], -1).any(1)
    return use & (valid if valid is not None else True)


def measure_rows(L, v, S, depth_raw, use):
    """The lag method on one camera's depth (raw units): per row in flight, slide or rest with a mask: phase, speed, share of the mask at table
    depth (< 8 mm above the table) and without depth; on fast slide rows also along (mm) and lag (ms)."""
    from poses import plane_heights
    K, W, plane, Xm, vel = S['K'], S['W'], S['plane'], S['Xm'], S['vel']
    nrm, scale, masks, ph, vmin = S['nrm'], float(L['dz']['scale_m_per_unit']), L['masks'][v], L['ph'], settings().get('min_speed_m_s', 0.15)
    rows = []
    for k in range(L['n']):
        if ph[k] not in ('flight', 'slide', 'rest') or not masks[k].any():
            continue
        dm = depth_raw[k].astype(np.float32) * scale
        ys, xs = np.nonzero(masks[k])
        h = plane_heights(dm, K, W, plane, ys, xs)
        r = dict(k=k, phase=str(ph[k]), speed=float(np.linalg.norm(vel[k])), table_share=float(np.mean(np.nan_to_num(h, nan=1.0) < H_LO)),
                 no_depth_share=float(np.mean(np.isnan(h))))
        if ph[k] != 'flight' and use[k]:
            blob = depth_blob(dm, K, W, plane, masks[k])
            if blob is not None:
                off = plane_points(K, W, plane, blob[0], blob[1], H_MID).mean(0) - Xm[k]
                r['offset'] = (off - (off @ nrm) * nrm) * 1000
        rows.append(r)
    rest = [r['offset'] for r in rows if r['phase'] == 'rest' and 'offset' in r]
    bias = np.median(rest, 0) if len(rest) >= 3 else None
    status = 'measured' if bias is not None and np.linalg.norm(bias) <= BIAS_MAX_MM else ('fewer than 3 rest rows' if bias is None else 'rest offset over 30 mm')
    for r in rows:
        if status == 'measured' and 'offset' in r and r['phase'] == 'slide' and np.isfinite(vel[r['k']]).all() and r['speed'] > vmin:
            al = float((r['offset'] - bias) @ (vel[r['k']] / np.linalg.norm(vel[r['k']])))
            if abs(al) <= OUTLIER_MM:
                r['along_mm'], r['lag_ms'] = al, -al / r['speed']
        r.pop('offset', None)
    return rows, status


def fit_lag(rows):
    """Median lag and the two-part fit along = a + b speed over the fast slide rows of `rows` (lists of row dicts)."""
    R = [r for r in rows if r.get('lag_ms') is not None]
    if len(R) < 3:
        return dict(rows=len(R))
    v, al, lg = (np.array([r[k] for r in R]) for k in ('speed', 'along_mm', 'lag_ms'))
    A = np.c_[np.ones_like(v), v]
    (a, b), res = np.linalg.lstsq(A, al, rcond=None)[:2]
    dof = max(len(R) - 2, 1)
    cov = float(np.sum((al - A @ [a, b]) ** 2)) / dof * np.linalg.inv(A.T @ A)
    r2 = lambda x: round(float(x), 2)
    return dict(rows=len(R), lag_median_ms=r2(np.median(lg)), lag_p25_ms=r2(np.percentile(lg, 25)), lag_p75_ms=r2(np.percentile(lg, 75)),
                time_part_ms=r2(-b), const_mm=r2(a), const_se_mm=r2(np.sqrt(cov[0, 0])), speed_median_m_s=r2(np.median(v)),
                abs_along_median_mm=r2(np.median(np.abs(al))))


def frames_later(meta, rows, v, k_shift, cache=None):
    """The depth frames k_shift captures later (this camera's frame counter, as clips.plan_clip) for the given trajectory rows: (frames, gone)
    with gone = the shifted frame was never saved or lies past the end (its frame is then the row's own, to be zeroed by the caller)."""
    from clips import timestamps, run_dir, depth_frames
    src = run_dir(meta['source'])
    key = (str(src), v)
    if cache is not None and key in cache:
        ts = cache[key]
    else:
        ts = timestamps(src)
        if cache is not None:
            cache[key] = ts
    frame = ts[f'cam_{v}_depth_hw_frame']
    u, first = np.unique(frame, return_index=True)
    want = frame[rows] + k_shift
    i = np.minimum(np.searchsorted(u, want), len(u) - 1)
    gone = u[i] != want
    rows_k = np.where(gone, rows, first[i])
    return depth_frames(src / f'{v}_depth.npz', rows_k), gone, rows_k


def values_for(rec, v):
    """depth_lag.values of one clip and camera, and where they came from: the clip's own entry, else its run's (collection/run), else its clip
    set's (first match). An entry `recorded` (the whole key, or one camera) is the explicit opt-out: (RECORDED, key). (None, None) when no entry
    has this camera. Where the config has none, the values `correct` just measured on the clip set (MEASURED: the run's, else the clip set's),
    named 'measured <key>'."""
    V = settings().get('values') or {}
    for key in (rec['clip'], rec['source'], rec.get('set')):
        if key not in V:
            continue
        x = V[key] if V[key] == RECORDED else (V[key] or {}).get(v)
        if x == RECORDED:
            return RECORDED, key
        if x is not None:
            return dict(frame_shift=int(x.get('frame_shift', 0)), lag_ms=float(x.get('lag_ms', 0.0)), const_mm=float(x.get('const_mm', 0.0))), key
    for key in (rec['source'], rec.get('set')):
        x = (MEASURED.get(key) or {}).get(v)
        if x is not None:
            return dict(frame_shift=int(x['frame_shift']), lag_ms=float(x['lag_ms']), const_mm=float(x['const_mm'])), f'measured {key}'
    return None, None


def missing_values(recs):
    """Hand throws of `recs` without measured gap values and without the opt-out, per camera: {clip: [cameras]}."""
    return {r['clip']: [v for v in VIEWS if values_for(r, v)[0] is None] for r in recs if r['motion'] == 'hand throw' and any(values_for(r, v)[0] is None for v in VIEWS)}


def measure(sets, out):
    """The gap measurement of `correct`: the lag method over the hand throws of the given clip sets, per clip set and camera (all its runs pooled) and per run and
    camera, on the recorded depth and, where the pooled median lag exceeds half the camera's capture interval, also on the depth frame one capture
    later; the proposed depth_lag.values at both levels (frame shift by that rule, then depth_lag.model[camera]: time = the median lag,
    two_part = the time part and the constant part of the fit, falling back to time when the constant is under twice its standard error). A run's few throws give a noisy value (the fit's standard errors are listed);
    the clip set's pooled value is the steadier one where its runs share one camera setting."""
    from clips import all_clips
    recs = [r for r in all_clips(sets) if r['motion'] == 'hand throw' and clip_file(path(r['folder']), 'record').exists()]
    per_clip, rows_of, loaded, group = {}, {}, {}, {}
    for r in recs:
        L = load(path(r['folder']))
        loaded[r['clip']] = L
        group[r['clip']] = (r['set'], r['source'])
        for v in VIEWS:
            S = motion(L, v)
            if S is None:
                per_clip[(r['clip'], v)] = dict(status='no table plane')
                continue
            rows, st = measure_rows(L, v, S, L['dz'][v], usable_rows(L, v))
            per_clip[(r['clip'], v)] = dict(status=st, **fit_lag(rows))
            rows_of[(r['clip'], v)] = (rows, S)
        print('LAG', r['clip'], {v: per_clip[(r['clip'], v)].get('lag_median_ms') for v in VIEWS}, flush=True)
    model, cache, shifted = settings().get('model') or {}, {}, {}

    def later(names, v):   # the rows of these clips measured on the depth frame one capture later (each run's depth stream read once)
        out_rows = []
        for src in sorted({group[c][1] for c in names}):
            todo = [c for c in names if group[c][1] == src and (c, v) not in shifted]
            if todo:
                allrows = np.concatenate([loaded[c]['rows'] for c in todo])
                fr_all, gone_all, _ = frames_later(loaded[todo[0]]['meta'], allrows, v, 1, cache)
                at = 0
                for c in todo:
                    L, S = loaded[c], rows_of[(c, v)][1]
                    fr, gone = fr_all[at:at + L['n']].copy(), gone_all[at:at + L['n']]
                    at += L['n']
                    fr[gone] = 0
                    shifted[(c, v)] = measure_rows(L, v, S, fr, usable_rows(L, v, ~gone))[0]
            out_rows += [x for c in names if group[c][1] == src for x in shifted[(c, v)]]
        return out_rows

    def summarise(names, v):
        rec = dict(camera=v, throws=len(names), runs=sorted({group[c][1] for c in names}), recorded=fit_lag([x for c in names for x in rows_of[(c, v)][0]]))
        dt = float(np.median(np.concatenate([np.diff(loaded[c]['times'][v]) for c in names])))
        rec['capture_interval_ms'] = round(dt * 1000, 2)
        shift = int(rec['recorded'].get('lag_median_ms') is not None and rec['recorded']['lag_median_ms'] > 500 * dt)
        if shift:
            rec['one_capture_later'] = fit_lag(later(names, v))
        base, kind = (rec['one_capture_later'] if shift else rec['recorded']), model.get(v, 'time')
        if kind == 'two_part' and base.get('const_se_mm') is not None and abs(base['const_mm']) < 2 * base['const_se_mm']:
            kind = 'time (two_part constant not significant: |a| < 2 se)'
        rec['proposed'] = None if base.get('lag_median_ms') is None else dict(
            frame_shift=shift, lag_ms=base['lag_median_ms'] if kind.startswith('time') else base['time_part_ms'], const_mm=0.0 if kind.startswith('time') else base['const_mm'],
            model=kind)
        return rec

    levels = {}
    for level, key_of in (('clip_set', lambda c: group[c][0]), ('run', lambda c: group[c][1])):
        levels[level] = {}
        for key in sorted({key_of(c) for c in loaded}):
            for v in VIEWS:
                names = [c for c in loaded if key_of(c) == key and (c, v) in rows_of]
                if names:
                    rec = summarise(names, v)
                    levels[level][f'{key} {v}'] = rec
                    print(level.upper(), key, v, json.dumps({k: rec[k] for k in ('throws', 'capture_interval_ms', 'proposed')}), '| recorded', rec['recorded'],
                          '| one capture later', rec.get('one_capture_later'), flush=True)
    blocks = {}
    for level, recs_ in levels.items():
        blocks[level] = {}
        for key, rec in recs_.items():
            k, v = key.rsplit(' ', 1)
            if rec['proposed']:
                blocks[level].setdefault(k, {})[v] = {x: rec['proposed'][x] for x in ('frame_shift', 'lag_ms', 'const_mm')}
    res = dict(sets=sets, clip_sets=levels['clip_set'], runs=levels['run'], clips={f'{c} {v}': x for (c, v), x in per_clip.items()},
               proposed_values=blocks, method=measure.__doc__ + '\n' + __doc__)
    f = path(out) / f"lag_{'_'.join(sets)}.json"
    write_json(f, res)
    import yaml
    print(f'LAG measured on {len(recs)} hand throws; written to {rel(f)}. Measured values (used where depth_lag.values has no entry; paste them there to fix them), per clip set:')
    print(yaml.safe_dump(blocks['clip_set'], sort_keys=True, default_flow_style=None))
    print('per run (few throws each; noisier):')
    print(yaml.safe_dump(blocks['run'], sort_keys=True, default_flow_style=None))
    return res


def correct_clip(rec, cache=None):
    """correct stage, one clip: prepare/depth_lag.npz (see the module docstring); returns its correction record. A clip whose values entry is
    the opt-out `recorded` keeps its recorded depth (no row changed, said so in the record)."""
    import zlib
    o = path(rec['folder'])
    L = load(o)
    cfg = settings()
    phases_, region, vmin = set(cfg.get('phases', ['flight', 'slide'])), int(cfg.get('region_px', 15)), float(cfg.get('min_speed_m_s', 0.15))
    out, note = dict(L['dz']), {}
    TV = two_view_centroids(L)   # the box's 3D position and velocity without depth, from the two cameras' masks
    for v in VIEWS:
        val, src = values_for(rec, v)
        changed = np.zeros(L['n'], bool)
        if val is None:
            raise SystemExit(f"{rec['clip']} {v}: no measured gap in depth_lag.values (see depth_lag.correct)")
        if val == RECORDED:
            out[f'{v}_lag_changed'] = changed
            note[v] = dict(values=RECORDED, values_from=src, note=f"depth_lag.values[{src!r}] is 'recorded' (opt-out): recorded depth kept")
            continue
        S = motion(L, v)
        if S is None:
            out[f'{v}_lag_changed'] = changed
            note[v] = dict(values=val, values_from=src, note='no table plane: recorded depth kept')
            continue
        raw, valid = L['dz'][v].copy(), L['dz'][f'{v}_depth_valid'].astype(bool).copy()
        drows = L['dz'][f'{v}_depth_rows'].copy() if f'{v}_depth_rows' in L['dz'] else L['rows'].copy()   # clips prepared before depth_frame_shift: own rows
        todo = [k for k in range(L['n']) if L['ph'][k] in phases_ and L['masks'][v][k].any()]
        lost = []
        if val['frame_shift'] and todo:
            fr, gone, rows_k = frames_later(L['meta'], L['rows'][todo], v, val['frame_shift'], cache)
            for j, k in enumerate(todo):
                raw[k] = 0 if gone[j] or not valid[k] else fr[j]
                drows[k] = rows_k[j]
                if gone[j] and valid[k]:
                    lost.append(k)
                valid[k] = valid[k] and not gone[j]
        speed = np.linalg.norm(S['vel_fill'], axis=1)
        unit = S['vel_fill'] / np.where(speed > 0, speed, np.nan)[:, None]
        sh = S['vel_fill'] * val['lag_ms'] / 1000 - np.where((speed > vmin)[:, None], unit * val['const_mm'] / 1000, 0)
        moved, px, three_d = [], [], []
        for k in todo:
            if not valid[k]:
                continue
            T_ = TV[v] if TV is not None else None
            v3 = T_['vel'][k] if T_ is not None and np.isfinite(T_['X'][k]).all() and np.isfinite(T_['vel'][k]).all() else None
            if v3 is not None and np.linalg.norm(v3) <= V_MAX_M_S:   # the box's 3D displacement over the lag from the two-camera track, vertical part included
                sp = float(np.linalg.norm(v3))
                sh3 = v3 * val['lag_ms'] / 1000 - (v3 / sp * val['const_mm'] / 1000 if sp > vmin else 0.0)
                d = project(S['K'], S['W'], T_['X'][k] + sh3) - project(S['K'], S['W'], T_['X'][k])
                raw[k] = move_3d(raw[k], L['masks'][v][k], d, float((S['W'][:3, :3].T @ sh3)[2] / float(L['dz']['scale_m_per_unit'])), region)
                moved.append(k)
                three_d.append(k)
                px.append(float(np.hypot(*d)))
            elif np.isfinite(sh[k]).all() and np.isfinite(S['Xm'][k]).all():   # no crossing velocity at this row: the table-parallel shift
                d = project(S['K'], S['W'], S['Xm'][k] + sh[k]) - project(S['K'], S['W'], S['Xm'][k])
                raw[k] = move_height_preserving(raw[k], L['masks'][v][k], d, S['K'], S['W'], S['nrm'], region)
                moved.append(k)
                px.append(float(np.hypot(*d)))
        changed = np.array([not np.array_equal(raw[k], L['dz'][v][k]) or valid[k] != bool(L['dz'][f'{v}_depth_valid'][k]) for k in range(L['n'])])
        rows_before, _ = measure_rows(L, v, S, L['dz'][v], usable_rows(L, v))
        rows_after, _ = measure_rows(L, v, S, raw, usable_rows(L, v, valid))
        before, after = fit_lag(rows_before), fit_lag(rows_after)
        fast = lambda R: [r for r in R if r['phase'] == 'slide' and r['speed'] > vmin]
        share = lambda R: round(float(np.median([r['table_share'] for r in fast(R)])), 4) if fast(R) else None
        out[v], out[f'{v}_depth_valid'], out[f'{v}_depth_rows'], out[f'{v}_lag_changed'] = raw, valid, drows, changed
        note[v] = dict(values=val, values_from=src, phases=sorted(phases_), rows_in_phases=len(todo), rows_moved=len(moved), rows_changed=int(changed.sum()),
                       rows_without_depth_after_frame_shift=len(lost), rows_without_depth_clip_indices=lost,
                       shift_px_median=round(float(np.median(px)), 2) if px else 0.0,
                       rows_3d=len(three_d), rows_3d_clip_indices=three_d, rows_horizontal=len(moved) - len(three_d),
                       method='3D shift from the two-camera track (two_view_centroids) on every row with a crossing velocity, height-preserving image shift where '
                              'there is none' + (f', after the depth frame {val["frame_shift"]} capture(s) later' if val['frame_shift'] else ''),
                       before=dict(before, table_share_fast_slide_median=share(rows_before), fast_slide_rows=len(fast(rows_before))),
                       after=dict(after, table_share_fast_slide_median=share(rows_after), fast_slide_rows=len(fast(rows_after))))
    out['lag_correction'] = np.array(json.dumps(dict(note, config=dict(method='3d where the two-camera crossing has a velocity, height_preserving otherwise', phases=sorted(phases_), region_px=region, min_speed_m_s=vmin),
                                                     written_by='scripts/depth_lag.py correct',
                                                     recorded_depth=rel(clip_file(o, 'depth')), recorded_depth_crc32=zlib.crc32(clip_file(o, 'depth').read_bytes()))))
    f = clip_file(o, 'depth_lag')
    part = f.with_name(f.name + '.part.npz')
    np.savez_compressed(part, **out)
    part.replace(f)
    return note


def correct(set_name, only=None):
    """correct stage: first the gap measured on the clip set's prepared hand throws (measure; <set folder>/lag_<set>.json), then
    prepare/depth_lag.npz and the check images for every prepared hand throw of the set (or only the named clips). The values used are those of
    depth_lag.values in the config where it has an entry for the clip, run or clip set, else the ones just measured (per run, else per clip
    set). Stops before writing anything when a hand throw has neither and no opt-out."""
    from clips import clip_index, clip_set
    recs = [r for r in clip_index(set_name) if (not only or r['clip'] in only) and clip_file(path(r['folder']), 'record').exists()]
    res = measure([set_name], path(clip_set(set_name)['folder']))
    MEASURED.clear()
    MEASURED.update(res['proposed_values']['clip_set'])
    MEASURED.update(res['proposed_values']['run'])
    for src in sorted({r['source'] for r in recs}):
        r0 = next(r for r in recs if r['source'] == src)
        print('GAP', src, '; '.join(f"{v}: used {values_for(r0, v)[0]} (from {'the config, ' if not str(values_for(r0, v)[1]).startswith('measured') else ''}{values_for(r0, v)[1]}), "
                                    f"measured now {(MEASURED.get(src) or {}).get(v)}" for v in VIEWS), flush=True)
    missing = missing_values(recs)
    if missing:
        raise SystemExit(f"correct: {len(missing)} throw(s) of {set_name} have no depth-colour gap value "
                         f"({', '.join(f'{c} ({'/'.join(v)})' for c, v in list(missing.items())[:5])}{', ...' if len(missing) > 5 else ''}).\n"
                         f"  No value could be measured on these throws (see {rel(path(clip_set(set_name)['folder']) / f'lag_{set_name}.json')}). Give values under depth_lag: values:\n"
                         f"  or opt out:  depth_lag: values: {{{set_name}: recorded}}   (the recorded depth is kept; poses then sit behind the moving box)")
    cache, notes = {}, {}
    for r in recs:
        notes[r['clip']] = correct_clip(r, cache)
        n = notes[r['clip']]
        print('CORRECTED', r['clip'], '; '.join(f"{v}: {x['rows_changed']} rows changed ({x['rows_moved']} moved, median {x['shift_px_median']} px; "
                                                 f"{x['rows_without_depth_after_frame_shift']} without depth after the frame shift)" if x.get('values') and 'rows_changed' in x
                                                 else f"{v}: {x.get('note')}" for v, x in n.items()), flush=True)
        print('  check images:', ', '.join(rel(f) for f in check_images(path(r['folder']))), flush=True)
    return notes


# --------------------------------------------------------------------------------------------------------------------- check images
def silhouette(T, K, ext, x0=0, y0=0, zoom=1.0):
    """Outline (convex hull, image pixels of a crop at x0, y0 scaled by zoom) of the object box of half extents ext at the camera-frame pose T;
    None without a pose or with a corner behind the camera."""
    import cv2
    if T is None or not np.isfinite(T).all():
        return None
    c = np.array([[sx * ext[0], sy * ext[1], sz * ext[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    X = c @ T[:3, :3].T + T[:3, 3]
    if (X[:, 2] <= 0.05).any():
        return None
    p = X @ K.T
    return cv2.convexHull((((p[:, :2] / p[:, 2:3]) - [x0, y0]) * zoom + zoom / 2).astype(np.float32)).astype(np.int32)


def check_images(o):
    """The check images of the correction for one clip (module docstring), both cameras; returns the files written. The registered object is
    drawn once the poses exist."""
    import cv2
    from clips import DEPTH_CHECK_MM
    from poses import plane_heights, table_plane
    from series import phases
    o = Path(o)
    meta = json.loads(clip_file(o, 'record').read_text())
    im, dz0 = dict(np.load(clip_file(o, 'images'))), np.load(clip_file(o, 'depth'))
    dz1 = np.load(clip_file(o, 'depth_lag')) if clip_file(o, 'depth_lag').exists() else None
    n, scale, font = len(im['rows']), float(dz0['scale_m_per_unit']), cv2.FONT_HERSHEY_SIMPLEX
    ph = phases(meta, im['step_start_s'], n, motion_of(o))
    ext = np.array(meta.get('dimensions_m') or CFG['assets']['mesh_extents_m']) / 2
    lo, hi = DEPTH_CHECK_MM
    height_colour = lambda h_mm: cv2.applyColorMap(np.uint8(np.clip((h_mm - lo) / (hi - lo), 0, 1) * 255), cv2.COLORMAP_TURBO)
    MAG, GRN = (255, 0, 255), (0, 255, 0)
    files = []
    for v in VIEWS:
        K, W = np.array(meta['cameras'][v]['K'], float), np.array(meta['cameras'][v]['W'], float)
        masks = np.unpackbits(np.load(clip_file(o, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640).astype(bool)
        d0 = dz0[v].astype(np.float32) * scale
        d1 = dz1[v].astype(np.float32) * scale if dz1 is not None else None
        P = np.load(clip_file(o, 'poses', v))['poses_cam'] if clip_file(o, 'poses', v).exists() else None
        valid = d0[(d0 > 0.2) & (d0 < 3.0)]
        zlo, zhi = (np.percentile(valid[::97], 2), np.percentile(valid[::97], 98)) if valid.size > 1000 else (0.5, 1.5)
        def depth_panel(z):   # the depth at half size, near = light (VIRIDIS over the clip's own 2-98 % depth range), no depth = black
            zs = cv2.resize(z, (320, 240), interpolation=cv2.INTER_NEAREST)
            img = cv2.applyColorMap(np.uint8(np.clip((zhi - zs) / max(zhi - zlo, 1e-3), 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
            img[zs <= 0] = 0
            return img
        label = lambda img, s: (cv2.putText(img, s, (5, 15), font, 0.45, (0, 0, 0), 3), cv2.putText(img, s, (5, 15), font, 0.45, (255, 255, 255), 1))
        rows = []   # the stage sheet: full frames at half size
        for i in range(n):
            col = cv2.resize(im[v][i], (320, 240), interpolation=cv2.INTER_AREA)
            a = col.copy()
            cv2.polylines(a, [(c_ * 0.5).astype(np.int32) for c_ in cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], True, GRN, 1)
            label(a, f'{i}: row {int(im["rows"][i])} {ph[i]}: colour + mask')
            b = depth_panel(d0[i])
            label(b, 'recorded depth')
            c = depth_panel(d1[i]) if d1 is not None else np.full((240, 320, 3), 90, np.uint8)
            label(c, 'corrected depth' if d1 is not None else 'no corrected depth (correct not run)')
            e = col.copy()
            hl = silhouette(P[i], K, ext, zoom=0.5) if P is not None else None
            if hl is not None:
                cv2.polylines(e, [hl], True, MAG, 1, cv2.LINE_AA)
            label(e, 'registered object' if P is not None else 'poses: not estimated yet')
            sep = np.full((240, 3, 3), 255, np.uint8)
            rows += [np.concatenate([a, sep, b, sep, c, sep, e], 1), np.full((3, 4 * 320 + 9, 3), 255, np.uint8)]
        files.append(write_image(clip_file(o, 'stage_check', v, make=True), np.concatenate(rows, 0)))
        if d1 is None:
            continue
        plane = table_plane(masks, d0, K, W)   # the lag sheet: flight and slide rows zoomed, depth as height above the clip's own table plane
        S, tiles = 3, []
        for i in [k for k in range(n) if ph[k] in ('flight', 'slide') and masks[k].sum() >= 30]:
            ys, xs = np.nonzero(masks[i])
            cy, cx = int(ys.mean()), int(xs.mean())
            y0, y1, x0, x1 = max(cy - 55, 0), min(cy + 55, 479), max(cx - 80, 0), min(cx + 80, 639)
            gv, gu = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            panels = []
            for kind, z in (('colour', None), ('recorded depth', d0[i]), ('corrected depth', d1[i])):
                if z is None:
                    img = im[v][i][y0:y1 + 1, x0:x1 + 1].copy()
                elif 'normal' in plane:
                    h = plane_heights(z, K, W, plane, gv.ravel(), gu.ravel()).reshape(gv.shape) * 1000
                    img = height_colour(np.nan_to_num(h, nan=lo))
                    img[np.isnan(h)] = (90, 90, 90)
                else:
                    img = np.full(gv.shape + (3,), 90, np.uint8)
                img = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
                cv2.polylines(img, [(c_ * S + S // 2).astype(np.int32) for c_ in cv2.findContours(masks[i][y0:y1 + 1, x0:x1 + 1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]], True, GRN, 1)
                hl = silhouette(P[i], K, ext, x0, y0, S) if P is not None and kind != 'recorded depth' else None
                if hl is not None:
                    cv2.polylines(img, [hl], True, MAG, 1, cv2.LINE_AA)
                label(img, f'{i}: row {int(im["rows"][i])} ({ph[i]}) {kind}' if kind == 'colour' else kind)
                panels += [img, np.full((img.shape[0], 4, 3), 255, np.uint8)]
            tiles.append(np.concatenate(panels[:-1], 1))
        w = max([t.shape[1] for t in tiles] + [900])
        head = np.full((44, w, 3), 255, np.uint8)
        cv2.putText(head, f'{o.name}, {v} camera: colour | recorded depth | corrected depth as height above the table ({lo:g}..{hi:g} mm, TURBO; grey = no depth); mask outline green;',
                    (6, 18), font, 0.45, (0, 0, 0), 1)
        cv2.putText(head, 'registered object magenta (the depth under the box should move onto the mask)', (6, 36), font, 0.45, (0, 0, 0), 1)
        tiles = [np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
        files.append(write_image(clip_file(o, 'lag_check', v, make=True), np.concatenate([head] + tiles, 0) if tiles else head))
    return files


def correct_checks(rec):
    """Checks of one corrected clip from its depth_lag.npz (thresholds: checks in the config): per camera with values, the share of the box
    mask at table depth on fast slide rows must not rise by more than checks.lag_table_share_rise, the depth's misalignment along the motion on
    fast slide rows must not grow, and at most checks.lag_rows_without_depth flight / slide rows may lose their depth to the frame shift."""
    K_ = CFG['checks']
    o = path(rec['folder'])
    f = clip_file(o, 'depth_lag')
    if not f.exists():
        return [check('lag-corrected depth', False, 'no prepare/depth_lag.npz', 'written by pipeline.py correct', item=rec['clip'])]
    note = json.loads(str(np.load(f)['lag_correction']))
    out = []
    for v in VIEWS:
        x = note.get(v) or {}
        if not x.get('values') or 'before' not in x:
            continue
        b, a = x['before'], x['after']
        sb, sa = b.get('table_share_fast_slide_median'), a.get('table_share_fast_slide_median')
        out.append(check(f'{v}: mask at table depth on fast slide rows', sb is None or sa is None or sa <= sb + K_['lag_table_share_rise'],
                         f"{sb} -> {sa} ({b.get('fast_slide_rows')} / {a.get('fast_slide_rows')} rows)" if sb is not None else 'no fast slide rows',
                         f"no rise over {K_['lag_table_share_rise']}", rel(f), rec['clip'], x=[sb, sa]))
        ab, aa = b.get('abs_along_median_mm'), a.get('abs_along_median_mm')
        out.append(check(f'{v}: depth behind the mask along the motion on fast slide rows', ab is None or aa is None or aa <= ab,
                         f"median |along| {ab} -> {aa} mm, lag {b.get('lag_median_ms')} -> {a.get('lag_median_ms')} ms" if ab is not None else 'not measured',
                         'smaller after the correction', rel(f), rec['clip'], x=[ab, aa]))
        out.append(check(f'{v}: flight/slide rows without depth after the frame shift', x['rows_without_depth_after_frame_shift'] <= K_['lag_rows_without_depth'],
                         f"{x['rows_without_depth_after_frame_shift']} of {x['rows_in_phases']}", f"at most {K_['lag_rows_without_depth']}", rel(f), rec['clip'],
                         x=x['rows_without_depth_clip_indices']))
    return out
