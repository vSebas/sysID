"""Pose analysis of prepared clips: FoundationPose series in the world frame, phases, plausibility labels, D2 symmetry resolution, local
velocity fits, the recorded table depth against the calibrated board plane, the per-camera depth correction, and the tray floor planes of
tray clips.

Frames and units: world = robot base (z up), metres. Times = seconds since the first trajectory row of the recording; every estimate sits at
its own camera's capture time (left capture for the left camera, right capture for the right one). FoundationPose poses_cam are
object-in-own-camera and are mapped with input.json cameras[view].W (base_from_camera). Stored poses are never modified: the symmetry-resolved
and the depth-corrected series are written as separate files into the clip folder's analysis/ (layout: common.CLIP_FILES).
"""
import json
from pathlib import Path
import numpy as np
from common import CFG, CLIP_FILES, VIEWS, D2, path, rel, summary, rot_angle_deg, tilt_deg, d2_resolve, chordal_mean, clip_file, object_of

A = CFG['analysis']
D2_RULE = ('Per camera, samples in time order: the first accepted sample keeps its raw orientation (the right camera instead takes the symmetric '
           'equivalent closest to the left camera at that row when the left camera has an accepted sample there); every later sample takes the '
           'symmetric equivalent (identity or a 180-degree turn about one box axis) closest to the last ACCEPTED sample; rejected samples are resolved '
           'the same way but never become the reference. Raw poses are stored unchanged; the resolved series is stored separately.')


# --------------------------------------------------------------------------------------------------------------------- clip series
def phases(meta, clock, n, motion):
    """Phase per row from the review labels in input.json (step_start clock): a hand throw pre_release until the release, flight until the
    landing, slide until the last motion row, rest after it; a tray clip before the first motion row, moving until the last, rest after it."""
    mot = sorted({int(k) for ix in (meta.get('motion_review') or {}).get('clip_indices', []) for k in ix})
    first, last = (mot[0], mot[-1]) if mot else (n, -1)
    if motion != 'hand throw':
        return np.array(['rest' if k > last else 'before' if k < first else 'moving' for k in range(n)], dtype=object)
    rl = meta['release_landing_review']['interval_s']
    return np.array(['rest' if k > last else 'pre_release' if clock[k] < rl[0] else 'flight' if clock[k] <= rl[1] else 'slide' for k in range(n)], dtype=object)


def segments(ok, phase, gap):
    """Fit and jump segments: consecutive usable samples of one series in the same phase with no capture gap >= gap_ms of that camera."""
    seg, s, prev = np.full(len(phase), -1), -1, None
    for k in range(len(phase)):
        if not ok[k]:
            prev = None
            continue
        if prev is None or phase[k] != phase[prev] or gap[prev + 1:k + 1].any():
            s += 1
        seg[k] = s
        prev = k
    return seg


def local_fit(t, X, seg, window, order):
    """Local polynomial (order) over `window` samples of the same segment around each sample; returns fitted value and first derivative
    (velocity in X units per second). Samples of shorter segments get NaN."""
    n = len(t)
    Xs, V = np.full((n, X.shape[1]), np.nan), np.full((n, X.shape[1]), np.nan)
    for s in np.unique(seg[seg >= 0]):
        ks = np.flatnonzero(seg == s)
        if len(ks) < window:
            continue
        for j, k in enumerate(ks):
            lo = min(max(j - window // 2, 0), len(ks) - window)
            w = ks[lo:lo + window]
            coef = np.linalg.lstsq(np.vander(t[w] - t[k], order + 1, increasing=True), X[w], rcond=None)[0]
            Xs[k], V[k] = coef[0], coef[1]
    return Xs, V


def velocity(t, X, seg):
    """Local-fit position and velocity per sample: the first of analysis.velocity_fits ([samples, order]) that fits within the sample's
    segment; returns (positions, velocities, recipe per sample)."""
    P, V, kind = np.full(X.shape, np.nan), np.full(X.shape, np.nan), np.full(len(t), '', dtype=object)
    for w, o in A['velocity_fits']:
        f, v = local_fit(t, X, seg, w, o)
        new = np.isfinite(v[:, 0]) & ~np.isfinite(V[:, 0])
        P[new], V[new], kind[new] = f[new], v[new], f'w{w}o{o}'
    return P, V, kind


def load_clip(rec):
    """One clip folder: phases, capture gaps and both cameras' FoundationPose series in the world frame (None when not estimated yet)."""
    o = path(rec['folder'])
    if not any(clip_file(o, 'poses', v).exists() for v in VIEWS):
        return None
    meta = json.loads(clip_file(o, 'record').read_text())
    z = np.load(clip_file(o, 'images'))
    tL, tR, clock, n = z['times'], z['right_capture_s'], z['step_start_s'], len(z['times'])
    phase = phases(meta, clock, n, rec['motion'])
    gap = {'left': np.r_[False, np.diff(tL) * 1e3 >= A['gap_ms']], 'right': np.r_[False, np.diff(tR) * 1e3 >= A['gap_ms']]}
    W = {v: np.array(meta['cameras'][v]['W']) for v in VIEWS}
    obj = object_of(rec['set'])   # the filmed object: its mesh extents give the heights of the lowest point and of the resting face
    ext = np.array(obj['mesh_extents_m'])
    methods = {}
    for v in VIEWS:
        f = clip_file(o, 'poses', v)
        if not f.exists():
            continue
        q = np.load(f)
        Pc, sel = q['poses_cam'], q['selected'].astype(bool)
        ok = sel & q['completed'].astype(bool) & np.isfinite(Pc).all((1, 2))
        T = np.full((n, 4, 4), np.nan)
        T[ok] = np.einsum('ij,njk->nik', W[v], Pc[ok])
        p, R = T[:, :3, 3], T[:, :3, :3]
        m = dict(ok=ok, T=T, t=tL if v == 'left' else tR, cam=v, file=f)
        m['seg'] = segments(ok, phase, gap[v])
        m['tilt'] = np.array([tilt_deg(R[k]) if ok[k] else np.nan for k in range(n)])
        m['vert'] = np.array([int(np.abs(R[k][2, :]).argmax()) if ok[k] else -1 for k in range(n)])
        m['zlow'] = np.array([p[k, 2] - float(np.abs(R[k][2, :]) @ ext) / 2 if ok[k] else np.nan for k in range(n)])
        m['ztab'] = np.array([p[k, 2] - ext[m['vert'][k]] / 2 if ok[k] else np.nan for k in range(n)])
        methods[f'FP-{v[0].upper()}'] = m
    cent = {}   # the mask centroid per row and camera (pixels): the depth-free two-camera position of correct_depth
    for v in VIEWS:
        f = clip_file(o, 'masks', v)
        if f.exists():
            masks = np.unpackbits(np.load(f)['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
            c = np.full((n, 2), np.nan)
            for k in range(min(n, len(masks))):
                if masks[k].any():
                    ys, xs = np.nonzero(masks[k])
                    c[k] = xs.mean(), ys.mean()
            cent[v] = c
    return dict(rec=rec, o=o, meta=meta, tL=tL, tR=tR, clock=clock, n=n, phase=phase, gap=gap, methods=methods, W=W, obj=obj, ext=ext,
                cams={v: W[v][:3, 3] for v in VIEWS}, rows=z['rows'], run=rec['source'], cal=meta.get('calibration_id'), cent=cent)


# --------------------------------------------------------------------------------------------------------------------- plausibility
def rest_stats(C, name):
    """Resting samples of one series: tilt, jitter (position std, rotation spread after D2 resolution), resting table height."""
    m = C['methods'][name]
    ks = [k for k in np.flatnonzero(m['ok']) if C['phase'][k] == 'rest']
    if not ks:
        return None
    p = m['T'][ks, :3, 3]
    R0 = chordal_mean(np.stack([m['T'][k][:3, :3] for k in ks]))
    rots = [d2_resolve(m['T'][k][:3, :3], R0)[0] for k in ks]
    R0 = chordal_mean(np.stack(rots))
    dev = [rot_angle_deg(R0, R) for R in rots]
    tilt = m['tilt'][ks]
    return dict(n=len(ks), tilt_median_deg=round(float(np.median(tilt)), 2), tilt_max_deg=round(float(tilt.max()), 2),
                tilt_within_tol=int((tilt <= A['flat_tilt_deg']).sum()), pos_std_mm=round(float(np.sqrt((p.std(0) ** 2).sum()) * 1000), 2) if len(ks) >= 2 else None,
                rot_std_deg=round(float(np.sqrt(np.mean(np.square(dev)))), 2) if len(ks) >= 2 else None,
                ztab_mm=round(float(np.median(m['ztab'][ks]) * 1000), 2), zc_mm=round(float(np.median(p[:, 2]) * 1000), 2))


def implausible(C, name, table_mm):
    """Per estimated sample, in two passes. First below the table: lowest box point more than below_table_mm under the run's resting table
    height. Then jumps, among the samples not below the table only (neighbours = the nearest such samples of the same segment): position off
    the line through the two neighbours by more than 0.5 a_max dt1 dt2 + jump_base_mm, or at rest a rotation more than rot_jump_rest_deg from
    both neighbours. The jump pass is repeated, each time removing only the worst offender (largest excess over its tolerance), until no sample
    exceeds its tolerance; resid_mm is each tested sample's residual against its last neighbours."""
    m, n = C['methods'][name], C['n']
    below = m['ok'] & (m['zlow'] * 1000 < table_mm - A['below_table_mm']) if table_mm is not None else np.zeros(n, bool)
    jump, tested, resid = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    p, t = m['T'][:, :3, 3], m['t']
    for s in np.unique(m['seg'][m['seg'] >= 0]):
        ks = [k for k in np.flatnonzero(m['seg'] == s) if not below[k]]
        while True:
            worst, excess = None, 1.0
            for a, k, b in zip(ks, ks[1:], ks[2:]):
                ph = C['phase'][k]
                if ph not in A['a_max_m_s2']:   # no acceleration limit for this phase (a tray clip before its motion): not tested
                    continue
                pred = p[a] + (p[b] - p[a]) * (t[k] - t[a]) / (t[b] - t[a])
                r = float(np.linalg.norm(p[k] - pred))
                tested[k], resid[k] = True, r * 1000
                x = r / (0.5 * A['a_max_m_s2'][ph] * (t[k] - t[a]) * (t[b] - t[k]) + A['jump_base_mm'] / 1000)
                if ph == 'rest':
                    Rk = m['T'][k][:3, :3]
                    x = max(x, min(rot_angle_deg(d2_resolve(m['T'][j][:3, :3], Rk)[0], Rk) for j in (a, b)) / A['rot_jump_rest_deg'])
                if x > excess:
                    worst, excess = k, x
            if worst is None:
                break
            jump[worst] = True
            ks.remove(worst)
    return dict(below=below, jump=jump, tested=tested, resid_mm=resid)


def lr_pairs(C):
    """Left vs right estimate at every row where both cameras have one: distance (mm) and rotation (deg, after D2)."""
    mL, mR = C['methods'].get('FP-L'), C['methods'].get('FP-R')
    if mL is None or mR is None:
        return []
    out = []
    for k in np.flatnonzero(mL['ok'] & mR['ok']):
        TL, TR = mL['T'][k], mR['T'][k]
        out.append(dict(row=int(k), phase=str(C['phase'][k]), dist_mm=round(float(np.linalg.norm(TL[:3, 3] - TR[:3, 3]) * 1000), 2),
                        rot_deg=round(min(rot_angle_deg(TL[:3, :3], TR[:3, :3] @ S) for S in D2), 2)))
    return out


def analyse(clips):
    """Rest statistics, the per-run resting table height (hand throws: the median over the run's clips; a tray clip rests on the tray, so it has
    none and its below-table test is off), plausibility labels and left/right pairs."""
    by_run = {}
    for C in clips:
        C['rest'] = {}
        for name in C['methods']:
            st = C['rest'][name] = rest_stats(C, name)
            if st and C['rec']['motion'] == 'hand throw':
                by_run.setdefault((C['run'], name), []).append(st['ztab_mm'])
    for C in clips:
        C['table'], C['impl'] = {}, {}
        for name in C['methods']:
            own = by_run.get((C['run'], name)) if C['rec']['motion'] == 'hand throw' else None
            C['table'][name] = float(np.median(own)) if own else None
            C['impl'][name] = implausible(C, name, C['table'][name])
        C['lr'] = lr_pairs(C)
    return clips


# --------------------------------------------------------------------------------------------------------------------- symmetry and velocities
def resolve_d2(C):
    """Symmetry resolution per camera (D2_RULE); returns per camera the D2 index and resolved rotation per row."""
    out = {}
    for s in ('L', 'R'):
        m = C['methods'].get(f'FP-{s}')
        if m is None:
            continue
        n, acc = C['n'], m['acc']
        d2, Rres, dprev, ref = np.full(n, -1), np.full((n, 3, 3), np.nan), np.full(n, np.nan), None
        for k in range(n):
            if not m['ok'][k]:
                continue
            R = m['T'][k][:3, :3]
            if ref is None:
                Lr = out.get('L')
                Rr, j = d2_resolve(R, Lr['R'][k]) if (s == 'R' and Lr is not None and Lr['acc'][k] and np.isfinite(Lr['R'][k]).all()) else (R.copy(), 0)
            else:
                Rr, j = d2_resolve(R, ref)
                dprev[k] = rot_angle_deg(ref, Rr)
            d2[k], Rres[k] = j, Rr
            if acc[k]:
                ref = Rr
        ks = np.flatnonzero(acc)
        out[s] = dict(d2=d2, R=Rres, acc=acc, angle_to_previous_deg=dprev, flips_resolved=int(sum(d2[a] != d2[b] for a, b in zip(ks, ks[1:]))),
                      ambiguous=int(sum(1 for k in ks if np.isfinite(dprev[k]) and dprev[k] > 60)), accepted=len(ks))
    return out


def postprocess(C):
    """Accepted = estimated and not implausible; local velocity fits on accepted samples only (first of analysis.velocity_fits that fits);
    symmetry resolution."""
    for name, m in C['methods'].items():
        I = C['impl'][name]
        m['acc'] = m['ok'] & ~(I['below'] | I['jump'])
        m['vseg'] = segments(m['acc'], C['phase'], C['gap'][m['cam']])
        m['vfit_pos'], m['vvel'], m['vfit_kind'] = velocity(m['t'], m['T'][:, :3, 3], m['vseg'])
    C['d2'] = resolve_d2(C)


def save_resolved(C):
    """The resolved series of each camera (CLIP_FILES resolved, in analysis/); the estimator output is untouched."""
    for s, r in C['d2'].items():
        m = C['methods'][f'FP-{s}']
        T = m['T'].copy()
        T[:, :3, :3] = np.where(np.isfinite(r['R']), r['R'], T[:, :3, :3])
        np.savez_compressed(clip_file(C['o'], 'resolved', m['cam'], make=True), rows=C['rows'], capture_s=m['t'], poses_world_raw=m['T'],
                            poses_world_resolved=T, d2_index=r['d2'], accepted=r['acc'], below_table=C['impl'][f'FP-{s}']['below'], jump=C['impl'][f'FP-{s}']['jump'],
                            angle_to_previous_accepted_deg=r['angle_to_previous_deg'], d2_names=np.array(['identity', 'rot180_x', 'rot180_y', 'rot180_z']),
                            rule=np.array(D2_RULE), source=np.array(rel(m['file'])), depth=np.array(CLIP_FILES['depth_lag' if C['rec']['motion'] == 'hand throw' else 'depth']),
                            note=np.array("World frame = robot base (this recording's calibration); capture_s = this camera's capture time, s since the first "
                                          'trajectory row. poses_world_raw = FoundationPose output mapped to the world frame, unchanged.'))


# --------------------------------------------------------------------------------------------------------------------- depth against the board plane
def board_plane(run_dir):
    """Plane through the corners of all calibration boards (metadata.yml world_anchoring: anchor_to_base @ pattern_to_anchor), base frame, normal up."""
    import yaml
    cal = yaml.safe_load((Path(run_dir) / 'metadata.yml').read_text())['calibration']
    wa = cal['world_anchoring']
    A_ = np.array(wa['anchor_to_base'])
    graph = {k: np.array(v) for k, v in wa['pattern_to_anchor'].items()}
    graph[wa['anchor_pattern_id']] = np.eye(4)
    sq = cal.get('measured_squares_mm') or {}
    pts = []
    for k, T in graph.items():
        spec = next((p['spec'] for p in cal['patterns_used'] if p.get('library_id') == k), {}) or {}
        nx, ny = spec.get('dimensions', [8, 6])
        s = float(sq.get(k, 32.0)) / 1000
        for cx, cy in ((0, 0), (nx * s, 0), (0, ny * s), (nx * s, ny * s)):
            pts.append((A_ @ T @ np.array([cx, cy, 0, 1.]))[:3])
    pts = np.array(pts)
    c = pts.mean(0)
    nrm = np.linalg.svd(pts - c)[2][-1]
    nrm = nrm if nrm[2] > 0 else -nrm
    return dict(calibration_id=cal['id'], normal=nrm, point=c, d=float(nrm @ c), boards=len(graph), corner_residual_mm=summary(np.abs((pts - c) @ nrm) * 1000),
                tilt_from_base_xy_deg=round(float(np.degrees(np.arccos(nrm[2]))), 2))


def depth_vs_plane(o, plane):
    """Depth of the table on the last rest rows of one clip against the board plane, per camera: e = measured camera-z depth minus the depth of
    the pixel ray's intersection with the plane (positive = farther), and the same error along the ray (range). Rest rows keep their recorded
    depth, so the gap-corrected depth file serves."""
    import cv2
    dc_ = A['depth_check']
    meta = json.loads(clip_file(o, 'record').read_text())
    zz = np.load(clip_file(o, 'depth_lag'))
    scale, n = float(zz['scale_m_per_unit']), len(zz['rows'])
    mot = sorted({int(k) for ix in (meta.get('motion_review') or {}).get('clip_indices', []) for k in ix})
    ks = [k for k in range(n) if k > (mot[-1] if mot else -1)][-dc_['frames']:]
    if not ks:
        return None
    st = dc_['pixel_step']
    uu, vv = np.meshgrid(np.arange(st // 2, 640, st), np.arange(st // 2, 480, st))
    uu, vv = uu.ravel(), vv.ravel()
    out = {}
    for v in VIEWS:
        K, Wv = np.array(meta['cameras'][v]['K']), np.array(meta['cameras'][v]['W'])
        R, t = Wv[:3, :3], Wv[:3, 3]
        ray = np.linalg.inv(K) @ np.stack([uu, vv, np.ones(uu.size)])
        zexp = (plane['d'] - plane['normal'] @ t) / ((R.T @ plane['normal']) @ ray)
        Xb = (R @ (ray * zexp)).T + t
        intable = (zexp > 0.3) & (zexp < 3.0) & (Xb[:, 0] > 0.30) & (Xb[:, 0] < 1.0) & (np.abs(Xb[:, 1]) < 0.45)
        masks = np.unpackbits(np.load(clip_file(o, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
        kern = np.ones((2 * dc_['box_margin_px'] + 1,) * 2, np.uint8)
        E, Z, U, V = [], [], [], []
        for k in ks:
            zm = zz[v][k][vv, uu].astype(float) * scale
            box = cv2.dilate(masks[k].astype(np.uint8), kern)[vv, uu].astype(bool)
            ok = intable & (zm > 0) & ~box & (np.abs(zm - zexp) < 0.06)
            E.append(zm[ok] - zexp[ok]); Z.append(zexp[ok]); U.append(uu[ok]); V.append(vv[ok])
        e, z, u, w = (np.concatenate(x) for x in (E, Z, U, V))
        if len(e) < 500:
            out[v] = dict(pixels=int(len(e)), note='too few table pixels')
            continue
        rng = e * np.linalg.norm(np.linalg.inv(K) @ np.stack([u, w, np.ones(len(u))]), axis=0)
        out[v] = dict(pixels=int(len(e)), depth_err_median_mm=round(float(np.median(e)) * 1000, 2), _e=e, _z=z, _r=rng)
    return out


def depth_diagnosis(clips):
    """Per calibration and camera: the table depth error against the board plane, pooled over the rest rows of every hand throw (a tray clip's
    rest rows show the tray, not the table). The median range error is the depth correction of that camera and calibration."""
    planes, per = {}, {}
    for C in clips:
        if C['run'] not in planes:
            planes[C['run']] = board_plane(path(CFG['paths']['data']) / C['run'])
        if C['rec']['motion'] != 'hand throw':
            continue
        r = depth_vs_plane(C['o'], planes[C['run']])
        if r:
            per[C['rec']['clip']] = dict(date=C['rec']['date'], calibration=planes[C['run']]['calibration_id'][:8], **r)
    groups = {}
    for clip, r in per.items():
        for v in VIEWS:
            if '_e' in r.get(v, {}):
                g = groups.setdefault((r['date'], r['calibration'], v), dict(e=[], z=[], r=[], meds=[]))
                g['e'].append(r[v]['_e']); g['z'].append(r[v]['_z']); g['r'].append(r[v]['_r']); g['meds'].append(float(np.median(r[v]['_r'])) * 1000)
    rows = []
    for (day, cal, v), g in sorted(groups.items()):
        e, z, rr = (np.concatenate(g[k]) for k in ('e', 'z', 'r'))
        a, b = np.linalg.lstsq(np.stack([np.ones(len(z)), z - 1.0], 1), e, rcond=None)[0]
        rows.append(dict(date=day, calibration=cal, camera=v, clips=len(g['meds']), pixels=int(len(e)), depth_err_median_mm=round(float(np.median(e)) * 1000, 2),
                         range_err_median_mm=round(float(np.median(rr)) * 1000, 2), clip_median_range_mm=[round(min(g['meds']), 1), round(max(g['meds']), 1)],
                         fit_mm_at_1m=round(float(a) * 1000, 2), fit_mm_per_m=round(float(b) * 1000, 2),
                         depth_m_p5_p95=[round(float(np.percentile(z, 5)), 2), round(float(np.percentile(z, 95)), 2)]))
    return dict(by_day_camera=rows, shifts_mm={(r['calibration'], r['camera']): r['range_err_median_mm'] for r in rows},
                planes={s: dict(calibration=p['calibration_id'][:8], normal=[float(x) for x in p['normal']], d=p['d'], tilt_deg=p['tilt_from_base_xy_deg'],
                                corner_residual_mm=p['corner_residual_mm']) for s, p in planes.items()})


# --------------------------------------------------------------------------------------------------------------------- depth correction
def shift_positions(p, cam, delta_mm):
    """Move positions toward the camera centre by delta_mm along the line of sight."""
    u = p - cam
    return p - delta_mm / 1000 * u / np.linalg.norm(u, axis=-1, keepdims=True)


def two_view_rows(C, T_by):
    """Per camera and row: the row-time-corrected capture time (friction.row_time_ms_per_row at the image row of the corrected pose centre, of
    the mask centroid where there is no pose) and the depth-free two-camera position of the box: the mask centroid corrected by the silhouette
    offset of the registered box (centroid of the projected mesh box minus its projected centre, when a pose exists), its ray crossed with the
    other camera's corrected-centroid ray interpolated in time between the bracketing rows (at most 50 ms apart); the midpoint of the shortest
    segment and its length (the miss). Rows where either camera has no mask get NaN. Stored next to the poses, used by no stage yet."""
    import cv2
    F, n = CFG['friction'], C['n']
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.asarray(C['ext']) / 2
    geo = {}
    for v in VIEWS:
        if v not in C.get('cent', {}):
            continue
        K, W = np.array(C['meta']['cameras'][v]['K'], float), C['W'][v]
        R, c = W[:3, :3], W[:3, 3]
        t0 = np.asarray(C['methods'][f'FP-{v[0].upper()}']['t'], float) if f'FP-{v[0].upper()}' in C['methods'] else (C['tL'] if v == 'left' else C['tR'])
        px, t_row = np.full((n, 2), np.nan), np.full(n, np.nan)
        T = T_by.get(v)
        for k in range(n):
            cen = C['cent'][v][k]
            if not np.isfinite(cen).all():
                continue
            off, row = np.zeros(2), cen[1]
            if T is not None and np.isfinite(T[k]).all():
                pts = np.vstack([corners @ T[k][:3, :3].T + T[k][:3, 3], T[k][:3, 3][None]])
                pc = (pts - c) @ R
                if (pc[:, 2] > 0.05).all():
                    uv = np.c_[K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]]
                    M = cv2.moments(cv2.convexHull(uv[:8].astype(np.float32)))
                    if M['m00'] > 0:
                        off = np.array([M['m10'] / M['m00'], M['m01'] / M['m00']]) - uv[8]
                    row = uv[8, 1]
            px[k] = cen - off
            t_row[k] = t0[k] + F['row_time_ms_per_row'] * 1e-3 * (row - F['row_time_reference_row'])
        dirs = np.full((n, 3), np.nan)
        fin = np.isfinite(px).all(1)
        if fin.any():
            d = (R @ (np.linalg.inv(K) @ np.c_[px[fin], np.ones(fin.sum())].T)).T
            dirs[fin] = d / np.linalg.norm(d, axis=1, keepdims=True)
        geo[v] = dict(c=c, t=t_row, dirs=dirs)
    out = {}
    for v in geo:
        w = 'right' if v == 'left' else 'left'
        X, miss = np.full((n, 3), np.nan), np.full(n, np.nan)
        if w in geo:
            A, B = geo[v], geo[w]
            okB = np.isfinite(B['t']) & np.isfinite(B['dirs']).all(1)
            tB, dB = B['t'][okB], B['dirs'][okB]
            order = np.argsort(tB)
            tB, dB = tB[order], dB[order]
            for k in range(n):
                if not np.isfinite(A['t'][k]) or len(tB) < 2:
                    continue
                j = np.searchsorted(tB, A['t'][k])
                if j == 0 or j >= len(tB) or tB[j] - tB[j - 1] > 0.05:
                    continue
                wgt = (A['t'][k] - tB[j - 1]) / (tB[j] - tB[j - 1])
                d2 = (1 - wgt) * dB[j - 1] + wgt * dB[j]
                d2 /= np.linalg.norm(d2)
                d1, wv = A['dirs'][k], A['c'] - B['c']
                a, b, cc = d1 @ d1, d1 @ d2, d2 @ d2
                dd, e = d1 @ wv, d2 @ wv
                den = a * cc - b * b
                if abs(den) < 1e-12:
                    continue
                s1, s2 = (b * e - cc * dd) / den, (a * e - b * dd) / den
                p1, p2 = A['c'] + s1 * d1, B['c'] + s2 * d2
                X[k], miss[k] = 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2)) * 1000
        out[v] = dict(t=geo[v]['t'], X=X, miss=miss)
    return out


def correct_depth(C, shifts, write=True):
    """The resolved series of each camera moved toward that camera by its shift (rotations unchanged), from the in-memory analysis (C['d2']);
    written as the corrected series (CLIP_FILES corrected, in analysis/) when `write`, together with the row-time-corrected capture time and
    the depth-free two-camera position of every row (two_view_rows). Returns per camera (corrected poses, accepted, shift)."""
    out, cal = {}, (C['cal'] or '')[:8]
    for v in VIEWS:
        s = v[0].upper()
        delta = shifts.get((cal, v))
        if s not in C['d2'] or delta is None:
            continue
        m, r = C['methods'][f'FP-{s}'], C['d2'][s]
        cam = C['W'][v][:3, 3]
        T = m['T'].copy()
        T[:, :3, :3] = np.where(np.isfinite(r['R']), r['R'], T[:, :3, :3])
        ok = np.isfinite(T[:, :3, 3]).all(1)
        T[ok, :3, 3] = shift_positions(T[ok, :3, 3], cam, delta)
        out[v] = (T, r['acc'], delta)
    if not write:
        return out
    tv = two_view_rows(C, {v: out[v][0] for v in out})
    for v, (T, acc, delta) in out.items():
        s, m, r = v[0].upper(), C['methods'][f'FP-{v[0].upper()}'], C['d2'][v[0].upper()]
        cam, f = C['W'][v][:3, 3], clip_file(C['o'], 'resolved', v)
        z = dict(rows=C['rows'], capture_s=m['t'], d2_index=r['d2'], below_table=C['impl'][f'FP-{s}']['below'], jump=C['impl'][f'FP-{s}']['jump'])
        x = tv.get(v) or dict(t=np.full(C['n'], np.nan), X=np.full((C['n'], 3), np.nan), miss=np.full(C['n'], np.nan))
        np.savez_compressed(clip_file(C['o'], 'corrected', v, make=True), rows=z['rows'], capture_s=z['capture_s'], poses_world=T,
                            d2_index=z['d2_index'], accepted=acc, below_table=z['below_table'], jump=z['jump'], shift_mm=np.array(delta),
                            camera_centre_world=cam, calibration_id=np.array(cal), source=np.array(rel(f)),
                            model=np.array('constant range shift toward this camera along the line of sight through each estimate; shift = median table range '
                                           'error of the raw depth against the calibrated board plane, per camera and calibration; rotations unchanged'),
                            capture_row_s=x['t'], two_view_xyz=x['X'], two_view_miss_mm=x['miss'],
                            two_view_model=np.array('capture_row_s = capture_s + friction.row_time_ms_per_row x (image row of the corrected pose centre, else of the mask '
                                                    'centroid, - row_time_reference_row), every row with a pose or a mask; two_view_xyz = the box centre from the two '
                                                    'cameras without depth (mask centroids corrected by the silhouette offset of the registered box, this camera\'s ray '
                                                    'at capture_row_s crossed with the other camera\'s ray interpolated in time), two_view_miss_mm = the distance between '
                                                    'the two rays at the crossing; NaN where a camera has no mask or no bracketing rows. Stored for every row, used by no '
                                                    'stage yet.'))
    return out


def correction_checks(clips, corrected, planes):
    """What the correction changes: left/right gap at rest and resting centre height above the board plane, before and after."""
    gap_b, gap_a, heights = [], [], []
    for C in clips:
        cor = corrected[C['rec']['clip']]
        if 'left' in cor and 'right' in cor:
            for k in range(C['n']):
                if C['phase'][k] == 'rest' and cor['left'][1][k] and cor['right'][1][k]:
                    gap_b.append(float(np.linalg.norm(C['methods']['FP-L']['T'][k][:3, 3] - C['methods']['FP-R']['T'][k][:3, 3]) * 1000))
                    gap_a.append(float(np.linalg.norm(cor['left'][0][k][:3, 3] - cor['right'][0][k][:3, 3]) * 1000))
        pl = planes[C['run']]
        n, d = np.asarray(pl['normal']), float(pl['d'])
        for v in VIEWS:
            if v not in cor:
                continue
            m = C['methods'][f'FP-{v[0].upper()}']
            ks = [k for k in range(C['n']) if C['phase'][k] == 'rest' and cor[v][1][k]]
            if ks:
                vert = [int(np.abs(n @ cor[v][0][k][:3, :3]).argmax()) for k in ks]
                heights.append(dict(clip=C['rec']['clip'], camera=v, calibration=(C['cal'] or '')[:8], rest_samples=len(ks),
                                    before_mm=round(float(np.median([n @ m['T'][k][:3, 3] - d for k in ks])) * 1000, 2),
                                    after_mm=round(float(np.median([n @ cor[v][0][k][:3, 3] - d for k in ks])) * 1000, 2),
                                    mesh_half_extent_mm=round(float(np.median([C['ext'][a] / 2 for a in vert]) * 1000), 2)))
    cals = sorted({h['calibration'] for h in heights})
    return dict(lr_gap=dict(rest_pairs=len(gap_b), before_mm=summary(gap_b), after_mm=summary(gap_a)), rest_height=heights,
                rest_height_summary={v: dict(before_mm=summary([h['before_mm'] for h in heights if h['camera'] == v]),
                                             after_mm=summary([h['after_mm'] for h in heights if h['camera'] == v])) for v in VIEWS},
                rest_height_by_calibration={c: {v: summary([h['after_mm'] for h in heights if h['camera'] == v and h['calibration'] == c]) for v in VIEWS} for c in cals})


def stored_shifts(dd, clips):
    """Clips recorded on a day without analysed hand throws of their calibration (the tray clips: their calibration is shared with collection229,
    recorded four days later, and a camera's depth error drifts from day to day) take the shifts of their calibration from the depth_correction.json
    named by analysis.depth_correction_from (read only, measured on the hand throws of their own days). dd records them (stored_shifts, both
    cameras: a tray plane needs no pose of its camera) and lists them in shifts_from; a calibration without analysed hand throws at all also gets
    them into shifts_mm. clip_shifts() applies them per clip."""
    f = CFG['analysis'].get('depth_correction_from')
    days = {(r['date'], r['calibration'], r['camera']) for r in dd['by_day_camera']}
    other_day = {((C['cal'] or '')[:8], v) for C in clips for v in VIEWS if (C['rec']['date'], (C['cal'] or '')[:8], v) not in days}
    if not f or not other_day:
        return dd
    stored = {tuple(k.split()): float(v) for k, v in json.loads(path(f).read_text())['model']['shifts_mm'].items()}
    use = {k: stored[k] for k in sorted(other_day) if k in stored}
    if not use:
        return dd
    missing = {k: v for k, v in use.items() if k not in dd['shifts_mm']}
    return dict(dd, shifts_mm={**dd['shifts_mm'], **missing}, stored_shifts=use, shifts_from={rel(path(f)): [f'{c} {v}' for c, v in use]})


def clip_shifts(C, dd):
    """The shifts (per calibration and camera) a clip's series use: the analysed hand throws' value, unless the clip was recorded on a day without
    such throws of its calibration and the stored file has the calibration (stored_shifts): then the stored value."""
    days = {(r['date'], r['calibration'], r['camera']) for r in dd['by_day_camera']}
    st = dd.get('stored_shifts', {})
    return {k: (st[k] if k in st and (C['rec']['date'], k[0], k[1]) not in days else s) for k, s in dd['shifts_mm'].items()}


def tray_planes(C, shifts):
    """Tray clips with tray masks: the tray floor per row and camera (poses.tray_plane, settings friction.tray.plane; the depth points moved by
    the camera's depth shift, as the box), written as CLIP_FILES tray_planes. Returns per camera the share of rows with a plane."""
    from poses import tray_plane
    P, out = CFG['friction']['tray']['plane'], {}
    dz = np.load(clip_file(C['o'], 'depth'))
    cal = (C['cal'] or '')[:8]
    for v in VIEWS:
        if not clip_file(C['o'], 'tray_masks', v).exists() or (cal, v) not in shifts:
            continue
        unpack = lambda key: np.unpackbits(np.load(clip_file(C['o'], key, v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640).astype(bool)
        tray, box = unpack('tray_masks'), unpack('masks')
        depth = dz[v].astype(np.float32) * float(dz['scale_m_per_unit'])
        K, W = np.array(C['meta']['cameras'][v]['K'], float), np.array(C['meta']['cameras'][v]['W'], float)
        n = C['n']
        rec = dict(normal=np.full((n, 3), np.nan), d_m=np.full(n, np.nan), centroid=np.full((n, 3), np.nan), axis=np.full((n, 3), np.nan),
                   axis_ratio=np.full(n, np.nan), extent=np.full((n, 4), np.nan), sigma_mm=np.full(n, np.nan), points=np.zeros(n, int), inliers=np.zeros(n, int))
        for k in range(n):
            r = tray_plane(tray[k], box[k], depth[k], K, W, shifts[(cal, v)], P, seed=k)
            for key, x in r.items():
                rec[key][k] = x
        valid = np.isfinite(rec['d_m'])
        tilt = np.degrees(np.arccos(np.clip(rec['normal'][:, 2], -1, 1)))
        np.savez_compressed(clip_file(C['o'], 'tray_planes', v, make=True), rows=C['rows'], capture_s=C['tL'] if v == 'left' else C['tR'], valid=valid,
                            tilt_deg=tilt, shift_mm=np.array(shifts[(cal, v)]), settings=np.array(json.dumps(P)), **rec,
                            note=np.array('base frame (z up); tray floor plane normal . x = d_m from the depth inside the tray mask (box excluded), points moved toward '
                                          'the camera by shift_mm; centroid / axis = footprint of the tray and box masks on that plane (axis toward the handle side)'))
        out[v] = round(float(valid.mean()), 3)
    return out


def analyse_checks(clips, dd, checks):
    """Analyse checks of the hand throws with a left pose (thresholds: checks in the config; with the right camera not posed its parts say so
    and the left/right distance is not checked): slide rows rejected by the plausibility tests per camera; accepted left-camera slide rows left
    for the friction stage (friction.min_slide_samples); the resting object centre above the board plane after the depth correction
    (correction_checks); the left/right distance at rest after the correction; whether the left-camera slide speed (local fits on accepted
    rows) only falls, from its largest rise between neighbouring accepted slide rows; and for proposed entries (overview --propose) the left
    pose's lowest corner at the first slide rows against the resting table height (the proposed landing checked after the poses). Tray clips
    with tray masks: the share of rows with a tray floor plane per camera."""
    from common import check
    K, need = CFG['checks'], CFG['friction']['min_slide_samples']
    heights, out = {(h['clip'], h['camera']): h['after_mm'] for h in checks['rest_height']}, []
    for C in clips:
        if C['rec']['motion'] != 'hand throw' or 'FP-L' not in C['methods']:   # the left camera's checks need only the left pose
            continue
        clip, ph, mL = C['rec']['clip'], C['phase'], C['methods']['FP-L']
        look = f"{rel(clip_file(C['o'], 'analysis_check'))} (analyse --plot)"
        slide = [k for k in range(C['n']) if ph[k] == 'slide']
        rej = {m['cam']: sum(1 for k in slide if m['ok'][k] and not m['acc'][k]) for m in C['methods'].values()}
        est = {m['cam']: sum(1 for k in slide if m['ok'][k]) for m in C['methods'].values()}
        R = K['slide_rows_rejected']
        out.append(check('slide rows rejected by the plausibility tests', all(rej[v] <= R[v] for v in rej),
                         ', '.join(f'{v} {rej[v]} of {est[v]}' if v in rej else f'{v} not posed' for v in VIEWS),
                         'at most ' + ', '.join(f'{R[v]} {v}' for v in VIEWS), look, clip, x=rej))
        left = sum(1 for k in slide if mL['acc'][k])
        out.append(check('accepted left-camera slide rows', left >= need, f'{left} of {len(slide)} slide rows',
                         f'at least {need}, friction.min_slide_samples; with fewer the friction stage leaves the throw out', look, clip, x=left))
        lo, hi = K['rest_height_mm']
        if C['obj']['name'] != 'box':   # another object (the can): its resting half height, a priori +- 5 mm (the stored thresholds are the box's)
            vert = [int(np.abs(np.asarray(dd['planes'][C['run']]['normal']) @ C['methods'][f'FP-{v[0].upper()}']['T'][k][:3, :3]).argmax())
                    for v in VIEWS if f'FP-{v[0].upper()}' in C['methods'] for k in range(C['n']) if C['phase'][k] == 'rest' and C['methods'][f'FP-{v[0].upper()}']['acc'][k]]
            half = float(np.asarray(C['obj']['dimensions_m'])[int(np.median(vert))] / 2) * 1000 if vert else None
            lo, hi = (half - 5, half + 5) if half is not None else (lo, hi)
        posed = {m['cam'] for m in C['methods'].values()}
        hh = {v: heights.get((clip, v)) for v in VIEWS}
        out.append(check('resting object centre above the board plane after the depth correction', all(x is None or lo <= x <= hi for x in hh.values()),
                         ', '.join(f'{v} {x:.1f} mm' if x is not None else f'{v} no accepted rest row' if v in posed else f'{v} not posed' for v, x in hh.items()),
                         f'{lo:g}-{hi:g} mm per camera' + ('' if C['obj']['name'] == 'box' else f" (the {C['obj']['name']}'s resting half height, a priori +- 5 mm)"),
                         look + ' and depth_correction.json (rest_height)', clip, x=hh))
        cor = correct_depth(C, clip_shifts(C, dd), write=False)
        d = [np.linalg.norm(cor['left'][0][k][:3, 3] - cor['right'][0][k][:3, 3]) * 1000 for k in range(C['n'])
             if ph[k] == 'rest' and cor['left'][1][k] and cor['right'][1][k]] if {'left', 'right'} <= set(cor) else []
        out.append(check('left/right distance at rest after the depth correction', not d or np.median(d) <= K['lr_distance_rest_mm'],
                         f"median {np.median(d):.1f} mm over {len(d)} rest row{'s' if len(d) > 1 else ''}" if d else
                         'not checked (right camera not posed)' if 'right' not in posed else 'not checked (no rest row accepted in both cameras)',
                         f"at most {K['lr_distance_rest_mm']:g} mm", look, clip, x=round(float(np.median(d)), 2) if d else None))
        if 'proposal' in C['rec']['entry'] and C['table'].get('FP-L') is not None:   # proposed labels: the box is on the table at the first slide rows
            above = [mL['zlow'][k] * 1000 - C['table']['FP-L'] for k in slide if mL['acc'][k]][:2]
            out.append(check('proposed landing: the box is on the table at the first slide rows (left pose)', bool(above) and np.median(above) <= CFG['propose']['landing_mm'],
                             f"lowest corner {np.median(above):+.0f} mm above the run's resting table height (first {len(above)} accepted slide rows)" if above
                             else 'not checked (no accepted slide row)', f"at most {CFG['propose']['landing_mm']:g} mm (propose.landing_mm)",
                             f"{look} and {C['rec']['entry']['proposal'].get('image')}", clip, x=round(float(np.median(above)), 1) if above else None))
        sp = [float(np.linalg.norm(mL['vvel'][k][:2])) for k in slide if mL['acc'][k] and np.isfinite(mL['vvel'][k]).all()]
        rise = float(np.max(np.diff(sp))) if len(sp) >= 2 else None
        out.append(check('left-camera slide speed only falls', rise is None or rise <= K['slide_speed_rise_m_s'],
                         f'largest rise {rise:+.3f} m/s between neighbouring rows ({len(sp)} slide speeds, {sp[0]:.2f} -> {sp[-1]:.2f} m/s)' if rise is not None
                         else f'not checked ({len(sp)} slide speed)', f"no rise above {K['slide_speed_rise_m_s']:g} m/s", look, clip, x=rise))
    for C in clips:
        if 'tray_planes' in C:   # tray clips with tray masks: rows whose depth gave a tray floor plane, per camera
            share = C['tray_planes']
            out.append(check('rows with a tray floor plane', bool(share) and min(share.values()) >= K['tray_plane_rows'],
                             ', '.join(f'{v} {100 * s:.0f}%' for v, s in share.items()) or 'none (no tray masks or no depth shift)', f"at least {100 * K['tray_plane_rows']:g}% per camera",
                             f"{rel(clip_file(C['o'], 'tray_check'))} (analyse --plot)", C['rec']['clip'], x=share))
    return out


def analyse_all(records, write=True):
    """The analysis stage for every clip with estimates: plausibility, velocities, symmetry resolution, depth diagnosis and correction (shifts of
    calibrations without analysed hand throws from analysis.depth_correction_from), and the tray floor of tray clips with tray masks. With
    `write` the resolved and corrected series (and tray planes) go into each clip's analysis/ (the friction stage reads them); without it (the
    reports, the friction plan) nothing is written. Returns the clips, the depth diagnosis and the correction checks (hand throws)."""
    clips = analyse([c for c in (load_clip(r) for r in records) if c is not None])
    for C in clips:
        postprocess(C)
        if write:
            save_resolved(C)
    dd = stored_shifts(depth_diagnosis(clips), clips)
    corrected = {C['rec']['clip']: correct_depth(C, clip_shifts(C, dd), write=write) for C in clips}
    if write:
        for C in clips:
            if C['rec']['motion'] != 'hand throw' and any(clip_file(C['o'], 'tray_masks', v).exists() for v in VIEWS):
                C['tray_planes'] = tray_planes(C, clip_shifts(C, dd))
    hand = [C for C in clips if C['rec']['motion'] == 'hand throw']
    return clips, dd, correction_checks(hand, corrected, dd['planes'])


def depth_record(dd, checks):
    """depth_correction.json: the correction (one range shift per camera and calibration) and what it changes."""
    return dict(model=dict(kind='constant range shift along the line of sight', shifts_mm={f'{c} {v}': s for (c, v), s in sorted(dd['shifts_mm'].items())},
                           **({'stored_shifts_for_clips_of_other_days': {f'{c} {v}': s for (c, v), s in sorted(dd['stored_shifts'].items())}, 'shifts_from': dd['shifts_from']}
                              if dd.get('stored_shifts') else {})),
                inputs=dict(depth=CLIP_FILES['depth_lag'], poses=CLIP_FILES['poses'], depth_lag_values=CFG['depth_lag'].get('values')),
                by_day_camera=dd['by_day_camera'], planes=dd['planes'], **checks)
