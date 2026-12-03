"""Friction of the thrown object from the analysed clip series: observation files and fit configs for scripts/video_sysid.py, the fits (EKI and
CEM) in the SIMPLE container, the predictions (stop prediction and mid-slide test, container side too), a simulator-free deceleration check per
throw, and the box on the tray (held by the robot or by hand): tray pose, slip onsets (static friction) and free slides (kinetic friction).

Frames and units: world = robot base (z up), metres, seconds. Table frame (one per calibration): z = normal of the calibrated board plane, x = world
x projected on that plane, origin chosen so that resting object centres sit at half the real thickness of the resting face (box: 13 mm). Throw
observations are the depth-corrected, symmetry-resolved series of one camera, each pose at its row-time-shifted capture time: variant corr_left
(the left camera) and corr_right (the right camera; friction.cameras). Tray frame: floor plane under the box; robot-held from the box resting
on the tray at the clip start, moved with the recorded end-effector pose; held by hand from the cameras' floor planes (tray_clip).

Outputs in one folder (pipeline.py friction --out DIR, under Perception/ so the container sees it): observations/hand_throws_<variant>.npz,
plan.json, configs/<fit>_<optimizer>.yaml, fits/<fit>/<optimizer>/ (video_sysid summary.json, fit.npz, per-throw files),
fits/predictions.json + predictions_<variant>.npz (stop prediction, mid-slide test, held-out throws) and fits/series/<throw>_<variant>.png
(reports.prediction_series), trays.json, tray_fit/<slide>.npz + staged.json + tray_fit/<slide>/<optimizer>/.
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from common import CFG, CLIP_FILES, ROOT, VIEWS, path, rel, write_json, d2_resolve, summary, clip_file, object_of

F = CFG['friction']
G = F['model']['gravity_m_s2']
REAL = np.array(CFG['assets']['box_dimensions_m'])   # the butter box (the tray clips)
R_STOP_M = 0.003   # stopped = every later sample within 3 mm (horizontal) of the final position; the same rule for measured and simulated series
FITS_OF_VARIANT = {'corr_left': 'first_pass'}


# --------------------------------------------------------------------------------------------------------------------- options
def positions_mode():
    """friction.positions: depth (the pose's own position; the default), surface (line of sight cut with the resting-height plane; a check),
    two_view (both cameras' lines of sight crossed; a check)."""
    return F.get('positions', 'depth')


def cameras_mode():
    """friction.cameras: both (the default: every fit for the left and for the right camera), left, right."""
    return F.get('cameras', 'both')


def fits_of_variant():
    """Fit name per series variant. The main camera keeps the plain names (first_pass, second_<group>); cameras: both adds the right camera's
    corr_right series as first_pass_right / second_<group>_right; cameras: right makes corr_right the main variant under the plain names."""
    if cameras_mode() == 'right':
        return {'corr_right': 'first_pass', 'corr_left': 'first_pass_left'}
    m = dict(FITS_OF_VARIANT)
    if cameras_mode() == 'both':
        m['corr_right'] = 'first_pass_right'
    return m


def options():
    """The friction options in force, for the record in plan.json (the fit settings that are not the plain pose positions of one camera)."""
    o = dict(positions=positions_mode(), cameras=cameras_mode(), observation=F.get('observation', 'position_and_rotation'))
    if F.get('row_time_ms_per_row', 0):
        o.update(row_time_ms_per_row=F['row_time_ms_per_row'], row_time_reference_row=F.get('row_time_reference_row', 240))
    if F.get('border_check'):
        o['border_check'] = True
    if (F.get('landing') or {}).get('enabled'):
        o['landing'] = F['landing']
    o['forecast'] = dict(F.get('forecast') or {})
    return o


def camera_geometry(C, cam):
    """Intrinsics K, the camera-to-world rotation and the camera centre of one camera of a clip (its input.json)."""
    K, W = np.array(C['meta']['cameras'][cam]['K'], float), np.array(C['meta']['cameras'][cam]['W'], float)
    return K, W[:3, :3], W[:3, 3]


def pixel_rows(C, cam, p):
    """Image row of world points p in camera cam (nan where p is not finite)."""
    K, R, c = camera_geometry(C, cam)
    pc = (p - c) @ R
    with np.errstate(invalid='ignore', divide='ignore'):
        return K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]


def shifted_times(C, cam, p, t):
    """friction.row_time_ms_per_row: the capture time of a row plus the row time times (the pose centre's image row - the reference row); the
    rolling shutter exposes the rows one after another, so the box's row is captured later than the frame's time stamp says. 0 = today's times."""
    tau = F.get('row_time_ms_per_row', 0)
    if not tau:
        return t
    rows = pixel_rows(C, cam, p)
    return np.where(np.isfinite(rows), t + tau * 1e-3 * (rows - F.get('row_time_reference_row', 240)), t)


def interp_dir(tq, t, D):
    """Unit directions D at times t (sorted) interpolated to the times tq; nan where no two frames bracket tq within 40 ms (one capture period plus slack)."""
    out = np.full((len(tq), 3), np.nan)
    for i, x in enumerate(tq):
        j = np.searchsorted(t, x)
        if j == 0 or j >= len(t) or t[j] - t[j - 1] > 0.04:
            if j < len(t) and abs(t[j] - x) < 1e-4:
                out[i] = D[j]
            elif j == len(t) and abs(t[-1] - x) < 1e-4:
                out[i] = D[-1]
            continue
        w = (x - t[j - 1]) / (t[j] - t[j - 1])
        d = (1 - w) * D[j - 1] + w * D[j]
        out[i] = d / np.linalg.norm(d)
    return out


def closest(c1, d1, c2, d2):
    """Midpoint of the shortest segment between the lines c1 + s d1 and c2 + u d2 (rows of d1, d2), and its length."""
    w = (c1 - c2).ravel()
    a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    s1, s2 = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = c1 + s1[:, None] * d1, c2 + s2[:, None] * d2
    return 0.5 * (p1 + p2), np.linalg.norm(p1 - p2, axis=1)


def reposition(C, cam, p, acc, t, mode, other=None):
    """Positions without the depth (friction.positions). surface: each accepted pose's line of sight (camera centre through the pose centre) cut
    with the plane at the throw's resting height (board-plane normal through the median of the accepted rest rows): the depth only decides where
    along the ray the pose sat, the pixel decides the rest. two_view: the crossing (midpoint of the shortest segment) of this camera's line of
    sight with the other camera's, the other camera's directions interpolated in time to this camera's frames; a row without two bracketing frames
    of the other camera within 40 ms keeps the surface position and is flagged. Returns the positions and the per-row fallback flags."""
    from series import board_plane
    pl = board_plane(path(CFG['paths']['data']) / C['run'])
    n = np.asarray(pl['normal'], float)
    K, R, c = camera_geometry(C, cam)
    q, fb = p.copy(), np.zeros(len(p), bool)
    est = np.isfinite(p).all(1)
    rest = [k for k in range(C['n']) if C['phase'][k] == 'rest' and acc[k] and est[k]]
    if not rest:   # no resting height to cut with: the depth positions stay
        return q, fb
    h = float(np.median(p[rest] @ n))
    ks = np.flatnonzero(acc & est)
    d = p[ks] - c
    d /= np.linalg.norm(d, axis=1)[:, None]
    q[ks] = c + ((h - n @ c) / (d @ n))[:, None] * d
    if mode == 'two_view':
        po, acco, to, camo = other if other is not None else (None, None, None, None)
        oko = acco & np.isfinite(po).all(1) if po is not None else np.zeros(0, bool)
        if oko.sum() >= 2:
            Ko, Ro, co = camera_geometry(C, camo)
            do = po[oko] - co
            do /= np.linalg.norm(do, axis=1)[:, None]
            order = np.argsort(to[oko])
            di = interp_dir(t[ks], to[oko][order], do[order])
            good = np.isfinite(di).all(1)
            if good.any():
                q[ks[good]] = closest(c[None], d[good], co[None], di[good])[0]
            fb[ks[~good]] = True
        else:
            fb[ks] = True
    return q, fb


def border_rows(C, cam, win, acc):
    """Rows of the fit window on which the projected real object touches the image border (within friction.border_px) in camera cam."""
    m = C['methods'].get(f'FP-{cam[0].upper()}')
    if m is None:
        return None
    K, R, c = camera_geometry(C, cam)
    h = np.array(C['obj']['dimensions_m']) / 2
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    px = F.get('border_px', 2)
    n = 0
    for k in win:
        T = m['T'][k]
        if not (m['ok'][k] and np.isfinite(T).all()):   # this camera's own accepted poses
            continue
        pw = corners @ T[:3, :3].T + T[:3, 3]
        pc = (pw - c) @ R
        u, v = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        if u.min() < px or v.min() < px or u.max() > 639 - px or v.max() > 479 - px:
            n += 1
    return n


def group_of(src):
    """Recording group of a source run: the collection for 221/226/227, else the run (collection223/runN)."""
    for g in ('collection226', 'collection227', 'collection221'):
        if src.startswith(g):
            return g
    return src


# --------------------------------------------------------------------------------------------------------------------- throw observations
def rot_velocity(t, R, seg, window=5):
    """Angular velocity (world, rad/s) at each accepted sample: least-squares slope of log(R_j R_k^T) against t_j - t_k over the nearest `window`
    (else 3) accepted samples of the same segment."""
    from scipy.spatial.transform import Rotation
    W = np.full((len(t), 3), np.nan)
    for s in np.unique(seg[seg >= 0]):
        ks = np.flatnonzero(seg == s)
        w = window if len(ks) >= window else 3 if len(ks) >= 3 else 0
        if not w:
            continue
        for j, k in enumerate(ks):
            lo = min(max(j - w // 2, 0), len(ks) - w)
            sel = ks[lo:lo + w]
            rv = np.array([(Rotation.from_matrix(R[i]) * Rotation.from_matrix(R[k]).inv()).as_rotvec() for i in sel])
            W[k] = np.linalg.lstsq(np.stack([t[sel] - t[k], np.ones(len(sel))], 1), rv, rcond=None)[0][0]
    return W


def observation_series(C, variant):
    """(positions [n,3], rotations [n,3,3], accepted [n], times [n]) in the world frame of one camera's depth-corrected, symmetry-resolved
    series: corr_left (the left camera) or corr_right (the right camera), each pose at its row-time-shifted capture time
    (friction.row_time_ms_per_row) and, with friction.positions surface or two_view, with the depth-free position; the fallback flags of
    two_view are kept on the clip."""
    cam = 'right' if variant == 'corr_right' else 'left'
    z = np.load(clip_file(C['o'], 'corrected', cam))
    P = z['poses_world']
    p, R, acc, t = P[:, :3, 3], P[:, :3, :3], z['accepted'].astype(bool), C['methods'][f'FP-{cam[0].upper()}']['t']
    if variant == 'corr_right':   # a repeated right capture (the same time as the row before) is the same image again: build() writes it as an invalid row (the
        C.setdefault('repeat_rows', {})[variant] = np.r_[False, np.diff(t) <= 1e-4]   # first row stays); the phases, windows and velocities still see the row
    t = shifted_times(C, cam, p, t)
    if positions_mode() in ('surface', 'two_view'):
        C.setdefault('pose_positions', {})[variant] = p.copy()   # the pose's own (depth) positions: the landing option reads the height from them
        other = None
        if positions_mode() == 'two_view':
            oc = 'right' if cam == 'left' else 'left'
            fo = clip_file(C['o'], 'corrected', oc)
            if fo.exists() and f'FP-{oc[0].upper()}' in C['methods']:
                zo = np.load(fo)
                po, to = zo['poses_world'][:, :3, 3], C['methods'][f'FP-{oc[0].upper()}']['t']
                other = (po, zo['accepted'].astype(bool) & np.r_[True, np.diff(to) > 1e-4], shifted_times(C, oc, po, to), oc)   # repeated captures dropped as above
        p, fb = reposition(C, cam, p, acc, t, positions_mode(), other)
        C.setdefault('position_fallback', {})[variant] = fb
    return p, R, acc, t


def lowest_vertex(p, R, dims):
    """Height (m) of the lowest corner of the real object (box of dimensions dims in its mesh frame) at centre p, rotation R."""
    h = np.asarray(dims) / 2
    c = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return float((c @ R.T + p)[:, 2].min())


def run_object(clips):
    """The one object of a friction run (common.object_of of the clips' sets); a run that mixes objects stops: one observation file and fit
    model hold one body."""
    objs = {json.dumps(C['obj'], sort_keys=True): C['obj'] for C in clips}
    if len(objs) > 1:
        raise SystemExit(f"friction: the clip sets film different objects ({', '.join(o['name'] for o in objs.values())}); run them separately (--sets)")
    return next(iter(objs.values())) if objs else object_of()


def sim_body(obj):
    """The simulator body of an object: dimensions_m in the simulator's frame and the shape for video_sysid (box: the real dimensions, mesh
    frame; cylinder: axis z, [2r, 2r, h], shape {kind, radius_m, height_m})."""
    s = obj.get('shape')
    if s and s.get('kind') == 'cylinder':
        return [2 * float(s['radius_m']), 2 * float(s['radius_m']), float(s['height_m'])], dict(kind='cylinder', radius_m=float(s['radius_m']), height_m=float(s['height_m']))
    return [float(x) for x in obj['dimensions_m']], None


def coulomb_fit(t, xy, v_start):
    """Simulator-free friction of one throw: p(t) = p_stop - u max(v0 - a t, 0)^2 / (2 a), constant deceleration a along a straight line then rest,
    fitted to the measured horizontal positions (m); mu = a / g with its standard error from the Jacobian. Ignores spin and path curvature."""
    from scipy.optimize import least_squares
    def model(x):
        rem = np.maximum(x[3] - x[4] * t, 0) ** 2 / (2 * x[4])
        return x[None, :2] - rem[:, None] * np.array([np.cos(x[2]), np.sin(x[2])])[None, :]
    fun = lambda x: (model(x) - xy).ravel()
    best = None
    for mu0 in (0.1, 0.3, 0.6):
        x0 = np.r_[xy[-1], np.arctan2(v_start[1], v_start[0]), max(float(np.linalg.norm(v_start)), 0.05), mu0 * G]
        r = least_squares(fun, x0, bounds=([-np.inf, -np.inf, -np.inf, 0, 1e-3], [np.inf, np.inf, np.inf, 5, 40]))
        if best is None or r.cost < best.cost:
            best = r
    n, dof = len(t), 2 * len(t) - 5
    try:
        cov = (2 * best.cost / dof) * np.linalg.inv(best.jac.T @ best.jac) if dof > 0 else np.full((5, 5), np.nan)
        se = float(np.sqrt(cov[4, 4])) if cov[4, 4] >= 0 else float('nan')
    except np.linalg.LinAlgError:
        se = float('nan')
    a, v = float(best.x[4]), float(best.x[3])
    return dict(decel_mu=round(a / G, 3), decel_mu_se=round(se / G, 3) if np.isfinite(se) else None, decel_samples=n,
                decel_rms_mm=round(float(np.sqrt(2 * best.cost / (2 * n))) * 1000, 2), decel_v0_m_s=round(v, 3), decel_stop_time_s=round(v / a, 3),
                decel_stopped_in_window=bool(v / a < t[-1]))


def build(variant, clips):
    """Observation rows of every hand throw for one series variant, the table frame per calibration, the per-throw classification (usable or
    why not) and the deceleration check. Window per throw: from the first plausible slide sample with local-fit velocities to rest_kept_s after the
    last slide sample; the start velocities come from the local fits (initial_*_velocity_table, read by video_sysid). A cylinder object (the
    can) is written upright (identity orientation, no spin): its registered orientation about the axis is not an observation the fit uses."""
    from scipy.spatial.transform import Rotation
    from series import board_plane, segments, velocity
    if F['vertical'] != 'board_plane':   # the SIMPLE table model has gravity along -z of the table frame (the board plane)
        raise SystemExit(f"friction.vertical {F['vertical']!r}: the throw fits support board_plane only (gravity perpendicular to the table)")
    obj = run_object(clips)
    dims, cylinder = np.array(obj['dimensions_m'], float), bool(sim_body(obj)[1])
    planes, data = {}, {}
    for C in clips:
        if C['run'] not in planes:
            planes[C['run']] = board_plane(path(CFG['paths']['data']) / C['run'])
        p, R, acc, t = observation_series(C, variant)
        est = np.isfinite(p).all(1) & np.isfinite(R).all((1, 2))   # a row without an estimate (no depth frame, so no pose) is never accepted
        data[C['rec']['clip']] = p, R, acc & est, t
    frames = {}
    for cal in sorted({(C['cal'] or '')[:8] for C in clips}):
        cs = [C for C in clips if (C['cal'] or '')[:8] == cal]
        pl = planes[cs[0]['run']]
        nrm = np.asarray(pl['normal'], float)
        vals = []
        for C in cs:
            p, R, acc, t = data[C['rec']['clip']]
            vals += [float(nrm @ p[k] - dims[int(np.abs(nrm @ R[k]).argmax())] / 2) for k in range(C['n']) if C['phase'][k] == 'rest' and acc[k]]
        d = float(np.median(vals))
        ex = np.array([1., 0, 0]) - nrm[0] * nrm
        ex /= np.linalg.norm(ex)
        frames[cal] = dict(basis=np.stack([ex, np.cross(nrm, ex), nrm], 1), origin=d * nrm, d=d, rest_samples=len(vals), table_minus_board_mm=round((d - float(pl['d'])) * 1000, 2))
    tm = F['tumble']
    rows, throws = [], []
    for idx, C in enumerate(clips):
        p, R, acc, t = data[C['rec']['clip']]
        B, o = frames[(C['cal'] or '')[:8]]['basis'], frames[(C['cal'] or '')[:8]]['origin']
        pt_, Rt = (p - o) @ B, np.einsum('ji,njk->nik', B, R)
        seg = segments(acc, C['phase'], C['gap']['left'])   # the rows are the left camera's captures (corr_right: its repeated captures are already unaccepted rows)
        _, V, _ = velocity(t, pt_, seg)
        Wt = rot_velocity(t, Rt, seg)
        ph = C['phase']
        sl = [k for k in range(C['n']) if ph[k] == 'slide' and acc[k]]
        rs_all = [k for k in range(C['n']) if ph[k] == 'rest' and acc[k]]
        zs = None
        if positions_mode() in ('surface', 'two_view') and rs_all:   # depth-free positions carry no height of their own (they sit on the throw's resting plane),
            face = int(np.abs(Rt[rs_all[0]][2, :]).argmax())            # so each throw rests at the real half thickness of its resting face in the table frame:
            zs = dims[face] / 2 - float(np.median(pt_[rs_all, 2]))      # the per-throw shift the shutter_depth / stop_prediction tests applied ('z shift')
            pt_ = pt_ + np.r_[0.0, 0.0, zs]
        e = dict(clip=C['rec']['clip'], index=idx, source=C['run'], group=group_of(C['run']), setting=C['rec']['setting'], date=C['rec']['date'],
                 calibration=(C['cal'] or '')[:8], slide_rows=int(sum(ph[k] == 'slide' for k in range(C['n']))), slide_plausible=len(sl), rest_plausible=len(rs_all))
        if zs is not None:
            e['z_shift_mm'] = round(zs * 1000, 2)
        L = F.get('landing') or {}   # week-8 option: slide rows with the centre well above the resting height are landing rows, kept out of the start state
        landing = []
        if L.get('enabled') and rs_all and sl:   # the height from the pose's own positions (surface / two_view positions sit on the resting plane by construction)
            pz = ((C.get('pose_positions', {}).get(variant, p) - o) @ B)[:, 2]
            landing = [k for k in sl if pz[k] > float(np.median(pz[rs_all])) + L.get('height_mm', 20) / 1000]
        start = next((k for k in sl if k not in landing and np.isfinite(V[k]).all() and np.isfinite(Wt[k]).all()), None)
        if L.get('enabled'):
            e['landing_rows'] = len(landing)
        reasons = []
        if len(sl) < F['min_slide_samples']:
            reasons.append(f'only {len(sl)} plausible slide samples (< {F["min_slide_samples"]})')
        if start is None:
            reasons.append('no slide sample with a local-fit velocity')
        if sl:
            tilt = np.array([np.degrees(np.arccos(min(1., np.abs(Rt[k][2, :]).max()))) for k in sl])
            face0, face1 = int(np.abs(Rt[sl[0]][2, :]).argmax()), int(np.abs(Rt[(rs_all or sl)[-1]][2, :]).argmax())
            zr = float((pt_[sl, 2].max() - pt_[sl, 2].min()) * 1000)
            e.update(slide_tilt_max_deg=round(float(tilt.max()), 1), slide_tilt_over_15deg=int((tilt > tm['tilt_deg']).sum()), face_first_slide=face0, face_rest=face1,
                     slide_z_range_mm=round(zr, 1))
            if face0 != face1:
                reasons.append(f'tumbled: lands on face {face0}, rests on face {face1}')
            if (tilt > tm['tilt_deg']).mean() >= tm['share']:
                reasons.append(f'rocks or tumbles: {int((tilt > tm["tilt_deg"]).sum())} of {len(sl)} slide samples tilted over {tm["tilt_deg"]:.0f} deg')
            if zr > tm['bounce_z_mm']:
                reasons.append(f'bounces: slide height range {zr:.0f} mm')
        if start is not None and np.linalg.norm(V[start][:2]) < F['min_start_speed_m_s']:
            reasons.append(f'slide start not observed: horizontal speed {np.linalg.norm(V[start][:2]):.2f} m/s at the first slide sample with a local-fit velocity '
                           f'(< {F["min_start_speed_m_s"]} m/s)')
        e['usable'], e['excluded_because'] = not reasons, reasons
        if start is not None:
            last_slide = max(sl)
            rest = [k for k in rs_all if t[k] <= t[last_slide] + F['rest_kept_s']]
            win = [k for k in range(start, C['n']) if ph[k] in ('slide', 'rest') and k <= (rest[-1] if rest else last_slide)]
            e.update(start_row=int(C['rows'][start]), start_index=int(start), window_rows=[int(C['rows'][win[0]]), int(C['rows'][win[-1]])],
                     window_accepted=int(sum(acc[k] for k in win)), slide_length_mm=round(float(np.linalg.norm(pt_[(rs_all or sl)[-1], :2] - pt_[start, :2]) * 1000), 1),
                     slide_duration_s=round(float((t[rs_all[0]] if rs_all else t[last_slide]) - t[start]), 3), v0_m_s=[round(float(x), 4) for x in V[start]],
                     w0_rad_s=[round(float(x), 3) for x in Wt[start]], speed0_m_s=round(float(np.linalg.norm(V[start][:2])), 3),
                     rest_position_table_m=[round(float(x), 5) for x in pt_[rs_all[0]]] if rs_all else None, rest_time_s=float(t[rs_all[0]] - t[start]) if rs_all else None,
                     start_lowest_vertex_mm=round(lowest_vertex(pt_[start], Rt[start], dims) * 1000, 1))
            ks = [k for k in win if acc[k]]
            if len(ks) >= 4:
                e.update(coulomb_fit(t[ks] - t[start], pt_[ks, :2], V[start][:2]))
            if F.get('border_check'):   # the projected object touching the image border inside the window, per camera
                e['border_rows'] = {cam: border_rows(C, cam, win, acc) for cam in VIEWS if f'FP-{cam[0].upper()}' in C['methods']}
            fb = C.get('position_fallback', {}).get(variant)
            if fb is not None and positions_mode() == 'two_view':
                e['two_view_fallback_rows'] = int(sum(bool(fb[k]) for k in win if acc[k]))
            dup = C.get('repeat_rows', {}).get(variant, np.zeros(C['n'], bool))   # corr_right: repeated captures are written as invalid rows
            if dup[win].any():
                e['repeated_rows'] = int(dup[win].sum())
            vrow = next((k for k in win if acc[k] and not dup[k]), start)   # the start velocities sit on the first valid row (the start row itself unless repeated)
            for k in win:
                if not (np.isfinite(pt_[k]).all() and np.isfinite(Rt[k]).all()):   # no estimate on this row: not written (the fit masks rejected rows anyway)
                    continue
                rows.append((idx, int(C['rows'][k]), float(t[k]), bool(acc[k] and not dup[k]), True, pt_[k],
                             np.array([0., 0., 0., 1.]) if cylinder else Rotation.from_matrix(Rt[k]).as_quat(),
                             V[start] if k == vrow else np.full(3, np.nan), (np.zeros(3) if cylinder else Wt[start]) if k == vrow else np.full(3, np.nan)))
        throws.append(e)
    return rows, throws, frames


def write_npz(p, rows, obj):
    """Observation file in the format of scripts/video_sysid.py (static table support) for the object obj (sim_body dimensions)."""
    col = lambda i: np.array([r[i] for r in rows])
    np.savez_compressed(p, box_dimensions_m=np.array(sim_body(obj)[0]), com_assumption=np.array('uniform_density_geometric_center'), throw_index=col(0), frame_ids=col(1),
                        capture_times_seconds=col(2), valid_pose=col(3), post_release_candidate=col(4), fit_eligible=np.ones(len(rows), bool),
                        positions_table_com=col(5), orientations_table=col(6), initial_linear_velocity_table=col(7), initial_angular_velocity_table=col(8),
                        support_kind=np.array('static_table'))


def fit_config(cfg_path, npz, out, throws, optimizer, size, budget, workers, support=None, min_rows=None, obj=None):
    """One video_sysid config: model settings from configs/pipeline.yaml friction.model, the body of the object obj (default: the butter box),
    paths relative to the config file. A cylinder is fitted on positions only (its orientation is written upright)."""
    import yaml
    m = F['model']
    relto = lambda q: os.path.relpath(q, cfg_path.parent)
    opt = dict(optimizer=optimizer, max_evaluations=int(budget), seed=0, **{optimizer: {('ensemble_size' if optimizer == 'eki' else 'population_size'): int(size),
                                                                                            'initial_std': m['prior_std']}})
    dims, shape = sim_body(obj or object_of())
    ow = m['observation_weights']
    if F.get('observation', 'position_and_rotation') == 'position_only' or shape:   # the rotations weigh nothing in the fit (the pose model's rotations are the noisier part)
        ow = dict(ow, rotation_rad=1e6)
    body = dict(dimensions_m=dims, mass_kg=F['mass_kg'], mass_status='user_weighed', mass_source=F['mass_source'], com='uniform_density_geometric_center')
    if shape:
        body.update(shape=shape, mass_kg=F.get('cylinder_mass_kg', 0.1), mass_status='assumed', mass_source='not weighed; a flat slide does not depend on it')
    cfg = dict(observations=relto(npz), output=relto(out), sysid_scripts=relto(path(CFG['paths']['sysid_scripts'])),
               throws={th['clip']: dict(index=int(th['index']), frames=[int(th['window_rows'][0]), int(th['window_rows'][1]) + 1]) for th in throws},
               min_rows_per_throw=min_rows or m['min_rows_per_throw'], box=body,
               gravity_m_s2=m['gravity_m_s2'], dt=m['dt'], contact_penetration_tolerance_m=m['contact_penetration_tolerance_m'], friction=m['friction'],
               initial_state=m['initial_state'], observation_weights=ow, optimizer=opt, parallel=dict(workers=int(workers), reserve_cpus=2),
               methods=m['methods'])
    if support:
        cfg['support'] = support
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def plan(clips, out):
    """Observation files of every variant, the fit plan (first pass on the first_pass settings minus the held-out throws, second pass per
    recording group) and one EKI and one CEM config per fit (same data, bounds, start spread and budget; the EKI ensemble and the CEM elites both
    exceed the parameter count 1 + 12 throws), plus the held-out configs read by the forecasts. Writes plan.json."""
    out = Path(out)
    from common import CLIP_FILES, depth_key
    obj = run_object(clips)
    meta = dict(object=obj, variants={}, inputs={C['rec']['clip']: dict(depth=CLIP_FILES[depth_key()], poses={m['cam']: rel(m['file']) for m in C['methods'].values()}) for C in clips})
    cams = cameras_mode()   # friction.cameras: the right camera's series as one more variant (corr_right), main for 'right'
    variants = ['corr_left'] + (['corr_right'] if cams in ('right', 'both') else [])
    main_v = 'corr_right' if cams == 'right' else 'corr_left'
    for variant in variants:
        rows, throws, frames = build(variant, clips)
        f = out / 'observations' / f'hand_throws_{variant}.npz'
        f.parent.mkdir(parents=True, exist_ok=True)
        write_npz(f, rows, obj)
        meta['variants'][variant] = dict(npz=rel(f), rows=len(rows), throws=throws, table_frames={c: dict(d_m=v['d'], table_minus_board_mm=v['table_minus_board_mm'],
                                         rest_samples=v['rest_samples'], basis=v['basis'].tolist(), origin=v['origin'].tolist()) for c, v in frames.items()})
    main = {th['clip']: th for th in meta['variants'][main_v]['throws']}
    p = dict(first_pass=dict(train=[], holdout=[], excluded=[]), second_pass={})
    for setting, groups in F['first_pass'].items():
        for g in groups:
            mine = [th for th in main.values() if th['setting'] == setting and th['source'].startswith(g)]
            p['first_pass']['holdout'] += [th['clip'] for th in mine if th['clip'] in F['holdouts']]
            p['first_pass']['train'] += [th['clip'] for th in sorted(mine, key=lambda th: (th['slide_plausible'], th['clip'])) if th['usable'] and th['clip'] not in F['holdouts']]
            p['first_pass']['excluded'] += [th['clip'] for th in mine if not th['usable']]
    for g in F['second_pass']:
        us = [th['clip'] for th in main.values() if th['source'].startswith(g) and th['usable'] and th['clip'] not in p['first_pass']['train'] + p['first_pass']['holdout']]
        if us:
            p['second_pass'][g] = us
    meta['plan'], meta['configs'] = p, {}
    FOV = fits_of_variant()
    for opt in ('eki', 'cem'):
        jobs = [('first_pass', main_v, p['first_pass']['train'])] + [('second_' + g.replace('/', '_'), main_v, cl) for g, cl in p['second_pass'].items()]
        jobs += [(FOV[v], v, p['first_pass']['train']) for v in variants if v != main_v]
        if cams == 'both':   # the second passes for the right camera as well, as <name>_right
            jobs += [('second_' + g.replace('/', '_') + '_right', 'corr_right', cl) for g, cl in p['second_pass'].items()]
        for name, variant, names in jobs:
            ths = [th for th in meta['variants'][variant]['throws'] if th['clip'] in names and 'window_rows' in th]   # a variant without a window for a train throw (no slide start in its series) leaves it out
            if not ths:   # a first pass without throws in the analysed sets (first_pass names other recordings): no fit to plan
                continue
            dim = 1 + 12 * len(ths)
            ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
            pop = int(32 * np.ceil(4 * (dim + 1) / 32))
            budget = int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))
            size = ens if opt == 'eki' else pop
            c = out / 'configs' / f'{name}_{opt}.yaml'
            fit_config(c, out / 'observations' / f'hand_throws_{variant}.npz', out / 'fits' / name / opt, ths, opt, size, budget, F['workers'], obj=obj)
            meta['configs'][f'{name}_{opt}'] = dict(config=rel(c), throws=len(ths), parameters=dim, population=size, budget=budget, variant=variant)
    for variant in variants:
        ths = [th for th in meta['variants'][variant]['throws'] if th['clip'] in F['holdouts'] and 'window_rows' in th]
        fit_config(out / 'configs' / f'holdout_{variant}.yaml', out / 'observations' / f'hand_throws_{variant}.npz', out / 'fits' / 'holdout' / variant, ths, 'eki', 64, 64,
                   F['workers'], obj=obj)
    meta['options'] = options()
    write_json(out / 'plan.json', meta)
    return meta


# --------------------------------------------------------------------------------------------------------------------- SIMPLE container
def in_simple(cmd, timeout):
    """Run a shell command in the SIMPLE container from Perception/, killed with its whole process group (residual workers included) after timeout
    seconds. Starts the container if needed and stops it again if it started it."""
    from common import CFG as C_
    name, ws = C_['containers']['simple'], C_['containers']['workspace']
    running = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name], capture_output=True, text=True).stdout.strip() == 'true'
    if not running:
        subprocess.run(['docker', 'start', name], check=True, capture_output=True)
    env = []
    if os.environ.get('PERCEPTION_CONFIG'):   # the container-side steps (forecast) read the same config as the host; a path under Perception/ is translated to the mount
        c = Path(os.environ['PERCEPTION_CONFIG']).resolve()
        env = ['-e', f'PERCEPTION_CONFIG={ws}/{c.relative_to(ROOT)}' if c.is_relative_to(ROOT) else f'PERCEPTION_CONFIG={c}']
    try:
        return subprocess.run(['docker', 'exec', *env, name, 'timeout', '-s', 'KILL', str(int(timeout)), 'bash', '-c', f'cd {ws} && {cmd}']).returncode
    except KeyboardInterrupt:
        subprocess.run(['docker', 'exec', name, 'bash', '-c', f"for p in $(pgrep -f '{cmd[:60]}'); do kill -KILL -- -$(ps -o pgid= -p $p | tr -d ' '); done"],
                       capture_output=True)
        raise
    finally:
        if not running:
            subprocess.run(['docker', 'stop', name], capture_output=True)


def fit_names(out):
    """The fits of a friction folder: the configs plan.json lists (throws) and the tray configs the current staged.json staged (with their
    sha1); stale configs left in configs/ by an earlier plan or staging are never fitted."""
    out = Path(out)
    plan_ = json.loads((out / 'plan.json').read_text()) if (out / 'plan.json').exists() else {}
    staged = json.loads((out / 'tray_fit' / 'staged.json').read_text()) if (out / 'tray_fit' / 'staged.json').exists() else []
    return list(plan_.get('configs', {})) + [r['configs'][o] for r in staged if r.get('status') == 'staged' and 'sha1' in r for o in ('eki', 'cem')]


def run_fits(out, names):
    """Fit every named config (configs/<name>.yaml) with video_sysid.py fit, one after the other; after each, fitted_on.json in its output
    folder records the sha1 of the config and its observation file at fit time (reports pair a tray fit with its slide by it). A name that is
    not one of fit_names (a config no current plan or staging produced) is refused."""
    import yaml
    allowed = set(fit_names(out))
    for n in names:
        if n not in allowed:
            print('SKIP', n, '(not a config of the current plan.json or tray staging: stale)', flush=True)
            continue
        c = Path(out) / 'configs' / (n + '.yaml')
        cfg = yaml.safe_load(c.read_text())
        obs, dest = c.parent / cfg['observations'], c.parent / cfg['output']
        sha = sha1_of(obs, c)
        rc = in_simple(f'python scripts/video_sysid.py fit {rel(c)}', F['fit_timeout_s'])
        if rc == 0:
            write_json(dest / 'fitted_on.json', dict(sha1=sha, config=rel(c), observations=rel(obs)))
        print('FIT', n, 'exit', rc, flush=True)


def fit_checks(out):
    """Friction checks of every fit in DIR/fits and of every staged tray fit fitted on its staged files (thresholds: checks in the config; a
    WARNING when there was no fit to check): each throw's fit error (position and rotation RMS); EKI
    against CEM on the same throws, both the friction and the final cost (both report the best candidate of the same whitened cost, so the
    clearly higher cost is a search that did not get as far, and its result is the one to distrust); and each fit's friction against the plain
    deceleration estimate of its throws (median decel_mu of plan.json: constant deceleration fitted to the measured positions, no simulator;
    a tray fit against the model-free mu_k of its slide in trays.json)."""
    from common import check
    K, out = CFG['checks'], Path(out)
    plan = json.loads((out / 'plan.json').read_text()) if (out / 'plan.json').exists() else {}
    fits, where = {}, {}
    for f in sorted((out / 'fits').glob('*/*/summary.json')):
        fits.setdefault(f.parent.parent.name, {})[f.parent.name] = json.loads(f.read_text())
        where[f.parent.parent.name] = f.parent.parent
    staged = json.loads((out / 'tray_fit' / 'staged.json').read_text()) if (out / 'tray_fit' / 'staged.json').exists() else []
    trays = json.loads((out / 'trays.json').read_text()) if (out / 'trays.json').exists() else {}
    free, plain = {(o['clip'], j): fs.get('mu_k') for o in trays.get('clips', []) for j, fs in enumerate(o.get('free_slides', []))}, {}
    for r in staged:   # the tray fits of the current staging, each only if fitted on the staged files
        for opt in ('eki', 'cem'):
            s = tray_fit_summary(out, r, opt) if r.get('status') == 'staged' and 'sha1' in r else None
            if s:
                fits.setdefault(r['name'], {})[opt] = s
                where[r['name']], plain[r['name']] = out / 'tray_fit' / r['name'], free.get((r['clip'], r['slide']))
    res = [] if fits else [check('fits checked', False, f'no fit summary in {rel(out / "fits")} or for the staged tray fits', 'at least one fit', rel(out), None, 'fits')]
    for name, by in fits.items():
        for opt, s in sorted(by.items()):
            rms = {t['name']: (t['rms_position_m'] * 1000, t['rms_rotation_deg']) for t in s['throws']}
            bad = sorted((v for v in rms.items() if v[1][0] > K['fit_rms_position_mm'] or v[1][1] > K['fit_rms_rotation_deg']), key=lambda v: -v[1][0])
            show = bad[:3] if len(rms) > 1 else list(rms.items())
            res.append(check('fit error per throw (RMS)', not bad, (f'{len(bad)} of {len(rms)} throws above it' + (': ' if bad else '') if len(rms) > 1 else '')
                             + ', '.join(f'{c} {mm:.1f} mm {deg:.1f} deg' for c, (mm, deg) in show) + (', ...' if len(bad) > 3 else ''),
                             f"at most {K['fit_rms_position_mm']:g} mm and {K['fit_rms_rotation_deg']:g} deg per throw",
                             rel(where[name] / opt) + '/<throw>_fit.png', f'{name}/{opt}', 'fits', x={c: [round(a, 2), round(b, 2)] for c, (a, b) in rms.items()}))
        if 'eki' in by and 'cem' in by:
            e, c = by['eki'], by['cem']
            dmu, (hi, lo) = abs(e['friction'] - c['friction']), (('cem', 'eki') if c['cost'] > e['cost'] else ('eki', 'cem'))
            ratio = by[hi]['cost'] / by[lo]['cost']
            res.append(check('EKI and CEM friction agree', dmu <= K['eki_cem_friction_difference'], f"EKI {e['friction']:.3f}, CEM {c['friction']:.3f} (difference {dmu:.3f})",
                             f"at most {K['eki_cem_friction_difference']:g} apart", rel(where[name]), name, 'fits', x=round(dmu, 4)))
            ok = ratio <= K['eki_cem_cost_ratio']
            res.append(check('EKI and CEM final cost', ok, f"EKI {e['cost']:.1f}, CEM {c['cost']:.1f}: {hi.upper()} {ratio:.1f}x higher"
                             + ('' if ok else f"; the {hi.upper()} search did not get as close as {lo.upper()}: trust {lo.upper()} ({by[lo]['friction']:.3f}), "
                                              f"distrust {hi.upper()} ({by[hi]['friction']:.3f})"),
                             f"within {K['eki_cem_cost_ratio']:g}x of each other; both report the best candidate of the same cost", rel(where[name]), name, 'fits',
                             x=round(ratio, 3)))
        for opt, s in sorted(by.items()):
            if name in plain:   # a tray fit: the model-free mu_k of the same slide
                md = plain[name]
                res.append(check('fitted friction against the plain deceleration estimate', md is None or abs(s['friction'] - md) <= K['fit_vs_deceleration'],
                                 f"fit {s['friction']:.3f}, model-free mu_k of the slide {md:.3f}" if md is not None else 'not checked (no model-free mu_k)',
                                 f"at most {K['fit_vs_deceleration']:g} apart", f"{rel(out / 'trays.json')} (mu_k per free slide) and {rel(where[name] / opt)}",
                                 f'{name}/{opt}', 'fits', x=None if md is None else round(s['friction'] - md, 4)))
                continue
            th = {t['clip']: t for t in plan['variants'][plan['configs'][f'{name}_{opt}']['variant']]['throws']} if f'{name}_{opt}' in plan.get('configs', {}) else {}
            dec = [th[t['name']]['decel_mu'] for t in s['throws'] if th.get(t['name'], {}).get('decel_mu') is not None]
            md = float(np.median(dec)) if dec else None
            res.append(check('fitted friction against the plain deceleration estimate', md is None or abs(s['friction'] - md) <= K['fit_vs_deceleration'],
                             (f"fit {s['friction']:.3f}, deceleration estimate {md:.3f} (" + (f'median of {len(dec)} throws)' if len(dec) > 1 else 'one throw)'))
                             if dec else 'not checked (no deceleration estimate in plan.json)',
                             f"at most {K['fit_vs_deceleration']:g} apart", f"{rel(out / 'plan.json')} (decel_mu per throw) and {rel(where[name] / opt)}",
                             f'{name}/{opt}', 'fits', x=None if md is None else round(s['friction'] - md, 4)))
    return res + option_checks(out, plan, fits, where)


def option_checks(out, plan, fits, where):
    """Check lines of the options in force (plan.json `options`): the two cameras' frictions (cameras: both), rows on the image border and
    landing rows (plan options), two_view rows that fell back to the surface position, the largest row-time shift applied, and from the
    predictions the leave-one-out stop error and the mid-slide stop error."""
    from common import check
    K, res = CFG['checks'], []
    opts = plan.get('options') or plan.get('week8_options') or {}
    look = rel(out / 'plan.json')
    if opts.get('cameras') == 'both':
        for name, by in sorted(fits.items()):
            r = fits.get(name + '_right', {})
            for opt_ in ('eki', 'cem'):
                if opt_ in by and opt_ in r:
                    d = by[opt_]['friction'] - r[opt_]['friction']
                    res.append(check('left and right camera frictions agree', abs(d) <= K['cameras_friction_difference'],
                                     f"left {by[opt_]['friction']:.3f}, right {r[opt_]['friction']:.3f} (left minus right {d:+.3f})", f"within {K['cameras_friction_difference']:g} of each other",
                                     rel(where[name]), f'{name}/{opt_}', 'fits', x=round(d, 4)))
    pl = plan.get('plan', {})
    fitted = set(pl.get('first_pass', {}).get('train', [])) | {c for cl in pl.get('second_pass', {}).values() for c in cl}   # the throws the fits use
    ths = [th for v in plan.get('variants', {}).values() for th in v['throws'] if th.get('usable') and th['clip'] in fitted]
    if opts.get('border_check'):
        bad = [(th['clip'], th['border_rows']) for th in ths if any((n or 0) > K['border_rows'] for n in (th.get('border_rows') or {}).values())]
        res.append(check('box inside the image on the fit window', not bad, f"{len(bad)} usable throw-variants with border rows" + (': ' + ', '.join(f'{c} {b}' for c, b in bad[:3]) if bad else ''),
                         f"at most {K['border_rows']} rows touching the border per camera", look, None, 'throws', x=len(bad)))
    if opts.get('landing'):
        n = [(th['clip'], th['landing_rows']) for th in ths if th.get('landing_rows')]
        res.append(check('landing rows kept out of the start state', all(b <= K['landing_rows'] for _, b in n), f"{len(n)} usable throw-variants with landing rows" + (': ' + ', '.join(f'{c} {b}' for c, b in n[:3]) if n else ''),
                         f"at most {K['landing_rows']} per throw (more means the slide label starts in the flight)", look, None, 'throws', x=len(n)))
    if opts.get('positions') == 'two_view':
        sh = [th['two_view_fallback_rows'] / max(1, th['window_accepted']) for th in ths if 'two_view_fallback_rows' in th]
        res.append(check('two-view rows with both cameras', not sh or max(sh) <= K['two_view_fallback_share'], f"largest share of window rows that fell back to the surface position {max(sh):.2f}" if sh else 'no throws',
                         f"at most {K['two_view_fallback_share']:g}", look, None, 'throws', x=max(sh) if sh else None))
    if opts.get('row_time_ms_per_row'):
        shift = abs(opts['row_time_ms_per_row']) * max(abs(479 - opts['row_time_reference_row']), opts['row_time_reference_row'])
        res.append(check('row-time correction applied', shift <= K['row_time_shift_ms'], f"{opts['row_time_ms_per_row']} ms per row about row {opts['row_time_reference_row']}: up to {shift:.1f} ms of shift",
                         f"a measured value (prep_lab/row_time.py), shifts under {K['row_time_shift_ms']:g} ms", look, None, 'stage', x=shift))
    pj = out / 'fits' / 'predictions.json'
    if pj.exists():
        for variant, r in json.loads(pj.read_text()).items():
            if not isinstance(r, dict):
                continue
            s = (r.get('stop_prediction') or r.get('heldout_loo') or {}).get('summary')
            if s:
                res.append(check('stop prediction (leave one throw out)', s['mean_abs_pct'] <= K['heldout_travel_pct'],
                                 f"{s['n']} throws: median {s['median_pct']:+.1f} %, mean |error| {s['mean_abs_pct']:.1f} % of the slide distance ({s.get('start_frames', 3)} start frames)",
                                 f"mean |error| at most {K['heldout_travel_pct']:g} %", rel(pj), variant, 'variants', x=s['mean_abs_pct']))
            s = (r.get('mid_slide') or {}).get('summary')
            if s:
                res.append(check('mid-slide test (start half way, frames up to the split only)', s['mean_abs_pct'] <= K['mid_slide_pct'],
                                 f"{s['n']} throws: median {s['median_pct']:+.1f} %, mean |error| {s['mean_abs_pct']:.1f} % of the remaining distance, path rms median {s['path_rms_median_mm']:.1f} mm",
                                 f"mean |error| at most {K['mid_slide_pct']:g} %", rel(pj), variant, 'variants', x=s['mean_abs_pct']))
    return res


# --------------------------------------------------------------------------------------------------------------------- predictions (container side)
ARRAYS = ('times_obs', 'p_obs', 'q_obs', 'err_m', 'err_xy_m', 'rot_err_deg', 't_sim', 'p_sim', 'q_sim', 'v_sim', 'w_sim', 'p_sim_at_obs', 'q_sim_at_obs')


def start_frames():
    """forecast.start_frames: the first n accepted slide frames the start speed is fitted over (5: on the white sheet three frames gave a stop
    error of 4.4-4.7 %, five 2.2-2.3 %; results/tests/sheet_prediction, sheet_lag_232)."""
    return int((F.get('forecast') or {}).get('start_frames', 5))


def stop_of(t, xy, final):
    d = np.linalg.norm(xy - final, axis=1)
    out = np.flatnonzero(d >= R_STOP_M)
    return float(t[min(0 if not len(out) else out[-1] + 1, len(t) - 1)])


def slide_line(th):
    """The slide line of a throw: the rest position (median of the window's rest rows, i.e. from rest_time_s on; the last five rows when the
    throw carries no rest time), the unit vector u from the first frame to it in the table plane, and the number of frames before the rest."""
    t, P = th['times'], th['positions']
    rest = (t - t[0] >= th['rest_time_s'] - 1e-6) if th.get('rest_time_s') is not None else np.arange(len(t)) >= len(t) - 5
    if rest.sum() < 2:
        rest = np.arange(len(t)) >= len(t) - 2
    rest_pos = np.median(P[rest, :2], 0)
    u = rest_pos - P[0, :2]
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0.0])
    return rest_pos, u, int((~rest).sum())


def simulate(V, cfg, mu, state, th, extra_s=1.0, start=0):
    """Rollout from `state` at the throw's frame `start` past the observed window (to see the simulated stop), sampled at the capture times from
    that frame on; table frame; errors in mm, deg, s. The stop is scored along the slide line (slide_line): stop_along_mm = where the simulated
    box stopped minus the observed rest, along the slide (+ = too far), travel_error_pct = the same in % of the observed distance from the
    start frame to the rest. The dense series (every 5 ms) also carry the orientation and the velocities, for the per-throw plots."""
    t_obs = th['times'][start:] - th['times'][start]
    obs, Q = th['positions'][start:], th['quaternions'][start:]
    times, qs, vs = V.rollout(cfg, mu, state, t_obs[-1] + extra_s, velocities=True)
    p, R = V.sample(times, qs, t_obs)
    dr = (R.inv() * V.Rotation.from_quat(Q)).as_rotvec()
    rest, u, _ = slide_line(th)
    w = np.array([-u[1], u[0]])
    d_obs, d_sim = float((rest - obs[0, :2]) @ u), float((qs[-1, :2] - obs[0, :2]) @ u)
    t_o, t_s = stop_of(t_obs, obs[:, :2], rest), stop_of(times, qs[:, :2], qs[-1, :2])
    err = np.linalg.norm(p - obs, axis=1)
    rot = np.degrees(np.linalg.norm(dr, axis=1))
    return dict(times_obs=t_obs, err_m=err, err_xy_m=np.linalg.norm(p[:, :2] - obs[:, :2], axis=1), rot_err_deg=rot, t_sim=times[::5], p_sim=qs[::5, :3], q_sim=qs[::5, 3:7],
                v_sim=vs[::5, :3], w_sim=vs[::5, 3:], p_obs=obs, q_obs=Q, p_sim_at_obs=p, q_sim_at_obs=R.as_quat(),
                metrics=dict(rms_position_mm=round(float(np.sqrt(np.mean(err ** 2))) * 1000, 2), max_position_mm=round(float(err.max()) * 1000, 2),
                             rms_rotation_deg=round(float(np.sqrt(np.mean(rot ** 2))), 2), stop_position_error_mm=round(float(np.linalg.norm(qs[-1, :2] - rest)) * 1000, 2),
                             stop_along_mm=round((d_sim - d_obs) * 1000, 2), stop_across_mm=round(float((qs[-1, :2] - rest) @ w) * 1000, 2),
                             stop_time_obs_s=round(t_o, 3), stop_time_sim_s=round(t_s, 3), stop_time_error_s=round(t_s - t_o, 3),
                             travel_obs_mm=round(d_obs * 1000, 1), travel_sim_mm=round(d_sim * 1000, 1),
                             travel_error_pct=round((d_sim - d_obs) / d_obs * 100, 2) if d_obs > 0.02 else None,
                             sim_still_moving_at_end=bool(np.linalg.norm(qs[-1, :2] - qs[-50, :2]) > 1e-4)))


def lifted(V, cfg, g):
    """A start state lifted out of the table when a corner of the object lies below it (the simulator rejects a penetrating start)."""
    lv = V.lowest_vertex_z(g['position'], g['quaternion'], cfg['box']['dimensions_m'], cfg['box'].get('shape'))
    return dict(g, position=g['position'] + np.r_[0, 0, max(0., -lv)]), max(0., -lv), g


def measured_start(V, cfg, th):
    """Start state of a throw as measured (first plausible slide sample, local-fit velocities), lifted out of the table."""
    return lifted(V, cfg, V.initial_guess(th))


def cd_start(V, cfg, th, mu, n=None):
    """The stop prediction's start state at the first accepted slide frame, from the first n frames (forecast.start_frames) with the braking of
    friction mu taken into account: along the slide line s = v0 t - mu g t^2 / 2 with v0 the one free parameter (least squares through the
    first frame); across it a line through the n frames; the angular velocity from the first and the n-th orientation; position and
    orientation of the first frame, lifted out of the table. Never a finite difference or a line fit along the slide (both read a decelerating
    box 12-39 % slow: results/tests/stop_prediction)."""
    n = n or start_frames()
    t = th['times'][:n] - th['times'][0]
    P, Q = th['positions'][:n], th['quaternions'][:n]
    rest, u, _ = slide_line(th)
    w = np.array([-u[1], u[0]])
    s, c = (P[:, :2] - P[0, :2]) @ u, (P[:, :2] - P[0, :2]) @ w
    a = mu * cfg['gravity_m_s2']
    v_along = float(np.sum(t * (s + 0.5 * a * t ** 2)) / np.sum(t ** 2)) if len(t) > 1 else 0.0
    v_across = float(np.polyfit(t, c, 1)[0]) if len(t) > 1 else 0.0
    k = len(t) - 1
    wv = (V.Rotation.from_quat(Q[k]) * V.Rotation.from_quat(Q[0]).inv()).as_rotvec() / t[k] if k > 0 and t[k] > 0 else np.zeros(3)
    return lifted(V, cfg, dict(position=P[0].copy(), quaternion=Q[0].copy(), linear_velocity=np.r_[v_along * u + v_across * w, 0.0], angular_velocity=wv))


def mid_start(V, cfg, th, mu):
    """The mid-slide test's start: the frame m nearest to half the slide distance (at least the third frame, m = 2), its own position and
    orientation; the speed along the slide from a least-squares fit of s(t) = s0 + v0 t - mu g t^2 / 2 to frames 0..m only, taken at frame
    m; across the slide the slope of a line through frames 0..m; the angular velocity from frames max(0, m - 2) and m. Nothing after frame m
    is used. Returns (state, lift, m, info), or None when no frame is left after the split."""
    rest, u, n_mov = slide_line(th)
    t = th['times'] - th['times'][0]
    P, Q = th['positions'], th['quaternions']
    w = np.array([-u[1], u[0]])
    s, c = (P[:, :2] - P[0, :2]) @ u, (P[:, :2] - P[0, :2]) @ w
    total = float((rest - P[0, :2]) @ u)
    m = max(2, int(np.argmin(np.abs(s[:max(n_mov, 1)] - 0.5 * total))))
    if m >= len(t) - 1:
        return None
    tt, a = t[:m + 1], mu * cfg['gravity_m_s2']
    A = np.c_[np.ones(m + 1), tt]
    s0, v0 = np.linalg.lstsq(A, s[:m + 1] + 0.5 * a * tt ** 2, rcond=None)[0]
    resid = A @ [s0, v0] - 0.5 * a * tt ** 2 - s[:m + 1]
    v_along, v_across = float(v0 - a * t[m]), float(np.polyfit(tt, c[:m + 1], 1)[0])
    k = max(0, m - 2)
    wv = (V.Rotation.from_quat(Q[m]) * V.Rotation.from_quat(Q[k]).inv()).as_rotvec() / (t[m] - t[k]) if t[m] > t[k] else np.zeros(3)
    st, lift, g = lifted(V, cfg, dict(position=P[m].copy(), quaternion=Q[m].copy(), linear_velocity=np.r_[v_along * u + v_across * w, 0.0], angular_velocity=wv))
    info = dict(split_frame=m, frames_used=m + 1, moving_frames=n_mov, frames_after=len(t) - 1 - m, t_split_s=round(float(t[m]), 4), split_distance_mm=round(float(s[m]) * 1000, 1),
                slide_distance_mm=round(total * 1000, 1), speed_m_s=round(float(np.hypot(v_along, v_across)), 4), fit_residual_rms_mm=round(float(np.sqrt(np.mean(resid ** 2))) * 1000, 2))
    return st, lift, m, info


def one_parameter_fit(V, cfg, th):
    """Friction of one throw alone: the bounded scalar search of the in-plane position error over the window from the measured start (a coarse
    grid first, so that a local minimum does not catch the search), used by the leave-one-throw-out predictions."""
    from scipy.optimize import minimize_scalar
    st, _, _ = measured_start(V, cfg, th)
    lo, hi = cfg['friction']['bounds']
    obs = th['positions'][:, :2]

    def cost(mu):
        times, qs = V.rollout(cfg, mu, st, th['times'][-1] + 0.2)
        p, _ = V.sample(times, qs, th['times'])
        return float(np.mean(np.sum((p[:, :2] - obs) ** 2, 1)))
    grid = np.linspace(lo, hi, 20)
    m0 = grid[int(np.argmin([cost(m) for m in grid]))]
    r = minimize_scalar(cost, bounds=(max(lo, m0 - 0.06), min(hi, m0 + 0.06)), method='bounded', options=dict(xatol=1e-3))
    return float(r.x)


def pct_summary(e, **extra):
    e = np.array([x for x in e if x is not None and np.isfinite(x)])
    return dict(n=int(len(e)), median_pct=round(float(np.median(e)), 2), mean_abs_pct=round(float(np.mean(np.abs(e))), 2), p5_pct=round(float(np.percentile(e, 5)), 2),
                p95_pct=round(float(np.percentile(e, 95)), 2), **extra) if len(e) else None


def predictions(V, out, fitname, plan):
    """Stop prediction and mid-slide test of the training throws of one fit (one camera), each throw with the median friction of the OTHER
    throws' one-parameter fits (leave one out), so that no throw predicts itself. Stop prediction: start at the first slide frame (cd_start),
    one simulation to the stop, error = stop_along_mm in % of the slide distance. Mid-slide test: start at the frame nearest to half the slide
    distance with the frames up to it only (mid_start), one simulation to the stop, scored on the frames after the split (path rms) and at the
    stop (% of the remaining distance). Throws without a plausible rest row in their window are not evaluated (their slide distance is unknown)
    and do not enter the medians. Returns the records and the arrays for the per-throw plots."""
    c2 = V.load_config(str(out / 'configs' / f'{fitname}_eki.yaml'))
    pth = {t['clip']: t for t in plan['variants'][plan['configs'][f'{fitname}_eki']['variant']]['throws']}
    ths, skipped = [], {}
    for th in V.load_throws(c2):
        e = pth.get(th['name'], {})
        if not e.get('rest_plausible') or e.get('rest_time_s') is None:
            skipped[th['name']] = 'no plausible rest row in the window: the slide distance is unknown'
            continue
        th['rest_time_s'] = float(e['rest_time_s'])
        ths.append(th)
    mus = {th['name']: one_parameter_fit(V, c2, th) for th in ths}
    stop, mid, arrays, n = {}, {}, {}, start_frames()
    for th in ths:
        others = [m for k, m in mus.items() if k != th['name']]
        if len(others) < 2:
            skipped[th['name']] = 'fewer than 2 other throws to take the friction from'
            continue
        mu = float(np.median(others))
        st, lift, _ = cd_start(V, c2, th, mu, n)
        s = simulate(V, c2, mu, st, th)
        stop[th['name']] = dict(mu_own=round(mus[th['name']], 4), mu_others=round(mu, 4), start_frames=n, start_lift_mm=round(lift * 1000, 2), **s['metrics'])
        arrays.update({f"stop/{th['name']}/{k}": s[k] for k in ARRAYS})
        ms = mid_start(V, c2, th, mu)
        if ms is None:
            mid[th['name']] = dict(status='not evaluated: no frame after the split')
            continue
        st, lift, m, info = ms
        s = simulate(V, c2, mu, st, th, start=m)
        mid[th['name']] = dict(mu_others=round(mu, 4), **info, start_lift_mm=round(lift * 1000, 2), **s['metrics'])
        arrays.update({f"mid/{th['name']}/{k}": s[k] for k in ARRAYS})
        arrays[f"mid/{th['name']}/split_frame"] = np.array(m)
    ms_ = [v for v in mid.values() if 'travel_error_pct' in v]
    return dict(stop_prediction=dict(rule='start at the first slide frame; speed from the first start_frames frames with the other throws\' friction (constant deceleration); '
                                          'one simulation to the stop; error = stop along the slide in % of the slide distance (+ = too far)',
                                     summary=pct_summary([v['travel_error_pct'] for v in stop.values()], start_frames=n), throws=stop),
                mid_slide=dict(rule='split at the frame nearest to half the slide distance (at least the third frame); position and orientation of that frame, speed from '
                                    'frames 0..split with the other throws\' friction; one simulation to the stop; error = stop along the slide in % of the remaining '
                                    'distance, path rms over the frames after the split',
                               summary=dict(pct_summary([v['travel_error_pct'] for v in ms_]) or dict(n=0), path_rms_median_mm=round(float(np.median([v['rms_position_mm'] for v in ms_])), 2) if ms_ else None),
                               throws=mid),
                one_parameter_fits={k: round(v, 4) for k, v in mus.items()}, not_evaluated=skipped), arrays


def predict(out):
    """Inside the SIMPLE container: per variant (camera) of the first-pass fit, (1) the stop prediction and the mid-slide test of its training
    throws (predictions); (2) the held-out throws of friction.holdouts, if any, forecast from the cd_start state with each fitted friction, no
    retuning, and the training throws re-simulated from their FITTED states past the window (diagnostic). Writes fits/predictions.json and
    fits/predictions_<variant>.npz (the series behind reports.prediction_series)."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import video_sysid as V
    out, res = Path(out), {}
    plan = json.loads((out / 'plan.json').read_text())
    first = {v: k for k, v in fits_of_variant().items()}   # the first-pass fit of each variant carries the configured held-out throws
    for name, c in plan.get('configs', {}).items():
        if not name.endswith('_eki'):
            continue
        fitname, variant = name[:-4], c['variant']
        fits = {o: out / 'fits' / fitname / o / 'summary.json' for o in ('eki', 'cem')}
        key = f'{fitname}|{variant}'
        if not fits['eki'].exists():
            res[key] = dict(status='not evaluated (no EKI fit)')
            continue
        r_, arrays = predictions(V, out, fitname, plan)
        print(f"PREDICTIONS {key}: stop {r_['stop_prediction']['summary']}, mid-slide {r_['mid_slide']['summary']}, not evaluated {list(r_['not_evaluated'])}", flush=True)
        hc = out / 'configs' / f'holdout_{variant}.yaml'
        if first.get(fitname) == variant and hc.exists() and V.load_config(str(hc)).get('throws') and all(f.exists() for f in fits.values()):
            cfg = V.load_config(str(hc))
            hth = {t['clip']: t for t in plan['variants'][variant]['throws']}
            mus = {o: json.loads(f.read_text())['friction'] for o, f in fits.items()}
            r_.update(frictions=mus, holdout={}, train={}, train_from_measured_start={})
            for th in V.load_throws(cfg):
                th['rest_time_s'] = hth.get(th['name'], {}).get('rest_time_s')
                st, lift, _ = cd_start(V, cfg, th, mus['eki'])
                r_['holdout'][th['name']] = dict(start_lift_mm=round(lift * 1000, 2), rows=int(th['rows']), duration_s=round(float(th['times'][-1]), 3))
                for o, mu in mus.items():
                    s = simulate(V, cfg, mu, st, th)
                    r_['holdout'][th['name']][o] = s['metrics']
                    arrays.update({f'holdout/{th["name"]}/{o}/{k}': s[k] for k in ARRAYS})
            for o in ('eki', 'cem'):
                c2 = V.load_config(str(out / 'configs' / f'{fitname}_{o}.yaml'))
                summ = json.loads(fits[o].read_text())
                states = {t['name']: t['initial_state'] for t in summ['throws']}
                for th in V.load_throws(c2):
                    th['rest_time_s'] = hth.get(th['name'], {}).get('rest_time_s')
                    st, _, g = measured_start(V, c2, th)
                    s = simulate(V, c2, summ['friction'], st, th)
                    s0 = states[th['name']]
                    s['metrics'].update(start_speed_measured=round(float(np.linalg.norm(g['linear_velocity'][:2])), 3),
                                        start_speed_fitted=round(float(np.linalg.norm(np.array(s0['linear_velocity_m_s'])[:2])), 3),
                                        start_velocity_change_m_s=round(float(np.linalg.norm(np.array(s0['linear_velocity_m_s']) - g['linear_velocity'])), 3),
                                        start_position_change_mm=round(float(np.linalg.norm(np.array(s0['position_m']) - g['position'])) * 1000, 1))
                    r_['train_from_measured_start'].setdefault(th['name'], {})[o] = s['metrics']
                    fitted = dict(position=np.array(s0['position_m']), quaternion=np.array(s0['quaternion_xyzw']), linear_velocity=np.array(s0['linear_velocity_m_s']),
                                  angular_velocity=np.array(s0['angular_velocity_rad_s']))
                    s = simulate(V, c2, summ['friction'], fitted, th)
                    r_['train'].setdefault(th['name'], {})[o] = s['metrics']
                    arrays[f'train/{th["name"]}/{o}/t_sim'], arrays[f'train/{th["name"]}/{o}/p_sim'] = s['t_sim'], s['p_sim']
        else:
            r_['holdout_status'] = 'no held-out throws configured for this fit (friction.holdouts) or no CEM fit: the stop prediction above is the held-out test (leave one out)'
        np.savez_compressed(out / 'fits' / f'predictions_{fitname}_{variant}.npz', **arrays)
        res[key] = r_
    write_json(out / 'fits' / 'predictions.json', res)


# --------------------------------------------------------------------------------------------------------------------- the box on the tray
TRAY = F['tray']


def vertical(source):
    """Up in the base frame for one recording (friction.vertical): the board-plane normal of its calibration (board_plane) or base z
    (base_z); and the angle between the two, the ambiguity carried by the tray friction uncertainties until a level measurement exists."""
    from series import board_plane
    if F['vertical'] not in ('board_plane', 'base_z'):
        raise SystemExit(f"friction.vertical must be board_plane or base_z, not {F['vertical']!r}")
    nb = np.asarray(board_plane(path(CFG['paths']['data']) / source)['normal'], float)
    return (nb if F['vertical'] == 'board_plane' else np.array([0., 0., 1.])), float(np.degrees(np.arccos(np.clip(nb[2], -1, 1))))


def ee_at(source, t):
    """base_from_ee of the recorded robot state (obs/ee_matrix, libfranka O_T_EE from the measured joint positions) at the camera capture times:
    robot hardware clock mapped to the host clock by a linear fit to robot_read_time, zero = the first trajectory row's step_start. Position
    linear, rotation slerp; also the gripper state, the clock fit (residuals of robot_read_time: the host reads each robot state after a
    varying delay, so the fit sits that much late of the earliest reads) and the gripper rotation at the first gripped row."""
    import h5py
    from scipy.spatial.transform import Rotation, Slerp
    with h5py.File(path(CFG['paths']['data']) / source / 'trajectory.hdf5', 'r') as f:
        ss, rr, thw = f['timestamps/step_start'][:], f['timestamps/robot_read_time'][:], f['timestamps/robot_hw_seconds'][:]
        E, grasp = f['obs/ee_matrix'][:].reshape(-1, 4, 4), f['obs/gripper_is_grasped'][:].astype(float)
    keep = np.r_[True, np.diff(thw) > 0]
    c = np.polyfit(thw[keep], rr[keep], 1)
    te, Ek, gk = np.polyval(c, thw[keep]) - ss[0], E[keep], grasp[keep]
    res = (rr[keep] - np.polyval(c, thw[keep])) * 1000
    tq = np.clip(t, te[0], te[-1])
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Slerp(te, Rotation.from_matrix(Ek[:, :3, :3]))(tq).as_matrix()
    T[:, :3, 3] = np.column_stack([np.interp(tq, te, Ek[:, i, 3]) for i in range(3)])
    held = np.flatnonzero(gk > 0.5)
    return T, dict(grasp=np.interp(tq, te, gk), clock_jitter_ms=round(float(np.abs(res).max()), 2), in_log=(t >= te[0]) & (t <= te[-1]),
                   clock_residual_ms={q: round(float(np.percentile(res, p)), 1) for q, p in (('p2', 2), ('p50', 50), ('p98', 98))},
                   gripped_s=[round(float(te[held[0]]), 3), round(float(te[held[-1]]), 3)] if len(held) else None,
                   R_grasp=Ek[held[0], :3, :3] if len(held) else None)


def frames_from(n, x, o):
    """base_from_tray (k,4,4): z = floor normal n, x = in-plane axis x, origin o."""
    T = np.tile(np.eye(4), (len(n), 1, 1))
    T[:, :3, 0], T[:, :3, 1], T[:, :3, 2], T[:, :3, 3] = x, np.cross(n, x), n, o
    return T


def tilt_of(n, up):
    """Angle (deg) between floor normals n (k,3) and up."""
    return np.degrees(np.arccos(np.clip(np.asarray(n) @ up, -1, 1)))


def robot_tray(C, t, Pw, acc):
    """Robot-held tray: base_from_tray(t) = base_from_ee(t) @ ee_from_tray, one fixed ee_from_tray per clip from the box resting on the tray
    at the clip start (the first 5 accepted samples with the gripper closed): floor normal = the resting box's face normal (its axis closest to
    the grasp normal), in the gripper frame; x = the gripper x axis on the floor; origin = the floor under the box centre, half the real box
    thickness below it. The grasp normal (the recording's calibration board plane, i.e. the tray lying flat on the table when the gripper
    closes, in the gripper frame at the first gripped row) is kept for comparison: on clips that start seconds after the grasp both cameras
    put the floor 4-13 deg from it (the tray turns in the gripper while it is moved), so the resting box is the reference."""
    from series import board_plane
    Tee, info = ee_at(C['run'], t)
    ks = np.flatnonzero(acc & info['in_log'] & (info['grasp'] > 0.5))[:5]
    if info['R_grasp'] is None or len(ks) < 5:
        return None
    ng = info['R_grasp'].T @ board_plane(path(CFG['paths']['data']) / C['run'])['normal']
    rel_ = np.einsum('nji,nj->ni', Tee[:, :3, :3], Pw[:, :3, 3] - Tee[:, :3, 3])
    Rrel = np.einsum('nji,njk->nik', Tee[:, :3, :3], Pw[:, :3, :3])
    ax = int(np.median([np.abs(Rrel[k].T @ ng).argmax() for k in ks]))
    n = np.mean([Rrel[k][:, ax] * np.sign(Rrel[k][:, ax] @ ng) for k in ks], 0)
    n /= np.linalg.norm(n)
    x = np.array([1., 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    E = frames_from(n[None], x[None], (rel_[ks].mean(0) - REAL[ax] / 2 * n)[None])[0]
    return dict(Tee=Tee, ee_from_tray=E, T=np.einsum('nij,jk->nik', Tee, E), info=info, reference_rows=[int(C['rows'][ks[0]]), int(C['rows'][ks[-1]])],
                grasp_normal_angle_deg=round(float(np.degrees(np.arccos(np.clip(ng @ n, -1, 1)))), 2),
                reference_spread_mm=round(float(np.linalg.norm(rel_[ks] - rel_[ks].mean(0), axis=1).max() * 1000), 2))


def camera_tray(C, view, up):
    """Tray from one camera's floor planes (CLIP_FILES tray_planes): per row base_from_tray with z = floor normal, x = base x projected on the
    floor, origin = footprint centroid on the floor; NaN where the row has no plane; the tilt against `up`. The footprint is close to square
    (the pan is about 21 x 23 cm and the hand or gripper hides part of the handle), so its long axis is often undefined: it is kept only for
    the comparison with the robot (axis; sign kept continuous; NaN where the footprint is rounder than tray.axis_ratio_min), not for the frame."""
    z = np.load(clip_file(C['o'], 'tray_planes', view))
    ok = z['valid']
    n = z['normal']
    x = np.array([1., 0, 0]) - n[:, :1] * n
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    T = np.full((C['n'], 4, 4), np.nan)
    T[ok] = frames_from(n[ok], x[ok], z['centroid'][ok])
    a, prev = np.where(((z['axis_ratio'] >= TRAY['axis_ratio_min']) & ok)[:, None], z['axis'], np.nan), None
    for k in np.flatnonzero(np.isfinite(a).all(1)):
        a[k] *= -1 if prev is not None and a[k] @ prev < 0 else 1
        prev = a[k]
    return dict(T=T, ok=ok, axis=a, t=z['capture_s'], extent=z['extent'], tilt=np.where(ok, tilt_of(np.nan_to_num(n), up), np.nan), sigma_mm=z['sigma_mm'],
                inliers=z['inliers'])


def camera_floor(cams):
    """Tray frame from both cameras (hand-held trays), per row: floor normal = the mean of the two cameras' normals when both have a plane and
    they agree within tray.tilt_agree_deg, else the plane with more inlier points (its own fit support; the box is not used, so the box-tilt
    test stays independent), else the one camera with a plane; origin = the left footprint centroid, or the right one moved by the median
    left - right offset; x = base x on the floor. Returns base_from_tray (n,4,4), rows with a frame, how each row was decided, and the camera
    tilt accuracy of the clip from the left - right tilt difference over the rows with both planes: its robust spread / sqrt(2) (one camera's
    share) and half its median (a bias between the two) in quadrature."""
    N = len(next(iter(cams.values()))['ok'])
    get = lambda v, f: np.where(cams[v]['ok'][:, None], f(cams[v]), np.nan) if v in cams else np.full((N, 3), np.nan)
    nL, nR = get('left', lambda c: c['T'][:, :3, 2]), get('right', lambda c: c['T'][:, :3, 2])
    oL, oR = get('left', lambda c: c['T'][:, :3, 3]), get('right', lambda c: c['T'][:, :3, 3])
    inl = {v: np.where(cams[v]['ok'], cams[v]['inliers'], -1) if v in cams else np.full(N, -1) for v in VIEWS}
    okL, okR = np.isfinite(nL).all(1), np.isfinite(nR).all(1)
    ang = np.degrees(np.arccos(np.clip(np.einsum('ni,ni->n', np.nan_to_num(nL), np.nan_to_num(nR)), -1, 1)))
    both = okL & okR & (ang <= TRAY['tilt_agree_deg'])
    pick_left = okL & (~okR | (~both & (inl['left'] >= inl['right'])))
    n = np.where(both[:, None], nL + nR, np.where(pick_left[:, None], nL, nR))
    ok = np.isfinite(n).all(1)
    n[ok] /= np.linalg.norm(n[ok], axis=1, keepdims=True)
    shift = np.nanmedian(oL - oR, axis=0) if (okL & okR).any() else np.zeros(3)
    o = np.where(okL[:, None], oL, oR + shift)
    ok &= np.isfinite(o).all(1)
    x = np.array([1., 0, 0]) - n[:, :1] * n
    x[ok] /= np.linalg.norm(x[ok], axis=1, keepdims=True)
    T = np.full((N, 4, 4), np.nan)
    T[ok] = frames_from(n[ok], x[ok], o[ok])
    d = (cams['left']['tilt'] - cams['right']['tilt'])[okL & okR] if {'left', 'right'} <= set(cams) else np.array([])
    sigma = float(np.hypot(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2), np.median(d) / 2)) if len(d) >= 5 else None
    return T, ok, dict(both_cameras=int(both.sum()), left_only=int((ok & ~both & pick_left).sum()), right_only=int((ok & ~both & ~pick_left).sum()),
                       cameras_disagree=int((okL & okR & ~both).sum()), no_plane=int((~ok).sum()), rows_with_both=int((okL & okR).sum()),
                       left_minus_right_tilt_deg=dict(median=round(float(np.median(d)), 2), robust_sigma=round(float(1.4826 * np.median(np.abs(d - np.median(d)))), 2))
                       if len(d) >= 5 else None), sigma


def compare_tilt(C, rob, cam, view, up):
    """Camera against robot tray on a robot-held clip, one camera: tilt against `up` (deg) and floor-normal angle at that camera's capture
    times; the time lag (robot later by lag) that minimises the RMS tilt difference within +-tray.max_lag_s once the constant bias is removed
    (identifiable only if the tilt reverses); the footprint axis against the gripper x axis (constant offset removed); and the camera floor
    normal in the gripper frame against the clip's fixed one from the resting box (does the tray stay put in the gripper)."""
    ok = cam['ok'] & rob['info']['in_log']
    if ok.sum() < 10:
        return dict(view=view, rows=int(ok.sum()), status='not evaluated: fewer than 10 rows with a camera plane')
    Tee_v, _ = ee_at(C['run'], cam['t'])
    Tr = np.einsum('nij,jk->nik', Tee_v, rob['ee_from_tray'])
    grid = np.arange(cam['t'][ok][0] - 0.3, cam['t'][ok][-1] + 0.3, 0.005)
    Tg, _ = ee_at(C['run'], grid)
    tilt_g = tilt_of(np.einsum('nij,jk->nik', Tg, rob['ee_from_tray'])[:, :3, 2], up)
    tilt_r = tilt_of(Tr[:, :3, 2], up)
    d0 = cam['tilt'][ok] - tilt_r[ok]
    lags = np.arange(-TRAY['max_lag_s'], TRAY['max_lag_s'] + 1e-9, 0.005)
    shape = lambda L: (lambda d: d - np.median(d))(cam['tilt'][ok] - np.interp(cam['t'][ok] + L, grid, tilt_g))   # the constant offset is the bias, not a lag
    rms = [float(np.sqrt(np.mean(shape(L) ** 2))) for L in lags]
    best = float(lags[int(np.argmin(rms))])
    d1 = cam['tilt'][ok] - np.interp(cam['t'][ok] + best, grid, tilt_g)
    turns, ext, upw = 0, tilt_g[0], None   # reversals of the robot tilt by more than 5 deg: on a one-way tilt a lag cannot be told from an offset
    for x in tilt_g:
        if upw is None and abs(x - ext) > 5:
            upw, ext = x > ext, x
        elif upw is not None and ((x > ext) == upw):
            ext = x
        elif upw is not None and abs(x - ext) > 5:
            turns, upw, ext = turns + 1, not upw, x
    nang = np.degrees(np.arccos(np.clip(np.einsum('ni,ni->n', cam['T'][ok, :3, 2], Tr[ok, :3, 2]), -1, 1)))
    ax_ok = np.isfinite(cam['axis'][ok]).all(1)   # footprint axis against the gripper x axis, both on the camera floor
    nc, ac = cam['T'][ok, :3, 2][ax_ok], cam['axis'][ok][ax_ok]
    xr = Tr[ok, :3, 0][ax_ok] - np.einsum('ni,ni->n', Tr[ok, :3, 0][ax_ok], nc)[:, None] * nc
    ang = np.degrees(np.arctan2(np.einsum('ni,ni->n', np.cross(xr, ac), nc), np.einsum('ni,ni->n', xr, ac)))
    off = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ang)))))) if len(ang) else np.nan
    dang = (ang - off + 180) % 360 - 180 if len(ang) else np.full(1, np.nan)
    n_ee = np.einsum('nji,nj->ni', Tee_v[ok, :3, :3], cam['T'][ok, :3, 2])
    grip = np.degrees(np.arccos(np.clip(n_ee @ rob['ee_from_tray'][:3, 2], -1, 1)))
    q = lambda x, p: round(float(np.percentile(np.abs(x), p)), 2)
    return dict(view=view, rows=int(ok.sum()), tilt_range_deg=[round(float(cam['tilt'][ok].min()), 1), round(float(cam['tilt'][ok].max()), 1)],
                tilt_diff_deg=dict(bias=round(float(np.median(d0)), 2), median_abs=q(d0, 50), p90_abs=q(d0, 90), rms=round(float(np.sqrt(np.mean(d0 ** 2))), 2)),
                best_lag_ms=round(best * 1000), lag_at_search_limit=bool(abs(best) >= TRAY['max_lag_s'] - 1e-9), tilt_reversals=turns,
                lag_identifiable=bool(turns >= 2 and abs(best) < TRAY['max_lag_s'] - 1e-9),
                tilt_diff_at_best_lag_deg=dict(bias=round(float(np.median(d1)), 2), median_abs=q(d1, 50), p90_abs=q(d1, 90), rms=round(float(np.sqrt(np.mean(d1 ** 2))), 2),
                                               rms_without_bias=round(float(min(rms)), 2)),
                normal_angle_deg=dict(median=q(nang, 50), p90=q(nang, 90)), axis_rows=int(ax_ok.sum()), axis_offset_deg=round(off, 1), axis_spread_deg=dict(median=q(dang, 50), p90=q(dang, 90)),
                tray_in_gripper_deg=dict(median=q(grip, 50), p90=q(grip, 90), first_third=q(grip[:len(grip) // 3], 50), last_third=q(grip[-(len(grip) // 3):], 50)),
                _series=dict(t=cam['t'][ok], tilt_camera=cam['tilt'][ok], tilt_robot=tilt_r[ok]))


def gravity_in_tray(kin, p_box, up, dynamic, v_rel=None):
    """Effective gravity per sample in the tray frame (m/s^2): -G up, minus (when `dynamic`, robot-held) the acceleration of the tray point under
    the box (origin acceleration + alpha x r + omega x (omega x r)) and the Coriolis term 2 omega x v of the box moving at v_rel (tray frame) on
    the turning tray; quasi-static for hand-held trays. Returns g_tray (n,3)."""
    g = np.tile(-G * np.asarray(up, float), (len(p_box), 1))
    if dynamic:
        r = p_box - kin['p']
        g -= kin['a0'] + np.cross(kin['alpha'], r) + np.cross(kin['omega'], np.cross(kin['omega'], r))
    gt = np.einsum('nji,nj->ni', kin['R'], g)
    if dynamic and v_rel is not None:
        gt -= 2 * np.cross(np.einsum('nji,nj->ni', kin['R'], kin['omega']), np.nan_to_num(v_rel))
    return gt


def kinetic_fit(t, s, gu, gn):
    """Least squares s(t) = s0 + v0 (t - t0) + I[gu](t) - mu I[gn](t), I = double time integral from t0 (trapezoid on a 1 ms grid; gu, gn
    interpolated linearly): the box sliding along one direction under the in-plane gravity gu and the floor-normal gravity gn with Coulomb
    friction mu. Returns mu, its standard error under white noise (a few samples: not an uncertainty), s0, v0 and the RMS residual (m)."""
    tg = np.arange(t[0], t[-1] + 5e-4, 1e-3)
    I = {}
    for name, x in (('u', gu), ('n', gn)):
        v = np.r_[0, np.cumsum(0.5 * (np.interp(tg[1:], t, x) + np.interp(tg[:-1], t, x)) * 1e-3)]
        I[name] = np.interp(t, tg, np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 1e-3)])
    A = np.stack([np.ones(len(t)), t - t[0], -I['n']], 1)
    coef, *_ = np.linalg.lstsq(A, s - I['u'], rcond=None)
    r = s - I['u'] - A @ coef
    cov = np.linalg.inv(A.T @ A) * (r @ r) / max(len(t) - 3, 1)
    return dict(mu=float(coef[2]), se=float(np.sqrt(cov[2, 2])), s0=float(coef[0]), v0=float(coef[1]), rms_m=float(np.sqrt(np.mean(r ** 2))))


def runs_of(mask):
    """[first, last] index pairs of the runs of True in a boolean array."""
    k = np.flatnonzero(mask)
    return [[int(a[0]), int(a[-1])] for a in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1) if len(a)] if len(k) else []


def tray_clip(C):
    """The box on the tray, one clip (corrected left series). Tray frame: robot-held from the robot pose (robot_tray), held by hand from both
    cameras' floor planes (camera_floor); either smoothed in time by TrayKinematics; both cameras are compared with the robot on robot-held clips
    (compare_tilt). Up = friction.vertical (vertical()). Box in the tray frame: in-plane position uv, lowest box point above the floor (the floor
    height taken at the box resting at the clip start); a sample is valid when accepted by the analysis (the jump test), its lowest point within
    tray.floor_mm of the floor and its centre inside the left camera's footprint (+ tray.inside_margin_mm). Relative velocity from the local
    fits of analysis.velocity_fits within gap-free runs of valid samples. Effective gravity in the tray frame (gravity_in_tray; robot-held with
    the tray's own acceleration and the Coriolis term). Slip onsets: a rest = tray.rest_s of samples all within tray.still_mm of their median
    (slow creep counts as motion, not as rest); the box has left the last rest once it is more than d_noise + tray.onset_mm from the rest's
    median and stays beyond d_noise for the next samples, d_noise = max(tray.noise_mm, the rest scatter: median + 3 robust sigma); the onset
    lies between the last sample within d_noise and that sample, and the tilt there gives tan(tilt) = mu_s. The largest tilt the box held at
    rest in the clip before the onset (any rest so far, or within d_noise of this rest position and not moving since the previous onset) is
    recorded: tan of it is a lower bound of mu_s. Usable for mu_s:
    the tilt rising through the bracket, its middle not below the held tilt by more than tray.held_tol_deg, a plain slide down the slope, the
    box's own tilt within tray.tilt_agree_deg of the tray tilt and (robot-held) the tray accelerating less than tray.accel_max_m_s2 - the same
    rule for first onsets and restarts. Impacts: a change of the relative velocity between neighbouring samples that gravity and friction
    (mu <= 1) cannot make, by more than tray.impact_dv_m_s; path-edge stops: a motion that ends within tray.contact_mm, along its direction of
    travel, of the edge of the box's own path (convex hull of its positions; not tied to the tray outline). Free slides: moving runs (speed >
    tray.moving_m_s) without an impact, at least tray.min_free_samples samples and tray.min_free_mm long, straight within tray.straight_mm; a
    slip belongs to the first run at its bracket, and that slide runs from the slip's last sample at rest to its fastest sample (down the
    slope the box only speeds up until it meets a wall); kinetic friction from kinetic_fit along the run's direction, with the spread from
    dropping its first or last sample."""
    from series import velocity
    from support.moving_plane import TrayKinematics
    from scipy.spatial import ConvexHull
    if not clip_file(C['o'], 'corrected', 'left').exists():
        return dict(clip=C['rec']['clip'], folder=rel(C['o']), source=C['run'], motion=C['rec']['motion'], analysis='not evaluated: no corrected left series (analyse)'), {}
    z = np.load(clip_file(C['o'], 'corrected', 'left'))
    Pw, acc, t, n = z['poses_world'], z['accepted'].astype(bool), C['methods']['FP-L']['t'], C['n']
    est = C['methods']['FP-L']['ok']
    out = dict(clip=C['rec']['clip'], folder=rel(C['o']), source=C['run'], setting=C['rec']['setting'], motion=C['rec']['motion'], segment=C['rec']['entry'].get('segment'),
               rows=int(n), estimated=int(est.sum()), accepted=int(acc.sum()), rejected_by_jump_test=int((est & ~acc).sum()),
               time_s=[round(float(C['clock'][0]), 3), round(float(C['clock'][-1]), 3)])
    arr = dict(t=t, clock=C['clock'], acc=acc, p_world=Pw[:, :3, 3])
    up, ambiguity = vertical(C['run'])
    out.update(vertical=F['vertical'], vertical_ambiguity_deg=round(ambiguity, 2))
    cams = {v: camera_tray(C, v, up) for v in VIEWS if clip_file(C['o'], 'tray_planes', v).exists()}
    ks = np.flatnonzero(acc)
    rob = robot_tray(C, t, Pw, acc) if C['rec']['motion'] == 'robot tray' else None
    if len(ks) < 6 or (rob is None and 'left' not in cams):
        out['analysis'] = 'not evaluated: ' + ('fewer than 6 accepted samples' if len(ks) < 6 else 'no tray pose (held by hand and no tray planes, or no grasp in the log)')
        return out, arr
    if rob is not None:
        T, ok_frame, source = rob['T'], rob['info']['in_log'] & (rob['info']['grasp'] > 0.5), 'robot: base_from_ee (log) @ ee_from_tray (resting box at the clip start)'
    else:
        T, ok_frame, how, cam_sigma = camera_floor(cams)
        source = 'cameras: floor planes of both cameras (camera_floor), left footprint centroid, base x on the floor; smoothed'
        out.update(camera_floor_rows=how, camera_tilt_sigma_deg=None if cam_sigma is None else round(cam_sigma, 2))
    kin = TrayKinematics(t[ok_frame], T[ok_frame], **TRAY['smoothing']).at(t)
    R, o = kin['R'], kin['p']
    p_rel = np.einsum('nji,nj->ni', R, Pw[:, :3, 3] - o)
    Rrel = np.einsum('nji,njk->nik', R, Pw[:, :3, :3])
    low = p_rel[:, 2] - 0.5 * np.abs(Rrel[:, 2, :]) @ REAL
    rest_low = float(np.nanmedian(low[ok_frame & acc][:5]))   # the floor height is taken at the box resting at the clip start, as its tilt is
    low = low - rest_low
    on_floor = np.abs(low) <= TRAY['floor_mm'] / 1000
    inside = np.ones(n, bool)
    if 'left' in cams:
        cl = cams['left']
        q = np.einsum('nji,nj->ni', np.nan_to_num(cl['T'][:, :3, :3]), Pw[:, :3, 3] - np.nan_to_num(cl['T'][:, :3, 3]))
        m = TRAY['inside_margin_mm'] / 1000
        e = cl['extent']
        inside = ~cl['ok'] | ((q[:, 0] > e[:, 0] - m) & (q[:, 0] < e[:, 1] + m) & (q[:, 1] > e[:, 2] - m) & (q[:, 1] < e[:, 3] + m))
    valid = acc & ok_frame & on_floor & inside & np.isfinite(p_rel).all(1)
    out.update(rejected_no_tray_frame=int((acc & ~ok_frame).sum()), rejected_off_floor=int((acc & ok_frame & ~on_floor).sum()),
               rejected_outside_tray=int((acc & ok_frame & on_floor & ~inside).sum()))
    uv = p_rel[:, :2]
    seg = np.where(valid, np.cumsum(~valid | C['gap']['left']), -1)
    _, vel, _ = velocity(t, uv, seg)
    speed = np.linalg.norm(vel, axis=1)
    g_t = gravity_in_tray(kin, Pw[:, :3, 3], up, dynamic=rob is not None, v_rel=np.c_[vel, np.zeros(n)])
    g_in, g_n = g_t[:, :2], -g_t[:, 2]
    tilt = np.degrees(np.arctan2(np.linalg.norm(g_in, axis=1), g_n))   # effective tilt: floor normal against the (effective) gravity
    tilt_static = tilt_of(R[:, :, 2], up)
    g_world = np.einsum('nij,nj->ni', R, g_t)   # the box's own tilt: its axis closest to the tray normal against the effective gravity
    face = np.argmax(np.abs(Rrel[:, 2, :]), axis=1)
    nb = Pw[np.arange(n), :3, face] * np.sign(Rrel[np.arange(n), 2, face])[:, None]
    tilt_box = np.degrees(np.arccos(np.clip(-np.einsum('ni,ni->n', nb, g_world) / np.linalg.norm(g_world, axis=1), -1, 1)))
    cam_tilt = {v: np.interp(t, c_['t'][c_['ok']], c_['tilt'][c_['ok']]) if c_['ok'].sum() >= 2 else np.full(n, np.nan) for v, c_ in cams.items()}
    # impacts: neighbouring raw velocities differ by more than gravity plus friction (mu <= 1) can explain
    impact = np.zeros(n, bool)
    vr = np.full((n, 2), np.nan)
    for s_ in np.unique(seg[seg >= 0]):
        k = np.flatnonzero(seg == s_)
        if len(k) >= 2:
            vr[k[1:]] = np.diff(uv[k], axis=0) / np.diff(t[k])[:, None]
        for a, b, c_ in zip(k, k[1:], k[2:]):
            dt = 0.5 * (t[c_] - t[a])
            dv = vr[c_] - vr[b] - g_in[b] * dt
            impact[b] = np.linalg.norm(dv) > g_n[b] * dt + TRAY['impact_dv_m_s']
    hull_d = np.full(n, np.nan)
    if valid.sum() >= 4:
        H = ConvexHull(uv[valid])
        hull_d[valid] = -np.max(uv[valid] @ H.equations[:, :2].T + H.equations[:, 2], axis=1)
    still, moving = valid & (speed < TRAY['still_m_s']), valid & (speed > TRAY['moving_m_s'])
    edge = np.zeros(n, bool)   # a motion that ends at the edge of the box's own path (convex hull of its positions), in its direction of travel
    for a, b in runs_of(moving):
        if valid.sum() >= 4 and b > a:
            u = uv[b] - uv[a]
            u /= max(np.linalg.norm(u), 1e-9)
            A_, c_ = H.equations[:, :2], H.equations[:, 2]
            au = A_ @ u
            ahead = (-(A_ @ uv[b] + c_) / np.where(au > 1e-9, au, np.nan))   # distance to each hull edge it moves toward
            edge[b] = np.nanmin(ahead) <= TRAY['contact_mm'] / 1000 if np.isfinite(ahead).any() else False
    slips, rest, vk, rested = [], None, np.flatnonzero(valid), set()
    for i, k in enumerate(vk):   # a rest = tray.rest_s of samples all within tray.still_mm of their median; a slip = the box leaving the last rest
        W = vk[(t[vk] >= t[k] - TRAY['rest_s']) & (t[vk] <= t[k])]
        if len(W) >= 4 and np.linalg.norm(uv[W] - np.median(uv[W], axis=0), axis=1).max() <= TRAY['still_mm'] / 1000:
            rest = W
            rested.update(W.tolist())
            continue
        if rest is None:
            continue
        uv0 = np.median(uv[rest], axis=0)
        d = np.linalg.norm(uv - uv0, axis=1)
        dn = max(TRAY['noise_mm'] / 1000, 3 * 1.4826 * float(np.median(np.abs(d[rest] - np.median(d[rest])))) + float(np.median(d[rest])))
        after = vk[i:i + 3]
        if d[k] <= dn + TRAY['onset_mm'] / 1000 or (d[after] <= dn).any():   # not yet left, or back at once (noise)
            continue
        calm = [j for j in vk if rest[0] <= j < k and d[j] <= dn]
        a, b, lo, hi, rest = rest[0], rest[-1], calm[-1], k, None
        start = slips[-1]['idx'][1] + 1 if slips else 0   # the tilts the box held at rest in this clip before the onset: every rest so far, and
        held = [j for j in vk if j <= lo and (j in rested or (start <= j and d[j] <= dn and speed[j] < TRAY['moving_m_s']))] or [lo]   # this rest position
        jh = max(held, key=lambda j: tilt[j])
        far = [k for k in range(hi, n) if valid[k] and d[k] > TRAY['direction_mm'] / 1000]
        u = (uv[far[0]] - uv0) / np.linalg.norm(uv[far[0]] - uv0) if far else (uv[hi] - uv0) / max(np.linalg.norm(uv[hi] - uv0), 1e-9)
        dh = g_in[hi] / max(np.linalg.norm(g_in[hi]), 1e-9)
        tl, th = np.interp(t[lo], t, tilt), np.interp(t[hi], t, tilt)
        rate = float(np.polyfit(t[max(lo - 3, 0):hi + 1], tilt[max(lo - 3, 0):hi + 1], 1)[0]) if hi - max(lo - 3, 0) >= 2 else np.nan
        near = lambda ks_: [k for k in ks_ if 0 <= k < n and valid[k] and np.isfinite(tilt_box[k])]   # the box's own tilt at the bracket ends (3 samples each)
        tb = [float(np.median(tilt_box[near(range(lo - 2, lo + 1))])) if near(range(lo - 2, lo + 1)) else np.nan,
              float(np.median(tilt_box[near(range(hi, hi + 3))])) if near(range(hi, hi + 3)) else np.nan]
        sl = dict(rest_rows=[int(C['rows'][a]), int(C['rows'][b])], clock_s=[round(float(C['clock'][lo]), 3), round(float(C['clock'][hi]), 3)],
                  t=[round(float(t[lo]), 3), round(float(t[hi]), 3)], idx=[int(lo), int(hi)], noise_mm=round(dn * 1000, 2), first_in_clip=not slips,
                  tilt_deg=[round(float(tl), 2), round(float(th), 2)], tilt_static_deg=[round(float(np.interp(t[lo], t, tilt_static)), 2), round(float(np.interp(t[hi], t, tilt_static)), 2)],
                  mu_s_range=[round(float(np.tan(np.radians(tl))), 3), round(float(np.tan(np.radians(th))), 3)],
                  held_tilt_deg=round(float(tilt[jh]), 2), held_clock_s=round(float(C['clock'][jh]), 3), mu_s_lower_bound=round(float(np.tan(np.radians(tilt[jh]))), 3),
                  tilt_box_deg=[round(x, 2) for x in tb] if np.isfinite(tb).all() else None,
                  tilt_camera_deg={v: [round(float(x[lo]), 2), round(float(x[hi]), 2)] for v, x in cam_tilt.items()},
                  tilt_rate_deg_s=round(rate, 1), downhill_angle_deg=round(float(np.degrees(np.arccos(np.clip(u @ dh, -1, 1)))), 1),
                  tray_accel_m_s2=round(float(np.linalg.norm(g_t[hi] + G * R[hi].T @ up)), 2) if rob is not None else None,
                  start_from_path_edge_mm=round(float(hull_d[lo]) * 1000, 1) if np.isfinite(hull_d[lo]) else None)
        why = [f"the tilt falls through the bracket ({tl:.1f} -> {th:.1f} deg): the hand or the robot moved the box, not the slope"] if th <= tl else []
        why += ([f"the box had held {sl['held_tilt_deg']} deg at rest (at {sl['held_clock_s']} s), more than {TRAY['held_tol_deg']} deg above the onset's {0.5 * (tl + th):.1f} deg"]
                if 0.5 * (tl + th) < sl['held_tilt_deg'] - TRAY['held_tol_deg'] else [])
        why += [f"slides {sl['downhill_angle_deg']} deg off the downhill direction (a wall or the tray's own motion)"] if sl['downhill_angle_deg'] > TRAY['downhill_max_deg'] else []
        why += ([f"the box's own tilt differs from the tray tilt by {abs(np.mean(sl['tilt_box_deg']) - np.mean(sl['tilt_deg'])):.1f} deg"]
                if sl['tilt_box_deg'] and abs(np.mean(sl['tilt_box_deg']) - np.mean(sl['tilt_deg'])) > TRAY['tilt_agree_deg'] else [])
        why += [f"tray accelerating at {sl['tray_accel_m_s2']} m/s^2"] if sl['tray_accel_m_s2'] is not None and sl['tray_accel_m_s2'] > TRAY['accel_max_m_s2'] else []
        sl.update(usable=not why, not_usable_because=why)
        slips.append(sl)
    free, taken = [], set()
    for a, b in runs_of(moving & ~impact):
        k = [j for j in range(a, b + 1) if valid[j] and seg[j] == seg[a]]
        own = [i for i, sl in enumerate(slips) if i not in taken and a - 3 <= sl['idx'][1] <= b]
        if own:   # a slide from rest: from the slip's last sample at rest to the run's fastest sample (down the slope the box only speeds up until it meets a wall)
            si = own[0]
            taken.add(si)
            k = [j for j in range(slips[si]['idx'][0], b + 1) if valid[j]]
            k = k[:int(np.argmax(speed[k])) + 1]
        L = float(np.linalg.norm(uv[k[-1]] - uv[k[0]])) if k else 0.0
        if len(k) < TRAY['min_free_samples'] or L < TRAY['min_free_mm'] / 1000:
            if own:   # a slip whose acceleration phase is too short to fit: recorded, not fitted
                free.append(dict(clock_s=[round(float(C['clock'][k[0]]), 3), round(float(C['clock'][k[-1]]), 3)], idx=[int(k[0]), int(k[-1])], samples=len(k), from_rest=True,
                                 slip=si, length_mm=round(L * 1000, 1), ends='speed peak (from rest)',
                                 status=f"not evaluated: {len(k)} samples / {L * 1000:.0f} mm from rest to the speed peak (fit needs {TRAY['min_free_samples']} and {TRAY['min_free_mm']} mm)"))
            continue
        k = np.array(k)
        dvec = uv[k[-1]] - uv[k[0]]
        u = dvec / L
        perp = (uv[k] - uv[k[0]]) @ np.array([-u[1], u[0]])
        rec = dict(rows=[int(C['rows'][k[0]]), int(C['rows'][k[-1]])], t=[round(float(t[k[0]]), 3), round(float(t[k[-1]]), 3)],
                   clock_s=[round(float(C['clock'][k[0]]), 3), round(float(C['clock'][k[-1]]), 3)], idx=[int(k[0]), int(k[-1])], samples=int(len(k)),
                   length_mm=round(L * 1000, 1), straightness_mm=round(float(np.sqrt(np.mean(perp ** 2))) * 1000, 1), tilt_mean_deg=round(float(np.mean(tilt[k])), 1),
                   tilt_rate_deg_s=round(float(np.polyfit(t[k], tilt[k], 1)[0]), 1),
                   downhill_share=round(float(np.mean(g_in[k] @ u) / max(np.mean(np.linalg.norm(g_in[k], axis=1)), 1e-9)), 2),
                   from_rest=bool(own), slip=own[0] if own else None,
                   ends='speed peak (from rest)' if own else 'impact' if b + 1 < n and impact[b + 1] else 'stops at the edge of its own path' if edge[b]
                   else 'slows or leaves the valid samples')
        rec['tilt_box_mean_deg'] = round(float(np.nanmean(tilt_box[k])), 1)
        if rec['straightness_mm'] > TRAY['straight_mm']:
            rec['status'] = f"not evaluated: curved (perpendicular RMS {rec['straightness_mm']} mm > {TRAY['straight_mm']} mm)"
        elif abs(rec['tilt_box_mean_deg'] - rec['tilt_mean_deg']) > TRAY['tilt_agree_deg']:
            rec['status'] = f"not evaluated: the box's own tilt ({rec['tilt_box_mean_deg']} deg) differs from the tray tilt ({rec['tilt_mean_deg']} deg) by more than {TRAY['tilt_agree_deg']} deg"
        else:
            fit = lambda kk: kinetic_fit(t[kk], (uv[kk] - uv[kk[0]]) @ u, g_in[kk] @ u, g_n[kk])
            f = fit(k)
            drop = [fit(kk)['mu'] for kk in (k[1:], k[:-1]) if len(kk) >= 4]   # the window: first or last sample dropped (3 unknowns: at least 4 samples)
            rec.update(status='fitted', mu_k=round(f['mu'], 3), mu_k_fit_se=round(f['se'], 3), mu_k_window=round(max([abs(x - f['mu']) for x in drop] or [0.0]), 3),
                       v0_m_s=round(f['v0'], 3), rms_mm=round(f['rms_m'] * 1000, 2))
        free.append(rec)
    out.update(analysis='evaluated', tray_source=source, floor_offset_at_rest_mm=round(rest_low * 1000, 1), valid_share=round(float(valid[acc].mean()), 3) if acc.any() else 0.0,
               on_floor_share=round(float(on_floor[acc].mean()), 3), inside_share=round(float(inside[acc].mean()), 3),
               lowest_point_mm=summary(low[acc] * 1000), tilt_deg=[round(float(np.nanmin(tilt[valid])), 1), round(float(np.nanmax(tilt[valid])), 1)] if valid.any() else None,
               travel_mm=round(float(np.nansum(np.linalg.norm(np.diff(uv[valid], axis=0), axis=1))) * 1000, 1),
               impacts=int(impact.sum()), impact_clock_s=[round(float(C['clock'][k]), 3) for k in np.flatnonzero(impact)],
               path_edge_stops=int(edge.sum()), path_edge_stop_clock_s=[round(float(C['clock'][k]), 3) for k in np.flatnonzero(edge)], slips=slips, free_slides=free,
               still_max_tilt_deg=round(float(np.nanmax(tilt[still])), 1) if still.any() else None,   # the box at rest at this tilt (held by friction or by a wall)
               still_max_tilt_clock_s=round(float(C['clock'][np.flatnonzero(still)[np.nanargmax(tilt[still])]]), 3) if still.any() else None,
               camera_planes={v: dict(rows_with_plane=round(float(c_['ok'].mean()), 3), sigma_mm=summary(c_['sigma_mm'][c_['ok']]), inliers=summary(c_['inliers'][c_['ok']]))
                              for v, c_ in cams.items()})
    arr.update(valid=valid, on_floor=on_floor, inside=inside, uv=uv, low=low, speed=speed, tilt=tilt, tilt_static=tilt_static, tilt_box=tilt_box, impact=impact, path_edge=edge,
               hull_mm=hull_d * 1000, still=still, moving=moving, g_in=g_in, g_n=g_n)
    if rob is not None:
        out.update(ee_from_tray=rob['ee_from_tray'], reference_rows=rob['reference_rows'], grasp_normal_angle_deg=rob['grasp_normal_angle_deg'], reference_spread_mm=rob['reference_spread_mm'],
                   gripped_s=rob['info']['gripped_s'], robot_clock_jitter_ms=rob['info']['clock_jitter_ms'], robot_clock_residual_ms=rob['info']['clock_residual_ms'],
                   camera_vs_robot=[compare_tilt(C, rob, c_, v, up) for v, c_ in cams.items()])
        for cmp_ in out['camera_vs_robot']:
            s_ = cmp_.pop('_series', None)
            if s_:
                arr.update({f'{cmp_["view"]}_{k}': x for k, x in s_.items()})
    for v, c_ in cams.items():
        arr[f'{v}_camera_t'], arr[f'{v}_camera_tilt'], arr[f'{v}_camera_ok'] = c_['t'], c_['tilt'], c_['ok']
    return out, arr


def onset_uncertainty(sl, sigma_deg):
    """mu_s of one slip onset: tan of the tilt halfway through the onset bracket, +- half the bracket range (timing) and sec^2 x the tilt
    accuracy, combined in quadrature. Tilt accuracy = the larger of sigma_deg (the method's, with the vertical ambiguity) and half the spread of
    the tilt sources at the bracket middle (tray frame, the box's own face, each camera's floor plane)."""
    lo, hi = sl['mu_s_range']
    mid = lambda x: 0.5 * sum(x)
    src = [mid(sl['tilt_deg'])] + ([mid(sl['tilt_box_deg'])] if sl.get('tilt_box_deg') else []) + [mid(x) for x in sl['tilt_camera_deg'].values() if np.isfinite(x).all()]
    sigma = max(sigma_deg, (max(src) - min(src)) / 2)
    th = np.radians(mid(sl['tilt_deg']))
    tilt_part = sigma * np.pi / 180 / np.cos(th) ** 2
    return dict(mu_s=round(float(np.tan(th)), 3), timing=round(abs(hi - lo) / 2, 3), tilt=round(float(tilt_part), 3),
                total=round(float(np.hypot(abs(hi - lo) / 2, tilt_part)), 3), tilt_sigma_deg=round(float(sigma), 2), method_sigma_deg=round(float(sigma_deg), 2),
                tilt_sources_deg=[round(float(x), 1) for x in src])


def sha1_of(*files):
    import hashlib
    h = hashlib.sha1()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def tray_stage(clips, out):
    """trays.json (every tray clip, tray_clip) with mu_s per slip onset and mu_k per free slide with their uncertainties, the per-clip series
    (CLIP_FILES tray) and time-series plots (CLIP_FILES tray_plot), and the moving-plane fit inputs (video_sysid) for every robot-held free slide
    from rest with >= tray.min_slide_samples samples: observation file (world = robot base; tray frame from the robot pose; gravity = -G up,
    friction.vertical) and one EKI and one CEM config, window = the rest before it and the slide; staged.json names them with the sha1 of the
    observation file and the config (fit_names fits only these; reports pair a fit with its slide only when the sha1 it was fitted on matches).
    Tilt accuracy: robot-held = the clock (the camera-robot lag, measured on clips whose tilt reverses, else tray.robot_clock_ms; x tilt rate),
    the resting-box reference (tray.tilt_sigma_deg, a priori) and the drift of the tray in the gripper over the clip (camera, first against last
    third); hand-held = the clip's own camera disagreement (camera_floor); both with the vertical ambiguity in quadrature. mu_k: the fit window
    (first or last sample dropped), the fit scatter and sec^2 x the tilt accuracy. Everything is computed first and written last, so a failure
    leaves the previous outputs as they were."""
    import reports
    from scipy.spatial.transform import Rotation
    out, T_ = Path(out), TRAY
    res, arrays = [], {}
    for C in sorted(clips, key=lambda C: C['rec']['motion'] != 'robot tray'):
        o, arr = tray_clip(C)
        o.update(flips_resolved=C['d2'].get('L', {}).get('flips_resolved'))
        res.append(o)
        arrays[o['clip']] = (C, arr)
    rows = [c for o in res for c in o.get('camera_vs_robot', []) if c['view'] == 'left' and 'tilt_diff_deg' in c]
    pooled = float(np.sqrt(sum(c['tilt_diff_deg']['rms'] ** 2 * c['rows'] for c in rows) / sum(c['rows'] for c in rows))) if rows else None
    lags = [c['best_lag_ms'] for c in rows if c['lag_identifiable']]
    lag = abs(float(np.median(lags))) if lags else T_['robot_clock_ms']
    accuracy = dict(robot_held_camera_tilt_rms_deg=round(pooled, 2) if pooled is not None else None, clips=len(rows), rows=sum(c['rows'] for c in rows),
                    rule='left camera floor-plane tilt minus the robot tray tilt at the same capture times (no lag), RMS pooled over the robot-held clips; '
                         'robot-held trays in the air only, not the hand-held estimate (that uses each clip\'s own left/right disagreement)',
                    clock_lag_ms=round(lag), clock_lag_from=f'median best lag of {len(lags)} robot-held clips whose tilt reverses at least twice' if lags
                    else 'tray.robot_clock_ms (no robot-held clip with a reversing tilt)')
    staged, writes = [], []
    for o in res:
        if o.get('analysis') != 'evaluated':
            continue
        left = [c for c in o.get('camera_vs_robot', []) if c['view'] == 'left' and 'best_lag_ms' in c]
        drift = abs(left[0]['tray_in_gripper_deg']['last_third'] - left[0]['tray_in_gripper_deg']['first_third']) if left else 0.0
        amb = o['vertical_ambiguity_deg']
        if o['motion'] == 'robot tray':   # robot tilt error: the clock (lag x tilt rate), the resting-box reference, the tray turning in the gripper, the vertical
            sigma = lambda rate: float(np.sqrt((abs(rate) * lag / 1000) ** 2 + T_['tilt_sigma_deg'] ** 2 + drift ** 2 + amb ** 2))
        else:
            cam = o.get('camera_tilt_sigma_deg') if o.get('camera_tilt_sigma_deg') is not None else T_['tilt_sigma_deg']
            sigma = lambda rate: float(np.hypot(cam, amb))
        for sl in o['slips']:
            sl['mu_s'] = onset_uncertainty(sl, sigma(sl['tilt_rate_deg_s'] if np.isfinite(sl['tilt_rate_deg_s']) else 0.0))
        for fs in o['free_slides']:
            if fs.get('mu_k') is not None:
                sig = max(sigma(fs['tilt_rate_deg_s']), abs(fs['tilt_box_mean_deg'] - fs['tilt_mean_deg']) / 2)
                tilt_part = sig * np.pi / 180 / np.cos(np.radians(fs['tilt_mean_deg'])) ** 2
                fs.update(mu_k_tilt=round(float(tilt_part), 3), tilt_sigma_deg=round(sig, 2),
                          mu_k_total=round(float(np.sqrt(fs['mu_k_window'] ** 2 + fs['mu_k_fit_se'] ** 2 + tilt_part ** 2)), 3))
        C, arr = arrays[o['clip']]
        writes.append((C, o, arr))
        for j, fs in enumerate(o['free_slides']):   # moving-plane SIMPLE fit inputs (robot-held slides from rest)
            if o['motion'] != 'robot tray' or not fs['from_rest'] or fs.get('mu_k') is None:
                continue
            sl = o['slips'][fs['slip']]
            win = [k for k in range(int(np.flatnonzero(arr['valid'] & (arr['t'] >= arr['t'][sl['idx'][0]] - T_['rest_s']))[0]), fs['idx'][1] + 1) if arr['valid'][k]]
            rec = dict(clip=o['clip'], slide=j, slip=fs['slip'], slide_t=fs['t'], window_rows=[int(C['rows'][win[0]]), int(C['rows'][win[-1]])], window_samples=len(win),
                       slide_samples_in_window=fs['samples'])
            if fs['samples'] < T_['min_slide_samples']:
                staged.append(dict(rec, status=f"not evaluated: {fs['samples']} slide samples (< {T_['min_slide_samples']})"))
                continue
            staged.append(dict(rec, status='staged', name=f"{o['clip']}_slide{j}", win=win))
    stage = []   # the moving-plane fit inputs of every staged slide, computed before anything is written
    for rec in staged:
        if rec['status'] != 'staged':
            continue
        C, o, arr = next(w for w in writes if w[1]['clip'] == rec['clip'])
        win = rec.pop('win')
        Pw = np.load(clip_file(C['o'], 'corrected', 'left'))['poses_world']
        Tee, info = ee_at(C['run'], arr['t'])
        up, _ = vertical(C['run'])
        Fm = np.array(o['ee_from_tray'])
        inwin = np.zeros(C['n'], bool)
        inwin[win] = True
        q = np.full((C['n'], 4), np.nan)
        fin = np.isfinite(Pw).all((1, 2))
        q[fin] = Rotation.from_matrix(Pw[fin, :3, :3]).as_quat()
        stage.append((rec, dict(frame_ids=C['rows'], capture_times_seconds=arr['t'], positions_world_com=Pw[:, :3, 3], orientations_world=q, throw_index=np.where(inwin, 0, -1),
                                valid_pose=arr['valid'], post_release_candidate=inwin, fit_eligible=inwin, box_dimensions_m=REAL, com_assumption=np.array('uniform_density_geometric_center'),
                                support_kind=np.array('moving_plane'), tray_source=np.array('robot obs/ee_matrix (measured joints) @ ee_from_tray (resting box at the clip start)'),
                                tray_world_from_tray=Tee @ Fm, tray_valid=info['in_log'] & (info['grasp'] > 0.5), interval_index=np.array([0]),
                                interval_frames=np.array([rec['window_rows']]), interval_plane_offset_m=np.array([0.0]), gravity_world=-G * up, ee_from_floor=Fm,
                                coordinate_frame=np.array("world = robot base (this recording's calibration); tray frame = floor plane, z = floor normal, z = 0 on the floor under the resting box"))))
    for C, o, arr in writes:   # every output is written only now
        np.savez_compressed(clip_file(C['o'], 'tray', make=True), **{k: np.asarray(v) for k, v in arr.items()})
        reports.tray_plot(C, o, arr)
    support = dict(kind='moving_plane', smoothing=T_['smoothing'], tray_sample_pad_s=T_['pad_s'])
    for rec, npz in stage:
        name = rec['name']
        f = out / 'tray_fit' / f'{name}.npz'
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **npz)
        rec['configs'], rec['sha1'] = {}, {}
        for opt in ('eki', 'cem'):
            c = out / 'configs' / f'tray_{name}_{opt}.yaml'
            fit_config(c, f, out / 'tray_fit' / name / opt, [dict(clip=name, index=0, window_rows=rec['window_rows'])],
                       opt, T_['ensemble_size'] if opt == 'eki' else T_['population_size'], T_['budget'], T_['workers'], support=support, min_rows=T_['min_slide_samples'])
            rec['configs'][opt], rec['sha1'][opt] = c.stem, sha1_of(f, c)
        rec['npz'] = rel(f)
    write_json(out / 'trays.json', dict(camera_tilt_accuracy=accuracy, clips=res, settings=T_, vertical=F['vertical']))
    write_json(out / 'tray_fit' / 'staged.json', staged)
    return res, staged


def tray_fit_summary(out, rec, opt):
    """summary.json of one staged tray fit, only when it was fitted on exactly the staged files (run_fits' fitted_on.json sha1), else None."""
    d = Path(out) / 'tray_fit' / rec['name'] / opt
    if not (d / 'summary.json').exists() or not (d / 'fitted_on.json').exists():
        return None
    return json.loads((d / 'summary.json').read_text()) if json.loads((d / 'fitted_on.json').read_text()).get('sha1') == rec['sha1'][opt] else None


def tray_checks(out):
    """Tray checks of trays.json (thresholds: checks in the config): per evaluated clip the share of accepted samples on the tray floor and
    inside the tray footprint; robot-held clips the left camera tilt against the robot (median |difference| at the best lag) and the tray in the
    gripper (camera floor normal in the gripper frame against the resting box); and per slip onset the width of its bracket."""
    from common import check
    K, d = CFG['checks'], json.loads((Path(out) / 'trays.json').read_text())
    res = []
    for o in d['clips']:
        if o.get('analysis') != 'evaluated':
            res.append(check('tray clip evaluated', False, o.get('analysis'), 'a tray pose and accepted box samples', None, o['clip']))
            continue
        look = f"{o['folder']}/{CLIP_FILES['tray_plot']}"
        res.append(check('box samples on the tray floor and inside the tray', o['valid_share'] >= K['tray_valid_share'],
                         f"{100 * o['valid_share']:.0f}% of the accepted samples (on the floor {100 * o['on_floor_share']:.0f}%, inside {100 * o['inside_share']:.0f}%; "
                         f"{o['rejected_by_jump_test']} rows rejected by the jump test before)", f"at least {100 * K['tray_valid_share']:g}%", look, o['clip'], x=o['valid_share']))
        for c in o.get('camera_vs_robot', []):
            if c['view'] == 'left' and 'tilt_diff_at_best_lag_deg' in c:
                res.append(check('camera tray tilt against the robot (left)', c['tilt_diff_at_best_lag_deg']['median_abs'] <= K['tray_tilt_diff_deg'],
                                 f"median |difference| {c['tilt_diff_at_best_lag_deg']['median_abs']} deg at lag {c['best_lag_ms']} ms ({c['tilt_diff_deg']['median_abs']} deg at 0 ms)",
                                 f"at most {K['tray_tilt_diff_deg']:g} deg", look, o['clip'], x=c['tilt_diff_at_best_lag_deg']['median_abs']))
                res.append(check('tray stays put in the gripper', c['tray_in_gripper_deg']['p90'] <= K['tray_in_gripper_deg'],
                                 f"camera floor normal in the gripper frame {c['tray_in_gripper_deg']['median']} deg (p90 {c['tray_in_gripper_deg']['p90']}) from the resting-box normal; first / last third {c['tray_in_gripper_deg']['first_third']} / {c['tray_in_gripper_deg']['last_third']}",
                                 f"p90 at most {K['tray_in_gripper_deg']:g} deg", look, o['clip'], x=c['tray_in_gripper_deg']))
        for sl in o['slips']:
            w = sl['t'][1] - sl['t'][0]
            res.append(check('slip onset bracket', w <= K['tray_onset_bracket_s'], f"{w * 1000:.0f} ms at {sl['clock_s'][0]:.2f} s, mu_s {sl['mu_s']['mu_s']} +- {sl['mu_s']['total']}",
                             f"at most {1000 * K['tray_onset_bracket_s']:g} ms", look, o['clip'], unit='slips', x=w))
    return res


if __name__ == '__main__':   # container side only: python scripts/friction.py predict DIR
    if sys.argv[1:2] in (['predict'], ['forecast']):
        predict(sys.argv[2])
