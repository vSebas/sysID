"""Friction of the thrown object from the analysed clip series: observation files and fit configs for scripts/video_sysid.py, the fits (EKI and
CEM) in the SIMPLE container, the predictions (stop prediction and mid-slide test, container side too) and a simulator-free deceleration check
per throw.

Frames and units: world = robot base (z up), metres, seconds. Table frame (one per calibration): z = normal of the calibrated board plane, x = world
x projected on that plane, origin chosen so that resting object centres sit at half the real thickness of the resting face (box: 13 mm). Throw
observations are the depth-corrected, symmetry-resolved series of one camera, each pose at its row-time-shifted capture time: variant corr_left
(the left camera) and corr_right (the right camera); every fit is made for both, the right camera's as <fit>_right.

Outputs in one folder (pipeline.py friction --out DIR, under Perception/ so the container sees it): observations/hand_throws_<variant>.npz,
plan.json, configs/<fit>_<optimizer>.yaml, fits/<fit>/<optimizer>/ (video_sysid summary.json, fit.npz, per-throw files),
fits/predictions.json + predictions_<fit>_<variant>.npz (stop prediction, mid-slide test) and fits/series/<throw>_<fit>_<variant>.png
(reports.prediction_series).
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from common import CFG, CLIP_FILES, ROOT, VIEWS, path, rel, write_json, clip_file, object_of

F = CFG['friction']
G = F['model']['gravity_m_s2']
R_STOP_M = 0.003   # stopped = every later sample within 3 mm (horizontal) of the final position; the same rule for measured and simulated series
VARIANTS = {'corr_left': 'first_pass', 'corr_right': 'first_pass_right'}   # series variant (camera) -> name of its first-pass fit
BORDER_PX = 2   # a row counts as "on the image border" when the projected object comes within this of the edge


def positions_mode():
    """friction.positions: depth (the pose's own position; the default) or two_view (both cameras' lines of sight crossed; a check)."""
    mode = F.get('positions', 'depth')
    if mode not in ('depth', 'two_view'):
        raise SystemExit(f'friction.positions must be depth or two_view, not {mode!r}')
    return mode


def options():
    """The settings of the observations and the fit, for the record in plan.json (friction.observation: position_and_rotation = the registered
    rotation is fitted too, weight model.observation_weights.rotation_rad, the default; position_only = the rotation weight is switched off)."""
    return dict(positions=positions_mode(), observation=F['observation'], row_time_ms_per_row=F['row_time_ms_per_row'], row_time_reference_row=F['row_time_reference_row'],
                start_frames=start_frames())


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
    rolling shutter exposes the rows one after another, so the box's row is captured later than the frame's time stamp says."""
    rows = pixel_rows(C, cam, p)
    return np.where(np.isfinite(rows), t + F['row_time_ms_per_row'] * 1e-3 * (rows - F['row_time_reference_row']), t)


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
    """Positions without the depth (friction.positions two_view). First the surface position: each accepted pose's line of sight (camera centre
    through the pose centre) cut with the plane at the throw's resting height (board-plane normal through the median of the accepted rest rows):
    the depth only decides where along the ray the pose sat, the pixel decides the rest. Then, where both cameras see the object, the crossing (midpoint of the shortest segment) of this camera's line of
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
    """Rows of the fit window on which the projected real object touches the image border (within BORDER_PX) in camera cam."""
    m = C['methods'].get(f'FP-{cam[0].upper()}')
    if m is None:
        return None
    K, R, c = camera_geometry(C, cam)
    h = np.array(C['obj']['dimensions_m']) / 2
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    px = BORDER_PX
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
    (friction.row_time_ms_per_row) and, with friction.positions two_view, with the depth-free position; the fallback flags of
    two_view are kept on the clip."""
    cam = 'right' if variant == 'corr_right' else 'left'
    z = np.load(clip_file(C['o'], 'corrected', cam))
    P = z['poses_world']
    p, R, acc, t = P[:, :3, 3], P[:, :3, :3], z['accepted'].astype(bool), C['methods'][f'FP-{cam[0].upper()}']['t']
    if variant == 'corr_right':   # a repeated right capture (the same time as the row before) is the same image again: build() writes it as an invalid row (the
        C.setdefault('repeat_rows', {})[variant] = np.r_[False, np.diff(t) <= 1e-4]   # first row stays); the phases, windows and velocities still see the row
    t = shifted_times(C, cam, p, t)
    if positions_mode() == 'two_view':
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
        if positions_mode() == 'two_view' and rs_all:   # depth-free positions carry no height of their own (they sit on the throw's resting plane),
            face = int(np.abs(Rt[rs_all[0]][2, :]).argmax())            # so each throw rests at the real half thickness of its resting face in the table frame:
            zs = dims[face] / 2 - float(np.median(pt_[rs_all, 2]))      # the per-throw shift the depth-free tests applied ('z shift')
            pt_ = pt_ + np.r_[0.0, 0.0, zs]
        e = dict(clip=C['rec']['clip'], index=idx, source=C['run'], setting=C['rec']['setting'], date=C['rec']['date'],
                 calibration=(C['cal'] or '')[:8], slide_rows=int(sum(ph[k] == 'slide' for k in range(C['n']))), slide_plausible=len(sl), rest_plausible=len(rs_all))
        if zs is not None:
            e['z_shift_mm'] = round(zs * 1000, 2)
        start = next((k for k in sl if np.isfinite(V[k]).all() and np.isfinite(Wt[k]).all()), None)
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


def fit_config(cfg_path, npz, out, throws, optimizer, size, budget, obj):
    """One video_sysid config: model settings from configs/pipeline.yaml friction.model, the body of the object obj, paths relative to the
    config file. friction.observation position_and_rotation (the default) fits the registered rotation with model.observation_weights.rotation_rad;
    position_only switches the rotation weight off (1e6 rad). A cylinder (the can) is always fitted on positions only, whatever the setting:
    its spin about the axis is not observable and its orientation is written upright."""
    import yaml
    if F['observation'] not in ('position_only', 'position_and_rotation'):
        raise SystemExit(f"friction.observation must be position_only or position_and_rotation, not {F['observation']!r}")
    m = F['model']
    relto = lambda q: os.path.relpath(q, cfg_path.parent)
    opt = dict(optimizer=optimizer, max_evaluations=int(budget), seed=0, **{optimizer: {('ensemble_size' if optimizer == 'eki' else 'population_size'): int(size),
                                                                                            'initial_std': m['prior_std']}})
    dims, shape = sim_body(obj)
    ow = dict(m['observation_weights'])
    if F['observation'] == 'position_only' or shape:
        ow['rotation_rad'] = 1e6
    body = dict(dimensions_m=dims, mass_kg=F['mass_kg'], mass_status='user_weighed', mass_source=F['mass_source'], com='uniform_density_geometric_center')
    if shape:
        body.update(shape=shape, mass_kg=F['cylinder_mass_kg'], mass_status='assumed', mass_source='not weighed; a flat slide does not depend on it')
    cfg = dict(observations=relto(npz), output=relto(out),
               throws={th['clip']: dict(index=int(th['index']), frames=[int(th['window_rows'][0]), int(th['window_rows'][1]) + 1]) for th in throws},
               min_rows_per_throw=m['min_rows_per_throw'], box=body,
               gravity_m_s2=m['gravity_m_s2'], dt=m['dt'], contact_penetration_tolerance_m=m['contact_penetration_tolerance_m'], friction=m['friction'],
               initial_state=m['initial_state'], observation_weights=dict(position_m=ow['position_m'], rotation_rad=ow['rotation_rad']), optimizer=opt,
               parallel=dict(workers=int(F['workers'])), methods=m['methods'])
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def plan(clips, out):
    """Observation files of both variants, the fit plan (first pass: the recordings of friction.first_pass pooled per setting; second pass: one
    fit per entry of friction.second_pass, its throws not in the first pass) and one EKI and one CEM config per fit and camera (same data,
    bounds, start spread and budget; the EKI ensemble and the CEM elites both exceed the parameter count 1 + 12 throws). Writes plan.json."""
    out = Path(out)
    obj = run_object(clips)
    meta = dict(object=obj, variants={}, inputs={C['rec']['clip']: dict(depth=CLIP_FILES['depth_lag'], poses={m['cam']: rel(m['file']) for m in C['methods'].values()}) for C in clips})
    for variant in VARIANTS:
        rows, throws, frames = build(variant, clips)
        f = out / 'observations' / f'hand_throws_{variant}.npz'
        f.parent.mkdir(parents=True, exist_ok=True)
        write_npz(f, rows, obj)
        meta['variants'][variant] = dict(npz=rel(f), rows=len(rows), throws=throws, table_frames={c: dict(d_m=v['d'], table_minus_board_mm=v['table_minus_board_mm'],
                                         rest_samples=v['rest_samples'], basis=v['basis'].tolist(), origin=v['origin'].tolist()) for c, v in frames.items()})
    main = {th['clip']: th for th in meta['variants']['corr_left']['throws']}
    p = dict(first_pass=dict(train=[], excluded=[]), second_pass={})
    for setting, groups in F['first_pass'].items():
        for g in groups:
            mine = [th for th in main.values() if th['setting'] == setting and th['source'].startswith(g)]
            p['first_pass']['train'] += [th['clip'] for th in sorted(mine, key=lambda th: (th['slide_plausible'], th['clip'])) if th['usable']]
            p['first_pass']['excluded'] += [th['clip'] for th in mine if not th['usable']]
    for g in F['second_pass']:
        us = [th['clip'] for th in main.values() if th['source'].startswith(g) and th['usable'] and th['clip'] not in p['first_pass']['train']]
        if us:
            p['second_pass'][g] = us
    listed = [g for groups in F['first_pass'].values() for g in groups] + list(F['second_pass'])
    for src in sorted({th['source'] for th in main.values() if not any(th['source'].startswith(g) for g in listed)}):   # a recording the config does not list: its own fit
        us = [th['clip'] for th in main.values() if th['source'] == src and th['usable']]
        if us:
            p['second_pass'][src] = us
    meta['plan'], meta['configs'] = p, {}
    cylinder = bool(sim_body(obj)[1])
    observation = 'position_only (cylinder: the spin about the axis is not observable)' if cylinder else F['observation']
    for opt in ('eki', 'cem'):
        jobs = [('first_pass', p['first_pass']['train'])] + [('second_' + g.replace('/', '_'), cl) for g, cl in p['second_pass'].items()]
        for name, names in jobs:
            for variant in VARIANTS:
                fit = name if variant == 'corr_left' else name + '_right'
                ths = [th for th in meta['variants'][variant]['throws'] if th['clip'] in names and 'window_rows' in th]   # a variant without a window for a train throw (no slide start in its series) leaves it out
                if not ths:
                    continue
                dim = 1 + 12 * len(ths)
                ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
                pop = int(32 * np.ceil(4 * (dim + 1) / 32))
                budget = int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))
                size = ens if opt == 'eki' else pop
                c = out / 'configs' / f'{fit}_{opt}.yaml'
                fit_config(c, out / 'observations' / f'hand_throws_{variant}.npz', out / 'fits' / fit / opt, ths, opt, size, budget, obj)
                meta['configs'][f'{fit}_{opt}'] = dict(config=rel(c), throws=len(ths), parameters=dim, population=size, budget=budget, variant=variant, observation=observation)
    if cylinder and meta['configs']:
        print(f"NOTE {obj['name']}: a cylinder, fitted on positions only whatever friction.observation says (its spin about the axis is not observable): "
              f"{', '.join(sorted({k.rsplit('_', 1)[0] for k in meta['configs']}))}", flush=True)
    meta['options'] = options()
    write_json(out / 'plan.json', meta)
    return meta


# --------------------------------------------------------------------------------------------------------------------- SIMPLE container
def in_simple(cmd, timeout):
    """Run a shell command in the SIMPLE container from Perception/, killed with its whole process group (residual workers included) after timeout
    seconds. Starts the container if needed and stops it again if it started it."""
    from common import CFG as C_
    name, ws = C_['containers']['simple'], C_['containers']['workspace']
    from common import machine_command
    host = machine_command('simple_command')
    if host:   # a machine without docker (configs/machines.yaml): one container process per command (udocker), killed with its process group
        import signal
        pre = ''
        if os.environ.get('PERCEPTION_CONFIG'):
            c = Path(os.environ['PERCEPTION_CONFIG']).resolve()
            pre = f'export PERCEPTION_CONFIG={ws}/{c.relative_to(ROOT)}; ' if c.is_relative_to(ROOT) else f'export PERCEPTION_CONFIG={c}; '
        p = subprocess.Popen([*host, f'cd {ws} && {pre}{cmd}'], start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as e:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            if isinstance(e, KeyboardInterrupt):
                raise
            return 137
    running = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name], capture_output=True, text=True).stdout.strip() == 'true'
    if not running:
        subprocess.run(['docker', 'start', name], check=True, capture_output=True)
    env = []
    if os.environ.get('PERCEPTION_CONFIG'):   # the container-side predict step reads the same config as the host; a path under Perception/ is translated to the mount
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
    """The fits of a friction folder: the configs plan.json lists; stale configs left in configs/ by an earlier plan are never fitted."""
    out = Path(out)
    plan_ = json.loads((out / 'plan.json').read_text()) if (out / 'plan.json').exists() else {}
    return list(plan_.get('configs', {}))


def default_fits(out):
    """The fits made when none is named: those of the optimizers in friction.fit_optimizers (EKI). The plan also writes a CEM config for
    every fit, fitted only when named (--fits <fit>_cem), as a cross-check of the search."""
    return [n for n in fit_names(out) if n.rsplit('_', 1)[-1] in F['fit_optimizers']]


def sha1_of(*files):
    h = hashlib.sha1()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def run_fits(out, names):
    """Fit every named config (configs/<name>.yaml) with video_sysid.py fit, one after the other; after each, fitted_on.json in its output
    folder records the sha1 of the config and its observation file at fit time. A name that is
    not one of fit_names (a config the current plan did not produce) is refused."""
    import yaml
    allowed = set(fit_names(out))
    for n in names:
        if n not in allowed:
            print('SKIP', n, '(not a config of the current plan.json: stale)', flush=True)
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
    """Friction checks of every fit in DIR/fits (thresholds: checks in the config; a
    WARNING when there was no fit to check): each throw's fit error (position and rotation RMS; with friction.observation position_only the
    rotation is not fitted, so it warns); EKI against CEM on the same throws, both the friction and the final cost (both report the best
    candidate of the same whitened cost, so the clearly higher cost is a search that did not get as far, and its result is the one to distrust);
    each fit's friction against the plain deceleration estimate of its throws (median decel_mu of plan.json: constant deceleration fitted to
    the measured positions, no simulator); the left against the right
    camera; the object inside the image on the fit window; two_view rows that fell back to the surface position; the largest row-time shift;
    and from the predictions the leave-one-out stop error and the mid-slide stop error."""
    from common import check
    K, out = CFG['checks'], Path(out)
    plan = json.loads((out / 'plan.json').read_text()) if (out / 'plan.json').exists() else {}
    fits, where = {}, {}
    for f in sorted((out / 'fits').glob('*/*/summary.json')):
        fits.setdefault(f.parent.parent.name, {})[f.parent.name] = json.loads(f.read_text())
        where[f.parent.parent.name] = f.parent.parent
    res = [] if fits else [check('fits checked', False, f'no fit summary in {rel(out / "fits")}', 'at least one fit', rel(out), None, 'fits')]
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
            th = {t['clip']: t for t in plan['variants'][plan['configs'][f'{name}_{opt}']['variant']]['throws']} if f'{name}_{opt}' in plan.get('configs', {}) else {}
            dec = [th[t['name']]['decel_mu'] for t in s['throws'] if th.get(t['name'], {}).get('decel_mu') is not None]
            md = float(np.median(dec)) if dec else None
            res.append(check('fitted friction against the plain deceleration estimate', md is None or abs(s['friction'] - md) <= K['fit_vs_deceleration'],
                             (f"fit {s['friction']:.3f}, deceleration estimate {md:.3f} (" + (f'median of {len(dec)} throws)' if len(dec) > 1 else 'one throw)'))
                             if dec else 'not checked (no deceleration estimate in plan.json)',
                             f"at most {K['fit_vs_deceleration']:g} apart", f"{rel(out / 'plan.json')} (decel_mu per throw) and {rel(where[name] / opt)}",
                             f'{name}/{opt}', 'fits', x=None if md is None else round(s['friction'] - md, 4)))
        r = fits.get(name + '_right', {})
        for opt in ('eki', 'cem'):
            if opt in by and opt in r:
                d = by[opt]['friction'] - r[opt]['friction']
                res.append(check('left and right camera frictions agree', abs(d) <= K['cameras_friction_difference'],
                                 f"left {by[opt]['friction']:.3f}, right {r[opt]['friction']:.3f} (left minus right {d:+.3f})", f"within {K['cameras_friction_difference']:g} of each other",
                                 rel(where[name]), f'{name}/{opt}', 'fits', x=round(d, 4)))
    look = rel(out / 'plan.json')
    opts = plan.get('options', {})
    pl = plan.get('plan', {})
    fitted = set(pl.get('first_pass', {}).get('train', [])) | {c for cl in pl.get('second_pass', {}).values() for c in cl}   # the throws the fits use
    ths = [th for v in plan.get('variants', {}).values() for th in v['throws'] if th.get('usable') and th['clip'] in fitted]
    if ths:
        bad = [(th['clip'], th['border_rows']) for th in ths if any((n or 0) > K['border_rows'] for n in (th.get('border_rows') or {}).values())]
        res.append(check('object inside the image on the fit window', not bad, f"{len(bad)} usable throw-variants with border rows" + (': ' + ', '.join(f'{c} {b}' for c, b in bad[:3]) if bad else ''),
                         f"at most {K['border_rows']} rows touching the border per camera", look, None, 'throws', x=len(bad)))
    if opts.get('positions') == 'two_view':
        sh = [th['two_view_fallback_rows'] / max(1, th['window_accepted']) for th in ths if 'two_view_fallback_rows' in th]
        res.append(check('two-view rows with both cameras', not sh or max(sh) <= K['two_view_fallback_share'], f"largest share of window rows that fell back to the surface position {max(sh):.2f}" if sh else 'no throws',
                         f"at most {K['two_view_fallback_share']:g}", look, None, 'throws', x=max(sh) if sh else None))
    if opts:
        shift = abs(opts['row_time_ms_per_row']) * max(abs(479 - opts['row_time_reference_row']), opts['row_time_reference_row'])
        res.append(check('row-time correction applied', shift <= K['row_time_shift_ms'], f"{opts['row_time_ms_per_row']} ms per row about row {opts['row_time_reference_row']}: up to {shift:.1f} ms of shift",
                         f"a measured value, shifts under {K['row_time_shift_ms']:g} ms", look, None, 'stage', x=shift))
    pj = out / 'fits' / 'predictions.json'
    if pj.exists():
        for key, r in json.loads(pj.read_text()).items():
            if not isinstance(r, dict) or 'stop_prediction' not in r:
                continue
            s = r['stop_prediction']['summary']
            if s:
                res.append(check('stop prediction (leave one throw out)', s['mean_abs_pct'] <= K['heldout_travel_pct'],
                                 f"{s['n']} throws: median {s['median_pct']:+.1f} %, mean |error| {s['mean_abs_pct']:.1f} % of the slide distance ({s['start_frames']} start frames)",
                                 f"mean |error| at most {K['heldout_travel_pct']:g} %", rel(pj), key, 'fits', x=s['mean_abs_pct']))
            s = r['mid_slide']['summary']
            if s and s.get('n'):
                res.append(check('mid-slide test (start half way, frames up to the split only)', s['mean_abs_pct'] <= K['mid_slide_pct'],
                                 f"{s['n']} throws: median {s['median_pct']:+.1f} %, mean |error| {s['mean_abs_pct']:.1f} % of the remaining distance, path rms median {s['path_rms_median_mm']:.1f} mm",
                                 f"mean |error| at most {K['mid_slide_pct']:g} %", rel(pj), key, 'fits', x=s['mean_abs_pct']))
    return res


# --------------------------------------------------------------------------------------------------------------------- predictions (container side)
ARRAYS = ('times_obs', 'p_obs', 'q_obs', 'err_m', 'err_xy_m', 'rot_err_deg', 't_sim', 'p_sim', 'q_sim', 'v_sim', 'w_sim', 'p_sim_at_obs', 'q_sim_at_obs')


def start_frames():
    """forecast.start_frames: the first n accepted slide frames the start speed is fitted over."""
    return int(F['forecast']['start_frames'])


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
    grid first, so that a local minimum does not catch the search), used by the leave-one-throw-out predictions. When the fit config fits the
    rotation (observation_weights.rotation_rad below 1e5: friction.observation position_and_rotation), the rotation error enters with the fit's
    own weights, |dp_xy|^2 + (position_m / rotation_rad)^2 |rotvec|^2 per row; with the rotation weight off the cost is the position error alone."""
    from scipy.optimize import minimize_scalar
    st, _, _ = measured_start(V, cfg, th)
    lo, hi = cfg['friction']['bounds']
    obs = th['positions'][:, :2]
    w = cfg['observation_weights']
    rot = w['rotation_rad'] < 1e5
    Q = V.Rotation.from_quat(th['quaternions'])

    def cost(mu):
        times, qs = V.rollout(cfg, mu, st, th['times'][-1] + 0.2)
        p, R = V.sample(times, qs, th['times'])
        c = float(np.mean(np.sum((p[:, :2] - obs) ** 2, 1)))
        if rot:
            c += float(np.mean(np.sum((R.inv() * Q).as_rotvec() ** 2, 1))) * (w['position_m'] / w['rotation_rad']) ** 2
        return c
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
    """Inside the SIMPLE container: the stop prediction and the mid-slide test of the training throws of every EKI fit (predictions). Writes
    fits/predictions.json (keyed <fit>|<variant>) and fits/predictions_<fit>_<variant>.npz (the series behind reports.prediction_series)."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import video_sysid as V
    out, res = Path(out), {}
    plan = json.loads((out / 'plan.json').read_text())
    for name, c in plan['configs'].items():
        if not name.endswith('_eki'):
            continue
        fitname, variant = name[:-4], c['variant']
        key = f'{fitname}|{variant}'
        if not (out / 'fits' / fitname / 'eki' / 'summary.json').exists():
            res[key] = dict(status='not evaluated (no EKI fit)')
            continue
        r_, arrays = predictions(V, out, fitname, plan)
        print(f"PREDICTIONS {key}: stop {r_['stop_prediction']['summary']}, mid-slide {r_['mid_slide']['summary']}, not evaluated {list(r_['not_evaluated'])}", flush=True)
        np.savez_compressed(out / 'fits' / f'predictions_{fitname}_{variant}.npz', **arrays)
        res[key] = r_
    write_json(out / 'fits' / 'predictions.json', res)


if __name__ == '__main__':   # container side only: python scripts/friction.py predict DIR
    if sys.argv[1:2] == ['predict']:
        predict(sys.argv[2])
