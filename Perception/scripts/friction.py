"""Friction of the butter box from the analysed clip series: observation files and fit configs for scripts/video_sysid.py, the fits (EKI and CEM)
in the SIMPLE container, held-out forecasts, a simulator-free deceleration check per throw, and the box on the tray held by the robot.

Frames and units: world = robot base (z up), metres, seconds. Table frame (one per calibration): z = normal of the calibrated board plane, x = world
x projected on that plane, origin chosen so that resting box centres sit at half the real box thickness (13 mm). Throw observations are the
depth-corrected, symmetry-resolved left-camera series (variant corr_left; uncorr_left and fused left+right are comparisons). Tray frame: floor
plane under the box, from the box resting on the tray at the clip start, moved with the recorded end-effector pose.

Outputs in one folder (pipeline.py friction --out DIR, under Perception/ so the container sees it): observations/hand_throws_<variant>.npz,
plan.json, configs/<fit>_<optimizer>.yaml, fits/<fit>/<optimizer>/ (video_sysid summary.json, fit.npz, per-throw files),
fits/predictions.json + predictions_<variant>.npz, trays.json, tray_fit/<slide>.npz + staged.json + tray_fit/<slide>/<optimizer>/.
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from common import CFG, ROOT, VIEWS, path, rel, write_json, d2_resolve, summary, clip_file

F = CFG['friction']
G = F['model']['gravity_m_s2']
REAL = np.array(CFG['assets']['box_dimensions_m'])
R_STOP_M = 0.003   # stopped = every later sample within 3 mm (horizontal) of the final position; the same rule for measured and simulated series
FITS_OF_VARIANT = {'corr_left': 'first_pass', 'uncorr_left': 'first_pass_uncorr_left', 'fused': 'first_pass_fused'}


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
    """(positions [n,3], rotations [n,3,3], accepted [n], times [n]) in the world frame: the left camera (corr_left / uncorr_left) or the fused
    left+right corrected series (mean position, chordal mean rotation after putting the right rotation on the left one's D2 branch, mean time)."""
    zl = np.load(clip_file(C['o'], 'corrected', 'left'))
    t = C['methods']['FP-L']['t']
    if variant == 'corr_left':
        return zl['poses_world'][:, :3, 3], zl['poses_world'][:, :3, :3], zl['accepted'].astype(bool), t
    if variant == 'uncorr_left':
        raw = np.load(clip_file(C['o'], 'resolved', 'left'))
        return raw['poses_world_resolved'][:, :3, 3], raw['poses_world_resolved'][:, :3, :3], raw['accepted'].astype(bool), t
    zr = np.load(clip_file(C['o'], 'corrected', 'right'))
    acc = zl['accepted'].astype(bool) & zr['accepted'].astype(bool)
    p = 0.5 * (zl['poses_world'][:, :3, 3] + zr['poses_world'][:, :3, 3])
    R = zl['poses_world'][:, :3, :3].copy()
    for k in np.flatnonzero(acc):
        U, _, Vt = np.linalg.svd(zl['poses_world'][k][:3, :3] + d2_resolve(zr['poses_world'][k][:3, :3], zl['poses_world'][k][:3, :3])[0])
        R[k] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return p, R, acc, 0.5 * (t + C['methods']['FP-R']['t'])


def lowest_vertex(p, R):
    """Height (m) of the lowest corner of the real box at centre p, rotation R."""
    h = REAL / 2
    c = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return float((c @ R.T + p)[:, 2].min())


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
    last slide sample; the start velocities come from the local fits (initial_*_velocity_table, read by video_sysid)."""
    from scipy.spatial.transform import Rotation
    from series import board_plane, segments, local_fit
    planes, data = {}, {}
    for C in clips:
        if C['run'] not in planes:
            planes[C['run']] = board_plane(path(CFG['paths']['data']) / C['run'])
        data[C['rec']['clip']] = observation_series(C, variant)
    frames = {}
    for cal in sorted({(C['cal'] or '')[:8] for C in clips}):
        cs = [C for C in clips if (C['cal'] or '')[:8] == cal]
        pl = planes[cs[0]['run']]
        nrm = np.asarray(pl['normal'], float)
        vals = []
        for C in cs:
            p, R, acc, t = data[C['rec']['clip']]
            vals += [float(nrm @ p[k] - REAL[int(np.abs(nrm @ R[k]).argmax())] / 2) for k in range(C['n']) if C['phase'][k] == 'rest' and acc[k]]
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
        seg = segments(acc, C['phase'], C['gap']['left'])
        _, v5 = local_fit(t, pt_, seg, 5, 2)
        _, v3 = local_fit(t, pt_, seg, 3, 1)
        V = np.where(np.isfinite(v5[:, :1]), v5, v3)
        Wt = rot_velocity(t, Rt, seg)
        ph = C['phase']
        sl = [k for k in range(C['n']) if ph[k] == 'slide' and acc[k]]
        rs_all = [k for k in range(C['n']) if ph[k] == 'rest' and acc[k]]
        e = dict(clip=C['rec']['clip'], index=idx, source=C['run'], group=group_of(C['run']), setting=C['rec']['setting'], date=C['rec']['date'],
                 calibration=(C['cal'] or '')[:8], slide_rows=int(sum(ph[k] == 'slide' for k in range(C['n']))), slide_plausible=len(sl), rest_plausible=len(rs_all))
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
                     start_lowest_vertex_mm=round(lowest_vertex(pt_[start], Rt[start]) * 1000, 1))
            ks = [k for k in win if acc[k]]
            if len(ks) >= 4:
                e.update(coulomb_fit(t[ks] - t[start], pt_[ks, :2], V[start][:2]))
            for k in win:
                rows.append((idx, int(C['rows'][k]), float(t[k]), bool(acc[k]), True, pt_[k], Rotation.from_matrix(Rt[k]).as_quat(),
                             V[k] if k == start else np.full(3, np.nan), Wt[k] if k == start else np.full(3, np.nan)))
        throws.append(e)
    return rows, throws, frames


def write_npz(p, rows):
    """Observation file in the format of scripts/video_sysid.py (static table support)."""
    col = lambda i: np.array([r[i] for r in rows])
    np.savez_compressed(p, box_dimensions_m=REAL, com_assumption=np.array('uniform_density_geometric_center'), throw_index=col(0), frame_ids=col(1),
                        capture_times_seconds=col(2), valid_pose=col(3), post_release_candidate=col(4), fit_eligible=np.ones(len(rows), bool),
                        positions_table_com=col(5), orientations_table=col(6), initial_linear_velocity_table=col(7), initial_angular_velocity_table=col(8),
                        support_kind=np.array('static_table'))


def fit_config(cfg_path, npz, out, throws, optimizer, size, budget, workers, support=None, min_rows=None):
    """One video_sysid config: model settings from configs/pipeline.yaml friction.model, paths relative to the config file."""
    import yaml
    m = F['model']
    relto = lambda q: os.path.relpath(q, cfg_path.parent)
    opt = dict(optimizer=optimizer, max_evaluations=int(budget), seed=0, **{optimizer: {('ensemble_size' if optimizer == 'eki' else 'population_size'): int(size),
                                                                                            'initial_std': m['prior_std']}})
    cfg = dict(observations=relto(npz), output=relto(out), sysid_scripts=relto(path(CFG['paths']['sysid_scripts'])),
               throws={th['clip']: dict(index=int(th['index']), frames=[int(th['window_rows'][0]), int(th['window_rows'][1]) + 1]) for th in throws},
               min_rows_per_throw=min_rows or m['min_rows_per_throw'],
               box=dict(dimensions_m=REAL.tolist(), mass_kg=F['mass_kg'], mass_status='user_weighed', mass_source=F['mass_source'], com='uniform_density_geometric_center'),
               gravity_m_s2=m['gravity_m_s2'], dt=m['dt'], contact_penetration_tolerance_m=m['contact_penetration_tolerance_m'], friction=m['friction'],
               initial_state=m['initial_state'], observation_weights=m['observation_weights'], optimizer=opt, parallel=dict(workers=int(workers), reserve_cpus=2),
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
    meta = dict(variants={})
    for variant in F['variants']:
        rows, throws, frames = build(variant, clips)
        f = out / 'observations' / f'hand_throws_{variant}.npz'
        f.parent.mkdir(parents=True, exist_ok=True)
        write_npz(f, rows)
        meta['variants'][variant] = dict(npz=rel(f), rows=len(rows), throws=throws, table_frames={c: dict(d_m=v['d'], table_minus_board_mm=v['table_minus_board_mm'],
                                         rest_samples=v['rest_samples'], basis=v['basis'].tolist(), origin=v['origin'].tolist()) for c, v in frames.items()})
    main = {th['clip']: th for th in meta['variants']['corr_left']['throws']}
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
    for opt in ('eki', 'cem'):
        jobs = [('first_pass', 'corr_left', p['first_pass']['train'])] + [('second_' + g.replace('/', '_'), 'corr_left', cl) for g, cl in p['second_pass'].items()]
        jobs += [(FITS_OF_VARIANT[v], v, p['first_pass']['train']) for v in F['variants'] if v != 'corr_left']
        for name, variant, names in jobs:
            ths = [th for th in meta['variants'][variant]['throws'] if th['clip'] in names]
            dim = 1 + 12 * len(ths)
            ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
            pop = int(32 * np.ceil(4 * (dim + 1) / 32))
            budget = int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))
            size = ens if opt == 'eki' else pop
            c = out / 'configs' / f'{name}_{opt}.yaml'
            fit_config(c, out / 'observations' / f'hand_throws_{variant}.npz', out / 'fits' / name / opt, ths, opt, size, budget, F['workers'])
            meta['configs'][f'{name}_{opt}'] = dict(config=rel(c), throws=len(ths), parameters=dim, population=size, budget=budget, variant=variant)
    for variant in F['variants']:
        ths = [th for th in meta['variants'][variant]['throws'] if th['clip'] in F['holdouts'] and 'window_rows' in th]
        fit_config(out / 'configs' / f'holdout_{variant}.yaml', out / 'observations' / f'hand_throws_{variant}.npz', out / 'fits' / 'holdout' / variant, ths, 'eki', 64, 64,
                   F['workers'])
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
    try:
        return subprocess.run(['docker', 'exec', name, 'timeout', '-s', 'KILL', str(int(timeout)), 'bash', '-c', f'cd {ws} && {cmd}']).returncode
    except KeyboardInterrupt:
        subprocess.run(['docker', 'exec', name, 'bash', '-c', f"for p in $(pgrep -f '{cmd[:60]}'); do kill -KILL -- -$(ps -o pgid= -p $p | tr -d ' '); done"],
                       capture_output=True)
        raise
    finally:
        if not running:
            subprocess.run(['docker', 'stop', name], capture_output=True)


def run_fits(out, names):
    """Fit every named config (configs/<name>.yaml) with video_sysid.py fit, one after the other."""
    for n in names:
        rc = in_simple(f'python scripts/video_sysid.py fit {rel(Path(out) / "configs" / (n + ".yaml"))}', F['fit_timeout_s'])
        print('FIT', n, 'exit', rc, flush=True)


def fit_checks(out):
    """Friction checks of every fit in DIR/fits (thresholds: checks in the config): each throw's fit error (position and rotation RMS); EKI
    against CEM on the same throws, both the friction and the final cost (both report the best candidate of the same whitened cost, so the
    clearly higher cost is a search that did not get as far, and its result is the one to distrust); and each fit's friction against the plain
    deceleration estimate of its throws (median decel_mu of plan.json: constant deceleration fitted to the measured positions, no simulator)."""
    from common import check
    K, out = CFG['checks'], Path(out)
    plan = json.loads((out / 'plan.json').read_text()) if (out / 'plan.json').exists() else {}
    fits = {}
    for f in sorted((out / 'fits').glob('*/*/summary.json')):
        fits.setdefault(f.parent.parent.name, {})[f.parent.name] = json.loads(f.read_text())
    res = []
    for name, by in fits.items():
        for opt, s in sorted(by.items()):
            rms = {t['name']: (t['rms_position_m'] * 1000, t['rms_rotation_deg']) for t in s['throws']}
            bad = sorted((v for v in rms.items() if v[1][0] > K['fit_rms_position_mm'] or v[1][1] > K['fit_rms_rotation_deg']), key=lambda v: -v[1][0])
            show = bad[:3] if len(rms) > 1 else list(rms.items())
            res.append(check('fit error per throw (RMS)', not bad, (f'{len(bad)} of {len(rms)} throws above it' + (': ' if bad else '') if len(rms) > 1 else '')
                             + ', '.join(f'{c} {mm:.1f} mm {deg:.1f} deg' for c, (mm, deg) in show) + (', ...' if len(bad) > 3 else ''),
                             f"at most {K['fit_rms_position_mm']:g} mm and {K['fit_rms_rotation_deg']:g} deg per throw",
                             rel(out / 'fits' / name / opt) + '/<throw>_fit.png', f'{name}/{opt}', 'fits', x={c: [round(a, 2), round(b, 2)] for c, (a, b) in rms.items()}))
        if 'eki' in by and 'cem' in by:
            e, c = by['eki'], by['cem']
            dmu, (hi, lo) = abs(e['friction'] - c['friction']), (('cem', 'eki') if c['cost'] > e['cost'] else ('eki', 'cem'))
            ratio = by[hi]['cost'] / by[lo]['cost']
            res.append(check('EKI and CEM friction agree', dmu <= K['eki_cem_friction_difference'], f"EKI {e['friction']:.3f}, CEM {c['friction']:.3f} (difference {dmu:.3f})",
                             f"at most {K['eki_cem_friction_difference']:g} apart", rel(out / 'fits' / name), name, 'fits', x=round(dmu, 4)))
            ok = ratio <= K['eki_cem_cost_ratio']
            res.append(check('EKI and CEM final cost', ok, f"EKI {e['cost']:.1f}, CEM {c['cost']:.1f}: {hi.upper()} {ratio:.1f}x higher"
                             + ('' if ok else f"; the {hi.upper()} search did not get as close as {lo.upper()}: trust {lo.upper()} ({by[lo]['friction']:.3f}), "
                                              f"distrust {hi.upper()} ({by[hi]['friction']:.3f})"),
                             f"within {K['eki_cem_cost_ratio']:g}x of each other; both report the best candidate of the same cost", rel(out / 'fits' / name), name, 'fits',
                             x=round(ratio, 3)))
        for opt, s in sorted(by.items()):
            th = {t['clip']: t for t in plan['variants'][plan['configs'][f'{name}_{opt}']['variant']]['throws']} if f'{name}_{opt}' in plan.get('configs', {}) else {}
            dec = [th[t['name']]['decel_mu'] for t in s['throws'] if th.get(t['name'], {}).get('decel_mu') is not None]
            md = float(np.median(dec)) if dec else None
            res.append(check('fitted friction against the plain deceleration estimate', md is None or abs(s['friction'] - md) <= K['fit_vs_deceleration'],
                             (f"fit {s['friction']:.3f}, deceleration estimate {md:.3f} (" + (f'median of {len(dec)} throws)' if len(dec) > 1 else 'one throw)'))
                             if dec else 'not checked (no deceleration estimate in plan.json)',
                             f"at most {K['fit_vs_deceleration']:g} apart", f"{rel(out / 'plan.json')} (decel_mu per throw) and {rel(out / 'fits' / name / opt)}",
                             f'{name}/{opt}', 'fits', x=None if md is None else round(s['friction'] - md, 4)))
    return res


# --------------------------------------------------------------------------------------------------------------------- forecasts (container side)
def stop_of(t, xy, final):
    d = np.linalg.norm(xy - final, axis=1)
    out = np.flatnonzero(d >= R_STOP_M)
    return float(t[min(0 if not len(out) else out[-1] + 1, len(t) - 1)])


def simulate(V, cfg, mu, state, th, extra_s=1.0):
    """Rollout past the observed window (to see the simulated stop), sampled at the capture times; table frame; errors in mm, deg, s."""
    times, qs = V.rollout(cfg, mu, state, th['times'][-1] + extra_s)
    p, R = V.sample(times, qs, th['times'])
    dr = (R.inv() * V.Rotation.from_quat(th['quaternions'])).as_rotvec()
    obs = th['positions']
    rest = obs[-5:, :2].mean(0)   # the window ends rest_kept_s after the last slide row: its last samples are at rest
    t_obs, t_sim = stop_of(th['times'], obs[:, :2], rest), stop_of(times, qs[:, :2], qs[-1, :2])
    err = np.linalg.norm(p - obs, axis=1)
    rot = np.degrees(np.linalg.norm(dr, axis=1))
    return dict(times_obs=th['times'], err_m=err, err_xy_m=np.linalg.norm(p[:, :2] - obs[:, :2], axis=1), rot_err_deg=rot, t_sim=times[::5], p_sim=qs[::5, :3], p_obs=obs,
                metrics=dict(rms_position_mm=round(float(np.sqrt(np.mean(err ** 2))) * 1000, 2), max_position_mm=round(float(err.max()) * 1000, 2),
                             rms_rotation_deg=round(float(np.sqrt(np.mean(rot ** 2))), 2), stop_position_error_mm=round(float(np.linalg.norm(qs[-1, :2] - rest)) * 1000, 2),
                             stop_time_obs_s=round(t_obs, 3), stop_time_sim_s=round(t_sim, 3), stop_time_error_s=round(t_sim - t_obs, 3),
                             travel_obs_mm=round(float(np.linalg.norm(rest - obs[0, :2])) * 1000, 1),
                             travel_sim_mm=round(float(np.linalg.norm(qs[-1, :2] - state['position'][:2])) * 1000, 1),
                             sim_still_moving_at_end=bool(np.linalg.norm(qs[-1, :2] - qs[-50, :2]) > 1e-4)))


def measured_start(V, cfg, th):
    """Start state of a throw as measured (first plausible slide sample, local-fit velocities), lifted out of the table if a corner lies below it."""
    g = V.initial_guess(th)
    lv = V.lowest_vertex_z(g['position'], g['quaternion'], cfg['box']['dimensions_m'])
    return dict(g, position=g['position'] + np.r_[0, 0, max(0., -lv)]), max(0., -lv), g


def forecast(out):
    """Inside the SIMPLE container: (1) held-out throws of each variant forecast from their measured start with each fitted friction, no retuning;
    (2) training throws forecast the same way (diagnostic) and re-simulated from their FITTED states past the window. Writes
    fits/predictions_<variant>.npz and fits/predictions.json."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import video_sysid as V
    out, res = Path(out), {}
    for variant, fitname in FITS_OF_VARIANT.items():
        hc = out / 'configs' / f'holdout_{variant}.yaml'
        fits = {o: out / 'fits' / fitname / o / 'summary.json' for o in ('eki', 'cem')}
        if not hc.exists() or not all(f.exists() for f in fits.values()):
            res[variant] = dict(status='not evaluated (fit or held-out config missing)')
            continue
        cfg = V.load_config(str(hc))
        mus = {o: json.loads(f.read_text())['friction'] for o, f in fits.items()}
        arrays, r_ = {}, dict(frictions=mus, holdout={}, train={}, train_from_measured_start={})
        for th in V.load_throws(cfg):
            st, lift, _ = measured_start(V, cfg, th)
            r_['holdout'][th['name']] = dict(start_lift_mm=round(lift * 1000, 2), rows=int(th['rows']), duration_s=round(float(th['times'][-1]), 3))
            for o, mu in mus.items():
                s = simulate(V, cfg, mu, st, th)
                r_['holdout'][th['name']][o] = s['metrics']
                for k in ('times_obs', 'err_m', 'err_xy_m', 'rot_err_deg', 't_sim', 'p_sim', 'p_obs'):
                    arrays[f'holdout/{th["name"]}/{o}/{k}'] = s[k]
        for o in ('eki', 'cem'):
            c2 = V.load_config(str(out / 'configs' / f'{fitname}_{o}.yaml'))
            summ = json.loads(fits[o].read_text())
            states = {t['name']: t['initial_state'] for t in summ['throws']}
            for th in V.load_throws(c2):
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
        np.savez_compressed(out / 'fits' / f'predictions_{variant}.npz', **arrays)
        res[variant] = r_
    write_json(out / 'fits' / 'predictions.json', res)


# --------------------------------------------------------------------------------------------------------------------- tray held by the robot
def ee_at(source, t):
    """base_from_ee of the recorded robot state (obs/ee_matrix, libfranka O_T_EE from the measured joint positions) at the camera capture times:
    robot hardware clock mapped to the host clock by a linear fit to robot_read_time, zero = the first trajectory row's step_start. Position
    linear, rotation slerp; also the gripper state and the end-effector acceleration (m/s^2, finite differences)."""
    import h5py
    from scipy.spatial.transform import Rotation, Slerp
    with h5py.File(path(CFG['paths']['data']) / source / 'trajectory.hdf5', 'r') as f:
        ss, rr, thw = f['timestamps/step_start'][:], f['timestamps/robot_read_time'][:], f['timestamps/robot_hw_seconds'][:]
        E, grasp = f['obs/ee_matrix'][:].reshape(-1, 4, 4), f['obs/gripper_is_grasped'][:].astype(float)
    keep = np.r_[True, np.diff(thw) > 0]
    c = np.polyfit(thw[keep], rr[keep], 1)
    te, Ek = np.polyval(c, thw[keep]) - ss[0], E[keep]
    tq = np.clip(t, te[0], te[-1])
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Slerp(te, Rotation.from_matrix(Ek[:, :3, :3]))(tq).as_matrix()
    T[:, :3, 3] = np.column_stack([np.interp(tq, te, Ek[:, i, 3]) for i in range(3)])
    a = np.gradient(np.gradient(Ek[:, :3, 3], te, axis=0), te, axis=0)
    return T, dict(grasp=np.interp(tq, te, grasp[keep]), ee_acc=np.column_stack([np.interp(tq, te, a[:, i]) for i in range(3)]),
                   clock_jitter_ms=round(float(np.abs(rr[keep] - np.polyval(c, thw[keep])).max() * 1000), 2), in_log=(t >= te[0]) & (t <= te[-1]))


def floor_frame(Tee, Pw, ks):
    """ee_from_floor (4x4): floor normal = the box axis closest to vertical over the reference samples ks (box resting on the tray), origin =
    the point under the box centre on the floor, x = floor-plane projection of the gripper x axis."""
    rel_ = np.einsum('nji,nj->ni', Tee[:, :3, :3], Pw[:, :3, 3] - Tee[:, :3, 3])
    Rrel = np.einsum('nji,njk->nik', Tee[:, :3, :3], Pw[:, :3, :3])
    ax = int(np.median([np.abs(Pw[k][:3, :3][2, :]).argmax() for k in ks]))
    n = np.mean([Rrel[k][:, ax] * np.sign(Pw[k][2, ax]) for k in ks], 0)
    n /= np.linalg.norm(n)
    e1 = np.cross(n, [0., 1., 0.])
    e1 /= np.linalg.norm(e1)
    Fm = np.eye(4)
    Fm[:3, :3], Fm[:3, 3] = np.stack([e1, np.cross(n, e1), n], 1), rel_[ks].mean(0) - REAL[ax] / 2 * n
    return Fm, ax, rel_


def tray_clip(C):
    """Box on the tray (corrected left series). Robot-held: box relative to the floor of the held tray, floor tilt, in-plane relative motion,
    slides (relative speed above tray.slide_speed_m_s for >= 3 samples) with their simulator-free incline estimates (kinetic from the acceleration
    along the incline, static from tan(tilt at onset)). Held by hand: world series only."""
    from series import local_fit
    z = np.load(clip_file(C['o'], 'corrected', 'left'))
    Pw, acc, t = z['poses_world'], z['accepted'].astype(bool), C['methods']['FP-L']['t']
    out = dict(clip=C['rec']['clip'], source=C['run'], setting=C['rec']['setting'], motion=C['rec']['motion'], rows=int(C['n']), accepted=int(acc.sum()),
               phases={str(k): int(v) for k, v in zip(*np.unique(C['phase'], return_counts=True))}, duration_s=round(float(t[-1] - t[0]), 3))
    arr = dict(t=t, acc=acc, p_world=Pw[:, :3, 3], phase=np.array(C['phase'], str))
    ks = np.flatnonzero(acc)
    if C['rec']['motion'] != 'robot tray' or len(ks) < 6:
        out['analysis'] = 'world series only (tray held by hand: no tray pose is recorded)' if C['rec']['motion'] != 'robot tray' else 'too few accepted samples'
        return out, arr
    Tee, info = ee_at(C['run'], t)
    ref = ks[:5]
    Fm, ax, rel_ = floor_frame(Tee, Pw, ref)
    e1, e2, n_ee, floor_pt = Fm[:3, 0], Fm[:3, 1], Fm[:3, 2], Fm[:3, 3]
    uv = (rel_ - floor_pt) @ np.stack([e1, e2], 1)
    height = (rel_ - floor_pt) @ n_ee - REAL[ax] / 2
    tilt = np.degrees(np.arccos(np.clip(np.einsum('nij,j->ni', Tee[:, :3, :3], n_ee)[:, 2], -1, 1)))
    g_uv = np.einsum('nji,j->ni', Tee[:, :3, :3], np.array([0, 0, -G])) @ np.stack([e1, e2], 1)   # in-plane gravity (downhill), m/s^2
    seg = np.where(acc, np.cumsum(~acc | C['gap']['left']), -1)     # break at a rejected sample or a capture gap
    X3 = np.c_[uv, np.where(np.isfinite(height), height, 0.)]
    _, v5 = local_fit(t, X3, seg, 5, 2)
    _, v3 = local_fit(t, X3, seg, 3, 1)
    speed = np.linalg.norm(np.where(np.isfinite(v5[:, :1]), v5, v3)[:, :2], axis=1)
    fast = np.isfinite(speed) & (speed > F['tray']['slide_speed_m_s']) & acc
    slides = []
    for run_ in np.split(np.flatnonzero(fast), np.where(np.diff(np.flatnonzero(fast)) > 1)[0] + 1):
        if len(run_) < 3:
            continue
        a, b = int(run_[0]), int(run_[-1])
        sel = [k for k in range(max(a - 1, 0), b + 2) if k < C['n'] and acc[k]]
        d = uv[sel[-1]] - uv[sel[0]]
        u = d / max(np.linalg.norm(d), 1e-9)
        tt = t[sel] - t[sel[0]]
        a_along = 2 * np.polyfit(tt, (uv[sel] - uv[sel[0]]) @ u, 2)[0] if len(sel) >= 5 else np.nan   # fewer than 5 samples: a short slip
        th = float(np.radians(np.mean(tilt[sel])))
        g_along = float(np.mean(g_uv[sel] @ u))
        mu_k = (g_along - a_along) / (G * np.cos(th)) if np.isfinite(a_along) else np.nan
        onset = float(tilt[a - 1]) if a >= 1 else float(tilt[a])
        slides.append(dict(rows=[int(C['rows'][a]), int(C['rows'][b])], t=[round(float(t[a]), 3), round(float(t[b]), 3)], samples=len(sel),
                           length_mm=round(float(np.linalg.norm(d) * 1000), 1), duration_s=round(float(tt[-1]), 3), peak_speed_m_s=round(float(np.nanmax(speed[a:b + 1])), 3),
                           tilt_mean_deg=round(float(np.degrees(th)), 1), tilt_at_onset_deg=round(onset, 1),
                           downhill_share=round(g_along / (G * np.sin(th)), 2) if np.sin(th) > 0 else None, accel_along_m_s2=round(float(a_along), 2),
                           mu_k_incline=round(float(mu_k), 3) if np.isfinite(mu_k) else None, tan_onset_tilt=round(float(np.tan(np.radians(onset))), 3),
                           ee_accel_max_m_s2=round(float(np.nanmax(np.linalg.norm(info['ee_acc'][sel], axis=1))), 2)))
    still = acc & ~fast
    out.update(analysis='robot-held: box relative to the gripper', reference_rows=[int(C['rows'][ref[0]]), int(C['rows'][ref[-1]])],
               reference_spread_mm=round(float(np.linalg.norm(rel_[ref] - rel_[ref].mean(0), axis=1).max() * 1000), 2), floor_normal_gripper=np.round(n_ee, 4).tolist(),
               box_up_axis=ax, height_above_floor_mm=summary(height[acc] * 1000), tilt_deg=dict(min=round(float(np.nanmin(tilt[acc])), 1), max=round(float(np.nanmax(tilt[acc])), 1)),
               max_tilt_while_still_deg=round(float(np.nanmax(tilt[still])), 1) if still.any() else None,
               relative_travel_mm=round(float(np.linalg.norm(uv[ks[-1]] - uv[ks[0]]) * 1000), 1), slides=slides, gripper_closed_all=bool(np.all(info['grasp'][acc] > 0.5)),
               robot_clock_jitter_ms=info['clock_jitter_ms'], robot_log_covers=bool(info['in_log'][acc].all()))
    arr.update(uv=uv, height=height, tilt=tilt, speed=speed)
    return out, arr


def tray_stage(clips, out):
    """trays.json (every tray clip) and the moving-plane fit inputs for every robot-held slide with >= tray.min_slide_samples samples before the
    box reaches its stop on the tray (a stop on a floor tilted beyond the friction angle is a wall, which a plane cannot model): observation file
    (world = robot base; tray frame = floor plane, base_from_floor(t) = base_from_ee(t) @ ee_from_floor; gravity = -z of the base, assumed
    vertical) and one EKI and one CEM config. Window = first accepted sample of the clip (box still) to the last sample > 3 mm before the stop."""
    from scipy.spatial.transform import Rotation
    out, T_ = Path(out), F['tray']
    res, staged = [], []
    for C in clips:
        o, arr = tray_clip(C)
        o.update(flips_resolved=C['d2'].get('L', {}).get('flips_resolved'), implausible_jumps_left=int(C['impl']['FP-L']['jump'].sum()))
        res.append(o)
        for j, sl in enumerate(o.get('slides', [])):
            t, acc, uv = arr['t'], arr['acc'], arr['uv']
            a, b = int(np.argmin(np.abs(t - sl['t'][0]))), int(np.argmin(np.abs(t - sl['t'][1])))
            d = uv[b] - uv[max(a - 1, 0)]
            u = d / np.linalg.norm(d)
            stop = uv[[k for k in range(b, C['n']) if acc[k]][:5]].mean(0) @ u
            pre = [k for k in range(0, b + 1) if acc[k] and uv[k] @ u < stop - 0.003]
            win = list(range(int(np.flatnonzero(acc)[0]), pre[-1] + 1)) if pre else []
            n_slide = sum(1 for k in win if k >= a - 1)
            rec = dict(clip=C['rec']['clip'], slide=j, slide_t=sl['t'], window_rows=[int(C['rows'][win[0]]), int(C['rows'][win[-1]])] if win else None,
                       window_samples=int(sum(acc[k] for k in win)), slide_samples_in_window=n_slide)
            if n_slide < T_['min_slide_samples']:
                staged.append(dict(rec, status=f'not evaluated: {n_slide} slide samples before the stop (< {T_["min_slide_samples"]})'))
                continue
            Pw = np.load(clip_file(C['o'], 'corrected', 'left'))['poses_world']
            Tee, info = ee_at(C['run'], t)
            Fm, _, _ = floor_frame(Tee, Pw, np.flatnonzero(acc)[:5])
            inwin = np.zeros(C['n'], bool)
            inwin[win] = True
            name = f"{C['rec']['clip']}_slide{j}"
            f = out / 'tray_fit' / f'{name}.npz'
            f.parent.mkdir(parents=True, exist_ok=True)
            q = np.full((C['n'], 4), np.nan)
            fin = np.isfinite(Pw).all((1, 2))
            q[fin] = Rotation.from_matrix(Pw[fin, :3, :3]).as_quat()
            np.savez_compressed(f, frame_ids=C['rows'], capture_times_seconds=t, positions_world_com=Pw[:, :3, 3], orientations_world=q, throw_index=np.where(inwin, 0, -1),
                                valid_pose=acc, post_release_candidate=inwin, fit_eligible=inwin, box_dimensions_m=REAL, com_assumption=np.array('uniform_density_geometric_center'),
                                support_kind=np.array('moving_plane'), tray_source=np.array('robot obs/ee_matrix (measured joints) @ ee_from_floor from the box resting at the clip start'),
                                tray_world_from_tray=Tee @ Fm, tray_valid=info['in_log'] & (info['grasp'] > 0.5), interval_index=np.array([0]),
                                interval_frames=np.array([rec['window_rows']]), interval_plane_offset_m=np.array([0.0]), gravity_world=np.array([0, 0, -G]), ee_from_floor=Fm,
                                coordinate_frame=np.array("world = robot base (this recording's calibration); tray frame = floor plane under the box, z = floor normal, z = 0 on the floor"))
            support = dict(kind='moving_plane', smoothing=T_['smoothing'], tray_sample_pad_s=T_['pad_s'])
            for opt in ('eki', 'cem'):
                fit_config(out / 'configs' / f'tray_{name}_{opt}.yaml', f, out / 'tray_fit' / name / opt, [dict(clip=name, index=0, window_rows=rec['window_rows'])],
                           opt, T_['ensemble_size'] if opt == 'eki' else T_['population_size'], T_['budget'], T_['workers'], support=support,
                           min_rows=T_['min_slide_samples'])
            staged.append(dict(rec, status='staged', npz=rel(f), configs=[f'configs/tray_{name}_{o_}.yaml' for o_ in ('eki', 'cem')], ee_from_floor=Fm.tolist()))
    write_json(out / 'trays.json', dict(clips=res))
    write_json(out / 'tray_fit' / 'staged.json', staged)
    return res, staged


if __name__ == '__main__':   # container side only: python scripts/friction.py forecast DIR
    if sys.argv[1:2] == ['forecast']:
        forecast(sys.argv[2])
