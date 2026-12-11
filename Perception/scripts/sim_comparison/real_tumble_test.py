"""Test (2026-12-10): the one real throw of collection232 run16 (white paper) that tumbled and was left out of the friction fit,
hand_c232r16_row01942 (throw index 11 of the fit observation files), fitted with SIMPLE and with MuJoCo (baseline contact) per camera, with the
friction fixed at the value of the 19 flat slides (0.356 left, 0.350 right) and with the friction free. At most 24 fits (8 x 3 optimizer seeds).

Poses: results/friction/observations/hand_throws_corr_{left,right}.npz, the rows of throw index 11 (table frame; results/friction/plan.json
names the clip and why it was excluded), read with video_sysid.load_throws, so with the pipeline's own acceptance (valid_pose &
post_release_candidate & fit_eligible) and its start guess (first accepted pose + local-fit velocities). That window is the clip's whole stored
window: left rows 1954-1968, right rows 1955-1968; it starts about 100 ms AFTER the first table contact (the landing row 1953 is flagged in both
cameras and is not in the files) and ends 0.20 s after the plan's rest time. The phases of the whole motion (hand, air, landing, tumbling,
slide, rest) and the two-camera distances come from the stored sheet results/tests/flight_pose_diagnosis/sheets_depth/whole_motion/
wp_c232_r16_t12.csv (the one-form poses registered on Jedi on 2026-12-05); nothing is registered or analysed again here.

Fit: sim_only_study.make_residual (video_sysid's whitened residual: position / 5 mm, relative rotation vector / 0.05 rad; start rejected below
-15 mm) and optimizers.optimize EKI with the settings of sim_only_study.eki_fit (1 throw: 96 members, 2304 evaluations, initial_std 0.08,
adaptive step), parameter layout and bounds of video_sysid.layout (start position +-20 mm, rotation +-0.2 rad, velocity +-1 m/s, spin
+-12 rad/s around the start guess; friction 0.05-1.0, uniform first ensemble). fit() below is eki_fit with two additions: the friction can be
held fixed (the 12 start values alone are searched, no uniform coordinate) and the best start state is returned. Simulators: M.SIMS of
mujoco_fit.py, unchanged (SIMPLE 4 contact points ADMM; MuJoCo 3.x baseline: elliptic cone, condim 3, default soft contact), 1 ms steps.
After each fit: the residuals per row and per part of the window, the stop error (simulated position at the last observed row against the mean
of the last five observed rows), the faces (sim_only_study.face_up) and the stop time (sim_only_study.stop_time).

Runs inside the SIMPLE container on Jedi as sim_only_study.py does (main/ at /workspace, SysID/scripts at /mnt, tmp at /sebtmp, without
OPENBLAS_CORETYPE): python scripts/sim_comparison/real_tumble_test.py --describe | --fits 0 [--workers 10] | --fits 1,2 | --finish
One JSON line per fit in the journal (/sebtmp/tumble_real/journal.jsonl); a rerun skips what it holds and refuses to pass 24 fits.
--finish writes results/tests/sim_comparison/real_tumble_test.json (data description, table, every fit; each fit's stored start state is simulated
once more for the state the simulated box ends in). Without the journal (removed after the run of 2026-12-10) --finish rebuilds the file from
the fits stored in it; --fits then starts a new journal."""
import os, sys
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse, csv, json, time, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
sys.path.insert(0, 'scripts/sim_comparison')
import sim_only_study as S
M, VS = S.M, S.VS

OUT = Path('results/tests/sim_comparison/real_tumble_test.json')
CLIP, INDEX = 'hand_c232r16_row01942', 11
SHEET = Path('results/tests/flight_pose_diagnosis/sheets_depth/whole_motion')
CAMS = {'left': dict(config='first_pass_eki.yaml', slide_friction=0.356), 'right': dict(config='first_pass_right_eki.yaml', slide_friction=0.350)}
SIMS = ('simple', 'mujoco')
MODES = ('fixed', 'free')
FACES = ['+x', '-x', '+y', '-y', '+z', '-z']   # the box axis that points up (sim_only_study.face_up)
NAMES = ['friction'] + [a + b for a in ('d', 'r', 'v', 'w') for b in 'xyz']   # start position offset, start rotation offset, velocity, spin
SYM = [R.from_rotvec(np.pi * np.array(a, float)) for a in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]   # the box onto itself
MAX_FITS = 24


def rms(x):
    x = np.asarray(x, float)
    return round(float(np.sqrt(np.mean(x ** 2))), 3) if len(x) else None


def r3(x, n=3):
    return [round(float(v), n) for v in np.asarray(x, float).ravel()]


def tilt_deg(quats):
    """Angle between the box's thickness axis and the table normal, 0 = flat on a large face, 90 = on a narrow side."""
    return np.degrees(np.arccos(np.clip(np.abs(R.from_quat(quats).as_matrix()[:, 2, 2]), 0, 1)))


def faces(quats):
    return [FACES[f] for f in S.face_up(np.c_[np.zeros((len(quats), 3)), quats])]


def sym_angle(Ra, Rb):
    return min(float(np.degrees((Ra.inv() * Rb * g).magnitude())) for g in SYM)


def load(cam):
    cfg = VS.load_config(str(M.FRICTION / 'configs' / CAMS[cam]['config']))
    for k in ('box', 'gravity_m_s2', 'dt', 'contact_penetration_tolerance_m', 'friction', 'initial_state', 'observation_weights'):
        assert cfg[k] == S.BASE[k], k   # the box, the bounds and the weights of the white-paper fits, both cameras
    with np.load(VS.resolve(cfg, cfg['observations']), allow_pickle=True) as d:
        m = d['throw_index'] == INDEX
        raw = {k: d[k][m] for k in ('frame_ids', 'capture_times_seconds', 'valid_pose', 'post_release_candidate', 'fit_eligible', 'positions_table_com', 'orientations_table')}
    cfg['throws'] = {CLIP: dict(index=INDEX, frames=[int(raw['frame_ids'].min()), int(raw['frame_ids'].max()) + 1])}
    return cfg, VS.load_throws(cfg)[0], raw


def sheet_rows():
    rows = list(csv.DictReader(open(SHEET / 'wp_c232_r16_t12.csv')))
    index = [r for r in csv.DictReader(open(SHEET / 'index.csv')) if r['clip'] == CLIP][0]
    return rows, index


def phase_of(r):
    return {'hand still at the box': 'hand', 'air': 'air', 'landing': 'landing', 'at rest': 'rest'}.get(r['phase']) or ('tumbling' if r['settling'] == '1' else 'slide')


def classes(cam, frames):
    """Per fitted row its part of the motion by the stored sheet: tumbling (sheet: slide rows still settling), slide, rest."""
    ph = {int(r['row']): phase_of(r) for r in sheet_rows()[0] if r['camera'] == cam}
    return [ph[int(f)] for f in frames]


# --------------------------------------------------------------------------------------------------------------------- one fit and its numbers
def evaluate(sim, cfg, th, mu, st, cls):
    w, T, dt = cfg['observation_weights'], float(th['times'][-1]), float(cfg['dt'])
    times, qs, vs = S.rollout(sim, cfg, mu, st, T + 0.3, True)
    M._models.clear()
    p, Rm = VS.sample(times, qs, th['times'])
    dp = p - th['positions']
    dr = (Rm.inv() * R.from_quat(th['quaternions'])).as_rotvec()
    res = np.c_[dp / w['position_m'], dr / w['rotation_rad']]
    e_mm, e_deg, cls = 1000 * np.linalg.norm(dp, axis=1), np.degrees(np.linalg.norm(dr, axis=1)), np.array(cls)
    out = dict(cost=round(0.5 * float(np.sum(res ** 2)), 4), rows=int(len(e_mm)))
    out['rms_position_mm'], out['rms_rotation_deg'] = S.rms_of(cfg, res)
    for name, m in (('tumbling', cls == 'tumbling'), ('slide', cls == 'slide'), ('moving', cls != 'rest'), ('rest', cls == 'rest')):
        out[name] = dict(rows=int(m.sum()), rms_position_mm=rms(e_mm[m]), rms_rotation_deg=rms(e_deg[m]), max_position_mm=round(float(e_mm[m].max()), 3), max_rotation_deg=round(float(e_deg[m].max()), 3),
                         cost=round(0.5 * float(np.sum(res[m] ** 2)), 4)) if m.any() else dict(rows=0)
    # the stop: the simulated box at the last observed row against the observed resting place (mean of the last five accepted rows)
    rest, k = th['positions'][-5:].mean(0), int(min(np.searchsorted(times, T), len(times) - 1))
    travel = rest[:2] - th['positions'][0, :2]
    L = float(np.linalg.norm(travel))
    e = p[-1, :2] - rest[:2]
    near = np.linalg.norm(th['positions'][:, :2] - rest[:2], axis=1) < 0.003
    i_stop = int(len(near) - np.argmin(near[::-1])) if not near.all() else 0   # the first row from which every row lies within 3 mm of the resting place
    ts = S.stop_time(times, vs)
    out['stop'] = dict(error_mm=round(1000 * float(np.linalg.norm(e)), 3), error_along_travel_mm=round(1000 * float(e @ travel) / L, 3), error_pct_of_window_travel=round(100 * float(np.linalg.norm(e)) / L, 2),
                       window_travel_mm=round(1000 * L, 2), height_error_mm=round(1000 * float(p[-1, 2] - rest[2]), 3), rotation_error_last_row_deg=round(float(e_deg[-1]), 3),
                       sim_speed_at_last_row_mm_s=round(1000 * float(np.linalg.norm(vs[k, :3])), 3), sim_spin_at_last_row_rad_s=round(float(np.linalg.norm(vs[k, 3:])), 4),
                       sim_moves_after_last_row_mm=round(1000 * float(np.linalg.norm(qs[-1, :3] - qs[k, :3])), 3), sim_stop_time_s=None if not np.isfinite(ts) else round(float(ts), 3),
                       observed_stop_between_s=[round(float(th['times'][max(i_stop - 1, 0)]), 3), round(float(th['times'][min(i_stop, len(near) - 1)]), 3)])
    # the faces: the box axis that points up, simulated (every 1 ms up to the last observed row, and at the observed rows) against observed
    f_sim, f_rows, f_obs = faces(qs[:k + 1, 3:7]), faces(Rm.as_quat()), faces(th['quaternions'])
    up = np.argmax(np.abs(R.from_quat(qs[:k + 1, 3:7]).as_matrix()[:, 2, :]), axis=1)
    ch = np.flatnonzero(up != up[0])
    upo = np.argmax(np.abs(R.from_quat(th['quaternions']).as_matrix()[:, 2, :]), axis=1)
    cho = np.flatnonzero(upo != upo[0])
    out['faces'] = dict(simulated_1ms=f_sim, simulated_at_rows=f_rows, observed=f_obs, same=bool(f_sim == f_obs and f_rows == f_obs),
                        simulated_first_change_s=round(float(times[ch[0]]), 3) if len(ch) else None,
                        observed_first_change_between_s=[round(float(th['times'][cho[0] - 1]), 3), round(float(th['times'][cho[0]]), 3)] if len(cho) else None)
    low = S.lowest_z(cfg, qs[:k + 1])
    hit = np.flatnonzero(low < 5e-4)
    out['contact'] = dict(start_lowest_corner_mm=round(1000 * float(low[0]), 3), first_contact_s=round(float(times[hit[0]]), 3) if len(hit) else None,
                          share_of_steps_with_lowest_corner_above_0p5mm=round(float(np.mean(low >= 5e-4)), 3), highest_lowest_corner_mm=round(1000 * float(low.max()), 3))
    out['per_row'] = dict(frame=[int(f) for f in th['frames']], t_s=r3(th['times'], 4), part=cls.tolist(), position_error_mm=r3(e_mm, 2), rotation_error_deg=r3(e_deg, 2),
                          dx_dy_dz_mm=[r3(1000 * v, 2) for v in dp], tilt_observed_deg=r3(tilt_deg(th['quaternions']), 1), tilt_simulated_deg=r3(tilt_deg(Rm.as_quat()), 1),
                          z_observed_mm=r3(1000 * th['positions'][:, 2], 2), z_simulated_mm=r3(1000 * p[:, 2], 2))
    return out


def fit(cam, sim, mode, seed):
    """sim_only_study.eki_fit for the one real throw of camera `cam`, with the friction free (mode 'free': as eki_fit) or held at the slide value
    (mode 'fixed': the 12 start values alone, none of them drawn uniformly)."""
    t0 = time.time()
    sys.path.insert(0, S.SYSID)
    from optimizers import optimize
    cfg, th, _ = load(cam)
    initial, (lower, upper), guesses = VS.layout(cfg, [th])
    fixed = CAMS[cam]['slide_friction'] if mode == 'fixed' else None
    f = S.make_residual(sim, cfg, [th], guesses)
    k = 0 if fixed is None else 1
    full = (lambda x: np.asarray(x, float)) if fixed is None else (lambda x: np.r_[fixed, x])
    x0, lo, hi = initial[k:], lower[k:], upper[k:]
    dim = len(x0)
    ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
    pop = int(32 * np.ceil(4 * (dim + 1) / 32))
    budget = int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))
    opts = dict(optimizer='eki', max_evaluations=budget, seed=int(seed), strict_budget=True,
                eki=dict(ensemble_size=ens, initial_std=0.08, step=1.0, adaptive=True, global_indices=[0] if fixed is None else []))
    track = dict(n=0, best=np.inf, x=None, hist=[], rejected=0)

    def residual(x):
        r = f(full(x))
        track['n'] += 1
        c = 0.5 * float(r @ r)
        if r[0] == VS.REJECTED:
            track['rejected'] += 1
        if c < track['best']:
            track.update(best=c, x=np.array(x, float))
        if track['n'] % (ens + 1) == 0:
            track['hist'].append([round(float(full(track['x'])[0]), 5), round(track['best'], 3)])
        return r
    result = optimize(residual, x0, (lo, hi), opts)
    theta = full(result.x)
    friction, states = VS.unpack(theta, guesses)
    st, g = states[0], guesses[0]
    unit = (theta - lower) / (upper - lower)
    trace = list(getattr(result, 'ensemble_trace', []))
    out = dict(camera=cam, simulator=sim, friction_mode=mode, seed=int(seed), friction=round(float(friction), 5), cost=round(float(result.cost), 4), evaluations=int(track['n']), rejected=int(track['rejected']),
               ensemble=ens, budget=budget, parameters=dim, message=str(result.message)[:70], history_friction_cost=track['hist'],
               ensemble_updates=len(trace), ensemble_mean_cost_first_last=[round(trace[0]['mean_cost'], 2), round(trace[-1]['mean_cost'], 2)] if trace else None,
               ensemble_median_spread_first_last=[round(trace[0]['median_state_std'], 5), round(trace[-1]['median_state_std'], 5)] if trace else None,
               theta=dict(zip(NAMES, r3(theta, 5))), position_in_bounds_0_1=dict(zip(NAMES, r3(unit, 3))),
               on_a_bound=[n for n, u in list(zip(NAMES, unit))[k:] if u < 0.005 or u > 0.995],
               start_state=dict(position_m=r3(st['position'], 5), quaternion_xyzw=r3(st['quaternion'], 6), linear_velocity_m_s=r3(st['linear_velocity'], 4), angular_velocity_rad_s=r3(st['angular_velocity'], 3),
                                speed_m_s=round(float(np.linalg.norm(st['linear_velocity'])), 4), spin_rad_s=round(float(np.linalg.norm(st['angular_velocity'])), 3),
                                position_minus_first_pose_mm=r3(1000 * (st['position'] - g['position']), 2),
                                rotation_from_first_pose_deg=round(float(np.degrees(np.linalg.norm(theta[4:7]))), 2)))
    out['fit'] = evaluate(sim, cfg, th, friction, st, classes(cam, th['frames']))
    out['seconds'] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------------------------------------------------- the data, as stored
def describe():
    sheet, index = sheet_rows()
    D = dict(clip=CLIP, throw_index=INDEX,
             sources=dict(fit_rows='results/friction/observations/hand_throws_corr_{left,right}.npz, throw_index 11 (table frame; the fits read these)',
                          whole_motion=str(SHEET / 'wp_c232_r16_t12.csv') + ' (the one-form poses registered on Jedi, world frame; phases, judgements and two-camera distances as stored)',
                          plan='results/friction/plan.json variants corr_left / corr_right throws[11]'),
             not_on_jedi='results/clips/collection232_run16/hand_c232r16_row01942/analysis/{left,right}_corrected.npz (no results/clips folder on Jedi)')
    plan = json.load(open(M.FRICTION / 'plan.json'))
    D['plan'] = {v[5:]: {k: plan['variants'][v]['throws'][INDEX][k] for k in ('excluded_because', 'window_rows', 'window_accepted', 'slide_length_mm', 'slide_duration_s', 'rest_time_s', 'speed0_m_s', 'start_lowest_vertex_mm',
                                                                             'slide_tilt_max_deg', 'slide_z_range_mm', 'decel_mu', 'decel_mu_se', 'face_first_slide', 'face_rest')} for v in ('corr_left', 'corr_right')}
    D['whole_motion_sheet_summary'] = {k: index[k] for k in ('rows_hand', 'rows_air', 'rows_landing', 'rows_slide', 'rows_rest', 'settling_rows', 'release_row', 'labelled_landing_row', 'stop_row', 'landing_ms_after_release',
                                                             'landing_speed_horizontal_m_s', 'landing_speed_vertical_m_s', 'slide_start_speed_m_s', 'no_pose_around_the_landing_ms', 'rough_friction_a_over_g',
                                                             'flight_spin_deg_s', 'camera_distance_air_mm', 'camera_distance_landing_mm', 'camera_distance_slide_mm', 'camera_distance_rest_mm', 'notes')}
    ph = {}
    for cam in CAMS:
        ph[cam] = {}
        for r in sheet:
            if r['camera'] == cam:
                a = ph[cam].setdefault(phase_of(r), dict(rows=0, with_pose=0, orientation_used=0, orientation_flagged=0, not_judged=0, frames=[], tilt_deg=[]))
                a['rows'] += 1
                a['with_pose'] += int(r['has_pose'] == '1')
                a['orientation_used'] += int(r['orientation'] == 'used')
                a['orientation_flagged'] += int(r['orientation'] == 'flagged')
                a['not_judged'] += int(r['orientation'] == 'not judged')
                a['frames'].append(int(r['row']))
                a['tilt_deg'].append(float(r['tilt_from_table_deg']))
    D['rows_per_phase_whole_motion'] = ph
    D['whole_motion_rows'] = [dict(frame=int(r['row']), camera=r['camera'], phase=phase_of(r), ms_after_release=float(r['capture_ms_after_release']), tilt_deg=float(r['tilt_from_table_deg']),
                                   orientation=r['orientation'], reason=r['reason'], cameras_apart_at_one_moment_mm=float(r['camera_distance_at_one_moment_mm']) if r['camera_distance_at_one_moment_mm'] else None)
                              for r in sheet]
    T = json.load(open('results/tests/kandukuri_ekf/data.json'))['cameras']
    tracks, D['fit_window'] = {}, {}
    for cam in CAMS:
        cfg, th, raw = load(cam)
        ok = raw['valid_pose'] & raw['post_release_candidate'] & raw['fit_eligible'].astype(bool)
        q = raw['orientations_table'] / np.linalg.norm(raw['orientations_table'], axis=1, keepdims=True)
        p, t, Rq = raw['positions_table_com'], raw['capture_times_seconds'], R.from_quat(q)
        low = S.lowest_z(cfg, np.c_[p, q])
        cls = classes(cam, raw['frame_ids'])
        step = np.r_[0.0, np.degrees((Rq[:-1].inv() * Rq[1:]).magnitude())]
        axis = [''] + ['xyz'[int(np.argmax(np.abs(v)))] for v in (Rq[:-1].inv() * Rq[1:]).as_rotvec()]
        speed = np.r_[np.nan, np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t)]
        # the same frames in the stored sheet (another registration: one-form depth), brought into the table frame of this camera
        A, b = np.array(T[cam]['table_from_world_R']), np.array(T[cam]['table_from_world_t_m'])
        other = {int(r['row']): r for r in sheet if r['camera'] == cam}
        dpo, dro = [], []
        for i, fr in enumerate(raw['frame_ids']):
            r = other[int(fr)]
            pw = np.array([float(r['world_x_mm']), float(r['world_y_mm']), float(r['world_z_mm'])]) / 1000
            Rw = R.from_quat([float(r['quat_x']), float(r['quat_y']), float(r['quat_z']), float(r['quat_w'])])
            dpo.append(1000 * float(np.linalg.norm(A @ pw + b - p[i])))
            dro.append(sym_angle(Rq[i], R.from_matrix(A) * Rw))
        mv = np.array([c != 'rest' for c in cls])
        D['fit_window'][cam] = dict(
            rows_stored=int(len(t)), rows_accepted=int(ok.sum()), frames=[int(raw['frame_ids'][0]), int(raw['frame_ids'][-1])], not_accepted_frames=[int(f) for f in raw['frame_ids'][~ok]],
            duration_s=round(float(th['times'][-1]), 4), accepted_rows_per_part={c: int(np.sum((np.array(cls) == c) & ok)) for c in ('tumbling', 'slide', 'rest')},
            start_guess=dict(linear_velocity_m_s=r3(th['v0_fit'], 4), angular_velocity_rad_s=r3(th['w0_fit'], 3)),
            travel_first_row_to_rest_mm=round(1000 * float(np.linalg.norm(th['positions'][-5:, :2].mean(0) - th['positions'][0, :2])), 1),
            rotation_step_max_deg=round(float(step.max()), 1), rotation_first_row_to_last_deg=round(float(np.degrees((Rq[0].inv() * Rq[-1]).magnitude())), 1),
            lowest_corner_mm=dict(moving_rows=r3(1000 * low[mv], 1), rest_rows_median=round(1000 * float(np.median(low[~mv])), 2), rest_rows_min_max=r3([1000 * low[~mv].min(), 1000 * low[~mv].max()], 1)),
            rest_rows_scatter=dict(position_sd_mm=r3(1000 * p[-7:].std(0), 2), tilt_deg_min_median_max=r3(np.percentile(tilt_deg(q[-7:]), [0, 50, 100]), 1), z_centre_mm_median=round(1000 * float(np.median(p[-7:, 2])), 2)),
            same_frames_in_the_stored_sheet=dict(position_difference_mm=r3(dpo, 1), rotation_difference_deg=r3(dro, 1)),
            rows=[dict(frame=int(raw['frame_ids'][i]), t_s=round(float(t[i] - t[0]), 4), accepted=bool(ok[i]), part=cls[i], x_y_z_mm=r3(1000 * p[i], 1), lowest_corner_mm=round(1000 * float(low[i]), 1),
                       tilt_deg=round(float(tilt_deg(q[i:i + 1])[0]), 1), up=faces(q[i:i + 1])[0], step_deg=round(float(step[i]), 1), step_axis_body=axis[i],
                       speed_from_previous_row_m_s=None if i == 0 else round(float(speed[i]), 3)) for i in range(len(t))])
        tracks[cam] = dict(f=raw['frame_ids'], t=t, p=p, R=Rq, cls=cls)
    # left against right on the common frames: as stored (exposed about 3 ms apart) and with the left track interpolated to the right camera's time
    L, Rt = tracks['left'], tracks['right']
    slerp, rows = Slerp(L['t'], L['R']), []
    for j, fr in enumerate(Rt['f']):
        i = np.flatnonzero(L['f'] == fr)
        if not len(i):
            continue
        i, tr = int(i[0]), float(Rt['t'][j])
        row = dict(frame=int(fr), part=L['cls'][i], right_after_left_ms=round(1000 * (tr - float(L['t'][i])), 2), distance_as_exposed_mm=round(1000 * float(np.linalg.norm(L['p'][i] - Rt['p'][j])), 1),
                   rotation_as_exposed_deg=round(float(np.degrees((L['R'][i].inv() * Rt['R'][j]).magnitude())), 1), rotation_up_to_symmetry_as_exposed_deg=round(sym_angle(L['R'][i], Rt['R'][j]), 1))
        if L['t'][0] <= tr <= L['t'][-1]:
            pl = np.array([np.interp(tr, L['t'], L['p'][:, c]) for c in range(3)])
            row.update(distance_at_one_moment_mm=round(1000 * float(np.linalg.norm(pl - Rt['p'][j])), 1), rotation_up_to_symmetry_at_one_moment_deg=round(sym_angle(slerp([tr])[0], Rt['R'][j]), 1))
        rows.append(row)
    D['left_right'] = dict(rows=rows, summary={c: dict(rows=len(x), distance_at_one_moment_mm_median_max=r3([np.median([r['distance_at_one_moment_mm'] for r in x]), max(r['distance_at_one_moment_mm'] for r in x)], 1),
                                                       rotation_up_to_symmetry_deg_median_max=r3([np.median([r['rotation_up_to_symmetry_at_one_moment_deg'] for r in x]), max(r['rotation_up_to_symmetry_at_one_moment_deg'] for r in x)], 1))
                                               for c in ('tumbling', 'slide', 'rest') for x in [[r for r in rows if r['part'] == c and 'distance_at_one_moment_mm' in r]] if x},
                           symmetric_pose='the two cameras hold the box in two labellings that differ by a half turn (rotation_as_exposed about 180 deg on every row): the same pose of the symmetric box')
    # no fit: the pipeline's start guess rolled out at the slide friction in each simulator
    D['start_guess_rollout_at_the_slide_friction'] = {}
    for cam in CAMS:
        cfg, th, raw = load(cam)
        initial, (lower, upper), guesses = VS.layout(cfg, [th])
        cls = classes(cam, th['frames'])
        for sim in SIMS:
            r = S.make_residual(sim, cfg, [th], guesses)(np.r_[CAMS[cam]['slide_friction'], initial[1:]])
            e = evaluate(sim, cfg, th, CAMS[cam]['slide_friction'], guesses[0], cls)
            assert abs(0.5 * float(r @ r) - e['cost']) < 1e-3 * max(1.0, e['cost']), (0.5 * float(r @ r), e['cost'])   # the residual of the fit = the numbers of evaluate
            D['start_guess_rollout_at_the_slide_friction'][f'{cam}/{sim}'] = e
    return D


# --------------------------------------------------------------------------------------------------------------------- running and collecting
def read_journal(path):
    return [json.loads(x) for x in open(path) if x.strip()] if Path(path).exists() else []


def run(seeds, workers, journal):
    import multiprocessing as mp
    from multiprocessing.connection import wait
    done = read_journal(journal)
    have = {(r['camera'], r['simulator'], r['friction_mode'], r['seed']) for r in done}
    todo = [(cam, sim, mode, seed) for seed in seeds for cam in CAMS for sim in SIMS for mode in MODES if (cam, sim, mode, seed) not in have]
    if len(done) + len(todo) > MAX_FITS:
        raise SystemExit(f'{len(done)} fits in the journal + {len(todo)} asked > {MAX_FITS}: not started')
    print(time.strftime('%H:%M:%S'), f'{len(todo)} fits to run on {workers} processes ({len(done)} in the journal)', flush=True)
    ctx, running, queue, t0 = mp.get_context('fork'), {}, list(todo), time.time()

    def child(task, conn):
        try:
            r = S.plain(fit(*task))
        except Exception:
            r = dict(camera=task[0], simulator=task[1], friction_mode=task[2], seed=task[3], error=traceback.format_exc())
        conn.send(r)
        conn.close()
    with open(journal, 'a') as f:
        while queue or running:
            while queue and len(running) < max(1, workers):
                t = queue.pop(0)
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=child, args=(t, b))
                p.start()
                b.close()
                running[a] = (p, t)
            for a in wait(list(running), timeout=10):
                p, t = running.pop(a)
                try:
                    r = a.recv()
                except (EOFError, OSError):
                    r = dict(camera=t[0], simulator=t[1], friction_mode=t[2], seed=t[3], error='the process of this fit died')
                a.close()
                p.join()
                r.update(started=round(t0, 1), finished=round(time.time(), 1))
                f.write(json.dumps(r) + '\n')
                f.flush()
                print(time.strftime('%H:%M:%S'), t, 'ERROR ' + r['error'].strip().splitlines()[-1] if 'error' in r else
                      f"friction {r['friction']} cost {r['cost']} rms {r['fit']['rms_position_mm']} mm {r['fit']['rms_rotation_deg']} deg stop {r['fit']['stop']['error_mm']} mm faces {r['fit']['faces']['same']} {r['seconds']} s", flush=True)
    print(time.strftime('%H:%M:%S'), f'done in {time.time() - t0:.0f} s', flush=True)


def rest_state(r):
    """No fit: the stored start state of a fit (rounded as stored) simulated again, for the state the simulated box ends in and how deep it sinks."""
    cfg, th, _ = load(r['camera'])
    s = r['start_state']
    st = S.state(s['position_m'], s['quaternion_xyzw'], s['linear_velocity_m_s'], s['angular_velocity_rad_s'])
    times, qs, vs = S.rollout(r['simulator'], cfg, r['friction'], st, float(th['times'][-1]) + 0.3, True)
    M._models.clear()
    hd = np.array(cfg['box']['dimensions_m']) / 2
    corners = np.array([[sx * hd[0], sy * hd[1], sz * hd[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    Rm = R.from_quat(qs[-1, 3:7]).as_matrix()
    zc, low = np.sort((corners @ Rm.T)[:, 2] + qs[-1, 2]), S.lowest_z(cfg, qs)
    e = evaluate(r['simulator'], cfg, th, r['friction'], st, classes(r['camera'], th['frames']))
    return dict(end_tilt_deg=round(float(tilt_deg(qs[-1:, 3:7])[0]), 3), end_centre_height_mm=round(1000 * float(qs[-1, 2]), 3), end_bottom_corner_heights_mm=r3(1000 * zc[:4], 2),
                end_speed_mm_s=round(1000 * float(np.linalg.norm(vs[-1, :3])), 3), deepest_corner_mm=round(1000 * float(low.min()), 2), deepest_corner_at_s=round(float(times[int(np.argmin(low))]), 3),
                lowest_centre_height_mm=round(1000 * float(qs[:, 2].min()), 2), box_axes_z_components_simulated=r3(Rm[2], 4),
                box_axes_z_components_observed_last_5_rows=r3(R.from_quat(th['quaternions'][-5:]).as_matrix()[:, 2, :].mean(0), 4), cost_from_the_rounded_start_state=e['cost'])


NOTES = ['The fitted window is the clip\'s stored window (left rows 1954-1968, right 1955-1968): it starts about 100 ms after the first table contact (landing 162 ms after the release, '
         'row 1954 at 264 ms); the landing row 1953 is flagged in both cameras and is in no observation file, so the impact itself is not fitted.',
         'Parts by the stored sheet: tumbling = rows 1954-1956 (box 43-79 deg from flat), slide = 1957-1959, rest = 1960-1968. In the window the box makes one quarter turn about its long axis.',
         'stop error: the simulated position at the last observed row against the mean of the last five observed rows. The 12 start values are fitted on the same rows: a fit residual, not a prediction.',
         'same faces: the sequence of box axes pointing up (sim_only_study.face_up), simulated every 1 ms and at the observed rows, against the observed sequence of that camera.',
         'rest_state: each fit\'s stored start state simulated again without fitting (the state the simulated box ends in; the cost changes a little with the rounding of the stored state).',
         'seeds are optimizer seeds (the first ensemble); the data and the start guess are the same in every seed.']


def finish(journal):
    recs = read_journal(journal) or (json.load(open(OUT))['fits'] if OUT.exists() else [])   # without the journal: the fits of the stored result
    if not recs:
        raise SystemExit('no fits in the journal and no stored result: nothing written')
    good = [r for r in recs if 'error' not in r]
    for r in good:
        r['rest_state'] = rest_state(r)
    table = []
    for cam in CAMS:
        for sim in SIMS:
            for mode in MODES:
                g = sorted([r for r in good if (r['camera'], r['simulator'], r['friction_mode']) == (cam, sim, mode)], key=lambda r: r['seed'])
                if not g:
                    continue
                b = min(g, key=lambda r: r['cost'])
                per = lambda fn: [fn(r) for r in g]
                table.append(dict(camera=cam, simulator=sim, friction_mode=mode, seeds=per(lambda r: r['seed']), best_seed=b['seed'], friction=b['friction'], cost=b['cost'],
                                  rms_position_mm=b['fit']['rms_position_mm'], rms_rotation_deg=b['fit']['rms_rotation_deg'],
                                  moving_rows_rms_position_mm=b['fit']['moving']['rms_position_mm'], moving_rows_rms_rotation_deg=b['fit']['moving']['rms_rotation_deg'],
                                  tumbling_rows_rms_position_mm=b['fit']['tumbling']['rms_position_mm'], tumbling_rows_rms_rotation_deg=b['fit']['tumbling']['rms_rotation_deg'],
                                  rest_rows_rms_position_mm=b['fit']['rest']['rms_position_mm'], rest_rows_rms_rotation_deg=b['fit']['rest']['rms_rotation_deg'],
                                  stop_error_mm=b['fit']['stop']['error_mm'], stop_error_along_travel_mm=b['fit']['stop']['error_along_travel_mm'], same_faces=b['fit']['faces']['same'],
                                  simulated_faces=b['fit']['faces']['simulated_1ms'], observed_faces=b['fit']['faces']['observed'],
                                  sim_stop_time_s=b['fit']['stop']['sim_stop_time_s'], observed_stop_between_s=b['fit']['stop']['observed_stop_between_s'], on_a_bound=b['on_a_bound'],
                                  start_speed_m_s=b['start_state']['speed_m_s'], start_spin_rad_s=b['start_state']['spin_rad_s'],
                                  cost_tumbling_slide_rest=[b['fit']['tumbling']['cost'], b['fit']['slide']['cost'], b['fit']['rest']['cost']],
                                  sim_rest_tilt_deg=b['rest_state']['end_tilt_deg'], sim_rest_centre_height_mm=b['rest_state']['end_centre_height_mm'], sim_deepest_corner_mm=b['rest_state']['deepest_corner_mm'],
                                  per_seed=dict(cost_moving_rows=per(lambda r: round(r['fit']['moving']['cost'], 3)), cost_rest_rows=per(lambda r: r['fit']['rest']['cost']),
                                                sim_rest_tilt_deg=per(lambda r: r['rest_state']['end_tilt_deg']), sim_deepest_corner_mm=per(lambda r: r['rest_state']['deepest_corner_mm']),friction=per(lambda r: r['friction']), cost=per(lambda r: r['cost']), rms_position_mm=per(lambda r: r['fit']['rms_position_mm']),
                                                rms_rotation_deg=per(lambda r: r['fit']['rms_rotation_deg']), stop_error_mm=per(lambda r: r['fit']['stop']['error_mm']),
                                                same_faces=per(lambda r: r['fit']['faces']['same']), start_speed_m_s=per(lambda r: r['start_state']['speed_m_s']),
                                                start_spin_rad_s=per(lambda r: r['start_state']['spin_rad_s']), on_a_bound=per(lambda r: r['on_a_bound']))))
    import mujoco, scipy
    out = dict(test='real tumbling throw ' + CLIP + ' fitted with SIMPLE and MuJoCo, friction fixed at the slide value and free', date=time.strftime('%Y-%m-%d'), script='scripts/sim_comparison/real_tumble_test.py',
               settings=dict(slide_friction={c: CAMS[c]['slide_friction'] for c in CAMS}, observation_weights=S.BASE['observation_weights'], start_bounds=S.BASE['initial_state'], friction_bounds=S.BASE['friction']['bounds'],
                             box=S.BASE['box'], dt=S.BASE['dt'], optimizer='optimizers.optimize EKI, 96 members, 2304 evaluations, initial_std 0.08, adaptive step (sim_only_study.eki_fit); seeds = optimizer seeds',
                             simulators='mujoco_fit.SIMS: SIMPLE (video_sysid.rollout) and MuJoCo baseline (elliptic cone, condim 3, default soft contact)',
                             versions=dict(mujoco=mujoco.__version__, numpy=np.__version__, scipy=scipy.__version__), blas=os.environ.get('OPENBLAS_CORETYPE') or 'auto'),
               fits_run=len(recs), fits_failed=[r for r in recs if 'error' in r], fit_seconds_sum=round(sum(r.get('seconds', 0) for r in good), 1),
               batches_wall_s=sorted({(r['started'], max(x['finished'] for x in recs if x['started'] == r['started'])) for r in recs}),
               notes=NOTES, data=describe(), table=table, fits=good)
    out['batches_wall_s'] = [round(b - a, 1) for a, b in out['batches_wall_s']]
    json.dump(S.plain(out), open(OUT, 'w'), indent=1)
    print('wrote', OUT, 'fits', len(recs), 'failed', len(out['fits_failed']), 'wall per batch', out['batches_wall_s'])
    for r in table:
        print(f"{r['camera']:5s} {r['simulator']:7s} {r['friction_mode']:5s} | moving-row cost per seed {r['per_seed']['cost_moving_rows']} rest-row cost {r['per_seed']['cost_rest_rows']} | simulated rest tilt deg {r['per_seed']['sim_rest_tilt_deg']} "
              f"deepest corner mm {r['per_seed']['sim_deepest_corner_mm']} | stop mm {r['per_seed']['stop_error_mm']} | start speed {r['per_seed']['start_speed_m_s']} spin {r['per_seed']['start_spin_rad_s']}")
    print('camera sim     mode  | friction per seed            | cost per seed                 | best: rms mm / deg | moving mm / deg | tumbling mm / deg | stop mm (along) | faces | bound')
    for r in table:
        print(f"{r['camera']:5s} {r['simulator']:7s} {r['friction_mode']:5s} | {str(r['per_seed']['friction']):28s} | {str(r['per_seed']['cost']):29s} | {r['rms_position_mm']:6.2f} / {r['rms_rotation_deg']:5.2f} | "
              f"{r['moving_rows_rms_position_mm']:6.2f} / {r['moving_rows_rms_rotation_deg']:5.2f} | {r['tumbling_rows_rms_position_mm']:6.2f} / {r['tumbling_rows_rms_rotation_deg']:5.2f} | "
              f"{r['stop_error_mm']:5.2f} ({r['stop_error_along_travel_mm']:+.2f}) | {r['same_faces']} {r['per_seed']['same_faces']} | {r['on_a_bound']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--describe', action='store_true')
    ap.add_argument('--fits', default='')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--journal', default='/sebtmp/tumble_real/journal.jsonl')
    ap.add_argument('--finish', action='store_true')
    a = ap.parse_args()
    if a.describe:
        D = S.plain(describe())
        json.dump(D, open(str(Path(a.journal).parent / 'describe.json'), 'w'), indent=1)
        for k in ('plan', 'whole_motion_sheet_summary', 'rows_per_phase_whole_motion'):
            print(k, json.dumps(D[k]))
        for cam in CAMS:
            w = D['fit_window'][cam]
            print(cam, json.dumps({k: v for k, v in w.items() if k != 'rows'}))
            for r in w['rows']:
                print('   ', json.dumps(r))
        for r in D['left_right']['rows']:
            print('  LR', json.dumps(r))
        print('LR summary', json.dumps(D['left_right']['summary']))
        for k, e in D['start_guess_rollout_at_the_slide_friction'].items():
            print('guess', k, json.dumps({x: e[x] for x in ('cost', 'rms_position_mm', 'rms_rotation_deg', 'tumbling', 'slide', 'rest', 'stop', 'faces', 'contact')}))
    if a.fits:
        run([int(s) for s in a.fits.split(',')], a.workers, a.journal)
    if a.finish:
        finish(a.journal)


if __name__ == '__main__':
    main()
