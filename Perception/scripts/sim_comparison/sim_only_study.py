"""Simulation-only study (2026-12-09): how much do SIMPLE and MuJoCo differ on the motions of the friction fits, and does that difference
matter next to the measurement noise? No camera data: every 'observation' here is a simulated pose series.

Simulators, box, contact settings, cost: those of mujoco_fit.py (same folder), unchanged and called through M.SIMS: SIMPLE = scripts/video_sysid.py
rollout (native stepping, 4 contact points, ADMM 1000 iterations / 1e-6), MuJoCo 3.16 = mj_rollout 'baseline' (implicitfast, Newton, elliptic
cone, condim 3, solref 0.02 1, solimp 0.9 0.95 0.001 0.5 2: MuJoCo's default soft contact); time step 1 ms, gravity 9.81, rigid table z = 0.
Objects: the butter box of the white-paper fit config (results/friction/configs/first_pass_eki.yaml: 96.2 x 47.3 x 26 mm, 0.085 kg) and the
week-4 cube (0.1 m, 1 kg; SysID/scripts/task.py TOSS_STATES tilted_3d and tilted_high_spin, the two motions of the week-4 cross-simulator test).

Motions
  slide_pure   the box flat on its large face, pure translation 0.5 / 1.0 / 1.5 m/s, long axis along (0 deg) or across (90 deg) the travel; closed
               form v0^2 / (2 mu g)
  slide_real   the 19 start states of the stored white-paper EKI fit (results/friction/fits/first_pass/eki/summary.json) made flat: z = half the
               thickness, rotation about z only, in-plane velocity and yaw rate kept (speed 0.69-1.33 m/s, yaw rate -4.1..+3.2 rad/s)
  slide_raw    the same 19 start states as fitted (with their height offset, tilt, vertical velocity and tilt rates)
  tumbles      cube_tilted_3d, cube_tilted_high_spin (week 4), box_tumble_c (the box released 0.15 m up with spin: lands on an edge and turns
               over several faces, the same face sequence in both simulators), box_tumble_e (a faster spin; the face sequences differ: A only)
A  rollout difference: same start state and friction in every simulator of M.SIMS, friction 0.2 / 0.35 / 0.5 / 0.7 / 1.0.
B  cross-fit without noise: 30 Hz poses from simulator X (window: until the box rests + 0.3 s, as the pipeline's rest_kept_s; the cube: 2 s as
   in week 4), fitted with simulator Y, all four pairs. Two estimators: 'scan' = friction only with the TRUE start state (the week-4 protocol),
   cost on a 0.01 grid over the bounds, then mujoco_fit.fine_scan (robust cubic through a +-0.02 scan at 0.0005); 'eki' = the real procedure:
   friction + 12 start values per throw, video_sysid's parameter layout, bounds, residual and rejection rule, optimizers.optimize EKI with the
   pipeline's ensemble / budget rule (scripts/friction.py: 1 throw = 96 members, 2304 evaluations; 15 throws = 256 members, 7424 evaluations),
   start guess = first observed pose + local-fit velocities (slides: the pipeline's recipe, quadratic over 5 rows / rotation slope over 5 rows;
   throws that start in the air: gravity parabola through the first rows in the air and the spin from the first 3 rows, as whole_throw_test.py).
C  noise: independent Gaussian noise per row (position per axis, rotation vector per axis) on the same noise-free poses, the same noise draws
   for both sources and both fitting simulators (paired), single throws and the 15-throw set fitted jointly.
   Levels: 'empirical' 1.0 mm / 1.3 deg per axis (what reproduces the residuals of the stored real fits: 1.7 mm / 2.2 deg rms per row),
   'brief' 3 mm / 3 deg per axis (the level asked for; about three times the real residuals).
   Stages: C1 / C2 = single slides at friction 0.35 (20 seeds, 3 throws: slowest, fastest spin, fastest); C1J01 = joint fits of seeds 0-1 with
   the pipeline's full budget, C1J = seeds 2-19 stopped after JOINT_ITER ensemble updates (every joint fit of a set is read after the same
   number of updates, the fewest any of its fits ran; the history of the full-budget fits shows what that costs), CHK = seed 0 once more with
   the short budget; C1T = one tumbling throw (box and cube); C1X = single slides at friction 0.5 / 0.7 / 1.0 (10 seeds); C1XJ = joint fits at
   0.7 and C2JN = joint fits at the 'brief' level (EXTRA_SEEDS seeds each). The stored results: JOINT_ITER = 16 for C1J and CHK, and
   JOINT_ITER=12 EXTRA_SEEDS=5 in the environment for C1XJ and C2JN (12 updates, seeds 0-4).

Runs inside the SIMPLE container on Jedi (it also holds MuJoCo 3.16), main/ mounted at /workspace, SysID/scripts at /mnt, a scratch folder
at /sebtmp for the journal of finished tasks (one JSON line per task; a rerun skips what the journal holds; every task in its own process):
  D=/data/franka/sebasmp; E=/opt/conda/envs/simple; UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp nice -n 19 $D/venv/bin/udocker --quiet run --nobanner \
    --volume=$D/main:/workspace --volume=$D/Physics-Grounded_WMs/SysID/scripts:/mnt --volume=$D/tmp:/sebtmp --workdir=/workspace/Perception \
    --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1 \
    --env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 \
    --env=PATH=$E/bin:/opt/conda/bin:/usr/bin:/bin simple python scripts/sim_comparison/sim_only_study.py --run A,B,C1J01,C1,C1J,CHK,C1T,C1X,C2 --workers 22
  ... sim_only_study.py --finish [--journal a,b] [--isaac-journal c]   # tables -> sim_only_study.json, figures -> sim_only_study_A.png, _B.png, _C.png
Not with OPENBLAS_CORETYPE=Haswell (run_jedi.sh sets it for the white-paper numbers): in the container numpy's matmul then ends in a segmentation
fault from about 96 x 366 on (OpenBLAS 0.3.34), which is the EKI update of the cube and of every joint fit.
Stage A with Isaac Sim as a third simulator: on the host in sim_env with the workers of run_jedi.sh (ISAAC=1, SIM_WORKER_SIMPLE / SIM_WORKER_ISAAC
set as there), --run A --inline --journal <its own file>; --finish --isaac-journal <that file> stores it as A_with_isaac."""
import os, sys
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse, json, time, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, 'scripts/sim_comparison')
import mujoco_fit as M
VS = M.VS

OUT = Path('results/tests/sim_comparison')
SYSID = os.environ.get('SYSID_SCRIPTS', '/mnt')
MUS = [0.2, 0.35, 0.5, 0.7, 1.0]
PAIRS = [('simple', 'simple'), ('simple', 'mujoco'), ('mujoco', 'mujoco'), ('mujoco', 'simple')]   # (source X, fitting simulator Y)
LEVELS = {'empirical': dict(position_m=0.0010, rotation_deg=1.3), 'brief': dict(position_m=0.0030, rotation_deg=3.0)}
REST_S, HZ = 0.30, 30.0
BASE = {k: v for k, v in VS.load_config(str(M.FRICTION / 'configs' / 'first_pass_eki.yaml')).items() if not k.startswith('_')}
G = float(BASE['gravity_m_s2'])
CUBE_TOSSES = {'cube_tilted_3d': ((0, 0, .25), (25, 30, 15), (.9, .3, .5), (12, 18, 8)),          # SysID/scripts/task.py TOSS_STATES
               'cube_tilted_high_spin': ((.10, 0, .40), (25, 30, 15), (1.1, -.3, 1.0), (10, 40, -6))}
BOX_TOSSES = {'box_tumble_c': ((0, 0, .15), (30, 40, 20), (1.0, .4, .5), (15, 25, 8)),
              'box_tumble_e': ((0, 0, .10), (15, 35, 10), (1.3, .2, .2), (5, 30, 5))}


def cfg_for(obj, mu_true=None):
    """The fit config of the white-paper fits for the box, or the same with the week-4 cube as the body. The friction bounds are the real
    ones (0.05-1.0) except for a true friction of 1.0, where the upper bound is 1.5 so that the answer does not sit on the bound."""
    c = json.loads(json.dumps(BASE))
    if obj == 'cube':
        c['box'] = dict(c['box'], dimensions_m=[0.1, 0.1, 0.1], mass_kg=1.0)
    if mu_true is not None and mu_true >= 0.99:
        c['friction'] = dict(c['friction'], bounds=[0.05, 1.5])
    return c


def state(p, q, v, w):
    return dict(position=np.array(p, float), quaternion=np.array(q, float), linear_velocity=np.array(v, float), angular_velocity=np.array(w, float))


def toss(spec):
    p, e, v, w = spec
    return state(p, R.from_euler('xyz', e, degrees=True).as_quat(), v, w)


def real_starts():
    """The start states of the stored white-paper EKI fit (left camera), as fitted ('raw') and made flat ('flat')."""
    s = json.load(open(M.FRICTION / 'fits' / 'first_pass' / 'eki' / 'summary.json'))
    h, out = BASE['box']['dimensions_m'][2] / 2, []
    for t in s['throws']:
        i = t['initial_state']
        raw = state(i['position_m'], i['quaternion_xyzw'], i['linear_velocity_m_s'], i['angular_velocity_rad_s'])
        Rm = R.from_quat(raw['quaternion']).as_matrix()
        flat = state([raw['position'][0], raw['position'][1], h], R.from_euler('z', np.arctan2(Rm[1, 0], Rm[0, 0])).as_quat(),
                     [raw['linear_velocity'][0], raw['linear_velocity'][1], 0.0], [0.0, 0.0, raw['angular_velocity'][2]])
        out.append(dict(name=t['name'][-8:], rows=int(t['rows']), raw=raw, flat=flat, speed=float(np.linalg.norm(flat['linear_velocity']))))
    return out


def fit_set():
    """The 15 throws of the joint fits: the 19 of the white-paper fit without the 4 with the fewest observed rows, sorted by start speed."""
    s = sorted(real_starts(), key=lambda x: -x['rows'])[:15]
    return sorted(s, key=lambda x: x['speed'])


REPS5, REPS3 = [0, 2, 7, 12, 14], [0, 7, 14]   # positions in fit_set(): slowest .. fastest


# --------------------------------------------------------------------------------------------------------------------- simulated observations
def rollout(sim, cfg, mu, st, duration, velocities=False):
    return M.SIMS[sim].rollout(cfg, float(mu), st, float(duration), velocities)


def stop_time(times, vs):
    """The first time after which the body stays slower than 10 mm/s and 0.5 rad/s (nan: not within the series)."""
    moving = np.flatnonzero((np.linalg.norm(vs[:, :3], axis=1) > 0.01) | (np.linalg.norm(vs[:, 3:], axis=1) > 0.5))
    if not len(moving):
        return 0.0
    return float(times[moving[-1] + 1]) if moving[-1] + 1 < len(times) else float('nan')


def lowest_z(cfg, qs):
    hd = np.array(cfg['box']['dimensions_m']) / 2
    corners = np.array([[sx * hd[0], sy * hd[1], sz * hd[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    Rm = R.from_quat(qs[:, 3:7]).as_matrix()
    return (np.einsum('nij,kj->nki', Rm, corners)[:, :, 2] + qs[:, 2:3]).min(1)


def observe(sim, cfg, mu, st, t_max, window='rest'):
    """Noise-free 30 Hz poses of one throw from simulator `sim`: until the box rests + REST_S ('rest') or for t_max ('full')."""
    times, qs, vs = rollout(sim, cfg, mu, st, t_max, True)
    M._models.clear()
    ts = stop_time(times, vs)
    t_end = t_max if window == 'full' or not np.isfinite(ts) else min(t_max, ts + REST_S)
    t_obs = np.arange(0.0, t_end + 1e-9, 1.0 / HZ)
    p, Rm = VS.sample(times, qs, t_obs)
    low = lowest_z(cfg, qs)
    hit = np.flatnonzero(low < 5e-4)
    t_contact = float(times[hit[0]]) if len(hit) else float('inf')
    return dict(times=t_obs, positions=p, quaternions=Rm.as_quat(), stop_time=ts, n_air=int(np.sum(t_obs < t_contact - 1e-9)), truth=st)


def add_noise(th, level, seed, idx):
    """Independent Gaussian noise per row: position per axis, rotation as a rotation vector per axis in the body frame. The draws depend on
    (seed, idx) only, so that every source and every fitting simulator sees the same noise."""
    if level is None:
        return th
    z = np.random.default_rng([int(seed), int(idx), 20261209]).standard_normal((400, 6))
    n, L = len(th['times']), LEVELS[level]
    q = (R.from_quat(th['quaternions']) * R.from_rotvec(np.radians(L['rotation_deg']) * z[:n, 3:])).as_quat()
    return dict(th, positions=th['positions'] + L['position_m'] * z[:n, :3], quaternions=q)


def with_guess(th, name):
    """The start guess of video_sysid.initial_guess: first observed pose + local-fit velocities. On the table: the pipeline's recipe (quadratic
    over the first 5 rows, else a line over 3; rotation slope over 5 rows, else 3). Released in the air (at least 2 rows before the first
    contact): a gravity parabola through the first rows in the air (at most 5) and the spin from the first 3 rows."""
    t, P, Q = th['times'], th['positions'], th['quaternions']
    n = len(t)
    if th['n_air'] >= 2:
        k = min(th['n_air'], 5)
        A = np.c_[np.ones(k), t[:k]]
        c = [np.linalg.lstsq(A, y, rcond=None)[0] for y in (P[:k, 0], P[:k, 1], P[:k, 2] + 0.5 * G * t[:k] ** 2)]
        v0 = np.array([c[0][1], c[1][1], c[2][1]])
        j = min(n, 3)
        rv = (R.from_quat(Q[:j]) * R.from_quat(Q[0]).inv()).as_rotvec()
        w0 = (t[:j, None] * rv).sum(0) / (t[:j] ** 2).sum()
    else:
        w, order = (5, 2) if n >= 5 else (3, 1)
        v0 = np.linalg.lstsq(np.vander(t[:w], order + 1, increasing=True), P[:w], rcond=None)[0][1]
        j = 5 if n >= 5 else 3
        rv = (R.from_quat(Q[:j]) * R.from_quat(Q[0]).inv()).as_rotvec()
        w0 = np.linalg.lstsq(np.stack([t[:j], np.ones(j)], 1), rv, rcond=None)[0][0]
    return dict(name=name, times=t, positions=P, quaternions=Q, v0_fit=v0, w0_fit=w0, truth=th['truth'], n_air=int(th['n_air']), stop_time=th['stop_time'])


# --------------------------------------------------------------------------------------------------------------------- the two estimators
def rms_of(cfg, r):
    w = cfg['observation_weights']
    r = np.asarray(r).reshape(-1, 6)
    return (round(1000 * float(np.sqrt(np.mean(np.sum((r[:, :3] * w['position_m']) ** 2, 1)))), 3),
            round(float(np.degrees(np.sqrt(np.mean(np.sum((r[:, 3:] * w['rotation_rad']) ** 2, 1))))), 3))


def residual_at(sim, cfg, throws, starts, mu):
    V, parts = M.SIMS[sim], []
    for th, st in zip(throws, starts):
        q = M.throw_residuals(V, cfg, th, st, float(mu))
        if q is None:
            return None
        parts.append(np.c_[q['dp'], q['dr']].ravel())
    M._models.clear()
    return np.concatenate(parts)


def scan_fit(sim, cfg, throws, starts, mu_true, coarse=None):
    """Friction only, start states given: the whitened cost on a 0.01 grid over the bounds (coarse: the per-throw curves, when already made),
    then mujoco_fit.fine_scan around the lowest grid point. friction = the minimum of its robust cubic when that lies inside the window, else
    the lowest scanned point."""
    V = M.SIMS[sim]
    lo, hi = cfg['friction']['bounds']
    grid = np.round(np.arange(lo, hi + 1e-9, 0.01), 4)
    if coarse is None:
        coarse = np.array([M.whitened_cost(V, cfg, throws, starts, float(m)) for m in grid])
    centre = float(grid[int(np.argmin(coarse))])
    fs = M.fine_scan(V, cfg, throws, starts, centre)
    M._models.clear()
    mu = fs['smooth']['friction'] if fs['smooth']['interior'] else fs['lowest_point']['friction']
    out = dict(friction=round(float(mu), 5), friction_coarse=centre, friction_lowest_point=fs['lowest_point']['friction'], smooth_interior=bool(fs['smooth']['interior']),
               cost_min=fs['lowest_point']['cost'], roughness_pct=fs['neighbour_step_median_pct'], rows=int(sum(len(th['times']) for th in throws)))
    for tag, m in (('fit', mu), ('true', mu_true)):
        r = residual_at(sim, cfg, throws, starts, m)
        if r is not None:
            out[f'cost_at_{tag}'] = round(0.5 * float(r @ r), 4)
            out[f'rms_position_mm_at_{tag}'], out[f'rms_rotation_deg_at_{tag}'] = rms_of(cfg, r)
    return out, grid, coarse


def make_residual(sim, cfg, throws, guesses):
    """video_sysid.residual_factory with the simulator as an argument: 6 whitened residuals per observed row; a start more than the tolerance
    inside the table, a failed or a non-finite rollout gives the all-REJECTED vector."""
    V, w, tol = M.SIMS[sim], cfg['observation_weights'], VS.start_tolerance(cfg)
    total = sum(6 * len(th['times']) for th in throws)

    def residual(theta):
        friction, states = VS.unpack(theta, guesses)
        parts = []
        for th, st in zip(throws, states):
            if VS.lowest_vertex_z(st['position'], st['quaternion'], cfg['box']['dimensions_m']) < -tol:
                return np.full(total, VS.REJECTED)
            try:
                times, qs = V.rollout(cfg, friction, st, th['times'][-1])
            except Exception:
                return np.full(total, VS.REJECTED)
            if not np.isfinite(qs).all():
                return np.full(total, VS.REJECTED)
            p, Rm = VS.sample(times, qs, th['times'])
            dp = (p - th['positions']) / w['position_m']
            dr = (Rm.inv() * R.from_quat(th['quaternions'])).as_rotvec() / w['rotation_rad']
            parts.append(np.c_[dp, dr].ravel())
        M._models.clear()
        r = np.concatenate(parts)
        return r if np.isfinite(r).all() else np.full(total, VS.REJECTED)
    return residual


def eki_fit(sim, cfg, throws, seed=0, iterations=None):
    """The real fit: friction + 12 start values per throw with optimizers.optimize EKI and the pipeline's settings (configs/pipeline.yaml
    friction.model, scripts/friction.py ensemble and budget rule). iterations: stop after that many ensemble updates instead of the rule's
    budget (the search path up to there is the same). history = the friction of the best candidate so far after every update."""
    sys.path.insert(0, SYSID)
    from optimizers import optimize
    initial, bounds, guesses = VS.layout(cfg, throws)
    dim = len(initial)
    ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
    pop = int(32 * np.ceil(4 * (dim + 1) / 32))
    budget = int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))
    if iterations:
        budget = min(budget, int(iterations) * (ens + 1))
    opts = dict(optimizer='eki', max_evaluations=budget, seed=int(seed), strict_budget=True, eki=dict(ensemble_size=ens, initial_std=0.08, step=1.0, adaptive=True, global_indices=[0]))
    f = make_residual(sim, cfg, throws, guesses)
    track = dict(n=0, best=np.inf, mu=None, r=None, hist=[], rejected=0)

    def residual(theta):
        r = f(theta)
        track['n'] += 1
        c = 0.5 * float(r @ r)
        if r[0] == VS.REJECTED:
            track['rejected'] += 1
        if c < track['best']:
            track.update(best=c, mu=float(theta[0]), r=r)
        if track['n'] % (ens + 1) == 0:
            track['hist'].append(round(track['mu'], 5))
        return r
    result = optimize(residual, initial, bounds, opts)
    friction, states = VS.unpack(result.x, guesses)
    rp, rr = rms_of(cfg, track['r'])
    out = dict(friction=round(float(friction), 5), cost=round(float(result.cost), 4), evaluations=int(track['n']), rejected=int(track['rejected']), ensemble=ens, budget=budget, parameters=dim,
               rows=int(sum(len(th['times']) for th in throws)), rms_position_mm=rp, rms_rotation_deg=rr, history=track['hist'], message=str(result.message)[:60])
    # the true start states with the true friction of the source, in the fitting simulator (a known candidate: the search should not end above its cost)
    truths = [th['truth'] for th in throws]
    out['start_speed_error_m_s'] = [round(float(np.linalg.norm(s['linear_velocity'][:2]) - np.linalg.norm(t['linear_velocity'][:2])), 4) for s, t in zip(states, truths)]
    out['start_height_error_mm'] = [round(1000 * float(s['position'][2] - t['position'][2]), 3) for s, t in zip(states, truths)]
    return out, truths


def cost_at_truth(sim, cfg, throws, truths, mu):
    r = residual_at(sim, cfg, throws, truths, mu)
    return None if r is None else round(0.5 * float(r @ r), 4)


# --------------------------------------------------------------------------------------------------------------------- A: rollout difference
def face_up(qs):
    Rz = R.from_quat(qs[:, 3:7]).as_matrix()[:, 2, :]
    a = np.argmax(np.abs(Rz), axis=1)
    f = 2 * a + (np.take_along_axis(Rz, a[:, None], 1)[:, 0] < 0)
    seq = [int(f[0])]
    for x in f:
        if x != seq[-1]:
            seq.append(int(x))
    return seq


def a_items(group):
    box, cube, h = cfg_for('box'), cfg_for('cube'), BASE['box']['dimensions_m'][2] / 2
    items = []
    if group == 'slide_pure':
        for v0 in (0.5, 1.0, 1.5):
            for head in (0, 90):
                items.append(dict(name=f'v{v0}_h{head}', cfg=box, start=state([0, 0, h], R.from_euler('z', head, degrees=True).as_quat(), [v0, 0, 0], [0, 0, 0]), v0=v0, kind='slide', series=(v0 == 1.0)))
    elif group in ('slide_real', 'slide_raw'):
        for k, s in enumerate(real_starts()):
            st = s['flat' if group == 'slide_real' else 'raw']
            items.append(dict(name=s['name'], cfg=box, start=st, v0=float(np.linalg.norm(st['linear_velocity'][:2])), kind='slide', series=(s['name'] in ('row00386', 'row01469'))))
    elif group == 'tumble':
        for n, spec in CUBE_TOSSES.items():
            items.append(dict(name=n, cfg=cube, start=toss(spec), kind='tumble', series=True))
        for n, spec in BOX_TOSSES.items():
            items.append(dict(name=n, cfg=box, start=toss(spec), kind='tumble', series=True))
    return items


def task_A(group, mu):
    out = []
    for it in a_items(group):
        t_max = it['v0'] / (mu * G) + 0.6 if it['kind'] == 'slide' else 2.5
        S = {}
        for sim in M.SIMS:
            S[sim] = rollout(sim, it['cfg'], mu, it['start'], t_max, True)
        M._models.clear()
        rec = dict(name=it['name'], kind=it['kind'], mu=mu, t_max=round(t_max, 3), sims={}, vs_simple={})
        for sim, (times, qs, vs) in S.items():
            d = qs[-1, :2] - qs[0, :2]
            turn = (R.from_quat(qs[-1, 3:7]) * R.from_quat(qs[0, 3:7]).inv()).as_rotvec()
            m = dict(travel_mm=round(1000 * float(np.linalg.norm(d)), 3), stop_time_s=stop_time(times, vs), end_xy_mm=[round(1000 * float(x), 2) for x in qs[-1, :2]], end_z_mm=round(1000 * float(qs[-1, 2]), 3),
                     end_speed_mm_s=round(1000 * float(np.linalg.norm(vs[-1, :3])), 3), end_spin_rad_s=round(float(np.linalg.norm(vs[-1, 3:])), 4), faces=face_up(qs),
                     net_turn_deg=round(float(np.degrees(np.linalg.norm(turn))), 2), yaw_turn_deg=round(float(np.degrees(turn[2])), 3),
                     path_turn_deg=round(float(np.degrees(np.sum(np.linalg.norm((R.from_quat(qs[1:, 3:7]) * R.from_quat(qs[:-1, 3:7]).inv()).as_rotvec(), axis=1)))), 1))
            if it['kind'] == 'slide':
                cf = it['v0'] ** 2 / (2 * mu * G)
                m.update(closed_form_mm=round(1000 * cf, 3), travel_minus_closed_form_mm=round(1000 * (float(np.linalg.norm(d)) - cf), 3), travel_minus_closed_form_pct=round(100 * (float(np.linalg.norm(d)) - cf) / cf, 3),
                         closed_form_stop_time_s=round(it['v0'] / (mu * G), 4))
            rec['sims'][sim] = m
        if it['kind'] == 'tumble':
            # the flight before the first contact of any simulator: the centre of mass against the parabola of the start state and, for the cube
            # (equal moments of inertia: the spin stays constant), the orientation against the constant-spin rotation
            st, tt = it['start'], S['simple'][0]
            first = {sim: float(tt[np.flatnonzero(lowest_z(it['cfg'], S[sim][1]) < 1e-4)[0]]) for sim in S}
            k = int(round((min(first.values()) - 0.002) / float(it['cfg']['dt'])))
            pa = st['position'] + np.outer(tt[:k + 1], st['linear_velocity']) + np.outer(0.5 * tt[:k + 1] ** 2, [0, 0, -G])
            rec['flight'] = dict(common_prefix_s=round(float(tt[k]), 3), first_contact_s=first, com_error_mm={sim: round(1000 * float(np.linalg.norm(S[sim][1][:k + 1, :3] - pa, axis=1).max()), 3) for sim in S},
                                 half_g_T_dt_mm=round(1000 * 0.5 * G * float(tt[k]) * float(it['cfg']['dt']), 3))
            if it['name'].startswith('cube'):
                Ra = R.from_rotvec(st['angular_velocity'] * tt[k]) * R.from_quat(st['quaternion'])
                rec['flight']['rotation_error_deg'] = {sim: round(float(np.degrees(np.linalg.norm((R.from_quat(S[sim][1][k, 3:7]).inv() * Ra).as_rotvec()))), 3) for sim in S}
        t, q0 = S['simple'][0], S['simple'][1]
        for sim, (times, qs, vs) in S.items():
            if sim == 'simple':
                continue
            dp = np.linalg.norm(qs[:, :3] - q0[:, :3], axis=1)
            da = np.degrees(np.linalg.norm((R.from_quat(q0[:, 3:7]).inv() * R.from_quat(qs[:, 3:7])).as_rotvec(), axis=1))
            k = np.arange(0, len(t), 33)
            a, b = rec['sims'][sim], rec['sims']['simple']
            c = dict(position_max_mm=round(1000 * float(dp.max()), 3), position_max_at_s=round(float(t[int(np.argmax(dp))]), 3), position_end_mm=round(1000 * float(dp[-1]), 3),
                     position_rms_30hz_mm=round(1000 * float(np.sqrt(np.mean(dp[k] ** 2))), 3), rotation_max_deg=round(float(da.max()), 3), rotation_end_deg=round(float(da[-1]), 3),
                     rotation_rms_30hz_deg=round(float(np.sqrt(np.mean(da[k] ** 2))), 3), travel_difference_mm=round(a['travel_mm'] - b['travel_mm'], 3),
                     travel_difference_pct=round(100 * (a['travel_mm'] - b['travel_mm']) / b['travel_mm'], 3) if b['travel_mm'] > 1 else None,
                     stop_position_difference_mm=round(1000 * float(np.linalg.norm(qs[-1, :2] - q0[-1, :2])), 3),
                     stop_position_difference_pct_of_travel=round(100 * 1000 * float(np.linalg.norm(qs[-1, :2] - q0[-1, :2])) / b['travel_mm'], 3) if b['travel_mm'] > 1 else None,
                     same_faces=bool(a['faces'] == b['faces']))
            if it.get('series'):
                c['series'] = dict(t=[round(float(x), 3) for x in t[::5]], position_mm=[round(1000 * float(x), 3) for x in dp[::5]], rotation_deg=[round(float(x), 3) for x in da[::5]])
            rec['vs_simple'][sim] = c
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------------------------------------- B and C tasks
def slide_data(X, mu, level=None, seed=0, which=None):
    cfg = cfg_for('box', mu)
    S = fit_set()
    idx = list(range(len(S))) if which is None else list(which)
    throws = []
    for i in idx:
        th = observe(X, cfg, mu, S[i]['flat'], S[i]['speed'] / (mu * G) + 0.6)
        throws.append(with_guess(add_noise(th, level, seed, i), S[i]['name']))
    return cfg, throws


def tumble_data(X, motion, mu, level=None, seed=0):
    cube = motion.startswith('cube')
    cfg = cfg_for('cube' if cube else 'box', mu)
    th = observe(X, cfg, mu, toss((CUBE_TOSSES if cube else BOX_TOSSES)[motion]), 2.0, 'full' if cube else 'rest')
    return cfg, [with_guess(add_noise(th, level, seed, 100 + sorted({**CUBE_TOSSES, **BOX_TOSSES}).index(motion)), motion)]


def task_B_scan(motion, X, Y, mu):
    if motion == 'slide':
        cfg, throws = slide_data(X, mu)
    else:
        cfg, throws = tumble_data(X, motion, mu)
    starts = [th['truth'] for th in throws]
    V = M.SIMS[Y]
    lo, hi = cfg['friction']['bounds']
    grid = np.round(np.arange(lo, hi + 1e-9, 0.01), 4)
    C = np.array([[M.whitened_cost(V, cfg, [th], [st], float(m)) for m in grid] for th, st in zip(throws, starts)])
    M._models.clear()
    joint, _, _ = scan_fit(Y, cfg, throws, starts, mu, C.sum(0))
    out = dict(joint=joint, throws=[th['name'] for th in throws], rows=[len(th['times']) for th in throws], grid=[float(g) for g in grid], coarse_cost=[round(float(c), 3) for c in C.sum(0)])
    if len(throws) > 1:
        out['single'] = [scan_fit(Y, cfg, [th], [st], mu, C[i])[0] for i, (th, st) in enumerate(zip(throws, starts))]
    return out


def task_eki(motion, X, Y, mu, level=None, seed=0, which=None, opt_seed=0, iterations=None):
    """One EKI fit: motion 'slide' (which = positions in fit_set(); None = all 15 jointly) or a tumble; level None = no noise."""
    if motion == 'slide':
        cfg, throws = slide_data(X, mu, level, seed, which)
    else:
        cfg, throws = tumble_data(X, motion, mu, level, seed)
    out, truths = eki_fit(Y, cfg, throws, opt_seed, iterations)
    out['cost_at_truth'] = cost_at_truth(Y, cfg, throws, truths, mu)
    out['throws'] = [th['name'] for th in throws]
    out['rows_in_the_air'] = [int(th['n_air']) for th in throws]
    out['source_stop_time_s'] = [th['stop_time'] for th in throws]
    return out


TASKS = dict(A=task_A, B_scan=task_B_scan, eki=task_eki)


def build(stages):
    """The task list of the named stages in the order they are handed out: A and the scans, the 15-throw joint fits with the pipeline's full
    budget, the other joint fits of the main noise level, the short fits, then the extra joint fits and the extra short fits (the long tasks
    first, so that the short ones fill the end)."""
    T, Q = [], {k: [] for k in ('full', 'joint', 'short', 'joint2', 'short2')}
    make = lambda stage, kind, a: dict(stage=stage, kind=kind, args=a, key=stage + '|' + kind + '|' + json.dumps(a, sort_keys=True))
    if 'A' in stages:
        for g in ('slide_pure', 'slide_real', 'slide_raw', 'tumble'):
            for mu in MUS:
                T.append(make('A', 'A', dict(group=g, mu=mu)))
    if 'B' in stages:
        for mu in MUS:
            for X, Y in PAIRS:
                T.append(make('B', 'B_scan', dict(motion='slide', X=X, Y=Y, mu=mu)))
                for m in ('cube_tilted_3d', 'cube_tilted_high_spin', 'box_tumble_c'):
                    T.append(make('B', 'B_scan', dict(motion=m, X=X, Y=Y, mu=mu)))
        for mu in MUS:
            for X, Y in PAIRS:
                for i in REPS5:
                    Q['short'].append(make('B', 'eki', dict(motion='slide', X=X, Y=Y, mu=mu, which=[i])))
        for mu in (0.35, 0.5, 0.7):
            for X, Y in PAIRS:
                for m in ('cube_tilted_3d', 'box_tumble_c'):
                    for s in (0, 1, 2):
                        Q['short'].append(make('B', 'eki', dict(motion=m, X=X, Y=Y, mu=mu, opt_seed=s)))
        for mu in (0.35, 0.5):
            for X, Y in PAIRS:
                Q['full'].append(make('B', 'eki', dict(motion='slide', X=X, Y=Y, mu=mu)))
    for stage, level in (('C1', 'empirical'), ('C2', 'brief')):
        joint = lambda seed, X, Y: dict(motion='slide', X=X, Y=Y, mu=0.35, level=level, seed=seed, **({} if seed < 2 else dict(iterations=JOINT_ITER)))
        if stage + 'J01' in stages:   # the 15-throw joint fits of seeds 0 and 1: the pipeline's full budget (their history shows what stopping earlier costs)
            Q['full'] += [make(stage + 'J', 'eki', joint(seed, X, Y)) for seed in (0, 1) for X, Y in PAIRS]
        if stage in stages:
            Q['short' if stage == 'C1' else 'short2'] += [make(stage, 'eki', dict(motion='slide', X=X, Y=Y, mu=0.35, level=level, seed=seed, which=[i])) for seed in range(20) for X, Y in PAIRS for i in REPS3]
        if stage + 'J' in stages:     # the other seeds: stopped after JOINT_ITER ensemble updates
            Q['joint'] += [make(stage + 'J', 'eki', joint(seed, X, Y)) for seed in range(2, 20) for X, Y in PAIRS]
        if stage + 'T' in stages:
            Q['short'] += [make(stage + 'T', 'eki', dict(motion=m, X=X, Y=Y, mu=0.35, level=level, seed=seed)) for seed in range(20) for X, Y in PAIRS for m in ('box_tumble_c', 'cube_tilted_3d')]
    if 'CHK' in stages:      # one joint fit of seed 0 stopped after JOINT_ITER updates: must equal the history of its full-budget run at that update
        Q['joint'] += [make('CHK', 'eki', dict(motion='slide', X='simple', Y='simple', mu=0.35, level='empirical', seed=0, iterations=JOINT_ITER))]
    if 'C1X' in stages:      # single-throw noise fits at the other frictions (empirical level, 10 seeds): where does the simulator difference pass the noise?
        Q['short2'] += [make('C1X', 'eki', dict(motion='slide', X=X, Y=Y, mu=mu, level='empirical', seed=seed, which=[i])) for seed in range(10) for mu in (0.5, 0.7, 1.0) for X, Y in PAIRS for i in REPS3]
    if 'C1XJ' in stages:     # 15-throw joint fits at friction 0.7, EXTRA seeds, JOINT_ITER updates
        Q['joint2'] += [make('C1XJ', 'eki', dict(motion='slide', X=X, Y=Y, mu=0.7, level='empirical', seed=seed, iterations=JOINT_ITER)) for seed in range(EXTRA) for X, Y in PAIRS]
    if 'C2JN' in stages:     # the brief's noise level, 15-throw joint fits, EXTRA seeds, JOINT_ITER updates
        Q['joint2'] += [make('C2J', 'eki', dict(motion='slide', X=X, Y=Y, mu=0.35, level='brief', seed=seed, iterations=JOINT_ITER)) for seed in range(EXTRA) for X, Y in PAIRS]
    return T + Q['full'] + Q['joint'] + Q['short'] + Q['joint2'] + Q['short2']


JOINT_ITER = int(os.environ.get('JOINT_ITER', 16))
EXTRA = int(os.environ.get('EXTRA_SEEDS', 5))


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run_task(task):
    t0 = time.time()
    try:
        result = plain(TASKS[task['kind']](**task['args']))
    except Exception:
        result = dict(error=traceback.format_exc())
    return dict(key=task['key'], stage=task['stage'], kind=task['kind'], args=task['args'], seconds=round(time.time() - t0, 2), blas=os.environ.get('OPENBLAS_CORETYPE') or 'auto', result=result)


def read_journal(paths):
    done = {}
    for p in paths:
        if Path(p).exists():
            for line in open(p):
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if 'error' not in r['result'] or r['key'] not in done:
                        done[r['key']] = r
    return done


def run(stages, workers, journal, limit=None, only=None, inline=False):
    """Every task in its own forked process, `workers` at a time: a task whose process dies (a crash inside a BLAS or simulator library) is
    recorded with that as its error and the others go on. One JSON line per finished task in the journal; tasks already there are skipped."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    tasks = build(stages)
    done = read_journal([journal])
    if only:
        tasks = [t for t in tasks if only in t['key']]
    todo = [t for t in tasks if t['key'] not in done or 'error' in done[t['key']]['result']]
    print(time.strftime('%H:%M:%S'), f'stages {stages}: {len(tasks)} tasks, {len(tasks) - len(todo)} in the journal, {len(todo[:limit] if limit else todo)} to run on {workers} worker(s)', flush=True)
    if limit:
        todo = todo[:limit]
    ctx, running, queue, t0, n = mp.get_context('fork'), {}, list(todo), time.time(), 0

    def child(task, conn):
        conn.send(run_task(task))
        conn.close()
    with open(journal, 'a') as f:
        def keep(r):
            nonlocal n
            n += 1
            f.write(json.dumps(r) + '\n')
            f.flush()
            res = r['result']
            brief = res.get('error', '').strip().splitlines()[-1:] if isinstance(res, dict) and 'error' in res else ''
            mu = res.get('friction') if isinstance(res, dict) else None
            print(time.strftime('%H:%M:%S'), f"{n}/{len(todo)} {r['stage']} {r['kind']} {json.dumps(r['args'], sort_keys=True)} {r['seconds']} s" + (f' friction {mu}' if mu is not None else '') + (f' ERROR {brief}' if brief else ''), flush=True)
        while inline and queue:      # in this process, one after the other (simulators served by worker processes are started once)
            keep(run_task(queue.pop(0)))
        while queue or running:
            while queue and len(running) < max(1, workers):
                t = queue.pop(0)
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=child, args=(t, b))
                p.start()
                b.close()
                running[a] = (p, t, time.time())
            for a in wait(list(running), timeout=10):
                p, t, ts = running.pop(a)
                try:
                    r = a.recv()
                except (EOFError, OSError):
                    p.join()
                    r = dict(key=t['key'], stage=t['stage'], kind=t['kind'], args=t['args'], seconds=round(time.time() - ts, 2), result=dict(error=f'the process of this task died (exit code {p.exitcode})'))
                a.close()
                p.join()
                keep(r)
    print(time.strftime('%H:%M:%S'), f'done: {n} tasks in {time.time() - t0:.0f} s', flush=True)


# --------------------------------------------------------------------------------------------------------------------- tables and figures
def _ok(recs, kind):
    return [r for r in recs if r['kind'] == kind and not (isinstance(r['result'], dict) and 'error' in r['result'])]


def _stats(x, nd=5):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=round(float(x.mean()), nd), sd=round(float(x.std(ddof=1)), nd) if len(x) > 1 else None, median=round(float(np.median(x)), nd),
                min=round(float(x.min()), nd), max=round(float(x.max()), nd))


def summarize_A(recs):
    A = dict(slide_pure={}, slide_real={}, slide_raw={}, tumble={}, series={})
    keys = ('position_max_mm', 'position_end_mm', 'rotation_max_deg', 'rotation_end_deg', 'travel_difference_mm', 'travel_difference_pct', 'stop_position_difference_mm', 'stop_position_difference_pct_of_travel')
    for r in _ok(recs, 'A'):
        g, mu, items = r['args']['group'], str(r['args']['mu']), r['result']
        others = [x for x in items[0]['sims'] if x != 'simple']
        strip = lambda c: {k: v for k, v in c.items() if k != 'series'}
        if g == 'tumble':
            for it in items:
                A['tumble'].setdefault(it['name'], {})[mu] = dict(
                    per_simulator={x: {k: v[k] for k in ('travel_mm', 'stop_time_s', 'faces', 'net_turn_deg', 'path_turn_deg', 'end_z_mm')} for x, v in it['sims'].items()},
                    flight=it.get('flight'), vs_simple={x: strip(c) for x, c in it['vs_simple'].items()})
        elif g == 'slide_pure':
            A[g][mu] = [dict(name=it['name'], per_simulator={x: {k: v[k] for k in ('travel_mm', 'closed_form_mm', 'travel_minus_closed_form_mm', 'travel_minus_closed_form_pct', 'stop_time_s', 'closed_form_stop_time_s')}
                                                             for x, v in it['sims'].items()}, vs_simple={x: strip(c) for x, c in it['vs_simple'].items()}) for it in items]
        else:
            agg = {x: {k: dict(median=round(float(np.median([it['vs_simple'][x][k] for it in items])), 3), min=round(float(np.min([it['vs_simple'][x][k] for it in items])), 3),
                               max=round(float(np.max([it['vs_simple'][x][k] for it in items])), 3)) for k in keys} for x in others}
            A[g][mu] = dict(throws=len(items), travel_mm_simple=_stats([it['sims']['simple']['travel_mm'] for it in items], 2), vs_simple=agg,
                            travel_minus_closed_form_pct={x: _stats([it['sims'][x]['travel_minus_closed_form_pct'] for it in items], 3) for x in items[0]['sims']},
                            per_throw=[dict(name=it['name'], travel_mm={x: it['sims'][x]['travel_mm'] for x in it['sims']}, yaw_turn_deg={x: it['sims'][x]['yaw_turn_deg'] for x in it['sims']},
                                            vs_simple={x: strip(c) for x, c in it['vs_simple'].items()}) for it in items])
        for it in items:
            for x, c in it['vs_simple'].items():
                if 'series' in c:
                    A['series'].setdefault(g + '/' + it['name'], {}).setdefault(x, {})[mu] = {k: v[::2] for k, v in c['series'].items()}
    return A


def summarize_B(recs):
    B = dict(scan={}, eki={})
    for r in _ok(recs, 'B_scan'):
        a, res = r['args'], r['result']
        d = dict(res['joint'])
        d.pop('roughness_pct', None)
        if 'single' in res:
            d['single_throws'] = _stats([q['friction'] for q in res['single']])
            d['single_values'] = [q['friction'] for q in res['single']]
        B['scan'].setdefault(a['motion'] + ('_joint15' if a['motion'] == 'slide' else ''), {}).setdefault(str(a['mu']), {})[a['X'] + '->' + a['Y']] = d
    for r in _ok(recs, 'eki'):
        if r['stage'] != 'B':
            continue
        a, res = r['args'], r['result']
        name = a['motion'] if a['motion'] != 'slide' else 'slide_single' if 'which' in a else 'slide_joint15'
        B['eki'].setdefault(name, {}).setdefault(str(a['mu']), {}).setdefault(a['X'] + '->' + a['Y'], []).append(
            dict(throw=res['throws'][0] if len(res['throws']) == 1 else f"{len(res['throws'])} throws", opt_seed=a.get('opt_seed', 0),
                 **{k: res[k] for k in ('friction', 'cost', 'cost_at_truth', 'rms_position_mm', 'rms_rotation_deg', 'evaluations', 'rejected', 'history')}))
    for name, by_mu in B['eki'].items():
        for mu, by_pair in by_mu.items():
            for pair, fits in list(by_pair.items()):
                fits.sort(key=lambda f: (f['opt_seed'], f['throw']))
                by_pair[pair] = dict(friction=_stats([f['friction'] for f in fits]), rms_position_mm=round(float(np.mean([f['rms_position_mm'] for f in fits])), 3),
                                     rms_rotation_deg=round(float(np.mean([f['rms_rotation_deg'] for f in fits])), 3), fits=fits)
    return B


def summarize_C(recs):
    """Per noise level, motion, friction and set size: the fitted friction per (source -> fitting simulator) and seed; its mean and standard deviation
    over the seeds (noise alone); the paired difference other-simulator fit minus own-simulator fit on the same noisy data (systematic)."""
    G = {}
    for r in _ok(recs, 'eki'):
        a, res = r['args'], r['result']
        if a.get('level') is None or r['stage'] == 'CHK':
            continue
        joint = a['motion'] == 'slide' and 'which' not in a
        setname = 'slide_joint15' if joint else ('slide_single/' + res['throws'][0]) if a['motion'] == 'slide' else a['motion']
        g = G.setdefault((a['level'], str(a['mu']), setname), {})
        g.setdefault(a['X'] + '->' + a['Y'], {})[a['seed']] = dict(friction=res['friction'], final=res['friction'], history=res['history'] if joint else None, updates=len(res['history']), read=len(res['history']),
                                                                 rms_position_mm=res['rms_position_mm'], rms_rotation_deg=res['rms_rotation_deg'], cost=res['cost'], cost_at_truth=res['cost_at_truth'])
    C = {}
    for (level, mu, setname), g in sorted(G.items()):
        if setname == 'slide_joint15':   # every fit of the set is read after the same number of ensemble updates: the fewest any of them ran, JOINT_ITER at most
            n = min([JOINT_ITER] + [v['updates'] for by_seed in g.values() for v in by_seed.values()])
            for by_seed in g.values():
                for v in by_seed.values():
                    v['friction'], v['read'] = (v['final'] if v['updates'] == n else v['history'][n - 1]), n
        e = dict(pairs={}, paired={})
        for pair, by_seed in g.items():
            seeds = sorted(by_seed)
            e['pairs'][pair] = dict(friction=_stats([by_seed[k]['friction'] for k in seeds]), values=[by_seed[k]['friction'] for k in seeds], seeds=seeds,
                                    rms_position_mm=round(float(np.mean([by_seed[k]['rms_position_mm'] for k in seeds])), 3), rms_rotation_deg=round(float(np.mean([by_seed[k]['rms_rotation_deg'] for k in seeds])), 3))
            if setname == 'slide_joint15':
                e['pairs'][pair]['read_after_updates'] = sorted({by_seed[k]['read'] for k in seeds})
                full = [k for k in seeds if by_seed[k]['updates'] > by_seed[k]['read']]
                e['pairs'][pair]['full_budget_check'] = [dict(seed=k, after_updates=by_seed[k]['read'], friction=by_seed[k]['friction'], full_budget=by_seed[k]['final'], updates=by_seed[k]['updates']) for k in full]
        for X in ('simple', 'mujoco'):
            Y = 'mujoco' if X == 'simple' else 'simple'
            own, other = g.get(X + '->' + X, {}), g.get(X + '->' + Y, {})
            both = sorted(set(own) & set(other))
            if both:
                d = np.array([other[k]['friction'] - own[k]['friction'] for k in both])
                e['paired'][f'{X} data: {Y} fit minus {X} fit'] = dict(n=len(both), mean=round(float(d.mean()), 5), sd=round(float(d.std(ddof=1)), 5) if len(d) > 1 else None,
                                                                         sem=round(float(d.std(ddof=1) / np.sqrt(len(d))), 5) if len(d) > 1 else None, values=[round(float(v), 5) for v in d])
        C.setdefault(level, {}).setdefault(mu, {})[setname] = e
    # the single throws pooled: the spread within a throw (noise alone) and the mean paired difference
    for level, by_mu in C.items():
        for mu, sets in by_mu.items():
            singles = [v for k, v in sets.items() if k.startswith('slide_single/')]
            if singles:
                pooled = dict(throws=len(singles), pairs={}, paired={})
                for pair in singles[0]['pairs']:
                    sds = [v['pairs'][pair]['friction']['sd'] for v in singles if pair in v['pairs'] and v['pairs'][pair]['friction']['sd'] is not None]
                    means = [v['pairs'][pair]['friction']['mean'] for v in singles if pair in v['pairs']]
                    pooled['pairs'][pair] = dict(sd_within_throw=round(float(np.sqrt(np.mean(np.square(sds)))), 5) if sds else None, mean=round(float(np.mean(means)), 5), n_per_throw=[v['pairs'][pair]['friction']['n'] for v in singles if pair in v['pairs']])
                for key in singles[0]['paired']:
                    vals = np.concatenate([v['paired'][key]['values'] for v in singles if key in v['paired']])
                    per = [v['paired'][key]['mean'] for v in singles if key in v['paired']]
                    pooled['paired'][key] = dict(n=int(len(vals)), mean=round(float(vals.mean()), 5), sd=round(float(vals.std(ddof=1)), 5) if len(vals) > 1 else None,
                                                 sem=round(float(vals.std(ddof=1) / np.sqrt(len(vals))), 5) if len(vals) > 1 else None,
                                                 mean_per_throw=per, rms_over_throws=round(float(np.sqrt(np.mean(np.square(per)))), 5))
                sets['slide_single_pooled'] = pooled
    return C


def summary_C(C):
    """One row per noise level, friction and set: the standard deviation of the fitted friction over the noise seeds when data and fit come from
    the same simulator (noise alone) and the mean paired difference other-simulator fit minus own-simulator fit on the same noisy data."""
    rows = []
    for level, by_mu in C.items():
        for mu, sets in sorted(by_mu.items(), key=lambda kv: float(kv[0])):
            for name, e in sets.items():
                if name.startswith('slide_single/'):
                    continue
                sd = {p: (v['sd_within_throw'] if name == 'slide_single_pooled' else v['friction']['sd']) for p, v in e['pairs'].items()}
                own = [x for x in (sd.get('simple->simple'), sd.get('mujoco->mujoco')) if x is not None]
                d = {k.split(' ')[0]: v for k, v in e['paired'].items()}
                noise = float(np.mean(own)) if own else None
                big = max([v.get('rms_over_throws', abs(v['mean'])) for v in d.values()], default=None)   # single throws: the size of the shift of one throw (its sign changes from throw to throw)
                rows.append(dict(level=level, friction=float(mu), set=name, seeds=max([v['n'] for v in d.values()], default=None), noise_sd_simple_fits_simple=sd.get('simple->simple'), noise_sd_mujoco_fits_mujoco=sd.get('mujoco->mujoco'),
                                 noise_sd=round(noise, 5) if noise else None, noise_sd_pct_of_friction=round(100 * noise / float(mu), 2) if noise else None,
                                 difference_on_simple_data=d.get('simple', {}).get('mean'), difference_on_simple_data_sem=d.get('simple', {}).get('sem'),
                                 difference_on_mujoco_data=d.get('mujoco', {}).get('mean'), difference_on_mujoco_data_sem=d.get('mujoco', {}).get('sem'),
                                 difference_per_throw_on_simple_data=d.get('simple', {}).get('mean_per_throw'), difference_per_throw_on_mujoco_data=d.get('mujoco', {}).get('mean_per_throw'),
                                 difference_rms_over_throws_on_simple_data=d.get('simple', {}).get('rms_over_throws'), difference_rms_over_throws_on_mujoco_data=d.get('mujoco', {}).get('rms_over_throws'),
                                 largest_difference_pct_of_friction=round(100 * big / float(mu), 2) if big is not None else None,
                                 largest_difference_over_noise_sd=round(big / noise, 2) if big is not None and noise else None))
    return rows


def check_shortened(recs):
    """The joint fit of seed 0 run again with the shortened budget against the history of its full-budget run at the same update."""
    short = [r for r in _ok(recs, 'eki') if r['stage'] == 'CHK']
    full = [r for r in _ok(recs, 'eki') if r['stage'] == 'C1J' and r['args'].get('seed') == 0 and r['args']['X'] == r['args']['Y'] == 'simple' and 'iterations' not in r['args']]
    if not short or not full:
        return None
    h, n = full[0]['result']['history'], len(short[0]['result']['history'])
    return dict(updates_shortened=n, shortened_friction=short[0]['result']['friction'], full_budget_history_at_that_update=h[n - 1] if len(h) >= n else None, full_budget_friction=full[0]['result']['friction'], updates_full=len(h))


INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']   # one hue, light to dark = friction low to high (checked as an ordinal ramp)
PAIR_LABEL = {'simple->simple': 'SIMPLE fits SIMPLE data', 'mujoco->mujoco': 'MuJoCo fits MuJoCo data', 'simple->mujoco': 'MuJoCo fits SIMPLE data', 'mujoco->simple': 'SIMPLE fits MuJoCo data'}
PAIR_ORDER = ['simple->simple', 'mujoco->mujoco', 'simple->mujoco', 'mujoco->simple']


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=10.5, loc='left')


def _pair_style(pair):
    X, Y = pair.split('->')
    own = X == Y
    return dict(color=M.COLOR[Y], marker='o' if own else 's', markerfacecolor=M.COLOR[Y] if own else 'white', markeredgecolor='white' if own else M.COLOR[Y], markeredgewidth=1.2 if own else 1.6, markersize=7, linewidth=1.5)


def _collisions(fig):
    """Text labels of a drawn figure whose boxes overlap or leave the figure (a check of the layout that needs no look at the image)."""
    from matplotlib.text import Text
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    items, skip = [], set()
    for ax in fig.axes:   # the labels of ticks outside the view exist but are not drawn
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 * (hi - lo) <= tick.get_loc() <= hi + 1e-9 * (hi - lo):
                    skip.update((id(tick.label1), id(tick.label2)))
    for t in fig.findobj(Text):
        if id(t) not in skip and t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(rd)
            if bb.width > 0 and bb.height > 0:
                items.append((t.get_text().replace('\n', ' ')[:28], bb))
    bad = [f'outside: {a}' for a, bb in items if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1:
                bad.append(f'{items[i][0]} | {items[j][0]}')
    return bad


def figures(S, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter
    made = []

    def save(fig, name):
        bad = _collisions(fig)
        print('layout', name, ('overlapping labels: ' + '; '.join(bad[:12])) if bad else 'no overlapping labels', flush=True)
        fig.savefig(out / name, dpi=140, facecolor='white')
        plt.close(fig)
        made.append(name)
    # ---- A: difference between the simulators over time
    panels = [('slide_pure/v1.0_h0', 'Flat slide, no spin\n1.0 m/s'), ('slide_real/row01469', 'Flat slide with spin\n1.07 m/s, -4.1 rad/s'),
              ('tumble/box_tumble_c', 'Box, thrown with spin\n(tumbles over 5 faces)'), ('tumble/cube_tilted_3d', 'Week-4 cube, tilted_3d\n(0.1 m, 1 kg)')]
    panels = [p for p in panels if p[0] in S['A']['series'] and 'mujoco' in S['A']['series'][p[0]]]
    if panels:
        fig, axes = plt.subplots(2, len(panels), figsize=(3.5 * len(panels), 6.2), sharex='col', squeeze=False)
        for j, (key, title) in enumerate(panels):
            ser = S['A']['series'][key]['mujoco']
            for i, (q, unit) in enumerate((('position_mm', 'mm'), ('rotation_deg', 'deg'))):
                ax = axes[i, j]
                for mu, col in zip(MUS, RAMP):
                    if str(mu) in ser:
                        ax.plot(ser[str(mu)]['t'], ser[str(mu)][q], color=col, linewidth=1.5, solid_capstyle='round')
                _style(ax, 'time since the start (s)' if i else None, ('position difference (mm)' if i == 0 else 'orientation difference (deg)') if j == 0 else None, title if i == 0 else None)
                ax.set_xlim(0, 0.8 if key.startswith('slide') else 2.0)
                ax.set_ylim(bottom=0)
        fig.legend(handles=[Line2D([], [], color=c, linewidth=2, label=f'{m}') for m, c in zip(MUS, RAMP)], title='friction', loc='center right', frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK2)
        fig.suptitle('SIMPLE against MuJoCo, same start state and friction: distance between the two simulated boxes', x=0.01, ha='left', color=INK, fontsize=12)
        fig.text(0.01, 0.005, 'Each panel has its own vertical scale. 1 ms steps; MuJoCo with its default soft contact; SIMPLE native stepping.', color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.02, 0.93, 0.95))
        save(fig, 'sim_only_study_A.png')
    # ---- B: recovered minus true friction, all four pairs
    cols = [('slide_joint15', 'slide_single', 'Flat slides'), ('box_tumble_c', 'box_tumble_c', 'Box, thrown with spin'), ('cube_tilted_3d', 'cube_tilted_3d', 'Week-4 cube, tilted_3d')]
    if S['B']['scan'] or S['B']['eki']:
        fig, axes = plt.subplots(2, len(cols), figsize=(4.3 * len(cols), 6.6), squeeze=False)
        for j, (scan_key, eki_key, title) in enumerate(cols):
            for i, (src, key) in enumerate((('scan', scan_key), ('eki', eki_key))):
                ax = axes[i, j]
                data = S['B'][src].get(key, {})
                for pair in PAIR_ORDER:
                    xs, ys, lo, hi = [], [], [], []
                    for mu in MUS:
                        e = data.get(str(mu), {}).get(pair)
                        if e is None:
                            continue
                        f = e['friction'] if src == 'scan' else e['friction']['mean']
                        xs.append(mu)
                        ys.append(f - mu)
                        lo.append((e['friction']['min'] - mu) if src == 'eki' else f - mu)
                        hi.append((e['friction']['max'] - mu) if src == 'eki' else f - mu)
                    if xs:
                        st = _pair_style(pair)
                        if src == 'eki':
                            ax.vlines(xs, lo, hi, color=st['color'], linewidth=1.2, alpha=0.6)
                        ax.plot(xs, ys, **st, label=PAIR_LABEL[pair])
                ax.axhline(0, color=AXIS, linewidth=1)
                what = ('friction only, true start state:\n' if src == 'scan' else 'EKI, start state fitted too:\n') + title + (' (15 jointly)' if key == 'slide_joint15' else ' (single throws)' if key == 'slide_single' else '')
                _style(ax, 'true friction' if i else None, 'recovered minus true friction' if j == 0 else None, what)
                ax.set_xticks(MUS)
        handles = [Line2D([], [], **_pair_style(p), label=PAIR_LABEL[p]) for p in PAIR_ORDER]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
        fig.suptitle('Noise-free cross-fit: poses from one simulator fitted with the other', x=0.01, ha='left', color=INK, fontsize=12)
        fig.text(0.01, 0.045, 'Each panel has its own vertical scale. Thin bars in the lower row: range over the 5 throws (slides) or the 3 optimizer seeds (tumbles).', color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        save(fig, 'sim_only_study_B.png')
    # ---- C: fitted friction over the noise seeds
    rows = []
    for level in ('empirical', 'brief'):
        sets = S['C'].get(level, {}).get('0.35', {})
        cells = []
        singles = sorted(k for k in sets if k.startswith('slide_single/'))
        if singles:
            cells.append(('one slide alone (3 throws shown side by side)', [sets[k] for k in singles]))
        if 'slide_joint15' in sets:
            cells.append(('15 slides fitted jointly', [sets['slide_joint15']]))
        for m, lab in (('box_tumble_c', 'box thrown with spin, one throw'), ('cube_tilted_3d', 'week-4 cube, one throw')):
            if m in sets:
                cells.append((lab, [sets[m]]))
        if cells:
            rows.append((level, cells))
    if rows:
        ncol = max(len(c) for _, c in rows)
        fig, axes = plt.subplots(len(rows), ncol, figsize=(4.4 * ncol, 3.6 * len(rows) + 0.9), squeeze=False)
        rng, drawn_x = np.random.default_rng(0), False
        for i, (level, cells) in enumerate(rows):
            L = LEVELS[level]
            for j in range(ncol):
                ax = axes[i, j]
                if j >= len(cells):
                    rows_x = [r for r in S['C_summary'] if r['level'] == 'empirical' and r['set'] == 'slide_single_pooled' and r['noise_sd']]
                    if j == ncol - 1 and len(rows_x) > 1 and not drawn_x:
                        drawn_x = True
                        x = [r['friction'] for r in rows_x]
                        ax.plot(x, [100 * r['noise_sd'] / r['friction'] for r in rows_x], color=INK2, marker='o', markersize=7, markeredgecolor='white', markeredgewidth=1.2, linewidth=1.5, label='scatter from the noise (sd)')
                        for key, pair, lab in (('difference_rms_over_throws_on_simple_data', 'simple->mujoco', 'shift, MuJoCo fits SIMPLE data'), ('difference_rms_over_throws_on_mujoco_data', 'mujoco->simple', 'shift, SIMPLE fits MuJoCo data')):
                            ax.plot(x, [100 * abs(r[key]) / r['friction'] for r in rows_x], **_pair_style(pair), label=lab)
                        ax.set_yscale('log')
                        ax.set_ylim(0.2, 30)
                        ax.set_yticks([0.3, 1, 3, 10, 30])
                        ax.set_yticklabels(['0.3', '1', '3', '10', '30'])
                        ax.yaxis.set_minor_formatter(NullFormatter())
                        _style(ax, 'true friction', 'percent of the true friction', 'one slide alone, noise 1 mm, 1.3 deg:' + chr(10) + 'noise scatter and simulator shift')
                        ax.legend(loc='lower right', frameon=False, fontsize=8.5, labelcolor=INK2)
                        ax.set_xticks(x)
                        ax.set_xticklabels([str(v) for v in x])
                    else:
                        ax.axis('off')
                    continue
                lab, groups = cells[j]
                for p, pair in enumerate(PAIR_ORDER):
                    st = _pair_style(pair)
                    for k, g in enumerate(groups):
                        if pair not in g['pairs']:
                            continue
                        v = np.array(g['pairs'][pair]['values'])
                        x0 = p + (k - (len(groups) - 1) / 2) * 0.26
                        ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(v)), v, s=30, color=st['color'] if st['marker'] == 'o' else 'white', edgecolor='white' if st['marker'] == 'o' else st['color'],
                                   linewidth=0.8 if st['marker'] == 'o' else 1.3, marker=st['marker'], alpha=0.9, zorder=2)
                        ax.errorbar([x0 + 0.115], [v.mean()], yerr=[v.std(ddof=1) if len(v) > 1 else 0.0], color=INK, marker='_', markersize=7, linewidth=1.3, capsize=2.5, zorder=3)
                ax.axhline(0.35, color=AXIS, linewidth=1)
                _style(ax, None, 'fitted friction' if j == 0 else None, f"{lab}\nnoise {1000 * L['position_m']:.0f} mm, {L['rotation_deg']:.1f} deg per axis")
                ax.set_xticks(range(4))
                ax.set_xticklabels(['SIMPLE fit\nSIMPLE data', 'MuJoCo fit\nMuJoCo data', 'MuJoCo fit\nSIMPLE data', 'SIMPLE fit\nMuJoCo data'], fontsize=8, color=INK2)
                ax.set_xlim(-0.6, 3.6)
                ax.grid(axis='x', visible=False)
        fig.suptitle('Friction 0.35 with measurement noise: one point per noise draw, the same draws in every column of points', x=0.01, ha='left', color=INK, fontsize=11.5)
        fig.text(0.01, 0.008, 'Black: mean and standard deviation. Grey line: the true friction 0.35. Filled circles: data and fit from the same simulator; open squares: fitted with the other simulator.' + chr(10) + 'Each panel has its own vertical scale. Lower right: standard deviation over the noise draws, and the mean shift of a throw when the other simulator fits it (rms over the 3 throws).',
                 color=INK2, fontsize=8.5, va='bottom')
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        save(fig, 'sim_only_study_C.png')
    return made


def finish(journals, out_json, draw=True, isaac_journal=''):
    recs = list(read_journal(journals).values())
    errors = [r['key'] for r in recs if isinstance(r['result'], dict) and 'error' in r['result']]
    S = dict(generated=time.strftime('%Y-%m-%dT%H:%M:%S'), script='scripts/sim_comparison/sim_only_study.py',
             settings=dict(dt=BASE['dt'], gravity_m_s2=G, box=BASE['box'], cube=dict(dimensions_m=[0.1, 0.1, 0.1], mass_kg=1.0), frictions=MUS, observation_hz=HZ, rest_kept_s=REST_S, noise_levels=LEVELS,
                           observation_weights=BASE['observation_weights'], start_state_bounds=BASE['initial_state'], friction_bounds=BASE['friction']['bounds'], friction_bounds_at_true_1_0=[0.05, 1.5],
                           contact_penetration_tolerance_m=BASE['contact_penetration_tolerance_m'], mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton',
                           simple_solver='ADMM max_iter 1000, precision 1e-6, 4 contact points', eki=dict(initial_std=0.08, step=1.0, adaptive=True, global_indices=[0], rule='ensemble = 32 ceil(max(dim + 1, 64) 1.25 / 32); budget = 256 ceil(max(24 ensemble, 10 pop) / 256), pop = 32 ceil(4 (dim + 1) / 32)',
                                                                                                         joint_fits_read_after_updates=f'the fewest updates any fit of the set ran, {JOINT_ITER} at most (C.<level>.<friction>.slide_joint15.pairs.<pair>.read_after_updates)'),
                           fit_set=[dict(name=x['name'], speed_m_s=round(x['speed'], 3), yaw_rate_rad_s=round(float(x['flat']['angular_velocity'][2]), 3)) for x in fit_set()],
                           single_throws_B=[fit_set()[i]['name'] for i in REPS5], single_throws_C=[fit_set()[i]['name'] for i in REPS3], tosses={**CUBE_TOSSES, **BOX_TOSSES},
                           environment={k: M.environment(k) for k in ('simple', 'mujoco')}),
             tasks=dict(finished=len(recs) - len(errors), failed=errors, cpu_hours=round(sum(r['seconds'] for r in recs) / 3600, 2),
                        openblas_coretype={k: sum(1 for r in recs if r.get('blas', 'Haswell') == k) for k in sorted({r.get('blas', 'Haswell') for r in recs})},
                        openblas_note='the first batch ran with OPENBLAS_CORETYPE=Haswell (as run_jedi.sh sets it); with that setting numpy matmul of about 96 x 366 and larger (OpenBLAS 0.3.34 dgemm in the '
                                      'container) ends in a segmentation fault, so every EKI fit of the cube and of 15 throws died there; everything after ran with the library\'s own kernel choice (auto)'),
             A=summarize_A(recs), B=summarize_B(recs), C=summarize_C(recs))
    S['C_summary'] = summary_C(S['C'])
    if isaac_journal and Path(isaac_journal).exists():   # stage A run again on the host with Isaac Sim as a third simulator (run_jedi.sh workers)
        ri = list(read_journal([isaac_journal]).values())
        S['A_with_isaac'] = {k: v for k, v in summarize_A(ri).items() if k != 'series'}
        S['A_with_isaac']['physx'] = M.PHYSX['baseline']
    S['check_shortened_joint_fit'] = check_shortened(recs)
    Path(out_json).write_text(json.dumps(plain(S), indent=1))
    print('wrote', out_json, 'tasks', S['tasks']['finished'], 'failed', len(errors), 'cpu hours', S['tasks']['cpu_hours'])
    if draw:
        print('figures', figures(S, Path(out_json).parent))
    return S



def test(which):
    """A few tasks one after the other, printed (before a sweep)."""
    cases = dict(
        a1=('A', dict(group='slide_pure', mu=0.35)), a2=('A', dict(group='tumble', mu=0.5)), a3=('A', dict(group='slide_real', mu=0.35)),
        s1=('B_scan', dict(motion='cube_tilted_3d', X='simple', Y='mujoco', mu=0.5)), s2=('B_scan', dict(motion='cube_tilted_3d', X='simple', Y='simple', mu=0.5)),
        s3=('B_scan', dict(motion='slide', X='simple', Y='mujoco', mu=0.35)),
        e1=('eki', dict(motion='slide', X='simple', Y='simple', mu=0.35, which=[7])), e2=('eki', dict(motion='slide', X='simple', Y='mujoco', mu=0.35, which=[7])),
        e3=('eki', dict(motion='slide', X='simple', Y='simple', mu=0.35, which=[7], level='empirical', seed=0)),
        e4=('eki', dict(motion='cube_tilted_3d', X='simple', Y='simple', mu=0.5)), e5=('eki', dict(motion='box_tumble_c', X='mujoco', Y='mujoco', mu=0.35)),
        e6=('eki', dict(motion='slide', X='simple', Y='simple', mu=0.35, which=[0, 7, 14], level='empirical', seed=0, iterations=6)))
    for w in which:
        kind, args = cases[w]
        r = run_task(dict(key=w, stage='test', kind=kind, args=args))
        res = r['result']
        print('=====', w, kind, args, r['seconds'], 's')
        if 'error' in res:
            print(res['error'])
        elif kind == 'A':
            for rec in res[:6]:
                print(rec['name'], {k: {x: v.get(x) for x in ('travel_mm', 'stop_time_s', 'closed_form_mm', 'travel_minus_closed_form_mm', 'end_speed_mm_s', 'end_spin_rad_s', 'faces', 'yaw_turn_deg')} for k, v in rec['sims'].items()})
                print('   vs simple', {k: {x: y for x, y in v.items() if x != 'series'} for k, v in rec['vs_simple'].items()})
        elif kind == 'B_scan':
            print('joint', res['joint'])
            for x in res.get('single', [])[:4]:
                print('single', x)
        else:
            print({k: v for k, v in res.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--journal', default='/sebtmp/sim_only_study_journal.jsonl')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--test', default='')
    ap.add_argument('--only', default='')
    ap.add_argument('--inline', action='store_true')
    ap.add_argument('--isaac-journal', default='')
    ap.add_argument('--finish', action='store_true')
    ap.add_argument('--out', default=str(OUT / 'sim_only_study.json'))
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    if a.finish:
        finish(a.journal.split(','), a.out, not a.no_figures, a.isaac_journal)
        return
    if a.test:
        return test(a.test.split(','))
    if a.list:
        T = build(a.run.split(','))
        from collections import Counter
        print(len(T), Counter((t['stage'], t['kind']) for t in T))
        return
    if a.run:
        run(a.run.split(','), a.workers, a.journal, a.limit, a.only or None, a.inline)


if __name__ == '__main__':
    main()
