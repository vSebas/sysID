"""Cross-fits of the flat slides with the pipeline's CEM instead of the friction scan (2026-12-10). No noise, no fit with Isaac Sim, no figure.

The slide figure shows, for the 15 flat slides of the joint fits (slide_joint15, no noise) at the true frictions 0.2, 0.35, 0.45, 0.5, 0.6, 0.7,
0.8 and 1.0, the friction the study's scan finds with simulator Y in the poses of simulator X when it is given the TRUE start states
(simple->mujoco and mujoco->simple: sim_only_study.json B.scan and crossfit_fine.json; isaac->simple and isaac->mujoco: crossfit_isaac.json).
This script fits the same poses with the cross-entropy method (CEM) of the pipeline, run exactly as optimizer_scaling_test.py ran it: the
friction AND the 12 start values of every slide are free (181 unknowns), and the answer is the best evaluated candidate. That test found that
CEM does not converge at this size within the budget (its cost stayed several times EKI's at 61 and 229 unknowns), so every true friction is
also fitted in the data of the fitting simulator itself (simple->simple, mujoco->mujoco), where the true answer has cost 0 and is exactly
reachable: the error of a cross-fit is to be read against the error CEM makes there.

The fit (cem_fit below = optimizer_scaling_test.reference_fit with the simulator as an argument; the values are read back into the output):
  problem     scripts/video_sysid.py layout: unknowns = the friction + 12 per slide (start position as an offset from the first observed
              position, start rotation as a rotation vector applied to the first observed orientation, linear velocity, angular velocity);
              residual = sim_only_study.make_residual (per observed row 3 position errors / 5 mm and the rotation vector / 0.05 rad; a start
              more than 15 mm inside the table, a failed or a non-finite rollout = the all-1e6 vector), cost = 0.5 * sum of squares
  bounds      friction 0.05 to 1.0 (0.05 to 1.5 at a true friction of 1.0, as the study's cfg_for sets it for every fit of that friction);
              position +-0.02 m, rotation +-0.2 rad, linear velocity +-1.0 m/s, angular velocity +-12 rad/s around the start guess (the first
              observed pose with the local-fit velocities, sim_only_study.with_guess)
  optimizer   SysID/scripts/optimizers.optimize 'cem' with the options of optimizer_scaling_test.options (the recipe of the fit config under
              scripts/friction.py's per-fit block): population 736 for 181 unknowns (the rule 32 * ceil(4 * (unknowns + 1) / 32)), elite
              fraction 0.25 = 184 elites, budget 7424 evaluations of the 15 slides, the same as EKI's for this number of unknowns (256 *
              ceil(max(24 * ensemble, 10 * population) / 256)), kept strictly, seed 0. First population: normal around the start guess with a
              standard deviation of 0.08 of the width of each value's bounds (3.2 mm, 1.8 deg, 0.16 m/s, 1.9 rad/s; the 0.12 of the recipe is
              overridden, as in the pipeline), the friction normal around the middle of its bounds with half the range as standard deviation;
              everything clipped to the bounds. Every generation = the best candidate so far + 735 new samples; the next distribution is the
              mean and the FULL covariance of the 184 candidates with the lowest cost (plus 1e-12 on the diagonal), with no smoothing between
              generations. The start point (friction 0.4) is evaluated first. 10 full generations and 73 samples of an 11th fit the budget.
  stop        by itself when the largest standard deviation of the elites falls to 0.001 of the bound width; otherwise at the budget
  result      the evaluated candidate with the lowest cost (the mean of the distribution is never simulated), as the pipeline reports it
Check C: the stored CEM fits of optimizer_scaling_test.json on its simulated data set S with 1 and 5 throws (13 and 61 unknowns, seed 0) are
run again through cem_fit: the same cost, friction, candidate and number of evaluations must come out.

Stored per fit: fitted friction and error %, the cost at the fit against the cost at the true friction with the true start states, whether
the search stopped by itself or used the whole budget, the fitted start state of every slide against the true one (position, rotation, speed,
yaw rate ...; the same for the start guess), and per generation the best cost so far, the spread of the friction and the largest spread of
the elites (what the stop looks at).

Groups (--run, started in the order given, all in one pool): 1 = simple->simple and mujoco->mujoco at the eight frictions; 2 = simple->mujoco
and mujoco->simple; 3 = isaac->simple and isaac->mujoco (the Isaac poses stored in crossfit_isaac.json; Isaac Sim is not started); C = the
check above (the 5-throw fit; the 1-throw fit runs with S); S = a test of the script. Every fit in its own forked process, as the study runs
its tasks (its run_task and its journal of JSON lines); the output is written whenever a group is complete, and without --run from whatever
the journal holds.

Run on Jedi inside the SIMPLE container (main/ at /workspace, SysID/scripts at /mnt, tmp/ at /sebtmp), WITHOUT OPENBLAS_CORETYPE: the CEM fits
of optimizer_scaling_test.py ran with the library's own kernel choice ('auto'). The scans beside which these fits are shown ran with Haswell
kernels (SIMPLE's rollouts then differ by up to 0.01 mm per slide); the Isaac poses are the stored ones.
  D=/data/franka/sebasmp; E=/opt/conda/envs/simple; UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp nice -n 19 $D/venv/bin/udocker --quiet run --nobanner
    --volume=$D/main:/workspace --volume=$D/Physics-Grounded_WMs/SysID/scripts:/mnt --volume=$D/tmp:/sebtmp --workdir=/workspace/Perception
    --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1
    --env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 [--env=CROSSFIT_CEM_PROGRESS=/sebtmp/crossfit_cem_progress.log]
    --env=PATH=$E/bin:/opt/conda/bin:/usr/bin:/bin simple python scripts/sim_comparison/crossfit_cem.py --run S | C,1,2 | 3 [--workers 8]
Writes results/tests/sim_comparison/crossfit_cem.json. The journal of finished fits is /sebtmp/crossfit_cem_journal_auto.jsonl (a rerun skips
what it holds); CROSSFIT_CEM_PROGRESS names a file that gets one line per generation of every running fit. Times in the output are those of
the container's clock (UTC).
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, 'scripts/sim_comparison')
import crossfit_isaac as CI            # noqa: E402  the study's slide_data answering X = 'isaac' from stored poses (isaac_slide_data, POSES, check_starts)
import optimizer_scaling_test as OST   # noqa: E402  options (the optimizer options as the pipeline builds them), rule, get_optimize, make_data
CF, SO, M = CI.CF, CI.SO, CI.M         # crossfit_fine.py (KERNELS, the study's own run_task), the study (slide_data, make_residual, cost_at_truth), mujoco_fit.py
VS = M.VS                              # scripts/video_sysid.py: the parameter layout of the fit

OUT = Path('results/tests/sim_comparison')
RESULT, STORED, FINE, ISAAC, SCALING = OUT / 'crossfit_cem.json', OUT / 'sim_only_study.json', OUT / 'crossfit_fine.json', OUT / 'crossfit_isaac.json', OUT / 'optimizer_scaling_test.json'
NAME = 'slide_joint15'
MUS = [0.2, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0]
CROSS = ['simple->mujoco', 'mujoco->simple', 'isaac->simple', 'isaac->mujoco']
SELF = ['simple->simple', 'mujoco->mujoco']
ROWS = {0.2: 376, 0.35: 277, 0.45: 247, 0.5: 237, 0.6: 221, 0.7: 210, 0.8: 201, 1.0: 191}   # observed rows of the 15 slides (the Isaac poses; the other sources within a few rows): the time of a fit goes with them
FIRST_SECONDS_PER_ROW = dict(simple=6.1, mujoco=5.06)         # a full fit per observed row: the study's EKI joint fits of the same budget (22 processes at a time); used until this run has times of its own
GROUPS = {'1': [(X, X, mu) for mu in MUS for X in ('simple', 'mujoco')],
          '2': [(X, Y, mu) for mu in MUS for X, Y in (('simple', 'mujoco'), ('mujoco', 'simple'))],
          '3': [('isaac', Y, mu) for mu in MUS for Y in ('simple', 'mujoco')]}
STAGE = {'S': 'S', 'C': 'C', '1': 'G1', '2': 'G2', '3': 'G3'}
WHAT = {'G1': 'simple->simple and mujoco->mujoco at the eight frictions (the true answer is exactly reachable)', 'G2': 'simple->mujoco and mujoco->simple at the eight frictions',
        'G3': 'isaac->simple and isaac->mujoco at the eight frictions (stored Isaac poses)', 'C': 'the stored CEM fit of optimizer_scaling_test.json on its data set S, 5 throws, run again', 'S': 'a test of the script'}
REJECTED_COST = 1e12   # a rejected candidate costs 0.5 * rows * 6 * 1e12


# --------------------------------------------------------------------------------------------------------------------- the fit
def cem_fit(sim, cfg, throws, seed=0, budget=None, tag=''):
    """The pipeline's CEM on the joint problem in one process, as optimizer_scaling_test.reference_fit: optimizers.optimize with the options of
    optimizer_scaling_test.options on sim_only_study.make_residual (the residual of the fit with the simulator as an argument). The residual
    is passed through unchanged; only the time of every evaluation is noted (and one line per generation written to the progress file)."""
    initial, bounds, guesses = VS.layout(cfg, throws)
    opts = OST.options(cfg, 'cem', len(initial), seed, budget=budget)
    f = SO.make_residual(sim, cfg, throws, guesses)
    per, stamps, best, t0 = opts['cem']['population_size'] - 1, [], [np.inf, None], time.time()
    progress = os.environ.get('CROSSFIT_CEM_PROGRESS', '')

    def residual(theta):
        r = f(theta)
        c = 0.5 * float(r @ r)
        if c < best[0]:
            best[:] = [c, float(theta[0])]
        stamps.append(time.time() - t0)
        n = len(stamps)
        if progress and n > 1 and ((n - 1) % per == 0 or n == opts['max_evaluations']):
            with open(progress, 'a') as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {tag}: generation {(n - 1) / per:.2f}, {n}/{opts['max_evaluations']} evaluations, best cost {best[0]:.4f} at friction {best[1]:.5f}, {stamps[-1]:.0f} s\n")
        return r
    result = OST.get_optimize()(residual, initial, bounds, opts)
    return result, opts, bounds, guesses, np.array(stamps)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


ND = dict(position_mm=3, in_plane_position_mm=3, height_mm=3, rotation_deg=3, yaw_deg=3, tilt_deg=3, speed_m_s=5, speed_pct=3, velocity_m_s=5, vertical_velocity_m_s=5, yaw_rate_rad_s=4, tilt_rate_rad_s=4)


def against_truth(states, throws):
    """Start states (a fitted candidate, or the start guess) against the true ones: per slide, and the rms and the mean over the slides.
    position = distance of the centres; rotation = angle between the orientations, yaw / tilt = the vertical / horizontal part of its rotation
    vector; speed = difference of the in-plane speeds, velocity = length of the difference of the velocity vectors; yaw rate = difference of
    the vertical angular velocities, tilt rate = the horizontal part. Velocities in the world frame."""
    per = []
    for s, th in zip(states, throws):
        t = th['truth']
        dp = np.asarray(s['position'], float) - t['position']
        rv = (R.from_quat(s['quaternion']) * R.from_quat(t['quaternion']).inv()).as_rotvec()
        v, w = np.asarray(s['linear_velocity'], float), np.asarray(s['angular_velocity'], float)
        true_speed = float(np.linalg.norm(t['linear_velocity'][:2]))
        ds = float(np.linalg.norm(v[:2])) - true_speed
        per.append(dict(position_mm=1000 * np.linalg.norm(dp), in_plane_position_mm=1000 * np.linalg.norm(dp[:2]), height_mm=1000 * dp[2], rotation_deg=np.degrees(np.linalg.norm(rv)), yaw_deg=np.degrees(rv[2]),
                        tilt_deg=np.degrees(np.linalg.norm(rv[:2])), speed_m_s=ds, speed_pct=100 * ds / true_speed, velocity_m_s=np.linalg.norm(v - t['linear_velocity']), vertical_velocity_m_s=v[2] - t['linear_velocity'][2],
                        yaw_rate_rad_s=w[2] - t['angular_velocity'][2], tilt_rate_rad_s=np.linalg.norm((w - t['angular_velocity'])[:2])))
    return dict(rms={k: round(_rms([p[k] for p in per]), ND[k]) for k in ND},
                mean={k: round(float(np.mean([p[k] for p in per])), ND[k]) for k in ('height_mm', 'yaw_deg', 'speed_m_s', 'speed_pct', 'vertical_velocity_m_s', 'yaw_rate_rad_s')},
                per_slide={k: [round(float(p[k]), ND[k]) for p in per] for k in ND})


def generations(X, c, lower, upper, pop, elites, stamps):
    """The search generation by generation, rebuilt from the evaluated candidates in their order (evaluation 0 = the start point; a generation =
    pop - 1 new samples; its candidates = the best so far + those samples; its elites = the `elites` of them with the lowest cost, the
    distribution of the next generation). Spreads are fractions of the width of the bounds; elite_sd_max is what the stop compares with 0.001."""
    width, n, out, start = upper - lower, len(c), [], 1
    while start < n:
        end = min(start + pop - 1, n)
        idx = np.r_[int(np.argmin(c[:start])), np.arange(start, end)]
        cc, new = c[idx], np.arange(start, end)
        order = np.argsort(cc, kind='stable')[:elites]
        Eu = (X[idx[order]] - lower) / width
        sd, ok, lead = Eu.std(axis=0), c[new] < REJECTED_COST, int(np.argmin(c[:end]))
        fr = lambda v: round(float(v), 5)
        out.append(dict(samples=int(len(new)), full=bool(len(new) == pop - 1), rejected=int((~ok).sum()), best_cost=round(float(c[lead]), 4), best_friction=fr(X[lead, 0]),
                        cost_lowest=round(float(c[new][ok].min()), 4) if ok.any() else None, cost_median=round(float(np.median(c[new][ok])), 4) if ok.any() else None,
                        friction_mean=fr(X[new, 0].mean()), friction_sd=fr(X[new, 0].std()), elite_friction_mean=fr(X[idx[order], 0].mean()), elite_friction_sd=fr(X[idx[order], 0].std()),
                        elite_cost_highest=round(float(cc[order[-1]]), 4) if cc[order[-1]] < REJECTED_COST else None, elite_sd_max=float(np.format_float_scientific(sd.max(), 3)),
                        elite_sd_median=float(np.format_float_scientific(np.median(sd), 3)), elite_sd_friction=float(np.format_float_scientific(sd[0], 3)),
                        seconds=round(float(stamps[end - 1] - stamps[start - 1]), 1)))
        start = end
    return out


def describe(result, opts, cfg, throws, bounds, guesses, stamps, sim, mu=None):
    """One fit as it is stored."""
    X, c = np.asarray(result.history_x, float), np.asarray(result.history_cost, float)
    lower, upper = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    pop, budget = int(opts['cem']['population_size']), int(opts['max_evaluations'])
    elites = max(2, int(np.ceil(pop * opts['cem']['elite_fraction'])))
    x = np.asarray(result.x, float)
    friction, states = VS.unpack(x, guesses)
    rp, rr = SO.rms_of(cfg, result.fun)
    G = generations(X, c, lower, upper, pop, elites, stamps)
    n = len(c)
    lead = np.minimum.accumulate(c)
    q3 = int(np.ceil(0.75 * n))
    i3, i4 = int(np.argmin(c[:q3])), int(np.argmin(c))
    at_bound = np.flatnonzero((x <= lower + 1e-12 * (upper - lower)) | (x >= upper - 1e-12 * (upper - lower)))
    kinds = ['position', 'rotation', 'linear velocity', 'angular velocity']
    out = dict(friction=round(friction, 5), cost=round(float(result.cost), 4), evaluations=int(result.nfev), rejected=int((c >= REJECTED_COST).sum()), population=pop, elites=elites, budget=budget, parameters=int(len(x)),
               rows=int(sum(len(th['times']) for th in throws)), rms_position_mm=rp, rms_rotation_deg=rr, message=str(result.message)[:60], stopped_by_itself=bool(result.success), used_the_whole_budget=bool(result.nfev >= budget),
               result_is_best_evaluated=bool(abs(float(result.cost) - float(c.min())) <= 1e-9 * max(1.0, float(c.min())) and np.array_equal(x, X[i4])), best_found_at_evaluation=i4 + 1,
               cost_at_start=round(float(c[0]), 4), friction_start=float(X[0, 0]), cost_after_three_quarters=round(float(lead[q3 - 1]), 4),
               last_quarter_decrease_pct=round(100 * float(lead[q3 - 1] - lead[-1]) / float(lead[q3 - 1]), 3) if lead[q3 - 1] > 0 else 0.0,
               last_quarter_friction_change_pct=None if mu is None else round(100 * float(X[i4, 0] - X[i3, 0]) / float(mu), 4),
               generations=G, full_generations=int(sum(g['full'] for g in G)), last_elite_sd_max=[g['elite_sd_max'] for g in G if g['full']][-1:] or None, stops_at_elite_sd_max=1e-3,
               friction_bounds=[float(lower[0]), float(upper[0])], options=opts,
               values_at_a_bound=[dict(parameter='friction' if i == 0 else f"{throws[(i - 1) // 12]['name']} {kinds[((i - 1) % 12) // 3]} {'xyz'[(i - 1) % 3]}", value=float(x[i])) for i in at_bound],
               start_state_corrections=against_truth(states, throws), start_guess_against_truth=against_truth(guesses, throws), search_seconds=round(float(stamps[-1]), 1))
    out['last_elite_sd_max'] = out['last_elite_sd_max'][0] if out['last_elite_sd_max'] else None
    if mu is not None:
        out['cost_at_truth'] = SO.cost_at_truth(sim, cfg, throws, [th['truth'] for th in throws], mu)
    return out


def task_cem(motion, X, Y, mu, which=None, budget=None, seed=0):
    """One CEM joint fit: the poses of the 15 flat slides from X at the true friction mu (sim_only_study.slide_data, no noise; X = 'isaac': the
    stored poses), fitted with Y. which / budget: fewer slides / a smaller budget, for the test of the script only."""
    if motion != 'slide':
        raise ValueError('the flat slides only')
    cfg, throws = SO.slide_data(X, mu, None, 0, which)
    result, opts, bounds, guesses, stamps = cem_fit(Y, cfg, throws, seed, budget, f'{X}->{Y} {mu}')
    return describe(result, opts, cfg, throws, bounds, guesses, stamps, Y, mu)


def task_check(motion, size, seed=0):
    """The stored CEM fit of optimizer_scaling_test.json on its data set S (simulated slides at 0.35 with noise, SIMPLE), `size` throws, run
    again through cem_fit: optimizer_scaling_test.make_data builds the data as it did."""
    d = OST.make_data()
    cfg, throws = d['S']['cfg'], [d['S']['throws'][k] for k in d['subsets'][size]]
    result, opts, bounds, guesses, stamps = cem_fit('simple', cfg, throws, seed, None, f'check S|{size}|cem')
    key = f'S|{size}|cem|x1|s{seed}'
    s = json.loads(SCALING.read_text())['fits'][key]
    x = np.asarray(result.x, float)
    return dict(key=key, throws=[th['name'] for th in throws], unknowns=int(len(x)), friction=float(x[0]), cost=float(result.cost), evaluations=int(result.nfev), message=str(result.message), options=opts,
                stored=dict(friction=s['friction'], cost=s['cost'], evaluations=s['nfev'], message=s['message'], options=s['options']),
                same_friction=bool(float(x[0]) == s['friction']), same_cost=bool(float(result.cost) == s['cost']), same_evaluations=bool(int(result.nfev) == s['nfev']), same_options=bool(opts == s['options']),
                largest_difference_of_the_candidate=float(np.abs(x - np.asarray(s['x'], float)).max()), relative_cost_difference=float(abs(float(result.cost) - s['cost']) / s['cost']), search_seconds=round(float(stamps[-1]), 1))


SO.TASKS.update(cem=task_cem, cem_check=task_check)


# --------------------------------------------------------------------------------------------------------------------- tasks, pool, times
def make(stage, kind, a):
    return dict(stage=stage, kind=kind, args=a, key=stage + '|' + kind + '|' + json.dumps(a, sort_keys=True))


def tasks(group):
    """The fits of a group, the longest first (low friction = long slides; SIMPLE steps slower than MuJoCo)."""
    if group == 'S':
        return [make('S', 'cem_check', dict(motion='slide', size=1)), make('S', 'cem', dict(motion='slide', X='simple', Y='mujoco', mu=0.5, which=[0, 7], budget=600)),
                make('S', 'cem', dict(motion='slide', X='mujoco', Y='simple', mu=0.5, which=[0, 7], budget=600)), make('S', 'cem', dict(motion='slide', X='isaac', Y='mujoco', mu=0.5, budget=300))]
    if group == 'C':
        return [make('C', 'cem_check', dict(motion='slide', size=5))]
    order = sorted(GROUPS[group], key=lambda t: -FIRST_SECONDS_PER_ROW[t[1]] * ROWS[t[2]])
    return [make(STAGE[group], 'cem', dict(motion='slide', X=X, Y=Y, mu=mu)) for X, Y, mu in order]


def run_pool(todo, workers, journal, after):
    """As sim_only_study.run: every task in its own forked process (the study's run_task), `workers` at a time, one JSON line per finished task
    in the journal, a task whose process dies recorded with that as its error; tasks the journal holds are skipped. after(record) is called
    in this process after every finished task."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    held = SO.read_journal([journal])
    queue = [t for t in todo if t['key'] not in held or 'error' in held[t['key']]['result']]
    print(time.strftime('%H:%M:%S'), f'{len(todo)} tasks, {len(todo) - len(queue)} in the journal, {len(queue)} to run on {workers} process(es)', flush=True)
    ctx, running, total, n, t0 = mp.get_context('fork'), {}, len(queue), 0, time.time()

    def child(task, conn):
        conn.send(CF.STUDY_RUN_TASK(task))
        conn.close()
    with open(journal, 'a') as f:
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
                    r = dict(key=t['key'], stage=t['stage'], kind=t['kind'], args=t['args'], seconds=round(time.time() - ts, 2), blas=CF.KERNELS, result=dict(error=f'the process of this task died (exit code {p.exitcode})'))
                a.close()
                p.join()
                f.write(json.dumps(r) + '\n')
                f.flush()
                n += 1
                res = r['result']
                brief = res['error'].strip().splitlines()[-1] if 'error' in res else ''
                print(time.strftime('%H:%M:%S'), f"{n}/{total} {r['stage']} {r['kind']} {json.dumps(r['args'], sort_keys=True)} {r['seconds']} s" + (f" friction {res['friction']} cost {res.get('cost')}" if 'friction' in res else '')
                      + (f' ERROR {brief}' if brief else ''), flush=True)
                after(r)
    print(time.strftime('%H:%M:%S'), f'done: {n} tasks in {time.time() - t0:.0f} s', flush=True)
    return n, t0, time.time()


def seconds_per_row(good):
    """Seconds of a full fit per observed row, per fitting simulator: the median over this run's finished fits, else the study's EKI fits."""
    out = {}
    for Y in ('simple', 'mujoco'):
        v = [r['seconds'] / r['result']['rows'] for r in good if r['args']['Y'] == Y and r['result']['used_the_whole_budget']]
        out[Y] = dict(seconds_per_row=round(float(np.median(v)), 3), fits=len(v), source='full fits of this run') if v else dict(seconds_per_row=FIRST_SECONDS_PER_ROW[Y], fits=0, source="the study's EKI joint fits (same budget)")
    return out


def wall_estimate(todo, per_row, workers):
    """The wall time of fits handed out in their order, each to the process that is free first."""
    free = [0.0] * max(1, workers)
    for X, Y, mu in todo:
        i = int(np.argmin(free))
        free[i] += per_row[Y]['seconds_per_row'] * ROWS[mu]
    return dict(fits=len(todo), wall_minutes=round(max(free) / 60, 1), cpu_minutes=round(sum(per_row[Y]['seconds_per_row'] * ROWS[mu] for X, Y, mu in todo) / 60, 1),
                longest_fit_minutes=round(max([per_row[Y]['seconds_per_row'] * ROWS[mu] for X, Y, mu in todo], default=0.0) / 60, 1))


# --------------------------------------------------------------------------------------------------------------------- stored scans and fits
def scan_reference():
    """The scans the figure shows (friction only, true start states): sim_only_study.json B.scan, crossfit_fine.json, crossfit_isaac.json."""
    study, fine, isaac, ref = json.loads(STORED.read_text())['B']['scan'][NAME], json.loads(FINE.read_text())['fits'][NAME], json.loads(ISAAC.read_text())['fits'], {}

    def one(e, mu, src):
        return dict(source=src, fitted=e['friction'], error_pct=round(100 * (e['friction'] / mu - 1), 3), lowest_point_error_pct=round(100 * (e['friction_lowest_point'] / mu - 1), 3), smooth_interior=e['smooth_interior'],
                    cost_at_fit=e.get('cost_at_fit'), cost_at_true=e.get('cost_at_true'), rms_position_mm_at_fit=e.get('rms_position_mm_at_fit'), rms_rotation_deg_at_fit=e.get('rms_rotation_deg_at_fit'))
    for mu in MUS:
        k = str(mu)
        src, by = ('sim_only_study.json B.scan', study[k]) if k in study else ('crossfit_fine.json', fine[k])
        ref[k] = {pair: one(e, mu, src) for pair, e in by.items()}
        ref[k].update({pair: one(e, mu, 'crossfit_isaac.json') for pair, e in isaac.get(k, {}).items()})
    return ref


def eki_reference():
    """The study's own EKI joint fits of the same problem (sim_only_study.json B.eki slide_joint15: 0.35 and 0.5, four pairs, same budget)."""
    S = json.loads(STORED.read_text())['B']['eki'][NAME]
    return {mu: {pair: dict(fitted=d['fits'][0]['friction'], error_pct=round(100 * (d['fits'][0]['friction'] / float(mu) - 1), 3), cost=d['fits'][0]['cost'], cost_at_truth=d['fits'][0]['cost_at_truth'],
                            evaluations=d['fits'][0]['evaluations']) for pair, d in by.items()} for mu, by in sorted(S.items(), key=lambda kv: float(kv[0]))}


def load_poses():
    """The Isaac poses stored in crossfit_isaac.json (made with the baseline settings of Isaac Sim, read back there), for X = 'isaac'."""
    P = json.loads(ISAAC.read_text())['poses_stage']
    if P['isaac']['against_the_three_simulator_comparison']['entries_that_differ'] or P['isaac']['settings']['variant'] != 'baseline':
        raise SystemExit('the stored poses are not those of the baseline settings of Isaac Sim')
    CI.POSES.update(P['poses'])
    return dict(file=str(ISAAC), made=P['generated'], kernels_of_the_poses_stage=P['kernels'], isaac_sim=P['isaac']['settings'].get('isaac_sim'), variant=P['isaac']['settings']['variant'],
                requested=P['isaac']['settings'].get('requested'), settings_that_differ_from_the_three_simulator_comparison=len(P['isaac']['against_the_three_simulator_comparison']['entries_that_differ']),
                rows={k: sum(p['rows'] for p in v) for k, v in P['poses'].items()}, start_states=CI.check_starts())


# --------------------------------------------------------------------------------------------------------------------- output
def entry(r):
    a, res = r['args'], r['result']
    lo, hi = res['friction_bounds']
    flags = (['friction at a bound of the search'] if res['friction'] <= lo + 1e-6 or res['friction'] >= hi - 1e-6 else []) + ([] if res['result_is_best_evaluated'] else ['the result is not the best evaluated candidate']) \
        + ([f"{len(res['values_at_a_bound'])} fitted value(s) at a bound"] if res['values_at_a_bound'] else [])
    e = {k: v for k, v in res.items() if k != 'options'}
    e.update(error_pct=round(100 * (res['friction'] / a['mu'] - 1), 3), seconds=r['seconds'], kernels=r.get('blas'), flags=flags)
    return e


def load_of_the_runs(runs, load_log):
    """The highest 1-minute load of the machine and the processor share of the robot job while each run was going (the log of the runner:
    epoch, time, the three load averages, 'robot', percent of one processor over the last 5 s)."""
    if not load_log or not Path(load_log).exists():
        return
    rows = []
    for line in open(load_log):
        p = line.split()
        if len(p) >= 7 and p[5] == 'robot':
            try:
                rows.append((float(p[0]), float(p[2]), None if p[6] == '-' else float(p[6])))
            except ValueError:
                continue
    for run in runs:
        w = [x for x in rows if run['started_epoch'] <= x[0] <= run['ended_epoch'] + 5]
        if w:
            robot = [x[2] for x in w if x[2] is not None]
            run['load'] = dict(samples=len(w), one_minute_peak=max(x[1] for x in w), one_minute_median=round(float(np.median([x[1] for x in w])), 2),
                               robot_job_pct_of_one_processor=dict(median=round(float(np.median(robot)), 1), min=min(robot), max=max(robot)) if robot else None)


def table(fits, scan):
    rows = []
    for mu in MUS:
        k, row = str(mu), dict(true=mu)
        for pair in CROSS + SELF:
            e, s = fits.get(k, {}).get(pair), scan.get(k, {}).get(pair)
            cell = dict(scan=None if s is None else dict(error_pct=s['error_pct'], lowest_point_error_pct=s['lowest_point_error_pct'], cost_at_fit=s['cost_at_fit']), cem=None)
            if e is not None:
                c = e['start_state_corrections']['rms']
                cell['cem'] = dict(fitted=e['friction'], error_pct=e['error_pct'], cost=e['cost'], cost_at_truth=e['cost_at_truth'], stopped_by_itself=e['stopped_by_itself'], evaluations=e['evaluations'], budget=e['budget'],
                                   last_elite_sd_max=e['last_elite_sd_max'], last_quarter_decrease_pct=e['last_quarter_decrease_pct'], rejected=e['rejected'], rms_position_mm=e['rms_position_mm'], rms_rotation_deg=e['rms_rotation_deg'],
                                   correction_rms=dict(position_mm=c['position_mm'], speed_m_s=c['speed_m_s'], yaw_rate_rad_s=c['yaw_rate_rad_s']), flags=e['flags'])
            row[pair] = cell
        rows.append(row)
    return rows


def summary(fits, scan):
    """Per pair over the true frictions fitted: the error % of CEM (mean, standard deviation, rms, median of the absolute value, range) and of
    the scan at the same frictions. The self pairs are CEM's own error; a cross pair's error stands out only beyond that."""
    out = {}
    for pair in CROSS + SELF:
        ks = [k for k in fits if pair in fits[k]]
        if not ks:
            continue
        e = np.array([fits[k][pair]['error_pct'] for k in ks])
        s = np.array([scan[k][pair]['error_pct'] for k in ks if pair in scan.get(k, {})])
        cost = np.array([fits[k][pair]['cost'] for k in ks])
        out[pair] = dict(frictions=[float(k) for k in ks], cem_error_pct=dict(mean=round(float(e.mean()), 3), sd=round(float(e.std(ddof=1)), 3) if len(e) > 1 else None, rms=round(_rms(e), 3),
                                                                             median_abs=round(float(np.median(np.abs(e))), 3), min=round(float(e.min()), 3), max=round(float(e.max()), 3)),
                         scan_error_pct=dict(mean=round(float(s.mean()), 3), rms=round(_rms(s), 3), min=round(float(s.min()), 3), max=round(float(s.max()), 3)) if len(s) else None,
                         cem_cost=dict(median=round(float(np.median(cost)), 2), min=round(float(cost.min()), 2), max=round(float(cost.max()), 2)),
                         stopped_by_itself=int(sum(fits[k][pair]['stopped_by_itself'] for k in ks)))
    return out


def write(journal, out_path, load_log, workers, poses_info=None):
    recs = list(SO.read_journal([journal]).values())
    runs = sorted([r['result'] for r in recs if r['kind'] == 'run'], key=lambda x: x['started_epoch'])
    mine = [r for r in recs if r['kind'] == 'cem' and r['stage'] in ('G1', 'G2', 'G3')]
    bad = [dict(stage=r['stage'], args=r['args'], error=r['result']['error'].strip().splitlines()[-1]) for r in recs if r['kind'] in ('cem', 'cem_check') and r['stage'] != 'S' and 'error' in r['result']]
    good = [r for r in mine if 'error' not in r['result']]
    checks = [r for r in recs if r['kind'] == 'cem_check' and 'error' not in r['result']]
    if any(r.get('blas') != 'auto' for r in good + checks):
        raise SystemExit(f'the journal {journal} holds fits made with other numeric kernels than the CEM fits of optimizer_scaling_test.py (auto)')
    fits = {}
    for r in good:
        fits.setdefault(str(r['args']['mu']), {})[f"{r['args']['X']}->{r['args']['Y']}"] = entry(r)
    fits = {k: fits[k] for k in sorted(fits, key=float)}
    scan = scan_reference()
    done = {(r['args']['X'], r['args']['Y'], r['args']['mu']) for r in good}
    per_row = seconds_per_row(good)
    left = {g: [t for t in GROUPS[g] if t not in done] for g in GROUPS}
    order = lambda todo: sorted(todo, key=lambda t: -per_row[t[1]]['seconds_per_row'] * ROWS[t[2]])
    estimate = dict(seconds_per_observed_row_of_a_full_fit=per_row, processes=workers, note='the fits handed out longest first, each to the process that is free first; a fit takes one processor',
                    left={f'group {g}': wall_estimate(order(left[g]), per_row, workers) for g in GROUPS}, everything_left=wall_estimate(order([t for g in GROUPS for t in left[g]]), per_row, workers),
                    all_48_fits=wall_estimate(order([t for g in GROUPS for t in GROUPS[g]]), per_row, workers))
    load_of_the_runs(runs, load_log)
    cfg = SO.cfg_for('box')
    st, opts = cfg['initial_state'], (good[0]['result']['options'] if good else OST.options(cfg, 'cem', 181, 0))
    pop, frac = opts['cem']['population_size'], opts['cem']['elite_fraction']
    ens, pop_rule, budget_rule = OST.rule(181)
    S = SO.fit_set()
    secs = {y: [r['seconds'] for r in good if r['args']['Y'] == y] for y in ('simple', 'mujoco')}
    out = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'), clock='the container clock (UTC)', script='scripts/sim_comparison/crossfit_cem.py',
        what='The cross-fits of the 15 flat slides (slide_joint15, no noise) with the CEM of the pipeline, run as optimizer_scaling_test.py ran it: poses from simulator X, the friction and the 12 start values of every slide '
             'fitted with simulator Y (181 unknowns). Pairs are written X->Y. error_pct = 100 (fitted / true - 1); the fitted friction is that of the best evaluated candidate. The self pairs (X->X) are fits in data in which the '
             'true answer has cost 0: their error is the error of the search itself, against which a cross pair is to be read. Beside every fit: the scan of the same poses from the true start states (the points the slide '
             'figure shows).',
        complete=bool(all(not left[g] for g in GROUPS)), partial=bool(any(left[g] for g in GROUPS)),
        groups={f'group {g}': dict(what=WHAT[STAGE[g]], fits=len(GROUPS[g]), done=len(GROUPS[g]) - len(left[g])) for g in GROUPS}, failed=bad,
        true_frictions=MUS, pairs=CROSS, self_pairs=SELF,
        settings=dict(dt=float(SO.BASE['dt']), gravity_m_s2=SO.G, box=cfg['box'], observation_hz=SO.HZ, rest_kept_s=SO.REST_S, observation_weights=SO.BASE['observation_weights'],
                      simple='scripts/video_sysid.py rollout: ADMM max_iter 1000, precision 1e-6, up to 4 contact points of the box face', mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton',
                      isaac='poses only, stored in crossfit_isaac.json (the baseline backend of mujoco_fit.py); Isaac Sim was not started',
                      cem=dict(fit='cem_fit of this script = optimizer_scaling_test.reference_fit with the simulator as an argument: SysID/scripts/optimizers.optimize with optimizer_scaling_test.options(cfg, cem, unknowns, seed 0) '
                                   'on sim_only_study.make_residual; data sim_only_study.slide_data(X, mu) (no noise, the 15 slides of fit_set together)',
                               unknowns='181 = the friction + 12 per slide: start position (offset from the first observed position), start rotation (rotation vector applied to the first observed orientation), '
                                        'linear velocity, angular velocity (world frame)',
                               bounds=dict(friction='0.05 to 1.0; 0.05 to 1.5 at a true friction of 1.0 (cfg_for of the study); each fit carries its own', around_the_start_guess=dict(
                                   position_m=st['position_m'], rotation_rad=st['rotation_rad'], linear_velocity_m_s=st['linear_velocity_m_s'], angular_velocity_rad_s=st['angular_velocity_rad_s'])),
                               start=dict(friction=cfg['friction']['initial'], states="the first observed pose with the local-fit velocities (sim_only_study.with_guess, the pipeline's recipe); evaluated first"),
                               population_rule='32 * ceil(4 * (unknowns + 1) / 32)', population=pop, elite_fraction=frac, elites=int(max(2, np.ceil(pop * frac))),
                               budget_rule="256 * ceil(max(24 * ensemble, 10 * population) / 256) with EKI's ensemble 32 * ceil(1.25 * max(unknowns + 1, 64) / 32): one budget for EKI and CEM, kept strictly",
                               rule_for_181_unknowns=dict(eki_ensemble=ens, cem_population=pop_rule, budget=budget_rule), budget=opts['max_evaluations'], evaluation='one evaluation = the 15 slides rolled out once',
                               generation=f'the best candidate so far + {pop - 1} new samples; {int((opts["max_evaluations"] - 1) // (pop - 1))} full generations and {int((opts["max_evaluations"] - 1) % (pop - 1))} samples of one more fit the budget',
                               first_population=dict(initial_std=opts['cem']['initial_std'], meaning="normal around the start guess with this standard deviation as a fraction of the width of each value's bounds (the 0.12 of the "
                                                     'recipe is overridden by the 0.08 of the pipeline); the friction (global_indices [0]) normal around the middle of its bounds with half the range as standard deviation; '
                                                     'everything clipped to the bounds',
                                                     in_units=dict(position_mm=round(1000 * opts['cem']['initial_std'] * 2 * st['position_m'], 3), rotation_deg=round(float(np.degrees(opts['cem']['initial_std'] * 2 * st['rotation_rad'])), 3),
                                                                   linear_velocity_m_s=round(opts['cem']['initial_std'] * 2 * st['linear_velocity_m_s'], 4),
                                                                   angular_velocity_rad_s=round(opts['cem']['initial_std'] * 2 * st['angular_velocity_rad_s'], 4))),
                               update='the next distribution = the mean and the full covariance of the elites (the candidates with the lowest cost) plus 1e-12 on the diagonal; no smoothing between generations',
                               stop='by itself when the largest standard deviation of the elites is at most 0.001 of the bound width; otherwise when the budget is used', seed=0, options_given_to_the_optimizer=opts,
                               result='the evaluated candidate with the lowest cost (optimizers.optimize; the mean of the distribution is never simulated)',
                               rejection=f'a start more than {VS.start_tolerance(cfg)} m inside the table, a failed or a non-finite rollout: the all-1e6 residual, counted under rejected')),
        environment=dict(kernels=CF.KERNELS, kernels_note="as the CEM fits of optimizer_scaling_test.py ('auto': the library's own choice for this CPU; OPENBLAS_CORETYPE not set). The scans beside the fits ran with Haswell kernels.",
                         simple=M.environment('simple'), mujoco=M.environment('mujoco'), simulators_of_the_fits=list(M.SIMS), optimizers=str(Path(sys.modules['optimizers'].__file__).resolve()) if 'optimizers' in sys.modules else None),
        slides=dict(names=[s['name'] for s in S], true_speed_m_s=[round(float(s['speed']), 4) for s in S], true_yaw_rate_rad_s=[round(float(s['flat']['angular_velocity'][2]), 4) for s in S]),
        isaac_poses=poses_info, runs=runs,
        timing={f'fitted_with_{y}': dict(fits=len(v), median_s=round(float(np.median(v)), 1), min_s=round(float(min(v)), 1), max_s=round(float(max(v)), 1), total_s=round(float(sum(v)), 1)) for y, v in secs.items() if v},
        estimate=estimate,
        checks=dict(optimizer_scaling_test=[{k: v for k, v in r['result'].items() if k != 'options'} | dict(seconds=r['seconds']) for r in sorted(checks, key=lambda r: r['args']['size'])],
                    every_result_is_the_best_evaluated_candidate=bool(all(r['result']['result_is_best_evaluated'] for r in good))),
        summary=summary(fits, scan), table=table(fits, scan), flagged=[dict(true=float(k), pair=p, flags=e['flags']) for k, by in fits.items() for p, e in by.items() if e['flags']],
        fits=fits, scan=scan, eki_reference=eki_reference())
    Path(out_path).write_text(json.dumps(SO.plain(out), allow_nan=False))
    show(out)
    print(f'written {out_path}', flush=True)


def show(out):
    num = lambda v, form: '-' if v is None else format(v, form)
    print('\ntrue pair | CEM fitted, error % [scan error %, its lowest point %] | cost at the fit / at the truth with the true start states | stopped by itself or evaluations / budget (largest spread of the last elites; stop at 0.001) | '
          'rejected | start-state corrections rms: position mm, speed m/s, yaw rate rad/s | rms of the fit')
    for row in out['table']:
        for pair in out['pairs'] + out['self_pairs']:
            c = row[pair]
            e, s = c['cem'], c['scan']
            sc = '-' if s is None else f"{s['error_pct']:+.3f}, {s['lowest_point_error_pct']:+.3f}"
            if e is None:
                print(f"  {row['true']:.2f} {pair:15s} not run [scan {sc}]")
                continue
            k = e['correction_rms']
            print(f"  {row['true']:.2f} {pair:15s} {e['fitted']:.5f} {e['error_pct']:+8.3f} [scan {sc}] | cost {e['cost']} / {e['cost_at_truth']} | {'stopped by itself, ' if e['stopped_by_itself'] else ''}{e['evaluations']}/{e['budget']} "
                  f"({num(e['last_elite_sd_max'], '.4f')}) | {e['rejected']} | {k['position_mm']:.3f}, {k['speed_m_s']:.5f}, {k['yaw_rate_rad_s']:.4f} | {e['rms_position_mm']} mm {e['rms_rotation_deg']} deg"
                  + (' | ' + '; '.join(e['flags']) if e['flags'] else ''))
    print('\nper pair over the frictions fitted: CEM error % mean, sd, rms, median |.|, range | scan error % mean, rms, range | CEM cost median (range) | stopped by itself')
    for pair, v in out['summary'].items():
        e, s, c = v['cem_error_pct'], v['scan_error_pct'], v['cem_cost']
        print(f"  {pair:15s} n {len(v['frictions'])}: {e['mean']:+.3f}, {num(e['sd'], '.3f')}, {e['rms']:.3f}, {e['median_abs']:.3f}, {e['min']:+.3f} .. {e['max']:+.3f} | "
              + ('-' if s is None else f"{s['mean']:+.3f}, {s['rms']:.3f}, {s['min']:+.3f} .. {s['max']:+.3f}") + f" | {c['median']} ({c['min']} .. {c['max']}) | {v['stopped_by_itself']}")
    for d in out['checks']['optimizer_scaling_test']:
        print(f"\ncheck {d['key']}: friction {d['friction']} stored {d['stored']['friction']} same {d['same_friction']}; cost {d['cost']} stored {d['stored']['cost']} same {d['same_cost']} (relative difference "
              f"{d['relative_cost_difference']:.2e}); evaluations {d['evaluations']} stored {d['stored']['evaluations']}; options same {d['same_options']}; largest difference of the candidate {d['largest_difference_of_the_candidate']:.3e}; "
              f"{d['message']}; {d['seconds']} s")
    print(f"\nkernels {out['environment']['kernels']}; complete {out['complete']}; groups {json.dumps(out['groups'])}; failed {out['failed']}")
    print(f"runs {json.dumps(out['runs'])}")
    print(f"timing {json.dumps(out['timing'])}")
    print(f"estimate {json.dumps(out['estimate'])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='', help='the groups to run, in this order and in one pool: 1, 2, 3, C (the check against optimizer_scaling_test.json) or S (a test of the script); empty: only write the output from the journal')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--journal', default=f'/sebtmp/crossfit_cem_journal_{CF.KERNELS}.jsonl')
    ap.add_argument('--load-log', default='')
    ap.add_argument('--out', default=str(RESULT))
    a = ap.parse_args()
    groups = [g for g in a.run.split(',') if g]
    if any(g not in STAGE for g in groups):
        raise SystemExit(f'--run takes {sorted(STAGE)}')
    workers = max(1, min(a.workers, 8))
    if OST.S is not SO:
        raise SystemExit('optimizer_scaling_test and this script hold two copies of the study')
    try:
        OST.get_optimize()   # SysID/scripts/optimizers.py, loaded here so that the output can name the file
    except ImportError:
        pass
    poses_info = load_poses()
    if not groups:
        return write(a.journal, a.out, a.load_log, workers, poses_info)
    if CF.KERNELS != 'auto':
        raise SystemExit('not with OPENBLAS_CORETYPE set: the CEM fits of optimizer_scaling_test.py ran without it')
    if list(M.SIMS) != ['simple', 'mujoco'] or M.REMOTE:
        raise SystemExit('the fits run inside the SIMPLE container, SIMPLE and MuJoCo in the process of the fit (see the top of this file)')
    todo = [t for g in groups for t in tasks(g)]
    stage_keys = {STAGE[g]: {t['key'] for t in tasks(g)} for g in groups if g in GROUPS}
    finished = set(SO.read_journal([a.journal]))
    written = set()

    def after(r):
        finished.add(r['key'])
        for stage, keys in stage_keys.items():
            if stage not in written and keys <= finished:
                written.add(stage)
                print(time.strftime('%H:%M:%S'), f'{stage} is complete: writing {a.out}', flush=True)
                write(a.journal, a.out, a.load_log, workers, poses_info)
    n, t0, t1 = run_pool(todo, workers, a.journal, after)
    if n:
        run = dict(groups=[STAGE[g] for g in groups], tasks=n, processes=min(workers, n), started_epoch=round(t0), ended_epoch=round(t1), started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)), wall_seconds=round(t1 - t0, 1))
        with open(a.journal, 'a') as f:
            f.write(json.dumps(dict(key=f'run|{round(t0)}', stage='run', kind='run', args={}, seconds=run['wall_seconds'], blas=CF.KERNELS, result=run)) + '\n')
    if groups == ['S']:
        for r in SO.read_journal([a.journal]).values():
            if r['stage'] == 'S' and r['kind'] in ('cem', 'cem_check'):
                res = dict(r['result'])
                for k in ('generations', 'start_state_corrections', 'start_guess_against_truth'):
                    if k in res:
                        res[k] = (res[k][:2] + res[k][-1:]) if isinstance(res[k], list) else {q: res[k][q] for q in ('rms', 'mean')}
                print(json.dumps(dict(r, result=res))[:5000], flush=True)
    else:
        write(a.journal, a.out, a.load_log, workers, poses_info)


if __name__ == '__main__':
    main()
