"""Sequential friction test (2026-12-10): can the friction be estimated from the throws one after another, updating one friction value, and
does that give the result of the joint fit?

Data: the real white-paper throws of collection 232 run 16, left camera (19 throws) and right camera (18 throws), with the observation files,
windows and settings of the pipeline's joint fits (results/friction/configs/first_pass_eki.yaml and first_pass_right_eki.yaml).
Fit problem: the pipeline's (scripts/video_sysid.py): 12 start values per throw (corrections of position and rotation, velocity, spin) and one
friction for all throws; residual per observed row = 3 position errors / 5 mm and the rotation error / 0.05 rad; cost = half the sum of the
squares; friction bounds 0.05-1.0, start point 0.4; a start more than 15 mm inside the table is rejected. Simulator: SIMPLE. Optimizer: EKI
through SysID/scripts/optimizers.py with the options the pipeline builds (optimizer_scaling_test.options: for the 13 unknowns of one throw an
ensemble of 96 and 2304 evaluations, the first friction values uniform over the bounds, spread of the first start values 0.08 of the bound
width, seed 0). A fit reports its best evaluated candidate.

Words used here and in the JSON:
  joint fit      all throws in one fit (1 + 12 n unknowns): what the pipeline does.
  single fit     one throw alone with its own friction (13 unknowns).
  profile cost   of a throw at a friction mu: the lowest cost the throw reaches with the friction held at mu (its 12 start values optimised
                 again). The throws share nothing but the friction, so the cost of the joint fit at mu is the sum of the throws' profile costs
                 and the joint fit is the minimum of that sum.
  sd in the units of the cost: the cost is read as minus the logarithm of a probability (the weights 5 mm and 0.05 rad taken as the measurement
                 noise). A rise of the profile cost by 0.5 is then one standard deviation; for a parabola sd = 1 / sqrt(curvature).
Variants (the estimate of the friction after each throw):
  V1 'value only'   fit throw k alone; the friction of the previous fit is only the start point of the next fit.
  V2 'filter with the fit's own variance'   what is known after throw k-1 is a mean m and a standard deviation s; the fit of throw k gets one
                 more residual (mu - m) / s; after the fit m = the fitted friction and 1 / s^2 = 1 / s_before^2 + the curvature of throw k's
                 profile cost at m. The first throw has no extra residual.
  V3 'filter with the observed scatter'   every throw fitted alone; the running mean of the fitted values with equal weights, their running
                 standard deviation and that divided by sqrt(n).
Orders: forward (as recorded), reverse, and three random ones (numpy default_rng(1, 2, 3).permutation of the left camera's 19 throws; the
right camera takes the same orders without the throw it has not got).

How it is computed (one shared set of worker processes simulates single throws, one process per fit, as in optimizer_scaling_test.py, whose
workers, one-throw residual and option builder are used unchanged):
 1. Profile curves. For every throw the profile cost on the friction grid 0.20, 0.26, 0.28 .. 0.46, 0.52, 0.60: an EKI fit of the 12 start
    values with the friction fixed (ensemble 96, 1152 evaluations = 12 updates, seed 0, first ensemble as in the pipeline). Then two sweeps
    along the inner grid 0.26 .. 0.46 (up, then down): at each point a short EKI fit (485 evaluations = 5 updates, first ensemble 0.02 of the
    bound width) started from the best start values known at the neighbouring point; a point keeps the lowest cost ever simulated at its
    friction. Every value is therefore the cost of a really simulated candidate, an upper bound of the true profile cost; the sweeps were added
    after the pilot showed that fits from scratch at neighbouring frictions can end 1 to 3 cost units apart.
 2. Curve arithmetic on the inner grid. Each throw's 11 values are smoothed by local quadratics (the 7 nearest grid points, tricube weights),
    evaluated every 0.0005: value, slope, curvature. Sum of the curves = profile of the joint fit. V2 on the curves in the five orders
    (gaussian_filter), the curves simply added in order (exact_product), each throw's own minimum and its sd from the curvature.
 3. Real fits with the pipeline's settings: the single fit of every throw (V3), V1 forward as a chain of fits, V2 forward and reverse as chains
    of fits with the extra residual, the curvature taken from the throw's curve of step 1 at the fitted friction (a negative one counts as 0).
    V2 forward a second time with optimizer seed 1, to see how far the optimizer alone moves the result. V1 in the other orders: only the last
    fit of the order, started at the single-fit value of the throw before it.
 4. Without further fits: every real V2 fit against the minimum its throw's curve gives for the same prior (fits_against_curves); and the
    curve arithmetic once more with every cost divided by the mean square of the weighted residuals the single fits leave
    (weights_at_residual_level: what the same filter would claim if the weights were set to the size of the residuals; a common factor on the
    weights does not move the estimate, only the standard deviation it claims); and what a variance read off the friction alone would claim
    (variance_with_start_values_held): every sweep step first simulates its neighbour's best start values at its own friction, which is the
    cost 0.02 away in friction with the start values held instead of optimised again.
Checks (--run check): the single fit of left-camera throw 8 reproduces the same fit of optimizer_scaling_test.json to the last digit; a profile
fit with half the budget equals the first half of the full one; the extra residual adds exactly 0.5 ((mu - m) / s)^2 to the cost.

Runs inside the SIMPLE container on Jedi, main/ at /workspace, SysID/scripts at /mnt, a scratch folder at /sebtmp (journal: one JSON line per
finished fit or chain, a rerun skips them), without OPENBLAS_CORETYPE, at nice 19:
  D=/data/franka/sebasmp; E=/opt/conda/envs/simple; UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp nice -n 19 $D/venv/bin/udocker --quiet run --nobanner \
    --volume=$D/main:/workspace --volume=$D/Physics-Grounded_WMs/SysID/scripts:/mnt --volume=$D/tmp:/sebtmp --workdir=/workspace/Perception \
    --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1 \
    --env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 \
    --env=PATH=$E/bin:/opt/conda/bin:/usr/bin:/bin simple python -u scripts/sim_comparison/sequential_friction_test.py --run check,pilot
As run on 2026-12-10, one run at a time with 25 or 26 workers: --run check,pilot; --run polishtest; --run v1,singles,profiles; --run polish
--active 37; --run v2,v1last --orders forward,reverse --active 12; --run v2 --orders forward --seed 1 --active 4; --finish (the analysis ->
sequential_friction_test.json, the figure -> sequential_friction_test.png): 1,494,587 single-throw simulations, 931 s of runs. The scratch
folder (journal, log) was removed after --finish; every fit is in the JSON without its long trace, and --from-json prints the analysis and
draws the figure again from the JSON alone (the block variance_with_start_values_held was added to the JSON that way, after the scratch
folder had been removed; --finish now writes it too)."""
import os, sys
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse, itertools, json, pickle, queue, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import optimizer_scaling_test as O

S, M, VS, log = O.S, O.M, O.VS, O.log
OUT = Path('results/tests/sim_comparison')
TMP = Path(os.environ.get('SFT_TMP', '/sebtmp'))
JOURNAL, DATA = TMP / 'sequential_friction_test_journal.jsonl', TMP / 'sequential_friction_test_data.pkl'
CAMS = dict(L='first_pass', R='first_pass_right')
SIM_LIMIT = 1_500_000
BUDGET = O.rule(13)[2]          # 2304: the pipeline's budget for a one-throw fit (13 unknowns; the same number for 12)
INNER = [round(0.26 + 0.02 * i, 2) for i in range(11)]      # 0.26 .. 0.46: the part of the grid the sweeps go over and the curvatures are fitted on
GRID = [0.20] + INNER + [0.52, 0.60]
POLISH = dict(budget=485, std=0.02, sweeps=2)                # a sweep step: 5 EKI updates of 96 candidates, first ensemble 2 % of the bound width around the neighbour's start values


# --------------------------------------------------------------------------------------------------------------------- data
def make_data():
    out = {}
    for cam, name in CAMS.items():
        cfg = VS.load_config(str(M.FRICTION / 'configs' / f'{name}_eki.yaml'))
        throws = VS.load_throws(cfg)
        cfg = {k: v for k, v in cfg.items() if not k.startswith('_')}
        s = json.load(open(M.FRICTION / 'fits' / name / 'eki' / 'summary.json'))
        names = [t['name'][-8:] for t in throws]
        out[cam] = dict(cfg=cfg, throws=throws, names=names, rows=[len(t['times']) for t in throws],
                        stored=dict(friction=float(s['friction']), cost=float(s['cost']), evaluations=int(s['evaluations']), seed=s.get('seed'),
                                    same_throws=[t['name'][-8:] for t in s['throws']] == names))
    return out


def get_data(fresh=False):
    if DATA.exists() and not fresh:
        return pickle.load(open(DATA, 'rb'))
    d = O.in_child(make_data)
    tmp = DATA.with_suffix('.tmp')
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, DATA)
    return d


def orders(cam):
    """The orders the throws are taken in, as positions in the throw list of the camera. Defined on the left camera's 19 throws (forward = as
    recorded, reverse, three random permutations with fixed seeds); the right camera takes the same orders without the throw it has not got."""
    left, names = O.D['L']['names'], O.D[cam]['names']
    f = list(range(len(left)))
    out = dict(forward=f, reverse=f[::-1])
    for seed in (1, 2, 3):
        out[f'random{seed}'] = [int(i) for i in np.random.default_rng(seed).permutation(len(left))]
    return {name: [names.index(left[i]) for i in o if left[i] in names] for name, o in out.items()}


# --------------------------------------------------------------------------------------------------------------------- one fit
class Fit:
    """One EKI fit of one throw: the residual through the shared workers (O.worker / O.part: the one-throw residual of the pipeline), the trace.
    fixed = a friction value: the friction is no unknown (12 unknowns, the start values); prior = (m, s): one more residual (friction - m) / s;
    start = the start point of the friction in place of the config's 0.4."""

    def __init__(self, task_q, result_q, slot, uid, cam, k, seed=0, budget=None, fixed=None, prior=None, start=None, state=None, std=None):
        d = O.D[cam]
        self.q, self.result_q, self.slot, self.uid, self.cam, self.k = task_q, result_q, slot, uid, cam, int(k)
        self.cfg, th = d['cfg'], d['throws'][self.k]
        initial, (lower, upper), self.guesses = VS.layout(self.cfg, [th])
        self.fixed = None if fixed is None else float(fixed)
        self.prior = None if prior is None else (float(prior[0]), float(prior[1]))
        if self.fixed is None:
            if start is not None:
                initial[0] = float(start)
        else:
            initial, lower, upper = initial[1:], lower[1:], upper[1:]
            if state is not None:       # a warm start: the start values another fit of this throw ended with
                initial = np.clip(np.asarray(state, dtype=float), lower, upper)
        self.initial, self.lower, self.upper = initial, lower, upper
        self.rows = len(th['times'])
        self.total = 6 * self.rows + (self.prior is not None)
        self.tol, self.dims = VS.start_tolerance(self.cfg), self.cfg['box']['dimensions_m']
        # O.options: the pipeline's options (ensemble from the number of unknowns, initial_std 0.08, adaptive EKI, strict budget); a number as
        # `start` there only switches the uniform first values of unknown 0 off, which is a start value when the friction is fixed
        self.opts = O.options(self.cfg, 'eki', len(initial), seed, budget=budget, start=0.0 if self.fixed is not None else None)
        if std is not None:             # the spread of the first ensemble around the start point, as a fraction of the bound width
            self.opts['eki'] = dict(self.opts['eki'], initial_std=float(std))
        self.n = self.nbatch = self.rejected = self.rollouts = self.resubmitted = 0
        self.sim_seconds = 0.0
        self.best, self.best_x, self.best_r = np.inf, None, None
        self.improvements = []
        self.t0 = time.time()

    def full(self, x):
        x = np.asarray(x, dtype=float)
        return x if self.fixed is None else np.r_[self.fixed, x]

    def residual(self, theta):
        return self.batch([theta])[0]

    def batch(self, candidates):
        cands = [self.full(c) for c in candidates]
        self.nbatch += 1
        res, pending = [None] * len(cands), {}
        for i, x in enumerate(cands):
            _, states = VS.unpack(x, self.guesses)
            if VS.lowest_vertex_z(states[0]['position'], states[0]['quaternion'], self.dims) < -self.tol:
                continue        # a start more than the tolerance inside the table: the rejected vector, no rollout (the pipeline's rule)
            tag = (self.uid, self.nbatch, i)
            pending[tag] = x
            self.q.put((self.slot, tag, self.cam, self.k, x))
        waited = time.time()
        while pending:
            try:
                tag, r, sec = self.result_q.get(timeout=20)
            except queue.Empty:
                if time.time() - waited > O.RESUBMIT_S:
                    log(f'{self.uid}: no result for {O.RESUBMIT_S} s, {len(pending)} throws sent again')
                    for t, x in pending.items():
                        self.q.put((self.slot, t, self.cam, self.k, x))
                    self.resubmitted += len(pending)
                    waited = time.time()
                continue
            waited = time.time()
            if tag not in pending:
                continue
            if isinstance(r, str):
                raise RuntimeError(r)
            pending.pop(tag)
            self.rollouts += 1
            self.sim_seconds += sec
            res[tag[2]] = r
        out = []
        for x, r in zip(cands, res):
            self.n += 1
            if r is None:
                self.rejected += 1
                out.append(np.full(self.total, VS.REJECTED))
                continue
            v = r if self.prior is None else np.r_[r, (x[0] - self.prior[0]) / self.prior[1]]
            c = 0.5 * float(v @ v)
            if c < self.best:
                self.best, self.best_x, self.best_r = c, x.copy(), r
                self.improvements.append([self.n, c, float(x[0]), 0.5 * float(r @ r)])
            out.append(v)
        return out

    def finish(self, result):
        x = self.full(result.x)
        rp, rr = S.rms_of(self.cfg, self.best_r)
        same = bool(np.array_equal(x, self.best_x))
        return dict(friction=float(x[0]), cost=float(result.cost), cost_data=0.5 * float(self.best_r @ self.best_r), reported_is_best_seen=same, nfev=int(result.nfev),
                    message=str(result.message)[:120], evaluations=self.n, rollouts=self.rollouts, rejected=self.rejected, resubmitted=self.resubmitted,
                    sim_seconds=round(self.sim_seconds, 1), seconds=round(time.time() - self.t0, 1), rows=self.rows, parameters=len(self.initial),
                    rms_position_mm=rp, rms_rotation_deg=rr, x=x.tolist(), improvements=self.improvements, budget=int(self.opts['max_evaluations']),
                    ensemble_size=int(self.opts['eki']['ensemble_size']), global_indices=list(self.opts['eki'].get('global_indices', [0])),
                    initial_friction=float(self.full(self.initial)[0]), fixed=self.fixed, prior=self.prior, initial_std=float(self.opts['eki']['initial_std']),
                    start_cost=self.improvements[0][1] if self.improvements and self.improvements[0][0] == 1 else None)


def fit(ctx, uid, cam, k, seed=0, budget=None, fixed=None, prior=None, start=None, state=None, std=None):
    ev = Fit(*ctx, uid, cam, k, seed, budget, fixed, prior, start, state, std)
    result = O.get_optimize()(ev.residual, ev.initial, (ev.lower, ev.upper), ev.opts, evaluate_batch=ev.batch)
    return ev.finish(result)


def polish(task, ctx, uid):
    """Sweeps along the friction grid of one throw: at every point a short EKI fit of the 12 start values that starts from the best start values
    known at the neighbouring point (narrow first ensemble); a point keeps the lowest cost ever evaluated at its friction. Sweep 0 goes up the
    grid, sweep 1 down, and so on. Every number is the cost of a candidate that was really simulated at that friction, so the curve can only
    come down towards the true profile."""
    cam, k, grid = task['cam'], task['k'], task['grid']
    best = {i: (float(task['best'][i][0]), np.array(task['best'][i][1], dtype=float)) for i in range(len(grid))}
    steps, n = [], 0
    for sweep in range(task['sweeps']):
        up = sweep % 2 == 0
        for i in (range(1, len(grid)) if up else range(len(grid) - 2, -1, -1)):
            j = i - 1 if up else i + 1
            r = fit(ctx, (uid, n), cam, k, 1000 * sweep + i, task['budget'], grid[i], None, None, best[j][1], task['std'])
            n += 1
            steps.append(dict(sweep=sweep, friction=grid[i], source=grid[j], before=best[i][0], start_cost=r['start_cost'], cost=r['cost'],
                              improvements=[q[:2] for q in r['improvements']], **{q: r[q] for q in ('nfev', 'rollouts', 'rejected', 'sim_seconds')}))
            if r['cost'] < best[i][0]:
                best[i] = (r['cost'], np.array(r['x'][1:]))
    i = min(best, key=lambda q: best[q][0])
    return dict(steps=steps, best=[[best[q][0], best[q][1].tolist()] for q in range(len(grid))], grid=grid, cost=best[i][0], friction=grid[i],
                **{q: sum(st[q] for st in steps) for q in ('nfev', 'rollouts', 'rejected', 'sim_seconds')})


# --------------------------------------------------------------------------------------------------------------------- curve arithmetic
def at(imp, n):
    """The best cost among the first n evaluations of a fit (what the same fit with a budget of n reports: the EKI steps do not depend on the budget)."""
    c = None
    for row in imp:
        if row[0] > n:
            break
        c = row[1]
    return c


def local_quadratic(x, y, mu, npts):
    """Value, slope and curvature at mu of the quadratic fitted to the npts grid points nearest to mu, with tricube weights that reach zero at
    the next nearest point."""
    d = np.abs(x - mu)
    order = np.argsort(d, kind='stable')
    idx = order[:npts]
    h = d[order[npts]] if len(x) > npts else 1.5 * d[idx].max()
    w = (1 - np.minimum(d[idx] / h, 1) ** 3) ** 3
    sw = np.sqrt(w)
    A = np.c_[np.ones(len(idx)), x[idx] - mu, (x[idx] - mu) ** 2]
    c = np.linalg.lstsq(A * sw[:, None], y[idx] * sw, rcond=None)[0]
    return float(c[0]), float(c[1]), float(2 * c[2])


def chain(task, ctx, uid):
    """The throws one after another. V1: the friction of the previous fit is the start point of the next. V2: the next fit gets the residual
    (friction - m) / s; m = the fitted friction, 1 / s^2 = 1 / s_before^2 + the curvature of the throw's own profile cost at m (from the grid
    curve, local quadratic; a negative curvature counts as 0)."""
    cam, m, s, steps = task['cam'], task.get('start0'), None, []
    for i, k in enumerate(task['order']):
        r = fit(ctx, (uid, i), cam, k, task.get('seed', 0), task.get('budget'), None, None if s is None else (m, s), m)
        step = dict(k=int(k), name=O.D[cam]['names'][k], prior=None if s is None else [m, s], start=m, **{q: r[q] for q in (
            'friction', 'cost', 'cost_data', 'nfev', 'rollouts', 'rejected', 'sim_seconds', 'seconds', 'rms_position_mm', 'rms_rotation_deg', 'x', 'reported_is_best_seen')})
        m = r['friction']
        if task['variant'] == 'V2':
            x, y = (np.array(v) for v in task['curves'][str(k)])
            c = local_quadratic(x, y, m, task['npts'])[2]
            precision = max(c, 0.0) + (0.0 if s is None else 1.0 / s ** 2)
            s = 1.0 / np.sqrt(precision) if precision > 0 else None
            step.update(curvature=c, sd=s)
        steps.append(step)
        log(f"{task['key']}: step {i + 1} throw {step['name']} friction {m:.5f}" + (f' sd {s:.5f}' if s else '') + f" cost {r['cost']:.3f}")
    return dict(steps=steps, friction=m, sd=s, cost=steps[-1]['cost'], **{q: sum(st[q] for st in steps) for q in ('nfev', 'rollouts', 'rejected', 'sim_seconds')})


# --------------------------------------------------------------------------------------------------------------------- running the fits
def driver(task, conn, task_q, result_q, slot, uid):
    t0 = time.time()
    try:
        ctx = (task_q, result_q, slot)
        if task['kind'] == 'chain':
            res = chain(task, ctx, uid)
        elif task['kind'] == 'polish':
            res = polish(task, ctx, uid)
        else:
            res = fit(ctx, (uid, 0), task['cam'], task['k'], task.get('seed', 0), task.get('budget'), task.get('fixed'), task.get('prior'), task.get('start'))
    except Exception:
        res = dict(error=traceback.format_exc())
    conn.send(dict(key=task['key'], task={k: v for k, v in task.items() if k not in ('curves', 'best')}, seconds=round(time.time() - t0, 1), result=S.plain(res)))
    conn.close()


def run_tasks(tasks, workers, active):
    """One process per fit (or chain of fits), `active` at a time, and `workers` shared simulation processes. One JSON line per finished task.
    A fixed set of result queues (one per running task), because every queue costs file handles in every process."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context('fork')
    O.get_optimize()
    fast_q, task_q = ctx.Queue(), ctx.Queue()
    result_qs = [ctx.Queue() for _ in range(active)]

    def start_worker():
        p = ctx.Process(target=O.worker, args=(fast_q, task_q, result_qs), daemon=True)
        p.start()
        return p
    W = [start_worker() for _ in range(workers)]
    free, running, todo, done, t0, uid = list(range(active))[::-1], {}, list(tasks), 0, time.time(), itertools.count()
    f = open(JOURNAL, 'a')
    try:
        while todo or running:
            while todo and free:
                t, slot = todo.pop(0), free.pop()
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=driver, args=(t, b, task_q, result_qs[slot], slot, next(uid)))
                p.start()
                b.close()
                running[a] = (p, t, time.time(), slot)
            for a in wait(list(running), timeout=15):
                p, t, ts, slot = running.pop(a)
                try:
                    r = a.recv()
                    p.join()
                except (EOFError, OSError):
                    p.join()
                    r = dict(key=t['key'], task={k: v for k, v in t.items() if k not in ('curves', 'best')}, seconds=round(time.time() - ts, 1),
                             result=dict(error=f'the process of this fit died (exit code {p.exitcode})'))
                a.close()
                free.append(slot)
                done += 1
                f.write(json.dumps(r) + '\n')
                f.flush()
                res = r['result']
                log(f"done {done}/{len(tasks)} {r['key']} {r['seconds']} s " + (f"ERROR {res['error'].strip().splitlines()[-1]}" if 'error' in res else
                    f"cost {res['cost']:.4f} friction {res['friction']:.5f} evaluations {res['nfev']} rollouts {res['rollouts']} ({res['sim_seconds']} s simulated) rejected {res['rejected']}"))
            for i, p in enumerate(W):
                if not p.is_alive():
                    log(f'worker {i} died (exit code {p.exitcode}): replaced')
                    W[i] = start_worker()
    finally:
        for p in W:
            p.terminate()
        f.write(json.dumps(dict(key=f'RUN|{int(t0)}', task=dict(kind='run', tasks=len(tasks), finished=done, workers=workers, active=active), seconds=round(time.time() - t0, 1), result={})) + '\n')
        f.close()
    log(f'{done} tasks in {time.time() - t0:.0f} s')


def read_journal():
    done = {}
    if JOURNAL.exists():
        for line in open(JOURNAL):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if 'error' not in r['result'] or r['key'] not in done:
                    done[r['key']] = r
    return done


def used(J):
    return sum(r['result'].get('rollouts', 0) for r in J.values())


# --------------------------------------------------------------------------------------------------------------------- the tasks
def t_profile(cam, k, mu, seed, budget):
    return dict(kind='profile', cam=cam, k=k, fixed=float(mu), seed=seed, budget=budget, key=f'P|{cam}|{k:02d}|{mu:.4f}|s{seed}|b{budget}')


def t_single(cam, k, seed=0):
    return dict(kind='single', cam=cam, k=k, seed=seed, budget=BUDGET, key=f'S|{cam}|{k:02d}|s{seed}')


def tasks_check():
    return [t_single('L', 8), t_profile('L', 8, 0.36, 0, 1152), t_profile('L', 8, 0.36, 0, BUDGET),
            dict(kind='prior', cam='L', k=8, seed=0, budget=BUDGET, prior=[0.36, 0.01], start=0.36, key='C|prior|L|08|0.36|0.01')]


def tasks_pilot():
    T = [t_profile('L', 8, round(0.30 + 0.01 * i, 2), seed, BUDGET) for i in range(13) for seed in (0, 1)]
    T += [t_profile('L', k, mu, seed, BUDGET) for k in (0, 13) for mu in (0.30, 0.34, 0.38, 0.42) for seed in (0, 1)]
    return T


def tasks_polish_test(J):
    """Does the sweep work? Left camera throw 8 on its 0.02 grid, from the seed-0 fits of the pilot, two spreads of the first ensemble."""
    grid = [round(0.30 + 0.02 * i, 2) for i in range(7)]
    best = [[J[f'P|L|08|{mu:.4f}|s0|b{BUDGET}']['result'][q] for q in ('cost', 'x')] for mu in grid]
    best = [[c, x[1:]] for c, x in best]
    return [dict(kind='polish', cam='L', k=8, grid=grid, best=best, budget=485, std=std, sweeps=2, key=f'T|polish|L|08|std{std}|b485') for std in (0.02, 0.05)]


def report_polish_test(J):
    for key in sorted(k for k in J if k.startswith('T|polish')):
        r = J[key]['result']
        print(key, 'simulations', r['rollouts'], 'rejected', r['rejected'])
        print('  sweep friction  from   before   start    after 1 / 2 / 3 / 5 updates')
        for st in r['steps']:
            print(f"  {st['sweep']}     {st['friction']:.2f}    {st['source']:.2f}  {st['before']:7.3f}  " + (f"{st['start_cost']:7.3f}" if st['start_cost'] else '   -   ') + '  '
                  + '  '.join(f'{at(st["improvements"], n):7.3f}' for n in (97, 194, 291, 485)))
        print('  after the sweeps:', '  '.join(f'{mu:.2f} {c[0]:.3f}' for mu, c in zip(r['grid'], r['best'])))


def tasks_profiles(budget, J, cams=CAMS, grid=GRID):
    """The profile fits (friction fixed, the pipeline's EKI on the 12 start values, seed 0) of every throw on the grid; a point that the
    journal has with at least this budget is not run again."""
    have = {}
    for r in J.values():
        t = r['task']
        if t['kind'] == 'profile' and 'error' not in r['result'] and t['seed'] == 0:
            q = (t['cam'], t['k'], round(t['fixed'], 4))
            have[q] = max(have.get(q, 0), t['budget'])
    return [t_profile(cam, k, mu, 0, budget) for cam in cams for k in range(len(O.D[cam]['names'])) for mu in grid if have.get((cam, k, round(mu, 4)), 0) < budget]


def envelope(J):
    """{camera: {throw: {friction: [cost, 12 start values, key of the fit]}}}: the lowest cost of all fits with that friction fixed (the profile
    fits and the sweeps). Every entry is a candidate that was simulated at that friction, so it is an upper bound of the true profile cost."""
    E = {}

    def put(cam, k, mu, cost, x, key):
        d = E.setdefault(cam, {}).setdefault(int(k), {})
        mu = round(float(mu), 4)
        if mu not in d or cost < d[mu][0]:
            d[mu] = [float(cost), list(x), key]
    for r in J.values():
        t, res = r['task'], r['result']
        if 'error' in res:
            continue
        if t['kind'] == 'profile':
            put(t['cam'], t['k'], t['fixed'], res['cost'], res['x'][1:], r['key'])
        elif t['kind'] == 'polish':
            for mu, (c, x) in zip(res['grid'], res['best']):
                put(t['cam'], t['k'], mu, c, x, r['key'])
    return E


def cold(J, budget=1152):
    """{camera: {throw: {friction: cost}}} of the seed-0 profile fits alone, cut at the same number of evaluations."""
    C = {}
    for r in J.values():
        t, res = r['task'], r['result']
        if t['kind'] == 'profile' and 'error' not in res and t['seed'] == 0 and t['budget'] >= budget:
            C.setdefault(t['cam'], {}).setdefault(t['k'], {})[round(t['fixed'], 4)] = at(res['improvements'], budget)
    return C


def tasks_polish(J, rnd, cams=CAMS, grid=INNER, only=None):
    E, T = envelope(J), []
    for cam in cams:
        for k in range(len(O.D[cam]['names'])):
            if only is not None and (cam, k) not in only:
                continue
            g = [mu for mu in grid if round(mu, 4) in E.get(cam, {}).get(k, {})]
            if len(g) > 1:
                T.append(dict(kind='polish', cam=cam, k=k, grid=g, best=[E[cam][k][round(mu, 4)][:2] for mu in g], key=f'Q|{cam}|{k:02d}|r{rnd}', **POLISH))
    return T


def tasks_singles():
    return [t_single(cam, k) for cam in CAMS for k in range(len(O.D[cam]['names']))]


def curve(E, cam, k, grid=INNER):
    """The profile curve of one throw on the inner grid: friction values and the lowest cost found at each."""
    pts = [(mu, E[cam][k][round(mu, 4)][0]) for mu in grid if round(mu, 4) in E[cam][k]]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def tasks_chains(variant, names, J, npts, seed=0):
    T = []
    E = envelope(J) if variant == 'V2' else None
    for cam in CAMS:
        for name in names:
            t = dict(kind='chain', variant=variant, cam=cam, order_name=name, order=orders(cam)[name], seed=seed, budget=BUDGET, key=f'{variant}|{cam}|{name}|s{seed}')
            if variant == 'V2':
                t.update(npts=npts, curves={str(k): [v.tolist() for v in curve(E, cam, k)] for k in range(len(O.D[cam]['names']))})
            T.append(t)
    return T


def tasks_v1_last(J):
    """V1 in the other orders, the last step only: the fit of the order's last throw, started at the single-throw fit of the throw before it
    (what the chain hands over, up to the small effect of the start point that the forward chain shows)."""
    T = []
    for cam in CAMS:
        for name, o in orders(cam).items():
            if name != 'forward':
                T.append(dict(kind='chain', variant='V1', cam=cam, order_name=name, order=o[-1:], start0=J[f'S|{cam}|{o[-2]:02d}|s0']['result']['friction'], seed=0, budget=BUDGET,
                              key=f'V1last|{cam}|{name}|s0'))
    return T


# --------------------------------------------------------------------------------------------------------------------- reports
def report_check(J):
    ref = json.load(open(OUT / 'optimizer_scaling_test.json'))['fits']['R|1|eki|x1|s0']
    a = J['S|L|08|s0']['result']
    print(f"standard one-throw fit, left camera throw 8, seed 0: cost {a['cost']!r} friction {a['friction']!r} evaluations {a['nfev']} rollouts {a['rollouts']}")
    print(f"  the same fit in optimizer_scaling_test.json:       cost {ref['cost']!r} friction {ref['friction']!r} evaluations {ref['nfev']} rollouts {ref['rollouts']}")
    print(f"  identical: {a['cost'] == ref['cost'] and a['friction'] == ref['friction']}; improvements identical: {[q[:3] for q in a['improvements']] == ref['improvements']}")
    b, c = J['P|L|08|0.3600|s0|b1152']['result'], J[f'P|L|08|0.3600|s0|b{BUDGET}']['result']
    print(f"profile fit at 0.36 with budget 1152: cost {b['cost']!r}; the first 1152 evaluations of the fit with budget {BUDGET}: {at(c['improvements'], 1152)!r}; identical: {b['cost'] == at(c['improvements'], 1152)}")
    print(f"  budget {BUDGET}: cost {c['cost']!r}, unknowns {c['parameters']}, ensemble {c['ensemble_size']}, global_indices {c['global_indices']}, evaluations {c['nfev']}, rejected {c['rejected']}, {c['seconds']} s")
    d = J['C|prior|L|08|0.36|0.01']['result']
    print(f"fit with the extra residual (m 0.36, s 0.01): friction {d['friction']:.5f} cost {d['cost']:.4f} = data {d['cost_data']:.4f} + prior {d['cost'] - d['cost_data']:.4f} "
          f"(0.5 z^2 = {0.5 * ((d['friction'] - 0.36) / 0.01) ** 2:.4f}); reported = best seen: {d['reported_is_best_seen']}; evaluations {d['nfev']}, rejected {d['rejected']}")


def report_pilot(J):
    for k in (8, 0, 13):
        print(f"left camera throw {k} ({O.D['L']['names'][k]}, {O.D['L']['rows'][k]} rows): profile cost after 576 / 1152 / 1728 / 2304 evaluations, seed 0 | seed 1 | rejected, seconds")
        rows = {}
        for r in J.values():
            t = r['task']
            if t['kind'] == 'profile' and t['cam'] == 'L' and t['k'] == k and t['budget'] == BUDGET and 'error' not in r['result']:
                rows.setdefault(round(t['fixed'], 4), {})[t['seed']] = r['result']
        for mu in sorted(rows):
            cells = []
            for seed in (0, 1):
                x = rows[mu].get(seed)
                cells.append('  '.join(f'{at(x["improvements"], n):8.3f}' for n in (576, 1152, 1728, 2304)) if x else ' ' * 38)
            x = rows[mu].get(0) or rows[mu].get(1)
            print(f'  {mu:.2f}  {cells[0]}  |  {cells[1]}  |  {x["rejected"]:3d} {x["seconds"]:6.1f}')


def report_curves(J):
    E, C = envelope(J), cold(J)
    singles = {(r['task']['cam'], r['task']['k']): r['result'] for r in J.values() if r['task']['kind'] == 'single' and 'error' not in r['result']}
    for cam in CAMS:
        if cam not in E:
            continue
        print(f'camera {cam}: lowest cost found at each fixed friction (profile fits and sweeps) | single fit: friction, cost')
        print('  throw rows  ' + ' '.join(f'{mu:7.2f}' for mu in GRID))
        tot, totc, full = np.zeros(len(GRID)), np.zeros(len(GRID)), np.ones(len(GRID), bool)
        for k in sorted(E[cam]):
            v = [E[cam][k].get(round(mu, 4), [None])[0] for mu in GRID]
            c = [C.get(cam, {}).get(k, {}).get(round(mu, 4)) for mu in GRID]
            for i, (a, b) in enumerate(zip(v, c)):
                if a is None or b is None:
                    full[i] = False
                else:
                    tot[i] += a
                    totc[i] += b
            sg = singles.get((cam, k))
            print(f"  {k:2d} {O.D[cam]['rows'][k]:4d}    " + ' '.join('   -   ' if a is None else f'{a:7.3f}' for a in v) + (f"  | {sg['friction']:.4f} {sg['cost']:7.3f}" if sg else ''))
            print('     cold    ' + ' '.join('   -   ' if a is None else f'{a:7.3f}' for a in c))
        print('  sum        ' + ' '.join(f'{a:7.2f}' if ok else '   -   ' for a, ok in zip(tot, full)))
        print('  sum cold   ' + ' '.join(f'{a:7.2f}' if ok else '   -   ' for a, ok in zip(totc, full)))
        print(f"  stored joint fit of the pipeline: friction {O.D[cam]['stored']['friction']:.4f} cost {O.D[cam]['stored']['cost']:.2f}")


def report(J):
    kinds = {}
    for r in J.values():
        q = kinds.setdefault(r['task']['kind'], [0, 0, 0])
        q[0] += 1
        q[1] += 'error' in r['result']
        q[2] += r['result'].get('rollouts', 0)
    for kind, q in sorted(kinds.items()):
        print(f'{kind}: {q[0]} tasks, {q[1]} errors, {q[2]} simulations')
    print(f'simulations so far: {used(J)} of {SIM_LIMIT}')
    for r in J.values():
        if 'error' in r['result']:
            print('ERROR', r['key'], r['result']['error'].strip().splitlines()[-1])


# --------------------------------------------------------------------------------------------------------------------- analysis
FINE = np.round(np.arange(INNER[0], INNER[-1] + 1e-9, 0.0005), 4)      # where the smoothed curves are evaluated
STEPS = (1, 2, 3, 5, 10)


def smooth(x, y, npts):
    """Value, slope and curvature of a grid curve at every FINE friction (local quadratics through the npts nearest grid points)."""
    V = np.array([local_quadratic(x, y, mu, npts) for mu in FINE])
    return V[:, 0], V[:, 1], V[:, 2]


def sd_of(precision):
    return float(1 / np.sqrt(precision)) if precision > 0 else None


def gaussian_filter(SM, order):
    """V2 on the curves: what is known of the friction is a mean m and a standard deviation s; the next throw's curve plus 0.5 ((mu - m) / s)^2
    is minimised; m = that minimum, 1 / s^2 = 1 / s_before^2 + the curvature of the throw's curve there (a negative curvature counts as 0)."""
    m = s = None
    out = []
    for k in order:
        val, _, curv = SM[k]
        F = val if s is None else val + 0.5 * ((FINE - m) / s) ** 2
        i = int(np.argmin(F))
        m, c = float(FINE[i]), float(curv[i])
        s = sd_of(max(c, 0.0) + (0.0 if s is None else 1 / s ** 2))
        out.append(dict(k=int(k), friction=m, sd=s, curvature=c, at_edge=i in (0, len(FINE) - 1)))
    return out


def exact_product(SM, order):
    """The same without the Gaussian step: the curves are added up. After each throw: the minimum of the sum, and the mean and standard deviation
    of exp(-sum) over the inner grid range (the cost read as minus the logarithm of a probability). After the last throw the sum is the profile
    of the joint fit, whatever the order."""
    tot, out = np.zeros(len(FINE)), []
    for k in order:
        tot = tot + SM[k][0]
        w = np.exp(-(tot - tot.min()))
        w /= w.sum()
        mean = float(w @ FINE)
        out.append(dict(k=int(k), friction=float(FINE[int(np.argmin(tot))]), mean=mean, sd=float(np.sqrt(w @ (FINE - mean) ** 2)), cost=float(tot.min()),
                        edge_mass=float(w[:20].sum() + w[-20:].sum())))
    return out


def running(values):
    """V3: the mean of the first n single-throw values, their standard deviation, and that divided by sqrt(n)."""
    out = []
    for i in range(1, len(values) + 1):
        v = np.array(values[:i])
        sd = float(v.std(ddof=1)) if i > 1 else None
        out.append(dict(mean=float(v.mean()), sd=sd, se=None if sd is None else float(sd / np.sqrt(i))))
    return out


def joint_of(SM, n):
    tot = sum(SM[k][0] for k in range(n))
    i = int(np.argmin(tot))
    w = np.exp(-(tot - tot.min()))
    w /= w.sum()
    mean = float(w @ FINE)
    curv = float(sum(SM[k][2][i] for k in range(n)))
    return dict(friction=float(FINE[i]), cost=float(tot[i]), curvature=curv, sd=sd_of(curv), density_mean=mean, density_sd=float(np.sqrt(w @ (FINE - mean) ** 2)),
                at_edge=i in (0, len(FINE) - 1)), tot, i


def analyse(J, npts=7):
    E, C = envelope(J), cold(J)
    ref = json.load(open(OUT / 'optimizer_scaling_test.json'))['fits']
    A = {}
    for cam in CAMS:
        d = O.D[cam]
        n, grid = len(d['names']), np.array(INNER)
        SM = {k: smooth(*curve(E, cam, k), npts) for k in range(n)}
        yc = {k: np.array([C[cam][k][round(mu, 4)] for mu in INNER]) for k in range(n)}
        SMc = {k: smooth(grid, yc[k], npts) for k in range(n)}
        single = [J[f'S|{cam}|{k:02d}|s0']['result'] for k in range(n)]
        joint, tot, iJ = joint_of(SM, n)
        joint_cold, totc, _ = joint_of(SMc, n)
        throws = []
        for k in range(n):
            val, _, curv = SM[k]
            i, ic = int(np.argmin(val)), int(np.argmin(SMc[k][0]))
            y = curve(E, cam, k)[1]
            sg = single[k]
            inside = INNER[0] <= sg['friction'] <= INNER[-1]
            throws.append(dict(
                name=d['names'][k], rows=d['rows'][k],
                single=dict(friction=sg['friction'], cost=sg['cost'], rms_position_mm=sg['rms_position_mm'], rms_rotation_deg=sg['rms_rotation_deg'],
                            above_curve=float(sg['cost'] - np.interp(sg['friction'], FINE, val)) if inside else None),
                curve=dict(friction=float(FINE[i]), cost=float(val[i]), curvature=float(curv[i]), sd=sd_of(curv[i]), at_edge=i in (0, len(FINE) - 1),
                           roughness=float(np.sqrt(np.mean((y - np.interp(grid, FINE, val)) ** 2))), rise=float(val.max() - val.min()),
                           rise_to_joint=float(val[iJ] - val[i]), curvature_at_joint=float(curv[iJ])),
                cold=dict(friction=float(FINE[ic]), cost=float(SMc[k][0][ic]), curvature=float(SMc[k][2][ic]), sd=sd_of(SMc[k][2][ic]), at_edge=ic in (0, len(FINE) - 1),
                          roughness=float(np.sqrt(np.mean((yc[k] - np.interp(grid, FINE, SMc[k][0])) ** 2))), lowered_by=(yc[k] - y).tolist()),
                grid=dict(lowest=[E[cam][k].get(round(mu, 4), [None])[0] for mu in GRID], cold=[C[cam][k].get(round(mu, 4)) for mu in GRID])))
        od = orders(cam)
        mus = [t['single']['friction'] for t in throws]
        v3 = running([mus[k] for k in od['forward']])
        v2c = {name: gaussian_filter(SM, o) for name, o in od.items()}
        chains = {}
        for variant in ('V1', 'V2'):
            for name in od:
                r = J.get(f'{variant}|{cam}|{name}|s0')
                if r and 'error' not in r['result']:
                    chains.setdefault(variant, {})[name] = [{q: st.get(q) for q in ('k', 'name', 'friction', 'sd', 'cost', 'cost_data', 'prior', 'start', 'curvature', 'rollouts', 'rejected')}
                                                           for st in r['result']['steps']]
        v2_seed1 = {}
        for name in od:      # the same chain of fits with another optimizer seed: how far the optimizer alone moves the result
            r = J.get(f'V2|{cam}|{name}|s1')
            if r and 'error' not in r['result']:
                v2_seed1[name] = [{q: st.get(q) for q in ('k', 'name', 'friction', 'sd', 'cost', 'cost_data', 'prior', 'start', 'curvature', 'rollouts', 'rejected')} for st in r['result']['steps']]
        # the weights against the residuals the fits really leave: rms of the weighted residuals of the single fits (1 if the weights were the noise)
        dof = 6 * sum(d['rows']) - 13 * n
        level = float(np.sqrt(2 * sum(sg['cost'] for sg in single) / dof))
        SMs = {k: tuple(v / level ** 2 for v in SM[k]) for k in range(n)}
        js = joint_of(SMs, n)[0]
        scaled = dict(rms_weighted_residual=level, degrees_of_freedom=int(dof), cost_scale=float(1 / level ** 2),
                      joint=dict(friction=js['friction'], sd=js['sd'], density_sd=js['density_sd']),
                      filter={name: {q: gaussian_filter(SMs, o)[-1][q] for q in ('friction', 'sd')} for name, o in od.items()})
        def one_step(steps):
            """Every real V2 fit against the answer of its throw's curve for the same prior (m, s): the minimum of curve + 0.5 ((mu - m) / s)^2."""
            rows = []
            for st in steps:
                if not st.get('prior'):
                    continue
                m0, s0 = st['prior']
                F = SM[st['k']][0] + 0.5 * ((FINE - m0) / s0) ** 2
                i = int(np.argmin(F))
                rows.append(dict(k=st['k'], prior_mean=m0, prior_sd=s0, predicted=float(FINE[i]), fitted=st['friction'], sd_after=st['sd'], cost_predicted=float(F[i]), cost_fitted=st['cost']))
            dv = np.array([q['fitted'] - q['predicted'] for q in rows])
            zz = np.array([(q['fitted'] - q['predicted']) / q['sd_after'] for q in rows])
            dc = np.array([q['cost_fitted'] - q['cost_predicted'] for q in rows])
            mp, mf = np.array([q['predicted'] - q['prior_mean'] for q in rows]), np.array([q['fitted'] - q['prior_mean'] for q in rows])
            return dict(steps=rows, rms=float(np.sqrt(np.mean(dv ** 2))), mean=float(dv.mean()), max=float(np.abs(dv).max()), rms_in_sd=float(np.sqrt(np.mean(zz ** 2))),
                        cost_above_predicted=dict(median=float(np.median(dc)), min=float(dc.min()), max=float(dc.max()), above_half=int((dc > 0.5).sum())),
                        fitted_move_per_predicted_move=float(mp @ mf / (mp @ mp)))
        step_check = {name: one_step(c) for name, c in chains.get('V2', {}).items()}
        step_check.update({f'{name}, seed 1': one_step(c) for name, c in v2_seed1.items()})
        v1_last = {}
        for name, o in od.items():
            r = J.get(f'V1last|{cam}|{name}|s0')
            if r and 'error' not in r['result']:
                st = r['result']['steps'][-1]
                v1_last[name] = dict(friction=st['friction'], cost=st['cost'], start=st['start'], last_throw=st['name'], single_fit_of_last_throw=mus[o[-1]])
        v1_start = None
        if 'forward' in chains.get('V1', {}):      # how much the start point matters: the V1 fit of a throw against its single fit (start point 0.4)
            dv = np.array([st['friction'] - mus[st['k']] for st in chains['V1']['forward'][1:]])
            v1_start = dict(rms=float(np.sqrt(np.mean(dv ** 2))), max=float(np.abs(dv).max()), median=float(np.median(np.abs(dv))))
        rise = np.array([t['curve']['rise_to_joint'] for t in throws])
        z = np.array([(t['curve']['friction'] - joint['friction']) / t['curve']['sd'] for t in throws if t['curve']['sd'] and not t['curve']['at_edge']])
        zs = np.array([(t['single']['friction'] - joint['friction']) / t['curve']['sd'] for t in throws if t['curve']['sd'] and not t['curve']['at_edge']])
        sds = [t['curve']['sd'] for t in throws if t['curve']['sd']]
        lowered = np.concatenate([t['cold']['lowered_by'] for t in throws])
        joint_fits = [dict(source='pipeline (stored fit, other machine)', friction=d['stored']['friction'], cost=d['stored']['cost'])]
        if cam == 'L':
            joint_fits += [dict(source=f'optimizer_scaling_test, seed {q}', friction=ref[f'R|19|eki|x1|s{q}']['friction'], cost=ref[f'R|19|eki|x1|s{q}']['cost']) for q in (0, 1, 2)]
        sens = {}
        for q in (5, 9):
            SMq = {k: smooth(*curve(E, cam, k), q) for k in range(n)}
            jq = joint_of(SMq, n)[0]
            fq = {name: gaussian_filter(SMq, o)[-1] for name, o in od.items()}
            sens[str(q)] = dict(joint=dict(friction=jq['friction'], cost=jq['cost'], sd=jq['sd']), filter={name: dict(friction=v['friction'], sd=v['sd']) for name, v in fq.items()})
        A[cam] = dict(
            names=d['names'], rows=d['rows'], throws=throws, orders=od, joint_fits=joint_fits,
            joint_profile=joint, joint_profile_cold=joint_cold, sum_on_fine=dict(friction=FINE.tolist(), lowest=tot.tolist(), cold=totc.tolist()),
            sum_on_grid=dict(friction=GRID, lowest=[float(sum(t['grid']['lowest'][i] for t in throws)) for i in range(len(GRID))],
                             cold=[float(sum(t['grid']['cold'][i] for t in throws)) for i in range(len(GRID))]),
            single=dict(mean=float(np.mean(mus)), sd=float(np.std(mus, ddof=1)), se=float(np.std(mus, ddof=1) / np.sqrt(n)), min=float(np.min(mus)), max=float(np.max(mus)),
                        sum_cost=float(sum(t['single']['cost'] for t in throws))),
            curve_minima=dict(mean=float(np.mean([t['curve']['friction'] for t in throws])), sd=float(np.std([t['curve']['friction'] for t in throws], ddof=1)),
                              at_edge=int(sum(t['curve']['at_edge'] for t in throws)), median_sd=float(np.median(sds)) if sds else None, with_sd=len(sds),
                              sum_cost=float(sum(t['curve']['cost'] for t in throws))),
            calibration=dict(mean_rise_to_joint=float(rise.mean()), median_rise_to_joint=float(np.median(rise)), factor_from_rise=float(np.sqrt(2 * rise.mean())),
                             rms_z_curve_minima=float(np.sqrt(np.mean(z ** 2))) if len(z) else None, rms_z_single_fits=float(np.sqrt(np.mean(zs ** 2))) if len(zs) else None, throws_in_z=len(z)),
            roughness=dict(lowest_median=float(np.median([t['curve']['roughness'] for t in throws])), cold_median=float(np.median([t['cold']['roughness'] for t in throws])),
                           rise_median=float(np.median([t['curve']['rise'] for t in throws])), lowered_median=float(np.median(lowered)), lowered_p90=float(np.quantile(lowered, 0.9)),
                           lowered_max=float(lowered.max()), cold_curvature_not_positive=int(sum(t['cold']['curvature'] <= 0 for t in throws)),
                           lowest_curvature_not_positive=int(sum(t['curve']['curvature'] <= 0 for t in throws))),
            V1=chains.get('V1', {}), V1_last_step=v1_last, V1_start_point_effect=v1_start,
            V2=dict(fits=chains.get('V2', {}), fits_seed1=v2_seed1, curves=v2c, exact_forward=exact_product(SM, od['forward']), fits_against_curves=step_check), V3=v3,
            sensitivity=sens, npts=npts,
            weights_at_residual_level=scaled,
            smooth={str(k): [np.round(SM[k][0], 4).tolist(), np.round(SM[k][2], 1).tolist()] for k in range(n)})
    return A


def num(v, nd=4):
    return '   -   ' if v is None else f'{v:.{nd}f}'


def report_analysis(J, A=None):
    A = A or analyse(J)
    for cam, a in A.items():
        n = len(a['names'])
        print(f'===== camera {cam}: {n} throws =====')
        print('per throw: rows | single fit: friction cost above-curve | curve (lowest found): minimum cost sd edge rise-over-grid roughness rise-to-joint | cold fits alone: minimum cost sd roughness | lowered by (median, max)')
        for k, t in enumerate(a['throws']):
            c, cd, sg = t['curve'], t['cold'], t['single']
            print(f"  {k:2d} {t['name']} {t['rows']:3d} | {sg['friction']:.4f} {sg['cost']:7.3f} {num(sg['above_curve'], 2):>6} | {c['friction']:.4f} {c['cost']:7.3f} {num(c['sd']):>7} {'E' if c['at_edge'] else ' '} "
                  f"{c['rise']:6.2f} {c['roughness']:5.2f} {c['rise_to_joint']:6.2f} | {cd['friction']:.4f} {cd['cost']:7.3f} {num(cd['sd']):>7} {cd['roughness']:5.2f} | {np.median(cd['lowered_by']):5.2f} {max(cd['lowered_by']):5.2f}")
        print('sum on the grid:   ' + ' '.join(f'{mu:7.2f}' for mu in a['sum_on_grid']['friction']))
        print('  lowest found     ' + ' '.join(f'{v:7.2f}' for v in a['sum_on_grid']['lowest']))
        print('  cold fits alone  ' + ' '.join(f'{v:7.2f}' for v in a['sum_on_grid']['cold']))
        for label, j in (('joint profile (sum of the curves)', a['joint_profile']), ('  the same from the cold fits alone', a['joint_profile_cold'])):
            print(f"{label}: minimum at {j['friction']:.4f}, cost {j['cost']:.2f}, sd from the curvature {num(j['sd'])}, mean and sd of exp(-sum) {j['density_mean']:.4f} {j['density_sd']:.4f}{' (at the edge)' if j['at_edge'] else ''}")
        for f in a['joint_fits']:
            print(f"  joint EKI fit, {f['source']}: friction {f['friction']:.4f} cost {f['cost']:.2f}")
        print(f"single fits: mean {a['single']['mean']:.4f} sd {a['single']['sd']:.4f} se {a['single']['se']:.4f} range {a['single']['min']:.4f}-{a['single']['max']:.4f} sum of costs {a['single']['sum_cost']:.2f}")
        cm, cal, ro = a['curve_minima'], a['calibration'], a['roughness']
        print(f"curve minima: mean {cm['mean']:.4f} sd {cm['sd']:.4f}, {cm['at_edge']} at the edge of the inner grid, median sd from the curvature {num(cm['median_sd'])} ({cm['with_sd']} throws), sum of the minima {cm['sum_cost']:.2f}")
        print(f"calibration: mean rise of a throw's curve from its own minimum to the joint minimum {cal['mean_rise_to_joint']:.2f} (0.5 if the weights were the true noise; median {cal['median_rise_to_joint']:.2f}) "
              f"-> factor {cal['factor_from_rise']:.2f}; rms of (curve minimum - joint) / sd {num(cal['rms_z_curve_minima'], 2)}, of (single fit - joint) / sd {num(cal['rms_z_single_fits'], 2)} ({cal['throws_in_z']} throws)")
        print(f"roughness: median deviation of the grid values from the smoothed curve {ro['lowest_median']:.2f} (cold alone {ro['cold_median']:.2f}), median rise of a curve over the inner grid {ro['rise_median']:.2f}; "
              f"the sweeps lowered the cold values by median {ro['lowered_median']:.2f}, 90 % {ro['lowered_p90']:.2f}, max {ro['lowered_max']:.2f}; curvature at the minimum not positive: {ro['lowest_curvature_not_positive']} (cold {ro['cold_curvature_not_positive']})")
        print('after n throws (forward): V1 fit | V2 fits: m s | V2 curves: m s | sum of curves: minimum mean sd | V3: mean sd se')
        v1, v2 = a['V1'].get('forward'), a['V2']['fits'].get('forward')
        for i in range(n):
            if i + 1 in STEPS or i == n - 1 or True:
                c, e, w = a['V2']['curves']['forward'][i], a['V2']['exact_forward'][i], a['V3'][i]
                print(f"  {i + 1:2d} {a['names'][a['orders']['forward'][i]]} | {num(v1[i]['friction']) if v1 else '   -   '} | " + (f"{v2[i]['friction']:.4f} {num(v2[i]['sd'])}" if v2 else '   -      -   ')
                      + f" | {c['friction']:.4f} {num(c['sd'])} | {e['friction']:.4f} {e['mean']:.4f} {e['sd']:.4f} | {w['mean']:.4f} {num(w['sd'])} {num(w['se'])}")
        print('final by order: V2 curves m s (edge)' + (' | V2 fits m s' if a['V2']['fits'] else '') + (' | V1 fits' if a['V1'] else ''))
        for name in a['orders']:
            c = a['V2']['curves'][name][-1]
            line = f"  {name:8s} {c['friction']:.4f} {num(c['sd'])} {'E' if any(q['at_edge'] for q in a['V2']['curves'][name]) else ' '}"
            if name in a['V2']['fits']:
                line += f" | {a['V2']['fits'][name][-1]['friction']:.4f} {num(a['V2']['fits'][name][-1]['sd'])}"
            if name in a['V2']['fits_seed1']:
                line += f" | seed 1: {a['V2']['fits_seed1'][name][-1]['friction']:.4f} {num(a['V2']['fits_seed1'][name][-1]['sd'])}"
            if name in a['V1']:
                line += f" | {a['V1'][name][-1]['friction']:.4f} (last throw {a['V1'][name][-1]['name']})"
            if name in a['V1_last_step']:
                q = a['V1_last_step'][name]
                line += f" | V1 last step {q['friction']:.4f} (last throw {q['last_throw']}, its single fit {q['single_fit_of_last_throw']:.4f}, start {q['start']:.4f})"
            print(line)
        w = a['weights_at_residual_level']
        print(f"  weights against the residuals: rms weighted residual of the single fits {w['rms_weighted_residual']:.3f} ({w['degrees_of_freedom']} degrees of freedom); with the cost scaled by "
              f"{w['cost_scale']:.2f} (weights at the residual level): joint {w['joint']['friction']:.4f} sd {num(w['joint']['sd'])}; filter "
              + ', '.join(f"{name} {v['friction']:.4f} {num(v['sd'])}" for name, v in w['filter'].items()))
        if a.get('variance_with_start_values_held'):
            h = a['variance_with_start_values_held']
            print(f"  start values held instead of optimised again ({len(h['throws'])} throws): 0.02 away in friction the cost is {h['cost_above_lowest_median']:.1f} above the lowest known there (median); "
                  f"curvature in the friction {h['curvature_ratio_median']:.0f} times the profile's; sd of one throw {h['sd_held_median']:.4f} against {h['sd_profile_median']:.4f}: "
                  f"{h['sd_ratio_median']:.1f} times narrower (quartiles {h['sd_ratio_quartiles'][0]:.1f} {h['sd_ratio_quartiles'][1]:.1f}, range {h['sd_ratio_min']:.1f}-{h['sd_ratio_max']:.1f})")
        if a['V2']['fits_seed1'].get('forward') and a['V2']['fits'].get('forward'):
            p, q = a['V2']['fits']['forward'], a['V2']['fits_seed1']['forward']
            print('  V2 fits forward, seed 0 | seed 1 after n throws: ' + '; '.join(f"{i + 1}: {p[i]['friction']:.4f} | {q[i]['friction']:.4f}" for i in range(n) if i + 1 in STEPS or i == n - 1))
        for name, q in a['V2']['fits_against_curves'].items():
            c = q['cost_above_predicted']
            print(f"  V2 fits {name}, each fit against the answer of its throw's curve for the same prior ({len(q['steps'])} fits): friction rms {q['rms']:.4f} (mean {q['mean']:+.4f}, max {q['max']:.4f}) = "
                  f"{q['rms_in_sd']:.2f} of the sd after the step; fitted move / predicted move {q['fitted_move_per_predicted_move']:.2f}; cost of the fit above the curve's minimum: median {c['median']:+.3f}, "
                  f"{c['min']:+.3f} to {c['max']:+.3f}, {c['above_half']} fits more than 0.5 above")
        if a['V1_start_point_effect']:
            q = a['V1_start_point_effect']
            print(f"  V1 forward against the single fits of the same throws (only the start point differs): rms {q['rms']:.4f}, median {q['median']:.4f}, max {q['max']:.4f}")
        for q, sv in a['sensitivity'].items():
            print(f"  with {q} grid points per local quadratic: joint {sv['joint']['friction']:.4f} sd {num(sv['joint']['sd'])}; filter " + ', '.join(f"{name} {v['friction']:.4f} {num(v['sd'])}" for name, v in sv['filter'].items()))


def compact(J):
    """Every fit of the journal without its long traces."""
    fits = {}
    for key, r in J.items():
        t, res = r['task'], r['result']
        if t['kind'] == 'run' or 'error' in res:
            continue
        if t['kind'] in ('profile', 'single', 'prior'):
            imp = res['improvements']
            fits[key] = dict(kind=t['kind'], camera=t['cam'], throw=O.D[t['cam']]['names'][t['k']], k=t['k'], seed=t['seed'], budget=t['budget'], fixed_friction=t.get('fixed'), prior=t.get('prior'),
                             friction=res['friction'], cost=res['cost'], cost_data=res['cost_data'], evaluations=res['nfev'], simulations=res['rollouts'], rejected=res['rejected'],
                             seconds=res['seconds'], rms_position_mm=res['rms_position_mm'], rms_rotation_deg=res['rms_rotation_deg'], x=res['x'],
                             cost_after={str(n): at(imp, n) for n in (576, 1152, 1728, 2304) if n <= t['budget']}, last_improvement_at=imp[-1][0])
        elif t['kind'] == 'chain':
            fits[key] = dict(kind='chain', variant=t['variant'], camera=t['cam'], order=t['order_name'], throws=[O.D[t['cam']]['names'][k] for k in t['order']], evaluations=res['nfev'],
                             simulations=res['rollouts'], rejected=res['rejected'], seconds=r['seconds'],
                             steps=[{q: st.get(q) for q in ('k', 'name', 'start', 'prior', 'friction', 'sd', 'curvature', 'cost', 'cost_data', 'nfev', 'rollouts', 'rejected',
                                                            'rms_position_mm', 'rms_rotation_deg', 'x')} for st in res['steps']])
        elif t['kind'] == 'polish':
            fits[key] = dict(kind='sweep', camera=t['cam'], throw=O.D[t['cam']]['names'][t['k']], k=t['k'], grid=res['grid'], budget=t['budget'], initial_std=t['std'], sweeps=t['sweeps'],
                             evaluations=res['nfev'], simulations=res['rollouts'], rejected=res['rejected'], seconds=r['seconds'], lowest=[b[0] for b in res['best']],
                             steps=[dict(sweep=st['sweep'], friction=st['friction'], source=st['source'], before=st['before'], start_cost=st['start_cost'], cost=st['cost'],
                                         cost_after={str(n): at(st['improvements'], n) for n in (97, 194, 291, 485) if n <= t['budget']}) for st in res['steps']])
    return fits


def pilot_block(J):
    """The pilot: profile fits of three left-camera throws with two optimizer seeds and the full budget, to see what the fits can resolve."""
    out = {}
    for k in (8, 0, 13):
        rows = {}
        for r in J.values():
            t = r['task']
            if t['kind'] == 'profile' and t['cam'] == 'L' and t['k'] == k and t['budget'] == BUDGET and 'error' not in r['result']:
                rows.setdefault(round(t['fixed'], 4), {})[t['seed']] = r['result']['improvements']
        both = [mu for mu in sorted(rows) if 0 in rows[mu] and 1 in rows[mu]]
        if not both:
            continue
        tab = {f'{mu:.2f}': {f'seed {s}': {str(n): at(rows[mu][s], n) for n in (576, 1152, 1728, 2304)} for s in (0, 1)} for mu in both}
        d = lambda n: np.array([abs(at(rows[mu][0], n) - at(rows[mu][1], n)) for mu in both])
        gain = np.array([at(rows[mu][s], 1152) - at(rows[mu][s], 2304) for mu in both for s in (0, 1)])
        out[O.D['L']['names'][k]] = dict(k=k, rows=O.D['L']['rows'][k], cost_after_evaluations=tab,
                                         seed_difference_1152=dict(median=float(np.median(d(1152))), max=float(d(1152).max())),
                                         seed_difference_2304=dict(median=float(np.median(d(2304))), max=float(d(2304).max())),
                                         lower_with_2304_than_1152=dict(median=float(np.median(gain)), max=float(gain.max())))
    return out


def held_start(fits, A):
    """What a variance read off the friction alone would claim. Every sweep step first simulates the neighbouring grid point's best start values
    at its own friction (start_cost): the cost 0.02 away in friction with the start values held. Above the lowest cost known at that friction
    it is 0.5 (H - P) 0.02^2, with H the curvature of the cost in the friction with the start values held and P the curvature of the profile
    cost (start values optimised again). Per throw: the median over its sweep steps; sd = 1 / sqrt(curvature). fits: the compact fits of the
    JSON; A: its cameras block."""
    out = {}
    for cam, a in A.items():
        rows = []
        for k, t in enumerate(a['throws']):
            f = next((q for q in fits.values() if q['kind'] == 'sweep' and q['camera'] == cam and q['k'] == k and len(q['grid']) == len(INNER)), None)
            P = t['curve']['curvature']
            if f is None or P <= 0:
                continue
            low = {round(g, 4): v for g, v in zip(f['grid'], f['lowest'])}
            st = [s for s in f['steps'] if isinstance(s['source'], (int, float)) and abs(s['friction'] - s['source']) > 1e-9]
            if not st:
                continue
            above = [s['start_cost'] - low[round(s['friction'], 4)] for s in st]
            H = float(np.median([2 * v / (s['friction'] - s['source']) ** 2 for v, s in zip(above, st)])) + P
            rows.append(dict(k=k, name=t['name'], cost_above_lowest=float(np.median(above)), curvature_held=H, curvature_profile=float(P), sd_held=float(1 / np.sqrt(H)), sd_profile=float(1 / np.sqrt(P))))
        if not rows:
            continue
        r = np.array([q['sd_profile'] / q['sd_held'] for q in rows])
        out[cam] = dict(throws=rows, step=0.02, cost_above_lowest_median=float(np.median([q['cost_above_lowest'] for q in rows])), curvature_ratio_median=float(np.median(r ** 2)),
                        sd_ratio_median=float(np.median(r)), sd_ratio_quartiles=[float(v) for v in np.quantile(r, [0.25, 0.75])], sd_ratio_min=float(r.min()), sd_ratio_max=float(r.max()),
                        sd_held_median=float(np.median([q['sd_held'] for q in rows])), sd_profile_median=float(np.median([q['sd_profile'] for q in rows])))
    return out


def figure(A, path):
    """One figure, one row per camera. Column 1: the cost of each throw alone at a fixed friction above its own lowest value (grey, one line per
    throw, a dot at each minimum) and of all throws added, per throw (black). Column 2: the friction estimate after each throw in forward order
    (V1 blue circles, V2 orange squares, V3 aqua diamonds; grey band and dashed line: the joint EKI fits). Column 3: the standard deviation V2
    and V3 claim after each throw (open squares: V2 on the curves). Column 4: the final estimates of every variant and order with their claimed
    standard deviation. Prints a check of the drawn figure (texts outside the figure or on top of each other, ink per panel): it is made where
    it cannot be looked at."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

    INK, INK2, GRIDC, AXIS, MUTE, BAND = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#b4b4b4', '#e4e4e4'
    COL = dict(V1='#257de0', V2='#f47230', V3='#00b894')
    MARK = dict(V1='o', V2='s', V3='D')
    LW, MS = 1.5, 6.2
    REF = dict(color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)
    rc = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.75, 'axes.labelcolor': INK2, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
          'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.color': GRIDC,
          'grid.linewidth': 0.75, 'grid.linestyle': '-', 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
          'savefig.facecolor': 'white', 'legend.frameon': False, 'legend.fontsize': 8.5, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round'}
    camera = dict(L='Left camera', R='Right camera')
    f2 = FuncFormatter(lambda v, _: f'{v:.2f}')
    nan = lambda v: np.nan if v is None else v

    def series(ax, x, y, v, filled=True, lw=LW, ms=MS):
        y = [nan(q) for q in y]
        ax.plot(x, y, color=COL[v], lw=lw, zorder=3)
        ax.plot(x, y, ls='none', marker=MARK[v], ms=ms, mfc=COL[v] if filled else 'white', mec='white' if filled else COL[v], mew=1.2, zorder=4)

    def span(values, step, pad):
        lo, hi = min(values) - pad, max(values) + pad
        return step * np.floor(lo / step), step * np.ceil(hi / step)

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(18, 9.4), dpi=140, layout='constrained')
        gs = fig.add_gridspec(3, 4, height_ratios=[0.1, 1, 1], width_ratios=[1.0, 1.2, 1.0, 1.45])
        fig.suptitle('Friction from the white-paper throws one after another, against the joint fit (SIMPLE, EKI; collection 232 run 16)', x=0.006, ha='left', fontsize=12.5, fontweight='bold')
        panels = []
        for r, cam in enumerate(A):
            a = A[cam]
            n = len(a['names'])
            xs = np.arange(1, n + 1)
            jf = sorted(f['friction'] for f in a['joint_fits'])
            jmid = float(np.median(jf))
            v1, v2 = a['V1'].get('forward'), a['V2']['fits'].get('forward')
            # column 1: the curves
            ax = fig.add_subplot(gs[r + 1, 0])
            rises = []
            for k in range(n):
                y = np.array(a['smooth'][str(k)][0]) - a['throws'][k]['curve']['cost']
                rises.append(y.max())
                ax.plot(FINE, y, color=MUTE, lw=0.8, zorder=2)
            tot = np.array(a['sum_on_fine']['lowest'])
            ax.plot(FINE, (tot - tot.min()) / n, color=INK, lw=1.9, zorder=4)
            ax.plot([t['curve']['friction'] for t in a['throws']], np.zeros(n), ls='none', marker='o', ms=5, mfc=INK2, mec='white', mew=0.9, zorder=5, clip_on=False)
            ax.axvline(jmid, **REF)
            ax.set_xlim(INNER[0], INNER[-1])
            ax.set_ylim(0, float(np.ceil(np.quantile(rises, 0.75))))
            ax.xaxis.set_major_locator(MultipleLocator(0.04))
            ax.xaxis.set_major_formatter(f2)
            ax.set_title(f'{camera[cam]}, {n} throws\nCost of each throw at a fixed\nfriction, above its own lowest', loc='left')
            ax.set_xlabel('friction (fixed in the fit)')
            ax.set_ylabel('cost above the lowest')
            panels.append((f'{cam} curves', ax))
            # column 2: the estimate after each throw
            ax = fig.add_subplot(gs[r + 1, 1])
            if jf[-1] > jf[0]:
                ax.axhspan(jf[0], jf[-1], color=BAND, lw=0, zorder=1)
            ax.axhline(jmid, **REF)
            vals = [w['mean'] for w in a['V3']]
            if v1:
                series(ax, xs, [s['friction'] for s in v1], 'V1')
                vals += [s['friction'] for s in v1]
            series(ax, xs, [w['mean'] for w in a['V3']], 'V3')
            if v2:
                series(ax, xs, [s['friction'] for s in v2], 'V2')
                vals += [s['friction'] for s in v2]
            ax.set_xlim(0.3, n + 0.7)
            ax.set_ylim(*span(vals, 0.02, 0.004))
            ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, n]))
            ax.yaxis.set_major_formatter(f2)
            ax.set_title('Friction estimate after each throw,\nforward order\n(dashed, grey band: the joint fits)', loc='left')
            ax.set_xlabel('number of throws used')
            ax.set_ylabel('friction')
            panels.append((f'{cam} estimate', ax))
            # column 3: the claimed standard deviation
            ax = fig.add_subplot(gs[r + 1, 2])
            ax.axhline(a['single']['sd'], **REF)
            ax.axhline(0.004, **REF)
            series(ax, xs, [q['sd'] for q in a['V2']['curves']['forward']], 'V2', filled=False, lw=0.9, ms=5.2)
            series(ax, xs[1:], [w['se'] for w in a['V3'][1:]], 'V3')
            if v2:
                series(ax, xs, [s['sd'] for s in v2], 'V2')
            ax.set_yscale('log')
            ax.set_ylim(0.001, 0.2)
            ax.yaxis.set_major_locator(FixedLocator([0.001, 0.003, 0.01, 0.03, 0.1]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(0.3, n + 0.7)
            ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, n]))
            ax.set_title(f"Standard deviation claimed\n(dashed: single-fit scatter {a['single']['sd']:.3f},\njoint fit seed to seed 0.004)", loc='left')
            ax.set_xlabel('number of throws used')
            ax.set_ylabel('standard deviation of the friction')
            panels.append((f'{cam} sd', ax))
            # column 4: the final estimates
            ax = fig.add_subplot(gs[r + 1, 3])
            j = a['joint_profile']
            rows = [('joint EKI fits', None, jf, None, True), ('sum of the curves', None, [j['friction']], j['density_sd'], False)]
            rows += [(f'V1 {name}', 'V1', [c[-1]['friction']], None, True) for name, c in a['V1'].items()]
            rows += [(f'V1 {name}', 'V1', [c['friction']], None, False) for name, c in a['V1_last_step'].items()]
            rows += [(f'V2 fits {name}', 'V2', [c[-1]['friction']], c[-1]['sd'], True) for name, c in a['V2']['fits'].items()]
            rows += [(f'V2 fits {name}, seed 1', 'V2', [c[-1]['friction']], c[-1]['sd'], True) for name, c in a['V2']['fits_seed1'].items()]
            rows += [(f'V2 curves {name}', 'V2', [c[-1]['friction']], c[-1]['sd'], False) for name, c in a['V2']['curves'].items()]
            rows += [('V3 mean', 'V3', [a['V3'][-1]['mean']], a['V3'][-1]['se'], True)]
            ext = []
            for i, (label, v, xv, err, filled) in enumerate(rows):
                y = len(rows) - 1 - i
                col, mk = (COL[v], MARK[v]) if v else (INK2, 'o')
                if err:
                    ax.plot([xv[0] - err, xv[0] + err], [y, y], color=col, lw=LW, zorder=3)
                    ext += [xv[0] - err, xv[0] + err]
                ax.plot(xv, [y] * len(xv), ls='none', marker=mk, ms=MS, mfc=col if filled else 'white', mec='white' if filled else col, mew=1.2, zorder=4)
                ext += list(xv)
            ax.axvline(jmid, **REF)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([q[0] for q in rows][::-1])
            ax.set_ylim(-0.7, len(rows) - 0.3)
            ax.set_xlim(*span(ext, 0.01, 0.003))
            ax.xaxis.set_major_formatter(f2)
            ax.grid(axis='y', visible=False)
            ax.tick_params(axis='y', length=0)
            ax.set_title('Final estimates; bar = plus and minus the\nstandard deviation the method claims\n(open blue circle: last fit of the order only)', loc='left')
            ax.set_xlabel('friction')
            panels.append((f'{cam} final', ax))
        for _, ax in panels:
            ax.tick_params(length=3)
        axl = fig.add_subplot(gs[0, :])
        axl.axis('off')
        mk = lambda v, filled=True: Line2D([], [], color=COL[v], lw=LW if filled else 0.9, marker=MARK[v], ms=MS, mfc=COL[v] if filled else 'white', mec='white' if filled else COL[v], mew=1.2)
        H = [mk('V1'), mk('V2'), mk('V2', False), mk('V3'), Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 3))), Line2D([], [], color=MUTE, lw=0.8), Line2D([], [], color=INK, lw=1.9)]
        axl.legend(H, ['V1 value only (real fits)', 'V2 filter with the fit\'s own variance (real fits)', 'V2 computed on the curves', 'V3 running mean of single-throw fits',
                       'joint fits / reference values', 'one throw alone', 'all throws added, per throw'], loc='center left', ncol=7, borderaxespad=0, handlelength=2.4, columnspacing=2.0)
        # the check of the drawn figure
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        W, Hpx = fig.canvas.get_width_height()
        texts = [t for t in fig.texts]
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                texts += list(leg.get_texts())
            if not ax.axison:
                continue
            texts += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(axis.get_view_interval())
                texts += [t.label1 for t in axis.get_major_ticks() if t.label1.get_visible() and lo - 1e-9 * (hi - lo) <= t.get_loc() <= hi + 1e-9 * (hi - lo)]
        boxes = [(t.get_text().replace('\n', ' / '), t.get_window_extent(rend)) for t in texts if t.get_visible() and t.get_text().strip()]
        outside = [s for s, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > Hpx]
        over = [(boxes[i][0], boxes[j][0]) for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                if boxes[i][1].x0 < boxes[j][1].x1 - 1 and boxes[j][1].x0 < boxes[i][1].x1 - 1 and boxes[i][1].y0 < boxes[j][1].y1 - 1 and boxes[j][1].y0 < boxes[i][1].y1 - 1]
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
        print(f'\nfigure check: {W} x {Hpx} px, {len(boxes)} texts, outside the figure: {outside}, on top of each other: {over}')
        for name, ax in panels:
            bb = ax.get_window_extent(rend)
            crop = img[max(0, Hpx - int(bb.y1)):Hpx - int(bb.y0), int(bb.x0):int(bb.x1)]
            inside = total = 0
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            for line in ax.lines:
                xd, yd = (np.asarray(v, dtype=float) for v in line.get_data())
                ok = np.isfinite(xd) & np.isfinite(yd)
                total += int(ok.sum())
                inside += int((ok & (xd >= x0) & (xd <= x1) & (yd >= min(y0, y1)) & (yd <= max(y0, y1))).sum())
            print('  ', dict(panel=name, width_px=int(bb.width), height_px=int(bb.height), lines=len(ax.lines), points_in_view=round(inside / max(total, 1), 3),
                             colour_ink=round(float(((crop.max(axis=2) - crop.min(axis=2)) > 60).mean()), 4), dark_ink=round(float((crop.max(axis=2) < 200).mean()), 4)))
        fig.savefig(path, dpi=140)
        plt.close(fig)


def finish(draw=True):
    J = read_journal()
    A = analyse(J)
    by = {}
    for r in J.values():
        kind = r['task']['kind']
        if kind == 'run' or 'error' in r['result']:
            continue
        q = by.setdefault(dict(polish='sweep').get(kind, kind), dict(tasks=0, simulations=0, evaluations=0, rejected_candidates=0))
        q['tasks'] += 1
        q['simulations'] += r['result']['rollouts']
        q['evaluations'] += r['result']['nfev']
        q['rejected_candidates'] += r['result']['rejected']
    runs = [dict(tasks=r['task']['tasks'], workers=r['task']['workers'], active=r['task']['active'], seconds=r['seconds']) for r in J.values() if r['task']['kind'] == 'run']
    fits = compact(J)
    for cam, q in held_start(fits, A).items():
        A[cam]['variance_with_start_values_held'] = q
    out = dict(test='sequential friction test: the friction from the white-paper throws one after another, compared with the joint fit', generated=time.strftime('%Y-%m-%dT%H:%M:%S'),
               description=__doc__, settings=dict(simulator='simple', optimizer='eki', unknowns_per_throw=13, ensemble=O.rule(13)[0], budget=BUDGET, initial_std=O.PRIOR_STD,
                                                  friction_bounds=[float(O.D['L']['cfg']['friction']['bounds'][0]), float(O.D['L']['cfg']['friction']['bounds'][1])],
                                                  friction_start=float(O.D['L']['cfg']['friction']['initial']), observation_weights=O.D['L']['cfg']['observation_weights'],
                                                  grid=GRID, inner_grid=INNER, profile_fit=dict(unknowns=12, ensemble=O.rule(12)[0], budget=1152, seed=0, initial_std=O.PRIOR_STD),
                                                  sweep=POLISH, local_quadratic_points=A['L']['npts'], fine_step=0.0005, configs={cam: f'results/friction/configs/{name}_eki.yaml' for cam, name in CAMS.items()}),
               simulations=dict(limit=SIM_LIMIT, total=used(J), by_kind=by), wall_time=dict(runs=runs, seconds=round(sum(q['seconds'] for q in runs), 1)),
               cameras=A, pilot=pilot_block(J), fits=fits)
    path = OUT / 'sequential_friction_test.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(S.plain(out)))
    os.replace(tmp, path)
    report_analysis(J, A)
    print(f"\nsimulations: {used(J)} of {SIM_LIMIT}; by kind: {by}; wall time of the runs: {out['wall_time']['seconds']} s; {path} written ({path.stat().st_size} bytes)")
    if draw:
        figure(A, OUT / 'sequential_friction_test.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='', help='comma list of: check, pilot, polishtest, profiles, singles, v1, v2, polish, v1last')
    ap.add_argument('--budget', type=int, default=1152, help='evaluations of a profile fit')
    ap.add_argument('--orders', default='forward')
    ap.add_argument('--round', type=int, default=1, help='number of the round of sweeps')
    ap.add_argument('--seed', type=int, default=0, help='optimizer seed of the V2 chains')
    ap.add_argument('--npts', type=int, default=7)
    ap.add_argument('--workers', type=int, default=25)
    ap.add_argument('--active', type=int, default=20)
    ap.add_argument('--report', default='', help='comma list of: check, pilot, polishtest, tasks, curves, analysis')
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--finish', action='store_true', help='the analysis -> sequential_friction_test.json, the figure -> sequential_friction_test.png')
    ap.add_argument('--no-figure', action='store_true')
    ap.add_argument('--from-json', action='store_true', help='print the analysis and draw the figure again from sequential_friction_test.json; needs neither the journal nor a simulation')
    a = ap.parse_args()
    if a.from_json:
        path = OUT / 'sequential_friction_test.json'
        out = json.load(open(path))
        A = out['cameras']
        if any('variance_with_start_values_held' not in q for q in A.values()):      # a block added after the first --finish: computed from the fits in the JSON, then stored
            for cam, q in held_start(out['fits'], A).items():
                A[cam]['variance_with_start_values_held'] = q
            out.update(description=__doc__, amended=time.strftime('%Y-%m-%dT%H:%M:%S'))
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(S.plain(out)))
            os.replace(tmp, path)
        report_analysis(None, A)
        if not a.no_figure:
            figure(A, OUT / 'sequential_friction_test.png')
        return
    O.D = get_data()
    J = read_journal()
    T = []
    for what in [w for w in a.run.split(',') if w]:
        T += dict(check=tasks_check, pilot=tasks_pilot, polishtest=lambda: tasks_polish_test(J), singles=tasks_singles, profiles=lambda: tasks_profiles(a.budget, J),
                  polish=lambda: tasks_polish(J, a.round), v1=lambda: tasks_chains('V1', a.orders.split(','), J, a.npts), v1last=lambda: tasks_v1_last(J),
                  v2=lambda: tasks_chains('V2', a.orders.split(','), J, a.npts, a.seed))[what]()
    seen, todo = set(), []
    for t in T:
        if t['key'] not in seen and (t['key'] not in J or 'error' in J[t['key']]['result']):
            seen.add(t['key'])
            todo.append(t)
    if a.run:
        planned = sum(t['budget'] * (len(t['order']) if t['kind'] == 'chain' else t['sweeps'] * (len(t['grid']) - 1) if t['kind'] == 'polish' else 1) for t in todo)
        log(f'{len(T)} tasks, {len(todo)} to run, at most {planned} simulations; in the journal {used(J)}; limit {SIM_LIMIT}; {a.workers} workers, {a.active} tasks at a time')
        if used(J) + planned > SIM_LIMIT:
            raise SystemExit('this would pass the limit on the simulations: nothing started')
        if not a.dry and todo:
            run_tasks(todo, a.workers, a.active)
            J = read_journal()
    for what in [w for w in a.report.split(',') if w]:
        dict(check=report_check, pilot=report_pilot, tasks=report, polishtest=report_polish_test, curves=report_curves, analysis=report_analysis)[what](J)
    if a.finish:
        finish(not a.no_figure)


if __name__ == '__main__':
    main()
