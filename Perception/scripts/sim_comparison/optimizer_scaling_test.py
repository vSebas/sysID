"""Optimizer scaling test (2026-12-10): why does EKI end lower than CEM on the friction fits?

Hypothesis under test: "EKI does better than CEM because it uses the vector of per-frame errors to decide how to move each unknown (like least
squares without derivatives), while CEM only ranks whole candidates by total cost, which gives little information per simulation when there
are many unknowns."

Fit problem: the pipeline's (scripts/video_sysid.py): unknowns = 1 friction + 12 start values per throw, residual = per observed row 3 position
errors / 5 mm and the relative rotation vector / 0.05 rad, cost = 0.5 * sum of squares, bounds and start point of video_sysid.layout (friction
0.4, observed first pose, local-fit velocities), a start more than 15 mm inside the table = the rejected vector (all 1e6). Simulator: SIMPLE only.
Optimizers: SysID/scripts/optimizers.py optimize, unchanged, with the options the pipeline builds: the recipes of the fit config (methods:
eki adaptive, cem elite_fraction 0.25, both strict_budget, friction spread over its whole range) and scripts/friction.py's per-fit block
(ensemble / population size and budget from the number of unknowns, initial_std = prior_std 0.08 for BOTH methods: the 0.12 of the cem recipe is
overridden there, video_sysid.optimizer_options), merged by video_sysid.optimizer_options. least_squares: no recipe exists, so its defaults
(scipy trf, jac '3-point', diff_step None = scipy's own step) with strict_budget and the same cap on the evaluations.

Data sets (19 throws each, same order):
  R  the real white-paper throws, left camera (results/friction/configs/first_pass_eki.yaml, observations/hand_throws_corr_left.npz)
  S  simulated flat slides at friction 0.35 from the 19 start states of the stored real fit made flat (sim_only_study.real_starts / observe:
     30 Hz until the box rests + 0.3 s), noise 1.0 mm / 1.3 deg per axis (sim_only_study.add_noise 'empirical', seed 0, one draw), start guess
     by the pipeline's recipe (sim_only_study.with_guess)
Sizes: 1, 5 and 19 throws (13, 61, 229 unknowns); the 5 = sim_only_study.REPS5 (slowest .. fastest of its fit_set), the 1 = the middle one of
those; the same throws for both methods and both data sets.
Runs: 1 = EKI and CEM at every size with the pipeline's budget (2304 / 2560 / 9472 evaluations), optimizer seeds 0-2; 2 = CEM on 19 throws
with 10 times the budget, seed 0 (the same search as run 1 seed 0, continued); 3 = least_squares at every size, capped at the same budget;
4 (added on request) = where the search for the friction starts, data set R, 19 throws, seed 0, the pipeline's budget: the pipeline spreads
the first friction values over the whole bounds (global_indices [0]: EKI uniform, CEM normal around the middle with half the range as
standard deviation, clipped; only the start point has 0.4), so the new fits are EKI and CEM with the first friction values around one value
(0.4; EKI also 0.15 and 0.8; spread initial_std like the start values) and a CEM whose first population has uniform friction values;
5 (added on request) = was CEM mis-sized: the standard CEM fit on R, 19 throws, seed 0, with population 288 and 464 instead of the rule's 928
(same budget, so 33 and 20 generations instead of 10).
An evaluation = one candidate (every throw of the fit simulated once), whoever asks for it: ensemble members and means, CEM samples, and
every probe of the finite-difference Jacobian.

How it is computed: one shared set of worker processes simulates single throws (the residual of one throw = sim_only_study.make_residual on a
one-throw problem; a candidate's residual = its throws' parts in order, the rejected vector if any part is rejected: the same numbers as the
joint residual, checked by --check); one process per fit runs optimizers.optimize and records the trace. least_squares only: a throw's part
is reused when its 13 numbers are unchanged (a probe of one start value changes one throw), which saves computing, not evaluations.
Trace per fit: 'improvements' = [evaluation number, best cost so far, friction of that best candidate] at every improvement; 'generations' =
per ensemble / population batch the spread of its candidates (standard deviation as a fraction of the bound width; principal standard
deviations), the costs, and for CEM the same for the elites the next distribution is made of; 'means' (EKI) = [evaluation number, cost,
friction] of the ensemble mean after every update.

Runs inside the SIMPLE container on Jedi, main/ at /workspace, SysID/scripts at /mnt, a scratch folder at /sebtmp (journal: one JSON line per
finished fit, a rerun skips them), without OPENBLAS_CORETYPE (see sim_only_study.py):
  D=/data/franka/sebasmp; E=/opt/conda/envs/simple; UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp nice -n 19 $D/venv/bin/udocker --quiet run --nobanner \
    --volume=$D/main:/workspace --volume=$D/Physics-Grounded_WMs/SysID/scripts:/mnt --volume=$D/tmp:/sebtmp --workdir=/workspace/Perception \
    --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1 \
    --env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 \
    --env=PATH=$E/bin:/opt/conda/bin:/usr/bin:/bin simple python scripts/sim_comparison/optimizer_scaling_test.py --check
  ... optimizer_scaling_test.py --run [--prio 0,1,2,3,4,5,6,7] [--workers 28] [--active 12] [--journal name.jsonl]
  ... optimizer_scaling_test.py --finish        # tables and traces -> optimizer_scaling_test.json, figure -> optimizer_scaling_test.png
As run on 2026-12-10: --run --prio 0, then --run --prio 1,2,3,4,5,6 (28 workers), next to it --run --prio 7 --workers 16 --active 5, and at
the end --run --prio 8 --workers 26 --active 2, the last two with their own journal files. The scratch folder (journals, logs) was removed
after --finish: the traces of every fit are in the JSON. Fits recorded before run 4 was added carry no 'initial_friction', 'extra_rollouts'
and 'above_1e_5' (the code that wrote them had not got these yet)."""
import os, sys
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse, json, pickle, queue, time, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import sim_only_study as S

M, VS = S.M, S.VS
OUT = Path('results/tests/sim_comparison')
TMP = Path(os.environ.get('OST_TMP', '/sebtmp'))
JOURNAL, DATA, PARTIAL = TMP / 'optimizer_scaling_test_journal.jsonl', TMP / 'optimizer_scaling_test_data.pkl', TMP / 'optimizer_scaling_test_partial'
MU_TRUE, LEVEL, NOISE_SEED = 0.35, 'empirical', 0
PRIOR_STD = float(S.BASE['optimizer']['eki']['initial_std'])   # scripts/friction.py fit_config writes friction.model.prior_std here, for EKI and for CEM
SIZES = (1, 5, 19)
REJ = object()        # a rejected throw in the per-throw results of a fit process
RESUBMIT_S = 900      # a fit that got no result for this long sends its open throws again (a worker died with one of them)
D = {}                # the data sets, set before the workers are forked


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def get_optimize():
    sys.path.insert(0, S.SYSID) if S.SYSID not in sys.path else None
    from optimizers import optimize
    return optimize


def in_child(fn, *args):
    """fn(*args) in a forked process: the simulator is never loaded in the process that forks the workers."""
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    a, b = ctx.Pipe(duplex=False)

    def go():
        try:
            b.send((True, fn(*args)))
        except Exception:
            b.send((False, traceback.format_exc()))
        b.close()
    p = ctx.Process(target=go)
    p.start()
    b.close()
    ok, value = a.recv()
    p.join()
    if not ok:
        raise RuntimeError(value)
    return value


# --------------------------------------------------------------------------------------------------------------------- data sets and settings
def make_data():
    cfg = VS.load_config(str(M.FRICTION / 'configs' / 'first_pass_eki.yaml'))
    real = VS.load_throws(cfg)
    cfg = {k: v for k, v in cfg.items() if not k.startswith('_')}
    starts = S.real_starts()
    names = [s['name'] for s in starts]
    assert [t['name'][-8:] for t in real] == names, 'the stored fit and the config list the throws in a different order'
    cfg_s = S.cfg_for('box', MU_TRUE)
    sim = []
    for i, s in enumerate(starts):
        th = S.observe('simple', cfg_s, MU_TRUE, s['flat'], s['speed'] / (MU_TRUE * S.G) + 0.6)
        sim.append(S.with_guess(S.add_noise(th, LEVEL, NOISE_SEED, i), s['name']))
    fs = S.fit_set()
    five = sorted(names.index(fs[i]['name']) for i in S.REPS5)
    one = [names.index(fs[S.REPS5[2]]['name'])]
    return dict(R=dict(cfg=cfg, throws=real), S=dict(cfg=cfg_s, throws=sim), names=names, speeds=[float(s['speed']) for s in starts],
                subsets={1: one, 5: five, 19: list(range(len(names)))})


def get_data(fresh=False):
    if DATA.exists() and not fresh:
        return pickle.load(open(DATA, 'rb'))
    d = in_child(make_data)
    tmp = DATA.with_suffix('.tmp')
    pickle.dump(d, open(tmp, 'wb'))
    os.replace(tmp, DATA)
    return d


def rule(dim):
    """scripts/friction.py plan: EKI ensemble, CEM population and the evaluation budget from the number of unknowns."""
    ens = int(32 * np.ceil(max(dim + 1, 64) * 1.25 / 32))
    pop = int(32 * np.ceil(4 * (dim + 1) / 32))
    return ens, pop, int(256 * np.ceil(max(24 * ens, 10 * pop) / 256))


def options(cfg, method, dim, seed, mult=1, budget=None, start=None, population=None):
    """The optimizer options as the pipeline builds them: scripts/friction.py fit_config's block over the recipe of the fit config.
    start = a number (run 4): the friction is no 'global' unknown (global_indices []), so its first values lie around the start point with the
    same spread as the start values (initial_std of the bound width) instead of all over the bounds.
    population (run 5, CEM): another population size than the rule's; the budget stays the rule's."""
    ens, pop, base = rule(dim)
    o = dict(optimizer=method, max_evaluations=int(budget or mult * base), seed=int(seed))
    if method in ('eki', 'cem'):
        o[method] = {('ensemble_size' if method == 'eki' else 'population_size'): ens if method == 'eki' else int(population or pop), 'initial_std': PRIOR_STD}
        if isinstance(start, (int, float)):
            o[method]['global_indices'] = []
    opts = VS.optimizer_options(dict(methods=cfg['methods'], optimizer=o))
    opts.setdefault('strict_budget', True)   # least_squares has no recipe: the same hard cap on the evaluations
    return opts


def build_tasks():
    """Every fit of the runs, in the order of what is cut last: prio 0 = the 1- and 5-throw fits, 1 / 2 = run 1 on 19 throws, seeds 0-1
    (S, then R), 3 = least squares on 19 throws, 4 / 5 = run 2 (S, then R), 6 = the third seed on 19 throws, 7 = run 4 (the friction start)."""
    T = []

    def add(prio, ds, size, method, seed=0, mult=1, start=None):
        t = dict(prio=prio, ds=ds, size=size, method=method, seed=seed, mult=mult, key=f'{ds}|{size}|{method}|x{mult}|s{seed}')
        if start is not None:       # run 4: the fits of runs 1-3 carry no 'start' and run exactly as before
            t.update(start=start, key=t['key'] + f'|start_{start}')
        T.append(t)
    for ds in ('S', 'R'):
        for size in (1, 5):
            for seed in (0, 1, 2):
                for m in ('eki', 'cem'):
                    add(0, ds, size, m, seed)
            add(0, ds, size, 'least_squares')
    for prio, ds in ((1, 'S'), (2, 'R')):
        for seed in (0, 1):
            for m in ('eki', 'cem'):
                add(prio, ds, 19, m, seed)
    for ds in ('S', 'R'):
        add(3, ds, 19, 'least_squares')
    add(4, 'S', 19, 'cem', 0, 10)
    add(5, 'R', 19, 'cem', 0, 10)
    for ds in ('S', 'R'):
        for m in ('eki', 'cem'):
            add(6, ds, 19, m, 2)
    # run 4 (added during the run on request): where the friction search starts, data set R, 19 throws, seed 0, the pipeline's budget. The
    # standard start already spreads the friction over the whole bounds (EKI: uniform; CEM: normal around the middle with half the range as
    # standard deviation, clipped), so the new fits are the starts around one value (0.4 = the start point of the fit config, 0.8, 0.15; spread
    # 8 % of the bound width as for the start values) and a CEM whose first population has exactly uniform friction values.
    for m, start in (('eki', 0.4), ('cem', 0.4), ('eki', 0.8), ('cem', 'uniform'), ('eki', 0.15)):
        add(7, 'R', 19, m, 0, 1, start)
    # run 5 (added on request): was CEM simply mis-sized? Data set R, 19 throws, seed 0, the pipeline's budget, start and elite fraction, with
    # smaller populations = more generations: 288 (72 elites, 33 generations) and 464 (116 elites, 20 generations) instead of 928 (232, 10).
    for population in (288, 464):
        T.append(dict(prio=8, ds='R', size=19, method='cem', seed=0, mult=1, population=population, key=f'R|19|cem|x1|s0|population_{population}'))
    return sorted(T, key=lambda t: t['prio'])


def variant(task):
    """A fit of run 4 or run 5: not one of the fits of runs 1-3 with the standard start and sizes."""
    return 'start' in task or 'population' in task


# --------------------------------------------------------------------------------------------------------------------- workers: one throw at a time
_PART = {}


def part(ds, k):
    """The residual of throw k of data set ds alone: sim_only_study.make_residual on the one-throw problem (theta = friction + its 12 start values)."""
    f = _PART.get((ds, k))
    if f is None:
        th = D[ds]['throws'][k]
        f = _PART[(ds, k)] = S.make_residual('simple', D[ds]['cfg'], [th], [VS.initial_guess(th)])
    return f


def worker(fast_q, task_q, result_qs):
    """Serves the short queue first (least squares and the small fits: one or a few throws per request), then the long one."""
    for q in result_qs:
        q.cancel_join_thread()
    parent = os.getppid()
    while True:
        try:
            item = fast_q.get_nowait()
        except queue.Empty:
            try:
                item = task_q.get(timeout=0.003)
            except queue.Empty:
                if os.getppid() != parent:      # the process that started the workers is gone
                    return
                continue
        if item is None:
            return
        did, tag, ds, k, x = item
        t0 = time.perf_counter()
        try:
            r = part(ds, k)(x)
            if r[0] == VS.REJECTED and np.all(r == VS.REJECTED):
                r = None
        except Exception:
            r = 'ERROR in a worker: ' + traceback.format_exc()
        result_qs[did].put((tag, r, time.perf_counter() - t0))


def group_stds(U):
    """Standard deviations of a set of candidates as fractions of the bound width: friction, and the median over the throws' position /
    rotation / velocity / spin start values; state_median = the median over every start value, max = the largest of all."""
    s = U.std(axis=0)
    st = s[1:].reshape(-1, 12)
    return dict(friction=float(s[0]), position=float(np.median(st[:, 0:3])), rotation=float(np.median(st[:, 3:6])), velocity=float(np.median(st[:, 6:9])),
                spin=float(np.median(st[:, 9:12])), state_median=float(np.median(s[1:])), max=float(s.max()))


def spectrum(U):
    """Principal standard deviations of a set of candidates (fractions of the bound width): the singular values of the centred set / sqrt(n),
    over the min(n - 1, unknowns) directions a set of n candidates can span."""
    if len(U) < 3:
        return None
    s = np.linalg.svd(U - U.mean(axis=0), compute_uv=False) / np.sqrt(len(U))
    k = min(len(U) - 1, U.shape[1])
    s = s[:k]
    return dict(directions=int(k), largest=float(s[0]), smallest=float(s[-1]), median=float(np.median(s)), geometric_mean=float(np.exp(np.mean(np.log(np.maximum(s, 1e-300))))),
                above_1e_5=int((s > 1e-5).sum()))      # directions the set really spreads in (CEM keeps 1e-6 in the others); recorded from run 5 on


class Evaluator:
    """The residual of one fit, its throws simulated by the shared workers, and the trace of the search."""

    def __init__(self, task, fast_q, task_q, result_q):
        d = D[task['ds']]
        self.task, self.result_q = task, result_q
        self.cfg, self.idx = d['cfg'], list(D['subsets'][task['size']])
        self.throws = [d['throws'][k] for k in self.idx]
        self.initial, (self.lower, self.upper), self.guesses = VS.layout(self.cfg, self.throws)
        self.width = self.upper - self.lower
        self.total = sum(6 * len(th['times']) for th in self.throws)
        self.tol, self.dims = VS.start_tolerance(self.cfg), self.cfg['box']['dimensions_m']
        self.method = task['method']
        self.q = fast_q if (self.method == 'least_squares' or task['size'] < 19) else task_q
        self.cache = {} if self.method == 'least_squares' else None
        start = task.get('start')
        if isinstance(start, (int, float)):      # run 4: the start point of the friction (the centre of its first values); the start values of the throws as always
            self.initial[0] = float(start)
        self.opts = options(self.cfg, self.method, len(self.initial), task['seed'], task.get('mult', 1), task.get('budget'), start, task.get('population'))
        self.elite = max(2, int(np.ceil(self.opts['cem']['population_size'] * self.opts['cem']['elite_fraction']))) if self.method == 'cem' else None
        self.diag = self.method == 'cem' and variant(task)      # CEM fits of runs 4 and 5: also simulate the mean of the elites of every generation (see record)
        self.extra_rollouts = 0
        self.n = self.nbatch = self.rejected = self.rollouts = self.hits = self.resubmitted = 0
        self.sim_seconds = 0.0
        self.best, self.best_x, self.best_r = np.inf, None, None
        self.improvements, self.generations, self.means = [], [], []
        self.costs = [] if self.method == 'least_squares' else None     # least squares: the cost of every evaluation in order (base points, trial steps and Jacobian probes)
        self.after_generation = False
        self.t0 = self.dumped = time.time()

    def residual(self, theta):
        return self.batch([theta])[0]

    def batch(self, candidates):
        cands = [np.asarray(c, dtype=float) for c in candidates]
        out = self.compute(cands)
        self.record(cands, out)
        return out

    def compute(self, cands, extra=False):
        """The residual vectors of the candidates. extra: a simulation for the trace only (not an evaluation of the search, counted apart)."""
        self.nbatch += 1
        parts = [[None] * len(self.idx) for _ in cands]
        bad = [False] * len(cands)
        pending = {}
        for i, x in enumerate(cands):
            _, states = VS.unpack(x, self.guesses)
            if any(VS.lowest_vertex_z(st['position'], st['quaternion'], self.dims) < -self.tol for st in states):
                bad[i] = True      # a start more than the tolerance inside the table: the rejected vector, no rollout (the pipeline's rule)
                continue
            for j, k in enumerate(self.idx):
                sub = np.r_[x[0], x[1 + 12 * j:13 + 12 * j]]
                if self.cache is not None:
                    hit = self.cache.get((j, sub.tobytes()))
                    if hit is not None:
                        parts[i][j] = hit
                        self.hits += 1
                        continue
                tag = (self.nbatch, i, j)
                pending[tag] = sub
                self.q.put((self.task['did'], tag, self.task['ds'], k, sub))
        self.collect(pending, parts, extra)
        out = []
        for i in range(len(cands)):
            if bad[i] or any(p is REJ for p in parts[i]):
                out.append(np.full(self.total, VS.REJECTED))
            else:
                out.append(np.concatenate(parts[i]))
        return out

    def collect(self, pending, parts, extra=False):
        waited = time.time()
        while pending:
            try:
                tag, r, sec = self.result_q.get(timeout=20)
            except queue.Empty:
                if time.time() - waited > RESUBMIT_S:
                    log(f"{self.task['key']}: no result for {RESUBMIT_S} s, {len(pending)} throws sent again")
                    for t, sub in pending.items():
                        self.q.put((self.task['did'], t, self.task['ds'], self.idx[t[2]], sub))
                    self.resubmitted += len(pending)
                    waited = time.time()
                continue
            waited = time.time()
            if tag not in pending:
                continue
            if isinstance(r, str):
                raise RuntimeError(r)
            sub = pending.pop(tag)
            if extra:
                self.extra_rollouts += 1
            else:
                self.rollouts += 1
                self.sim_seconds += sec
            val = REJ if r is None else r
            parts[tag[1]][tag[2]] = val
            if self.cache is not None:
                self.cache[(tag[2], sub.tobytes())] = val

    def record(self, cands, out):
        before = (self.best, self.best_x)
        costs, ok = [], []
        for x, r in zip(cands, out):
            self.n += 1
            rej = bool(r[0] == VS.REJECTED and np.all(r == VS.REJECTED))
            c = 0.5 * float(r @ r)
            costs.append(c)
            ok.append(not rej)
            self.rejected += rej
            if self.costs is not None:
                self.costs.append(float(f'{c:.7g}'))
            if c < self.best:
                self.best, self.best_x, self.best_r = c, x.copy(), r
                self.improvements.append([self.n, c, float(x[0])])
        if len(cands) > 1:
            X, c, ok = np.array(cands), np.array(costs), np.array(ok)
            U = (X - self.lower) / self.width
            g = dict(n=self.n, size=len(cands), rejected=int((~ok).sum()), best=self.best, best_friction=float(self.best_x[0]), cost_min=float(c.min()),
                     cost_median=float(np.median(c[ok])) if ok.any() else None, cost_q25=float(np.quantile(c[ok], 0.25)) if ok.any() else None,
                     friction_mean=float(X[:, 0].mean()), friction_std=float(X[:, 0].std()), std=group_stds(U), spectrum=spectrum(U), seconds=round(time.time() - self.t0, 1))
            if self.method == 'cem' and before[1] is not None:      # the elites optimizers.py makes the next distribution of: the best so far + this batch, the lowest costs
                C, cc = np.vstack([before[1][None], X]), np.r_[before[0], c]
                E = C[np.argsort(cc, kind='stable')[:self.elite]]
                Eu = (E - self.lower) / self.width
                g['elite'] = dict(count=len(E), cost_max=float(np.sort(cc)[len(E) - 1]), friction_mean=float(E[:, 0].mean()), friction_std=float(E[:, 0].std()), std=group_stds(Eu), spectrum=spectrum(Eu))
                if self.diag:      # the centre of the next population: optimizers.py's CEM never simulates it; simulated here for the trace only, unseen by the search
                    rm = self.compute([E.mean(axis=0)], extra=True)[0]
                    g['elite']['mean_cost'] = 0.5 * float(rm @ rm)
            self.generations.append(g)
            self.after_generation = True
            log(f"{self.task['key']}: batch {len(self.generations)} n {self.n} best {self.best:.3f} friction {self.best_x[0]:.4f} batch mean {g['friction_mean']:.4f} sd {g['friction_std']:.4f} "
                f"state sd {g['std']['state_median']:.4f} rejected {g['rejected']} {g['seconds']:.0f} s")
        else:
            if self.method == 'eki' and self.after_generation:
                self.means.append([self.n, costs[0], float(cands[0][0])])
            self.after_generation = False
            if self.method == 'least_squares' and self.n % 500 == 0:
                log(f"{self.task['key']}: n {self.n} best {self.best:.3f} friction {self.best_x[0]:.4f} rollouts {self.rollouts} {time.time() - self.t0:.0f} s")
        if time.time() - self.dumped > 600:
            self.dump()

    def state(self):
        return dict(evaluations=self.n, rejected=self.rejected, best_seen=dict(cost=self.best, friction=None if self.best_x is None else float(self.best_x[0])),
                    improvements=self.improvements, generations=self.generations, means=self.means, rollouts=self.rollouts, cache_hits=self.hits,
                    sim_seconds=round(self.sim_seconds, 1), resubmitted=self.resubmitted, parameters=len(self.initial), rows=self.total // 6,
                    options={k: v for k, v in self.opts.items()}, initial_friction=float(self.initial[0]), extra_rollouts=self.extra_rollouts)

    def dump(self):
        """The trace so far, for a fit that does not finish."""
        self.dumped = time.time()
        PARTIAL.mkdir(exist_ok=True)
        p = PARTIAL / (self.task['key'].replace('|', '_') + '.json')
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(S.plain(dict(key=self.task['key'], task=self.task, partial=True, seconds=round(time.time() - self.t0, 1), result=self.state()))))
        os.replace(tmp, p)

    def finish(self, result):
        x = np.asarray(result.x, dtype=float)
        rp, rr = S.rms_of(self.cfg, self.best_r)
        out = dict(friction=float(x[0]), cost=float(result.cost), nfev=int(result.nfev), success=bool(result.success), message=str(result.message)[:200],
                   rms_position_mm=rp, rms_rotation_deg=rr, x=x.tolist(), ensemble_trace=getattr(result, 'ensemble_trace', None),
                   population_size=getattr(result, 'population_size', None), **self.state())
        if self.method == 'least_squares':
            out['scipy'] = {k: (None if getattr(result, k, None) is None else float(getattr(result, k))) for k in ('status', 'njev', 'optimality')}
            out['cost_history'] = self.costs
        if 'truth' in self.throws[0]:
            _, states = VS.unpack(x, self.guesses)
            out['start_speed_error_m_s'] = [float(np.linalg.norm(s['linear_velocity'][:2]) - np.linalg.norm(th['truth']['linear_velocity'][:2])) for s, th in zip(states, self.throws)]
        return out


class UniformFirstFriction:
    """Run 4, 'cem' with start 'uniform' only: the random generator optimizers.py's CEM draws its populations from, with the friction column
    of the FIRST population replaced by uniform draws over the bounds (the standard first population has the friction normal around the
    middle of the bounds with half the range as standard deviation, clipped to the bounds). Everything after that is optimizers.py's CEM."""

    def __init__(self, rng):
        self._rng, self._first = rng, True

    def multivariate_normal(self, mean, cov, size=None, **kw):
        x = self._rng.multivariate_normal(mean, cov, size=size, **kw)
        if self._first:
            self._first = False
            x[:, 0] = self._rng.uniform(0, 1, len(x))
        return x

    def __getattr__(self, name):
        return getattr(self._rng, name)


def driver(task, conn, fast_q, task_q, result_q):
    t0 = time.time()
    try:
        ev = Evaluator(task, fast_q, task_q, result_q)
        optimize = get_optimize()
        if task['method'] == 'least_squares':
            result = optimize(ev.residual, ev.initial, (ev.lower, ev.upper), ev.opts)
        elif task.get('start') == 'uniform':      # this process runs this one fit: the generator is wrapped for its optimize call only
            make = np.random.default_rng
            np.random.default_rng = lambda *a, **k: UniformFirstFriction(make(*a, **k))
            try:
                result = optimize(ev.residual, ev.initial, (ev.lower, ev.upper), ev.opts, evaluate_batch=ev.batch)
            finally:
                np.random.default_rng = make
        else:
            result = optimize(ev.residual, ev.initial, (ev.lower, ev.upper), ev.opts, evaluate_batch=ev.batch)
        res = ev.finish(result)
    except Exception:
        res = dict(error=traceback.format_exc())
    conn.send(dict(key=task['key'], task=task, seconds=round(time.time() - t0, 1), result=S.plain(res)))
    conn.close()


def run_tasks(tasks, workers, active, journal=None):
    """One process per fit, `active` at a time in the given order, and `workers` shared simulation processes. One JSON line per finished fit."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context('fork')
    get_optimize()
    fast_q, task_q = ctx.Queue(), ctx.Queue()
    for i, t in enumerate(tasks):
        t['did'] = i
    result_qs = [ctx.Queue() for _ in tasks]

    def start_worker():
        p = ctx.Process(target=worker, args=(fast_q, task_q, result_qs), daemon=True)
        p.start()
        return p
    W = [start_worker() for _ in range(workers)]
    running, todo, records, t0 = {}, list(tasks), [], time.time()
    f = open(journal, 'a') if journal else None
    try:
        while todo or running:
            while todo and len(running) < active:
                t = todo.pop(0)
                a, b = ctx.Pipe(duplex=False)
                p = ctx.Process(target=driver, args=(t, b, fast_q, task_q, result_qs[t['did']]))
                p.start()
                b.close()
                running[a] = (p, t, time.time())
                log(f"start {t['key']} (pid {p.pid})")
            for a in wait(list(running), timeout=15):
                p, t, ts = running.pop(a)
                try:
                    r = a.recv()
                    p.join()
                except (EOFError, OSError):
                    p.join()
                    r = dict(key=t['key'], task=t, seconds=round(time.time() - ts, 1), result=dict(error=f'the process of this fit died (exit code {p.exitcode})'))
                a.close()
                records.append(r)
                if f:
                    f.write(json.dumps(r) + '\n')
                    f.flush()
                res = r['result']
                log(f"done {r['key']} {r['seconds']} s " + (f"ERROR {res['error'].strip().splitlines()[-1]}" if 'error' in res else
                    f"cost {res['cost']:.4f} friction {res['friction']:.5f} evaluations {res['nfev']} rollouts {res['rollouts']} ({res['sim_seconds']} s simulated) rejected {res['rejected']}"))
            for i, p in enumerate(W):
                if not p.is_alive():
                    log(f'worker {i} died (exit code {p.exitcode}): replaced')
                    W[i] = start_worker()
    finally:
        for p in W:
            p.terminate()
        if f:
            f.close()
    log(f'{len(records)} fits in {time.time() - t0:.0f} s')
    return records


def read_journal():
    """Every finished fit of every journal file of this test in the scratch folder (run 4 was started next to the running fits of runs 1-3
    and writes its own file)."""
    done = {}
    for path in sorted(TMP.glob('optimizer_scaling_test_journal*.jsonl')):
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if 'error' not in r['result'] or r['key'] not in done:
                    done[r['key']] = r
    return done


def run(prios, workers, active, only=None, journal=None):
    global D
    D = get_data()
    tasks = [t for t in build_tasks() if t['prio'] in prios and (not only or only in t['key'])]
    done = read_journal()
    todo = [t for t in tasks if t['key'] not in done or 'error' in done[t['key']]['result']]
    log(f'{len(tasks)} fits, {len(tasks) - len(todo)} in the journal, {len(todo)} to run: {workers} workers, {active} fits at a time')
    run_tasks(todo, workers, active, TMP / journal if journal else JOURNAL)


# --------------------------------------------------------------------------------------------------------------------- checks before the runs
def check_data():
    out = dict(subsets=D['subsets'], prior_std=PRIOR_STD, rule={str(1 + 12 * n): rule(1 + 12 * n) for n in SIZES})
    for ds in ('R', 'S'):
        d = D[ds]
        out[ds] = dict(rows=[len(th['times']) for th in d['throws']], duration_s=[round(float(th['times'][-1]), 3) for th in d['throws']])
    out['names'], out['speeds'] = D['names'], [round(v, 3) for v in D['speeds']]
    # the stored real fit, re-simulated here: its start states and friction must give its cost
    s = json.load(open(M.FRICTION / 'fits' / 'first_pass' / 'eki' / 'summary.json'))
    starts = [S.state(t['initial_state']['position_m'], t['initial_state']['quaternion_xyzw'], t['initial_state']['linear_velocity_m_s'], t['initial_state']['angular_velocity_rad_s']) for t in s['throws']]
    r = S.residual_at('simple', D['R']['cfg'], D['R']['throws'], starts, s['friction'])
    out['stored_real_fit'] = dict(friction=s['friction'], cost_stored=s['cost'], cost_here=0.5 * float(r @ r))
    for ds in ('R', 'S'):
        d = D[ds]
        initial, (lo, hi), guesses = VS.layout(d['cfg'], d['throws'])
        ref = VS.residual_factory(d['cfg'], d['throws'], guesses) if ds == 'R' else S.make_residual('simple', d['cfg'], d['throws'], guesses)
        rng, rows = np.random.default_rng(1), []
        for trial in range(4):
            x = initial if trial == 0 else np.clip(initial + (0.01 * trial) * rng.standard_normal(len(initial)) * (hi - lo), lo, hi)
            t0 = time.perf_counter()
            a = ref(x)
            t1 = time.perf_counter()
            ps = [part(ds, k)(np.r_[x[0], x[1 + 12 * k:13 + 12 * k]]) for k in range(len(d['throws']))]
            t2 = time.perf_counter()
            b = np.full(len(a), VS.REJECTED) if any(p[0] == VS.REJECTED and np.all(p == VS.REJECTED) for p in ps) else np.concatenate(ps)
            rows.append(dict(trial=trial, cost=0.5 * float(a @ a), same_as_joint=bool(np.array_equal(a, b)), max_abs_difference=float(np.max(np.abs(a - b))), seconds_joint=round(t1 - t0, 3), seconds_parts=round(t2 - t1, 3)))
        out[ds]['residual_check'] = rows
        if ds == 'S':
            truths = [th['truth'] for th in d['throws']]
            out[ds]['cost_at_truth'] = {str(n): S.cost_at_truth('simple', d['cfg'], [d['throws'][k] for k in D['subsets'][n]], [truths[k] for k in D['subsets'][n]], MU_TRUE) for n in SIZES}
    return out


def reference_fit(task):
    """The same fit in one process with the joint residual (no workers, no reuse of throws): must give the same candidate, cost and count."""
    d = D[task['ds']]
    throws = [d['throws'][k] for k in D['subsets'][task['size']]]
    initial, bounds, guesses = VS.layout(d['cfg'], throws)
    f = S.make_residual('simple', d['cfg'], throws, guesses) if task['ds'] == 'S' else VS.residual_factory(d['cfg'], throws, guesses)
    r = get_optimize()(f, initial, bounds, options(d['cfg'], task['method'], len(initial), task['seed'], task.get('mult', 1), task.get('budget')))
    return dict(x=np.asarray(r.x).tolist(), cost=float(r.cost), nfev=int(r.nfev))


def check(workers):
    """Data sets, the residual built from single throws against the joint residual, timing, and short fits through the workers against the same
    fits in one process."""
    global D
    import multiprocessing as mp
    D = get_data(fresh=True)
    c = in_child(check_data)
    print(json.dumps(S.plain(c), indent=1), flush=True)
    tests = [dict(ds='S', size=1, method='eki', seed=0, budget=300), dict(ds='S', size=1, method='cem', seed=0, budget=300), dict(ds='S', size=1, method='least_squares', seed=0, budget=300),
             dict(ds='R', size=5, method='eki', seed=1, budget=300), dict(ds='R', size=5, method='cem', seed=1, budget=600), dict(ds='S', size=5, method='least_squares', seed=0, budget=400),
             dict(ds='R', size=5, method='least_squares', seed=0, budget=300), dict(ds='S', size=19, method='cem', seed=0, budget=200), dict(ds='R', size=19, method='eki', seed=0, budget=300)]
    for t in tests:
        t['key'] = f"check|{t['ds']}|{t['size']}|{t['method']}"
    ctx = mp.get_context('fork')
    get_optimize()
    refs = []
    for t in tests:
        a, b = ctx.Pipe(duplex=False)

        def go(t=t, b=b):
            try:
                b.send(reference_fit(t))
            except Exception:
                b.send(dict(error=traceback.format_exc()))
            b.close()
        p = ctx.Process(target=go)
        p.start()
        b.close()
        refs.append((a, p))
    recs = {r['key']: r for r in run_tasks([dict(t) for t in tests], workers, len(tests))}
    for t, (a, p) in zip(tests, refs):
        ref = a.recv()
        p.join()
        res = recs[t['key']]['result']
        if 'error' in res or 'error' in ref:
            log(t['key'], 'ERROR', res.get('error'), ref.get('error'))
            continue
        same = bool(np.array_equal(np.array(ref['x']), np.array(res['x'])) and ref['cost'] == res['cost'] and ref['nfev'] == res['nfev'])
        log(f"{t['key']}: {'SAME as the one-process fit' if same else 'DIFFERENT from the one-process fit'}: cost {res['cost']:.6f} / {ref['cost']:.6f}, friction {res['friction']:.6f} / {ref['x'][0]:.6f}, "
            f"evaluations {res['nfev']} / {ref['nfev']}, rollouts {res['rollouts']}, cache hits {res['cache_hits']}, {recs[t['key']]['seconds']} s, {res['sim_seconds']} s simulated")


# --------------------------------------------------------------------------------------------------------------------- tables and the figure
def label(t):
    return 'cem_x10' if t['method'] == 'cem' and t.get('mult', 1) != 1 else t['method']


def reached(imp, level):
    """The first evaluation at which the best cost so far is at or below level (None: never)."""
    for n, c, _ in imp:
        if c <= level:
            return int(n)
    return None


def at(imp, n):
    """Best cost so far and its friction after n evaluations."""
    last = None
    for row in imp:
        if row[0] > n:
            break
        last = row
    return None if last is None else dict(cost=last[1], friction=last[2])


def stat(v, nd=5):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return dict(median=round(float(np.median(v)), nd), min=round(float(np.min(v)), nd), max=round(float(np.max(v)), nd), values=[round(float(x), nd) for x in v])


def finish(draw=True):
    global D
    D = get_data()
    recs = read_journal()
    good = {k: r for k, r in recs.items() if 'error' not in r['result']}
    partial = {}
    if PARTIAL.exists():
        for p in sorted(PARTIAL.glob('*.json')):
            r = json.loads(p.read_text())
            if r['key'] not in good:
                partial[r['key']] = r
    check_ = in_child(check_data)
    J = dict(what='Optimizer scaling test: EKI, CEM and least squares on the friction fit with 13, 61 and 229 unknowns (SIMPLE); see optimizer_scaling_test.py',
             generated=time.strftime('%Y-%m-%dT%H:%M:%S'), true_friction_S=MU_TRUE, noise_S=dict(S.LEVELS[LEVEL], seed=NOISE_SEED), prior_std=PRIOR_STD,
             settings={str(1 + 12 * n): dict(throws=n, unknowns=1 + 12 * n, eki_ensemble=rule(1 + 12 * n)[0], cem_population=rule(1 + 12 * n)[1], cem_elites=int(np.ceil(rule(1 + 12 * n)[1] * 0.25)), budget=rule(1 + 12 * n)[2],
                                             throws_used=[D['names'][k] for k in D['subsets'][n]]) for n in SIZES},
             notes=["What a fit reports as its answer (optimizers.optimize): for EKI and for CEM the evaluated candidate with the lowest cost of the whole search (EKI: among every ensemble member and "
                    "every ensemble mean it simulated; CEM: among its samples and the start point, it never simulates the mean of its distribution), not the last ensemble mean; for least_squares "
                    "scipy's final point.",
                    "initial_std is 0.08 for EKI and for CEM, as in the pipeline: scripts/friction.py writes friction.model.prior_std into the optimizer block of the fit for both methods, which overrides "
                    "the 0.12 of the cem recipe.",
                    "The pipeline spreads the first friction values over the whole bounds (global_indices [0]): EKI uniform, CEM normal around the middle with half the range as standard deviation, "
                    "clipped; only the start point has friction 0.4.",
                    "An evaluation = one candidate (every throw of the fit simulated once). In the CEM fits of run 4 the cost of the mean of the elites was simulated for the trace only: not counted, "
                    "not seen by the search.",
                    "Spreads (std, spectrum) are fractions of the bound width of each unknown (friction 0.95; start values 0.04 m, 0.4 rad, 2 m/s, 24 rad/s)."],
             data=check_, cases={}, errors={k: r['result']['error'].strip().splitlines()[-1] for k, r in recs.items() if 'error' in r['result']},
             unfinished={k: dict(evaluations=r['result']['evaluations'], best_seen=r['result']['best_seen'], seconds=r['seconds']) for k, r in partial.items()})
    for ds in ('S', 'R'):
        for n in SIZES:
            every = [r for r in good.values() if r['task']['ds'] == ds and r['task']['size'] == n]
            if not every:
                continue
            best = min(r['result']['cost'] for r in every)      # the lowest final cost of any fit of the case (run 4's included)
            fits = [r for r in every if not variant(r['task'])]      # runs 1-3: the standard start and sizes
            case = dict(unknowns=1 + 12 * n, rows=every[0]['result']['rows'], best_final_cost=best, best_final_cost_by=min(every, key=lambda r: r['result']['cost'])['key'], methods={})
            if ds == 'S':
                case['cost_at_truth'] = check_['S']['cost_at_truth'][str(n)]
            for lab in ('eki', 'cem', 'cem_x10', 'least_squares'):
                fs = sorted([r for r in fits if label(r['task']) == lab], key=lambda r: r['task']['seed'])
                if not fs:
                    continue
                R_ = [r['result'] for r in fs]
                m = dict(seeds=[r['task']['seed'] for r in fs], budget=R_[0]['options']['max_evaluations'], evaluations=[x['nfev'] for x in R_], cost=stat([x['cost'] for x in R_], 4),
                         cost_over_best=stat([x['cost'] / best for x in R_], 4), friction=stat([x['friction'] for x in R_]),
                         evaluations_to_within_10pct_of_best=dict(values=[reached(x['improvements'], 1.1 * best) for x in R_]),
                         rms_position_mm=stat([x['rms_position_mm'] for x in R_], 3), rms_rotation_deg=stat([x['rms_rotation_deg'] for x in R_], 3),
                         rejected=[x['rejected'] for x in R_], seconds=[r['seconds'] for r in fs], sim_seconds=[x['sim_seconds'] for x in R_], message=[x['message'] for x in R_])
                v = [q for q in m['evaluations_to_within_10pct_of_best']['values'] if q is not None]
                m['evaluations_to_within_10pct_of_best'].update(reached=len(v), median_of_reached=float(np.median(v)) if v else None)
                if ds == 'S':
                    m['friction_error'] = stat([x['friction'] - MU_TRUE for x in R_])
                    m['start_speed_error_rms_m_s'] = stat([float(np.sqrt(np.mean(np.square(x['start_speed_error_m_s'])))) for x in R_])
                if lab == 'eki':
                    m['ensemble_mean_friction_last'] = stat([x['means'][-1][2] for x in R_ if x['means']])
                    m['ensemble_mean_cost_last'] = stat([x['means'][-1][1] for x in R_ if x['means']], 4)
                    m['updates'] = [len(x['ensemble_trace'] or []) for x in R_]
                    m['state_spread_first_last'] = [[x['generations'][0]['std']['state_median'], x['generations'][-1]['std']['state_median']] for x in R_]
                if lab in ('cem', 'cem_x10'):
                    m['generations'] = [len(x['generations']) for x in R_]
                    m['state_spread_first_last'] = [[x['generations'][0]['std']['state_median'], x['generations'][-1]['std']['state_median']] for x in R_]
                if lab == 'least_squares':
                    m['scipy'] = [x.get('scipy') for x in R_]
                    m['rollouts'] = [x['rollouts'] for x in R_]
                case['methods'][lab] = m
            # run 2: where does CEM with 10 times the budget stand against EKI?
            if 'cem_x10' in case['methods'] and 'eki' in case['methods']:
                x10 = [r['result'] for r in fits if label(r['task']) == 'cem_x10'][0]
                e = case['methods']['eki']
                b1 = case['methods']['eki']['budget']
                case['run2'] = dict(eki_cost_median=e['cost']['median'], eki_cost_max=e['cost']['max'], eki_friction_median=e['friction']['median'],
                                    cem_x10_at_1x_budget=at(x10['improvements'], b1), cem_x10_final=dict(cost=x10['cost'], friction=x10['friction'], evaluations=x10['nfev']),
                                    evaluations_to_eki_median_cost=reached(x10['improvements'], e['cost']['median']), evaluations_to_eki_worst_cost=reached(x10['improvements'], e['cost']['max']),
                                    evaluations_to_within_10pct_of_eki_median=reached(x10['improvements'], 1.1 * e['cost']['median']),
                                    by_budget_multiple={str(k): at(x10['improvements'], k * b1) for k in range(1, 11)},
                                    spread_by_generation=[dict(n=g['n'], best=g['best'], cost_median=g['cost_median'], friction_sd=g['friction_std'], state_sd=g['std']['state_median'], largest_sd=g['std']['max'],
                                                               principal_sd_geometric_mean=g['spectrum']['geometric_mean'], principal_sd_smallest=g['spectrum']['smallest'], rejected=g['rejected']) for g in x10['generations']])
            J['cases'][f'{ds}|{n}'] = case
    # run 4: the friction start, data set R, 19 throws
    r4 = sorted([r for r in good.values() if 'start' in r['task']], key=lambda r: (r['task']['method'], str(r['task']['start'])))
    if r4 and 'R|19' in J['cases']:
        asked = {'R|19|eki|x1|s0|start_0.4': '1: EKI around 0.4', 'R|19|eki|x1|s0': '2: EKI uniform over 0.05-1.0 (the start of the pipeline)', 'R|19|eki|x1|s0|start_0.15': '3: EKI around 0.15',
                 'R|19|eki|x1|s0|start_0.8': '4: EKI around 0.8', 'R|19|cem|x1|s0|start_0.4': '5: CEM around 0.4', 'R|19|cem|x1|s0|start_uniform': '6: CEM uniform over 0.05-1.0',
                 'R|19|cem|x1|s0': 'extra: CEM as the pipeline starts it'}
        best = min(good[k]['result']['cost'] for k in list(asked)[:6] if k in good)      # the lowest final cost of the six fits that were asked for

        def row(r, name):
            x = r['result']
            g0 = x['generations'][0]
            out = dict(key=r['key'], asked_for_as=asked.get(r['key']), start=name, method=r['task']['method'], seed=r['task']['seed'], start_point_friction=x.get('initial_friction', 0.4),
                       first_batch_friction=dict(mean=round(g0['friction_mean'], 4), sd=round(g0['friction_std'], 4)), cost=x['cost'], cost_over_best=x['cost'] / best,
                       friction=x['friction'], evaluations=x['nfev'], evaluations_to_within_10pct_of_best=reached(x['improvements'], 1.1 * best),
                       evaluations_until_best_friction_within_0p01_of_final=settled(x['improvements'], x['friction'], 0.01), rejected=x['rejected'])
            if x['means']:
                out.update(ensemble_mean_friction_last=x['means'][-1][2], evaluations_until_mean_friction_within_0p01_of_last=settled(x['means'], x['means'][-1][2], 0.01))
            if x['generations'][-1].get('elite', {}).get('mean_cost') is not None:
                out['elite_mean'] = [dict(generation=i + 1, n=g['n'], cost_of_the_mean_of_the_elites=g['elite']['mean_cost'], friction_of_the_mean=g['elite']['friction_mean'], lowest_cost_of_the_generation=g['cost_min'],
                                          median_cost_of_the_generation=g['cost_median'], best_so_far=g['best']) for i, g in enumerate(x['generations'])]
            return out
        std_name = dict(eki='standard (run 1): uniform over the bounds', cem='standard (run 1): normal around the middle of the bounds, sd = half the range, clipped to the bounds')
        rows = [row(r, std_name[r['task']['method']]) for r in sorted(good.values(), key=lambda r: (r['task']['method'], r['task']['seed']))
                if r['task']['ds'] == 'R' and r['task']['size'] == 19 and not variant(r['task']) and label(r['task']) in ('eki', 'cem')]
        rows += [row(r, 'uniform over the bounds (first population only)' if r['task']['start'] == 'uniform' else f"around {r['task']['start']}, sd {PRIOR_STD} of the bound width") for r in r4]
        J['run4'] = dict(what='the starting region of the friction: data set R, 19 throws, 229 unknowns, the budget of the pipeline; the start values of the throws as always. '
                              'reference_cost = the lowest final cost of the six fits asked for (asked_for_as 1-6); the other rows are the other seeds of the standard start',
                         reference_cost=best, rows=rows)
    # CEM on 19 throws: what the budget allows, the spread per generation and whether the cost still falls at the end
    J['cem_19_throws'] = {}
    for k, r in sorted(good.items()):
        if r['task']['method'] != 'cem' or r['task']['size'] != 19:
            continue
        x = r['result']
        pop, G = x['options']['cem']['population_size'], x['generations']
        full = [g for g in G if g['size'] == pop - 1]
        fall = lambda key, a, b: None if len(full) <= max(-a, -b) or not full[a][key] or not full[b][key] else round(100 * (full[b][key] / full[a][key] - 1), 2)
        J['cem_19_throws'][k] = dict(population=pop, elites=int(np.ceil(pop * x['options']['cem']['elite_fraction'])), budget=x['options']['max_evaluations'], full_generations=len(full), generations=len(G),
                                     message=x['message'], evaluations=x['nfev'],
                                     best_cost_change_over_the_last_full_generation_pct=fall('best', -2, -1), median_cost_change_over_the_last_full_generation_pct=fall('cost_median', -2, -1),
                                     best_cost_change_over_the_last_3_full_generations_pct=fall('best', -4, -1), median_cost_change_over_the_last_3_full_generations_pct=fall('cost_median', -4, -1),
                                     by_generation=[dict(generation=i + 1, n=g['n'], size=g['size'], best_so_far=round(g['best'], 3), lowest=round(g['cost_min'], 3), median=None if g['cost_median'] is None else round(g['cost_median'], 3),
                                                         friction_mean=round(g['friction_mean'], 4), friction_sd=round(g['friction_std'], 5), state_sd_median=round(g['std']['state_median'], 5), largest_sd=round(g['std']['max'], 5),
                                                         principal_sd_geometric_mean=None if not g['spectrum'] else float(f"{g['spectrum']['geometric_mean']:.4g}"), rejected=g['rejected'],
                                                         **({'directions_spread_in': g['spectrum']['above_1e_5']} if g['spectrum'] and 'above_1e_5' in g['spectrum'] else {}),
                                                         **({'cost_of_the_mean_of_the_elites': round(g['elite']['mean_cost'], 3)} if g.get('elite', {}).get('mean_cost') is not None else {})) for i, g in enumerate(G)])
    # run 5: the population of CEM (data set R, 19 throws, seed 0, the budget, start and elite fraction of the pipeline)
    r5 = sorted([r for r in good.values() if 'population' in r['task']], key=lambda r: r['task']['population'])
    if r5:
        eki_best = min(r['result']['cost'] for r in good.values() if r['task']['ds'] == 'R' and r['task']['size'] == 19 and r['task']['method'] == 'eki' and not variant(r['task']))
        pct = lambda a, b: None if not a or not b else round(100 * (b / a - 1), 2)

        def row5(r):
            x = r['result']
            G, pop = x['generations'], x['options']['cem']['population_size']
            full = [g for g in G if g['size'] == pop - 1]
            centre = [g['elite']['mean_cost'] for g in G if g.get('elite', {}).get('mean_cost') is not None]
            k = max(1, len(full) // 5)      # the last fifth of the full generations
            return dict(key=r['key'], population=pop, elites=int(np.ceil(pop * x['options']['cem']['elite_fraction'])), generations=len(G), full_generations=len(full), evaluations=x['nfev'], message=x['message'],
                        friction=x['friction'], cost_of_the_best_sample=x['cost'], cost_over_best_eki=x['cost'] / eki_best,
                        cost_of_the_centre_last=centre[-1] if centre else None, cost_of_the_centre_lowest=min(centre) if centre else None, centre_over_best_eki=(centre[-1] / eki_best) if centre else None,
                        friction_of_the_last_population=dict(mean=G[-1]['friction_mean'], sd=G[-1]['friction_std']),
                        state_sd_first=G[0]['std']['state_median'], state_sd_last=G[-1]['std']['state_median'], largest_sd_last=G[-1]['std']['max'],
                        directions_spread_in_by_generation=[(g['spectrum'] or {}).get('above_1e_5') for g in G][:6],
                        generations_compared=k,
                        best_sample_change_over_the_last_fifth_of_the_generations_pct=pct(full[-1 - k]['best'], full[-1]['best']) if len(full) > k else None,
                        median_cost_change_over_the_last_fifth_of_the_generations_pct=pct(full[-1 - k]['cost_median'], full[-1]['cost_median']) if len(full) > k else None,
                        centre_change_over_the_last_fifth_of_the_generations_pct=pct(centre[-1 - k], centre[-1]) if len(centre) > k else None,
                        last_improvement_of_the_best_sample_at_evaluation=x['improvements'][-1][0])
        ref = [r for k, r in sorted(good.items()) if r['task']['ds'] == 'R' and r['task']['size'] == 19 and r['task']['method'] == 'cem' and r['task'].get('mult', 1) == 1 and r['task']['seed'] == 0 and 'population' not in r['task']]
        J['run5'] = dict(what='the population of CEM: data set R, 19 throws, 229 unknowns, seed 0, the budget, start and elite fraction of the pipeline; population 928 (the rule: 232 elites = unknowns + 3) '
                              'against 464 and 288. This CEM draws every population from a FULL covariance matrix of the elites (plus 1e-12 on the diagonal): with fewer elites than unknowns + 1 the '
                              'matrix has no spread in 229 - (elites - 1) directions, and every later population stays in the span of the first elites. The rows with population 928: the standard fit of '
                              'run 1 (its centre was not simulated) and the two CEM fits of run 4 (other first friction values). Traces per generation: cem_19_throws',
                         best_eki_cost=eki_best, rows=[row5(r) for r in r5 + ref])
    # how rough is the residual at the scale of the steps of the finite-difference Jacobian (one throw, at three points)?
    points = {}
    for ds in ('S', 'R'):
        k = D['subsets'][1][0]
        points[ds] = dict(start=VS.layout(D[ds]['cfg'], [D[ds]['throws'][k]])[0].tolist())
        for name, key in (('least_squares_end', f'{ds}|1|least_squares|x1|s0'), ('eki_end', f'{ds}|1|eki|x1|s0')):
            if key in good:
                points[ds][name] = good[key]['result']['x']
    J['finite_difference_probe'] = in_child(fd_probe, points)
    J['fits'] = {k: dict(task=r['task'], seconds=r['seconds'], **r['result']) for k, r in sorted(good.items())}
    J['unfinished_traces'] = {k: dict(task=r['task'], seconds=r['seconds'], **r['result']) for k, r in sorted(partial.items())}
    (OUT / 'optimizer_scaling_test.json').write_text(json.dumps(S.plain(J)))
    table(J)
    if draw:
        figure(J, OUT / 'optimizer_scaling_test.png')


def settled(rows, final, tol):
    """The evaluation number from which the friction (third column of [n, cost, friction] rows) stays within tol of `final` (None: never)."""
    n = None
    for row in rows:
        if abs(row[2] - final) > tol:
            n = None
        elif n is None:
            n = int(row[0])
    return n


def fd_probe(points):
    """A measurement, not a fit: how smooth is the residual at the scale of the finite-difference steps of least_squares? The single throw of
    each data set, at the start point of the fits, where least squares stopped and where EKI (seed 0) ended. Per unknown the 3-point derivative
    of the residual vector, (r(x + h) - r(x - h)) / 2h, with scipy's default step (h = eps^(1/3) * max(1, |x|) = 6.06e-6 or more: what
    least_squares used) and with h = 1e-5 .. 1e-2 of the bound width. Per step, over the 13 unknowns: 'column_difference' = |J_h - J_ref| / |J_ref|
    with ref = the 1e-3 step (0 = the same derivative), 'second_over_first' = |r(x+h) - 2 r(x) + r(x-h)| / |r(x+h) - r(x-h)| (near 0 where
    the residual is locally a straight line, of order 1 where it jumps or is noise at that scale)."""
    out = {}
    eps3 = float(np.finfo(float).eps ** (1 / 3))
    for ds, P in points.items():
        k = D['subsets'][1][0]
        _, (lo, hi), _ = VS.layout(D[ds]['cfg'], [D[ds]['throws'][k]])
        f, width = part(ds, k), hi - lo
        for name, x in P.items():
            x = np.asarray(x, dtype=float)
            r0 = f(x)
            steps = {'scipy_default': eps3 * np.maximum(1.0, np.abs(x))}
            steps.update({f'{s:g}_of_width': s * width for s in (1e-5, 1e-4, 1e-3, 1e-2)})
            cols, second = {}, {}
            for sname, h in steps.items():
                cols[sname], second[sname] = [], []
                for i in range(len(x)):
                    e = np.zeros(len(x))
                    e[i] = h[i]
                    a, b = f(x + e), f(x - e)
                    cols[sname].append((a - b) / (2 * h[i]))
                    second[sname].append(float(np.linalg.norm(a - 2 * r0 + b) / max(float(np.linalg.norm(a - b)), 1e-300)))
            ref = cols['0.001_of_width']
            res = dict(cost=0.5 * float(r0 @ r0), friction=float(x[0]), steps={})
            for sname, h in steps.items():
                d = [float(np.linalg.norm(c - q) / max(float(np.linalg.norm(q)), 1e-300)) for c, q in zip(cols[sname], ref)]
                res['steps'][sname] = dict(step_friction=float(h[0]), step_position_m=float(h[1]), step_velocity_m_s=float(h[7]),
                                           column_difference=dict(friction=round(d[0], 4), median=round(float(np.median(d)), 4), max=round(float(np.max(d)), 4)),
                                           second_over_first=dict(friction=round(second[sname][0], 4), median=round(float(np.median(second[sname])), 4), max=round(float(np.max(second[sname])), 4)))
            out[f'{ds}/{name}'] = res
    return out


def table(J):
    for key, case in J['cases'].items():
        print(f"\n{key}: {case['unknowns']} unknowns, {case['rows']} rows, best final cost {case['best_final_cost']:.3f} ({case['best_final_cost_by']})" + (f", cost at the truth {case['cost_at_truth']}" if 'cost_at_truth' in case else ''))
        for lab, m in case['methods'].items():
            r = m['evaluations_to_within_10pct_of_best']
            print(f"  {lab:14s} seeds {m['seeds']} cost {m['cost']['median']:.3f} [{m['cost']['min']:.3f}, {m['cost']['max']:.3f}] x{m['cost_over_best']['median']:.3f} friction {m['friction']['median']:.4f} [{m['friction']['min']:.4f}, {m['friction']['max']:.4f}]"
                  + (f" error {m['friction_error']['median']:+.4f} [{m['friction_error']['min']:+.4f}, {m['friction_error']['max']:+.4f}]" if 'friction_error' in m else '')
                  + f" evaluations {m['evaluations']} within 10 % at {r['values']} rejected {m['rejected']} seconds {m['seconds']}")
            if lab == 'eki':
                print(f"  {'':14s} ensemble mean at the end: friction {m['ensemble_mean_friction_last']['values']} cost {m['ensemble_mean_cost_last']['values']} updates {m['updates']}")
            if lab == 'least_squares':
                print(f"  {'':14s} {m['message']} {m['scipy']} rollouts {m['rollouts']}")
        if 'run2' in case:
            print('  run 2:', {k: v for k, v in case['run2'].items() if k != 'spread_by_generation'})
    for row in J.get('run4', {}).get('rows', []):
        print('run 4:', {k: v for k, v in row.items() if k != 'elite_mean'})
        for g in row.get('elite_mean', []):
            print('        ', g)
    for row in J.get('run5', {}).get('rows', []):
        print('run 5:', row)
    for k, c in J['cem_19_throws'].items():
        print(f"\nCEM {k}:", {a: b for a, b in c.items() if a != 'by_generation'})
        for g in c['by_generation'][:14] + (c['by_generation'][14::8] if len(c['by_generation']) > 14 else []):
            print('   ', g)
    for k, p in J['finite_difference_probe'].items():
        print(f"\nfinite differences at {k}: cost {p['cost']:.3f} friction {p['friction']:.4f}")
        for s, v in p['steps'].items():
            print(f"   {s:16s} step in friction {v['step_friction']:.3g}: column difference from the 1e-3 step {v['column_difference']}, second / first difference {v['second_over_first']}")


def figure(J, path):
    """One figure. Rows 1-3, one column per case (data set x size): the best cost so far over the lowest final cost of the case, the friction
    of the best candidate so far, and the spread of the search, against the number of evaluations. Row 4: run 4 (where the search for the
    friction starts) on the real throws with 229 unknowns. Colour = method (blue EKI, orange CEM, aqua least squares; the end of every line
    carries the marker of its method: circle, square, diamond); in row 4 the line style = the starting region. Prints a check of the drawn
    figure (texts outside the figure or on top of each other, series ink per panel): it is made where it cannot be looked at."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    COL = dict(eki='#257de0', cem='#f47230', least_squares='#00b894')
    MARK = dict(eki='o', cem='s', least_squares='D')
    LW = 1.5
    REF = dict(color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)
    rc = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.75, 'axes.labelcolor': INK2, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
          'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.color': GRID,
          'grid.linewidth': 0.75, 'grid.linestyle': '-', 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
          'savefig.facecolor': 'white', 'legend.frameon': False, 'legend.fontsize': 8.5, 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round'}
    F = J['fits']
    cases = [(ds, n) for ds in ('S', 'R') for n in SIZES if f'{ds}|{n}' in J['cases']]
    plain_fits = lambda ds, n: sorted((x for x in F.values() if x['task']['ds'] == ds and x['task']['size'] == n and not variant(x['task'])),
                                      key=lambda x: (dict(least_squares=0, cem=1, eki=2)[x['task']['method']], -x['task'].get('mult', 1), x['task']['seed']))
    full = FuncFormatter(lambda v, _: f'{v:,.0f}')
    short = FuncFormatter(lambda v, _: f'{v:g}')

    def best_so_far(x, col, scale=1.0):
        imp = x['improvements']
        return [r[0] for r in imp] + [x['evaluations']], [r[col] / scale for r in imp] + [imp[-1][col] / scale]

    def dot(ax, x, y, m):
        ax.plot([x], [y], ls='none', marker=MARK[m], ms=6.8, mfc=COL[m], mec='white', mew=1.3, zorder=6)

    def logx(ax, lo, hi, ticks):
        ax.set_xscale('log')
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(full)
        ax.xaxis.set_minor_locator(NullLocator())

    def logy(ax, lo, hi, ticks):
        ax.set_yscale('log')
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(short)
        ax.yaxis.set_minor_locator(NullLocator())

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(19, 14.2), dpi=130, layout='constrained')
        gs = fig.add_gridspec(6, 6, height_ratios=[0.16, 1, 1, 1, 0.26, 1.12])
        fig.suptitle('Optimizer scaling test on the friction fit (SIMPLE): EKI, CEM and least squares with 13, 61 and 229 unknowns', x=0.006, ha='left', fontsize=12.5, fontweight='bold')
        top = max(x['improvements'][0][1] / J['cases'][f'{ds}|{n}']['best_final_cost'] for ds, n in cases for x in plain_fits(ds, n))
        spreads = [g['std']['state_median'] for ds, n in cases for x in plain_fits(ds, n) for g in x['generations'] if g['std']['state_median'] > 0]
        low = 10.0 ** np.floor(np.log10(min(spreads))) if spreads else 1e-4
        axs = [[None] * len(cases) for _ in range(3)]
        for c, (ds, n) in enumerate(cases):
            case = J['cases'][f'{ds}|{n}']
            best, dim = case['best_final_cost'], case['unknowns']
            budget = J['settings'][str(dim)]['budget']
            for r in range(3):
                ax = axs[r][c] = fig.add_subplot(gs[r + 1, c], sharex=axs[0][c], sharey=axs[r][0])
                ax.axvline(budget, **REF)
                if r == 0:
                    ax.axhline(1.1, **REF)
                if r == 1 and ds == 'S':
                    ax.axhline(MU_TRUE, **REF)
                for x in plain_fits(ds, n):
                    m = x['task']['method']
                    if r < 2:
                        nn, vv = best_so_far(x, r + 1, best if r == 0 else 1.0)
                        ax.plot(nn, vv, drawstyle='steps-post', color=COL[m], lw=LW, zorder=3)
                        dot(ax, nn[-1], vv[-1], m)
                    elif m != 'least_squares':
                        G = [g for g in x['generations'] if g['std']['state_median'] > 0]
                        if G:
                            ax.plot([g['n'] for g in G], [g['std']['state_median'] for g in G], color=COL[m], lw=LW, zorder=3)
                            dot(ax, G[-1]['n'], G[-1]['std']['state_median'], m)
                ax.tick_params(labelbottom=(r == 2), labelleft=(c == 0), length=3)
            if n == 19:
                logx(axs[0][c], 100, 130000, [100, 1000, 10000, 100000])
            else:
                logx(axs[0][c], 20, 3200, [30, 100, 300, 1000, 3000])
            axs[0][c].set_title(('Simulated throws, friction 0.35' if ds == 'S' else 'Real throws') + f"\n{dim} unknowns: {n} throw{'s' if n > 1 else ''}", loc='left')
            axs[2][c].set_xlabel('evaluations')
        logy(axs[0][0], 0.9, 1.3 * top, [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if t <= 1.3 * top])
        axs[1][0].set_ylim(0.30, 0.45)
        axs[1][0].yaxis.set_major_locator(FixedLocator([0.30, 0.35, 0.40, 0.45]))
        axs[1][0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
        logy(axs[2][0], low, 0.2, [10.0 ** k for k in range(int(np.log10(low)), 0)])
        axs[0][0].set_ylabel('best cost so far /\nlowest final cost of the case')
        axs[1][0].set_ylabel('friction of the\nbest candidate so far')
        axs[2][0].set_ylabel('spread of the start values\n(median sd / bound width)')
        # the legend of rows 1-3
        axl = fig.add_subplot(gs[0, :])
        axl.axis('off')
        H = [Line2D([], [], color=COL[m], lw=LW, marker=MARK[m], ms=6.8, mfc=COL[m], mec='white', mew=1.3) for m in ('eki', 'cem', 'least_squares')] + [Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 3)))]
        axl.legend(H, ['EKI, 3 seeds', 'CEM, 3 seeds (229 unknowns: seed 0 continued to 10 × the budget)', 'least squares',
                       'dashed: pipeline budget (vertical), 1.1 × lowest final cost (row 1), true friction (row 2)'],
                   loc='center left', ncol=4, borderaxespad=0, handlelength=2.6, columnspacing=2.4)
        # run 4: the starting region of the friction
        STY = {'uniform': '-', '0.4': (0, (5, 2)), '0.15': (0, (1, 1.6)), '0.8': (0, (6, 2, 1, 2)), 'standard': (0, (9, 2, 1, 2, 1, 2))}
        R4 = [(m, s, k) for m, s, k in (('cem', 'standard', 'R|19|cem|x1|s0'), ('cem', '0.4', 'R|19|cem|x1|s0|start_0.4'), ('cem', 'uniform', 'R|19|cem|x1|s0|start_uniform'),
                                         ('eki', 'uniform', 'R|19|eki|x1|s0'), ('eki', '0.4', 'R|19|eki|x1|s0|start_0.4'), ('eki', '0.15', 'R|19|eki|x1|s0|start_0.15'),
                                         ('eki', '0.8', 'R|19|eki|x1|s0|start_0.8')) if k in F]
        axd = []
        if R4 and 'R|19' in J['cases']:
            best = J['cases']['R|19']['best_final_cost']
            axd = [fig.add_subplot(gs[5, 0:2]), fig.add_subplot(gs[5, 2:4]), fig.add_subplot(gs[5, 4:6])]
            for m, s, k in R4:
                x = F[k]
                nn, vv = best_so_far(x, 1, best)
                axd[0].plot(nn, vv, drawstyle='steps-post', color=COL[m], lw=LW, ls=STY[s], zorder=3)
                dot(axd[0], nn[-1], vv[-1], m)
                G = x['generations']
                gn, gf = [g['n'] for g in G], [g['friction_mean'] for g in G]
                for ax in axd[1:] if m == 'eki' else axd[1:2]:
                    ax.plot(gn, gf, color=COL[m], lw=LW, ls=STY[s], zorder=3)
                    dot(ax, gn[0], gf[0], m)
                    dot(ax, gn[-1], gf[-1], m)
            for seed in (1, 2):
                x = F.get(f'R|19|eki|x1|s{seed}')
                if x:
                    axd[2].plot([g['n'] for g in x['generations']], [g['friction_mean'] for g in x['generations']], color=COL['eki'], lw=0.8, zorder=2.5)
            logx(axd[0], 250, 11500, [300, 1000, 3000, 10000])
            logx(axd[1], 250, 11500, [300, 1000, 3000, 10000])
            logx(axd[2], 450, 11500, [1000, 3000, 10000])
            logy(axd[0], 0.9, 40, [1, 3, 10, 30])
            axd[1].set_ylim(0.1, 0.85)
            axd[1].yaxis.set_major_locator(FixedLocator([0.2, 0.4, 0.6, 0.8]))
            axd[2].set_ylim(0.335, 0.375)
            axd[2].yaxis.set_major_locator(FixedLocator([0.34, 0.35, 0.36, 0.37]))
            axd[0].set_title('Best cost so far / lowest final cost', loc='left')
            axd[1].set_title('Mean friction of each ensemble (EKI) or population (CEM)', loc='left')
            axd[2].set_title('The same, EKI only, enlarged (thin: the other two seeds of the uniform start)', loc='left')
            for ax in axd:
                ax.set_xlabel('evaluations')
                ax.tick_params(length=3)
            axl2 = fig.add_subplot(gs[4, :])
            axl2.axis('off')
            H2 = [Line2D([], [], color=INK2, lw=LW, ls=STY[s]) for s in ('uniform', '0.4', '0.15', '0.8', 'standard')]
            leg = axl2.legend(H2, ['uniform over 0.05–1.0 (for EKI the start of the pipeline)', 'around 0.4', 'around 0.15', 'around 0.8', 'CEM as the pipeline starts it (normal around 0.525, clipped)'],
                              loc='lower left', ncol=5, borderaxespad=0, handlelength=4.6, columnspacing=2.4, alignment='left',
                              title='Bottom row: where the search for the friction starts (real throws, 229 unknowns, seed 0). Colours as above; line style = the first friction values:')
            leg.get_title().set_fontsize(9)
        # the check of the drawn figure
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        W, Hpx = fig.canvas.get_width_height()
        texts = [t for t in fig.texts]
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                texts += list(leg.get_texts()) + [leg.get_title()]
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
        report = []
        for name, ax in [(f'row {r + 1} col {c + 1}', axs[r][c]) for r in range(3) for c in range(len(cases))] + [(f'row 4 panel {i + 1}', ax) for i, ax in enumerate(axd)]:
            bb = ax.get_window_extent(rend)
            crop = img[max(0, Hpx - int(bb.y1)):Hpx - int(bb.y0), int(bb.x0):int(bb.x1)]
            ink = float(((crop.max(axis=2) - crop.min(axis=2)) > 60).mean())
            inside = total = 0
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            for line in ax.lines:
                xd, yd = (np.asarray(v, dtype=float) for v in line.get_data())
                if len(xd) < 3:
                    continue
                total += len(xd)
                inside += int(((xd >= x0) & (xd <= x1) & (yd >= y0) & (yd <= y1)).sum())
            report.append(dict(panel=name, width_px=int(bb.width), height_px=int(bb.height), series_lines=sum(len(line.get_xdata()) >= 3 for line in ax.lines), points_in_view=round(inside / max(total, 1), 3), series_ink=round(ink, 4)))
        print(f"\nfigure check: {W} x {Hpx} px, {len(boxes)} texts, outside the figure: {outside}, on top of each other: {over}")
        for row in report:
            print('  ', row)
        print('   panels without series ink:', [row['panel'] for row in report if row['series_ink'] <= 0])
        fig.savefig(path, dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--finish', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--prio', default='0,1,2,3,4,5,6,7,8')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--journal', default='', help='file name in the scratch folder for the finished fits of this call (default: the main journal)')
    ap.add_argument('--only', default='')
    ap.add_argument('--workers', type=int, default=28)
    ap.add_argument('--active', type=int, default=12)
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args()
    if a.list:
        for t in build_tasks():
            n = 1 + 12 * t['size']
            print(t['prio'], t['key'], n, 'unknowns', dict(zip(('ensemble', 'population', 'budget'), rule(n))), 'x', t['mult'])
    if a.check:
        check(a.workers)
    if a.smoke:      # the run-4 fits with 320 evaluations each, not journalled: do the other friction starts run?
        global D
        D = get_data()
        for r in run_tasks([dict(t, budget=320, key='smoke|' + t['key']) for t in build_tasks() if t['prio'] == 7], a.workers, 5):
            x = r['result']
            print(r['key'], x.get('error') or dict(cost=x['cost'], friction=x['friction'], nfev=x['nfev'], start_point=x['initial_friction'], first_batch=(x['generations'][0]['friction_mean'], x['generations'][0]['friction_std']),
                                                   options=x['options'], elite_mean_cost=x['generations'][0].get('elite', {}).get('mean_cost'), extra_rollouts=x['extra_rollouts']), flush=True)
    if a.run:
        run([int(p) for p in a.prio.split(',')], a.workers, a.active, a.only or None, a.journal or None)
    if a.finish:
        finish(not a.no_figure)


if __name__ == '__main__':
    main()
