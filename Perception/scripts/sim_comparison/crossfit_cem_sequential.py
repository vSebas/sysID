"""Cross-fits of the flat slides with the pipeline's CEM, one slide at a time (2026-12-10). No noise, no fit with Isaac Sim, no figure.

crossfit_cem.py fitted the 15 flat slides of the joint fits together (181 unknowns): the CEM of the pipeline did not converge there within
its budget, not even in a simulator's own poses. With one throw (13 unknowns) it did converge in optimizer_scaling_test.py. So here every
slide of slide_joint15 is fitted on its own, and the 15 frictions of a case are combined afterwards.

A case = a true friction (0.2, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0) and a pair X->Y (poses from X, fitted with Y): simple->simple and
mujoco->mujoco (the true answer has cost 0: the error there is the search's own), simple->mujoco and mujoco->simple, isaac->simple and
isaac->mujoco (the Isaac poses stored in crossfit_isaac.json; Isaac Sim is not started). Per case 15 fits, 48 cases, 720 fits.

One fit (crossfit_cem.cem_fit on a one-slide problem = optimizer_scaling_test.reference_fit with the simulator as an argument, the settings
optimizer_scaling_test.py used for its one-throw fits; the values are read back into the output):
  unknowns    13 = the friction + the 12 start values of the slide (position offset, rotation vector, linear and angular velocity)
  bounds      friction 0.05 to 1.0 (0.05 to 1.5 at a true friction of 1.0, the study's cfg_for); position +-0.02 m, rotation +-0.2 rad, linear
              velocity +-1.0 m/s, angular velocity +-12 rad/s around the start guess (first observed pose, local-fit velocities)
  optimizer   SysID/scripts/optimizers.optimize 'cem' with optimizer_scaling_test.options: population 64 (32 * ceil(4 * (unknowns + 1) / 32)),
              elite fraction 0.25 = 16 elites, budget 2304 evaluations (the rule's, the same as EKI's for 13 unknowns), kept strictly, seed 0
              for every fit. The start point (friction 0.4, the start guess) is evaluated first. First population: normal around the start
              guess with a standard deviation of 0.08 of the width of each value's bounds, the friction normal around the middle of its bounds
              with half the range as standard deviation, clipped. Every generation = the best so far + 63 new samples; the next distribution
              is the mean and the full covariance of the 16 best (no smoothing). Stops by itself when the largest standard deviation of the
              elites is at most 0.001 of the bound width.
  result      the evaluated candidate with the lowest cost
Combined per case, in the study's slide order (sim_only_study.fit_set: by start speed): the running mean of the fitted frictions (its last
value is the mean of the 15), median, standard deviation, smallest and largest; the slides whose fit ended at a cost above 10 times the
median cost of the case are counted as failed fits and the same numbers are given without them.

Groups (--run): T = one fit per fitting simulator, for the time; 1 = the self pairs; 2 = simple->mujoco and mujoco->simple; 3 = the Isaac
pairs; auto = T, then 1,2,3 if the estimate for everything is at most 60 minutes, else 1,2; S = a test of the script. One task = one case (its
15 fits one after the other in one forked process, crossfit_cem.run_pool); the output is written whenever a group is complete, and without
--run from whatever the journal holds.

Run on Jedi inside the SIMPLE container, as crossfit_cem.py (see its top for the command), WITHOUT OPENBLAS_CORETYPE ('auto' kernels, as that
run):  ... simple python scripts/sim_comparison/crossfit_cem_sequential.py --run auto [--workers 8]
Writes results/tests/sim_comparison/crossfit_cem_sequential.json. The journal of finished cases is
/sebtmp/crossfit_cem_sequential_journal_auto.jsonl (a rerun skips what it holds); CROSSFIT_CEM_SEQ_PROGRESS names a file that gets one line per
finished fit. Times in the output are those of the container's clock (UTC).
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import crossfit_cem as CC   # noqa: E402  cem_fit (the pipeline's CEM as optimizer_scaling_test.py ran it), against_truth, run_pool, load_poses, scan_reference
OST, CI, CF, SO, M, VS = CC.OST, CC.CI, CC.CF, CC.SO, CC.M, CC.VS

OUT = Path('results/tests/sim_comparison')
RESULT = OUT / 'crossfit_cem_sequential.json'
NAME, MUS, ROWS = CC.NAME, CC.MUS, CC.ROWS
SELF, CROSS, ISAAC = ['simple->simple', 'mujoco->mujoco'], ['simple->mujoco', 'mujoco->simple'], ['isaac->simple', 'isaac->mujoco']
PAIRS = SELF + CROSS + ISAAC
GROUPS = {'1': [(X, X, mu) for mu in MUS for X in ('simple', 'mujoco')],
          '2': [(X, Y, mu) for mu in MUS for X, Y in (('simple', 'mujoco'), ('mujoco', 'simple'))],
          '3': [('isaac', Y, mu) for mu in MUS for Y in ('simple', 'mujoco')]}
STAGE = {'S': 'S', 'T': 'T', '1': 'G1', '2': 'G2', '3': 'G3'}
WHAT = {'G1': 'simple->simple and mujoco->mujoco (the true answer is exactly reachable)', 'G2': 'simple->mujoco and mujoco->simple', 'G3': 'isaac->simple and isaac->mujoco (stored Isaac poses)',
        'T': 'one fit per fitting simulator, for the time', 'S': 'a test of the script'}
WEIGHT = dict(simple=4.8, mujoco=4.13)   # relative time of a rollout (the joint CEM run): only the order of the cases in the queue uses it
FAILED_FACTOR = 10.0                     # a fit whose cost ends above this many times the median cost of its case counts as failed
LIMIT_MINUTES = 60.0                     # --run auto: the Isaac pairs are dropped when the estimate for everything exceeds this


def sig(v, n=6):
    return float(np.format_float_scientific(float(v), n - 1))


# --------------------------------------------------------------------------------------------------------------------- the fits of a case
def task_case(motion, X, Y, mu, slides=None):
    """The fits of one case: the poses of the 15 flat slides from X at the true friction mu (sim_only_study.slide_data, no noise; X = 'isaac':
    the stored poses), each slide fitted on its own with Y. slides: positions in the fit set, for the timing and the test only."""
    if motion != 'slide':
        raise ValueError('the flat slides only')
    cfg, throws = SO.slide_data(X, mu)
    progress, out, opts = os.environ.get('CROSSFIT_CEM_SEQ_PROGRESS', ''), [], None
    for i in (range(len(throws)) if slides is None else slides):
        th, t0 = throws[i], time.time()
        result, opts, bounds, guesses, stamps = CC.cem_fit(Y, cfg, [th], 0, None, '')
        x, c = np.asarray(result.x, float), np.asarray(result.history_cost, float)
        friction, states = VS.unpack(x, guesses)
        rp, rr = SO.rms_of(cfg, result.fun)
        k = CC.against_truth(states, [th])['per_slide']
        lo, hi = float(bounds[0][0]), float(bounds[1][0])
        rec = dict(slide=int(i), name=th['name'], rows=int(len(th['times'])), friction=round(friction, 5), cost=sig(result.cost), cost_at_truth=SO.cost_at_truth(Y, cfg, [th], [th['truth']], mu),
                   stopped_by_itself=bool(result.success), evaluations=int(result.nfev), budget=int(opts['max_evaluations']), rejected=int((c >= CC.REJECTED_COST).sum()), message=str(result.message)[:60],
                   cost_at_start=sig(c[0]), best_found_at_evaluation=int(np.argmin(c)) + 1, friction_at_a_bound=bool(friction <= lo + 1e-6 or friction >= hi - 1e-6), rms_position_mm=rp, rms_rotation_deg=rr,
                   correction=dict(position_mm=k['position_mm'][0], speed_m_s=k['speed_m_s'][0], yaw_rate_rad_s=k['yaw_rate_rad_s'][0], height_mm=k['height_mm'][0], tilt_deg=k['tilt_deg'][0]),
                   seconds=round(time.time() - t0, 2))
        out.append(rec)
        if progress:
            with open(progress, 'a') as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {X}->{Y} {mu} slide {i} {th['name']}: friction {rec['friction']:.5f} cost {rec['cost']:.5g} (truth {rec['cost_at_truth']}), {rec['evaluations']} evaluations"
                         f"{' stopped by itself' if rec['stopped_by_itself'] else ''}, {rec['seconds']} s\n")
    f = [r['friction'] for r in out]
    return dict(friction=round(float(np.mean(f)), 5), cost=sig(np.median([r['cost'] for r in out])), slides=out, options=opts, friction_bounds=[lo, hi], fit_seconds=round(float(sum(r['seconds'] for r in out)), 1))


SO.TASKS['cem_case'] = task_case


def make(stage, a):
    return dict(stage=stage, kind='cem_case', args=a, key=stage + '|cem_case|' + json.dumps(a, sort_keys=True))


def tasks(group):
    if group == 'S':
        return [make('S', dict(motion='slide', X=X, Y=Y, mu=0.5, slides=[0, 7])) for X, Y in (('simple', 'mujoco'), ('mujoco', 'simple'), ('isaac', 'simple'))]
    if group == 'T':
        return [make('T', dict(motion='slide', X=X, Y=X, mu=0.35, slides=[7])) for X in ('simple', 'mujoco')]
    order = sorted(GROUPS[group], key=lambda t: -WEIGHT[t[1]] * ROWS[t[2]])
    return [make(STAGE[group], dict(motion='slide', X=X, Y=Y, mu=mu)) for X, Y, mu in order]


def estimate(recs, workers):
    """Wall minutes for the cases not yet in the journal, per group: from the finished cases (seconds per observed row of the 15 slides of a
    case, per fitting simulator), else from the timing fits (one slide at 0.35, scaled by the rows)."""
    good = [r for r in recs if r['kind'] == 'cem_case' and 'error' not in r['result']]
    per = {}
    for Y in ('simple', 'mujoco'):
        full = [r['seconds'] / ROWS[r['args']['mu']] for r in good if r['stage'] in ('G1', 'G2', 'G3') and r['args']['Y'] == Y]
        one = [15 * r['seconds'] / ROWS[r['args']['mu']] for r in good if r['stage'] == 'T' and r['args']['Y'] == Y]
        v, src = (full, 'finished cases of this run') if full else (one, 'the timing fit: one slide at 0.35 (the middle one of the fit set), times 15') if one else ([], 'no time yet')
        per[Y] = dict(seconds_per_row_of_a_case=round(float(np.median(v)), 3) if v else None, from_n=len(v), source=src)
    done = {(r['args']['X'], r['args']['Y'], r['args']['mu']) for r in good if r['stage'] in ('G1', 'G2', 'G3')}
    out = dict(per_fitting_simulator=per, processes=workers, left={})
    if any(per[Y]['seconds_per_row_of_a_case'] is None for Y in per):
        return out
    cpu = lambda todo: sum(per[Y]['seconds_per_row_of_a_case'] * ROWS[mu] for X, Y, mu in todo)
    for g in GROUPS:
        left = [t for t in GROUPS[g] if t not in done]
        out['left'][f'group {g}'] = dict(cases=len(left), cpu_minutes=round(cpu(left) / 60, 1), wall_minutes=round(cpu(left) / 60 / workers, 1))
    out['everything_left_wall_minutes'] = round(sum(v['cpu_minutes'] for v in out['left'].values()) / workers * 1.1, 1)
    out['all_48_cases_wall_minutes'] = round(cpu([t for g in GROUPS for t in GROUPS[g]]) / 60 / workers * 1.1, 1)
    out['note'] = 'cpu minutes over the processes, plus a tenth for the uneven end'
    return out


# --------------------------------------------------------------------------------------------------------------------- combining and output
def combine(slides, mu):
    """The 15 fitted frictions of a case combined: running mean in the slide order, mean, median, sd, range; the failed fits and the same
    numbers without them."""
    f, c = np.array([s['friction'] for s in slides], float), np.array([s['cost'] for s in slides], float)
    med = float(np.median(c))
    bad = c > FAILED_FACTOR * med

    def stats(v):
        if not len(v):
            return None
        mean, median, sd = float(v.mean()), float(np.median(v)), float(v.std(ddof=1)) if len(v) > 1 else None
        return dict(n=int(len(v)), mean=round(mean, 5), median=round(median, 5), sd=None if sd is None else round(sd, 5), min=round(float(v.min()), 5), max=round(float(v.max()), 5),
                    error_pct_of_the_mean=round(100 * (mean / mu - 1), 3), error_pct_of_the_median=round(100 * (median / mu - 1), 3), sd_pct_of_true=None if sd is None else round(100 * sd / mu, 3),
                    standard_error_of_the_mean_pct_of_true=None if sd is None else round(100 * sd / np.sqrt(len(v)) / mu, 3))
    ev = [s['evaluations'] for s in slides]
    return dict(running_mean=[round(float(x), 5) for x in np.cumsum(f) / np.arange(1, len(f) + 1)], frictions=[float(x) for x in f], all=stats(f),
                failed=dict(rule=f'cost at the fit above {FAILED_FACTOR:g} times the median cost of the case', median_cost=sig(med), count=int(bad.sum()), slides=[s['name'] for s, b in zip(slides, bad) if b],
                            frictions=[float(x) for x in f[bad]]),
                without_failed=stats(f[~bad]), stopped_by_itself=int(sum(s['stopped_by_itself'] for s in slides)), evaluations=dict(mean=round(float(np.mean(ev)), 1), min=int(min(ev)), max=int(max(ev))),
                cost=dict(median=sig(med), min=sig(c.min()), max=sig(c.max())), cost_at_truth=dict(median=sig(np.median([s['cost_at_truth'] for s in slides])), max=sig(max(s['cost_at_truth'] for s in slides))),
                friction_at_a_bound=int(sum(s['friction_at_a_bound'] for s in slides)), rejected=int(sum(s['rejected'] for s in slides)))


def scans():
    """The scans of the same poses from the true start states: the 15 slides together (the points of the slide figure) and one slide at a
    time (single_values of the stored scans), as error % of the true friction."""
    study, fine, isaac, ref = json.loads(CC.STORED.read_text())['B']['scan'][NAME], json.loads(CC.FINE.read_text())['fits'][NAME], json.loads(CC.ISAAC.read_text())['fits'], {}
    for mu in MUS:
        k = str(mu)
        by = dict(study[k]) if k in study else dict(fine[k])
        by.update(isaac.get(k, {}))
        ref[k] = {}
        for pair, e in by.items():
            sv = np.array(e.get('single_values') or [], float)
            ref[k][pair] = dict(joint_error_pct=round(100 * (e['friction'] / mu - 1), 3), single_mean_error_pct=round(100 * (float(sv.mean()) / mu - 1), 3) if len(sv) else None,
                                single_median_error_pct=round(100 * (float(np.median(sv)) / mu - 1), 3) if len(sv) else None, single_sd_pct_of_true=round(100 * float(sv.std(ddof=1)) / mu, 3) if len(sv) > 1 else None)
    return ref


def write(journal, out_path, load_log, workers, poses_info, stages=('G1', 'G2', 'G3')):
    recs = list(SO.read_journal([journal]).values())
    runs = sorted([r['result'] for r in recs if r['kind'] == 'run'], key=lambda x: x['started_epoch'])
    mine = [r for r in recs if r['kind'] == 'cem_case' and r['stage'] in stages]
    bad = [dict(stage=r['stage'], args=r['args'], error=r['result']['error'].strip().splitlines()[-1]) for r in recs if r['kind'] == 'cem_case' and 'error' in r['result']]
    good = [r for r in mine if 'error' not in r['result']]
    if not good:   # the journal is a temporary file, removed after the run of 2026-12-10: without it the stored output must not be replaced by an empty one
        raise SystemExit(f'the journal {journal} holds no finished case: nothing written, {out_path} is left as it is (a new --run is needed to remake it)')
    if any(r.get('blas') != 'auto' for r in good):
        raise SystemExit(f'the journal {journal} holds fits made with other numeric kernels than the joint CEM run (auto)')
    cases = {}
    for r in good:
        a, res = r['args'], r['result']
        cases.setdefault(str(a['mu']), {})[f"{a['X']}->{a['Y']}"] = dict(true=a['mu'], pair=f"{a['X']}->{a['Y']}", friction_bounds=res['friction_bounds'], seconds=r['seconds'], kernels=r.get('blas'),
                                                                         **combine(res['slides'], a['mu']), slides=res['slides'])
    cases = {k: cases[k] for k in sorted(cases, key=float)}
    ref = scans()
    done = {(r['args']['X'], r['args']['Y'], r['args']['mu']) for r in good}
    CC.load_of_the_runs(runs, load_log)
    cfg = SO.cfg_for('box')
    st, opts = cfg['initial_state'], (good[0]['result']['options'] if good else OST.options(cfg, 'cem', 13, 0))
    pop, frac = opts['cem']['population_size'], opts['cem']['elite_fraction']
    S = SO.fit_set()
    table = []
    for mu in MUS:
        row = dict(true=mu)
        for pair in PAIRS:
            c, s = cases.get(str(mu), {}).get(pair), ref[str(mu)].get(pair)
            row[pair] = dict(scan=s, cem=None if c is None else dict(
                mean=c['all']['mean'], median=c['all']['median'], error_pct_of_the_mean=c['all']['error_pct_of_the_mean'], error_pct_of_the_median=c['all']['error_pct_of_the_median'], sd_pct_of_true=c['all']['sd_pct_of_true'],
                standard_error_of_the_mean_pct_of_true=c['all']['standard_error_of_the_mean_pct_of_true'], min=c['all']['min'], max=c['all']['max'], failed=c['failed']['count'],
                without_failed=None if c['without_failed'] is None else dict(n=c['without_failed']['n'], error_pct_of_the_mean=c['without_failed']['error_pct_of_the_mean'],
                                                                             error_pct_of_the_median=c['without_failed']['error_pct_of_the_median'], sd_pct_of_true=c['without_failed']['sd_pct_of_true']),
                stopped_by_itself=c['stopped_by_itself'], evaluations_mean=c['evaluations']['mean'], cost_median=c['cost']['median'], cost_at_truth_median=c['cost_at_truth']['median']))
        table.append(row)
    summary = {}
    for pair in PAIRS:
        ks = [k for k in cases if pair in cases[k]]
        if ks:
            em, ed = np.array([cases[k][pair]['all']['error_pct_of_the_mean'] for k in ks]), np.array([cases[k][pair]['all']['error_pct_of_the_median'] for k in ks])
            sc = np.array([ref[k][pair]['joint_error_pct'] for k in ks if pair in ref[k]])
            summary[pair] = dict(frictions=[float(k) for k in ks], error_pct_of_the_mean=dict(mean=round(float(em.mean()), 3), rms=round(float(np.sqrt(np.mean(em ** 2))), 3), min=round(float(em.min()), 3), max=round(float(em.max()), 3)),
                                 error_pct_of_the_median=dict(mean=round(float(ed.mean()), 3), rms=round(float(np.sqrt(np.mean(ed ** 2))), 3), min=round(float(ed.min()), 3), max=round(float(ed.max()), 3)),
                                 scan_joint_error_pct=dict(mean=round(float(sc.mean()), 3), rms=round(float(np.sqrt(np.mean(sc ** 2))), 3), min=round(float(sc.min()), 3), max=round(float(sc.max()), 3)) if len(sc) else None,
                                 failed_fits=int(sum(cases[k][pair]['failed']['count'] for k in ks)), fits=int(sum(cases[k][pair]['all']['n'] for k in ks)),
                                 stopped_by_itself=int(sum(cases[k][pair]['stopped_by_itself'] for k in ks)))
    secs = {y: [r['result']['fit_seconds'] / len(r['result']['slides']) for r in good if r['args']['Y'] == y] for y in ('simple', 'mujoco')}
    out = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'), clock='the container clock (UTC)', script='scripts/sim_comparison/crossfit_cem_sequential.py',
        what='The cross-fits of the 15 flat slides (slide_joint15, no noise) with the CEM of the pipeline, ONE SLIDE AT A TIME (13 unknowns: the friction and the 12 start values of the slide; the settings of the one-throw fits of '
             'optimizer_scaling_test.py), then combined per case: the running mean of the 15 fitted frictions in the slide order of the study, mean, median, standard deviation and range. Pairs are written X->Y (poses from X, '
             'fitted with Y). error_pct = 100 (value / true - 1). The self pairs (X->X) are fits in data in which the true answer has cost 0: their error is that of the search. Beside every case: the scans of the same poses '
             'from the true start states (the 15 slides together = the points of the slide figure; and one slide at a time).',
        complete=bool(all(t in done for g in GROUPS for t in GROUPS[g])), partial=bool(any(t not in done for g in GROUPS for t in GROUPS[g])),
        groups={f'group {g}': dict(what=WHAT[STAGE[g]], cases=len(GROUPS[g]), done=sum(t in done for t in GROUPS[g])) for g in GROUPS}, failed_tasks=bad, true_frictions=MUS, pairs=PAIRS,
        settings=dict(dt=float(SO.BASE['dt']), gravity_m_s2=SO.G, box=cfg['box'], observation_hz=SO.HZ, rest_kept_s=SO.REST_S, observation_weights=SO.BASE['observation_weights'],
                      simple='scripts/video_sysid.py rollout: ADMM max_iter 1000, precision 1e-6, up to 4 contact points of the box face', mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton',
                      isaac='poses only, stored in crossfit_isaac.json (the baseline backend of mujoco_fit.py); Isaac Sim was not started',
                      cem=dict(fit='crossfit_cem.cem_fit on one slide = optimizer_scaling_test.reference_fit with the simulator as an argument: SysID/scripts/optimizers.optimize with optimizer_scaling_test.options(cfg, cem, 13, seed 0) '
                                   'on sim_only_study.make_residual; data sim_only_study.slide_data(X, mu) (no noise)',
                               unknowns='13 = the friction + the 12 start values of the slide', population_rule='32 * ceil(4 * (unknowns + 1) / 32)', population=pop, elite_fraction=frac, elites=int(max(2, np.ceil(pop * frac))),
                               budget=opts['max_evaluations'], budget_rule="256 * ceil(max(24 * ensemble, 10 * population) / 256) with EKI's ensemble 96 for 13 unknowns; kept strictly", seed=opts['seed'],
                               bounds=dict(friction='0.05 to 1.0; 0.05 to 1.5 at a true friction of 1.0 (cfg_for of the study)', around_the_start_guess=dict(
                                   position_m=st['position_m'], rotation_rad=st['rotation_rad'], linear_velocity_m_s=st['linear_velocity_m_s'], angular_velocity_rad_s=st['angular_velocity_rad_s'])),
                               start=dict(friction=cfg['friction']['initial'], states='the first observed pose with the local-fit velocities (sim_only_study.with_guess); evaluated first'),
                               first_population=dict(initial_std=opts['cem']['initial_std'], meaning="normal around the start guess with this standard deviation as a fraction of the width of each value's bounds; the friction "
                                                     '(global_indices [0]) normal around the middle of its bounds with half the range as standard deviation; clipped to the bounds'),
                               update='the mean and the full covariance of the elites (plus 1e-12 on the diagonal); no smoothing between generations',
                               stop='by itself when the largest standard deviation of the elites is at most 0.001 of the bound width; otherwise at the budget', options_given_to_the_optimizer=opts,
                               result='the evaluated candidate with the lowest cost'),
                      combining=dict(order='sim_only_study.fit_set(): the 15 slides sorted by start speed', failed=f'a fit whose cost ends above {FAILED_FACTOR:g} times the median cost of its case')),
        environment=dict(kernels=CF.KERNELS, kernels_note="'auto' (OPENBLAS_CORETYPE not set), as the joint CEM run crossfit_cem.json", simple=M.environment('simple'), mujoco=M.environment('mujoco'), simulators_of_the_fits=list(M.SIMS)),
        slides=dict(names=[s['name'] for s in S], true_speed_m_s=[round(float(s['speed']), 4) for s in S], true_yaw_rate_rad_s=[round(float(s['flat']['angular_velocity'][2]), 4) for s in S]),
        isaac_poses=poses_info, runs=runs,
        timing={f'fitted_with_{y}': dict(cases=len(v), seconds_per_fit_median=round(float(np.median(v)), 1), min=round(float(min(v)), 1), max=round(float(max(v)), 1)) for y, v in secs.items() if v},
        timing_fits=[dict(pair=f"{r['args']['X']}->{r['args']['Y']}", true=r['args']['mu'], slide=r['result']['slides'][0]['name'], seconds=r['result']['slides'][0]['seconds'], evaluations=r['result']['slides'][0]['evaluations'],
                          friction=r['result']['slides'][0]['friction'], cost=r['result']['slides'][0]['cost']) for r in recs if r['kind'] == 'cem_case' and r['stage'] == 'T' and 'error' not in r['result']],
        estimate=estimate(recs, workers), summary=summary, table=table, cases=cases)
    Path(out_path).write_text(json.dumps(SO.plain(out), allow_nan=False))
    show(out)
    print(f'written {out_path}', flush=True)


def show(out):
    num = lambda v, form: '-' if v is None else format(v, form)
    print('\ntrue pair | error % of the mean, of the median | sd over the slides %, standard error of the mean % | smallest .. largest | failed fits; without them: error % of the mean, of the median, sd % | stopped by itself / 15, '
          'evaluations | median cost (at the truth) | scan: 15 together, single slides mean, median')
    for row in out['table']:
        for pair in out['pairs']:
            c, s = row[pair]['cem'], row[pair]['scan']
            sc = '-' if s is None else f"{num(s['joint_error_pct'], '+.3f')}, {num(s['single_mean_error_pct'], '+.3f')}, {num(s['single_median_error_pct'], '+.3f')}"
            if c is None:
                print(f"  {row['true']:.2f} {pair:15s} not run | scan {sc}")
                continue
            w = c['without_failed']
            print(f"  {row['true']:.2f} {pair:15s} {c['error_pct_of_the_mean']:+8.3f} {c['error_pct_of_the_median']:+8.3f} | {num(c['sd_pct_of_true'], '.3f')} {num(c['standard_error_of_the_mean_pct_of_true'], '.3f')} | "
                  f"{c['min']:.4f} .. {c['max']:.4f} | {c['failed']}; " + ('-' if w is None else f"{w['error_pct_of_the_mean']:+.3f} {w['error_pct_of_the_median']:+.3f} {num(w['sd_pct_of_true'], '.3f')}")
                  + f" | {c['stopped_by_itself']}, {c['evaluations_mean']:.0f} | {c['cost_median']:.4g} ({c['cost_at_truth_median']:.4g}) | scan {sc}")
    print('\nper pair over the frictions: error % of the mean (mean, rms, range) | of the median (mean, rms, range) | scan of the 15 together (mean, rms, range) | failed fits / fits | stopped by itself')
    for pair, v in out['summary'].items():
        a, b, s = v['error_pct_of_the_mean'], v['error_pct_of_the_median'], v['scan_joint_error_pct']
        print(f"  {pair:15s} n {len(v['frictions'])}: {a['mean']:+.3f}, {a['rms']:.3f}, {a['min']:+.3f} .. {a['max']:+.3f} | {b['mean']:+.3f}, {b['rms']:.3f}, {b['min']:+.3f} .. {b['max']:+.3f} | "
              + ('-' if s is None else f"{s['mean']:+.3f}, {s['rms']:.3f}, {s['min']:+.3f} .. {s['max']:+.3f}") + f" | {v['failed_fits']} / {v['fits']} | {v['stopped_by_itself']}")
    print(f"\nkernels {out['environment']['kernels']}; complete {out['complete']}; groups {json.dumps(out['groups'])}; failed tasks {out['failed_tasks']}")
    print(f"timing fits {json.dumps(out['timing_fits'])}")
    print(f"runs {json.dumps(out['runs'])}")
    print(f"timing {json.dumps(out['timing'])}")
    print(f"estimate {json.dumps(out['estimate'])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='', help='auto (the timing fits, then the groups 1,2,3, without 3 when the estimate exceeds 60 minutes), or groups in one pool: T, 1, 2, 3, S; empty: only write the output from the journal')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--journal', default=f'/sebtmp/crossfit_cem_sequential_journal_{CF.KERNELS}.jsonl')
    ap.add_argument('--load-log', default='')
    ap.add_argument('--out', default=str(RESULT))
    a = ap.parse_args()
    workers = max(1, min(a.workers, 8))
    poses_info = CC.load_poses()
    if not a.run:
        return write(a.journal, a.out, a.load_log, workers, poses_info)
    if CF.KERNELS != 'auto':
        raise SystemExit('not with OPENBLAS_CORETYPE set: the joint CEM run ran without it')
    if list(M.SIMS) != ['simple', 'mujoco'] or M.REMOTE:
        raise SystemExit('the fits run inside the SIMPLE container, SIMPLE and MuJoCo in the process of the fit (see the top of crossfit_cem.py)')
    if a.run == 'auto':
        CC.run_pool(tasks('T'), workers, a.journal, lambda r: None)
        est = estimate(list(SO.read_journal([a.journal]).values()), workers)
        total = est.get('all_48_cases_wall_minutes')
        groups = ['1', '2', '3'] if total is not None and total <= LIMIT_MINUTES else ['1', '2']
        print(time.strftime('%H:%M:%S'), f'estimate for the 48 cases on {workers} processes: {total} minutes -> groups {groups}' + ('' if len(groups) == 3 else ' (the Isaac pairs are dropped)'), json.dumps(est), flush=True)
    else:
        groups = [g for g in a.run.split(',') if g]
        if any(g not in STAGE for g in groups):
            raise SystemExit(f'--run takes auto or {sorted(STAGE)}')
    stages = ('S',) if groups == ['S'] else ('G1', 'G2', 'G3')
    todo = [t for g in groups for t in tasks(g)]
    stage_keys = {STAGE[g]: {t['key'] for t in tasks(g)} for g in groups if g in GROUPS}
    finished, written = set(SO.read_journal([a.journal])), set()

    def after(r):
        finished.add(r['key'])
        for stage, keys in stage_keys.items():
            if stage not in written and keys <= finished:
                written.add(stage)
                print(time.strftime('%H:%M:%S'), f'{stage} is complete: writing {a.out}', flush=True)
                write(a.journal, a.out, a.load_log, workers, poses_info, stages)
    n, t0, t1 = CC.run_pool(todo, workers, a.journal, after)
    if n:
        run = dict(groups=[STAGE[g] for g in groups], tasks=n, processes=min(workers, n), started_epoch=round(t0), ended_epoch=round(t1), started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)), wall_seconds=round(t1 - t0, 1))
        with open(a.journal, 'a') as f:
            f.write(json.dumps(dict(key=f'run|{round(t0)}', stage='run', kind='run', args={}, seconds=run['wall_seconds'], blas=CF.KERNELS, result=run)) + '\n')
    write(a.journal, a.out, a.load_log, workers, poses_info, stages)


if __name__ == '__main__':
    main()
