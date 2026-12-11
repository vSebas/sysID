"""Cross-fits of the simulation-only study on a finer grid of true frictions (2026-12-10). Scans only: no noise, no EKI fit, no Isaac Sim, no figure.

The study (sim_only_study.py, stage B, 'scan') makes 30 Hz poses with simulator X at a true friction, without noise, and finds the friction
with simulator Y from the TRUE start state: the whitened cost on a 0.01 grid over the bounds of the search, then mujoco_fit.fine_scan (a robust
cubic through a +-0.02 scan at 0.0005; friction = its minimum when that lies inside the window, else the lowest scanned point). It did so at
true frictions 0.2 / 0.35 / 0.5 / 0.7 / 1.0 for the four pairs simple->simple, mujoco->mujoco, simple->mujoco, mujoco->simple. This script runs
the same task (sim_only_study.task_B_scan through its run_task, every task in its own forked process by its run) for the motion
  slide           the 15 flat slides of the joint fits, fitted together (stored as slide_joint15)
at the true frictions 0.45, 0.6 and 0.8, four pairs each, and stores them as the study's summary does (summarize_B). Nothing of the study is
changed: its bounds of the search are 0.05 to 1.0, and 0.05 to 1.5 at a true friction of 1.0 only. One stored friction (0.7, the two cross
pairs) is run again as the check that the stored numbers come out.
Scope: first asked for the grid 0.20 to 1.00 in steps of 0.05 and the tumbling cube (cube_tilted_3d) as well; both were dropped before the run.
--mus and --motions still take them, but the cube path of this script (with its faces) HAS NOT BEEN RUN.
Added per fit: the error in % of the true friction (of the fitted friction and of the lowest scanned point), flags (at a bound of the search;
fine window cut by a bound; scan not smooth inside; the smooth minimum and the lowest scanned point more than 1 % of the true friction apart),
what the 0.01 grid shows (the range of frictions whose cost exceeds the lowest one by less than the cost of the study's 'empirical' noise,
1.0 mm / 1.3 deg per axis: frictions a fit with that noise could not tell apart; the best other local minimum at least 0.05 away), and for the
cube the faces it shows upwards (sim_only_study.face_up) in the simulator that made the poses and in the fitting simulator at the true and at
the fitted friction. Where a true friction of the study was run, every stored number is compared with the new one (against_the_stored_study).

Run on Jedi inside the SIMPLE container, as the study (it holds MuJoCo 3.16 too; main/ at /workspace, tmp/ at /sebtmp for the journal):
  D=/data/franka/sebasmp; E=/opt/conda/envs/simple; UDOCKER_DIR=$D/udocker TMPDIR=$D/tmp nice -n 19 $D/venv/bin/udocker --quiet run --nobanner
    --volume=$D/main:/workspace --volume=$D/Physics-Grounded_WMs/SysID/scripts:/mnt --volume=$D/tmp:/sebtmp --workdir=/workspace/Perception
    --env=HOME=/tmp --env=MPLCONFIGDIR=/tmp/mpl --env=CONDA_PREFIX=$E --env=LD_LIBRARY_PATH=$E/lib --env=LANG=C.UTF-8 --env=PYTHONDONTWRITEBYTECODE=1
    --env=OPENBLAS_NUM_THREADS=1 --env=OMP_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 [--env=OPENBLAS_CORETYPE=Haswell]
    --env=PATH=$E/bin:/opt/conda/bin:/usr/bin:/bin simple python scripts/sim_comparison/crossfit_fine.py [--mus 0.45,0.6,0.8] [--check 0.7] [--workers 15]
The numeric kernels (OPENBLAS_CORETYPE) must be those of the stored scans, or the stored numbers do not come out to the last digit; the journal
of finished tasks is kept per kernel choice (/sebtmp/crossfit_fine_journal_<kernels>.jsonl; a rerun skips what it holds).
Writes results/tests/sim_comparison/crossfit_fine.json from everything in the journal (--out FILE: elsewhere). The journal of the run of
2026-12-10 (kernels Haswell) was removed afterwards with the other temporary files: a later run starts empty and writes only what it runs, so
give it --out unless it is meant to replace crossfit_fine.json.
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
import sim_only_study as SO   # noqa: E402  the study: task_B_scan, run_task, run, summarize_B, face_up
M = SO.M                      # mujoco_fit.py: the simulators and the fine scan

OUT = Path('results/tests/sim_comparison')
RESULT, STORED = OUT / 'crossfit_fine.json', OUT / 'sim_only_study.json'
MOTIONS = {'slide': 'slide_joint15', 'cube_tilted_3d': 'cube_tilted_3d'}   # the task's name of a motion -> the name the study stores it under
PAIRS = [f'{X}->{Y}' for X, Y in SO.PAIRS]
CROSS = ['simple->mujoco', 'mujoco->simple']
FIRST = [0.45, 0.6, 0.8]                                 # the true frictions of this run
GRID = [round(0.20 + 0.05 * i, 2) for i in range(17)]    # the finer grid first asked for (--mus all; not run)
ORDER = FIRST + [m for m in GRID if m not in FIRST]
KERNELS = os.environ.get('OPENBLAS_CORETYPE') or 'auto'   # as run_task records it ('auto': chosen by the CPU)
APART_PCT = 1.0   # flag: the smooth minimum and the lowest scanned point further apart than this, in % of the true friction
_w, _n = SO.BASE['observation_weights'], SO.LEVELS['empirical']
NOISE_ROW = 0.5 * 3 * ((_n['position_m'] / _w['position_m']) ** 2 + (np.radians(_n['rotation_deg']) / _w['rotation_rad']) ** 2)   # expected cost per observed row of the study's empirical noise


def end_faces(motion, X, Y, mu, fitted):
    """The faces the body shows upwards over the 2 s of the motion (sim_only_study.face_up; the last one is the face it ends on): in the
    simulator that made the poses at the true friction, and in the fitting simulator at the true and at the fitted friction."""
    cube = motion.startswith('cube')
    cfg, st = SO.cfg_for('cube' if cube else 'box', mu), SO.toss((SO.CUBE_TOSSES if cube else SO.BOX_TOSSES)[motion])
    seq = {tag: SO.face_up(SO.rollout(sim, cfg, m, st, 2.0)[1]) for tag, sim, m in (('data', X, mu), ('fit_simulator_at_true', Y, mu), ('fit_simulator_at_fitted', Y, fitted))}
    M._models.clear()
    return dict(sequences=seq, same_end_face_at_true=bool(seq['fit_simulator_at_true'][-1] == seq['data'][-1]), same_end_face_at_fitted=bool(seq['fit_simulator_at_fitted'][-1] == seq['data'][-1]),
                same_sequence_at_true=bool(seq['fit_simulator_at_true'] == seq['data']), same_sequence_at_fitted=bool(seq['fit_simulator_at_fitted'] == seq['data']))


def fine_task(task):
    """The study's run_task (task_B_scan, timed, in the task's own process) and, for the cube, the faces."""
    r = STUDY_RUN_TASK(task)
    a, res = task['args'], r['result']
    if a['motion'] != 'slide' and 'error' not in res:
        r['faces'] = end_faces(a['motion'], a['X'], a['Y'], a['mu'], res['joint']['friction'])
    return r


STUDY_RUN_TASK, SO.run_task = SO.run_task, fine_task


def tasks(mus, motions, pairs):
    make = lambda a: dict(stage='B_fine', kind='B_scan', args=a, key='B_fine|B_scan|' + json.dumps(a, sort_keys=True))
    return [make(dict(motion=m, X=X, Y=Y, mu=mu)) for mu in mus for m in motions for X, Y in pairs]


def coarse_summary(grid, cost, rows):
    """What the cost on the 0.01 grid shows: its lowest point, the frictions whose cost exceeds it by less than the cost of the empirical noise,
    the number of local minima and the best one at least 0.05 away from the lowest point."""
    grid, cost = np.asarray(grid, float), np.array([np.inf if c is None else c for c in cost], float)
    i = int(np.argmin(cost))
    idx = np.flatnonzero(cost <= cost[i] + NOISE_ROW * rows)
    pad = np.r_[np.inf, cost, np.inf]
    minima = np.flatnonzero((pad[1:-1] < pad[:-2]) & (pad[1:-1] <= pad[2:]))
    away = [k for k in minima if abs(grid[k] - grid[i]) >= 0.05 - 1e-9]
    k = min(away, key=lambda q: cost[q]) if away else None
    return dict(lowest=dict(friction=float(grid[i]), cost=float(cost[i])), noise_cost=round(float(NOISE_ROW * rows), 3),
                below_noise=dict(lowest=float(grid[idx[0]]), highest=float(grid[idx[-1]]), points=int(len(idx)), connected=bool(len(idx) == idx[-1] - idx[0] + 1)),
                local_minima=int(len(minima)), second_minimum=None if k is None else dict(friction=float(grid[k]), cost=float(cost[k]), cost_minus_lowest=round(float(cost[k] - cost[i]), 3)))


def fit_entry(r, stored_form):
    """One fit: the study's stored form of it (summarize_B) and what this script adds."""
    a, res = r['args'], r['result']
    j, grid, mu = res['joint'], res['grid'], a['mu']
    lo, hi, fit, coarse, half = grid[0], grid[-1], j['friction'], j['friction_coarse'], M.SCAN['half_width']
    apart = 100 * abs(fit - j['friction_lowest_point']) / mu
    flags = []
    if min(fit - lo, hi - fit) < 5e-4 or coarse in (lo, hi):
        flags.append('at a bound of the search')
    elif min(coarse - lo, hi - coarse) < half - 1e-9:
        flags.append('fine window cut by a bound')
    if not j['smooth_interior']:
        flags.append('scan not smooth inside: the lowest scanned point is used')
    if apart > APART_PCT:
        flags.append(f'smooth minimum and lowest scanned point {apart:.1f} % of the true friction apart')
    e = dict(stored_form, true=mu, error_pct=round(100 * (fit / mu - 1), 3), lowest_point_error_pct=round(100 * (j['friction_lowest_point'] / mu - 1), 3), bounds=[lo, hi], roughness_pct=j.get('roughness_pct'),
             flags=flags, seconds=r['seconds'], kernels=r.get('blas'), coarse=coarse_summary(grid, res['coarse_cost'], j['rows']))
    if 'faces' in r:
        e['faces'] = r['faces']
    return e


def collect(journal):
    """Everything in the journal: per motion (the study's name), true friction and pair the fit; the tasks that failed."""
    recs = [r for r in SO.read_journal([journal]).values() if r.get('stage') == 'B_fine']
    bad = [dict(args=r['args'], error=r['result']['error'].strip().splitlines()[-1]) for r in recs if 'error' in r['result']]
    good = [r for r in recs if 'error' not in r['result']]
    if any(r.get('blas') != KERNELS for r in good):
        raise SystemExit(f'the journal {journal} holds fits made with other numeric kernels than this run ({KERNELS})')
    scan = SO.summarize_B(good)['scan']
    fits = {}
    for r in good:
        a = r['args']
        name, mu, pair = MOTIONS[a['motion']], str(a['mu']), f"{a['X']}->{a['Y']}"
        fits.setdefault(name, {}).setdefault(mu, {})[pair] = fit_entry(r, scan[name][mu][pair])
    order = lambda d: {k: d[k] for k in sorted(d, key=float)}
    return {name: order(fits[name]) for name in MOTIONS.values() if name in fits}, scan, bad, good


def against_stored(scan, stored):
    """Every stored number of the study's scans (B.scan) at the frictions both have, against the new one."""
    out = dict(fits_compared=0, fits_identical=0, largest_friction_difference=0.0, differences=[])
    for name in MOTIONS.values():
        for mu, by_pair in scan.get(name, {}).items():
            for pair, new in by_pair.items():
                old = stored.get(name, {}).get(mu, {}).get(pair)
                if old is None:
                    continue
                out['fits_compared'] += 1
                diff = {k: dict(stored=old.get(k), now=new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
                out['fits_identical'] += not diff
                out['largest_friction_difference'] = max(out['largest_friction_difference'], abs(old['friction'] - new['friction']))
                if diff:
                    out['differences'].append(dict(motion=name, true=float(mu), pair=pair, differ=diff))
    out['frictions_compared'] = sorted({d for name in MOTIONS.values() for d in scan.get(name, {}) if d in stored.get(name, {})}, key=float)
    return out


def table(fits):
    """Per motion one row per true friction: fitted friction and error % of the two cross pairs and of the two self-fits, and the flags."""
    T = {}
    for name, by_mu in fits.items():
        rows = []
        for mu, by_pair in by_mu.items():
            row = dict(true=float(mu))
            for pair in CROSS + [p for p in PAIRS if p not in CROSS]:
                if pair in by_pair:
                    e = by_pair[pair]
                    row[pair] = dict(fitted=e['friction'], error_pct=e['error_pct'])
            row['flags'] = {pair: e['flags'] for pair, e in by_pair.items() if e['flags']}
            if len(by_pair) < len(PAIRS):
                row['note'] = 'the cross pairs only: the check against the stored study'
            if name.startswith('cube'):
                row['same_end_face'] = {pair: dict(at_true=by_pair[pair]['faces']['same_end_face_at_true'], at_fitted=by_pair[pair]['faces']['same_end_face_at_fitted']) for pair in CROSS if pair in by_pair and 'faces' in by_pair[pair]}
            rows.append(row)
        T[name] = rows
    return T


def write(journal, out_path, runs):
    fits, scan, bad, good = collect(journal)
    if not good:
        raise SystemExit(f'no finished fit in the journal {journal}: nothing written')
    stored = json.loads(STORED.read_text())
    have = {name: [float(m) for m in by_mu if len(by_mu[m]) == len(PAIRS)] for name, by_mu in fits.items()}
    seconds = {}
    for r in good:
        seconds.setdefault(MOTIONS[r['args']['motion']], {}).setdefault(r['args']['Y'], []).append(r['seconds'])
    timing = {name: dict({f'fitted_with_{y}': dict(fits=len(v), median_s=round(float(np.median(v)), 1), min_s=round(float(min(v)), 1), max_s=round(float(max(v)), 1)) for y, v in by.items()},
                         all=dict(fits=int(sum(len(v) for v in by.values())), mean_s=round(float(np.mean(sum(by.values(), []))), 1), total_s=round(float(sum(sum(v) for v in by.values())), 1))) for name, by in seconds.items()}
    out = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'), script='scripts/sim_comparison/crossfit_fine.py',
        what='The cross-fit scans of the simulation-only study (stage B: poses from simulator X without noise, friction found by the scan with simulator Y from the true start state) on a finer grid of true '
             'frictions, through sim_only_study.task_B_scan, stored as its summarize_B stores them. Pairs are written X->Y. error_pct = 100 (fitted / true - 1).',
        complete=bool(all(m in have.get('slide_joint15', []) for m in FIRST)), true_frictions_wanted=dict(slide_joint15=FIRST), true_frictions_done=have, failed=bad,
        not_run='the rest of the grid 0.20 to 1.00 in steps of 0.05 and the tumbling cube (cube_tilted_3d): dropped from the scope before the run',
        settings=dict(dt=float(SO.BASE['dt']), gravity_m_s2=SO.G, box=SO.cfg_for('box')['box'], cube=SO.cfg_for('cube')['box'], observation_hz=SO.HZ, rest_kept_s=SO.REST_S, observation_weights=SO.BASE['observation_weights'],
                      bounds='the bounds of the search are those of the study: 0.05 to 1.0, and 0.05 to 1.5 at a true friction of 1.0 only (cfg_for); each fit carries its own', scan=dict(coarse_step=0.01, fine=M.SCAN),
                      simple='scripts/video_sysid.py rollout: ADMM max_iter 1000, precision 1e-6, up to 4 contact points of the box face', mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton',
                      motions=dict(slide_joint15='the 15 flat slides of sim_only_study.fit_set(), observed until the box rests + 0.3 s, fitted together', cube_tilted_3d='SysID/scripts/task.py TOSS_STATES tilted_3d: the 0.1 m, 1 kg cube, 2 s'),
                      noise_cost_per_row=round(float(NOISE_ROW), 4), flag_apart_pct=APART_PCT),
        environment=dict(kernels=KERNELS, simple=M.environment('simple'), mujoco=M.environment('mujoco'), simulators=list(M.SIMS), workers_of_other_environments=list(M.REMOTE)),
        runs=runs, timing=timing, table=table(fits), flagged=[dict(motion=name, true=float(mu), pair=pair, flags=e['flags']) for name, by_mu in fits.items() for mu, by_pair in by_mu.items() for pair, e in by_pair.items() if e['flags']],
        against_the_stored_study=against_stored(scan, stored['B']['scan']), fits=fits,
        curves={name: {str(r['args']['mu']): {f"{r['args']['X']}->{r['args']['Y']}": dict(grid=r['result']['grid'], coarse_cost=r['result']['coarse_cost']) for r in good if MOTIONS[r['args']['motion']] == name and r['args']['mu'] == mu}
                       for mu in sorted({r['args']['mu'] for r in good if MOTIONS[r['args']['motion']] == name})} for name in fits})
    Path(out_path).write_text(json.dumps(SO.plain(out), indent=1, allow_nan=False))
    return out


def show(out):
    for name, rows in out['table'].items():
        print(f'\n{name}: true | ' + ' | '.join(f'{p} fitted, error %' for p in CROSS + [p for p in PAIRS if p not in CROSS]) + ' | flags' + (' | same end face (at true, at fitted) per cross pair' if name.startswith('cube') else ''))
        for r in rows:
            cells = [f"{r[p]['fitted']:.5f} {r[p]['error_pct']:+8.3f}" if p in r else '      -         -' for p in CROSS + [p for p in PAIRS if p not in CROSS]]
            faces = ' | ' + ' '.join(f"{p}: {'yes' if v['at_true'] else 'no'}, {'yes' if v['at_fitted'] else 'no'}" for p, v in r.get('same_end_face', {}).items()) if name.startswith('cube') else ''
            print(f"  {r['true']:.2f} | " + ' | '.join(cells) + ' | ' + ('; '.join(f'{p}: ' + ', '.join(f) for p, f in r['flags'].items()) or '-') + faces)
    print('\nlowest scanned point error %, cost at the fit / at the true friction, frictions below the noise cost on the 0.01 grid (connected?), best other minimum')
    for name, by_mu in out['fits'].items():
        for mu, by_pair in by_mu.items():
            for p in CROSS:
                if p in by_pair:
                    e, c = by_pair[p], by_pair[p]['coarse']
                    s = c['second_minimum']
                    print(f"  {name} {float(mu):.2f} {p}: lowest point {e['lowest_point_error_pct']:+.3f} %, cost {e.get('cost_at_fit')} / {e.get('cost_at_true')}, rms {e.get('rms_position_mm_at_fit')} mm {e.get('rms_rotation_deg_at_fit')} deg, "
                          f"below noise {c['below_noise']['lowest']:.2f}..{c['below_noise']['highest']:.2f} ({'connected' if c['below_noise']['connected'] else 'in pieces'}, {c['below_noise']['points']} points), "
                          + (f"other minimum at {s['friction']:.2f} (+{s['cost_minus_lowest']} over the lowest, noise cost {c['noise_cost']})" if s else 'no other minimum'))
    a = out['against_the_stored_study']
    print(f"\nagainst the stored study at {a['frictions_compared']}: {a['fits_identical']} of {a['fits_compared']} fits identical in every stored number; largest friction difference {a['largest_friction_difference']:.5f}")
    for d in a['differences'][:12]:
        print(f"  {d['motion']} {d['true']} {d['pair']}: " + '; '.join(f"{k} {v['stored']} -> {v['now']}" for k, v in list(d['differ'].items())[:6] if k not in ('single_values', 'single_throws')) + (' (and the single throws)' if 'single_values' in d['differ'] else ''))
    print(f"timing: {json.dumps(out['timing'])}")
    print(f"kernels {out['environment']['kernels']}; complete {out['complete']}; done {out['true_frictions_done']}; failed {len(out['failed'])}: {out['failed'][:3]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mus', default='0.45,0.6,0.8', help='the true frictions to run now, comma separated (all: the grid 0.20 to 1.00 in steps of 0.05, 0.45, 0.6 and 0.8 first; none: only write the file)')
    ap.add_argument('--motions', default='slide', help='comma separated: slide, cube_tilted_3d')
    ap.add_argument('--check', default='0.7', help='a true friction of the stored study whose two cross pairs of the flat slides are run too, to compare with the stored numbers (none: no check)')
    ap.add_argument('--workers', type=int, default=15)
    ap.add_argument('--journal', default=f'/sebtmp/crossfit_fine_journal_{KERNELS}.jsonl')
    ap.add_argument('--out', default=str(RESULT))
    a = ap.parse_args()
    if list(M.SIMS) != ['simple', 'mujoco'] or M.REMOTE:
        raise SystemExit('needs SIMPLE and MuJoCo in this process: run inside the SIMPLE container (see the top of this file)')
    mus = [] if a.mus == 'none' else ORDER if a.mus == 'all' else [float(m) for m in a.mus.split(',')]
    log = Path(a.journal).with_suffix('.runs.json')
    runs = json.loads(log.read_text()) if log.exists() else []
    if mus:
        motions = a.motions.split(',')
        if any(m not in MOTIONS for m in motions):
            raise SystemExit(f'motions: {list(MOTIONS)}')
        todo = tasks(mus, motions, SO.PAIRS)
        if a.check != 'none' and float(a.check) not in mus:
            todo += tasks([float(a.check)], ['slide'], [tuple(p.split('->')) for p in CROSS])
        SO.build = lambda stages: todo
        t0 = time.time()
        SO.run(['B_fine'], min(a.workers, 15), a.journal)
        runs.append(dict(started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0)), true_frictions=mus, tasks=len(todo), workers=min(a.workers, 15), wall_seconds=round(time.time() - t0, 1), kernels=KERNELS))
        log.write_text(json.dumps(runs))
    show(write(a.journal, a.out, runs))
    print(f'written {a.out}')


if __name__ == '__main__':
    main()
