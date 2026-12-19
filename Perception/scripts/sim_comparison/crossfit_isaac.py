"""Cross-fit of the flat slides with the poses made by Isaac Sim (2026-12-10). Scans only: no noise, no EKI fit, no fit with Isaac Sim, no figure.

The study's cross-fit scan (sim_only_study.task_B_scan, as crossfit_fine.py runs it) for the 15 flat slides of the joint fits (slide_joint15),
with Isaac Sim as the simulator X that makes the 30 Hz poses and SIMPLE and MuJoCo as the fitting simulators Y: isaac->simple and isaac->mujoco
at the true frictions 0.2, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8 and 1.0. Same start states (the true ones are given to the fit), same observation
window (until the box rests + 0.3 s), same cost, same 0.01 grid over the bounds of the search and same fine scan with its smooth fit.
Isaac Sim only makes the poses: one scan with it as the fitting simulator would take about 4000 of its rollouts (a quarter of an hour).

Two stages, because Isaac Sim runs only on the host (a worker of mujoco_fit.py in isaac_env) and the fits of crossfit_fine.py ran inside the
SIMPLE container (SIMPLE and MuJoCo in the process of the fit):
  poses   on the host: sim_only_study.slide_data('isaac', mu), unchanged, with Isaac Sim = the baseline backend of mujoco_fit.py (PHYSX['baseline'],
          no ISAAC_VARIANT), started as in isaac_flat_slide_rollouts.py. Its settings as the stage and PhysX hold them are read back and compared
          with the record of the three-simulator comparison (three_way/numbers.json): any difference stops the stage. Writes the poses file.
  fits    in the container: task_B_scan('slide', 'isaac', Y, mu) through the study's run_task and run (every task in its own forked process),
          with sim_only_study.slide_data answering X = 'isaac' from the poses file (the one extension: task_B_scan itself is untouched; the true
          start states are the study's own, checked against those the poses were made from). Stored as the study's summary stores a scan
          (summarize_B) with what crossfit_fine.py adds per fit (error %, the lowest scanned point, flags, what the 0.01 grid shows).
For reference the output carries simple->mujoco and mujoco->simple (and the self-fits) at the same true frictions from sim_only_study.json
(0.2, 0.35, 0.5, 0.7, 1.0) and crossfit_fine.json (0.45, 0.6, 0.8).

Run on Jedi (numeric kernels OPENBLAS_CORETYPE=Haswell in both stages, as crossfit_fine.json):
  poses:  cd /data/franka/sebasmp/sysID/Perception; export ISAAC=1 ISAAC_CPUS=40-43 ISAAC_LOG=/data/franka/sebasmp/tmp/crossfit_isaac_worker.log
          source <(head -n -1 scripts/sim_comparison/run_jedi.sh)
          nice -n 19 $D/sim_env/bin/python scripts/sim_comparison/crossfit_isaac.py poses --out /data/franka/sebasmp/tmp/crossfit_isaac_poses.json
  fits:   the udocker command at the top of crossfit_fine.py with --env=OPENBLAS_CORETYPE=Haswell and
          ... simple python scripts/sim_comparison/crossfit_isaac.py fits --poses /sebtmp/crossfit_isaac_poses.json [--workers 6]
Writes results/tests/sim_comparison/crossfit_isaac.json (it holds the poses too: --poses takes that file as well as the poses file). The journal
of finished fits is /sebtmp/crossfit_isaac_journal_<kernels>.jsonl; the poses file, the journal and the logs of the run of 2026-12-10 were
removed afterwards with the other temporary files.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import crossfit_fine as CF   # noqa: E402  fit_entry: the stored form of a scan with its error %, flags and what the 0.01 grid shows; KERNELS
SO, M = CF.SO, CF.M          # the study (task_B_scan, slide_data, run, summarize_B) and mujoco_fit.py (the simulators)

OUT = Path('results/tests/sim_comparison')
RESULT, FINE, STORED, THREE_WAY = OUT / 'crossfit_isaac.json', OUT / 'crossfit_fine.json', OUT / 'sim_only_study.json', OUT / 'three_way' / 'numbers.json'
MUS = [0.2, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0]
FITTERS = ['simple', 'mujoco']
NAME = 'slide_joint15'
POSES = {}   # true friction (as text) -> the poses of the 15 slides, as the poses stage wrote them


# --------------------------------------------------------------------------------------------------------------------- poses (host, Isaac Sim)
def settings_that_differ(now, then, skip=('start_seconds', 'setup_seconds')):
    """The entries of two Isaac Sim settings records that differ (the start and set-up times aside)."""
    diff = {}

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in skip:
                    walk(a.get(k, '(absent)'), b.get(k, '(absent)'), f'{path}/{k}')
        elif a != b:
            diff[path] = dict(now=a, then=b)

    walk(json.loads(json.dumps(SO.plain(now))), then, '')
    return diff


def make_poses(path):
    if 'isaac' not in M.SIMS:
        raise SystemExit('poses: on the host with the environment of run_jedi.sh and ISAAC=1 (see the top of this file)')
    if M.OPTIONS:
        raise SystemExit(f'ISAAC_VARIANT is set ({M.OPTIONS}): the poses are those of the baseline PhysX settings')
    t0 = time.time()
    settings = M.describe('isaac', SO.cfg_for('box'))   # starts Isaac Sim and sets the scene up (one scene per PhysX variant, box, time step and gravity: the one every rollout below runs in)
    three = json.loads(THREE_WAY.read_text())['run']['backends']['isaac']
    differ = settings_that_differ(settings, three['settings'])
    print(f"Isaac Sim {settings.get('isaac_sim')} started and set up, {time.time() - t0:.0f} s; variant {settings.get('variant')}, requested {settings.get('requested')}; "
          f"{len(differ)} settings differ from the three-simulator comparison {json.dumps(differ)[:1500] if differ else ''}", flush=True)
    if differ or settings.get('variant') != 'baseline' or settings.get('requested') != M.PHYSX['baseline']:
        raise SystemExit('the Isaac Sim settings are not those of the baseline: no poses made')
    S, poses, seconds = SO.fit_set(), {}, {}
    for mu in MUS:
        t1 = time.time()
        cfg, throws = STUDY_SLIDE_DATA('isaac', mu)   # the study's own slide_data (below it is given the answer for X = 'isaac' in the fits stage)
        if [th['name'] for th in throws] != [s['name'] for s in S] or any(th['truth'] is not s['flat'] and any(not np.array_equal(th['truth'][k], s['flat'][k]) for k in s['flat']) for th, s in zip(throws, S)):
            raise SystemExit('slide_data did not return the fit set with its true start states')
        poses[str(mu)] = [dict(name=th['name'], rows=len(th['times']), stop_time=th['stop_time'], n_air=th['n_air'], times=th['times'], positions=th['positions'], quaternions=th['quaternions'],
                               truth={k: np.asarray(v, float) for k, v in th['truth'].items()}) for th in throws]
        seconds[str(mu)] = round(time.time() - t1, 2)
        print(f"friction {mu}: {len(throws)} slides, {sum(len(th['times']) for th in throws)} rows, {seconds[str(mu)]} s", flush=True)
    w = M.REMOTE['isaac']
    out = dict(generated=time.strftime('%Y-%m-%dT%H:%M:%S'), what="sim_only_study.slide_data('isaac', mu): noise-free 30 Hz poses of the 15 flat slides of the fit set, made by Isaac Sim, until the box rests + 0.3 s",
               kernels=CF.KERNELS, seconds=round(time.time() - t0, 1), seconds_per_friction=seconds, true_frictions=MUS,
               environment=dict(script=M.environment('mujoco'), isaac_worker=dict(environment=w.environment, command=w.command)),
               isaac=dict(settings=settings, scene='one scene per (PhysX variant, box, time step, gravity): the record is of the scene every rollout of the poses ran in; the friction is checked in PhysX after every change',
                          against_the_three_simulator_comparison=dict(record='three_way/numbers.json run.backends.isaac.settings (2026-12-06)', worker_then=three.get('worker'), entries_that_differ=differ)),
               poses=poses)
    Path(path).write_text(json.dumps(SO.plain(out), allow_nan=False))
    print(f'written {path} ({time.time() - t0:.0f} s)')


# --------------------------------------------------------------------------------------------------------------------- fits (container, SIMPLE and MuJoCo)
def isaac_slide_data(X, mu, level=None, seed=0, which=None):
    """sim_only_study.slide_data with 'isaac' as a simulator that makes the poses: they are read from the poses stage (no noise, the whole fit
    set); the true start states are the study's own (fit_set), the start guess the study's (with_guess; the scan does not use it)."""
    if X != 'isaac':
        return STUDY_SLIDE_DATA(X, mu, level, seed, which)
    if level is not None or which is not None:
        raise ValueError('the Isaac poses are stored without noise and for the whole fit set only')
    S, stored = SO.fit_set(), POSES[str(mu)]
    if [p['name'] for p in stored] != [s['name'] for s in S]:
        raise ValueError('the stored poses are not those of the fit set')
    throws = []
    for p, s in zip(stored, S):
        th = dict(times=np.array(p['times'], float), positions=np.array(p['positions'], float), quaternions=np.array(p['quaternions'], float),
                  stop_time=float('nan') if p['stop_time'] is None else float(p['stop_time']), n_air=int(p['n_air']), truth=s['flat'])
        throws.append(SO.with_guess(th, p['name']))
    return SO.cfg_for('box', mu), throws


STUDY_SLIDE_DATA, SO.slide_data = SO.slide_data, isaac_slide_data


def check_starts():
    """The true start states the fits get (the study's fit set, built here) against those the poses were made from (built on the host)."""
    S, worst = SO.fit_set(), 0.0
    for mu, stored in POSES.items():
        if [p['name'] for p in stored] != [s['name'] for s in S]:
            raise SystemExit('the stored poses are not those of the fit set')
        for p, s in zip(stored, S):
            worst = max([worst] + [float(np.abs(np.asarray(p['truth'][k], float) - s['flat'][k]).max()) for k in s['flat']])
    if worst > 1e-12:
        raise SystemExit(f'the start states of the fit set differ from those the poses were made from (by up to {worst})')
    return dict(largest_difference=worst, identical=bool(worst == 0.0), slides=[s['name'] for s in S])


def reference():
    """simple->mujoco, mujoco->simple and the self-fits at the same true frictions, from the stored study and from crossfit_fine.json."""
    study, fine, ref = json.loads(STORED.read_text())['B']['scan'][NAME], json.loads(FINE.read_text())['fits'][NAME], {}
    for mu in MUS:
        k = str(mu)
        src, by = ('sim_only_study.json B.scan', study[k]) if k in study else ('crossfit_fine.json', fine[k])
        ref[k] = dict(source=src, **{pair: dict(fitted=e['friction'], error_pct=round(100 * (e['friction'] / mu - 1), 3), lowest_point_error_pct=round(100 * (e['friction_lowest_point'] / mu - 1), 3), smooth_interior=e['smooth_interior'],
                                                rms_position_mm_at_fit=e.get('rms_position_mm_at_fit'), rms_rotation_deg_at_fit=e.get('rms_rotation_deg_at_fit'), rms_position_mm_at_true=e.get('rms_position_mm_at_true'),
                                                rms_rotation_deg_at_true=e.get('rms_rotation_deg_at_true')) for pair, e in by.items()})
    return ref


def run_fits(poses_path, out_path, workers, journal):
    if list(M.SIMS) != ['simple', 'mujoco'] or M.REMOTE:
        raise SystemExit('fits: inside the SIMPLE container, SIMPLE and MuJoCo in this process (see the top of crossfit_fine.py)')
    P = json.loads(Path(poses_path).read_text())
    P = P.get('poses_stage', P)
    if P['kernels'] != CF.KERNELS:
        raise SystemExit(f"the poses were made with the numeric kernels {P['kernels']}, this is {CF.KERNELS}")
    if P['isaac']['against_the_three_simulator_comparison']['entries_that_differ'] or P['isaac']['settings']['variant'] != 'baseline':
        raise SystemExit('the poses are not those of the baseline settings of Isaac Sim')
    POSES.update(P['poses'])
    starts = check_starts()
    make = lambda a: dict(stage='B_isaac', kind='B_scan', args=a, key='B_isaac|B_scan|' + json.dumps(a, sort_keys=True))
    todo = [make(dict(motion='slide', X='isaac', Y=Y, mu=mu)) for mu in MUS for Y in FITTERS]
    SO.build = lambda stages: todo
    t0 = time.time()
    SO.run(['B_isaac'], max(1, min(workers, 8)), journal)
    wall = round(time.time() - t0, 1)
    recs = [r for r in SO.read_journal([journal]).values() if r.get('stage') == 'B_isaac']
    bad = [dict(args=r['args'], error=r['result']['error'].strip().splitlines()[-1]) for r in recs if 'error' in r['result']]
    good = [r for r in recs if 'error' not in r['result']]
    if not good:
        raise SystemExit(f'no finished fit in the journal {journal}: nothing written')
    if any(r.get('blas') != CF.KERNELS for r in good):
        raise SystemExit(f'the journal {journal} holds fits made with other numeric kernels than this run ({CF.KERNELS})')
    scan = SO.summarize_B(good)['scan'][NAME]
    fits = {}
    for r in good:
        mu, pair = str(r['args']['mu']), f"{r['args']['X']}->{r['args']['Y']}"
        fits.setdefault(mu, {})[pair] = CF.fit_entry(r, scan[mu][pair])
    fits = {k: fits[k] for k in sorted(fits, key=float)}
    ref, pairs = reference(), [f'isaac->{y}' for y in FITTERS]
    table = []
    for k, by in fits.items():
        row = dict(true=float(k))
        for pair in pairs:
            if pair in by:
                e = by[pair]
                row[pair] = dict(fitted=e['friction'], error_pct=e['error_pct'], lowest_point=e['friction_lowest_point'], lowest_point_error_pct=e['lowest_point_error_pct'], smooth_interior=e['smooth_interior'], bounds=e['bounds'],
                                 flags=e['flags'], rms_position_mm_at_fit=e.get('rms_position_mm_at_fit'), rms_rotation_deg_at_fit=e.get('rms_rotation_deg_at_fit'), rms_position_mm_at_true=e.get('rms_position_mm_at_true'),
                                 rms_rotation_deg_at_true=e.get('rms_rotation_deg_at_true'))
        row['reference'] = {pair: dict(error_pct=v['error_pct'], lowest_point_error_pct=v['lowest_point_error_pct']) for pair, v in ref[k].items() if pair != 'source'}
        table.append(row)
    secs = {y: [r['seconds'] for r in good if r['args']['Y'] == y] for y in FITTERS}
    out = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'), script='scripts/sim_comparison/crossfit_isaac.py',
        what='The cross-fit scan of the simulation-only study for the 15 flat slides (slide_joint15) with the poses made by Isaac Sim, without noise, and the friction found by the scan with SIMPLE and with MuJoCo from the true '
             'start state (sim_only_study.task_B_scan; its slide_data answers X = isaac from the poses stage). Pairs are written X->Y. error_pct = 100 (fitted / true - 1).',
        complete=bool(len(good) == len(todo)), failed=bad, true_frictions=MUS, pairs=pairs,
        settings=dict(dt=float(SO.BASE['dt']), gravity_m_s2=SO.G, box=SO.cfg_for('box')['box'], observation_hz=SO.HZ, rest_kept_s=SO.REST_S, observation_weights=SO.BASE['observation_weights'],
                      bounds='the bounds of the search are those of the study: 0.05 to 1.0, and 0.05 to 1.5 at a true friction of 1.0 only (cfg_for); each fit carries its own', scan=dict(coarse_step=0.01, fine=M.SCAN),
                      simple='scripts/video_sysid.py rollout: ADMM max_iter 1000, precision 1e-6, up to 4 contact points of the box face', mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton',
                      isaac='the baseline backend of mujoco_fit.py: see poses_stage.isaac.settings (read back from the stage and PhysX)', noise_cost_per_row=round(float(CF.NOISE_ROW), 4), flag_apart_pct=CF.APART_PCT),
        environment=dict(kernels=CF.KERNELS, simple=M.environment('simple'), mujoco=M.environment('mujoco'), simulators_of_the_fits=list(M.SIMS)),
        start_states=starts, run=dict(tasks=len(todo), workers=max(1, min(workers, 8)), wall_seconds=wall, started=time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0))),
        timing={f'fitted_with_{y}': dict(fits=len(v), median_s=round(float(np.median(v)), 1), min_s=round(float(min(v)), 1), max_s=round(float(max(v)), 1), total_s=round(float(sum(v)), 1)) for y, v in secs.items() if v},
        table=table, flagged=[dict(true=float(k), pair=pair, flags=e['flags']) for k, by in fits.items() for pair, e in by.items() if e['flags']], fits=fits, reference=ref,
        curves={str(mu): {f"isaac->{r['args']['Y']}": dict(grid=r['result']['grid'], coarse_cost=r['result']['coarse_cost']) for r in good if r['args']['mu'] == mu} for mu in MUS},
        poses_stage=P)
    Path(out_path).write_text(json.dumps(SO.plain(out), allow_nan=False))
    show(out)
    print(f'written {out_path}')


def show(out):
    pairs = out['pairs']
    print('\ntrue | ' + ' | '.join(f'{p}: fitted, error %, lowest point error %, smooth inside, rms at the fit mm / deg (at the true friction)' for p in pairs) + ' | reference error % (lowest point): simple->mujoco, mujoco->simple | flags')
    for r in out['table']:
        cells = []
        for p in pairs:
            e = r.get(p)
            cells.append('-' if e is None else f"{e['fitted']:.5f} {e['error_pct']:+7.3f} {e['lowest_point_error_pct']:+7.3f} {'yes' if e['smooth_interior'] else 'NO '} {e['rms_position_mm_at_fit']} / {e['rms_rotation_deg_at_fit']} "
                                                f"({e['rms_position_mm_at_true']} / {e['rms_rotation_deg_at_true']})")
        ref = ' '.join(f"{r['reference'][p]['error_pct']:+.3f} ({r['reference'][p]['lowest_point_error_pct']:+.3f})" for p in ('simple->mujoco', 'mujoco->simple') if p in r['reference'])
        flags = '; '.join(f'{p}: ' + ', '.join(r[p]['flags']) for p in pairs if p in r and r[p]['flags']) or '-'
        print(f"  {r['true']:.2f} | " + ' | '.join(cells) + f' | {ref} | {flags}')
    print('\nper fit: coarse lowest, single slides (median, smallest, largest error %), frictions below the noise cost on the 0.01 grid, best other minimum, cost at the fit / at the true friction, roughness %, seconds')
    for k, by in out['fits'].items():
        for p, e in by.items():
            sv, c, mu = np.array(e['single_values']), e['coarse'], float(k)
            s = c['second_minimum']
            print(f"  {mu:.2f} {p}: coarse {e['friction_coarse']:.2f}, singles {100 * (np.median(sv) / mu - 1):+.3f} ({100 * (sv.min() / mu - 1):+.3f} .. {100 * (sv.max() / mu - 1):+.3f}), below noise {c['below_noise']['lowest']:.2f}..{c['below_noise']['highest']:.2f} "
                  f"({'connected' if c['below_noise']['connected'] else 'in pieces'}), " + (f"other minimum at {s['friction']:.2f} (+{s['cost_minus_lowest']})" if s else 'no other minimum')
                  + f", cost {e.get('cost_at_fit')} / {e.get('cost_at_true')}, rough {e['roughness_pct']}, rows {e['rows']}, bounds {e['bounds']}, {e['seconds']} s")
    P = out['poses_stage']
    starts = json.dumps({k: v for k, v in out['start_states'].items() if k != 'slides'})
    print(f"\nposes: {P['generated']}, kernels {P['kernels']}, {P['seconds']} s; Isaac Sim {P['isaac']['settings']['isaac_sim']}, variant {P['isaac']['settings']['variant']}, requested {P['isaac']['settings']['requested']}, "
          f"{len(P['isaac']['against_the_three_simulator_comparison']['entries_that_differ'])} settings differ from the three-simulator comparison; start states: {starts}")
    print(f"fits: kernels {out['environment']['kernels']}, run {json.dumps(out['run'])}, timing {json.dumps(out['timing'])}, complete {out['complete']}, failed {out['failed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('poses', 'fits'))
    ap.add_argument('--out', default='')
    ap.add_argument('--poses', default='/sebtmp/crossfit_isaac_poses.json')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--journal', default=f'/sebtmp/crossfit_isaac_journal_{CF.KERNELS}.jsonl')
    a = ap.parse_args()
    if a.stage == 'poses':
        if not a.out:
            raise SystemExit('poses: --out FILE')
        make_poses(a.out)
    else:
        run_fits(a.poses, a.out or str(RESULT), a.workers, a.journal)


if __name__ == '__main__':
    main()
