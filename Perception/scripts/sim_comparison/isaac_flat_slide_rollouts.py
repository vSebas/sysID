"""Isaac Sim in the flat-slide rollout comparison of the simulation-only study (2026-12-10). Rollouts only: no fit, no figure.

The study (sim_only_study.py, stage A, group slide_real) runs the 19 start states of the stored white-paper fit, made flat, to the stop in every
simulator of mujoco_fit.py at frictions 0.2 / 0.35 / 0.5 / 0.7 / 1.0, same start state and friction, nothing fitted, and compares each simulator
with SIMPLE. This script runs that group once more with Isaac Sim as a third simulator, through the study's own function (sim_only_study.task_A:
start states, rollout call, measures) and its own summary (summarize_A), so the Isaac numbers are computed exactly as the stored MuJoCo ones:
  travel                     |xy(end) - xy(start)| of the box centre over the rollout (v0 / (mu g) + 0.6 s, every simulator at the time step of 1 ms)
  travel difference          travel(simulator) - travel(SIMPLE), in mm and in % of SIMPLE's travel
  stop position difference   |xy(end, simulator) - xy(end, SIMPLE)| in mm
  exact distance             v0^2 / (2 mu g): exact for a slide without spin; the 19 slides spin (see 'slides' in the output)
  per friction               the median, the smallest and the largest of the 19 slides
Beside the study's measures (kept apart in the output): the same differences with the positions read at each simulator's own stop (the study's
stop_time: the first time after which the box stays below 10 mm/s and 0.5 rad/s) instead of at the end of the rollout, what each simulator's box
still does after its stop, and the first-order effect of the time step on the distance, -mu g dt / v0 (a step that updates the speed first and
moves with the new speed stops v0 dt / 2 short of the exact distance). Group slide_pure (pure translation at 0.5 / 1.0 / 1.5 m/s, long axis
along or across the travel: there the exact distance holds) runs too.

Simulators: those of mujoco_fit.py, unchanged. Isaac Sim = its backend with the baseline PhysX settings (PHYSX['baseline']; ISAAC_VARIANT must
not be set), started as in the three-simulator runs (run_jedi.sh with ISAAC=1, four processors). Its settings as the stage and PhysX hold them
(mujoco_fit.describe: the record of the scene the rollouts run in) are compared with the record of the three-simulator comparison of 6 Dec
(three_way/numbers.json, run.backends.isaac.settings). Reproduction: every number of this run that the study stored (sim_only_study.json: A = its
container run of SIMPLE and MuJoCo, A_with_isaac = its host run of 9 Dec with Isaac Sim) is compared with it, slide by slide.

Run on Jedi (the host's sim_env; SIMPLE in its container and Isaac Sim in isaac_env as workers of mujoco_fit.py):
  cd /data/franka/sebasmp/sysID/Perception
  export ISAAC=1 ISAAC_CPUS=40-43 ISAAC_LOG=/data/franka/sebasmp/tmp/isaac_flat_slide_worker.log
  source <(head -n -1 scripts/sim_comparison/run_jedi.sh)
  nice -n 19 $D/sim_env/bin/python scripts/sim_comparison/isaac_flat_slide_rollouts.py [--kernel-check FILE]
The numeric kernels are those of run_jedi.sh (OPENBLAS_CORETYPE=Haswell in every process), as in the three-simulator runs and in the stored study:
with them SIMPLE and MuJoCo give the stored numbers digit for digit. With KERNELS=native (the kernels chosen by the CPU) the distances of SIMPLE
move by up to 0.01 mm per slide; rollouts only, so the crash of the Haswell kernels in the container (large matrix products) does not come up.
--test --out FILE: a check of this script with SIMPLE and MuJoCo only (run without ISAAC=1). --kernel-check FILE: such a file, made with
KERNELS=native, is compared with this run and the comparison kept in the output.
Writes results/tests/sim_comparison/isaac_flat_slide_rollouts.json only. Isaac Sim itself keeps its caches under /data/franka/sebasmp/isaac_home
and prints to ISAAC_LOG; udocker and Isaac Sim leave scratch files in /data/franka/sebasmp/tmp.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
import time
import traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import sim_only_study as SO   # noqa: E402  the study: start states, rollout call, measures, summary
M = SO.M                      # mujoco_fit.py: the simulators

OUT = Path('results/tests/sim_comparison')
RESULT, STORED, THREE_WAY = OUT / 'isaac_flat_slide_rollouts.json', OUT / 'sim_only_study.json', OUT / 'three_way' / 'numbers.json'
GROUPS = ('slide_real', 'slide_pure')
KEYS = ('stop_position_difference_mm', 'travel_difference_pct', 'travel_difference_mm', 'stop_position_difference_pct_of_travel', 'rotation_end_deg')
KEEP = []   # the series of every rollout of the task in hand, in the order task_A asks for them


def kept_rollout(sim, cfg, mu, st, duration, velocities=False):
    """The study's rollout call, with the returned series kept for the measures at the stop (task_A itself keeps only its own measures)."""
    series = STUDY_ROLLOUT(sim, cfg, mu, st, duration, velocities)
    KEEP.append((sim, series))
    return series


STUDY_ROLLOUT, SO.rollout = SO.rollout, kept_rollout


def mmm(x, nd=3):
    x = np.asarray(list(x), float)
    return dict(median=round(float(np.median(x)), nd), min=round(float(x.min()), nd), max=round(float(x.max()), nd))


def at_stop(times, qs, vs, study_stop_time):
    """The study's stop as a row of the series, the distance travelled up to it and what the box does after it (mm, mm/s, degrees)."""
    moving = np.flatnonzero((np.linalg.norm(vs[:, :3], axis=1) > 0.01) | (np.linalg.norm(vs[:, 3:], axis=1) > 0.5))
    k = int(moving[-1]) + 1 if len(moving) else 0
    stopped = k < len(times)
    k = min(k, len(times) - 1)
    d, after = qs[k, :2] - qs[0, :2], qs[-1, :2] - qs[k, :2]
    length = float(np.linalg.norm(d))
    turn = (SO.R.from_quat(qs[-1, 3:7]) * SO.R.from_quat(qs[k, 3:7]).inv()).as_rotvec()
    return dict(stopped=bool(stopped), as_the_study=bool(float(times[k]) == study_stop_time if stopped else study_stop_time is None), stop_time_s=float(times[k]), xy=qs[k, :2].copy(),
                travel_mm=1000 * length, moved_after_mm=1000 * float(np.linalg.norm(after)), moved_after_along_the_travel_mm=(1000 * float(after @ d) / length if length > 0 else 0.0),
                turned_after_deg=float(np.degrees(np.linalg.norm(turn))), speed_at_the_stop_mm_s=1000 * float(np.linalg.norm(vs[k, :3])), speed_at_the_end_mm_s=1000 * float(np.linalg.norm(vs[-1, :3])),
                fastest_after_mm_s=1000 * float(np.linalg.norm(vs[k:, :3], axis=1).max()), height_at_the_end_minus_start_mm=1000 * float(qs[-1, 2] - qs[0, 2]))


def run_group(group, mu, sims):
    """One task of the study's stage A (its record per slide, as its journal holds it) and, per slide and simulator, the measures at the stop."""
    KEEP.clear()
    t0 = time.time()
    items = SO.plain(SO.task_A(group, mu))
    if [s for s, _ in KEEP] != sims * len(items):
        raise RuntimeError('task_A asked for other rollouts than one per slide and simulator, in the order of the simulators')
    stops = []
    for i, it in enumerate(items):
        e = {}
        for j, sim in enumerate(sims):
            times, qs, vs = KEEP[i * len(sims) + j][1]
            if abs(1000 * float(np.linalg.norm(qs[-1, :2] - qs[0, :2])) - it['sims'][sim]['travel_mm']) > 6e-4:
                raise RuntimeError('the kept series are not those of the records')
            e[sim] = at_stop(times, qs, vs, it['sims'][sim]['stop_time_s'])
        stops.append(e)
    KEEP.clear()
    return dict(kind='A', args=dict(group=group, mu=mu), result=items, seconds=round(time.time() - t0, 2)), stops


def stop_measures(items, stops, sims):
    """Per simulator: the differences from SIMPLE with the positions read at each simulator's own stop, and what its box does after the stop."""
    out = dict(vs_simple={}, after_the_stop={}, travel_minus_exact_pct={})
    for sim in sims:
        s = [e[sim] for e in stops]
        out['after_the_stop'][sim] = dict(
            slides_stopped=int(sum(x['stopped'] for x in s)), stop_as_the_study=int(sum(x['as_the_study'] for x in s)), moved_mm=mmm(x['moved_after_mm'] for x in s),
            moved_along_the_travel_mm=mmm(x['moved_after_along_the_travel_mm'] for x in s), moved_along_the_travel_pct_of_travel=mmm(100 * x['moved_after_along_the_travel_mm'] / x['travel_mm'] for x in s),
            turned_deg=mmm(x['turned_after_deg'] for x in s), speed_at_the_stop_mm_s=mmm(x['speed_at_the_stop_mm_s'] for x in s), speed_at_the_end_mm_s=mmm(x['speed_at_the_end_mm_s'] for x in s),
            fastest_after_the_stop_mm_s=mmm(x['fastest_after_mm_s'] for x in s), height_at_the_end_minus_start_mm=mmm(x['height_at_the_end_minus_start_mm'] for x in s),
            stop_time_minus_exact_ms=mmm((1000 * (x['stop_time_s'] - it['sims'][sim]['closed_form_stop_time_s']) for x, it in zip(s, items)), 1))
        out['travel_minus_exact_pct'][sim] = mmm(100 * (x['travel_mm'] - it['sims'][sim]['closed_form_mm']) / it['sims'][sim]['closed_form_mm'] for x, it in zip(s, items))
        if sim != 'simple':
            b = [e['simple'] for e in stops]
            out['vs_simple'][sim] = dict(travel_difference_mm=mmm(x['travel_mm'] - y['travel_mm'] for x, y in zip(s, b)), travel_difference_pct=mmm(100 * (x['travel_mm'] - y['travel_mm']) / y['travel_mm'] for x, y in zip(s, b)),
                                         stop_position_difference_mm=mmm(1000 * float(np.linalg.norm(x['xy'] - y['xy'])) for x, y in zip(s, b)),
                                         stop_time_difference_ms=mmm((1000 * (x['stop_time_s'] - y['stop_time_s']) for x, y in zip(s, b)), 1))
    out['per_slide'] = [dict(name=it['name'], **{sim: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e[sim].items() if k != 'xy'} for sim in sims}) for it, e in zip(items, stops)]
    return out


def against_stored(A, stored, sims):
    """This run against one stored summary of the study (the same structure): per slide the travel of every simulator both have and its
    differences from SIMPLE (the largest disagreement of each, in the unit of the quantity), and per friction the stored and the present medians."""
    both = [s for s in sims if s in next(iter(stored['slide_real'].values()))['per_throw'][0]['travel_mm']]
    worst, medians = {}, {}

    def note(k, a, b):
        worst[k] = max(worst.get(k, 0.0), abs(a - b))

    for mu, now in A['slide_real'].items():
        old = stored['slide_real'][mu]
        by = {p['name']: p for p in old['per_throw']}
        if sorted(by) != sorted(p['name'] for p in now['per_throw']):
            raise RuntimeError('the stored study has other slides than this run')
        for p in now['per_throw']:
            q = by[p['name']]
            for s in both:
                note(f'travel_mm {s}', p['travel_mm'][s], q['travel_mm'][s])
                if s != 'simple':
                    for k in KEYS:
                        note(f'{k} {s} minus simple', p['vs_simple'][s][k], q['vs_simple'][s][k])
        medians[mu] = {f'{s}_minus_simple': {k: dict(stored=old['vs_simple'][s][k]['median'], now=now['vs_simple'][s][k]['median']) for k in KEYS[:2]} for s in both if s != 'simple'}
        medians[mu]['travel_minus_exact_pct'] = {s: dict(stored=old['travel_minus_closed_form_pct'][s]['median'], now=now['travel_minus_closed_form_pct'][s]['median']) for s in both}
    for mu, now in A['slide_pure'].items():
        by = {p['name']: p for p in stored['slide_pure'][mu]}
        for p in now:
            for s in both:
                note(f'pure translation travel_mm {s}', p['per_simulator'][s]['travel_mm'], by[p['name']]['per_simulator'][s]['travel_mm'])
    return dict(simulators=both, identical=bool(all(v == 0 for v in worst.values())), largest_disagreement_per_slide={k: round(v, 4) for k, v in sorted(worst.items())}, medians=medians)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RESULT))
    ap.add_argument('--test', action='store_true', help='a check of this script with SIMPLE and MuJoCo only (no Isaac Sim); needs another --out')
    ap.add_argument('--kernel-check', default='', help='the output of a --test run with other numeric kernels (KERNELS=native), to compare with this run')
    a = ap.parse_args()
    sims = list(M.SIMS)
    if sims[:2] != ['simple', 'mujoco'] or 'simple' not in M.REMOTE:
        raise SystemExit('needs SIMPLE (as a worker) and MuJoCo: run with the environment of run_jedi.sh (see the top of this file)')
    if ('isaac' in sims) == a.test or (a.test and Path(a.out).resolve() == RESULT.resolve()):
        raise SystemExit('with ISAAC=1 for the run; without it, with --test and another --out, for a check of this script')
    if M.OPTIONS:
        raise SystemExit(f'ISAAC_VARIANT is set ({M.OPTIONS}): this comparison uses the baseline PhysX settings')
    others = [s for s in sims if s != 'simple']
    t0 = time.time()
    cfg = SO.cfg_for('box')
    dt = float(cfg['dt'])
    settings = M.describe('isaac', cfg) if 'isaac' in sims else None   # starts Isaac Sim and sets the scene up; fails here if it cannot start
    if settings:
        print(f"Isaac Sim {settings.get('isaac_sim')} started and set up, {time.time() - t0:.0f} s", flush=True)
    recs, stops = [], {}
    for group in GROUPS:
        for mu in SO.MUS:
            rec, st = run_group(group, mu, sims)
            recs.append(rec)
            stops[(group, mu)] = st
            print(f"{group} friction {mu}: {len(rec['result'])} slides x {len(sims)} simulators, {rec['seconds']} s", flush=True)
    A = {k: v for k, v in SO.summarize_A(recs).items() if k in GROUPS}
    by = {(r['args']['group'], r['args']['mu']): r['result'] for r in recs}
    S = {str(mu): stop_measures(by[('slide_real', mu)], stops[('slide_real', mu)], sims) for mu in SO.MUS}
    real, pure_items = SO.a_items('slide_real'), SO.a_items('slide_pure')

    def step_term(mu, v0):   # % of the exact distance
        return -100 * mu * SO.G * dt / v0

    table = []
    for mu in SO.MUS:
        s_, r_ = A['slide_real'][str(mu)], S[str(mu)]
        row = dict(friction=mu, slides=s_['throws'], travel_simple_mm=s_['travel_mm_simple'])
        for x in others:
            row[f'{x}_minus_simple'] = {k: s_['vs_simple'][x][k] for k in KEYS}
        row['travel_minus_exact_pct'] = {x: {k: s_['travel_minus_closed_form_pct'][x][k] for k in ('median', 'min', 'max')} for x in sims}
        row['time_step_term_pct'] = mmm(step_term(mu, it['v0']) for it in real)
        row['read_at_the_stop'] = dict({f'{x}_minus_simple': r_['vs_simple'][x] for x in others}, travel_minus_exact_pct=r_['travel_minus_exact_pct'])
        row['after_the_stop'] = r_['after_the_stop']
        table.append(row)
    pure = {}
    for mu in SO.MUS:
        if [p['name'] for p in A['slide_pure'][str(mu)]] != [it['name'] for it in pure_items]:
            raise RuntimeError('the pure translations are not in the order of a_items')
        cases = [dict(name=p['name'], speed_m_s=it['v0'], time_step_term_pct=round(step_term(mu, it['v0']), 3), travel_minus_exact_pct={x: p['per_simulator'][x]['travel_minus_closed_form_pct'] for x in sims})
                 for p, it in zip(A['slide_pure'][str(mu)], pure_items)]
        pure[str(mu)] = dict(median={x: round(float(np.median([c['travel_minus_exact_pct'][x] for c in cases])), 3) for x in sims}, time_step_term_pct_median=round(float(np.median([c['time_step_term_pct'] for c in cases])), 3),
                             minus_time_step_term_largest={x: round(float(max(abs(c['travel_minus_exact_pct'][x] - c['time_step_term_pct']) for c in cases)), 3) for x in sims}, cases=cases)
    stored = json.loads(STORED.read_text())
    others_runs = {'A': ('sim_only_study.json A (the container run of SIMPLE and MuJoCo)', stored['A']), 'A_with_isaac': ('sim_only_study.json A_with_isaac (the host run of 9 Dec with Isaac Sim)', stored['A_with_isaac'])}
    if a.kernel_check:
        other = json.loads(Path(a.kernel_check).read_text())
        others_runs['other_kernels'] = (f"this script with SIMPLE and MuJoCo only and the numeric kernels {other['environment']['openblas_coretype']} (--test, {other['generated']}); this run: {os.environ.get('OPENBLAS_CORETYPE') or 'by the CPU'}", other)
    compared = {}
    for k, (label, run) in others_runs.items():
        try:
            compared[k] = dict(stored=label, **against_stored(A, run, sims))
        except Exception:
            compared[k] = dict(stored=label, error=traceback.format_exc())
    isaac = None
    if settings:
        three = json.loads(THREE_WAY.read_text())['run']['backends']['isaac']
        isaac = dict(settings=settings, scene='one scene per (PhysX variant, box, time step, gravity): the record is of the scene every rollout of this run ran in; the friction is checked in PhysX after every change',
                     against_the_three_simulator_comparison=dict(record='three_way/numbers.json run.backends.isaac.settings (2026-12-06)', worker_then=three.get('worker'),
                                                                 entries_that_differ=settings_that_differ(settings, three['settings'])))
    out = dict(
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'), script='scripts/sim_comparison/isaac_flat_slide_rollouts.py', seconds=round(time.time() - t0, 1), simulators=sims,
        what='The flat-slide rollouts of the simulation-only study (stage A; slide_real: the 19 white-paper start states made flat; slide_pure: pure translation) with Isaac Sim as a third simulator. The rollouts and their '
             'measures by sim_only_study.task_A, the summary by summarize_A. Differences are simulator minus SIMPLE; per friction the median, the smallest and the largest of the slides.',
        measures=dict(rollout='v0 / (mu g) + 0.6 s at the time step of the fit config, one row per step, every simulator', travel='|xy(end) - xy(start)| of the box centre over the rollout',
                      travel_difference='travel(simulator) - travel(SIMPLE), mm and % of the travel of SIMPLE', stop_position_difference='|xy(end, simulator) - xy(end, SIMPLE)|, mm',
                      rotation_end='the angle between the two orientations at the end, degrees', travel_minus_exact='travel against v0^2 / (2 mu g), %; exact for a slide without spin (slide_pure), not for the 19 slides, which spin',
                      time_step_term='-100 mu g dt / v0, % of the exact distance: what a step that updates the speed first and then moves with the new speed loses (v0 dt / 2), when v0 / (mu g dt) is a whole number of steps',
                      read_at_the_stop="the same with the positions at each simulator's own stop: the first time after which the box stays below 10 mm/s and 0.5 rad/s (sim_only_study.stop_time)",
                      after_the_stop='from that stop to the end of the rollout: the distance the box centre still moves (and its part along the travel), its turn, its speed at the end'),
        settings=dict(dt=dt, gravity_m_s2=SO.G, box=cfg['box'], frictions=SO.MUS, start_states='sim_only_study.real_starts(): results/friction/fits/first_pass/eki/summary.json (white paper, left camera) made flat: z = half the '
                      'thickness, rotation about z only, in-plane velocity and yaw rate kept', simple='scripts/video_sysid.py rollout: ADMM max_iter 1000, precision 1e-6, up to 4 contact points of the box face',
                      mujoco_contact=M.VARIANTS['baseline'], mujoco_options='implicitfast, Newton', physx_requested=M.PHYSX['baseline'] if settings else None),
        environment=dict(script=M.environment('mujoco'), workers={n: dict(environment=w.environment, command=w.command) for n, w in M.REMOTE.items()}, openblas_coretype=os.environ.get('OPENBLAS_CORETYPE') or 'by the CPU'),
        isaac=isaac, slides=[dict(name=it['name'], speed_m_s=round(it['v0'], 4), yaw_rate_rad_s=round(float(it['start']['angular_velocity'][2]), 4)) for it in real],
        table=table, pure_translation=pure, against_the_stored_study=compared, slide_real=A['slide_real'], slide_real_at_the_stop={mu: s['per_slide'] for mu, s in S.items()}, slide_pure=A['slide_pure'],
        task_seconds={f"{r['args']['group']} {r['args']['mu']}": r['seconds'] for r in recs})
    Path(a.out).write_text(json.dumps(SO.plain(out), indent=1, allow_nan=False))

    # ---- what the report needs
    def med(d):
        return f"{d['median']:7.3f}"

    print('\nthe 19 slides, medians. friction | per simulator minus SIMPLE: stop position mm, travel % (smallest .. largest) | travel minus exact %: ' + ', '.join(sims) + ' | time-step term %')
    for r in table:
        cells = []
        for x in others:
            v = r[f'{x}_minus_simple']
            cells.append(f"{x}: {med(v['stop_position_difference_mm'])} {med(v['travel_difference_pct'])} ({v['travel_difference_pct']['min']:+.3f} .. {v['travel_difference_pct']['max']:+.3f})")
        print(f"{r['friction']:5.2f} | " + ' | '.join(cells) + ' | ' + ' '.join(med(r['travel_minus_exact_pct'][x]) for x in sims) + f" | {med(r['time_step_term_pct'])}")
    print('\nstop position difference mm, smallest .. largest; rotation at the end against SIMPLE in degrees, median (largest)')
    for r in table:
        cells = []
        for x in others:
            v = r[f'{x}_minus_simple']
            cells.append(f"{x}: {v['stop_position_difference_mm']['min']:.3f} .. {v['stop_position_difference_mm']['max']:.3f}; {v['rotation_end_deg']['median']:.3f} ({v['rotation_end_deg']['max']:.3f})")
        print(f"{r['friction']:5.2f} | " + ' | '.join(cells))
    print("\nread at each simulator's own stop. friction | per simulator minus SIMPLE: stop position mm, travel %, stop time ms (medians) | after the stop, per simulator: "
          'moved along the travel mm median (moved mm largest), speed at the end mm/s largest, slides stopped, stops as the study')
    for r in table:
        s, z = r['read_at_the_stop'], r['after_the_stop']
        cells = [f"{x}: {med(s[f'{x}_minus_simple']['stop_position_difference_mm'])} {med(s[f'{x}_minus_simple']['travel_difference_pct'])} {s[f'{x}_minus_simple']['stop_time_difference_ms']['median']:+.1f}" for x in others]
        after = [f"{x}: {z[x]['moved_along_the_travel_mm']['median']:+.4f} ({z[x]['moved_mm']['max']:.4f}), {z[x]['speed_at_the_end_mm_s']['max']:.4f}, {z[x]['slides_stopped']}, {z[x]['stop_as_the_study']}" for x in sims]
        print(f"{r['friction']:5.2f} | " + ' | '.join(cells) + ' | ' + ' | '.join(after))
    print('\nat the stop: travel minus exact %, medians (' + ', '.join(sims) + '); height at the end minus start mm, median per simulator; stop time minus v0 / (mu g) in ms, median per simulator')
    for r in table:
        s, z = r['read_at_the_stop'], r['after_the_stop']
        print(f"{r['friction']:5.2f} | " + ' '.join(med(s['travel_minus_exact_pct'][x]) for x in sims) + ' | ' + ' '.join(f"{z[x]['height_at_the_end_minus_start_mm']['median']:+.4f}" for x in sims)
              + ' | ' + ' '.join(f"{z[x]['stop_time_minus_exact_ms']['median']:+.1f}" for x in sims))
    print('\npure translation, travel minus exact %: median of the six cases per simulator | time-step term median | largest distance of a case from its time-step term per simulator')
    for mu, p in pure.items():
        print(f"{float(mu):5.2f} | " + ' '.join(f"{x} {p['median'][x]:+.3f}" for x in sims) + f" | {p['time_step_term_pct_median']:+.3f} | " + ' '.join(f"{x} {p['minus_time_step_term_largest'][x]:.3f}" for x in sims))
    for k, v in compared.items():
        if 'error' in v:
            print(f"\nagainst {v['stored']}: FAILED\n{v['error']}")
            continue
        print(f"\nagainst {v['stored']} ({', '.join(v['simulators'])}): identical {v['identical']}; disagreements per slide: " + ('; '.join(f'{q} {d}' for q, d in v['largest_disagreement_per_slide'].items() if d) or 'none'))
        for mu, m in v['medians'].items():
            parts = [name + ': ' + ', '.join(f"{q} {d['stored']} / {d['now']}" for q, d in x.items()) for name, x in m.items()]
            print(f'  {mu}: ' + '; '.join(parts))
    if isaac:
        d = isaac['against_the_three_simulator_comparison']['entries_that_differ']
        print(f"\nIsaac Sim settings against the three-simulator comparison of 6 Dec: {len(d)} entries differ {json.dumps(d)[:2000] if d else ''}")
        print(f"requested {M.PHYSX['baseline']}; variant {settings.get('variant')}; threads: " + ', '.join(f'{k} {settings.get(k)}' for k in ('physx_threads_setting', 'processors_allowed', 'task_threads_setting', 'tbb_threads_setting'))
              + f"; start {settings.get('start_seconds')} s, set-up {settings.get('setup_seconds')} s")
    print(f"written {a.out} ({time.time() - t0:.0f} s)")


if __name__ == '__main__':
    main()
