"""Test (2026-12-08): the white-paper throws simulated from the hand-free release, through the flight and the landing, to the stop, in every
simulator of mujoco_fit.py, next to the slide-only fit of the same throws. Friction only, on a grid; cost and box as in mujoco_fit.py.
Observations: results/tests/kandukuri_ekf/data.json (table frame; 'whole' = from the release, 'slide' = the fit window).
Release state: position and velocity from a gravity parabola through the rows in the air (at least two), orientation of the first row,
constant spin fitted to the rows in the air (rough). Fit over all throws = the sum of the throws' cost curves. Validation: every throw held
out in turn, friction from the cost curves of the others, the held-out throw simulated from its start state; error at its last observed row.
Run: source <(head -n -1 scripts/sim_comparison/run_jedi.sh); $D/sim_env/bin/python scripts/sim_comparison/whole_throw_test.py"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, 'scripts/sim_comparison')
import mujoco_fit as M

D = json.load(open('results/tests/kandukuri_ekf/data.json'))
MUS = np.round(np.arange(0.10, 0.7001, 0.01), 3)
BIG = 1e9


def minimum(costs):
    i = int(np.argmin(costs))
    if 0 < i < len(MUS) - 1:
        y0, y1, y2 = costs[i - 1], costs[i], costs[i + 1]
        if y0 - 2 * y1 + y2 > 0 and max(y0, y2) < BIG:
            return float(MUS[i] + 0.005 * (y0 - y2) / (y0 - 2 * y1 + y2))
    return float(MUS[i])


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=round(float(np.median(x)), 4), mean=round(float(np.mean(x)), 4), sd=round(float(np.std(x, ddof=1)), 4), min=round(float(x.min()), 4), max=round(float(x.max()), 4))


out = dict(friction_grid=MUS.tolist(), cameras={})
for cam in ('right',):
    cfg = M.VS.load_config(str(M.FRICTION / 'configs' / f"{D['cameras'][cam]['fit']}_eki.yaml"))
    g, w = float(cfg['gravity_m_s2']), cfg['observation_weights']
    by = {}
    for s in D['sequences']:
        if s['camera'] == cam:
            by.setdefault(s['throw'], {})[s['kind']] = s
    data, skipped = {'slide': [], 'whole': []}, []
    for name, seqs in by.items():
        if 'whole' not in seqs or 'slide' not in seqs:
            skipped.append((name, 'no whole or slide sequence')); continue
        items = {}
        for kind, s in seqs.items():
            ok = np.array(s['ok'], bool)
            t, p, q, ph = np.array(s['t'])[ok], np.array(s['p'])[ok], np.array(s['q'])[ok], np.array(s['phase'])[ok]
            if kind == 'slide':
                st, n_air, d_slide = {k: np.array(v, float) for k, v in s['start'].items()}, 0, float(np.linalg.norm(p[-1, :2] - p[0, :2]))
            else:
                ia = np.flatnonzero(ph == 'air')
                dup = [j for j, k in zip(ia[1:], ia[:-1]) if t[j] - t[k] < 0.005]   # the same picture held for two frames
                if dup:
                    keep0 = np.ones(len(t), bool); keep0[dup] = False
                    t, p, q, ph = t[keep0], p[keep0], q[keep0], ph[keep0]
                a = ph == 'air'
                n_air = int(a.sum())
                if n_air < 2:
                    items = None; skipped.append((name, f'{n_air} rows in the air')); break
                ta, pa = t[a], p[a]
                A = np.c_[np.ones(n_air), ta]
                cx, cy, cz = (np.linalg.lstsq(A, y, rcond=None)[0] for y in (pa[:, 0], pa[:, 1], pa[:, 2] + 0.5 * g * ta ** 2))
                rv = (R.from_quat(q[a]) * R.from_quat(q[a][0]).inv()).as_rotvec()
                tr = ta - ta[0]
                spin = (tr[:, None] * rv).sum(0) / (tr ** 2).sum()
                t0 = ta[0]
                st = dict(position=np.array([cx[0] + cx[1] * t0, cy[0] + cy[1] * t0, cz[0] + cz[1] * t0 - 0.5 * g * t0 ** 2]), quaternion=q[a][0],
                          linear_velocity=np.array([cx[1], cy[1], cz[1] - g * t0]), angular_velocity=spin)
                keep = t >= t0
                t, p, q, ph = t[keep] - t0, p[keep], q[keep], ph[keep]
                sl = np.flatnonzero(ph == 'slide')
                d_slide = float(np.linalg.norm(p[-1, :2] - p[sl[0], :2])) if len(sl) else float('nan')
            items[kind] = dict(name=name, th=dict(times=t, positions=p, quaternions=q), st=st, phase=ph, n_air=n_air, slide_distance=d_slide,
                               total_distance=float(np.linalg.norm(p[-1, :2] - p[0, :2])))
        if items:
            for kind in items:
                data[kind].append(items[kind])
    rec = out['cameras'][cam] = dict(throws=[x['name'] for x in data['whole']], skipped=skipped, rows_in_the_air=[x['n_air'] for x in data['whole']], kinds={})
    print(cam, 'throws used', len(data['whole']), 'skipped', skipped, 'rows in the air', rec['rows_in_the_air'], flush=True)
    for kind, items in data.items():
        rk = rec['kinds'][kind] = {}
        starts, durs = [x['st'] for x in items], [float(x['th']['times'][-1]) for x in items]
        for sim, V in M.SIMS.items():
            C = np.full((len(items), len(MUS)), BIG)
            E = np.full((len(items), len(MUS), 3), np.nan)
            P = {}
            for j, mu in enumerate(MUS):
                try:
                    series = V.rollouts(cfg, float(mu), starts, durs)
                except Exception as e:
                    print('rollout failed', sim, kind, float(mu), str(e)[:120], flush=True); continue
                for i, (x, se) in enumerate(zip(items, series)):
                    res = M.throw_residuals(V, cfg, x['th'], x['st'], float(mu), se)
                    if res is None:
                        continue
                    C[i, j] = 0.5 * float(np.sum(res['dp'] ** 2) + np.sum(res['dr'] ** 2))
                    E[i, j] = (res['p'][-1] - x['th']['positions'][-1]) * 1000
                    P[i, j] = (res['dp'] * w['position_m'] * 1000, np.degrees(res['dr'] * w['rotation_rad']))
            joint = minimum(C.sum(0))
            per = [minimum(C[i]) for i in range(len(items))]
            jj = int(np.argmin(C.sum(0)))
            phases = {}
            for k in ('air', 'landing', 'slide', 'rest'):
                dp = [P[i, jj][0][x['phase'] == k] for i, x in enumerate(items) if (i, jj) in P]
                dr = [P[i, jj][1][x['phase'] == k] for i, x in enumerate(items) if (i, jj) in P]
                dp, dr = np.concatenate(dp), np.concatenate(dr)
                if len(dp):
                    phases[k] = dict(rows=int(len(dp)), position_rms_mm=round(float(np.sqrt((dp ** 2).sum(1).mean())), 2), position_median_mm=round(float(np.median(np.linalg.norm(dp, axis=1))), 2),
                                     rotation_median_deg=round(float(np.median(np.linalg.norm(dr, axis=1))), 2))
            loo = []
            for i, x in enumerate(items):
                mu_o = minimum(np.delete(C, i, 0).sum(0))
                med_o = float(np.median(np.delete(per, i)))
                row = dict(throw=x['name'], friction_joint_of_others=round(mu_o, 4), friction_median_of_others=round(med_o, 4), own_friction=round(per[i], 4), slide_distance_mm=round(1000 * x['slide_distance'], 1))
                for tag, m in (('joint', mu_o), ('median', med_o)):
                    e = np.array([np.interp(m, MUS, E[i, :, c]) for c in range(2)])
                    row[f'stop_error_mm_{tag}'] = round(float(np.linalg.norm(e)), 2)
                    row[f'stop_error_pct_of_slide_{tag}'] = round(100 * float(np.linalg.norm(e)) / (1000 * x['slide_distance']), 2)
                    row[f'stop_error_pct_of_total_{tag}'] = round(100 * float(np.linalg.norm(e)) / (1000 * x['total_distance']), 2)
                loo.append(row)
            summ = {k: round(float(np.nanmedian([r[k] for r in loo])), 2) for k in loo[0] if k.startswith('stop_error')}
            rk[sim] = dict(friction_all_throws=round(joint, 4), cost_all_throws=round(float(C.sum(0).min()), 1), per_throw=stats(per), per_throw_values=[round(v, 4) for v in per],
                           failed_rollouts=int((C >= BIG).sum()), residuals_by_phase_at_the_joint_friction=phases, leave_one_out_median=summ, leave_one_out=loo, cost_curve_all=[round(float(v), 1) for v in C.sum(0)])
            print(cam, kind, sim, 'friction all', round(joint, 4), 'per throw', stats(per), 'failed', int((C >= BIG).sum()), '\n    phases', phases, '\n    leave one out', summ, flush=True)
            json.dump(out, open('results/tests/sim_comparison/whole_throw_test_right.json', 'w'), indent=1)
