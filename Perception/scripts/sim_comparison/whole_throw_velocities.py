"""Velocities of one whole throw: the pipeline's local polynomial fits next to the slope of the smooth path.

The throw, the time axis and the phase boundaries are those of the week-9 figure whole_plots_v2 (/data/franka/sebasmp/tmp/w9_plot.py): white paper,
collection 232 run 16, throw 16 (clip hand_c232r16_row02485), time after the release, landing 108.7 ms and stop 483.9 ms of the smooth path.

Read (nothing is changed):
  results/tests/flight_pose_diagnosis/sheets_depth/whole_motion/wp_c232_r16_t16.csv   the poses whole_plots_v2 shows: per camera and row the box centre
      in the throw's table frame (x along the throw, z above the table; with the range shift) at the camera's own capture time (frame stamp plus the
      rolling-shutter row time), and the smooth path at the same times
  results/tests/flight_pose_diagnosis/numbers.json   whole_trajectory.per_throw[clip].continuous: the numbers of the smooth path
  results/tests/flight_pose_diagnosis/scratch/jedi_in/fric_oneform|fric_same/hand_c232r16_*   the clip folders of the run (review labels, capture
      times, registered poses): the inputs of the pipeline's rule
  results/friction/plan.json   the only velocities the pipeline stores: the start velocity of each fit window (v0_m_s, one row per throw and camera)

Velocities. The pipeline keeps its local-fit velocities in memory (series.postprocess; friction.build stores only the one at the start of the fit
window) and has none for the poses of this figure, so every point is computed here, with the pipeline's own functions (scripts/series.py, imported):
  phases     series.phases: the review labels of input.json (pre_release | flight | slide | rest). They are NOT the bands of the figure, which come
             from the smooth path.
  accepted   series.analyse + series.postprocess on the 20 throws of the run (plausibility against the run's resting table height)
  segments   series.segments: consecutive accepted samples of one camera in one phase without a capture gap of analysis.gap_ms or more
  fit        series.velocity: the first of analysis.velocity_fits ([[5, 2], [3, 1]]) that fits in the sample's segment; the window is centred on the
             sample where the segment allows and pushed inwards at its ends; no window crosses a segment
applied to the poses of the sheet at their own capture times (as friction.build does; the analyse stage itself fits against the frame stamps: printed).

Smooth path: its slope as w9_plot.py draws the path (flight: a straight line in x and a parabola in z through the model columns; slide: a parabola in
x at a constant height; then rest), checked against the stored numbers.

As run (2026-12-10): every pose accepted. The review labels put rows 2486-2490 in the flight (one five-sample window, -33 to 98 ms, gives every
velocity in the air and takes in the row before the release of the figure), rows 2491-2503 in the slide (its last windows run past the stop at
484 ms) and the rest from row 2504. Speed along the throw at the first slide frame: left 1.131 m/s against 1.166 on the smooth path, right 1.096
against 1.163; the stored start velocities of the friction plan (another series of poses) are 1.133 and 1.090 m/s.

Run in main/Perception with the host's python3:  nice -n 19 python3 scripts/sim_comparison/whole_throw_velocities.py [--no-figure] [--out FILE.png]
Writes results/tests/sim_comparison/whole_throw_velocities.png only.
"""
import sys
sys.dont_write_bytecode = True   # importing the pipeline's modules must leave no cache files in scripts/
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # main/Perception
sys.path.insert(0, str(ROOT / 'scripts'))
import series as SER   # noqa: E402  the pipeline's phases, plausibility, segments and local fits

CLIP, RUN = 'hand_c232r16_row02485', 'collection232/run16'
DIAG = ROOT / 'results/tests/flight_pose_diagnosis'
SHEET = DIAG / 'sheets_depth/whole_motion/wp_c232_r16_t16.csv'
NUMBERS = DIAG / 'numbers.json'
JEDI_IN, TREES = DIAG / 'scratch/jedi_in', ('fric_oneform', 'fric_same')
PLAN = ROOT / 'results/friction/plan.json'
OUT = ROOT / 'results/tests/sim_comparison'
VIEWS = ('left', 'right')
T_FIRST, T_END = -80.0, 640.0   # ms: the time axis of whole_plots_v2
BANDS = ('in the air', 'sliding', 'at rest')


def num(x):
    try:
        return float(x)
    except ValueError:
        return float('nan')


def sheet():
    """The poses of whole_plots_v2 per camera, in row order: clip index k, row, capture time and frame stamp after the release (s), position in the
    throw's table frame (m), the sheet's phase, the smooth path at the capture time (m) and its piece."""
    rows = [r for r in csv.DictReader(open(SHEET)) if r['has_pose'] == '1']
    S = {}
    for v in VIEWS:
        rs = [r for r in rows if r['camera'] == v]
        S[v] = dict(k=np.array([int(r['clip_index']) for r in rs]), row=np.array([int(r['row']) for r in rs]),
                    t=np.array([num(r['capture_ms_after_release']) for r in rs]) / 1e3, stamp=np.array([num(r['frame_stamp_ms_after_release']) for r in rs]) / 1e3,
                    X=np.array([[num(r[c]) for c in ('x_along_mm', 'y_across_mm', 'z_height_mm')] for r in rs]) / 1e3, phase=np.array([r['phase'] for r in rs]),
                    model=np.array([[num(r[c]) for c in ('model_x_along_mm', 'model_y_across_mm', 'model_z_height_mm')] for r in rs]) / 1e3,
                    piece=np.array([r['model_piece'] for r in rs]))
    return S


def smooth_path(S, c):
    """The slope of the smooth path (m/s) against the time after the release (ms), per piece, from the fits w9_plot.py draws through the model columns
    of the sheet (both cameras' rows): flight x order 1 and z order 2, slide x order 2 at a constant height. c = the stored numbers of the path
    (numbers.json): the landing and stop times (the phase boundaries of the figure) and the values the fits are checked against."""
    t = np.concatenate([S[v]['t'] for v in VIEWS]) * 1e3
    M = np.concatenate([S[v]['model'] for v in VIEWS]) * 1e3
    piece = np.concatenate([S[v]['piece'] for v in VIEWS])
    fl, sl = piece == 'flight', piece == 'slide'
    fx, fy, fz, sx = np.polyfit(t[fl], M[fl, 0], 1), np.polyfit(t[fl], M[fl, 1], 1), np.polyfit(t[fl], M[fl, 2], 2), np.polyfit(t[sl], M[sl, 0], 2)   # mm against ms: slopes in m/s
    T_LAND, T_STOP = round(c['landing_s'] * 1e3, 1), round(c['stop_s'] * 1e3, 1)
    d = np.array(c['stop_position_table_mm']) - np.array(c['landing_position_table_mm'])
    cos = float(d[0] / np.linalg.norm(d))   # the slide's heading against the throw's x axis
    pieces = {0: (lambda tt: np.full(np.shape(tt), fx[0]), lambda tt: np.maximum(2 * sx[0] * np.asarray(tt, float) + sx[1], 0.0)),
              2: (lambda tt: 2 * fz[0] * np.asarray(tt, float) + fz[1], lambda tt: np.zeros(np.shape(tt)))}
    check = [('flight, horizontal speed m/s', float(np.hypot(fx[0], fy[0])), c['landing_speed_horizontal_m_s']),
             ('flight, along the throw m/s', float(fx[0]), None),
             ('flight, vertical speed at the landing m/s', float(2 * fz[0] * c['landing_s'] * 1e3 + fz[1]), -c['landing_speed_vertical_m_s']),
             ('flight, vertical acceleration m/s2', float(2 * fz[0] * 1e3), -9.81),
             ('slide, speed along the throw at the landing m/s', float(2 * sx[0] * c['landing_s'] * 1e3 + sx[1]), c['slide_start_speed_m_s'] * cos),
             ('slide, deceleration along the throw m/s2', float(-2 * sx[0] * 1e3), c['deceleration_m_s2'] * cos),
             ('slide, stop ms', float(-sx[1] / (2 * sx[0])), c['stop_s'] * 1e3)]
    return dict(T_LAND=T_LAND, T_STOP=T_STOP, pieces=pieces, check=check, cos_slide=cos)


def path_value(P, col, t_ms):
    """The slope of the smooth path at one time after the release (ms); NaN before the release row (its two cameras' captures lie within 1 ms of 0)."""
    if t_ms < -1:
        return float('nan')
    return float(P['pieces'][col][0](t_ms)) if t_ms < P['T_LAND'] else float(P['pieces'][col][1](t_ms)) if t_ms < P['T_STOP'] else 0.0


def pipeline_clip():
    """The clip as the analyse stage sees it, by the pipeline's own functions on the poses of the whole-throw test: phases from the review labels,
    capture gaps, accepted samples (plausibility with the run's resting table height, over every throw of the run in the trees), the segments of
    the local fits and the analyse stage's own velocities (world frame, frame stamps). Nothing is written."""
    folders = {}
    for tree in TREES:
        for o in sorted((JEDI_IN / tree).glob('hand_c232r16_row*')):
            if (o / 'poses' / 'left_lag.npz').exists():
                folders.setdefault(o.name, o)
    clips = [SER.load_clip(dict(clip=name, folder=str(o), motion='hand throw', set=None, source=RUN)) for name, o in sorted(folders.items())]
    clips = SER.analyse([C for C in clips if C is not None])
    C = next(C for C in clips if C['rec']['clip'] == CLIP)
    SER.postprocess(C)
    return C, len(clips)


def window(seg, k):
    """The samples series.local_fit takes for sample k (the rule of series.velocity): (clip indices, [samples, order], place of k in them); None
    when the sample's segment is shorter than every window."""
    ks = np.flatnonzero(seg == seg[k])
    j = int(np.flatnonzero(ks == k)[0])
    for w, o in SER.A['velocity_fits']:
        if len(ks) >= w:
            lo = min(max(j - w // 2, 0), len(ks) - w)
            return ks[lo:lo + w], (w, o), j - lo
    return None


def local_fits(C, S):
    """Per camera, over the poses of the sheet: the pipeline's labels (phase, accepted, segment), the local-fit velocity in the throw's table frame
    at the capture times of the sheet (V; the figure) and with the frame stamps (V_stamp; the analyse stage's clock), the fit and its window, and
    the speed of the analyse stage's own fit on the same poses (world frame, frame stamps, no range shift)."""
    F = {}
    for v in VIEWS:
        m, s, n = C['methods'][f'FP-{v[0].upper()}'], S[v], C['n']
        if not (np.array_equal(s['k'], np.flatnonzero(m['ok'])) and np.array_equal(s['row'], C['rows'][s['k']])):
            raise SystemExit(f'{v}: the rows with a pose in the sheet are not those of the clip folder')
        if not np.allclose(np.diff(s['stamp']), np.diff(m['t'][s['k']]), atol=3e-5):
            raise SystemExit(f'{v}: the frame stamps of the sheet are not the capture times of the clip folder')
        t, stamp, X = np.full(n, np.nan), np.full(n, np.nan), np.full((n, 3), np.nan)
        t[s['k']], stamp[s['k']], X[s['k']] = s['t'], s['stamp'], s['X']
        seg = m['vseg']
        _, V, kind = SER.velocity(t, X, seg)
        _, Vs, _ = SER.velocity(stamp, X, seg)
        win = {}
        for k in s['k']:
            w = window(seg, k) if seg[k] >= 0 else None
            if (kind[k] or None) != (f'w{w[1][0]}o{w[1][1]}' if w else None):
                raise SystemExit(f'{v} row {C["rows"][k]}: the window worked out here is not the fit series.velocity made')
            if w:
                win[int(k)] = dict(rows=[int(C['rows'][w[0][0]]), int(C['rows'][w[0][-1]])], ms=[float(t[w[0][0]] * 1e3), float(t[w[0][-1]] * 1e3)], fit=w[1], place=w[2] + 1,
                                   phases=sorted({str(x) for x in s['phase'][np.isin(s['k'], w[0])]}))
        F[v] = dict(k=s['k'], row=s['row'], t=s['t'] * 1e3, sheet_phase=s['phase'], phase=C['phase'][s['k']], acc=m['acc'][s['k']], seg=seg[s['k']], kind=kind[s['k']],
                    V=V[s['k']], V_stamp=Vs[s['k']], speed_analyse=np.linalg.norm(m['vvel'][s['k']], axis=1), win=win,
                    gap_before_ms=np.r_[np.nan, np.diff(m['t'][s['k']]) * 1e3], impl={x: C['impl'][f'FP-{v[0].upper()}'][x][s['k']] for x in ('below', 'jump')})
    return F


def band(P, t_ms):
    return 'before the release' if t_ms < -1 else BANDS[0] if t_ms < P['T_LAND'] else BANDS[1] if t_ms < P['T_STOP'] else BANDS[2]


def report(F, P, C, n_clips, plan):
    A = SER.A
    print(f"clip {CLIP}: {C['n']} rows, {n_clips} throws of the run for the resting table height; analysis.velocity_fits {A['velocity_fits']}, gap_ms {A['gap_ms']}")
    print(f"review labels: flight rows {[int(C['rows'][k]) for k in range(C['n']) if C['phase'][k] == 'flight']}, slide rows "
          f"{[int(C['rows'][k]) for k in range(C['n']) if C['phase'][k] == 'slide']}, rest rows {[int(C['rows'][k]) for k in range(C['n']) if C['phase'][k] == 'rest']}")
    print(f"smooth path: landing {P['T_LAND']} ms, stop {P['T_STOP']} ms; its slope against the stored numbers:")
    for name, got, want in P['check']:
        print(f'    {name:52s} {got:9.4f}' + (f'   stored {want:9.4f}   difference {got - want:+.4f}' if want is not None else ''))
    for v in VIEWS:
        f = F[v]
        print(f'\n{v} camera   (speeds in m/s; along = along the throw, up = along the table normal)')
        print('   row     ms  band of the figure   pipeline phase  acc seg  fit    window rows   window ms        place   along  across      up | frame stamps: along      up | analyse |v|  here |v|')
        for i, k in enumerate(f['k']):
            w = f['win'].get(int(k))
            ws = f"{w['rows'][0]}-{w['rows'][1]}  {w['ms'][0]:7.1f} to {w['ms'][1]:6.1f}  {w['place']} of {w['fit'][0]}" if w else '-' * 37
            vv = '  '.join(f'{x:6.3f}' for x in f['V'][i]) if w else ' ' * 22
            vs = f"{f['V_stamp'][i][0]:6.3f}  {f['V_stamp'][i][2]:6.3f} | {f['speed_analyse'][i]:6.3f}  {np.linalg.norm(f['V_stamp'][i]):6.3f}" if w else ''
            flags = ''.join(x[0] for x in ('below', 'jump') if f['impl'][x][i])
            print(f"  {f['row'][i]}  {f['t'][i]:6.1f}  {band(P, f['t'][i]):18s}  {str(f['phase'][i]):12s}  {int(f['acc'][i])}{flags:2s} {f['seg'][i]:3d}  {str(f['kind'][i]) or 'none':5s}  {ws}  {vv} | {vs}")
        ok = np.isfinite(f['V'][:, 0])
        d = f['V'][ok] - f['V_stamp'][ok]
        print(f"  capture times against frame stamps: along {np.abs(d[:, 0]).max():.3f} m/s at most (median {np.median(np.abs(d[:, 0])):.3f}), up {np.abs(d[:, 2]).max():.3f} at most; "
              f"the analyse stage's own |v| against |v| with the frame stamps here: {np.abs(f['speed_analyse'][ok] - np.linalg.norm(f['V_stamp'][ok], axis=1)).max():.3f} m/s at most")
        print(f"  largest capture gap between successive poses {np.nanmax(f['gap_before_ms']):.1f} ms; samples without a velocity: "
              f"{[(int(r), round(float(t_), 1)) for r, t_, o in zip(f['row'], f['t'], ok) if not o]}")
    print('\nfirst and last sample of each band of the figure (window, place of the sample in it, speed along the throw / up, m/s; path = the smooth path there)')
    for v in VIEWS:
        f = F[v]
        for b in BANDS:
            ii = [i for i in range(len(f['t'])) if band(P, f['t'][i]) == b and f['t'][i] <= T_END]
            for which, i in ((('first', ii[0]), ('last', ii[-1])) if ii else ()):
                w = f['win'].get(int(f['k'][i]))
                if w is None:
                    print(f"  {v:5s} {b:10s} {which:5s} row {f['row'][i]} at {f['t'][i]:6.1f} ms: no velocity (segment of {int((f['seg'] == f['seg'][i]).sum()) if f['seg'][i] >= 0 else 0} sample(s))")
                    continue
                print(f"  {v:5s} {b:10s} {which:5s} row {f['row'][i]} at {f['t'][i]:6.1f} ms: {w['fit'][0]} samples order {w['fit'][1]}, rows {w['rows'][0]}-{w['rows'][1]} = {w['ms'][0]:.1f} to {w['ms'][1]:.1f} ms "
                      f"(sample {w['place']} of {w['fit'][0]}; pipeline phase {f['phase'][i]}; sheet phases in the window {w['phases']}): along {f['V'][i][0]:.3f} (path {path_value(P, 0, f['t'][i]):.3f}), "
                      f"up {f['V'][i][2]:.3f} (path {path_value(P, 2, f['t'][i]):.3f})")
    print('\nthe first slide frame (first sample after the landing): local fit against the smooth path, and what the pipeline stores')
    for v in VIEWS:
        f = F[v]
        i = next(i for i in range(len(f['t'])) if f['t'][i] >= P['T_LAND'])
        st = next(th for th in plan['variants'][f'corr_{v}']['throws'] if th['clip'] == CLIP)
        print(f"  {v:5s} row {f['row'][i]} at {f['t'][i]:.1f} ms: local fit along {f['V'][i][0]:.3f} m/s (horizontal {np.hypot(*f['V'][i][:2]):.3f}, up {f['V'][i][2]:+.3f}); smooth path along "
              f"{path_value(P, 0, f['t'][i]):.3f}; difference {f['V'][i][0] - path_value(P, 0, f['t'][i]):+.3f} m/s = {100 * (f['V'][i][0] / path_value(P, 0, f['t'][i]) - 1):+.1f} %. "
              f"Stored (results/friction/plan.json corr_{v}, row {st['start_row']}, the series of the stored fits): horizontal {st['speed0_m_s']:.3f}, up {st['v0_m_s'][2]:+.3f}")
    print('\nthe labelled flight (one window for all of its samples) and the landing as the points show it')
    for v in VIEWS:
        f = F[v]
        fl = [i for i in range(len(f['t'])) if f['phase'][i] == 'flight' and np.isfinite(f['V'][i][0])]
        acc = (f['V'][fl[-1]] - f['V'][fl[0]]) / (f['t'][fl[-1]] - f['t'][fl[0]]) * 1e3
        air = [i for i in fl if f['t'][i] >= -1]
        i1 = next(i for i in range(len(f['t'])) if f['t'][i] >= P['T_LAND'])
        print(f"  {v:5s} fitted acceleration along the throw {acc[0]:+.2f} m/s2 (smooth path 0), up {acc[2]:+.2f} m/s2 (smooth path -9.81); mean of the {len(air)} samples in the air: along "
              f"{np.mean([f['V'][i][0] for i in air]):.3f} m/s (smooth path {path_value(P, 0, 50.0):.3f}); last sample in the air minus first of the slide: "
              f"{f['V'][fl[-1]][0] - f['V'][i1][0]:.3f} m/s (smooth path: {path_value(P, 0, 50.0) - float(P['pieces'][0][1](P['T_LAND'])):.3f} lost at the landing)")
    print('\nscatter of the local fit about the smooth path, speed along the throw (m/s), per band of the figure:')
    for v in VIEWS:
        f = F[v]
        for b in BANDS:
            r = np.array([f['V'][i][0] - path_value(P, 0, f['t'][i]) for i in range(len(f['t'])) if band(P, f['t'][i]) == b and f['t'][i] <= T_END and np.isfinite(f['V'][i][0])])
            u = np.array([f['V'][i][2] - path_value(P, 2, f['t'][i]) for i in range(len(f['t'])) if band(P, f['t'][i]) == b and f['t'][i] <= T_END and np.isfinite(f['V'][i][0])])
            print(f"  {v:5s} {b:10s} {len(r)} samples: along mean {r.mean():+.3f}, rms {np.sqrt((r ** 2).mean()):.3f}, largest {np.abs(r).max():.3f}; up mean {u.mean():+.3f}, rms {np.sqrt((u ** 2).mean()):.3f}, largest {np.abs(u).max():.3f}")


def figure(F, P, path):
    """Two panels in the look of whole_plots_v2 (w9_plot.py: colours, markers, bands with their labels, fonts, no top and right spines); prints a
    check of the texts (outside the figure, on top of each other) and of the room between the band labels and the marks."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    BLUE, PINK, INK, SOFT = '#1f77d0', '#e0559b', '#111111', '#666666'
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
    FW, FH, DPI = 9.0, 3.3, 200
    AW, AH, BOTTOM, LEFTS = 3.70, 1.73, 1.18, (0.66, 0.66 + 3.70 + 0.80)   # inches
    HEAD, FOOT, MS = 0.42, 0.14, 7.0   # room above the highest and below the lowest mark (inches); marker size as whole_plots_v2
    T_LAND, T_STOP = P['T_LAND'], P['T_STOP']
    fig = plt.figure(figsize=(FW, FH), dpi=DPI)
    axes = [fig.add_axes([x0 / FW, BOTTOM / FH, AW / FW, AH / FH]) for x0 in LEFTS]
    texts, marks = [], []
    for ax, (title, col) in zip(axes, (('Speed along the throw (m/s)', 0), ('Vertical speed (m/s)', 2))):
        tf, ts = np.linspace(0, T_LAND, 60), np.linspace(T_LAND, T_STOP, 120)
        tt, yy = np.r_[tf, ts, [T_STOP, T_END]], np.r_[P['pieces'][col][0](tf), P['pieces'][col][1](ts), [0.0, 0.0]]
        shown = {v: np.isfinite(F[v]['V'][:, col]) & (F[v]['t'] >= T_FIRST) & (F[v]['t'] <= T_END) for v in VIEWS}
        ys = np.concatenate([yy] + [F[v]['V'][shown[v], col] for v in VIEWS])
        per_in = (ys.max() - ys.min()) / (AH - HEAD - FOOT)
        lo, hi = ys.min() - FOOT * per_in, ys.max() + HEAD * per_in
        ax.axvspan(0, T_LAND, color='#fde9c8', lw=0); ax.axvspan(T_LAND, T_STOP, color='#e3eefb', lw=0); ax.axvspan(T_STOP, T_END, color='#eeeeee', lw=0)
        for (x0, x1), lab in zip(((0, T_LAND), (T_LAND, T_STOP), (T_STOP, T_END)), BANDS):
            texts.append((f'{lab} [{title[:8]}]', ax.text((x0 + x1) / 2, hi - 0.06 * per_in, lab, ha='center', va='top', fontsize=12, color=SOFT), 'band'))
        ax.plot(tt, yy, color=INK, lw=2.0, zorder=3)
        marks.append((ax, np.c_[np.interp(np.linspace(0, 1, 600), np.linspace(0, 1, len(tt)), tt), np.interp(np.linspace(0, 1, 600), np.linspace(0, 1, len(tt)), yy)], 1.0 * DPI / 72))
        for v, colour, mk in (('left', BLUE, 'o'), ('right', PINK, 's')):
            t, y = F[v]['t'], F[v]['V'][:, col]
            m, m0 = shown[v] & (t >= -1), shown[v] & (t < -1)
            ax.plot(t[m], y[m], mk, ms=MS, color=colour, mec='white', mew=0.8, zorder=4)
            ax.plot(t[m0], y[m0], mk, ms=MS, mfc='none', mec=colour, mew=1.3, zorder=4)   # the hand is still at the box (before the release row of the figure)
            marks.append((ax, np.c_[t[shown[v]], y[shown[v]]], (MS / 2 + 1.3) * DPI / 72 * (1.42 if mk == 's' else 1.0)))
        ax.set_xlim(T_FIRST, T_END); ax.set_ylim(lo, hi)
        ax.set_xticks([0, 200, 400, 600]); ax.yaxis.set_major_locator(MultipleLocator(0.5))
        texts.append((f'title [{title[:8]}]', ax.set_title(title, fontsize=13.5, loc='left', color=INK, pad=8), 'title'))
        texts.append((f'x label [{title[:8]}]', ax.set_xlabel('time after the hand lets go (ms)'), 'label'))
        ax.grid(axis='y', color='#dddddd', lw=0.7); ax.tick_params(length=3)
    leg = fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, color=BLUE, label='measured (local fit), left camera'),
                              Line2D([], [], marker='s', ls='', ms=8, color=PINK, label='measured (local fit), right camera'),
                              Line2D([], [], marker='o', ls='', ms=8, mfc='none', mec=SOFT, label='hand still at the box'),
                              Line2D([], [], color=INK, lw=2, label='speed of the smooth path')],
                     loc='lower center', ncol=2, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, -0.01))
    fig.savefig(path)
    # ---- the check: every text inside the figure, none on top of another, the legend clear of the axis labels, the band labels clear of the marks
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    for ax in axes:
        for axis, (a, b) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, sorted(ax.get_ylim()))):
            texts += [(f'tick {tk.label1.get_text()}', tk.label1, 'tick') for tk in axis.get_major_ticks() if tk.label1.get_text() and a - 1e-9 <= tk.get_loc() <= b + 1e-9]
    texts += [(f'legend: {t_.get_text()}', t_, 'legend') for t_ in leg.get_texts()]
    box = [(name, a.get_window_extent(r), kind) for name, a, kind in texts]
    outside = [name for name, b, _ in box if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
    over = [(box[i][0], box[j][0]) for i in range(len(box)) for j in range(i + 1, len(box)) if box[i][1].overlaps(box[j][1])]
    lb = leg.get_window_extent(r)
    legend_gap = min(b.y0 for name, b, kind in box if kind == 'label') - lb.y1
    room = {}
    for name, b, kind in box:
        if kind != 'band':
            continue
        gaps = []
        for ax, pts, rad in marks:
            if ax.bbox.overlaps(b):
                q = ax.transData.transform(pts)
                dx, dy = np.maximum(np.maximum(b.x0 - q[:, 0], q[:, 0] - b.x1), 0), np.maximum(np.maximum(b.y0 - q[:, 1], q[:, 1] - b.y1), 0)
                gaps.append(float((np.hypot(dx, dy) - rad).min()))
        room[name] = round(min(gaps), 1)
    inside = all(bool(((pts[:, 0] >= ax.get_xlim()[0]) & (pts[:, 0] <= ax.get_xlim()[1]) & (pts[:, 1] >= ax.get_ylim()[0]) & (pts[:, 1] <= ax.get_ylim()[1])).all()) for ax, pts, _ in marks)
    shown_cm = 13.0
    print(f'\nfigure check: {W} x {H} px; {len(box)} texts, outside the figure: {outside}, on top of each other: {over}')
    print(f'    legend block {lb.width / DPI:.2f} x {lb.height / DPI:.2f} in, {legend_gap:.0f} px under the axis labels, inside the figure: {bool(lb.x0 >= 0 and lb.y0 >= 0 and lb.x1 <= W and lb.y1 <= H)}')
    print(f'    room between the band labels and the nearest mark (px, 200 px = 1 in): {room}')
    print(f'    every mark inside its axes: {inside}; y limits {[tuple(round(float(x), 3) for x in ax.get_ylim()) for ax in axes]}')
    print(f'    text sizes when shown {shown_cm:g} cm wide: ' + ', '.join(f'{k} {s * shown_cm / (FW * 2.54):.1f} pt' for k, s in (('titles', 13.5), ('axis and tick labels', 13), ('legend', 12.5), ('band labels', 12))))
    widths = {name: round(b.width / DPI, 2) for name, b, kind in box if kind in ('band', 'title', 'label')}
    print(f'    text widths (in): {widths}; panel {AW} x {AH} in, band widths (in): ' + ', '.join(f'{b_} {w_ * AW / (T_END - T_FIRST):.2f}' for b_, w_ in zip(BANDS, (T_LAND, T_STOP - T_LAND, T_END - T_STOP))))
    print(f'written {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--no-figure', action='store_true', help='print the numbers only')
    ap.add_argument('--out', default=str(OUT / 'whole_throw_velocities.png'))
    args = ap.parse_args()
    S = sheet()
    N = json.loads(NUMBERS.read_text())['whole_trajectory']['per_throw'][CLIP]
    if N['model'] != 'continuous':
        raise SystemExit('the throw has no smooth path from the release to the stop')
    P = smooth_path(S, N['continuous'])
    C, n_clips = pipeline_clip()
    F = local_fits(C, S)
    report(F, P, C, n_clips, json.loads(PLAN.read_text()))
    if not args.no_figure:
        figure(F, P, Path(args.out))


if __name__ == '__main__':
    main()
