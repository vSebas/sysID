"""Camera directions (2026-12-10): how the slides of the white-paper throws (collection 232 run 16) cross the images of the two cameras.

Why: the colour sensor reads its 640 x 480 image row by row from the top (friction.row_time_ms_per_row = 0.0685 ms per row, 33 ms for 480
rows), so a box that moves down the image is captured later and later against the frame's time stamp, a box that moves up earlier and earlier.
The same slide crosses the two images in different directions, so the two cameras get different time errors for it.

Data (all read, nothing simulated): the poses of the pipeline's first-pass fits, each camera's own series (results/friction/observations/
hand_throws_corr_left.npz and _right.npz, the rows of the fit windows in results/friction/fits/first_pass[_right]/eki/summary.json: 19 throws
left, 18 right), put back from the table frame into the world frame with the frames of results/friction/plan.json; the cameras (K and the
camera-to-world matrix W) from the clips' input.json, of which nine copies of this run lie on Jedi under results/tests/flight_pose_diagnosis/
scratch/pipeline_pacman (all nine carry the same cameras and the calibration id of the fitted throws). Projection: scripts/friction.py
pixel_rows (pinhole, the recorded distortion coefficients are zero), plus the column: pc = (p - c) @ R, column = fx pc_x / pc_z + cx,
row = fy pc_y / pc_z + cy.

Slide part of a throw: from the first row of its fit window to its first resting row (plan.json rest_time_s after the start). Travel = the
position at the end minus the position at the start, in rows (+ = down the image) and columns (+ = to the right). Time shift = rows travelled
x 0.0685 ms: by that much the rolling shutter stretches (+) or shortens (-) the time between the first and the last sample of the slide.
The throws were made in two directions; the numbers are also given per direction (down or up the left image).

Figure (camera_directions.png, 11 x 4 inches at 200 dpi): one panel per camera, the empty image frame with row 0 at the top; the track of the
box centre during the slide part of every fitted throw with an arrowhead at its end; two example throws, one per throw direction (A, B: the
same throw has the same colour and letter in both panels; each is the throw nearest to the median travel of its direction in both images), the
others grey; at the side the direction of the readout. --photo puts the median of the stored colour frames of each camera (12 frames in the
nine clip copies, grey and faded) behind the tracks. Those frames are dark except for the white sheet (the faded image has a mean level of
0.6, the grey tracks have little contrast on it) and the figure could not be looked at where it was made, so the stored figure has empty frames.

Run on Jedi in main/Perception with the host's python3 (numpy, matplotlib):
  nice -n 19 python3 scripts/sim_comparison/camera_directions.py [--photo] [--out FILE.png] [--no-figure]
It prints the numbers per camera, a check of the projection against the 2D tracks the overview stored in the clips' input.json, and a check
of the drawn figure (texts outside the figure or on top of each other, the distance of each letter to the highlighted tracks)."""
import argparse, json
from pathlib import Path
import numpy as np

FRICTION = Path('results/friction')
CLIPS = Path('results/tests/flight_pose_diagnosis/scratch/pipeline_pacman')
OUT = Path('results/tests/sim_comparison')
VARIANT = dict(left='corr_left', right='corr_right')
FIT = dict(left='first_pass', right='first_pass_right')
WIDTH, HEIGHT = 640, 480


def cameras():
    """K, the camera-to-world rotation R and the camera centre c of both cameras, from the clip copies of this run; they must all agree."""
    ref, cal, first = None, None, None
    for f in sorted(CLIPS.glob('hand_c232r16_*/input.json')):
        I = json.load(open(f))
        key = json.dumps({v: [I['cameras'][v]['K'], I['cameras'][v]['W']] for v in ('left', 'right')})
        if ref is None:
            ref, cal, first = key, I['calibration_id'], I
        assert key == ref and I['calibration_id'] == cal, f'{f}: another calibration'
        assert not np.any(np.array([I['color_distortion_coeffs'][v] for v in ('left', 'right')])), f'{f}: distortion coefficients are not zero'
    out = {}
    for v in ('left', 'right'):
        K, W = np.array(first['cameras'][v]['K'], float), np.array(first['cameras'][v]['W'], float)
        out[v] = (K, W[:3, :3], W[:3, 3])
    return out, cal


def pixels(cam, p):
    """Column and row of world points p: the projection of scripts/friction.py pixel_rows, with the column added."""
    K, R, c = cam
    pc = (p - c) @ R
    return K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]


def tracks(view, cam, cal):
    """Per fitted throw of one camera: the image track of the box centre over the slide part, with its times."""
    P = json.load(open(FRICTION / 'plan.json'))
    V = P['variants'][VARIANT[view]]
    S = json.load(open(FRICTION / 'fits' / FIT[view] / 'eki' / 'summary.json'))
    z = np.load(FRICTION / 'observations' / f'hand_throws_{VARIANT[view]}.npz')
    by = {t['clip']: t for t in V['throws']}
    out = {}
    for th in S['throws']:
        e = by[th['name']]
        assert cal.startswith(e['calibration']), f"{th['name']}: calibration {e['calibration']}, the cameras are of {cal}"
        fr = V['table_frames'][e['calibration']]
        B, o = np.array(fr['basis']), np.array(fr['origin'])
        m = (z['throw_index'] == e['index']) & (z['frame_ids'] >= th['frames'][0]) & (z['frame_ids'] <= th['frames'][1]) & z['valid_pose']
        assert m.sum() == th['rows'], f"{th['name']}: {m.sum()} rows, the fit used {th['rows']}"
        t, ids = z['capture_times_seconds'][m], z['frame_ids'][m]
        col, row = pixels(cam, o + z['positions_table_com'][m] @ B.T)       # table frame -> world -> image
        dur = e.get('rest_time_s') or e['slide_duration_s']
        k = t - t[0] <= dur + 1e-4                                          # up to the first resting row
        out[th['name']] = dict(col=col[k], row=row[k], t=t[k], ids=ids[k], duration=float(dur))
    return out, float(P['options']['row_time_ms_per_row'])


def numbers(T, row_ms):
    """Travel over the slide part per throw: rows, columns, the time shift and its share of the slide duration, the angle from the horizontal."""
    names = list(T)
    d = dict(names=names, rows=np.array([T[n]['row'][-1] - T[n]['row'][0] for n in names]), cols=np.array([T[n]['col'][-1] - T[n]['col'][0] for n in names]),
             duration_ms=np.array([T[n]['duration'] * 1000 for n in names]))
    d['shift_ms'] = d['rows'] * row_ms
    d['shift_pct'] = 100 * d['shift_ms'] / d['duration_ms']
    d['angle_deg'] = np.degrees(np.arctan2(np.abs(d['rows']), np.abs(d['cols'])))      # 0 = along the image rows (horizontal), 90 = straight down or up
    return d


def mmm(v, nd=1):
    return f'{np.median(v):+.{nd}f} ({v.min():+.{nd}f} to {v.max():+.{nd}f})'


def check_projection(T):
    """The projected pose centres against the 2D track of the overview (input.json, selection.entry.proposal.back_track), for the clips copied
    to Jedi: a track made in the image, without poses or calibration."""
    out = {}
    for view in T:
        d = []
        for name, tr in T[view].items():
            f = CLIPS / name / 'input.json'
            if not f.exists():
                continue
            bt = json.load(open(f))['selection']['entry']['proposal']['back_track']
            px = dict(zip(bt['rows'], bt[view]))
            d += [np.hypot(c - px[i][0], r - px[i][1]) for i, c, r in zip(tr['ids'].tolist(), tr['col'], tr['row']) if i in px and px[i][0] is not None]
        out[view] = (len(d), float(np.median(d)), float(np.max(d))) if d else (0, None, None)
    return out


def background(view):
    """Median of the stored colour frames of one camera (one per clip copy), as a faded grey image."""
    fr = [im for f in sorted(CLIPS.glob('hand_c232r16_*/prepare/images.npz')) for im in np.load(f)[view]]
    med = np.median(np.array(fr), axis=0)                                   # BGR
    grey = 0.114 * med[..., 0] + 0.587 * med[..., 1] + 0.299 * med[..., 2]
    return 255 - 0.5 * (255 - grey), len(fr)


def pick(T, N):
    """The two example throws, one per throw direction (down, up the left image): of the throws both cameras saw, the one whose travel (columns,
    rows) is nearest to the median travel of its direction, the squared distances of both images added."""
    L = N['left']
    out = []
    for sign in (1, -1):
        group = [k for k, r in zip(L['names'], L['rows']) if np.sign(r) == sign]
        cost = {}
        for k in group:
            if k not in N['right']['names']:
                continue
            c = 0.0
            for v in ('left', 'right'):
                idx = [N[v]['names'].index(q) for q in group if q in N[v]['names']]
                i = N[v]['names'].index(k)
                c += (N[v]['cols'][i] - np.median(N[v]['cols'][idx])) ** 2 + (N[v]['rows'][i] - np.median(N[v]['rows'][idx])) ** 2
            cost[k] = c
        out.append(min(cost, key=cost.get))
    return out


def dense(tr, step=2.0):
    """Points every `step` pixels along a track."""
    s = np.r_[0, np.cumsum(np.hypot(np.diff(tr['col']), np.diff(tr['row'])))]
    q = np.arange(0, s[-1] + step, step).clip(max=s[-1])
    return np.c_[np.interp(q, s, tr['col']), np.interp(q, s, tr['row'])]


def place_letters(Tv, examples, radius=17.0):
    """Where the letters go: 26 to 38 pixels behind the start of their track or beyond its end, at least 6 pixels clear of every highlighted
    track and 45 pixels from the other letter, inside the frame, and as far from the grey tracks as such a spot allows (the smallest number of
    grey track points under the letter, then the largest distance to the nearest one)."""
    strong = {k: dense(Tv[k]) for k in examples if k in Tv}
    grey = np.concatenate([dense(tr) for k, tr in Tv.items() if k not in examples])
    placed = {}
    for k in strong:
        ends = [np.array([Tv[k]['col'][i], Tv[k]['row'][i]]) for i in (0, -1)]
        back = np.arctan2(*(ends[0] - ends[1])[::-1])
        best = None
        for anchor, away in ((ends[0], back), (ends[1], back + np.pi)):         # behind the start, beyond the end
            for d in (26.0, 32.0, 38.0):
                for a in np.arange(-6, 7) * np.pi / 12:                         # within 90 degrees of the track's own line
                    p = anchor + d * np.array([np.cos(away + a), np.sin(away + a)])
                    clear = min(float(np.hypot(*(pts - p).T).min()) for pts in strong.values()) - radius
                    if clear < 6 or not (radius + 10 <= p[0] <= WIDTH - radius - 10 and radius + 10 <= p[1] <= HEIGHT - radius - 10):
                        continue
                    if any(np.linalg.norm(p - q['p']) < 45 for q in placed.values()):
                        continue
                    dg = np.hypot(*(grey - p).T)
                    score = (int((dg < radius).sum()), -min(float(dg.min()) - radius, 12.0), d, abs(a))
                    if best is None or score < best[0]:
                        best = (score, p, clear, float(dg.min()) - radius)
        assert best is not None, f'no place for the letter of {k}'
        placed[k] = dict(p=best[1], grey_points_under=best[0][0], clear_px=best[2], clear_of_grey_px=best[3])
    return placed


def figure(T, examples, path, photo=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import FancyArrowPatch

    INK, INK2, GREY = '#191919', '#666666', '#6f6f6f' if photo else '#a3a3a3'
    COL = ['#257de0', '#f47230']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    FW, FH = 11.0, 4.0
    fig = plt.figure(figsize=(FW, FH), dpi=200)
    w = 4.30                       # width of an image frame in inches; its height follows from 640 x 480
    h = w * HEIGHT / WIDTH
    lefts, bottom = (1.05, 1.05 + w + 1.15), 0.16
    halo = [pe.withStroke(linewidth=5, foreground='white')]
    texts, report = [], {}

    def head(ax, tr, color, lw, scale, z):
        """Arrowhead at the end of a track, pointing along its last 14 pixels of path."""
        s = np.r_[0, np.cumsum(np.hypot(np.diff(tr['col']), np.diff(tr['row'])))]
        back = max(s[-1] - 14.0, 0.0)
        ax.add_patch(FancyArrowPatch((np.interp(back, s, tr['col']), np.interp(back, s, tr['row'])), (tr['col'][-1], tr['row'][-1]), arrowstyle='-|>', mutation_scale=scale, lw=lw,
                                     color=color, shrinkA=0, shrinkB=0, zorder=z, joinstyle='miter', capstyle='butt'))

    for view, x0 in zip(('left', 'right'), lefts):
        ax = fig.add_axes([x0 / FW, bottom / FH, w / FW, h / FH])
        if photo:
            ax.imshow(background(view)[0], cmap='gray', vmin=0, vmax=255, extent=(-0.5, WIDTH - 0.5, HEIGHT - 0.5, -0.5), interpolation='bilinear', zorder=0)
        for name, tr in T[view].items():
            if name not in examples:
                ax.plot(tr['col'], tr['row'], color=GREY, lw=1.8, solid_capstyle='round', solid_joinstyle='round', zorder=2)
                head(ax, tr, GREY, 1.8, 15, 2)
        letters = place_letters(T[view], examples)
        for i, name in enumerate(examples):
            if name not in T[view]:
                continue
            tr = T[view][name]
            ax.plot(tr['col'], tr['row'], color='white', lw=6.6, solid_capstyle='round', solid_joinstyle='round', zorder=3)          # a white edge keeps the line clear of the grey ones
            ax.plot(tr['col'], tr['row'], color=COL[i], lw=3.6, solid_capstyle='round', solid_joinstyle='round', zorder=4 + i)
            head(ax, tr, COL[i], 3.6, 26, 4 + i)
            ax.plot(tr['col'][:1], tr['row'][:1], ls='none', marker='o', ms=9, mfc=COL[i], mec='white', mew=1.6, zorder=7)
            p = letters[name]['p']
            texts.append(ax.text(p[0], p[1], 'AB'[i], fontsize=19, fontweight='bold', color=INK, ha='center', va='center', zorder=8, path_effects=halo))
            report[f"{view} {'AB'[i]}"] = dict(at=[round(float(v)) for v in p], clear_of_highlighted_px=round(letters[name]['clear_px'], 1), clear_of_grey_px=round(letters[name]['clear_of_grey_px'], 1),
                                               grey_points_under=letters[name]['grey_points_under'])
        ax.set_xlim(-0.5, WIDTH - 0.5)
        ax.set_ylim(HEIGHT - 0.5, -0.5)                                     # row 0 at the top
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(INK2)
            s.set_linewidth(1.3)
        ax.set_title(f'{view.capitalize()} camera', fontsize=22, color=INK, loc='left', pad=9)
        texts.append(ax.title if ax.title.get_text() else ax._left_title)
        xa = (x0 - 0.22) / FW                                               # the readout arrow, beside the frame from its top to its bottom
        fig.add_artist(FancyArrowPatch((xa, (bottom + h) / FH), (xa, bottom / FH), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=26, lw=2.2, color=INK2, shrinkA=0, shrinkB=0))
        texts.append(fig.text((x0 - 0.68) / FW, (bottom + h / 2) / FH, 'readout: top to bottom,\n33 ms', rotation=90, ha='center', va='center', fontsize=19, color=INK, linespacing=1.2))
    # the check of the drawn figure: it is made where it cannot be looked at
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    boxes = [(t.get_text().replace(chr(10), ' / '), t.get_window_extent(rend)) for t in texts]
    outside = [s for s, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
    over = [(boxes[i][0], boxes[j][0]) for i in range(len(boxes)) for j in range(i + 1, len(boxes))
            if boxes[i][1].x0 < boxes[j][1].x1 and boxes[j][1].x0 < boxes[i][1].x1 and boxes[i][1].y0 < boxes[j][1].y1 and boxes[j][1].y0 < boxes[i][1].y1]
    print(f'figure check: {W} x {H} px; {len(boxes)} texts, outside the figure: {outside}, on top of each other: {over}')
    print(f'  texts, width x height of each block in inches (a frame is {w:.2f} x {h:.2f}):', [(s, round(b.width / 200, 2), round(b.height / 200, 2)) for s, b in boxes])
    print('  letters:', report)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photo', action='store_true', help='the faded median of the stored camera frames behind the tracks')
    ap.add_argument('--out', type=Path, default=OUT / 'camera_directions.png')
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args()
    cams, cal = cameras()
    T, row_ms = {}, None
    for view in ('left', 'right'):
        T[view], row_ms = tracks(view, cams[view], cal)
    N = {view: numbers(T[view], row_ms) for view in T}
    print(f'calibration {cal[:8]}; row time {row_ms} ms, {HEIGHT} rows = {HEIGHT * row_ms:.1f} ms')
    for view, (n, med, mx) in check_projection(T).items():
        print(f'projection check, {view}: {n} samples of the overview 2D tracks; distance to the projected pose centre: median {med:.1f} px, largest {mx:.1f} px' if n else f'projection check, {view}: no samples')
    down = [k for k, r in zip(N['left']['names'], N['left']['rows']) if r > 0]            # the two throw directions, by the left image
    for view, d in N.items():
        inside = all(((tr['col'] >= 0) & (tr['col'] <= WIDTH - 1) & (tr['row'] >= 0) & (tr['row'] <= HEIGHT - 1)).all() for tr in T[view].values())
        print(f"===== {view} camera: {len(d['names'])} throws; all track points inside the image: {inside}")
        for label, sel in (('all throws', np.ones(len(d['names']), bool)), ('throws going down the left image', np.array([k in down for k in d['names']])),
                           ('throws going up the left image', np.array([k not in down for k in d['names']]))):
            n = int(sel.sum())
            r, c = d['rows'][sel], d['cols'][sel]
            print(f"  {label} ({n}): rows {mmm(r)}, down in {int((r > 0).sum())}, up in {int((r < 0).sum())}; columns {mmm(c)}; |rows| median {np.median(np.abs(r)):.1f}, |columns| median {np.median(np.abs(c)):.1f}; "
                  f"more columns than rows in {int((np.abs(c) > np.abs(r)).sum())}; angle from the horizontal {np.median(d['angle_deg'][sel]):.0f} deg ({d['angle_deg'][sel].min():.0f} to {d['angle_deg'][sel].max():.0f})")
            print(f"      slide duration {np.median(d['duration_ms'][sel]):.0f} ms ({d['duration_ms'][sel].min():.0f} to {d['duration_ms'][sel].max():.0f}); time shift {mmm(d['shift_ms'][sel], 2)} ms = "
                  f"{mmm(d['shift_pct'][sel], 2)} % of the slide duration; absolute values: median {np.median(np.abs(d['shift_ms'][sel])):.2f} ms, {np.median(np.abs(d['shift_pct'][sel])):.2f} %")
    L, R = N['left'], N['right']
    common = [k for k in L['names'] if k in R['names']]
    iL, iR = np.array([L['names'].index(k) for k in common]), np.array([R['names'].index(k) for k in common])
    opp = int((np.sign(L['rows'][iL]) != np.sign(R['rows'][iR])).sum())
    dp, dm = L['shift_pct'][iL] - R['shift_pct'][iR], L['shift_ms'][iL] - R['shift_ms'][iR]
    print(f'===== both cameras: {len(common)} throws; opposite signs of the row travel in {opp}; larger |rows| in the left image in {int((np.abs(L["rows"][iL]) > np.abs(R["rows"][iR])).sum())}')
    for label, sel in (('all', np.ones(len(common), bool)), ('down the left image', np.array([k in down for k in common])), ('up the left image', np.array([k not in down for k in common]))):
        print(f'  left minus right time shift, {label} ({int(sel.sum())}): {mmm(dm[sel], 2)} ms = {mmm(dp[sel], 2)} % of the slide duration; absolute values: median {np.median(np.abs(dp[sel])):.2f} %')
    print('per throw: rows L R | columns L R | shift % L R | points L R | start and end in the left image | in the right image')
    for k in L['names']:
        i, j = L['names'].index(k), (R['names'].index(k) if k in R['names'] else None)
        f = lambda q, nd=0: f'{L[q][i]:+7.{nd}f} ' + (f'{R[q][j]:+7.{nd}f}' if j is not None else '      -')
        tl, tr = T['left'][k], T['right'].get(k)
        print(f"  {k[-8:]}  {f('rows')} | {f('cols')} | {f('shift_pct', 2)} | {len(tl['col']):2d} {len(tr['col']) if tr else 0:2d} | ({tl['col'][0]:.0f}, {tl['row'][0]:.0f}) -> ({tl['col'][-1]:.0f}, {tl['row'][-1]:.0f})"
              + (f" | ({tr['col'][0]:.0f}, {tr['row'][0]:.0f}) -> ({tr['col'][-1]:.0f}, {tr['row'][-1]:.0f})" if tr else ''))
    examples = pick(T, N)
    print('highlighted throws (A, B):', examples)
    if not a.no_figure:
        if a.photo:
            print('background: median of', background('left')[1], 'stored frames per camera')
        figure(T, examples, a.out, a.photo)
        print('written', a.out)


if __name__ == '__main__':
    main()
