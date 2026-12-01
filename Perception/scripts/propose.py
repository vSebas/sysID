"""Proposed selection of a hand-throw recording (overview --propose): every throw in the recording as a selection entry (window, seed row,
SAM2 prompts of both cameras, motion_intervals_s, release_landing_s; format in scripts/clips.py), with an exception list for the reviewer.
Nothing here needs a hand-given prompt; the reviewed selections stay the reference (an existing file is never overwritten).

Method (settings: propose section of the config):
1. Rests, CPU, half resolution: the background of each camera is the per-pixel median of every background_every-th frame, each frame scaled
   to the recording's median brightness; foreground = colour difference above foreground_level. A rest is a region that stays foreground
   over rest_frames consecutive captures (the AND of their masks, so centroid jitter and passing shadows do not break it) and covers at least
   rest_core_ratio of the current foreground region there (a slowly sliding box leaves a small still core), not touching the image border,
   whose area matches the box at that table point (the left ray meets the board plane; expected area from the calibration).
   The left camera finds the rests; the right camera must show one at the projection of the same table point.
2. Tracking back, GPU (SAM2, shared lock): each new rest is prompted on its first resting capture and propagated backwards over
   track_back_s in both cameras (the frames in reverse order), through the slide and the flight into the hand.
3. From the backward masks: a throw when the box travelled >= throw_travel_px at >= throw_speed_px_s (left camera); the seed = the last
   capture before the throw in which the box moves less than seed_still_px in both cameras (the whole box visible: mask area within
   seed_area_ratio of its resting area, not touching the image border); motion start = the capture after the seed; landing = the first
   capture after the highest point whose triangulated mask-centroid height (left and right centroids, the right one interpolated to the left
   capture time) is within landing_mm of the resting height; release = the first capture whose foreground region around the box holds no more than
   release_area_ratio x the box mask (the box no longer joined to the hand), at the latest the highest point; end of motion = the first
   capture from which the left mask centroid moves less than rest_still_px; motion_intervals_s ends motion_end_margin_s later (the reviewed
   convention: visual settle plus a margin, so friction.min_slide_samples counts the same way). Every label is written halfway between two
   rows (the release just before its row, the landing just after its row), so no row's phase depends on rounding; the slide rows are counted
   by series.phases on the written entry. Prompts on the seed row: the mask box, two clicks inside the mask, up to two clicks on the
   foreground next to it (the hand).
4. Window: seed row to the rest + end_margin_s (or the end of the rest, if the box moves again before).
All of this is decided before the pose stage. After the poses, analyse checks the proposed landing against the pose height (analyse_checks).
"""
import json, time
from collections import Counter, deque
from pathlib import Path
import numpy as np
from common import CFG, VIEWS, path, rel, write_json, write_image, check
from clips import timestamps, run_dir, cameras, capture_record

PR = CFG['propose']


# --------------------------------------------------------------------------------------------------------------------- geometry
def geometry(src):
    """K and W of both cameras (metadata.yml calibration) and the board plane (unit normal n, offset d: n . x = d on the plane)."""
    import yaml
    from series import board_plane
    meta = yaml.safe_load((run_dir(src) / 'metadata.yml').read_text())
    cam = {v: {k: np.array(x, float) for k, x in c.items()} for v, c in cameras(meta).items()}
    bp = board_plane(run_dir(src))
    return cam, np.array(bp['normal'], float), float(bp['d'])


def ray(c, uv):
    d = c['W'][:3, :3] @ (np.linalg.inv(c['K']) @ np.array([uv[0], uv[1], 1.0]))
    return c['W'][:3, 3], d / np.linalg.norm(d)


def triangulate(cL, uvL, cR, uvR):
    """Midpoint of the closest points of the two camera rays, and their distance (m)."""
    (o1, d1), (o2, d2) = ray(cL, uvL), ray(cR, uvR)
    A = np.array([[d1 @ d1, -d1 @ d2], [d1 @ d2, -d2 @ d2]])
    s, t = np.linalg.solve(A, np.array([(o2 - o1) @ d1, (o2 - o1) @ d2]))
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def on_plane(c, uv, n, d, h=0.005):
    """Where the ray of pixel uv meets the plane h above the board plane (a resting box's mask centroid sits about 5 mm above it)."""
    o, r = ray(c, uv)
    return o + (d + h - n @ o) / (n @ r) * r


def project(c, X):
    p = c['K'] @ (np.linalg.inv(c['W']) @ np.r_[X, 1.0])[:3]
    return p[:2] / p[2]


def expected_area(c, X):
    """Full-resolution image area (px) of the box lying flat at X: its 96 x 47 mm top face plus a third for the visible sides, f^2 A / Z^2."""
    z = (np.linalg.inv(c['W']) @ np.r_[X, 1.0])[2]
    return c['K'][0, 0] * c['K'][1, 1] * 0.096 * 0.047 * 1.33 / z ** 2


# --------------------------------------------------------------------------------------------------------------------- CPU scan
def distinct_rows(ts):
    """Rows with a new left capture (a new frame counter and a later timestamp), as the clips use them."""
    f, t = ts['cam_left_color_hw_frame'], ts['cam_left_color_hw_ts']
    return np.flatnonzero(np.r_[True, np.diff(f) != 0] & np.r_[True, np.diff(t) > 0])


def background(video, every):
    """Per-pixel median of every n-th frame (half resolution), each frame scaled to the recording's median brightness; returns (bg, level)."""
    import cv2
    cap, sub, j = cv2.VideoCapture(str(video)), [], 0
    while cap.grab():
        if j % every == 0:
            sub.append(cv2.resize(cap.retrieve()[1], None, fx=PR['scale'], fy=PR['scale'], interpolation=cv2.INTER_AREA).astype(np.float32))
        j += 1
    sub = np.array(sub)
    gain = np.median(sub.reshape(len(sub), -1), axis=1)
    level = float(np.median(gain))
    return np.median(sub / gain[:, None, None, None] * level, axis=0), level


def foreground(frame, bg, level):
    """Foreground mask (half resolution) of one full-resolution BGR frame against the background."""
    import cv2
    f = cv2.resize(frame, None, fx=PR['scale'], fy=PR['scale'], interpolation=cv2.INTER_AREA).astype(np.float32)
    m = (np.abs(f * (level / max(float(np.median(f)), 1.0)) - bg).max(axis=2) > PR['foreground_level']).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def components(m):
    """Connected regions of a half-resolution mask: centroid (full-resolution px), area (half-resolution px), bbox (full resolution), border."""
    import cv2
    s = PR['scale']
    H, W = m.shape
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    return [dict(c=cen[i] / s, a=int(st[i][4]), bbox=[int(st[i][0] / s), int(st[i][1] / s), int((st[i][0] + st[i][2]) / s), int((st[i][1] + st[i][3]) / s)],
                 border=bool(st[i][0] <= 1 or st[i][1] <= 1 or st[i][0] + st[i][2] >= W - 1 or st[i][1] + st[i][3] >= H - 1)) for i in range(1, n) if st[i][4] >= 15]


def scan(src, rows):
    """CPU pass over both cameras: per camera the background and, for every row, the regions that stayed foreground over the last
    rest_frames rows (static regions), each with the area of the current foreground region under it (whole); for the left camera also every
    row's foreground mask (packed bits, fg)."""
    import cv2
    out = {}
    for v in VIEWS:
        video = run_dir(src) / f'{v}_color.mp4'
        bg, level = background(video, PR['background_every'])
        want, last, static, cap, j, bits = set(int(r) for r in rows), deque(maxlen=PR['rest_frames']), [], cv2.VideoCapture(str(video)), 0, []
        while cap.grab():
            if j in want:
                last.append(foreground(cap.retrieve()[1], bg, level))
                if v == 'left':
                    bits.append(np.packbits(last[-1]))   # the left foreground of every row, for the presence test of rests()
                st = components(np.minimum.reduce(list(last))) if len(last) == PR['rest_frames'] else []
                if st:
                    _, lab, cs, _ = cv2.connectedComponentsWithStats(last[-1], 8)
                    for b in st:   # area of the current foreground region under the static one (a sliding box leaves a small static core)
                        y, x = np.minimum((b['c'][::-1] * PR['scale']).astype(int), np.array(lab.shape) - 1)
                        b['whole'] = int(cs[lab[y, x]][4]) if lab[y, x] else b['a']
                static.append(st)
            j += 1
        out[v] = dict(bg=bg, level=level, static=static, **(dict(fg=np.array(bits), shape=bg.shape[:2]) if v == 'left' else {}))
    return out


def rests(sc, cam, n, d, clock_of):
    """Rests of the box: runs of rows in which the left camera has a static region of box size (rest_area_ratio of the expected area at its
    table point) at the same place, still for rest_hold_frames more rows; each starts rest_frames - 1 rows before its first static row. The
    right camera must show a static region within right_match_px of the projected table point, and the two rays must meet on the table
    (triangulated height within rest_height_mm of the board plane, rays at most cameras_gap_mm apart; a box held in the hand is higher). A
    rest is a scene detail when its place stays foreground in at least scene_presence of the rows between it and a neighbouring rest within
    rest_spacing_mm (the box leaves the place between two throws); a rest within rest_spacing_mm of a kept one that ended up to 60 captures
    before is the same rest. Returns the rests and every dropped one (time, place, rule, why); clock_of(k) = step_start clock of row index k."""
    s2 = PR['scale'] ** 2
    lo, hi = PR['rest_area_ratio']

    def boxes(v, k):
        return [b for b in sc[v]['static'][k] if not b['border'] and lo <= b['a'] / (s2 * expected_area(cam[v], on_plane(cam[v], b['c'], n, d))) <= hi
                and b['a'] >= PR['rest_core_ratio'] * b['whole']]
    runs, live = [], []
    for k in range(len(sc['left']['static'])):
        ok, nxt, used = boxes('left', k), [], set()
        for r in live:
            dd = [(np.linalg.norm(b['c'] - r['c'][-1]), i) for i, b in enumerate(ok) if i not in used]
            dd = [x for x in dd if x[0] <= 4.0]   # a static region barely moves between rows
            if dd:
                i = min(dd)[1]
                used.add(i)
                r['c'].append(ok[i]['c'])
                r['k1'] = k
                nxt.append(r)
            else:
                runs.append(r)
        live = nxt + [dict(k0=max(k - PR['rest_frames'] + 1, 0), k1=k, c=[b['c']]) for i, b in enumerate(ok) if i not in used]
    out, dropped = [], []

    def drop(r, rule, why, X=None):
        X = on_plane(cam['left'], np.median(np.array(r['c']), axis=0), n, d) if X is None else X
        dropped.append(dict(rest_s=[round(float(clock_of(r['k0'])), 3), round(float(clock_of(r['k1'])), 3)], at_mm=[round(float(x) * 1000) for x in X], rule=rule, why=why))
    for r in sorted(runs + live, key=lambda r: r['k0']):
        held = r['k1'] - (r['k0'] + PR['rest_frames'] - 1)
        if held < PR['rest_hold_frames']:   # still for rest_hold_frames captures after the first rest window
            drop(r, 'short', f'still for {held} captures after the first rest window (rest_hold_frames {PR["rest_hold_frames"]})')
            continue
        c = np.median(np.array(r['c']), axis=0)
        pr = project(cam['right'], on_plane(cam['left'], c, n, d))
        near = [b['c'] for k in range(r['k0'] + PR['rest_frames'] - 1, r['k1'] + 1) for b in boxes('right', k) if np.linalg.norm(b['c'] - pr) <= PR['right_match_px']]
        if not near:
            drop(r, 'no_right', f'no static box-sized region in the right camera within {PR["right_match_px"]} px of the projected table point')
            continue
        cr = np.median(np.array(near), axis=0)
        X, gap = triangulate(cam['left'], c, cam['right'], cr)
        h = (n @ X - d) * 1000
        if not (PR['rest_height_mm'][0] <= h <= PR['rest_height_mm'][1]) or gap * 1000 > PR['cameras_gap_mm']:
            drop(r, 'off_table', f'the two rays meet {h:.0f} mm from the board plane and pass {gap * 1000:.0f} mm apart (rest_height_mm {PR["rest_height_mm"]}, '
                                 f'cameras_gap_mm {PR["cameras_gap_mm"]})', X)
            continue
        out.append(dict(k0=r['k0'], k1=r['k1'], X=X, at={'left': c, 'right': cr}, c=r['c'], height_mm=round(float(h), 1), gap_mm=round(float(gap * 1000), 1)))
    H, W = sc['left']['shape']

    def presence(a, b, c):   # share of the rows a..b in which the left foreground covers half of a 7 x 7 window (half resolution) at c
        x, y = np.clip((np.asarray(c) * PR['scale']).astype(int), 3, [W - 4, H - 4])
        hit = [np.unpackbits(sc['left']['fg'][i:min(i + 256, b + 1)], axis=1, count=H * W).reshape(-1, H, W)[:, y - 3:y + 4, x - 3:x + 4].mean((1, 2)) >= 0.5
               for i in range(a, b + 1, 256)]
        return float(np.concatenate(hit).mean()) if hit else 0.0
    keep = []
    for r in out:   # a scene detail stays foreground between the rests at its place; the box leaves the place between two throws
        near = [q for q in out if q is not r and np.linalg.norm(r['X'] - q['X']) * 1000 <= PR['rest_spacing_mm']]
        before, after = [q for q in near if q['k1'] < r['k0']], [q for q in near if q['k0'] > r['k1']]
        gaps = ([presence(max(q['k1'] for q in before) + 1, r['k0'] - 1, r['at']['left'])] if before else []) + \
               ([presence(r['k1'] + 1, min(q['k0'] for q in after) - 1, r['at']['left'])] if after else [])
        if gaps and max(gaps) >= PR['scene_presence']:
            drop(r, 'scene_detail', f'the place stays foreground in {100 * max(gaps):.0f}% of the rows between this rest and the next one there '
                                    f'(scene_presence {PR["scene_presence"]})', r['X'])
            continue
        if any(np.linalg.norm(r['X'] - q['X']) * 1000 <= PR['rest_spacing_mm'] and r['k0'] - q['k1'] <= 60 for q in keep):
            drop(r, 'repeat', f'within {PR["rest_spacing_mm"]} mm of a kept rest that ended up to 60 captures before (the same resting box seen again)', r['X'])
            continue
        keep.append(r)
    return keep, sorted(dropped, key=lambda x: x['rest_s'][0])


# --------------------------------------------------------------------------------------------------------------------- SAM2 back-tracking
def prompt_at_rest(frame, sc_v, centre, max_area):
    """SAM2 prompt of a resting box: the bbox (padded 4 px) of the foreground region at the centre when it is box-sized (at most max_area,
    full-resolution px), else a square of the box's expected size; and a click on the centre."""
    fg = [b for b in components(foreground(frame, sc_v['bg'], sc_v['level'])) if b['bbox'][0] - 4 <= centre[0] <= b['bbox'][2] + 4 and b['bbox'][1] - 4 <= centre[1] <= b['bbox'][3] + 4]
    fg = [b for b in fg if b['a'] / PR['scale'] ** 2 <= max_area]
    if fg:
        b = min(fg, key=lambda b: np.linalg.norm(b['c'] - centre))['bbox']
        box = [b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4]
    else:
        h = np.sqrt(max_area / 4) / 2
        box = [centre[0] - h, centre[1] - h, centre[0] + h, centre[1] + h]
    box = [int(min(max(box[0], 0), 639)), int(min(max(box[1], 0), 479)), int(min(max(box[2], 0), 639)), int(min(max(box[3], 0), 479))]
    return dict(box=box, positive=[[int(round(centre[0])), int(round(centre[1]))]])


def motion(tr, t):
    """Box motion before a rest from one camera's backward track: travel (largest distance from the resting position, px), peak speed
    (px/s between captures), per-capture step (px) and whether it is a throw (throw_travel_px, throw_speed_px_s)."""
    cl = tr['centroid']
    step = np.r_[np.nan, np.linalg.norm(np.diff(cl, axis=0), axis=1)]
    speed = step / np.r_[np.nan, np.diff(t)]
    travel = float(np.nanmax(np.linalg.norm(cl - cl[-3], axis=1))) if np.isfinite(cl).any() and np.isfinite(cl[-3]).all() else 0.0
    peak = float(np.nanmax(speed)) if np.isfinite(speed).any() else 0.0
    return travel, peak, step, speed, travel >= PR['throw_travel_px'] and peak >= PR['throw_speed_px_s']


def track_back(src, rows, cands, sc, cam, sam):
    """SAM2 backwards from each rest, in one streaming pass over the two videos that keeps the frames of the last track_back_s. Prompt row =
    the rest's first row + 2. The left camera first; the right camera only for a throw (motion), from 3 captures before the left camera's
    last still capture before the throw. Adds to each candidate: win (indices into rows, time order) and per camera (track[view]; right None
    when not a throw) the prompt, the packed masks, mask area, centroid (full-resolution px; NaN when the mask is under a third of its resting
    area or not tracked), the area of the foreground region(s) the mask lies in (box alone, or box and hand), and the frames as JPEG."""
    import cv2
    ts = timestamps(run_dir(src))
    t_left = ts['cam_left_color_hw_ts'][rows].astype(float) / 1e3
    buf = {v: deque(maxlen=int(PR['track_back_s'] * 45) + 4) for v in VIEWS}
    caps = {v: cv2.VideoCapture(str(run_dir(src) / f'{v}_color.mp4')) for v in VIEWS}
    at = {}
    for c in cands:   # rests in different places may start on the same capture
        at.setdefault(c['k0'] + 2, []).append(c)
    want, j = {int(r): i for i, r in enumerate(rows)}, 0
    ys, xs = np.mgrid[0:480, 0:640]

    def back(frames, v, c, start):
        p = prompt_at_rest(frames[-1], sc[v], c['at'][v], 4 * expected_area(cam[v], c['X']))
        masks = np.zeros((len(frames), 480, 640), bool)
        masks[start:] = sam.masks(np.array(frames[start:][::-1]), p)[::-1]
        area = masks.reshape(len(masks), -1).sum(1).astype(float)
        cen = np.array([[(m * xs).sum() / a, (m * ys).sum() / a] if a else [np.nan, np.nan] for m, a in zip(masks, area)])
        cen[area < area[-1] / 3] = np.nan
        joined = np.zeros(len(frames))
        for i in range(start, len(frames)):
            fg = cv2.resize(foreground(frames[i], sc[v]['bg'], sc[v]['level']), (640, 480), interpolation=cv2.INTER_NEAREST)
            _, lab = cv2.connectedComponents(fg)
            ids = [q for q in np.unique(lab[masks[i] & (fg > 0)]) if q]
            joined[i] = float(np.isin(lab, ids).sum()) if ids else 0.0
        return dict(prompt=p, bits=np.packbits(masks.reshape(len(masks), -1), axis=1), area=area, centroid=cen, joined=joined, start=start,
                    jpeg=[cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for im in frames])
    while all(c.grab() for c in caps.values()):
        k = want.get(j)
        j += 1
        if k is None:
            continue
        for v in VIEWS:
            buf[v].append((k, caps[v].retrieve()[1]))
        for c in at.get(k, []):
            c['win'] = [kk for kk, _ in buf['left'] if t_left[k] - t_left[kk] <= PR['track_back_s']]
            frames = {v: [im for kk, im in buf[v] if kk in c['win']] for v in VIEWS}
            c['track'] = {'left': back(frames['left'], 'left', c, 0)}
            L = c['track']['left']
            _, _, step, speed, throw = motion(L, t_left[c['win']])
            if not throw:
                c['track']['right'] = None
                continue
            jp = int(np.nanargmax(speed))
            still = [i for i in range(1, jp) if step[i] <= PR['seed_still_px']]
            c['track']['right'] = back(frames['right'], 'right', c, max((still[-1] if still else 0) - 3, 0))
    return cands


# --------------------------------------------------------------------------------------------------------------------- labels and prompts
def masks_of(tr):
    return np.unpackbits(tr['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640).astype(bool)


def clicks(mask, fg_full):
    """Two clicks inside the mask (the two deepest points at least a third of the box apart) and up to two on the foreground next to it
    (the hand: the nearest and the farthest such pixel within 40 px of the mask)."""
    import cv2
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    pos = [[int(x), int(y)]]
    ys, xs = np.nonzero(mask)
    far = (np.hypot(xs - x, ys - y) >= max(xs.ptp(), ys.ptp()) / 3) & (dt[ys, xs] >= 2)
    if far.any():
        i = np.argmax(np.where(far, dt[ys, xs], -1))
        pos.append([int(xs[i]), int(ys[i])])
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool) & ~cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    hy, hx = np.nonzero(ring & fg_full)
    neg = []
    if len(hx):
        d = np.hypot(hx - xs.mean(), hy - ys.mean())
        neg = [[int(hx[np.argmin(d)]), int(hy[np.argmin(d)])], [int(hx[np.argmax(d)]), int(hy[np.argmax(d)])]]
    return pos, neg


def label(c, rows, clock, t_left, t_right, cam, n, d, sc):
    """Throw decision, phases, window and seed prompts of one tracked rest (see the module docstring). Returns the candidate with 'throw'
    (bool), 'why_not' or the labels, and the exceptions."""
    import cv2
    w = np.array(c['win'])
    L, R = c['track']['left'], c['track']['right']
    tl = t_left[w]
    travel, peak, step, speed, throw = motion(L, tl)
    c.update(travel_px=round(travel, 1), peak_speed_px_s=round(peak, 1), throw=throw)
    if not throw:
        c['why_not'] = f'the box moved {travel:.0f} px at up to {peak:.0f} px/s before this rest (a throw: >= {PR["throw_travel_px"]} px at >= {PR["throw_speed_px_s"]} px/s)'
        return c
    cl, cr = L['centroid'], R['centroid']
    j_rest = len(w) - 3                                       # the rest's first row (prompt row - 2)
    jp = int(np.nanargmax(speed))
    stepR = np.r_[np.nan, np.linalg.norm(np.diff(cr, axis=0), axis=1)]
    lo, hi = PR['seed_area_ratio']
    M = {v: masks_of(tr) for v, tr in c['track'].items()}
    edge = {v: m[:, :2].any((1, 2)) | m[:, -2:].any((1, 2)) | m[:, :, :2].any((1, 2)) | m[:, :, -2:].any((1, 2)) for v, m in M.items()}
    whole = lambda j: all(lo <= c['track'][v]['area'][j] / c['track'][v]['area'][-1] <= hi and not edge[v][j] for v in VIEWS)   # all of the box in view
    still = [j for j in range(1, jp) if step[j] <= PR['seed_still_px'] and np.isfinite(stepR[j]) and stepR[j] <= PR['seed_still_px'] and whole(j)]
    exc = []
    if still:
        seed = still[-1]
    else:
        held = [j for j in range(1, jp) if whole(j) and np.isfinite(stepR[j])]
        if not held:
            c.update(throw=False, why_not=f'no capture with the whole box in both cameras within {PR["track_back_s"]} s before the throw')
            return c
        seed = min(held, key=lambda j: max(step[j], stepR[j]))
        exc.append(f'low-confidence localisation: the box is never still in both cameras within {PR["track_back_s"]} s before the throw '
                   f'(seed = the stillest capture with the whole box, {max(step[seed], stepR[seed]):.1f} px per capture)')
    # the rest: first capture from which the box stays within rest_still_px (left), at the latest the rest's first row
    rest = j_rest
    while rest - 1 > jp and step[rest] <= PR['rest_still_px']:
        rest -= 1
    # triangulated mask-centroid height (right centroid interpolated to the left capture time)
    okr = np.isfinite(cr[:, 0])
    tr_ = t_right[w]
    h = np.full(len(w), np.nan)
    if okr.sum() >= 2:
        u, iu = np.unique(tr_[okr], return_index=True)
        for j in range(len(w)):
            if np.isfinite(cl[j]).all() and u[0] <= tl[j] <= u[-1]:
                uvR = [np.interp(tl[j], u, cr[okr][iu, 0]), np.interp(tl[j], u, cr[okr][iu, 1])]
                X, gap = triangulate(cam['left'], cl[j], cam['right'], uvR)
                h[j] = n @ X - d
    h_rest = np.nanmedian(h[rest:]) if np.isfinite(h[rest:]).any() else np.nan
    dh = (h - h_rest) * 1000
    landing, top = None, None
    if np.isfinite(dh[seed + 1:rest + 1]).any():
        top = seed + 1 + int(np.nanargmax(dh[seed + 1:rest + 1]))
        landing = next((j for j in range(top, rest + 1) if np.isfinite(dh[j]) and dh[j] <= PR['landing_mm']), None)
    sep = [j for j in range(seed + 1, rest + 1) if L['joined'][j] <= PR['release_area_ratio'] * L['area'][j]]
    release = min(sep[0] if sep else rest, top if top is not None else rest, landing if landing is not None else rest)
    if landing is None:
        landing = release
        exc.append('cameras disagreeing: no triangulated height for the landing (right camera track missing); landing set to the release')
    from series import phases
    k_end = c['k0']   # window end: the rest + end_margin_s, before the box moves again
    while k_end + 1 <= c['k1'] and clock[rows[k_end + 1]] - clock[rows[c['k0']]] <= PR['end_margin_s']:
        k_end += 1
    # labels halfway between two rows (a label on a row clock would leave that row's phase to rounding): release just before its row, landing
    # just after its row (the landing row is the last flight row), motion start just before the capture after the seed
    between = lambda k: round(float(0.5 * (clock[rows[k - 1]] + clock[rows[k]])) if 0 < k < len(rows) else float(clock[rows[min(k, len(rows) - 1)]]) + (0.0005 if k else -0.0005), 4)
    m_end = min(float(clock[rows[w[rest]]]) + PR['motion_end_margin_s'], float(clock[rows[k_end]]))   # the reviewed convention: settle plus a margin
    km = int(np.searchsorted(clock[rows], m_end, side='right')) - 1   # the last row at or before the end of motion
    entry = dict(start_s=round(float(clock[rows[w[seed]]]), 4), end_s=round(float(clock[rows[k_end]]) + 0.0005, 4), seed_row=int(rows[w[seed]]),
                 motion_intervals_s=[[between(w[seed] + 1), between(km + 1)]], release_landing_s=[between(w[release]), between(w[landing] + 1)])
    # the phases the clip will get: series.phases on the rows prepare will make from this entry (clips.plan_clip)
    crow = np.flatnonzero((rows >= rows[w[seed]]) & (clock[rows] <= entry['end_s']))
    cc = clock[rows[crow]]
    ph = phases(dict(motion_review=dict(clip_indices=[[int(k) for k in np.flatnonzero((cc >= lo) & (cc <= hi))] for lo, hi in entry['motion_intervals_s']]),
                     release_landing_review=dict(interval_s=entry['release_landing_s'])), cc, len(cc), 'hand throw')
    fl, sl = np.flatnonzero(ph == 'flight'), np.flatnonzero(ph == 'slide')
    # exceptions for the reviewer
    gap_ms = CFG['analysis']['gap_ms']
    slide_rows = len(sl)
    if slide_rows < CFG['friction']['min_slide_samples']:
        exc.append(f'slide shorter than friction.min_slide_samples: {slide_rows} slide rows ({rest - landing} moving) from the landing to the end of '
                   f'motion (need {CFG["friction"]["min_slide_samples"]})')
    if len(fl) and len(sl) and (t_left[crow[sl[0]]] - t_left[crow[fl[-1]]]) * 1000 >= gap_ms:
        exc.append(f'landing inside a capture gap: {1000 * (t_left[crow[sl[0]]] - t_left[crow[fl[-1]]]):.0f} ms between the last flight and the first slide capture')
    gone = [v for v, tr in c['track'].items() if (tr['area'][seed:rest + 1] < tr['area'][-1] / 3).any()]
    at_edge = [v for v in VIEWS if edge[v][seed:rest + 1].any()]
    if gone or at_edge:
        exc.append('box leaving the view: ' + ', '.join([f'{v} mask lost' for v in gone] + [f'{v} mask at the image border' for v in at_edge]))
    if np.isfinite(cl[j_rest]).all() and np.isfinite(cr[j_rest]).all():
        _, gap = triangulate(cam['left'], cl[j_rest], cam['right'], cr[j_rest])
        if gap * 1000 > PR['cameras_gap_mm']:
            exc.append(f'cameras disagreeing: the rays to the resting box (SAM2 masks) pass {gap * 1000:.0f} mm apart (at most {PR["cameras_gap_mm"]} mm)')
    after = dh[landing + 1:rest + 1]
    bounce = np.isfinite(after).any() and np.nanmax(after) - np.nanmin(dh[landing:landing + 2]) > CFG['friction']['tumble']['bounce_z_mm']
    ratio = [max(a, b) / min(a, b) for a, b in zip(L['area'][landing:rest + 1], L['area'][landing + 1:rest + 1]) if min(a, b) > 0]
    if bounce or (ratio and max(ratio) > CFG['checks']['mask_area_ratio']):
        exc.append('bounce/tumble: ' + (f'height rises {np.nanmax(after) - np.nanmin(dh[landing:landing + 2]):.0f} mm after the landing' if bounce else '')
                   + ('; ' if bounce and ratio and max(ratio) > CFG['checks']['mask_area_ratio'] else '')
                   + (f'mask area changes {max(ratio):.2f}x between neighbouring slide captures' if ratio and max(ratio) > CFG['checks']['mask_area_ratio'] else ''))
    prompts = {}
    for v, tr in c['track'].items():
        im = cv2.imdecode(tr['jpeg'][seed], cv2.IMREAD_COLOR)
        fg = cv2.resize(foreground(im, sc[v]['bg'], sc[v]['level']), (640, 480), interpolation=cv2.INTER_NEAREST).astype(bool)
        m = M[v][seed]
        ys_, xs_ = np.nonzero(m)
        pos, neg = clicks(m, fg)
        prompts[v] = dict(box=[int(max(xs_.min() - 3, 0)), int(max(ys_.min() - 3, 0)), int(min(xs_.max() + 3, 639)), int(min(ys_.max() + 3, 479))], positive=pos, negative=neg)
    c.update(seed=seed, release=release, landing=landing, rest=rest, prompts=prompts, exceptions=exc, height_above_rest_mm=dh,
             entry=dict(entry, prompts=prompts), slide_rows=slide_rows, moving_slide_rows=rest - landing)
    return c


# --------------------------------------------------------------------------------------------------------------------- the proposal
def throw_image(c, rows, clock, f):
    """Check image of one proposed throw: per camera the seed row with the prompt (box yellow, clicks inside green, on the hand red), the
    release, the landing and the first resting row with the backward mask outline, each a crop around the box at twice the size."""
    import cv2
    tiles = []
    for j, what in ((c['seed'], 'seed'), (c['release'], 'release'), (c['landing'], 'landing'), (c['rest'], 'rest')):
        pair = []
        for v in VIEWS:
            tr = c['track'][v]
            im = cv2.convertScaleAbs(cv2.imdecode(tr['jpeg'][j], cv2.IMREAD_COLOR), alpha=2)
            m = masks_of(tr)[j].astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, (0, 255, 0), 1)
            if what == 'seed':
                p = c['prompts'][v]
                cv2.rectangle(im, tuple(p['box'][:2]), tuple(p['box'][2:]), (0, 255, 255), 1)
                for x, y in p['positive']:
                    cv2.circle(im, (x, y), 3, (0, 255, 0), -1)
                for x, y in p['negative']:
                    cv2.circle(im, (x, y), 3, (0, 0, 255), -1)
            cx, cy = tr['centroid'][j] if np.isfinite(tr['centroid'][j]).all() else tr['centroid'][-1]
            cx, cy = int(min(max(cx, 80), 560)), int(min(max(cy, 60), 420))
            crop = cv2.resize(im[cy - 60:cy + 60, cx - 80:cx + 80], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, f'{v} {what} row {int(rows[c["win"][j]])} {clock[rows[c["win"][j]]]:.3f} s', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            pair.append(crop)
        tiles.append(np.hstack(pair))
    return write_image(f, np.vstack(tiles))


def propose(src, out, window=None):
    """overview --propose: the proposed selection of one hand-throw recording, <out>/<collection>_<run>_proposed.json (selection format, an
    existing file is never overwritten), a check image per throw in <out>/<collection>_<run>_proposed/, and the stage checks. The CPU scan runs
    without the GPU lock; the SAM2 tracking takes it. window = (t0, t1): only the rests starting in that stretch (step_start s), written as
    <collection>_<run>_<t0>-<t1>s_proposed.json."""
    from clips import Sam2
    from common import gpu_lock
    src, out = str(src), Path(out)
    source = src.split('data/', 1)[-1].strip('/') if 'data/' in src else src
    name = source.replace('/', '_') + (f'_{window[0]:g}-{window[1]:g}s' if window else '')
    f = out / f'{name}_proposed.json'
    for x in (f, out / f'{name}_proposed'):   # the JSON and its check images: neither is ever overwritten
        if x.exists():
            raise SystemExit(f'{rel(x)} exists: a proposal is never overwritten (move it away to propose again)')
    t0 = time.time()
    ts = timestamps(run_dir(source))
    rows = distinct_rows(ts)
    clock = ts['step_start'] - ts['step_start'][0]
    cam, n, d = geometry(source)
    sc = scan(source, rows)
    cands, dropped = rests(sc, cam, n, d, lambda k: clock[rows[k]])
    inside = lambda t: not window or window[0] <= t <= window[1]
    for c in [c for c in cands if c['k0'] < 2]:   # too close to the recording start for a backward track
        dropped.append(dict(rest_s=[round(float(clock[rows[c['k0']]]), 3), round(float(clock[rows[c['k1']]]), 3)], at_mm=[round(float(x) * 1000) for x in c['X']],
                            rule='recording_start', why='the rest starts in the first two captures of the recording (nothing to track back)'))
    dropped = [x for x in dropped if inside(x['rest_s'][0])]
    cands = [c for c in cands if c['k0'] >= 2 and inside(clock[rows[c['k0']]])]
    for c in cands:
        c['scan'] = {v: dict(bg=sc[v]['bg'], level=sc[v]['level']) for v in VIEWS}
    print(f'{source}: {len(rows)} captures, {len(cands)} rests of the box on the table (CPU scan {time.time() - t0:.0f} s; dropped before tracking: '
          f'{dict(Counter(x["rule"] for x in dropped))})', flush=True)
    t1 = time.time()
    with gpu_lock():
        t_lock = time.time()
        sam = Sam2()
        track_back(source, rows, cands, sc, cam, sam)
        del sam
        gpu_s = time.time() - t_lock
    print(f'SAM2 tracking of {len(cands)} rests: {gpu_s:.0f} s holding the GPU lock (waited {t_lock - t1:.0f} s)', flush=True)
    return write_proposal(source, f, cands, dropped, gpu_s)


def write_proposal(source, f, cands, dropped, gpu_s):
    """Labels, check images and the proposal file f of the tracked rests of one recording (the CPU part after track_back). rests_not_throws
    lists every rest that is not proposed: those dropped before tracking (dropped, from rests), those that are not a throw, and those whose
    labelling failed (rule error; counted in propose_checks)."""
    ts = timestamps(run_dir(source))
    rows = distinct_rows(ts)
    clock = ts['step_start'] - ts['step_start'][0]
    t_left = ts['cam_left_color_hw_ts'][rows].astype(float) / 1e3 - ts['step_start'][0]
    t_right = (ts['cam_right_color_hw_ts'].astype(float) / 1e3 - ts['step_start'][0])[rows]
    cam, n, d = geometry(source)
    records = [r for fp in {x for cs in CFG['clip_sets'].values() for x in cs.get('capture_settings', [])} if path(fp).exists()
               for r in json.loads(path(fp).read_text())['recordings']]
    rec = capture_record(records, source)
    settings = dict(exposure=rec.get('exposure_setting'), gain=rec.get('gain')) if rec else dict(exposure=None, gain=None)
    col, run = source.removeprefix('_excluded/').split('/')
    entries, others = [], []
    folder = f.parent / f.name.replace('.json', '')
    folder.mkdir(parents=True)
    for c in cands:
        where = dict(rest_s=[round(float(clock[rows[c['k0']]]), 3), round(float(clock[rows[c['k1']]]), 3)], at_mm=[round(float(x) * 1000) for x in c['X']])
        if 'track' not in c:
            others.append(dict(where, rule='not_tracked', why='not tracked: the video ended before its prompt row'))
            continue
        try:
            label(c, rows, clock, t_left, t_right, cam, n, d, c['scan'])
            if c['throw']:
                clip = f"hand_c{col.removeprefix('collection')}r{run.removeprefix('run')}_row{c['entry']['seed_row']:05d}"
                img = throw_image(c, rows, clock, folder / f'{clip}.jpg')
        except Exception as err:   # recorded as an error (rule error, a WARNING in propose_checks), not as a rest that is not a throw
            print(f'ERROR labelling the rest at {where["rest_s"][0]} s: {type(err).__name__}: {err}', flush=True)
            others.append(dict(where, rule='error', why=f'labelling failed: {type(err).__name__}: {err}'))
            continue
        if not c['throw']:
            others.append(dict(where, rule='not_a_throw', why=c['why_not']))
            continue
        if rec is None:
            c['exceptions'].append(f'no capture-settings record for {source}: settings unknown (add one before prepare)')
        entries.append(dict(source=source, clip=clip, **c['entry'], settings=settings, reviewed=False,
                            note='Proposed by overview --propose (scripts/propose.py). A reviewer sets reviewed to true after checking it.',
                            proposal=dict(rest_s=[round(float(clock[rows[c['k0']]]), 3), round(float(clock[rows[c['k1']]]), 3)], travel_px=c['travel_px'],
                                          slide_rows=c['slide_rows'], moving_slide_rows=c['moving_slide_rows'],
                                          peak_speed_px_s=c['peak_speed_px_s'], exceptions=c['exceptions'], image=rel(img),
                                          back_track=dict(rows=[int(rows[k]) for k in c['win']],
                                                          **{v: [[None if not np.isfinite(x) else round(float(x), 1) for x in p] for p in c['track'][v]['centroid']] for v in VIEWS},
                                                          height_above_rest_mm=[None if not np.isfinite(x) else round(float(x), 1) for x in c['height_above_rest_mm']]))))
    N = dict(time_base='step_start', source=source,
             note=f'Proposed selection of {source} by overview --propose on {time.strftime("%Y-%m-%d")} (scripts/propose.py, settings: propose section of the config). '
                  'Review the entries listed under exceptions first; every entry carries its check image. Labels are on the step_start clock.',
             settings_used=PR, rests=len(cands), rests_dropped_cpu=dict(Counter(x['rule'] for x in dropped)), gpu_lock_s=round(gpu_s, 1), runs=entries,
             exceptions=[dict(clip=e['clip'], start_s=e['start_s'], reasons=e['proposal']['exceptions'], look=e['proposal']['image']) for e in entries if e['proposal']['exceptions']],
             rests_not_throws=sorted(dropped + others, key=lambda x: x['rest_s'][0]))
    write_json(f, N)
    print(f'PROPOSED {len(entries)} throws in {rel(f)} ({len(N["exceptions"])} with exceptions; tracked but not proposed: '
          f'{", ".join(f"{k} {v}" for k, v in sorted(Counter(x["rule"] for x in others).items())) or "none"})', flush=True)
    return N


def propose_checks(N):
    """Stage checks of one proposal: throws found; the rests not proposed, per rule (all listed in rests_not_throws; a WARNING when rests were
    dropped as a scene detail or a repeat, which could hide a throw, or when labelling failed); and per exception kind the throws that need a
    look."""
    kinds = ('slide shorter', 'landing inside a capture gap', 'box leaving the view', 'cameras disagreeing', 'low-confidence localisation', 'bounce/tumble')
    rules = Counter(x['rule'] for x in N['rests_not_throws'])
    res = [check('throws found', len(N['runs']) > 0, f"{len(N['runs'])} throws from {N['rests']} rests", 'at least one throw', None, N['source'], 'recordings'),
           check('rests not proposed (rests_not_throws)', not (rules['scene_detail'] or rules['repeat'] or rules['error']),
                 ', '.join(f'{k} {v}' for k, v in sorted(rules.items())) or 'none', 'no scene_detail, repeat or error drop (each is listed with its time and place)',
                 None, N['source'], 'recordings', x=dict(rules))]
    for kind in kinds:
        bad = [e for e in N['runs'] if any(x.startswith(kind) for x in e['proposal']['exceptions'])]
        res.append(check(f'proposals: {kind}', not bad, f"{len(bad)} of {len(N['runs'])} throws" + (': ' + ', '.join(e['clip'] for e in bad[:6]) + (' ...' if len(bad) > 6 else '') if bad else ''),
                         'none', bad[0]['proposal']['image'] if bad else None, N['source'], 'recordings', x=[e['clip'] for e in bad]))
    return res
