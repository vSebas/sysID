"""Recordings and clips: overview of a recording (timing summary, review video, contact sheet, seed frames), the clip index of the reviewed
selections, and clip preparation (rows, colour images, aligned depth, SAM2 masks) into the prepare/ part of a clip folder (layout:
common.CLIP_FILES; the record input.json at the top is written last, so its presence means the clip is prepared).

Recording layout: data/<collectionNNN>/<run>/{metadata.yml, trajectory.hdf5, left_color.mp4, right_color.mp4, left_depth.npz, right_depth.npz}.
Clocks (seconds since the first trajectory row): step_start (recording loop, the clock of the review labels) and left_color_capture
(timestamps/cam_left_color_hw_ts / 1000, the actual left capture time; the `times` of the clip images). Rows of a clip are distinct left captures (a new
cam_left_color_hw_frame AND a later cam_left_color_hw_ts). Cameras: K from the colour stream, W = base_from_camera from the recorded multi-board
calibration (world = robot base, z up). Exposure settings are in 100 us units and are not stored in the recordings (capture-settings file).

Selection JSON (one per clip set, see configs/pipeline.yaml clip_sets):
{"time_base": "step_start", "note": "...",
 "runs": [{"source": "collection226/run1", "clip": "hand80_c226r1", "start_s": 5.499, "end_s": 6.45, "seed_row": 150,
           "settings": {"exposure": 80, "gain": 80},                       # must equal the capture-settings record (null/null = auto)
           "prompts": {"left": {"box": [x0, y0, x1, y1], "positive": [[x, y]], "negative": [[x, y]],    # pixels of the seed row
                                "tray": {"box": [...], "positive": [...], "negative": [...]}},      # optional (tray clips): the tray's own prompt
                       "right": {...}},
           "motion_intervals_s": [[5.55, 6.05]], "release_landing_s": [5.66, 5.84],   # review labels on the time_base clock
           "calibration_from": "collection223/run11",                      # optional: metadata.yml of another run (run without its own)
           "segment": "slow tilt",                                          # optional (tray clips): kind of motion, a review label for the tray report
           "note": "..."}]}
A clip name starts with what moves the box (hand, tray, dust, robot), e.g. hand60_c227r1a; the analysis takes the motion type from it.
The seed row is the distinct row closest to start_s; the clip runs from it to the last distinct row with clock <= end_s; SAM2 is prompted on the
seed row of each view and propagated forward (the box, and with a tray prompt also the tray, each on its own); long clips in chunks of
prepare.sam2_chunk_frames rows, each chunk seeded with the last mask of the one before.
"""
import hashlib, json, os, re, tempfile, time
from pathlib import Path
import numpy as np
from common import CFG, CLIP_FILES, ROOT, VIEWS, path, rel, write_json, write_image, clip_file

PREP = CFG['prepare']
SOURCE_FILES = ('metadata.yml', 'trajectory.hdf5', 'left_color.mp4', 'right_color.mp4', 'left_depth.npz', 'right_depth.npz')
MOTION = {'hand': 'hand throw', 'tray': 'robot tray', 'dust': 'hand-held dustpan', 'robot': 'robot hold'}


def run_dir(source):
    return path(CFG['paths']['data']) / source


# --------------------------------------------------------------------------------------------------------------------- recordings
def cameras(meta):
    """K (colour intrinsics) and W = base_from_camera per view from metadata.yml: every board observation gives one estimate, weighted by
    sqrt(n_corners) copies; rotations averaged by the Markley quaternion mean, translations by the mean."""
    from scipy.spatial.transform import Rotation
    anchor = meta['calibration']['world_anchoring']
    graph = {k: np.array(v) for k, v in anchor['pattern_to_anchor'].items()}
    graph[anchor['anchor_pattern_id']] = np.eye(4)
    out = {}
    for view in VIEWS:
        ci = meta['camera_info'][view]['color_intrinsics']
        K = np.array([[ci['fx'], 0, ci['ppx']], [0, ci['fy'], ci['ppy']], [0, 0, 1.]])
        est = []
        for ob in meta['calibration']['cameras'][view]['observations']:
            if ob['pattern_id'] in graph:
                T = np.array(ob['pattern_to_camera']) @ np.linalg.inv(graph[ob['pattern_id']])
                est.extend([T] * max(int(round(np.sqrt(ob['n_corners']))), 1))
        if not est:
            raise ValueError(f'{view}: no calibration observation of a board in the anchoring graph')
        qs = Rotation.from_matrix(np.stack(est)[:, :3, :3]).as_quat()
        avg = np.eye(4)
        avg[:3, :3] = Rotation.from_quat(np.linalg.eigh(qs.T @ qs)[1][:, -1]).as_matrix()
        avg[:3, 3] = np.mean(np.stack(est)[:, :3, 3], axis=0)
        out[view] = {'K': K.tolist(), 'W': (np.array(anchor['anchor_to_base']) @ np.linalg.inv(avg)).tolist()}
    return out


def timestamps(src, cams=VIEWS):
    """step_start and, per camera (cams=None: every camera of the recording), the colour and depth hardware capture times (ms) and frame
    counters from trajectory.hdf5."""
    import h5py
    with h5py.File(Path(src) / 'trajectory.hdf5', 'r') as h:
        ts = h['timestamps']
        if cams is None:
            cams = sorted({k[4:-len('_color_hw_ts')] for k in ts if k.startswith('cam_') and k.endswith('_color_hw_ts')})
        keys = ['step_start'] + [f'cam_{c}_{s}_hw_{k}' for c in cams for s in ('color', 'depth') for k in ('ts', 'frame') if f'cam_{c}_{s}_hw_{k}' in ts]
        return {k: ts[k][:] for k in keys}


def captures(ts, cam):
    """Distinct colour captures of one camera (a new frame counter): their row indices and the spacing between consecutive ones (ms)."""
    new = np.flatnonzero(np.r_[True, np.diff(ts[f'cam_{cam}_color_hw_frame']) != 0])
    return new, np.diff(ts[f'cam_{cam}_color_hw_ts'].astype(float)[new])


def timing(src, ts, gap_ms=60.0, gaps=False):
    """Timing summary of one recording (from trajectory.hdf5 only): rows, duration and loop rate; per camera the distinct frames saved, their
    rate and spacing, sensor frames never saved, the number of gaps above gap_ms and the largest RGB-depth offset; the left/right capture
    offset. gaps=True also lists every gap with its time. Returns the lines."""
    t = ts['step_start'].astype(float)
    t -= t[0]
    step = np.diff(t) * 1000
    lines = [f'{src}: {len(t)} rows, {t[-1]:.2f} s, loop rate {len(step) / t[-1]:.2f} Hz, host step ms median {np.median(step):.1f} max {step.max():.1f}']
    cams = sorted(k[4:-len('_color_hw_ts')] for k in ts if k.startswith('cam_') and k.endswith('_color_hw_ts'))
    for c in cams:
        new, d = captures(ts, c)
        stamp = ts[f'cam_{c}_color_hw_ts'].astype(float)
        skipped = np.diff(ts[f'cam_{c}_color_hw_frame'][new].astype(np.int64)) - 1
        bad = np.flatnonzero(d > gap_ms)
        line = (f'  {c:6s} distinct {len(new)}/{len(t)} ({len(new) / t[-1]:.1f} Hz), spacing ms median {np.median(d):.1f} p95 {np.percentile(d, 95):.1f} '
                f'max {d.max():.1f}, sensor frames never saved {int(skipped.clip(0).sum())}, gaps > {gap_ms:.0f} ms: {len(bad)}')
        if f'cam_{c}_depth_hw_ts' in ts:
            line += f', |RGB-depth| ms max {np.abs(stamp - ts[f"cam_{c}_depth_hw_ts"]).max():.1f}'
        lines.append(line)
        if gaps:
            lines += [f'      gap {d[i]:6.1f} ms at t = {t[new[i]]:.3f} s (rows {new[i]}-{new[i + 1]})' for i in bad]
    if 'left' in cams and 'right' in cams:
        off = np.abs(ts['cam_right_color_hw_ts'].astype(float) - ts['cam_left_color_hw_ts'].astype(float))
        lines.append(f'  |right-left| capture offset ms median {np.median(off):.1f} max {off.max():.1f}')
    return lines


def overview(src, out, period_s=1.0, gap_ms=60.0, gaps=False, window=None):
    """Overview of one recording for choosing clips by eye. Prints the timing summary (timing(); gaps=True with every gap above gap_ms), then
    writes two review aids, both left | right, brightened for viewing only, labelled with the step_start time and row: <run>.mp4, every row
    at full size, written at the recording's mean loop rate so the player time is close to the step_start time, each view marked when its row
    repeats the previous capture or follows a capture gap > 60 ms; and <run>.jpg, a contact sheet with one pair every period_s for readers
    that cannot play a video, each tile listing the gaps per view up to the next tile. With window = (t0, t1) (step_start clock) only an extra
    contact sheet of that stretch is written, <run>_<t0>-<t1>s.jpg, and no video."""
    import cv2
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ts = timestamps(src, cams=None)
    print('\n'.join(timing(src, ts, gap_ms, gaps)), flush=True)
    t = ts['step_start'].astype(float) - ts['step_start'][0]
    gap = {}   # per view and row: ms since the previous distinct capture (0 for the first), nan when the row repeats a capture
    for v in VIEWS:
        new, d = captures(ts, v)
        gap[v] = np.full(len(t), np.nan)
        gap[v][new] = np.r_[0.0, d]
    caps = {v: cv2.VideoCapture(str(src / f'{v}_color.mp4')) for v in VIEWS}
    n = min(int(caps['left'].get(cv2.CAP_PROP_FRAME_COUNT)), len(t))
    lo, hi = window or (0, t[-1])
    want = sorted({int(np.argmin(abs(t - x))) for x in np.arange(lo, hi, period_s)})
    end = min(int(np.argmin(abs(t - hi))), n - 1)
    name = f'{src.parent.name}_{src.name}'
    sheet_name = f'{name}_{lo:g}-{hi:g}s.jpg' if window else f'{name}.jpg'
    font, yellow, red, grey = cv2.FONT_HERSHEY_SIMPLEX, (0, 255, 255), (0, 0, 255), (200, 200, 200)
    raw = out / f'{name}.raw.mp4'   # OpenCV writes MPEG-4; ffmpeg (when installed) turns it into H.264, which every player opens
    video = None if window else cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), (len(t) - 1) / t[-1], (1280, 480))
    tiles = []
    for j in range(end + 1):
        ims = {}
        for v, c in caps.items():
            ok, im = c.read()
            ims[v] = im if ok else np.zeros((480, 640, 3), np.uint8)
        pair = np.hstack([ims[v] for v in VIEWS])
        pair = cv2.convertScaleAbs(pair, alpha=min(4.0, 90.0 / max(pair.mean(), 1)), beta=0)
        if video is not None:
            frame = pair.copy()
            cv2.putText(frame, f'{t[j]:.3f} s  row {j}', (8, 26), font, 0.8, yellow, 2)
            for k, v in enumerate(VIEWS):
                g = gap[v][j]
                mark = (f'{v}: repeated frame', grey) if np.isnan(g) else (f'{v}: gap {g:.0f} ms before this frame', red) if g > 60 else (v, yellow)
                cv2.putText(frame, mark[0], (k * 640 + 8, 470), font, 0.6, mark[1], 2)
            video.write(frame)
        if j in want:
            nxt = want[want.index(j) + 1] if j != want[-1] else end
            tile = cv2.resize(pair, (640, 240))
            cv2.putText(tile, f'{t[j]:.1f}s r{j}', (4, 16), font, 0.5, yellow, 1)
            count = {v: int((gap[v][j + 1:nxt + 1] > 60).sum()) for v in VIEWS}
            if any(count.values()):
                cv2.putText(tile, 'gaps ' + ' '.join(f'{v[0].upper()}{c}' for v, c in count.items()), (4, 34), font, 0.5, red, 1)
            tiles.append(tile)
    if video is not None:
        video.release()
        import shutil, subprocess
        final = out / f'{name}.mp4'
        if shutil.which('ffmpeg') and subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-c:v', 'libx264', '-crf', '20', '-pix_fmt',
                                                   'yuv420p', str(final)]).returncode == 0:
            raw.unlink()
        else:
            raw.replace(final)
    rows = (len(tiles) + 3) // 4
    sheet = np.zeros((rows * 240, 4 * 640, 3), np.uint8)
    for k, im in enumerate(tiles):
        sheet[(k // 4) * 240:(k // 4 + 1) * 240, (k % 4) * 640:(k % 4 + 1) * 640] = im
    cv2.imwrite(str(out / sheet_name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return dict(run=f'{src.parent.name}/{src.name}', duration_s=round(float(t[-1]), 2), rows=len(t), video_frames=n,
                gaps_over_60ms={v: int((gap[v] > 60).sum()) for v in VIEWS}, video=None if window else f'{name}.mp4', sheet=sheet_name)


def overview_checks(src):
    """Overview checks of one recording (thresholds: checks in the config): per camera the share of frames the sensor produced that the recording
    never saved (frame-counter steps between saved captures), and the longest gap between two saved captures."""
    from common import check
    K, src = CFG['checks'], Path(src)
    ts, name = timestamps(src), f'{src.parent.name}_{src.name}'
    lost, gap = {}, {}
    for v in VIEWS:
        new, d = captures(ts, v)
        skipped = int((np.diff(ts[f'cam_{v}_color_hw_frame'][new].astype(np.int64)) - 1).clip(0).sum())
        lost[v], gap[v] = skipped / (len(new) + skipped), float(d.max())
    return [check('frames lost', max(lost.values()) <= K['frames_lost_share'], ', '.join(f'{v} {100 * x:.1f}%' for v, x in lost.items())
                  + ' of the frames the camera produced were never saved', f"at most {100 * K['frames_lost_share']:g}% per camera",
                  f'{name}.mp4 (rows marked "gap") and the timing summary above', x=lost),
            check('longest capture gap', max(gap.values()) <= K['capture_gap_ms'], ', '.join(f'{v} {x:.0f} ms' for v, x in gap.items()),
                  f"at most {K['capture_gap_ms']:g} ms per camera", f'the gap list (overview --gaps) and {name}.mp4', x=gap)]


def prepare_checks(rec):
    """Prepare checks of one prepared clip, from its files, so clips kept from earlier runs are checked too (thresholds: checks in the config):
    rows with an empty mask; the largest mask-area ratio between neighbouring rows while the box is still or sliding (in the hand or in the air
    its outline changes fast for real); and at rest the share of mask pixels at table depth, i.e. less than poses.table_filter.margin_mm above
    the table plane of the clip's own raw depth (poses.table_plane; the depth is there at this stage, so the check needs no later one). A clip
    with tray masks also gets the rows with an empty tray mask and the largest tray-mask area ratio between neighbouring rows. A proposed entry
    (overview --propose) also gets a WARNING until a reviewer sets reviewed: true (with the exceptions it still lists), and the largest gap
    between its mask centroids and the proposal's backward SAM2 track on the common rows."""
    from common import check
    from poses import table_filter
    from series import phases
    K, o = CFG['checks'], path(rec['folder'])
    meta, im, dz = json.loads(clip_file(o, 'record').read_text()), np.load(clip_file(o, 'images')), np.load(clip_file(o, 'depth'))
    ph = phases(meta, im['step_start_s'], len(im['rows']), rec['motion'])
    still, rest = [k for k in range(len(ph)) if ph[k] in ('slide', 'rest', 'before')], [k for k in range(len(ph)) if ph[k] == 'rest']
    empty, jump, share = {}, {}, {}
    for v in VIEWS:
        masks = np.unpackbits(np.load(clip_file(o, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
        area = masks.reshape(len(masks), -1).sum(1).astype(float)
        empty[v] = int((area == 0).sum())
        r = [(max(area[a], area[b]) / min(area[a], area[b]), a) for a, b in zip(still, still[1:]) if b == a + 1 and min(area[a], area[b]) > 0]
        jump[v] = max(r) if r else None
        depth = dz[v].astype(np.float32) * float(dz['scale_m_per_unit'])
        _, px, _, plane = table_filter(masks, depth, np.array(meta['cameras'][v]['K'], float), np.array(meta['cameras'][v]['W'], float),
                                       CFG['poses']['table_filter']['margin_mm'], 0)
        with_depth = sum(int((masks[k].astype(bool) & (depth[k] > 0)).sum()) for k in rest)
        share[v] = float(px[rest, 1].sum()) / with_depth if rest and with_depth and 'normal' in plane else None
    look = f"{rel(clip_file(o, 'mask_check'))} (prepare --mask-check)"
    J, S = K['mask_area_ratio'], K['table_px_share_rest']
    out = [check('rows with an empty mask', max(empty.values()) <= K['empty_mask_rows'], ', '.join(f'{v} {k} of {len(area)}' for v, k in empty.items()),
                 f"at most {K['empty_mask_rows']} per camera" if K['empty_mask_rows'] else 'none', look, rec['clip'], x=empty),
           check('mask area change between neighbouring rows (box still or sliding)', all(j is None or j[0] <= J for j in jump.values()),
                 ', '.join(f'{v} {j[0]:.2f}x (clip indices {j[1]}-{j[1] + 1})' if j else f'{v} not checked' for v, j in jump.items()), f'at most {J:g}x',
                 look, rec['clip'], x={v: j and round(j[0], 3) for v, j in jump.items()})]
    if rest:
        out.append(check('mask pixels at table depth at rest', all(s is None or s <= S[v] for v, s in share.items()),
                         ', '.join(f'{v} {100 * s:.0f}%' if s is not None else f'{v} not checked (no table plane)' for v, s in share.items()),
                         'at most ' + ', '.join(f'{100 * S[v]:g}% {v}' for v in VIEWS), look, rec['clip'], x=share))
    pr = rec['entry'].get('proposal')
    if pr is not None:   # proposed entries (overview --propose) are used only after review: reviewed true, set by hand in the selection file
        ok = rec['entry'].get('reviewed') is True
        out.append(check('proposed entry reviewed', ok, 'reviewed' if ok else 'not reviewed; exceptions still listed: ' + ('; '.join(pr.get('exceptions') or []) or 'none'),
                         'reviewed: true in the selection entry (set by the reviewer)', pr.get('image'), rec['clip']))
    bt = (pr or {}).get('back_track')
    if bt:   # proposed entries: the masks from the seed prompt must follow the box the proposal tracked back from its rest
        at, dev = {int(r): i for i, r in enumerate(bt['rows'])}, {}
        for v in VIEWS:
            masks = np.unpackbits(np.load(clip_file(o, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
            d = []
            for k, r in enumerate(im['rows']):
                q = bt[v][at[int(r)]] if int(r) in at else None
                ys, xs = np.nonzero(masks[k])
                if q and q[0] is not None and len(xs):
                    d.append(float(np.hypot(xs.mean() - q[0], ys.mean() - q[1])))
            dev[v] = max(d) if d else None
        out.append(check('masks follow the proposal (forward SAM2 against its backward track)', all(x is not None and x <= K['proposal_track_px'] for x in dev.values()),
                         ', '.join(f'{v} largest centroid gap {x:.0f} px' if x is not None else f'{v} no common row' for v, x in dev.items()),
                         f"at most {K['proposal_track_px']:g} px per camera", f"{look} and {(rec['entry'].get('proposal') or {}).get('image')}", rec['clip'], x=dev))
    if all(clip_file(o, 'tray_masks', v).exists() for v in VIEWS):   # tray clips: the tray masks, every row (the tray moves little between rows)
        tempty, tjump = {}, {}
        for v in VIEWS:
            area = np.unpackbits(np.load(clip_file(o, 'tray_masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480 * 640).sum(1).astype(float)
            tempty[v] = int((area == 0).sum())
            r = [(max(a, b) / min(a, b), k) for k, (a, b) in enumerate(zip(area, area[1:])) if min(a, b) > 0]
            tjump[v] = max(r) if r else None
        T = K['tray_mask_area_ratio']
        out += [check('rows with an empty tray mask', max(tempty.values()) == 0, ', '.join(f'{v} {k} of {len(area)}' for v, k in tempty.items()), 'none', look, rec['clip'], x=tempty),
                check('tray mask area change between neighbouring rows', all(j is None or j[0] <= T for j in tjump.values()),
                      ', '.join(f'{v} {j[0]:.2f}x (clip indices {j[1]}-{j[1] + 1})' if j else f'{v} not checked' for v, j in tjump.items()), f'at most {T:g}x',
                      look, rec['clip'], x={v: j and round(j[0], 3) for v, j in tjump.items()})]
    return out


def seed_frames(src, out, t0):
    """Aid for writing the SAM2 box prompt of a selection entry: <run>_seed_<view>.png of the row closest to step_start time t0, each view at
    twice the size and brightened (viewing only) with a pixel grid (grey every 20 px, white and labelled every 100 px, in pixels of the original
    640x480 image) to read the box rectangle [x0, y0, x1, y1] from."""
    import cv2
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = timestamps(src)['step_start'].astype(float)
    row = int(np.argmin(abs(s - s[0] - t0)))
    files = []
    for v in VIEWS:
        c = cv2.VideoCapture(str(src / f'{v}_color.mp4'))
        c.set(cv2.CAP_PROP_POS_FRAMES, row)
        im = cv2.resize(cv2.convertScaleAbs(c.read()[1], alpha=3), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for x in range(0, 640, 20):
            cv2.line(im, (2 * x, 0), (2 * x, 959), (255, 255, 255) if x % 100 == 0 else (90, 90, 90), 1)
            if x % 100 == 0:
                cv2.putText(im, str(x), (2 * x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        for y in range(0, 480, 20):
            cv2.line(im, (0, 2 * y), (1279, 2 * y), (255, 255, 255) if y % 100 == 0 else (90, 90, 90), 1)
            if y % 100 == 0:
                cv2.putText(im, str(y), (3, 2 * y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        files.append(f'{src.parent.name}_{src.name}_seed_{v}.png')
        cv2.imwrite(str(out / files[-1]), im)
    return dict(run=f'{src.parent.name}/{src.name}', row=row, step_start_s=round(float(s[row] - s[0]), 3), files=files)


# --------------------------------------------------------------------------------------------------------------------- clip index
def capture_record(records, source):
    """Record of data/<collectionNNN>/<run folder> in a capture-settings file (run stored as an int for runN folders, else the folder name)."""
    col, name = source.removeprefix('_excluded/').split('/')
    run = int(name[3:]) if name.startswith('run') and name[3:].isdigit() else name
    return next((r for r in records if r.get('collection') == int(col.removeprefix('collection')) and r.get('run') == run), None)


def setting_label(record, exposure, gain):
    """Setting of a recording as shown in the reports: '<ms> ms / gain <g>', 'auto (reported)' or 'assumed auto, not recorded'."""
    r = record or {}
    if exposure is None:
        auto = r.get('how_known') == 'assumed' or r.get('auto_exposure') is None
        return dict(label='assumed auto, not recorded' if auto else 'auto (reported)', exposure_ms=None, gain=None, how_known='assumed' if auto else 'reported')
    return dict(label=f'{exposure * 0.1:g} ms / gain {gain}', exposure_ms=exposure * 0.1, gain=gain, how_known=r.get('how_known') or 'reported')


def motion_of(clip):
    """What moves the box in a clip, from the start of its name: hand..., tray..., dust... or robot...."""
    m = re.match('|'.join(MOTION), clip)
    if not m:
        raise SystemExit(f'clip name {clip!r} must start with what moves the box: {", ".join(MOTION)} (for example hand60_c227r1a)')
    return MOTION[m.group(0)]


def clip_set(set_name):
    """The config entry of a clip set; a clear message when the name is not in the config in use."""
    if set_name not in CFG['clip_sets']:
        raise SystemExit(f'No clip set {set_name!r} in the config. Clip sets there: {", ".join(CFG["clip_sets"])}')
    return CFG['clip_sets'][set_name]


def clip_index(set_name):
    """Records of one clip set, in selection order: clip, source, folder (<set folder>/<clip>), date (metadata started_at), motion (from the
    clip-name prefix), setting and the selection entry."""
    import yaml
    cs = clip_set(set_name)
    sel = json.loads(path(cs['selection']).read_text())
    records = [r for f in cs.get('capture_settings', []) if path(f).exists() for r in json.loads(path(f).read_text())['recordings']]
    out = []
    for e in sel['runs']:
        src, clip = e['source'], e['clip']
        own = run_dir(src) / 'metadata.yml'
        meta_file = own if own.exists() else run_dir(e.get('calibration_from') or src) / 'metadata.yml'
        meta = yaml.safe_load(meta_file.read_text()) if meta_file.exists() else {}
        rec = capture_record(records, src)
        st = setting_label(rec, e['settings']['exposure'], e['settings']['gain'])
        out.append(dict(clip=clip, source=src, folder=rel(path(cs['folder']) / clip), set=set_name, date=str(meta.get('started_at', ''))[:10],
                        motion=motion_of(clip), setting=st['label'], exposure_ms=st['exposure_ms'], gain=st['gain'], how_known=st['how_known'], entry=e))
    return out


def all_clips(sets=None):
    """Records of several clip sets (default: every set except the robot check), in config order, each set in its selection order."""
    return [r for s in (sets or [k for k in CFG['clip_sets'] if k != 'collection224_robot']) for r in clip_index(s)]


# --------------------------------------------------------------------------------------------------------------------- preparation
def check_entry(e, records):
    """Selection entry (source/clip format) against the capture settings and the recording; raises ValueError with the reason."""
    where = f'selection entry {e.get("clip")!r}'
    motion_of(str(e.get('clip')))
    need = {'source', 'clip', 'start_s', 'end_s', 'settings', 'prompts'}
    if need - set(e):
        raise ValueError(f'{where}: missing {sorted(need - set(e))}')
    if not e['end_s'] > e['start_s']:
        raise ValueError(f'{where}: need start_s < end_s')
    if e['end_s'] - e['start_s'] > PREP['long_clip_s']:   # allowed; only pointed out, since a long window is usually a typo or two throws
        print(f'NOTE {where}: {e["end_s"] - e["start_s"]:.2f} s is longer than the usual single throw ({PREP["long_clip_s"]} s); prepared as given')
    rec = capture_record(records, e['source'])
    if rec is None and not e.get('calibration_from'):
        raise ValueError(f'{where}: {e["source"]} has no capture-settings record (settings unknown)')
    expected = (None, None) if rec is None else (rec.get('exposure_setting'), rec.get('gain'))
    if (e['settings']['exposure'], e['settings']['gain']) != expected:
        raise ValueError(f'{where}: settings {e["settings"]} differ from the capture-settings record {expected} (exposure in 100 us units)')
    for v in VIEWS:
        tray = e['prompts'][v].get('tray')
        for what, p in [('box', e['prompts'][v])] + ([('tray', tray)] if tray else []):
            if p.get('box') is None and not p.get('positive'):
                raise ValueError(f'{where} {v}: SAM2 prompt of the {what} needs a box or a positive click')
    return rec


PREPARED_FROM = ('source', 'clip', 'start_s', 'end_s', 'seed_row', 'settings', 'prompts', 'motion_intervals_s', 'release_landing_s', 'calibration_from')


def entry_changes(record, e):
    """Fields of the selection entry e that differ from the entry a prepared clip was made from (its input.json record): the fields prepare
    bakes into a clip (PREPARED_FROM; the tray prompt is part of prompts). A seed_row the entry states is compared with the seed row the clip
    was prepared with (start_s decides the seed when it is not stated), and an empty label list equals a missing one. Review notes, segment,
    reviewed and the proposal block are not baked in and are not compared."""
    old = record['selection']['entry']
    same = lambda k, a, b: (b is None or b == record['seed_row']) if k == 'seed_row' else \
        (a or None) == (b or None) if k in ('motion_intervals_s', 'release_landing_s', 'calibration_from') else a == b
    return [k for k in PREPARED_FROM if not same(k, old.get(k), e.get(k))]


def depth_frame_shift():
    """prepare.depth_frame_shift per camera, in frames (0 where not set: clips prepared before the setting existed had no shift)."""
    s = PREP.get('depth_frame_shift') or {}
    return {v: int(s.get(v, 0)) for v in VIEWS}


def plan_clip(e, time_base):
    """Rows, capture times, depth validity and timestamp diagnostics of one selection entry (nothing written). With a depth frame shift k
    (prepare.depth_frame_shift) a row's depth is its camera's depth frame k captures later by the frame counter; when that frame was never
    saved (a capture gap) or lies past the recording's end, the row gets no depth (zeroed and flagged, as over depth_offset_limit_ms), never a
    frame from another time. The RGB-depth offset test stays on the row's own recorded colour/depth pair."""
    import cv2, yaml
    src = run_dir(e['source'])
    meta_src = run_dir(e.get('calibration_from') or e['source'])
    missing = [f for f in SOURCE_FILES if not ((meta_src if f == 'metadata.yml' else src) / f).is_file()]
    if missing:
        raise ValueError(f'{e["clip"]}: missing {missing} in {src}')
    meta = yaml.safe_load((meta_src / 'metadata.yml').read_text())
    ts = timestamps(src)
    n = len(ts['step_start'])
    for v in VIEWS:
        cap = cv2.VideoCapture(str(src / f'{v}_color.mp4'))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if count != n:
            raise ValueError(f'{e["clip"]} {v}: {count} video frames for {n} trajectory rows')
    s0 = ts['step_start'][0]
    clocks = dict(step_start=ts['step_start'] - s0, left_color_capture=ts['cam_left_color_hw_ts'] / 1e3 - s0)
    new_frame, new_time = np.r_[True, np.diff(ts['cam_left_color_hw_frame']) != 0], np.r_[True, np.diff(ts['cam_left_color_hw_ts']) > 0]
    distinct, disagree = np.flatnonzero(new_frame & new_time), np.flatnonzero(new_frame != new_time)
    clock = clocks[time_base]
    seed = int(distinct[np.argmin(np.abs(clock[distinct] - e['start_s']))])
    if e.get('seed_row') is not None and seed != e['seed_row']:
        raise ValueError(f'{e["clip"]}: the distinct row closest to start_s is {seed}, not seed_row {e["seed_row"]}')
    rows = distinct[(distinct >= seed) & (clock[distinct] <= e['end_s'])]
    times = clocks['left_color_capture'][rows]
    offsets = {v: ts[f'cam_{v}_color_hw_ts'][rows] - ts[f'cam_{v}_depth_hw_ts'][rows] for v in VIEWS}   # ms, colour minus depth
    valid = {v: np.abs(offsets[v]) <= PREP['depth_offset_limit_ms'] for v in VIEWS}
    shift, depth_rows, gone = depth_frame_shift(), {}, {}
    for v in VIEWS:   # the trajectory row holding each row's depth frame, k captures later by this camera's depth frame counter
        frame = ts[f'cam_{v}_depth_hw_frame']
        u, first = np.unique(frame, return_index=True)
        want = frame[rows] + shift[v]
        i = np.minimum(np.searchsorted(u, want), len(u) - 1)
        gone[v] = u[i] != want
        depth_rows[v] = np.where(gone[v], rows, first[i]) if shift[v] else rows
        valid[v] = valid[v] & ~gone[v]
    camera_offset_ms = ts['cam_right_color_hw_ts'][rows] - ts['cam_left_color_hw_ts'][rows]
    idx = lambda lo, hi: [int(k) for k in np.flatnonzero((clock[rows] >= lo) & (clock[rows] <= hi))]
    pct = lambda x: [round(float(np.percentile(np.abs(x), q)), 3) for q in (50, 95, 100)]
    diag = dict(rows_excluded_frame_time_disagree_in_clip=[int(r) for r in disagree if rows[0] <= r <= rows[-1]],
                clip_capture_dt_ms_median_max=[round(float(np.median(np.diff(times)) * 1e3), 2), round(float(np.max(np.diff(times)) * 1e3), 2)],
                right_minus_left_capture_ms_abs_p50_p95_max=pct(camera_offset_ms))
    depth = {v: dict(rgb_depth_offset_ms_abs_p50_p95_max=pct(offsets[v]), limit_ms=PREP['depth_offset_limit_ms'],
                     invalid_clip_indices=[int(k) for k in np.flatnonzero(~valid[v])], frame_shift=shift[v],
                     shifted_frame_missing_clip_indices=[int(k) for k in np.flatnonzero(gone[v])]) for v in VIEWS}
    return dict(src=src, meta=meta, n=n, rows=rows, times=times, step_start_s=clocks['step_start'][rows], right_capture_s=ts['cam_right_color_hw_ts'][rows] / 1e3 - s0,
                camera_offset_ms=camera_offset_ms, offsets=offsets, valid=valid, shift=shift, depth_rows=depth_rows, diag=diag, depth=depth, seed_clock_s=float(clock[seed]),
                motion_rows=[idx(lo, hi) for lo, hi in e.get('motion_intervals_s', [])],
                release_rows=idx(*e['release_landing_s']) if e.get('release_landing_s') else None)


def decode(video, rows, n):
    """BGR frames of the given rows (sequential grab, retrieve only the wanted rows)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
        raise ValueError(f'{video}: frame count changed')
    frames, wanted, j = [], {int(r) for r in rows}, 0
    while j <= rows[-1] and cap.grab():
        if j in wanted:
            ok, im = cap.retrieve()
            if not ok or im.shape != (480, 640, 3):
                raise ValueError(f'{video}: cannot decode row {j}')
            frames.append(im.copy())
        j += 1
    cap.release()
    return np.array(frames)


def depth_frames(npz, rows):
    """The frames `rows` of a recording's depth array (npz member data.npy), decompressed in one streaming pass that stops at the last wanted
    frame and keeps only the wanted ones (np.load decompresses the whole recording into memory)."""
    import zipfile
    from numpy.lib import format as npf
    want = set(int(r) for r in rows)
    with zipfile.ZipFile(npz) as z, z.open('data.npy') as f:
        version = npf.read_magic(f)
        shape, fortran, dtype = npf.read_array_header_1_0(f) if version == (1, 0) else npf.read_array_header_2_0(f)
        if fortran:
            raise ValueError(f'{npz}: depth stored in Fortran order')
        size, got = int(np.prod(shape[1:])) * dtype.itemsize, {}
        for j in range(max(want) + 1):
            b = f.read(size)
            if j in want:
                got[j] = np.frombuffer(b, dtype).reshape(shape[1:])
    return np.stack([got[int(r)] for r in rows])


class Sam2:
    """SAM2.1 video predictor (prepare.sam2_checkpoint / sam2_config; tiny in the stored runs): one prompt on the first image, propagated forward
    over the given images (BF16 where the GPU supports it natively, else FP16; frames written as JPEG quality 95). SAM2 holds every frame of a
    propagation in memory (about 12 MB each), so a clip longer than prepare.sam2_chunk_frames is propagated in chunks of that many images, each
    chunk starting on the last image of the one before and seeded with its mask (a clip within one chunk is propagated exactly as before)."""
    def __init__(self):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.torch = torch
        self.sam = build_sam2_video_predictor(PREP['sam2_config'], str(path(PREP['sam2_checkpoint'])), device='cuda')
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

    def masks(self, images, prompt):
        chunk = PREP.get('sam2_chunk_frames') or len(images)
        out = self.propagate(images[:chunk], prompt=prompt)
        while len(out) < len(images):
            start = len(out) - 1   # the next chunk starts on the last image done, seeded with its mask
            out = np.concatenate([out, self.propagate(images[start:start + chunk], mask=out[-1])[1:]])
        return out

    def propagate(self, images, prompt=None, mask=None):
        """Masks of the images, from a prompt (box / clicks) or a mask on the first image."""
        import cv2, gc
        torch = self.torch
        out = np.zeros((len(images), 480, 640), bool)
        with tempfile.TemporaryDirectory(prefix='sia_sam2_') as folder:
            for k, im in enumerate(images):
                cv2.imwrite(f'{folder}/{k:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
                state = self.sam.init_state(video_path=folder, offload_video_to_cpu=True, offload_state_to_cpu=len(images) >= PREP['sam2_offload_state_from_frames'])
                if mask is not None:
                    _, _, logits = self.sam.add_new_mask(state, 0, 1, mask)
                else:
                    pos, neg = prompt.get('positive') or [], prompt.get('negative') or []
                    clicks = [list(map(float, c)) for c in pos + neg]
                    points = np.array(clicks, dtype=np.float32).reshape(-1, 2) if clicks else None
                    labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32) if clicks else None
                    box = None if prompt.get('box') is None else np.array(prompt['box'], dtype=np.float32).reshape(4)
                    _, _, logits = self.sam.add_new_points_or_box(state, 0, 1, points=points, labels=labels, box=box)
                out[0] = (logits[0, 0] > 0).cpu().numpy()
                if len(images) > 1:
                    for idx, _, logits in self.sam.propagate_in_video(state, start_frame_idx=0):
                        out[idx] = (logits[0, 0] > 0).cpu().numpy()
                self.sam.reset_state(state)
            del state
        gc.collect()
        torch.cuda.empty_cache()
        return out


def pack(masks):
    return np.packbits(masks.reshape(len(masks), -1), axis=1)


MAX_TILES = 240   # check images of long clips draw every k-th row so that at most this many tiles remain


def drawn_rows(n):
    """Clip indices a check image draws: every row, or every k-th row of a clip longer than MAX_TILES rows."""
    return range(0, n, -(-n // MAX_TILES))


def mask_check(clip):
    """The mask check image of a prepared clip (CLIP_FILES mask_check), to review the SAM2 masks by eye: one tile per row (left | right; long
    clips every k-th row, drawn_rows), each a 3x crop around the mask, brightened for viewing only, with the mask outline in green and the
    outline of any hole inside it in red; labelled with the clip index, row and step_start time, and per view the mask area, hole area and
    number of separate pieces (NO MASK in red when SAM2 lost the box). A clip with tray masks gets a 2x crop around the tray and the tray
    outline in blue, with its area."""
    import cv2
    clip = Path(clip)
    inp = dict(np.load(clip_file(clip, 'images')))   # read once: each access of an npz member decompresses it again
    bits = {v: np.load(clip_file(clip, 'masks', v))['bits'] for v in VIEWS}
    tray = {v: np.load(clip_file(clip, 'tray_masks', v))['bits'] for v in VIEWS if clip_file(clip, 'tray_masks', v).exists()}
    (half, zoom), font, tiles = ((100, 2) if tray else (70, 3)), cv2.FONT_HERSHEY_SIMPLEX, []
    for i in drawn_rows(len(inp['rows'])):
        row, pair = inp['rows'][i], []
        for v in VIEWS:
            mask = np.unpackbits(bits[v][i], count=480 * 640).reshape(480, 640)
            tmask = np.unpackbits(tray[v][i], count=480 * 640).reshape(480, 640) if v in tray else None
            im = cv2.convertScaleAbs(inp[v][i], alpha=2)   # stored images are BGR
            ys, xs = np.nonzero(tmask if tmask is not None and tmask.any() else mask)
            cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (320, 240)
            cx, cy = min(max(cx, half), 640 - half), min(max(cy, half), 480 - half)
            box = np.s_[cy - half:cy + half, cx - half:cx + half]
            crop = cv2.resize(im[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            if tmask is not None:
                cs, _ = cv2.findContours(cv2.resize(tmask[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(crop, cs, -1, (255, 0, 0), 1)
                cv2.putText(crop, f'tray {int(tmask.sum())} px' if tmask.any() else 'NO TRAY MASK', (4, crop.shape[0] - 24), font, 0.45,
                            (255, 160, 0) if tmask.any() else (0, 0, 255), 1)
            cs, hier = cv2.findContours(cv2.resize(mask[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            for c, h in zip(cs, hier[0] if cs else []):
                cv2.drawContours(crop, [c], -1, (0, 255, 0) if h[3] < 0 else (0, 0, 255), 1)
            full, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            outer = [c for c, h in zip(full, hier[0] if full else []) if h[3] < 0]
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, outer, -1, 1, -1)
            text = f'{v} {int(mask.sum())} px, holes {int(filled.sum() - mask.sum())} px, pieces {len(outer)}' if mask.any() else f'{v} NO MASK'
            cv2.putText(crop, text, (4, crop.shape[0] - 6), font, 0.45, (0, 255, 255) if mask.any() else (0, 0, 255), 1)
            pair.append(crop)
        tile = np.hstack(pair)
        cv2.putText(tile, f'{i}: row {row}  {inp["step_start_s"][i]:.3f} s', (4, 14), font, 0.45, (0, 255, 255), 1)
        tiles.append(tile)
    per, (h, w) = 4, tiles[0].shape[:2]
    sheet = np.zeros((-(-len(tiles) // per) * h, per * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        sheet[(k // per) * h:(k // per + 1) * h, (k % per) * w:(k % per + 1) * w] = t
    return write_image(clip_file(clip, 'mask_check', make=True), sheet)


DEPTH_CHECK_MM = (-10, 50)   # colour scale of depth_check: height above the clip's own table plane (mm), TURBO colour map, clipped at both ends


def depth_check(clip):
    """The depth check image of a prepared clip (CLIP_FILES depth_check), to see the depth under the SAM2 mask, e.g. the smear on a moving box:
    one tile per row (long clips every k-th row, drawn_rows; layout and labels as mask_check), per camera the colour crop next to the depth of
    the same region, shown as height above the clip's own table plane (poses.table_plane: raw depth, so the raw-depth offset cancels) on the
    fixed scale DEPTH_CHECK_MM (TURBO: -10 mm
    dark blue, table 0 mm blue, 25 mm box top yellow-green, 50 mm and above dark red; no depth magenta), with the mask outline green on the
    colour crop and white on the depth crop, and labelled with the share of the mask pixels with depth that lie at table depth (less than
    poses.table_filter.margin_mm above the plane) and the share without depth. A legend of the scale is drawn above the tiles."""
    import cv2
    from poses import plane_heights, table_plane
    clip = Path(clip)
    meta, inp, dz = json.loads(clip_file(clip, 'record').read_text()), dict(np.load(clip_file(clip, 'images'))), np.load(clip_file(clip, 'depth'))
    lo, hi = DEPTH_CHECK_MM
    margin = CFG['poses']['table_filter']['margin_mm']
    colour = lambda h_mm: cv2.applyColorMap(np.uint8(np.clip((h_mm - lo) / (hi - lo), 0, 1) * 255), cv2.COLORMAP_TURBO)
    half, zoom, font, tiles, cam = 70, 3, cv2.FONT_HERSHEY_SIMPLEX, [], {}
    for v in VIEWS:
        masks = np.unpackbits(np.load(clip_file(clip, 'masks', v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640)
        depth = dz[v].astype(np.float32) * float(dz['scale_m_per_unit'])
        K, W = np.array(meta['cameras'][v]['K'], float), np.array(meta['cameras'][v]['W'], float)
        cam[v] = masks, depth, K, W, table_plane(masks, depth, K, W)
    gv, gu = np.mgrid[0:2 * half, 0:2 * half]
    for i in drawn_rows(len(inp['rows'])):
        row, parts = inp['rows'][i], []
        for v in VIEWS:
            masks, depth, K, W, plane = cam[v]
            mask = masks[i]
            ys, xs = np.nonzero(mask)
            cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (320, 240)
            cx, cy = min(max(cx, half), 640 - half), min(max(cy, half), 480 - half)
            box = np.s_[cy - half:cy + half, cx - half:cx + half]
            crop = cv2.resize(cv2.convertScaleAbs(inp[v][i][box], alpha=2), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            if 'normal' in plane:
                h = plane_heights(depth[i], K, W, plane, (gv + cy - half).ravel(), (gu + cx - half).ravel()).reshape(2 * half, 2 * half) * 1000
                img = colour(np.nan_to_num(h, nan=lo))
                img[np.isnan(h)] = (255, 0, 255)
                hm = plane_heights(depth[i], K, W, plane, ys, xs)
                text = (f'table depth {100 * np.mean(hm[np.isfinite(hm)] < margin / 1000):.0f}%, no depth {100 * np.mean(np.isnan(hm)):.0f}%'
                        if np.isfinite(hm).any() else 'no depth under the mask' if len(xs) else 'NO MASK')
            else:
                img, text = np.full((2 * half, 2 * half, 3), 80, np.uint8), 'no table plane'
            img = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(cv2.resize(mask[box], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(crop, cs, -1, (0, 255, 0), 1)
            cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
            cv2.putText(crop, f'{v} {int(mask.sum())} px' if len(xs) else f'{v} NO MASK', (4, crop.shape[0] - 6), font, 0.45, (0, 255, 255), 1)
            cv2.putText(img, text, (4, img.shape[0] - 6), font, 0.45, (255, 255, 255), 1)
            parts += [crop, img]
        tile = np.hstack(parts)
        cv2.putText(tile, f'{i}: row {row}  {inp["step_start_s"][i]:.3f} s', (4, 14), font, 0.45, (0, 255, 255), 1)
        tiles.append(tile)
    per, (h, w) = 2, tiles[0].shape[:2]
    legend = np.zeros((64, per * w, 3), np.uint8)
    legend[34:54, 10:610] = colour(np.tile(np.linspace(lo, hi, 600), (20, 1)))
    for mm in (lo, 0, margin, 25, hi):
        x = int(10 + (mm - lo) / (hi - lo) * 599)
        cv2.line(legend, (x, 30), (x, 56), (255, 255, 255), 1)
        cv2.putText(legend, f'{mm:g}', (x - 8, 26), font, 0.45, (255, 255, 255), 1)
    legend[34:54, 640:680] = (255, 0, 255)
    cv2.putText(legend, f"no depth; colour = height above the clip's own table plane (raw depth), mm, clipped at {lo:g} and {hi:g}; "
                        f"table depth = under {margin:g} mm; mask outline green (colour) / white (depth)", (690, 49), font, 0.5, (255, 255, 255), 1)
    sheet = np.zeros((-(-len(tiles) // per) * h, per * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        sheet[(k // per) * h:(k // per + 1) * h, (k % per) * w:(k % per + 1) * w] = t
    return write_image(clip_file(clip, 'depth_check', make=True), np.vstack([legend, sheet]))


def prepare(set_name, only=None, check_masks=False, check_depth=False):
    """Prepare every selection entry of a clip set (or only the named clips) into <set folder>/<clip>/ (layout: common.CLIP_FILES): the images
    (rows, times, step_start_s, right_capture_s, camera_offset_ms, left, right BGR images), the depth (raw uint16 aligned depth of the same rows,
    or prepare.depth_frame_shift frames later, see plan_clip; scale ASSUMED 0.001 m/unit, frames over the RGB-depth offset limit zeroed and flagged) and the SAM2 masks (packed) in prepare/, and the record
    input.json at the top, written last; with check_masks / check_depth also the mask / depth check image (see mask_check, depth_check; drawn
    for clips prepared earlier too). A clip whose record exists is kept as it is when its entry still matches the record (entry_changes) and
    it was prepared with the current prepare.depth_frame_shift (a record without one had none); otherwise prepare stops before writing
    anything and says what differs. The clips of one recording are prepared one after the other, its videos decoded and its depth streamed
    once for all of them (depth_frames)."""
    cs = clip_set(set_name)
    sel_path = path(cs['selection'])
    raw = sel_path.read_bytes()
    sel = json.loads(raw)
    records = [r for f in cs.get('capture_settings', []) if path(f).exists() for r in json.loads(path(f).read_text())['recordings']]
    entries = [e for e in sel['runs'] if not only or e['clip'] in only]
    plans = {e['clip']: (e, check_entry(e, records), plan_clip(e, sel['time_base'])) for e in entries}   # every check before any write
    changed, shift = {}, depth_frame_shift()   # a kept clip keeps the rows, masks, labels and depth it was prepared with: no silent reuse
    for clip, (e, _, _) in plans.items():
        f = clip_file(path(cs['folder']) / clip, 'record')
        if f.exists():
            r = json.loads(f.read_text())
            k = entry_changes(r, e) + (['depth_frame_shift (config prepare.depth_frame_shift)'] if r.get('depth_frame_shift', {v: 0 for v in VIEWS}) != shift else [])
            if k:
                changed[clip] = (k, f.parent)
    if changed:
        raise SystemExit('selection entries or the depth frame shift changed after their clips were prepared (prepare would keep the old clips):\n' + '\n'.join(
            f'  {c}: {", ".join(k)} differ from {rel(d / CLIP_FILES["record"])}; move {rel(d)} away and prepare it again, or restore the entry (or the config)'
            for c, (k, d) in changed.items()))
    todo = [c for c in plans if not clip_file(path(cs['folder']) / c, 'record').exists()]
    rows_of, cache = {}, {}   # per recording the rows its clips still to prepare need (colour; depth per camera): read once for all of them
    for c in todo:
        need = rows_of.setdefault(plans[c][2]['src'], {k: set() for k in ('color',) + VIEWS})
        need['color'].update(int(r) for r in plans[c][2]['rows'])
        for v in VIEWS:
            need[v].update(int(r) for r in plans[c][2]['depth_rows'][v])

    def read(p):
        src = p['src']
        if src not in cache:
            cache.clear()
            need = {k: sorted(x) for k, x in rows_of[src].items()}
            print(f'reading {rel(src)}: {len(need["color"])} rows of both videos and depth streams, once for its {sum(plans[c][2]["src"] == src for c in todo)} clips ...', flush=True)
            cache[src] = {(v, k): dict(zip(rr, a)) for v in VIEWS for k, rr, a in (('color', need['color'], decode(src / f'{v}_color.mp4', need['color'], p['n'])),
                                                                                   ('depth', need[v], depth_frames(src / f'{v}_depth.npz', need[v])))}
        return [{v: np.array([cache[src][(v, k)][int(r)] for r in (p['rows'] if k == 'color' else p['depth_rows'][v])]) for v in VIEWS} for k in ('color', 'depth')]
    sam = None
    for clip in sorted(plans, key=lambda c: (str(plans[c][2]['src']), list(plans).index(c))):   # the clips of one recording one after the other
        e, rec, p = plans[clip]
        out = path(cs['folder']) / clip
        if clip_file(out, 'record').exists():
            print('KEEP', clip, '(already prepared)', flush=True)
            if check_masks:
                print(f'masks drawn in {rel(mask_check(out))}', flush=True)
            if check_depth:
                print(f'depth drawn in {rel(depth_check(out))}', flush=True)
            continue
        images, depth = read(p)
        np.savez_compressed(clip_file(out, 'images', make=True), rows=p['rows'], times=p['times'], camera_offset_ms=p['camera_offset_ms'], step_start_s=p['step_start_s'],
                            right_capture_s=p['right_capture_s'], **images)
        sam = sam or Sam2()
        for v in VIEWS:
            box_prompt, tray_prompt = {k: x for k, x in e['prompts'][v].items() if k != 'tray'}, e['prompts'][v].get('tray')
            for key, prompt in [('masks', box_prompt)] + ([('tray_masks', tray_prompt)] if tray_prompt else []):
                st = time.perf_counter()
                masks = sam.masks(images[v], prompt)
                np.savez_compressed(clip_file(out, key, v), bits=pack(masks), rows=p['rows'], times=p['times'], runtime_s=time.perf_counter() - st,
                                    prompt=np.array(json.dumps(prompt)))
        for v in VIEWS:
            depth[v][~p['valid'][v]] = 0
        np.savez_compressed(clip_file(out, 'depth'), rows=p['rows'], times=p['times'], scale_m_per_unit=PREP['depth_scale_m_per_unit'],
                            offset_limit_ms=PREP['depth_offset_limit_ms'], **depth,
                            **{f'{v}_{k}': a for v in VIEWS for k, a in (('rgb_depth_offset_ms', p['offsets'][v]), ('depth_valid', p['valid'][v]),
                                                                          ('depth_rows', p['depth_rows'][v]))})
        exposure, gain = e['settings']['exposure'], e['settings']['gain']
        mesh = path(CFG['assets']['mesh'])
        meta = dict(source=e['source'], clip=clip, exposure_setting=exposure, gain=gain, exposure_unit_us=100, exposure_time_ms=None if exposure is None else exposure * 0.1,
                    auto_exposure=exposure is None and gain is None, start_s=float(p['times'][0]), end_s=float(p['times'][-1]), rows=len(p['rows']), seed_index=0,
                    seed_row=int(p['rows'][0]), cameras=cameras(p['meta']), calibration_id=p['meta']['active_calibration_id'],
                    color_distortion_coeffs={v: p['meta']['camera_info'][v]['color_intrinsics']['coeffs'] for v in VIEWS},
                    dimensions_m=CFG['assets']['mesh_extents_m'], mesh=dict(obj=rel(mesh), sha1=hashlib.sha1(mesh.read_bytes()).hexdigest()),
                    time_axis='times = cam_left_color_hw_ts / 1000 - first trajectory row step_start, seconds (actual left capture time); step_start_s and right_capture_s on the same zero',
                    selection=dict(path=rel(sel_path), sha1=hashlib.sha1(raw).hexdigest(), time_base=sel['time_base'], entry=e, seed_clock_s=p['seed_clock_s']),
                    motion_review=dict(intervals_s=e.get('motion_intervals_s', []), time_base=sel['time_base'], clip_indices=p['motion_rows']),
                    release_landing_review=dict(interval_s=e.get('release_landing_s'), time_base=sel['time_base'], clip_indices=p['release_rows']),
                    capture_record=None if rec is None else {k: rec.get(k) for k in ('collection', 'run', 'exposure_setting', 'gain', 'how_known', 'settings_source')},
                    timestamp_diagnostics=p['diag'], depth=dict(p['depth'], scale_m_per_unit=PREP['depth_scale_m_per_unit'],
                                                                scale_source='ASSUMPTION: 0.001 m per raw unit (earlier live SDK readback); not saved with the recordings'),
                    depth_frame_shift=p['shift'], prepared_by='scripts/clips.py prepare')
        if e.get('calibration_from'):
            meta['calibration_note'] = f'calibration borrowed from {e["calibration_from"]}, not recorded with this run'
        write_json(clip_file(out, 'record'), meta)
        if check_masks:
            print(f'masks drawn in {rel(mask_check(out))}', flush=True)
        if check_depth:
            print(f'depth drawn in {rel(depth_check(out))}', flush=True)
        print(f'PREPARED {clip}: {len(p["rows"])} rows {p["times"][0]:.3f}-{p["times"][-1]:.3f} s, seed row {int(p["rows"][0])}', flush=True)
