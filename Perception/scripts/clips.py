"""Recordings and clips: run continuity check, overview contact sheets, the clip index of the reviewed selections, and clip preparation
(rows, colour images, aligned depth, SAM2 masks).

Recording layout: data/<collectionNNN>/<run>/{metadata.yml, trajectory.hdf5, left_color.mp4, right_color.mp4, left_depth.npz, right_depth.npz}.
Clocks (seconds since the first trajectory row): step_start (recording loop, the clock of the review labels) and left_color_capture
(timestamps/cam_left_color_hw_ts / 1000, the actual left capture time; input.npz `times`). Rows of a clip are distinct left captures (a new
cam_left_color_hw_frame AND a later cam_left_color_hw_ts). Cameras: K from the colour stream, W = base_from_camera from the recorded multi-board
calibration (world = robot base, z up). Exposure settings are in 100 us units and are not stored in the recordings (capture-settings file).

Selection JSON (one per clip set, see configs/pipeline.yaml clip_sets):
{"time_base": "step_start", "note": "...",
 "runs": [{"source": "collection226/run1", "clip": "hand80_c226r1", "start_s": 5.499, "end_s": 6.45, "seed_row": 150,
           "settings": {"exposure": 80, "gain": 80},                       # must equal the capture-settings record (null/null = auto)
           "prompts": {"left": {"box": [x0, y0, x1, y1], "positive": [[x, y]], "negative": [[x, y]]}, "right": {...}},   # pixels of the seed row
           "motion_intervals_s": [[5.55, 6.05]], "release_landing_s": [5.66, 5.84],   # review labels on the time_base clock
           "calibration_from": "collection223/run11",                      # optional: metadata.yml of another run (run without its own)
           "note": "..."}]}
The seed row is the distinct row closest to start_s; the clip runs from it to the last distinct row with clock <= end_s; SAM2 is prompted on the
seed row of each view and propagated forward.
"""
import hashlib, json, os, re, tempfile, time
from pathlib import Path
import numpy as np
from common import CFG, ROOT, VIEWS, path, rel, write_json

PREP = CFG['prepare']
SOURCE_FILES = ('metadata.yml', 'trajectory.hdf5', 'left_color.mp4', 'right_color.mp4', 'left_depth.npz', 'right_depth.npz')
STAMPS = ('step_start',) + tuple(f'cam_{v}_{s}_hw_{k}' for v in VIEWS for s in ('color', 'depth') for k in ('ts', 'frame'))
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


def timestamps(src):
    import h5py
    with h5py.File(src / 'trajectory.hdf5', 'r') as h:
        return {k: h['timestamps/' + k][:] for k in STAMPS}


def continuity(src, gap_ms=60.0):
    """Read-only continuity check of one recording (trajectory.hdf5 only): per camera the distinct frames saved, their spacing, every gap above
    gap_ms with its time, sensor frames never saved, and the RGB-depth and left-right capture offsets. Returns the printed lines."""
    import h5py
    lines = []
    with h5py.File(Path(src) / 'trajectory.hdf5', 'r') as h:
        ts = h['timestamps']
        t = ts['step_start'][:].astype(float)
        t -= t[0]
        step = np.diff(t) * 1000
        lines.append(f'{src}: {len(t)} rows, {t[-1]:.2f} s, loop rate {len(step) / t[-1]:.2f} Hz, host step ms median {np.median(step):.1f} max {step.max():.1f}')
        cams = sorted({k[4:-len('_color_hw_ts')] for k in ts if k.startswith('cam_') and k.endswith('_color_hw_ts')})
        hw = {}
        for c in cams:
            frame, stamp = ts[f'cam_{c}_color_hw_frame'][:], ts[f'cam_{c}_color_hw_ts'][:].astype(float)
            hw[c] = stamp
            new = np.flatnonzero(np.r_[True, np.diff(frame) != 0])
            d = np.diff(stamp[new])
            skipped = np.diff(frame[new].astype(np.int64)) - 1
            bad = np.flatnonzero(d > gap_ms)
            line = (f'  {c:6s} distinct {len(new)}/{len(t)} ({len(new) / t[-1]:.1f} Hz), spacing ms median {np.median(d):.1f} p95 {np.percentile(d, 95):.1f} '
                    f'max {d.max():.1f}, sensor frames never saved {int(skipped.clip(0).sum())}, gaps > {gap_ms:.0f} ms: {len(bad)}')
            if f'cam_{c}_depth_hw_ts' in ts:
                line += f', |RGB-depth| ms max {np.abs(stamp - ts[f"cam_{c}_depth_hw_ts"][:]).max():.1f}'
            lines.append(line)
            lines += [f'      gap {d[i]:6.1f} ms at t = {t[new[i]]:.3f} s (rows {new[i]}-{new[i + 1]})' for i in bad]
        if 'left' in hw and 'right' in hw:
            off = np.abs(hw['right'] - hw['left'])
            lines.append(f'  |right-left| capture offset ms median {np.median(off):.1f} max {off.max():.1f}')
    return lines


def overview(src, out, period_s=1.0):
    """Review aid for choosing clips: contact sheet (left | right, one pair every period_s, brightened for viewing only, labelled with the
    step_start time and row) and a JSON with capture gaps >= 90 ms per camera and image-activity bursts (mean absolute left-frame difference)."""
    import cv2
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ts = timestamps(src)
    t = ts['step_start'].astype(float) - ts['step_start'][0]
    gaps = {}
    for v in VIEWS:
        fr, st = ts[f'cam_{v}_color_hw_frame'], ts[f'cam_{v}_color_hw_ts'].astype(float)
        new = np.flatnonzero(np.r_[True, np.diff(fr) != 0])
        d = np.diff(st[new])
        gaps[v] = [[round(float(t[new[i]]), 3), round(float(d[i]), 1)] for i in np.flatnonzero(d > 90)]
    caps = {v: cv2.VideoCapture(str(src / f'{v}_color.mp4')) for v in VIEWS}
    n = int(caps['left'].get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(np.argmin(abs(t - x))) for x in np.arange(0, t[-1], period_s)}
    tiles, motion, prev = [], [], None
    for j in range(min(n, len(t))):
        ims = {}
        for v, c in caps.items():
            ok, im = c.read()
            ims[v] = im if ok else np.zeros((480, 640, 3), np.uint8)
        g = cv2.cvtColor(cv2.resize(ims['left'], (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        motion.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
        if j in want:
            pair = np.hstack([cv2.resize(ims[v], (320, 240)) for v in VIEWS])
            pair = cv2.convertScaleAbs(pair, alpha=min(4.0, 90.0 / max(pair.mean(), 1)), beta=0)
            cv2.putText(pair, f'{t[j]:.1f}s r{j}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(pair)
    rows = (len(tiles) + 3) // 4
    sheet = np.zeros((rows * 240, 4 * 640, 3), np.uint8)
    for k, im in enumerate(tiles):
        sheet[(k // 4) * 240:(k // 4 + 1) * 240, (k % 4) * 640:(k % 4 + 1) * 640] = im
    name = f'{src.parent.name}_{src.name}'
    cv2.imwrite(str(out / f'{name}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])
    m = np.array(motion)
    act = m > max(1.5, 4 * np.median(m))
    bursts, start = [], None
    for j, a in enumerate(act):
        if a and start is None:
            start = j
        if start is not None and not a and not act[j:j + 8].any():
            bursts.append([round(float(t[start]), 2), round(float(t[j]), 2), round(float(m[start:j].max()), 1)])
            start = None
    if start is not None:
        bursts.append([round(float(t[start]), 2), round(float(t[-1]), 2), round(float(m[start:].max()), 1)])
    info = dict(run=f'{src.parent.name}/{src.name}', duration_s=round(float(t[-1]), 2), rows=len(t), video_frames=n, gaps_over_90ms=gaps,
                activity_bursts_s=bursts, sheet=f'{name}.jpg')
    write_json(out / f'{name}.json', info)
    return info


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


def clip_index(set_name):
    """Records of one clip set: clip, source, folder, date (metadata started_at), motion (from the clip-name prefix), setting and the review
    labels the analysis needs."""
    import yaml
    cs = CFG['clip_sets'][set_name]
    sel = json.loads(path(cs['selection']).read_text())
    records = [r for f in cs.get('capture_settings', []) if path(f).exists() for r in json.loads(path(f).read_text())['recordings']]
    out = []
    for e in sel['runs']:
        if 'run' in e:   # old collection223 entry: run number only
            if e['run'] not in cs.get('only', [e['run']]):
                continue
            src, folder, clip = cs['source'].format(run=e['run']), cs['folder_name'].format(run=e['run']), cs['clip_name'].format(run=e['run'])
        else:
            src, folder, clip = e['source'], e['clip'], e['clip']
        own = run_dir(src) / 'metadata.yml'
        meta_file = own if own.exists() else run_dir(e.get('calibration_from') or src) / 'metadata.yml'
        meta = yaml.safe_load(meta_file.read_text()) if meta_file.exists() else {}
        rec = capture_record(records, src)
        st = setting_label(rec, e['settings']['exposure'], e['settings']['gain'])
        prefix = 'hand' if clip.startswith('collection223_') else re.match(r'(hand|tray|dust|robot)', clip).group(1)   # old collection223 clips are hand throws
        out.append(dict(clip=clip, source=src, folder=rel(path(cs['folder']) / folder), set=set_name, date=str(meta.get('started_at', ''))[:10],
                        motion=MOTION.get(prefix, 'unknown'), setting=st['label'], exposure_ms=st['exposure_ms'], gain=st['gain'], how_known=st['how_known'],
                        flight_rows=(cs.get('flight_rows') or {}).get(e.get('run')), entry=e))
    return out


def all_clips(sets=None):
    """Records of several clip sets (default: every set except the robot check). Old collection223 clips come last, ordered by run (stable),
    which is the order the stored friction fits were built in."""
    recs = [r for s in (sets or [k for k in CFG['clip_sets'] if k != 'collection224_robot']) for r in clip_index(s)]
    return [r for r in recs if 'run' not in r['entry']] + sorted((r for r in recs if 'run' in r['entry']), key=lambda r: r['entry']['run'])


# --------------------------------------------------------------------------------------------------------------------- preparation
def check_entry(e, records):
    """Selection entry (source/clip format) against the capture settings and the recording; raises ValueError with the reason."""
    where = f'selection entry {e.get("clip")!r}'
    need = {'source', 'clip', 'start_s', 'end_s', 'settings', 'prompts'}
    if need - set(e):
        raise ValueError(f'{where}: missing {sorted(need - set(e))}')
    if not (0 < e['end_s'] - e['start_s'] <= PREP['max_clip_s']):
        raise ValueError(f'{where}: need start_s < end_s <= start_s + {PREP["max_clip_s"]} s')
    rec = capture_record(records, e['source'])
    if rec is None and not e.get('calibration_from'):
        raise ValueError(f'{where}: {e["source"]} has no capture-settings record (settings unknown)')
    expected = (None, None) if rec is None else (rec.get('exposure_setting'), rec.get('gain'))
    if (e['settings']['exposure'], e['settings']['gain']) != expected:
        raise ValueError(f'{where}: settings {e["settings"]} differ from the capture-settings record {expected} (exposure in 100 us units)')
    for v in VIEWS:
        p = e['prompts'][v]
        if p.get('box') is None and not p.get('positive'):
            raise ValueError(f'{where} {v}: SAM2 prompt needs a box or a positive click')
    return rec


def plan_clip(e, time_base):
    """Rows, capture times, depth validity and timestamp diagnostics of one selection entry (nothing written)."""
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
    camera_offset_ms = ts['cam_right_color_hw_ts'][rows] - ts['cam_left_color_hw_ts'][rows]
    idx = lambda lo, hi: [int(k) for k in np.flatnonzero((clock[rows] >= lo) & (clock[rows] <= hi))]
    pct = lambda x: [round(float(np.percentile(np.abs(x), q)), 3) for q in (50, 95, 100)]
    diag = dict(rows_excluded_frame_time_disagree_in_clip=[int(r) for r in disagree if rows[0] <= r <= rows[-1]],
                clip_capture_dt_ms_median_max=[round(float(np.median(np.diff(times)) * 1e3), 2), round(float(np.max(np.diff(times)) * 1e3), 2)],
                right_minus_left_capture_ms_abs_p50_p95_max=pct(camera_offset_ms))
    depth = {v: dict(rgb_depth_offset_ms_abs_p50_p95_max=pct(offsets[v]), limit_ms=PREP['depth_offset_limit_ms'],
                     invalid_clip_indices=[int(k) for k in np.flatnonzero(~valid[v])]) for v in VIEWS}
    return dict(src=src, meta=meta, n=n, rows=rows, times=times, step_start_s=clocks['step_start'][rows], right_capture_s=ts['cam_right_color_hw_ts'][rows] / 1e3 - s0,
                camera_offset_ms=camera_offset_ms, offsets=offsets, valid=valid, diag=diag, depth=depth, seed_clock_s=float(clock[seed]),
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


class Sam2:
    """SAM2.1 tiny video predictor: one prompt on the first image, propagated forward over the given images (BF16 where the GPU supports it
    natively, else FP16; frames written as JPEG quality 95)."""
    def __init__(self):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.torch = torch
        self.sam = build_sam2_video_predictor(PREP['sam2_config'], str(path(PREP['sam2_checkpoint'])), device='cuda')
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

    def masks(self, images, prompt):
        import cv2, gc
        torch = self.torch
        pos, neg = prompt.get('positive') or [], prompt.get('negative') or []
        clicks = [list(map(float, c)) for c in pos + neg]
        points = np.array(clicks, dtype=np.float32).reshape(-1, 2) if clicks else None
        labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32) if clicks else None
        box = None if prompt.get('box') is None else np.array(prompt['box'], dtype=np.float32).reshape(4)
        out = np.zeros((len(images), 480, 640), bool)
        with tempfile.TemporaryDirectory(prefix='sia_sam2_') as folder:
            for k, im in enumerate(images):
                cv2.imwrite(f'{folder}/{k:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
                state = self.sam.init_state(video_path=folder, offload_video_to_cpu=True, offload_state_to_cpu=len(images) >= PREP['sam2_offload_state_from_frames'])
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


def prepare(set_name, only=None):
    """Prepare every selection entry of a clip set (or only the named clips) into <set folder>/<clip>/: input.npz (rows, times, step_start_s,
    right_capture_s, camera_offset_ms, left, right BGR images), depth_input.npz (raw uint16 aligned depth of the same rows, scale ASSUMED 0.001
    m/unit, frames over the RGB-depth offset limit zeroed and flagged), {view}_sam2.npz (packed masks) and input.json (written last). A clip
    whose input.json exists is kept as it is."""
    cs = CFG['clip_sets'][set_name]
    sel_path = path(cs['selection'])
    raw = sel_path.read_bytes()
    sel = json.loads(raw)
    records = [r for f in cs.get('capture_settings', []) if path(f).exists() for r in json.loads(path(f).read_text())['recordings']]
    entries = [e for e in sel['runs'] if 'source' in e and (not only or e['clip'] in only)]
    plans = {e['clip']: (e, check_entry(e, records), plan_clip(e, sel['time_base'])) for e in entries}   # every check before any write
    sam = None
    for clip, (e, rec, p) in plans.items():
        out = path(cs['folder']) / clip
        if (out / 'input.json').exists():
            print('KEEP', clip, '(already prepared)', flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        images = {v: decode(p['src'] / f'{v}_color.mp4', p['rows'], p['n']) for v in VIEWS}
        np.savez_compressed(out / 'input.npz', rows=p['rows'], times=p['times'], camera_offset_ms=p['camera_offset_ms'], step_start_s=p['step_start_s'],
                            right_capture_s=p['right_capture_s'], **images)
        sam = sam or Sam2()
        for v in VIEWS:
            st = time.perf_counter()
            masks = sam.masks(images[v], e['prompts'][v])
            np.savez_compressed(out / f'{v}_sam2.npz', bits=pack(masks), rows=p['rows'], times=p['times'], runtime_s=time.perf_counter() - st,
                                prompt=np.array(json.dumps(e['prompts'][v])))
        depth = {}
        for v in VIEWS:
            with np.load(p['src'] / f'{v}_depth.npz') as z:
                depth[v] = z['data'][p['rows']].copy()
            depth[v][~p['valid'][v]] = 0
        np.savez_compressed(out / 'depth_input.npz', rows=p['rows'], times=p['times'], scale_m_per_unit=PREP['depth_scale_m_per_unit'],
                            offset_limit_ms=PREP['depth_offset_limit_ms'], **depth,
                            **{f'{v}_{k}': a for v in VIEWS for k, a in (('rgb_depth_offset_ms', p['offsets'][v]), ('depth_valid', p['valid'][v]))})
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
                    prepared_by='scripts/clips.py prepare')
        if e.get('calibration_from'):
            meta['calibration_note'] = f'calibration borrowed from {e["calibration_from"]}, not recorded with this run'
        write_json(out / 'input.json', meta)
        print(f'PREPARED {clip}: {len(p["rows"])} rows {p["times"][0]:.3f}-{p["times"][-1]:.3f} s, seed row {int(p["rows"][0])}', flush=True)
