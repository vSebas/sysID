"""Shared helpers of the Perception pipeline: settings (configs/pipeline.yaml), paths, the clip folder layout, summary statistics, rotations and
the box symmetry.

Frames: world = robot base, z up, metres. Rotations are 3x3 matrices; the box (LIBERO butter mesh) has axes x long, y middle, z short with the
origin at its bounding-box centre. Its D2 symmetry (identity and the three 180 deg turns about the box axes) cannot be told apart from the
outline, so orientations are compared after choosing the closest D2 element.
"""
import json, os
from contextlib import contextmanager
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # Perception/
VIEWS = ('left', 'right')
D2 = [np.diag(d).astype(float) for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])]
D2_NAMES = ['identity', 'rot180_x', 'rot180_y', 'rot180_z']
MOTION = {'hand': 'hand throw', 'tray': 'robot tray', 'dust': 'hand-held dustpan'}   # clip-name prefix -> what moves the box (motion_of)


# Clip folder layout, the one place that names the files of a clip (relative to <clip>/, {view} = left | right). The record input.json stays at
# the top; each stage writes into its own subfolder: prepare/ (clips.py, depth_lag.py), poses/ (poses.py), analysis/ (series.py, reports.analysis_plot).
CLIP_FILES = dict(
    record='input.json',                       # cameras, review labels, selection entry (written last by prepare: its presence = prepared)
    images='prepare/images.npz',               # rows, times, step_start_s, right_capture_s, camera_offset_ms, left, right (BGR)
    depth='prepare/depth.npz',                 # recorded aligned depth of the same rows, validity flags (the input of correct)
    depth_lag='prepare/depth_lag.npz',         # the gap-corrected depth (correct), the input of poses; never written over depth.npz
    masks='prepare/masks_{view}.npz',          # SAM2 masks of the box, packed bits
    tray_masks='prepare/tray_masks_{view}.npz',   # tray clips (a tray prompt in the selection entry): SAM2 masks of the tray, packed bits
    mask_check='prepare/mask_check.jpg',
    depth_check='prepare/depth_check.jpg',     # the recorded depth under the masks as height above the clip's own table plane
    stage_check='prepare/stage_check_{view}.jpg',   # correct: full frames, colour + mask | recorded depth | corrected depth | the registered object
    lag_check='prepare/lag_check_{view}.jpg',  # correct: flight and slide rows zoomed, depth as height above the table, recorded | corrected
    poses='poses/{view}_lag.npz',              # FoundationPose register per row on the gap-corrected depth (the _lag suffix says so): poses_cam, completed, errors, config
    poses_log='poses/{view}_lag.json',         # progress report of the same run
    poses_recorded='poses/{view}.npz',         # tray clips: the same registration on the recorded depth (TRAY_KEYS: a tray clip has no gap correction)
    poses_recorded_log='poses/{view}.json',
    pose_check='poses/pose_check.jpg',
    resolved='analysis/{view}_resolved.npz',   # world-frame series, D2 symmetry resolved, plausibility labels
    corrected='analysis/{view}_corrected.npz', # the resolved series with the per-camera depth correction (what friction reads)
    analysis_check='analysis/analysis_check.png',
    tray_planes='analysis/tray_{view}.npz',    # tray clips: the tray floor plane per row from that camera's depth inside the tray mask (analyse)
    tray_check='analysis/tray_check.jpg',      # the tray and box masks and the fitted floor over the frames (analyse --plot)
    tray='analysis/tray.npz',                  # tray clips: tray pose, box in the tray frame, slips, impacts, path-edge stops (friction --steps trays)
    tray_plot='analysis/tray_series.png')
# A tray clip keeps its recorded depth (the depth-colour gap is measured on the fast slides of hand throws; a tray moves slowly) and its poses
# are registered on it: for a tray clip these keys resolve to the recorded files.
TRAY_KEYS = dict(depth_lag='depth', poses='poses_recorded', poses_log='poses_recorded_log')


def motion_of(clip):
    """What moves the box in a clip, from the start of its folder name (MOTION: hand..., tray..., dust...); None for another prefix."""
    name = Path(clip).name
    return next((m for k, m in MOTION.items() if name.startswith(k)), None)


def is_tray(clip):
    """A tray clip: the box on the robot-held tray (tray...) or on the hand-held dustpan (dust...)."""
    return motion_of(clip) in ('robot tray', 'hand-held dustpan')


def clip_file(clip, key, view=None, make=False):
    """Path of one file of a clip folder (CLIP_FILES[key], {view} filled in; a tray clip's depth_lag / poses / poses_log are its recorded files,
    TRAY_KEYS); make=True creates its stage subfolder, for writing."""
    if key in TRAY_KEYS and is_tray(clip):
        key = TRAY_KEYS[key]
    f = Path(clip) / CLIP_FILES[key].format(view=view)
    if make:
        f.parent.mkdir(parents=True, exist_ok=True)
    return f


def load_config(path=None):
    import yaml
    return yaml.safe_load(Path(path or ROOT / 'configs/pipeline.yaml').read_text())


CFG = load_config(os.environ.get('PERCEPTION_CONFIG'))


def _machine():
    """The machine entry of configs/machines.yaml that applies here: the one named by PERCEPTION_MACHINE, else the one whose name starts this
    host's name (case ignored); None when there is none (the settings of configs/pipeline.yaml then hold as they are: docker containers)."""
    import socket
    f = ROOT / 'configs/machines.yaml'
    M = (load_config(f) or {}) if f.exists() else {}
    want, host = os.environ.get('PERCEPTION_MACHINE'), socket.gethostname().lower()
    if want and want not in M:
        raise SystemExit(f'PERCEPTION_MACHINE={want}: no such machine in {f} (machines: {", ".join(M) or "none"})')
    name = want or next((m for m in M if host.startswith(m.lower())), None)
    return name, (M[name] if name else {})


def _overlay(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _overlay(base[k], v)
        else:
            base[k] = v


MACHINE, _settings = _machine()   # per-machine settings laid over the config (paths, how the FoundationPose and SIMPLE stages are started)
_overlay(CFG, _settings)


def machine_command(key):
    """containers.<key> of this machine as an argument list ({repo} = the repository folder, {perception} = Perception/); None when the machine
    has none (the stage then runs in its docker container)."""
    import shlex
    c = CFG['containers'].get(key)
    return shlex.split(c.format(repo=ROOT.parent, perception=ROOT)) if c else None


def object_of(set_name=None):
    """The object a clip set films (config clip_sets.<set>.object over the assets defaults): name, mesh (FoundationPose), mesh_extents_m (the
    mesh's bounding box in its own frame, for heights and check images), dimensions_m (the real object in the mesh frame, for the fit) and shape
    (None = the box; {kind: cylinder, radius_m, height_m} = an upright cylinder in the simulator)."""
    a = CFG['assets']
    o = dict(name='box', mesh=a['mesh'], mesh_extents_m=a['mesh_extents_m'], dimensions_m=a['box_dimensions_m'], shape=None)
    if set_name and set_name in CFG['clip_sets']:
        o.update(CFG['clip_sets'][set_name].get('object') or {})
    return o


def path(p):
    """A config path (relative to Perception/) as an absolute Path."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def rel(p):
    return os.path.relpath(p, ROOT)


def summary(x, scale=1.0):
    """n, median, p10, p90, mean, max of the finite values (None when there are none)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float) * scale
    if not len(x):
        return None
    return dict(n=int(len(x)), median=round(float(np.median(x)), 2), p10=round(float(np.percentile(x, 10)), 2), p90=round(float(np.percentile(x, 90)), 2),
                mean=round(float(x.mean()), 2), max=round(float(x.max()), 2))


def write_json(p, obj):
    """JSON with NaN / inf as null and numpy values as Python values, written through a temporary file."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, Path):
            return str(x)
        return x
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part')
    tmp.write_text(json.dumps(clean(obj), indent=1, allow_nan=False))
    os.replace(tmp, p)


def check(name, ok, value, expect, look=None, item=None, unit='clips', x=None):
    """One stage check in plain words: what was measured (value), what was expected, OK or not, and the check image or file to open when it is
    not OK (look). item = the clip, throw or fit it belongs to (None: the whole stage); x = the raw number(s), for the record."""
    return dict(name=name, ok=bool(ok), value=value, expect=expect, look=look, item=item, unit=unit, x=x)


def print_checks(stage, results):
    """The check block that ends a stage (thresholds: the checks section of the config). A check over up to three items (clips, throws or fits)
    prints one line per item; over more items, a line for each flagged item and then one total line. A WARNING only says where to look: it never
    stops the stage and never changes a result."""
    tag = lambda ok: 'OK     ' if ok else 'WARNING'
    line = lambda r: (f"  {tag(r['ok'])} {r['item'] + ': ' if r['item'] else ''}{r['name']}: {r['value']} (expected {r['expect']})"
                      + ('' if r['ok'] or not r['look'] else f"; look at {r['look']}"))
    print(f'CHECKS {stage}: {sum(not r["ok"] for r in results)} warning(s) in {len(results)} check(s)', flush=True)
    for name in dict.fromkeys(r['name'] for r in results):
        rs = [r for r in results if r['name'] == name]
        bad = [r for r in rs if not r['ok']]
        for r in (rs if len(rs) <= 3 else bad):
            print(line(r))
        if len(rs) > 3:
            print(f"  {tag(not bad)} {name}: {len(bad)} of {len(rs)} {rs[0]['unit']} flagged (expected {rs[0]['expect']})", flush=True)


def write_image(f, im, quality=85):
    """Write a check image as JPEG; raises instead of returning a path that was never written (cv2 returns False, e.g. above 65,500 px)."""
    import cv2
    if not cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise RuntimeError(f'could not write {f} ({im.shape[1]} x {im.shape[0]} px)')
    return f


@contextmanager
def gpu_lock():
    """Hold the shared GPU lock (paths.gpu_lock, the same flock file every GPU job on this machine uses) for the duration of the block."""
    import fcntl
    with open(CFG['paths']['gpu_lock'], 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def tilt_deg(R):
    """Angle between world z and the nearest box axis (0 = one face flat on a horizontal plane)."""
    return float(np.degrees(np.arccos(np.clip(np.abs(R[2, :]).max(), -1, 1))))


def d2_resolve(R, ref):
    """R re-expressed with the D2 element closest to ref; returns (rotation, index into D2)."""
    j = int(np.argmin([rot_angle_deg(ref, R @ S) for S in D2]))
    return R @ D2[j], j


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M
