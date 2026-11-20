"""Shared helpers of the Perception pipeline: settings (configs/pipeline.yaml), paths, summary statistics, rotations and the box symmetry.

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


def load_config(path=None):
    import yaml
    return yaml.safe_load(Path(path or ROOT / 'configs/pipeline.yaml').read_text())


CFG = load_config(os.environ.get('PERCEPTION_CONFIG'))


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
