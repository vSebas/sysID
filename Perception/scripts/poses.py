"""FoundationPose register on every row of a prepared clip, both cameras: one independent registration per row from that row's SAM2 mask and
aligned depth, textured LIBERO mesh, identity symmetry. Outputs per clip and camera: foundationpose_register_<view>.npz (rows, times, poses_cam =
camera_from_object 4x4 in metres, completed, selected, per_frame_s, errors, config, mode) and a .json progress report. A rerun resumes: rows
already completed are kept when the recorded config (mesh, inputs digest, rows) matches, otherwise the job stops.

Container side (inside sia-foundationpose, from its working folder /perception = Perception/):
  python -u scripts/poses.py run --mesh assets/libero_butter_s0.01/libero_butter_visual.obj CLIP_DIR [CLIP_DIR ...]
Host side: estimate() runs that command under the GPU lock with an in-container kill timeout (scripts/pipeline.py poses).
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ('left', 'right')


def save_atomic(path, write):
    """Write through path.part and a rename, so an interrupted write never leaves a truncated output."""
    part = path.with_name(path.name + '.part')
    with open(part, 'wb') as f:
        write(f)
    os.replace(part, path)


def asset_files(mesh_path):
    """SHA-1 of an OBJ and of every MTL and texture map it references; a missing reference raises instead of rendering untextured."""
    out = dict(mesh=hashlib.sha1(mesh_path.read_bytes()).hexdigest(), mtl={}, textures={})
    for name in [l.split(None, 1)[1].strip() for l in mesh_path.read_text(errors='replace').splitlines() if l.startswith('mtllib ')]:
        mtl = mesh_path.parent / name
        out['mtl'][name] = hashlib.sha1(mtl.read_bytes()).hexdigest()
        for tex in [l.split()[-1] for l in mtl.read_text(errors='replace').splitlines() if l.strip().startswith('map_')]:
            out['textures'][tex] = hashlib.sha1((mtl.parent / tex).read_bytes()).hexdigest()
    return out


def register_view(model, clip, view, mesh_path, mesh_sha1, asset, model_load_s):
    """All rows of one camera of one clip, checkpointed after every row."""
    import torch
    meta = json.loads((clip / 'input.json').read_text())
    data, depth_data = np.load(clip / 'input.npz'), np.load(clip / 'depth_input.npz')
    rows, times = data['rows'], data['times']
    if not np.array_equal(depth_data['rows'], rows) or not np.allclose(depth_data['times'], times, rtol=0, atol=1e-9):
        raise ValueError(f'{clip.name}: depth rows/times do not match RGB')
    depth_scale = float(depth_data['scale_m_per_unit'])
    depths = depth_data[view].astype(np.float32) * depth_scale
    depth_ok = depth_data[f'{view}_depth_valid'].astype(bool) if f'{view}_depth_valid' in depth_data.files else None
    K = np.asarray(meta['cameras'][view]['K'], dtype=float).reshape(3, 3)
    images = data[view]
    bits = np.load(clip / f'{view}_sam2.npz')['bits']
    masks = np.unpackbits(bits, axis=1, count=480 * 640).reshape(len(bits), 480, 640)
    n = len(rows)
    digest = hashlib.sha1()   # everything the estimator sees for this view; a resumed output must have seen the same
    for a in (rows, times, K, images, bits) + tuple(a for a in (depths, depth_ok) if a is not None):
        digest.update(np.ascontiguousarray(a).tobytes())
    out = clip / f'foundationpose_register_{view}.npz'
    side = out.with_suffix('.json')
    config = json.loads(json.dumps(dict(run=clip.name, view=view, model='foundationpose', mode='register', frame_stride=1, limit=None, rows=n,
                                        mesh=os.path.relpath(mesh_path, ROOT), mesh_sha1=mesh_sha1, depth_scale_m_per_unit=depth_scale,
                                        input_sha1=digest.hexdigest(), asset_files=asset, symmetry='identity', label=mesh_path.stem)))
    selected = np.ones(n, bool)
    poses, per_frame_s, completed, errors, mode, invocations = np.full((n, 4, 4), np.nan), np.full(n, np.nan), np.zeros(n, bool), [''] * n, [''] * n, []
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            if json.loads(str(old['config'])) != config or not (np.array_equal(old['rows'], rows) and np.array_equal(old['times'], times)):
                raise SystemExit(f'{out}: recorded config or rows/times differ from this invocation; refusing to mix outputs')
            poses, per_frame_s, completed = old['poses_cam'].copy(), old['per_frame_s'].copy(), old['completed'].copy()
            errors, mode = [str(e) for e in old['errors']], [str(m) for m in old['mode']]
        invocations = (json.loads(side.read_text()) if side.exists() else {}).get('invocations', [])
    todo = [i for i in range(n) if not completed[i]]
    if not todo:
        print(clip.name, view, f'nothing to do: all {n} rows of {out.name} are completed', flush=True)
        return
    invocations.append(dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), model_load_s=model_load_s, evaluated=0))

    def checkpoint():
        failed = completed & (np.array(errors) != '')
        save_atomic(out, lambda f: np.savez_compressed(f, rows=rows, times=times, poses_cam=poses, completed=completed, selected=selected, per_frame_s=per_frame_s,
                                                       errors=np.array(errors), config=np.array(json.dumps(config)), mode=np.array(mode)))
        report = dict(model='foundationpose', depth_scale_m_per_unit=depth_scale, source_view=view, model_load_s=model_load_s, fp_mode='register', config=config,
                      status='in_progress' if (~completed).any() else 'complete', rows=n, selected=n, pending=int((~completed).sum()), failed=int(failed.sum()),
                      finite_poses=int((completed & ~failed & np.isfinite(poses).all(axis=(1, 2))).sum()), invocations=invocations,
                      note='completed counts rows that were run, failed ones included; finite_poses is availability only')
        save_atomic(side, lambda f: f.write(json.dumps(report, indent=2).encode()))

    for i in todo:
        poses[i], per_frame_s[i], errors[i], mode[i] = np.nan, np.nan, '', ''
        if depth_ok is not None and not depth_ok[i]:
            errors[i] = 'DepthInvalid: depth frame zeroed at preparation (RGB-depth capture offset over its limit); not estimated'
        else:
            t0 = time.perf_counter()
            try:
                rgb = np.ascontiguousarray(images[i][..., ::-1])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                mode[i] = 'register'
                if not masks[i].any():
                    raise ValueError('empty SAM2 mask')
                poses[i] = model.estimate(rgb, K, masks[i], depths[i])
                torch.cuda.synchronize()
            except Exception as e:
                poses[i] = np.nan
                errors[i] = f'{type(e).__name__}: {e}'
            per_frame_s[i] = time.perf_counter() - t0
        completed[i] = True
        invocations[-1]['evaluated'] += 1
        checkpoint()
    print(clip.name, view, f'evaluated {len(todo)} now; completed {int(completed.sum())}/{n} rows, {int((completed & (np.array(errors) != "")).sum())} with errors '
          f'-> {out.name}', flush=True)


def run(mesh, clips, threads=4, seed=0):
    """Container side: load FoundationPose once, then register every row of both cameras of each clip folder."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    import torch
    sys.path.insert(0, str(ROOT / 'scripts'))
    from pose_backends import FoundationPoseRGBD
    mesh_path = Path(mesh) if Path(mesh).is_absolute() else ROOT / mesh
    mesh_sha1, asset = hashlib.sha1(mesh_path.read_bytes()).hexdigest(), asset_files(mesh_path)
    model = FoundationPoseRGBD(mesh_path, symmetry_tfs=np.eye(4)[None])   # textured mesh: identity symmetry, no hypothesis pruning
    torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    model._load()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    print('MODEL_LOAD', load_s, flush=True)
    for c in clips:
        for view in VIEWS:
            register_view(model, Path(c) if Path(c).is_absolute() else ROOT / c, view, mesh_path, mesh_sha1, asset, load_s)


def estimate(clip_dirs):
    """Host side: run() in the FoundationPose container under the shared GPU lock, killed (whole process group) after poses.timeout_s; leftovers
    of this script are killed in the container before the lock is released. Starts the container if needed and stops it again if it started it."""
    from common import CFG, rel
    c, P = CFG['containers'], CFG['poses']
    name = c['foundationpose']
    running = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name], capture_output=True, text=True).stdout.strip() == 'true'
    if not running:
        subprocess.run(['docker', 'start', name], check=True, capture_output=True)
    args = ' '.join(rel(Path(d)) for d in clip_dirs)
    inner = (f"docker exec -e {c['python_env']} {name} timeout -s KILL {P['timeout_s']} python -u scripts/poses.py run --mesh {CFG['assets']['mesh']} "
             f"--threads {P['threads']} --seed {P['seed']} {args}; rc=$?; docker exec {name} pkill -KILL -f 'scripts/poses.py run' >/dev/null 2>&1; exit $rc")
    try:
        return subprocess.run(['flock', CFG['paths']['gpu_lock'], 'bash', '-c', inner]).returncode
    finally:
        if not running:
            subprocess.run(['docker', 'stop', name], capture_output=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['run'])
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('clips', nargs='+')
    a = ap.parse_args()
    run(a.mesh, a.clips, a.threads, a.seed)
