import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pose_backends import FoundationPoseRGBD, MegaPoseRGB


def save_atomic(path, write):
    """Checkpoint through path.part and a rename, so an interrupted write never leaves a truncated output."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0, help='frames per view; 0 = all')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--render-workers', type=int, default=1)
    parser.add_argument('--model', choices=['megapose-1.0-RGB', 'megapose-1.0-RGBD', 'foundationpose'], default='megapose-1.0-RGB')
    parser.add_argument('--runs', default='run5,run6,run7', help='comma-separated prepared runs under --root')
    parser.add_argument('--fp-mode', choices=['track', 'register'], default='track',
                        help='foundationpose (container sia-foundationpose): track = register on the first masked frame, then '
                             'frame-to-frame refinement without masks; register = independent registration per frame from its SAM2 mask')
    parser.add_argument('--frame-stride', type=int, default=1,
                        help='independent per-frame modes only (MegaPose, foundationpose register): estimate rows 0, N, 2N, ... of each clip; all rows '
                             'stay in the output, unselected ones with completed=False and NaN pose/timing; N > 1 writes *_strideN files')
    parser.add_argument('--resume', action='store_true',
                        help='continue an output written by this script; its rows, times and config (model, view, mode, stride, limit, mesh, input '
                             'digest) must match or the job stops; completed rows, failed ones included, are kept')
    parser.add_argument('--rerun-failed', action='store_true', help='with --resume (independent modes): also re-estimate rows that completed with an error')
    parser.add_argument('--root', default='results/collection223_exposure', help='prepared run folders and output root (relative to Perception/ or absolute)')
    parser.add_argument('--mesh', help='textured visual mesh in metres (OBJ; its MTL/texture hashes join the resume config); identity symmetry, '
                                       'no cuboid hypothesis pruning. Default: the old untextured cuboid proxy with its D2 symmetry')
    args = parser.parse_args()
    fp = args.model == 'foundationpose'
    track = fp and args.fp_mode == 'track'
    if args.frame_stride < 1:
        parser.error('--frame-stride must be >= 1')
    if track and args.frame_stride > 1:
        parser.error('--fp-mode track refines frame to frame and stays dense; --frame-stride > 1 is only for independent per-frame modes')
    if args.rerun_failed and (track or not args.resume):
        parser.error('--rerun-failed needs --resume and an independent per-frame mode (a tracked row cannot be re-estimated on its own)')
    stop = args.limit if args.limit > 0 else None
    suffix = (f'_stride{args.frame_stride}' if args.frame_stride > 1 else '') + ('_SMOKE' if stop else '')
    resolve = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
    root = resolve(args.root)
    mesh_path = resolve(args.mesh) if args.mesh else ROOT / 'results/collection221_pilot/.work/butter_box.obj'
    mesh_sha1 = hashlib.sha1(mesh_path.read_bytes()).hexdigest()
    asset = asset_files(mesh_path) if args.mesh else None  # refuses a textured mesh whose MTL or texture is missing
    label = mesh_path.stem if args.mesh else 'butter_box'
    if fp:  # plain cuboid mesh: identity + the three 180 deg axis rotations are indistinguishable to the renderer; a textured mesh keeps identity only
        sym = np.eye(4)[None] if args.mesh else np.stack([np.diag(d + [1.]) for d in ([1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.])])
        model = FoundationPoseRGBD(mesh_path, symmetry_tfs=sym)
    else:
        model = MegaPoseRGB(mesh_path, label=label, n_workers=args.render_workers, batch_size=args.batch_size, model_name=args.model)
    mesh_note = (f' Textured mesh {os.path.relpath(mesh_path, ROOT)} rendered with its own texture; identity symmetry, no hypothesis pruning.' if args.mesh
                 else ' Untextured cuboid mesh rendered grey, cuboid symmetry used only to prune rotation hypotheses.')
    try:
        torch.set_num_threads(4)
        np.random.seed(0)
        torch.manual_seed(0)
        load_start = time.perf_counter()
        model._load()
        torch.cuda.synchronize()
        model_load_s = time.perf_counter() - load_start
        print('MODEL_LOAD', model_load_s, flush=True)
        for run in args.runs.split(','):
            run_dir = root / run
            meta = json.loads((run_dir / 'input.json').read_text())
            cameras = meta.get('metadata', meta)['cameras']
            data = np.load(run_dir / 'input.npz')
            rows, times = data['rows'][:stop], data['times'][:stop]
            depth_data = None
            depth_scale = None
            if model.requires_depth:
                depth_data = np.load(run_dir / 'depth_input.npz')
                if not np.array_equal(depth_data['rows'], data['rows']) or not np.allclose(depth_data['times'], data['times'], rtol=0, atol=1e-9):
                    raise ValueError(f'{run}: depth rows/times do not match RGB')
                depth_scale = float(depth_data['scale_m_per_unit'])
                if not np.isfinite(depth_scale) or depth_scale <= 0:
                    raise ValueError(f'{run}: invalid depth scale')
            for view in ('left', 'right'):
                depths = None if depth_data is None else depth_data[view][:stop].astype(np.float32) * depth_scale
                if depths is not None and depths.shape != (len(rows), 480, 640):
                    raise ValueError(f'{run} {view}: depth array shape mismatch')
                # Optional per-row flag from preparations that zero a depth frame (RGB-depth capture offset over their limit); such rows are not estimated.
                depth_ok = None if depth_data is None or f'{view}_depth_valid' not in depth_data.files else depth_data[f'{view}_depth_valid'][:stop].astype(bool)
                K = np.asarray(cameras[view]['K'], dtype=float).reshape(3, 3)
                images = data[view][:stop]
                bits = np.load(run_dir / f'{view}_sam2.npz')['bits'][:stop]
                masks = np.unpackbits(bits, axis=1, count=480 * 640).reshape(len(bits), 480, 640)
                n = len(rows)
                assert len(images) == len(masks) == n, (run, view, len(images), len(masks), n)
                if depth_ok is not None and depth_ok.shape != (n,):
                    raise ValueError(f'{run} {view}: depth validity flags do not match the rows')
                digest = hashlib.sha1()  # everything the estimator sees for this view; a resumed output must have seen the same
                for a in (rows, times, K, images, bits) + tuple(a for a in (depths, depth_ok) if a is not None):
                    digest.update(np.ascontiguousarray(a).tobytes())
                tag = f'foundationpose_{args.fp_mode}' if fp else 'megapose_rgbd' if model.requires_depth else 'megapose'
                out = run_dir / f'{tag}_{view}{suffix}.npz'
                side = out.with_suffix('.json')
                config = json.loads(json.dumps(dict(run=run, view=view, model=args.model, mode=args.fp_mode if fp else 'per_frame', frame_stride=args.frame_stride,
                                                    limit=stop, rows=n, mesh=os.path.relpath(mesh_path, ROOT), mesh_sha1=mesh_sha1,
                                                    depth_scale_m_per_unit=depth_scale, input_sha1=digest.hexdigest(),
                                                    **(dict(asset_files=asset, symmetry='identity', label=label) if args.mesh else {}))))
                selected = np.arange(n) % args.frame_stride == 0
                poses, per_frame_s = np.full((n, 4, 4), np.nan), np.full(n, np.nan)
                completed, errors = np.zeros(n, dtype=bool), [''] * n
                mode, registered, invocations = [''] * n, False, []
                if args.resume and out.exists():
                    with np.load(out, allow_pickle=False) as old:
                        recorded = json.loads(str(old['config'])) if 'config' in old.files else 'none (written before --resume existed)'
                        if recorded != config or not (np.array_equal(old['rows'], rows) and np.array_equal(old['times'], times)):
                            raise SystemExit(f'{out}: recorded config {recorded} or rows/times differ from this invocation {config}; refusing to mix outputs')
                        poses, per_frame_s, completed = old['poses_cam'].copy(), old['per_frame_s'].copy(), old['completed'].copy()
                        errors = [str(e) for e in old['errors']]
                        mode = [str(m) for m in old['mode']] if fp else mode
                    previous = json.loads(side.read_text()) if side.exists() else {}
                    if previous and previous.get('config') != config:
                        raise SystemExit(f'{side}: config differs from {out.name}; refusing to resume')
                    invocations = previous.get('invocations', [])
                elif out.exists():
                    print(run, view, f'overwriting {out.name} (no --resume)', flush=True)
                todo = [int(i) for i in np.flatnonzero(selected) if not completed[i] or (args.rerun_failed and errors[i])]
                if track and completed.any() and todo:
                    raise SystemExit(f'{out}: partial track; the tracker state is not checkpointed, so it cannot continue. Rerun this run without --resume')
                carried = int(completed.sum()) - int(completed[todo].sum())
                if not todo:
                    print(run, view, f'nothing to do: all {int(selected.sum())} selected rows of {out.name} are completed', flush=True)
                    continue
                if completed.any():
                    print(run, view, f'resuming {out.name}: {carried} completed rows kept, {len(todo)} to estimate', flush=True)
                invocations.append(dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), model_load_s=model_load_s, evaluated=0, rerun_failed=args.rerun_failed))

                def checkpoint():
                    failed = completed & (np.array(errors) != '')
                    timed = per_frame_s[np.isfinite(per_frame_s)]
                    save_atomic(out, lambda f: np.savez_compressed(f, rows=rows, times=times, poses_cam=poses, completed=completed, selected=selected,
                                per_frame_s=per_frame_s, errors=np.array(errors), config=np.array(json.dumps(config)), **(dict(mode=np.array(mode)) if fp else {})))
                    report = dict(model=args.model, depth_scale_m_per_unit=depth_scale, source_view=view, batch_size=args.batch_size, render_workers=args.render_workers, model_load_s=model_load_s, fp_mode=args.fp_mode if fp else None, fp_hypotheses=model.n_hypotheses if fp else None, inference_s=float(timed.sum()), per_frame_median_s=float(np.median(timed)) if len(timed) else None, completed=int(completed.sum()), errors={int(i): e for i, e in enumerate(errors) if e}, note=('FoundationPose from one real view. track: one registration from the SAM2 mask of the first masked frame, then mask-free frame-to-frame refinement with no loss detection or reinitialisation. register: independent registration per frame from its SAM2 mask.' + mesh_note + ' Finite output is not validated correctness.' if fp else 'Independent single-view per-frame estimates; finite output is not validated correctness. SAM2 supplies bounding boxes only.') + ' RGB-D uses original aligned depth, converted to metres once; zeros remain missing.'
                                  + ' completed counts rows that were run, failed ones included; finite_poses is availability only. With frame_stride N > 1 only rows 0, N, 2N, ... were estimated: the others are not_selected (completed=False, NaN pose and timing), neither failures nor interpolated. A resumed output keeps earlier rows (see invocations). DepthInvalid rows had their depth zeroed at preparation and were not estimated.',
                                  config=config, status='in_progress' if (selected & ~completed).any() else 'complete', rows=n, selected=int(selected.sum()),
                                  not_selected=int((~selected).sum()), pending=int((selected & ~completed).sum()), failed=int(failed.sum()),
                                  finite_poses=int((completed & ~failed & np.isfinite(poses).all(axis=(1, 2))).sum()),
                                  evaluated_this_invocation=invocations[-1]['evaluated'], carried_over=carried, invocations=invocations)
                    save_atomic(side, lambda f: f.write(json.dumps(report, indent=2).encode()))

                for i in todo:
                    poses[i], per_frame_s[i], errors[i], mode[i] = np.nan, np.nan, '', ''
                    if depth_ok is not None and not depth_ok[i]:
                        errors[i] = 'DepthInvalid: depth frame zeroed at preparation (RGB-depth capture offset over its limit); not estimated'
                    else:
                        t0 = time.perf_counter()
                        try:
                            rgb = np.ascontiguousarray(images[i][..., ::-1])
                            if not fp:
                                ys, xs = np.nonzero(masks[i])
                                bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            torch.cuda.reset_peak_memory_stats()
                            if not fp:
                                poses[i] = model.estimate(rgb, K, bbox, depth_m=None if depths is None else depths[i])
                            elif args.fp_mode == 'register' or not registered:
                                mode[i] = 'register'
                                if not masks[i].any():
                                    raise ValueError('empty SAM2 mask')
                                poses[i] = model.estimate(rgb, K, masks[i], depths[i])
                                registered = True
                            else:
                                mode[i] = 'track'
                                poses[i] = model.track(rgb, K, depths[i])
                            torch.cuda.synchronize()
                        except Exception as e:
                            poses[i] = np.nan
                            errors[i] = f'{type(e).__name__}: {e}'
                        per_frame_s[i] = time.perf_counter() - t0
                    completed[i] = True
                    invocations[-1]['evaluated'] += 1
                    checkpoint()
                    print(run, view, i, f'{per_frame_s[i]:.3f}s', errors[i] or 'ok', 'GPUpeakMB', round(torch.cuda.max_memory_allocated()/1e6), flush=True)
                print(run, view, f'evaluated {len(todo)} now, {carried} carried over; completed {int(completed.sum())}/{int(selected.sum())} selected of {n} rows, '
                      f'{int((completed & (np.array(errors) != "")).sum())} with errors -> {out.name}', flush=True)
    finally:
        if getattr(model, '_estimator', None) is not None:
            for net in (model._estimator.coarse_model, model._estimator.refiner_model):
                net.renderer.stop()


if __name__ == '__main__':
    main()
