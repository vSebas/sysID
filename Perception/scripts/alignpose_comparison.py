#!/usr/bin/env python3
"""AlignPose pilot for the collection223 camera-setting comparison.

AlignPose (Mikestikova et al., CVPR 2026; github.com/mikestikova/alignpose_project, cloned to Perception/external/alignpose with its
bop_toolkit / dinov2 / pixloc submodules) is a multi-view RGB featuremetric REFINER of given candidate poses: for every view it crops a
virtual camera around the candidate, renders the textured model there, registers DINOv2 (vitl14-reg, layer 18, PCA 256) features of the
render on the model surface and optimises ONE world pose so that they match the features of the real crops (PixLoc Levenberg-Marquardt,
scaled Barron loss, 30 iterations). No depth, no masks, no temporal model. The official modules are imported and called unchanged:

  check      CPU only: imports/versions, metre->millimetre and camera/pose conventions against the official helpers, capture clocks,
             left/right pairing, motion labels and the fusion gate for every run of --root (--mesh adds the asset/model checks)
  model      --mesh M: metric textured OBJ -> BOP-style millimetre PLY + texture (the one metre->millimetre conversion of the model)
  templates  --mesh M: official gen_templates.synthesize_templates + gen_repre.generate_dataset_repre (one object, sequential, GPU)
  refine     --mesh M --root R: official ViewProcessor + featuremetric_refiner_wrapper.refine_multiview_wrapper on the selected rows and
             candidates (--plan-only: CPU, writes the planned rows/views/fusion gate for review without loading any model)

  PY=Perception/external/alignpose_venv/bin/python; $PY -P -u /tmp/exposure223_alignpose.py <command> ...   (-P: nothing in /tmp importable)

Units/frames: AlignPose, FoundPose and BOP work in millimetres; calibration, meshes and poses here are metres. Converted exactly once on
each boundary: mesh vertices x1000 when the PLY is written (model), pose/camera translations x1000 into AlignPose and /1000 out (to_mm,
to_m). W = world_from_camera of input.json; AlignPose's world is that calibration world. MegaPose/FoundationPose poses_cam are
camera_from_object of their view, M3T poses and the input.json seed are left_from_object. Outputs: poses = left_from_object (m),
poses_world = world_from_object (m), on the clip rows/times of input.npz (unchanged), plus the actual left/right capture clocks.
Timing: the two cameras are not synchronised (right minus left capture -40..+27 ms); a two-view fusion is only run when the measured
image motion over that offset is below --max-async-px (SAM2 mask-centroid speed of each view), otherwise refinement stays single-view.
"""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time, types
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != HERE]  # never import the other helpers lying next to this file

P = Path('/home/saveas/Documents/SIA/Physics-Grounded_WMs/Perception')
AP = P / 'external/alignpose'                     # official code, unmodified
OUT = P / 'results/collection223_libero_exposure/alignpose'
SOURCE = P / 'results/collection223_exposure'     # original prepared clips: SAM2 masks / motion labels when --root lacks them (rows checked)
DATA = P / 'data/collection223'                   # raw recordings, read only for the capture clocks
RUNS = 'run8,run10,' + ','.join(f'run{k}' for k in range(11, 18))
VIEWS = ('left', 'right')
DATASET, OBJ = 'collection223_libero', '1'        # AlignPose custom-dataset name and object id (= models/1.ply)
CANDIDATES = ('seed', 'm3t', 'm3t_rgbd', 'foundationpose_register_left_stride3', 'foundationpose_register_right_stride3',
              'foundationpose_track_left', 'foundationpose_track_right', 'megapose_rgbd_left_stride3', 'megapose_rgbd_right_stride3')
SIDECAR = {'m3t': 'tracking.json'}                # every other candidate NPZ has <name>.json next to it
VARIANTS = ('both', 'left', 'right', 'own')       # own = the candidate's source view (left for the two-view M3T and the seed)
CODE_VERSION = 'v2'                               # joins the resume key: outputs of an older output layout are never mixed into a tag
REQUIRED = dict(core_pilot=dict(runs=RUNS.split(','), candidates=['m3t', 'megapose_rgbd_left_stride3', 'megapose_rgbd_right_stride3',
                                                                  'foundationpose_register_left_stride3', 'foundationpose_register_right_stride3'],
                                variants=['both', 'own'], rows='pilot'),
                async_diagnostic=dict(runs=['run12', 'run16', 'run17'], candidates=['megapose_rgbd_left_stride3', 'megapose_rgbd_right_stride3'],
                                      variants=['both'], rows='motion3'))
SCOPES = dict(mono='one capture, single-view refinement (no fusion)',
              fused_near_static='two views fused, gate passed, phase pre_release/rest',
              fused_moving_gate_passed='two views fused, gate passed although the phase is motion',
              forced_async='DIAGNOSTIC ONLY: two non-simultaneous captures fused although the gate blocked them (--allow-async)',
              not_evaluated_async='two-view fusion blocked by the gate: not evaluated (not a failure)')
GATE_NOTE = ('The gate uses the SAM2 mask-centroid speed of each view times the left/right capture offset; it does not measure rotation, motion '
             'blur or sub-frame timing, so a passed gate is not proof that the two captures show the same pose.')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')                                  # headless pyrender (official gen_templates does the same)
os.environ.setdefault('TORCH_HOME', str(P / 'checkpoints/alignpose/torch_hub'))   # DINOv2 weights: hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth
for _p in reversed([AP, AP / 'src/external/bop_toolkit', AP / 'src/external/dinov2', AP / 'src/external/pixloc']):  # official PYTHONPATH order
    sys.path.insert(0, str(_p))
WEIGHTS = Path(os.environ['TORCH_HOME']) / 'hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth'


# ----------------------------------------------------------------------------- small helpers
def sha(path, algo='sha256'):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(P))
    except ValueError:
        return str(p)


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=plain))
    tmp.replace(path)


def to_mm(T):
    """metres -> millimetres for a 4x4 rigid transform (into AlignPose)."""
    T = np.array(T, float)
    T[:3, 3] *= 1e3
    return T


def to_m(T):
    """millimetres -> metres (out of AlignPose)."""
    T = np.array(T, float)
    T[:3, 3] /= 1e3
    return T


def rot_deg(A, B):
    """Rotation angle between two poses; atan2 of the skew and trace parts, so ~1e-6 non-orthonormal stored rotations do not read as 0.05 deg."""
    M = A[:3, :3].T @ B[:3, :3]
    s = np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2
    return float(np.degrees(np.arctan2(s, (np.trace(M) - 1) / 2)))


def erode1(m):
    """4-neighbour erosion by one pixel (same as the report helper's erode)."""
    e = m.copy()
    e[1:] &= m[:-1]
    e[:-1] &= m[1:]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return e


def depth_stats(rend, ref, meas):
    """Measured minus rendered depth (m) over rendered silhouette, eroded SAM2 mask and valid measured depth (the report helper's definition):
    (p10, p50, p90, median |residual|, pixels); NaN below 20 pixels. AlignPose itself never sees depth, so this is an independent check
    (residual depth-vs-RGB model mismatch of the setup included, not corrected)."""
    if rend is None or ref is None or meas is None:
        return (np.nan,) * 4 + (0,)
    sel = rend[0] & erode1(ref) & (meas > 0)
    n = int(sel.sum())
    if n < 20:
        return (np.nan,) * 4 + (n,)
    r = meas[sel] - rend[1][sel]
    p10, p50, p90 = np.percentile(r, [10, 50, 90])
    return float(p10), float(p50), float(p90), float(np.median(np.abs(r))), n


def project(K, T_cam_world, X):
    q = (X @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]) @ K.T
    return q[:, :2] / q[:, 2:]


def git(*args):
    return subprocess.run(['git', '-C', str(AP), *args], capture_output=True, text=True).stdout.strip()


def alignpose_info():
    return dict(repo='https://github.com/mikestikova/alignpose_project', path=rel(AP), commit=git('rev-parse', 'HEAD'),
                submodules=git('submodule', 'status'), local_changes=git('status', '--porcelain', '--ignore-submodules=none') or 'none')


def env_info():
    import importlib
    sp = Path(sys.prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    info = dict(python=sys.version.split()[0], executable=sys.executable, torch_home=os.environ['TORCH_HOME'],
                pyopengl_platform=os.environ.get('PYOPENGL_PLATFORM'),
                venv=dict(prefix=sys.prefix, own_packages=sorted(p.name[:-len('.dist-info')] for p in sp.glob('*.dist-info')),
                          pth={p.name: p.read_text().strip() for p in sp.glob('zz_*.pth')},
                          install='uv 0.12.10 pip install --no-deps from PyPI into this venv only; torch/numpy/... come unchanged from the host .venv via the .pth'))
    for m in ('torch', 'torchvision', 'numpy', 'scipy', 'sklearn', 'pandas', 'trimesh', 'pyrender', 'OpenGL', 'pyglet', 'kornia', 'omegaconf',
              'cv2', 'PIL', 'torchinfo', 'transformers', 'h5py'):
        try:
            info[m] = getattr(importlib.import_module(m), '__version__', '?')
        except Exception as e:  # noqa: BLE001 - report, never fail on a version probe
            info[m] = f'unavailable: {e}'
    try:
        import xformers  # noqa: F401
        info['xformers'] = 'installed'
    except ImportError:
        info['xformers'] = 'not installed: DINOv2 uses its standard attention fallback (same model and weights)'
    import torch
    info['cuda'] = dict(available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    info['dinov2_weights'] = dict(path=rel(WEIGHTS), bytes=WEIGHTS.stat().st_size if WEIGHTS.exists() else None,
                                  url='https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth')
    return info


def gpu_guard(a):
    """The 6 GB card runs one job at a time: refuse when another compute process holds >= 300 MiB (desktop apps hold < 100)."""
    if a.allow_shared_gpu:
        return
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    busy = [ln for ln in out.splitlines() if ln.strip() and int(ln.split(',')[1]) >= 300 and int(ln.split(',')[0]) != os.getpid()]
    if busy:
        raise SystemExit(f'GPU busy with other compute jobs {busy}: not starting (sequential use only; --allow-shared-gpu overrides)')


# ----------------------------------------------------------------------------- config (results/.../alignpose/config.json)
def official_opts():
    """Option values of the official ycbv configs (all five official datasets use the same values apart from names and paths)."""
    out = {}
    for key, sub in (('gen_templates_opts', 'gen_templates'), ('gen_repre_opts', 'gen_repre'), ('refine_opts', 'refine_multiview')):
        f = AP / 'src/configs' / sub / 'ycbv.json'
        out[key] = dict(values=json.loads(f.read_text())[key], source=rel(f), sha256=sha(f))
    return out


def config(out):
    path = out / 'config.json'
    if not path.exists():
        save_json(path, dict(
            created=time.strftime('%Y-%m-%d %H:%M:%S'), alignpose=alignpose_info(), official=official_opts(), dataset_name=DATASET, object_id=OBJ,
            overrides=dict(object_dataset=f'{DATASET} (custom: models/{{obj_id}}.ply, one object)', object_lids='None (official listing of models/*.ply)',
                           input_path='unused: candidates are read from the prepared clip NPZ files, not from a BOP csv',
                           nms='not applied: one object; every candidate is refined separately so before/after is reported per source (official BOP '
                               'runs keep the best-scoring of overlapping candidates)',
                           vis_results=False, output_dir='official OUTPUT_DIR (upstream "TODO: specify output dir") pointed at assets/<mesh tag>'),
            pilot=dict(candidates=list(CANDIDATES), variants=['both', 'own'], max_async_px=1.0, landing_fraction=0.5, motion_stride=3,
                       rules=dict(seed='input.json seed_index (static, before release)', fast_flight='motion row with the largest left SAM2 '
                                  'mask-centroid speed', landing='first later motion row whose speed fell below landing_fraction x that peak '
                                  '(else the last motion row)', settled='last rest row', pool='rows where every requested non-seed candidate '
                                  'is valid (else any)', motion3='motion rows with clip index % motion_stride == 0 (the stride-3 estimate rows)',
                                  gate='two views fused only if (largest SAM2 mask-centroid speed of the two views) x (capture offset) <= max_async_px; '
                                       'unknown speed: fused only at rest after the reviewed motion; each view uses the capture nearest to the '
                                       'candidate source capture')),
            note='Edit this file to change defaults; every output records the resolved values.'))
    return json.loads(path.read_text())


def versions(cfg, a):
    """Template/representation versions: the official names for the full 57x14 default, a distinct name for anything else."""
    gt = cfg['official']['gen_templates_opts']['values']
    vp, ip = a.viewpoints or gt['min_num_viewpoints'], a.inplane or gt['num_inplane_rotations']
    standard = (vp, ip) == (gt['min_num_viewpoints'], gt['num_inplane_rotations'])
    tv, rv = cfg['official']['gen_repre_opts']['values']['templates_version'], cfg['official']['gen_repre_opts']['values']['version']
    return (tv, rv, True, vp, ip) if standard else (f'{tv}_NONSTANDARD_{vp}x{ip}', f'{rv}_NONSTANDARD_{vp}x{ip}', False, vp, ip)


# ----------------------------------------------------------------------------- mesh -> millimetre model
def asset_dir(out, mesh):
    return out / 'assets' / f'{mesh.stem}_{sha(mesh, "sha1")[:12]}'


def model_tpath(d):
    return str(d / 'models' / '{obj_id}.ply')


def mesh_ids(mesh):
    s1, s256 = sha(mesh, 'sha1'), sha(mesh)
    aj = mesh.parent / 'asset.json'
    asset = json.loads(aj.read_text()) if aj.exists() else {}
    own = any(f.get('sha256') == s256 for f in (asset.get('files') or {}).values())
    return dict(path=rel(mesh), sha1=s1, sha256=s256, asset_id=asset.get('id') if own else None, asset_scale=asset.get('scale') if own else None,
                asset_frame=asset.get('frame') if own else None)


def referenced(obj):
    mtl = [obj.parent / ln.split(None, 1)[1].strip() for ln in obj.read_text(errors='replace').splitlines() if ln.startswith('mtllib ')]
    tex = []
    for m in mtl:
        if not m.exists():
            raise SystemExit(f'{obj}: referenced MTL {m} is missing')
        tex += [m.parent / ln.split(None, 1)[1].strip() for ln in m.read_text(errors='replace').splitlines() if ln.strip().startswith('map_Kd')]
    if len(tex) != 1 or not tex[0].exists():
        raise SystemExit(f'{obj}: needs exactly one existing map_Kd texture (found {tex}); AlignPose matches features of the rendered texture')
    return mtl, tex[0]


def cmd_model(a):
    import trimesh
    mesh = a.mesh.resolve()
    d = asset_dir(a.out, mesh)
    mtl, tex = referenced(mesh)
    m = trimesh.load(mesh, process=False)  # keeps the OBJ face/uv order (trimesh splits corners whose vt/vn differ)
    if not isinstance(m, trimesh.Trimesh) or m.visual.kind != 'texture' or m.visual.material.image is None:
        raise SystemExit(f'{mesh}: not a single textured mesh ({type(m).__name__}, visual {getattr(m.visual, "kind", None)})')
    ext = m.extents
    if not 0.01 < ext.max() < 0.5:
        raise SystemExit(f'{mesh}: extents {ext} are not metres of a hand-sized object; --mesh must be the metric asset')
    mm = m.copy()
    mm.vertices = m.vertices * 1000.0  # THE metre -> millimetre conversion of the model (BOP / FoundPose / AlignPose unit), applied once
    head, sep, body = trimesh.exchange.ply.export_ply(mm, encoding='binary', include_attributes=True).partition(b'end_header\n')
    lines = head.split(b'\n')
    lines.insert(2, b'comment TextureFile ' + tex.name.encode())  # BOP convention, read by trimesh's PLY loader
    tmp = d / 'models.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / f'{OBJ}.ply').write_bytes(b'\n'.join(lines) + sep + body)
    shutil.copy2(tex, tmp / tex.name)
    # verify with the loaders AlignPose itself uses: ObjectDataset -> trimesh.load_mesh, PyrenderRasterizer -> trimesh.load (both processed)
    raw, a1, a2 = trimesh.load(tmp / f'{OBJ}.ply', process=False), trimesh.load_mesh(tmp / f'{OBJ}.ply'), trimesh.load(tmp / f'{OBJ}.ply')
    checks = dict(
        triangles_x1000_max_err_mm=float(np.abs(raw.vertices[raw.faces] - 1000.0 * m.vertices[m.faces]).max()),  # float32 PLY
        corner_uv_max_err=float(np.abs(raw.visual.uv[raw.faces] - m.visual.uv[m.faces]).max()),
        faces=[len(raw.faces), len(m.faces)], textured_as_loaded_by_alignpose=all(x.visual.kind == 'texture' and x.visual.material.image is not None
                                                                                for x in (a1, a2)),
        texture_size=list(a2.visual.material.image.size), bounds_mm_as_loaded=a1.bounds.tolist(), bounds_m_source=m.bounds.tolist())
    if not (checks['triangles_x1000_max_err_mm'] < 1e-3 and checks['corner_uv_max_err'] < 1e-6 and checks['faces'][0] == checks['faces'][1]
            and checks['textured_as_loaded_by_alignpose'] and np.allclose(a1.bounds, 1000.0 * m.bounds, atol=1e-3)):
        raise SystemExit(f'model conversion check failed: {checks}')
    centre = m.bounds.mean(0)
    info = dict(tag=d.name, source=dict(mesh_ids(mesh), mtl={rel(x): sha(x) for x in mtl}, texture={rel(tex): sha(tex)}),
                unit_conversion='model vertices x 1000 (metres -> millimetres), applied once here; AlignPose/FoundPose/BOP expect millimetre models',
                frame='unchanged: the PLY frame is the --mesh frame in millimetres (no centring, no axis change)',
                source_extents_m=ext.tolist(), source_bbox_centre_m=centre.tolist(), centred=bool(np.abs(centre).max() < 1e-4),
                model_extents_mm=(1000.0 * ext).tolist(), counts=dict(vertices=len(m.vertices), faces=len(m.faces)), checks=checks,
                files={n: sha(tmp / n) for n in (f'{OBJ}.ply', tex.name)}, trimesh=trimesh.__version__, created=time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(tmp / 'model_info.json', info)
    shutil.rmtree(d / 'models', ignore_errors=True)
    tmp.rename(d / 'models')
    print('MODEL', rel(d / 'models'), json.dumps(dict(extents_mm=info['model_extents_mm'], centred=info['centred'], checks=checks), default=plain))
    return info


def model_info(d, mesh):
    f = d / 'models' / 'model_info.json'
    if not f.exists():
        raise SystemExit(f'{rel(f)} missing: run "model --mesh {mesh}" first')
    info = json.loads(f.read_text())
    if info['source']['sha256'] != sha(mesh):
        raise SystemExit(f'{rel(f)} was written for another mesh')
    return info


# ----------------------------------------------------------------------------- official modules
def alignpose(asset_root):
    """Import the official modules (unchanged) and point their output root (upstream constant, "TODO: specify output dir") at asset_root."""
    import torch  # noqa: F401
    from src.utils_multiview import constants
    from src.utils_multiview.datasets import object_dataset
    from src.scripts import gen_templates, gen_repre
    for mod in (constants, object_dataset, gen_templates, gen_repre):
        mod.OUTPUT_DIR = Path(asset_root)
    from src.utils_multiview.opts import GenTemplatesOpts, GenRepreOpts, RefineOpts  # noqa: F401
    from src.utils_multiview.pipeline.refinement_pipeline import MultiviewPoseRefiner  # noqa: F401
    from src.utils_multiview.refinement import featuremetric_refiner_wrapper  # noqa: F401
    from src.utils_multiview.datasets.scene_dataset import SceneDataset  # noqa: F401
    from src.utils_multiview.structs.data_structures import View  # noqa: F401
    from foundpose.utils import structs, misc, renderer_builder  # noqa: F401
    from foundpose.utils.renderer_base import RenderType  # noqa: F401
    return types.SimpleNamespace(**{k: v for k, v in locals().items() if k != 'asset_root'})


def cmd_templates(a):
    import cv2, torch
    cfg, mesh = config(a.out), a.mesh.resolve()
    d = asset_dir(a.out, mesh)
    minfo = model_info(d, mesh)
    tv, rv, standard, vp, ip = versions(cfg, a)
    gpu_guard(a)
    torch.manual_seed(0)  # PCA subsampling uses torch.randperm; the official template sampling seeds numpy itself
    ap = alignpose(d)
    gt, gr = cfg['official']['gen_templates_opts']['values'], cfg['official']['gen_repre_opts']['values']
    opts_t = ap.GenTemplatesOpts(version=tv, object_dataset=DATASET, path_to_models=model_tpath(d), object_lids=None, min_num_viewpoints=vp,
                                 num_inplane_rotations=ip, crop=gt['crop'], crop_rel_pad=gt['crop_rel_pad'], crop_size=tuple(gt['crop_size']))
    opts_r = ap.GenRepreOpts(version=rv, templates_version=tv, object_dataset=DATASET, path_to_models=model_tpath(d), object_lids=None,
                             extractor_name=gr['extractor_name'], grid_cell_size=gr['grid_cell_size'], apply_pca=gr['apply_pca'],
                             pca_components=gr['pca_components'])
    t0 = time.perf_counter()
    ap.gen_templates.synthesize_templates(opts_t)
    t1 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ap.gen_repre.generate_dataset_repre(opts_r)
    t2 = time.perf_counter()
    tdir, repre = d / 'templates' / tv / DATASET / OBJ, d / 'object_repre' / DATASET / rv / OBJ / 'repre.pth'
    meta = json.loads((tdir / 'metadata.json').read_text())
    pca = torch.load(repre)['feat_raw_projectors'][0]['pca_projector']
    pick = np.linspace(0, len(meta) - 1, 16).astype(int)
    tiles = [cv2.resize(cv2.imread(meta[i]['rgb_image_path']), (210, 210)) for i in pick]
    cv2.imwrite(str(d / f'templates_{tv}_sheet.jpg'), np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(4)]))
    info = dict(templates_version=tv, repre_version=rv, standard=standard, viewpoints=vp, inplane_rotations=ip, templates=len(meta),
                gen_templates_opts=opts_t._asdict(), gen_repre_opts=opts_r._asdict(), templates_s=t1 - t0, repre_s=t2 - t1,
                repre=rel(repre), repre_sha256=sha(repre), pca_components=int(pca['components'].shape[0]), pca_input_dim=int(pca['components'].shape[1]),
                pca_explained_variance_ratio_sum=float(pca['explained_variance_ratio'].sum()),
                torch_gpu_peak_mb_repre=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
                pca_fit='sklearn PCA on CPU (official projector_util.PCAProjector; at most 100000 template feature vectors)',
                model=minfo['files'], env=env_info(), alignpose=alignpose_info(), created=time.strftime('%Y-%m-%d %H:%M:%S'),
                deviation=None if standard else f'NON-STANDARD template set {vp} viewpoints x {ip} in-plane (official 57 x 14); results are not the standard method')
    save_json(d / f'templates_{tv}.json', info)
    print('TEMPLATES', json.dumps({k: info[k] for k in ('templates', 'templates_s', 'repre_s', 'pca_explained_variance_ratio_sum', 'torch_gpu_peak_mb_repre',
                                                       'standard')}, default=plain))


# ----------------------------------------------------------------------------- clip data
def capture_clock(run, rows, times, offs):
    """Actual left/right colour capture times of the clip rows (s since the first trajectory step_start), from the raw HDF5."""
    import h5py
    f = DATA / run / 'trajectory.hdf5'
    with h5py.File(f, 'r') as h:
        s, L, R = (h['timestamps'][k][:] for k in ('step_start', 'cam_left_color_hw_ts', 'cam_right_color_hw_ts'))
    if not np.allclose((R - L)[rows], offs, rtol=0, atol=1e-3):
        raise SystemExit(f'{run}: input.npz camera_offset_ms differs from the recording clocks')
    left, right = L[rows] / 1e3 - s[0], R[rows] / 1e3 - s[0]
    axis = 'left_capture' if np.allclose(left, times, rtol=0, atol=1e-6) else 'step_start' if np.allclose(s[rows] - s[0], times, rtol=0, atol=1e-6) else 'unknown'
    return dict(left=left, right=right, axis=axis, source=rel(f))


def find(d, run, name, rows):
    for f in (d / name, SOURCE / run / name):
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                if 'rows' in z.files and np.array_equal(z['rows'], rows):
                    return f, {k: z[k] for k in z.files}
    return None, None


def clip(root, run):
    d = root / run
    meta = json.loads((d / 'input.json').read_text())
    with np.load(d / 'input.npz', allow_pickle=False) as z:
        rows, times, offs, images = z['rows'], z['times'], z['camera_offset_ms'], {v: z[v] for v in VIEWS}
    n = len(rows)
    cams = {v: dict(K=np.array(meta['cameras'][v]['K'], float), W=np.array(meta['cameras'][v]['W'], float)) for v in VIEWS}
    masks, msrc = {}, {}
    for v in VIEWS:
        f, z = find(d, run, f'{v}_sam2.npz', rows)
        masks[v] = np.unpackbits(z['bits'], axis=1)[:, :images[v][0].size // 3].reshape(n, *images[v].shape[1:3]).astype(bool) if z else None
        msrc[v] = rel(f) if f else None
    if 'motion_review' in meta:
        motion = np.isin(np.arange(n), [int(k) for g in meta['motion_review']['clip_indices'] for k in g])
        motion_src = f"input.json motion_review {meta['motion_review'].get('intervals_s')} on {meta['motion_review'].get('time_base')}"
    else:
        f, z = find(d, run, 'alignment.npz', rows)
        motion = z['motion_review'].astype(bool) if z is not None and 'motion_review' in z else np.zeros(n, bool)
        motion_src = f'{rel(f)} motion_review' if z is not None and 'motion_review' in z else 'none'
    if motion.any():
        first = np.flatnonzero(motion)[0]
        phase = np.where(motion, 'motion', np.where(np.arange(n) < first, 'pre_release', 'rest'))
    else:
        phase = np.full(n, 'unknown')
    clk = capture_clock(run, rows, times, offs)
    speed = {v: image_speed(masks[v], clk[v]) for v in VIEWS}
    f, z = find(d, run, 'depth_input.npz', rows)  # raw aligned depth, only for the independent depth-consistency diagnostic
    depth = dict(source=rel(f) if f else None, scale_m_per_unit=float(z['scale_m_per_unit']) if z else None, maps={v: z[v] for v in VIEWS} if z else None,
                 valid={v: z[f'{v}_depth_valid'].astype(bool) if f'{v}_depth_valid' in z else np.ones(n, bool) for v in VIEWS} if z else None)
    return types.SimpleNamespace(run=run, dir=d, meta=meta, rows=rows, times=times, offs=offs, images=images, cams=cams, masks=masks,
                                 mask_source=msrc, motion=motion, motion_source=motion_src, phase=phase, clk=clk, speed=speed, n=n, depth=depth)


def image_speed(masks, t):
    """SAM2 mask-centroid speed (px/s) on that view's capture clock: central difference over the nearest earlier / later DISTINCT captures
    (repeated captures skipped; one-sided at the clip ends); NaN where those masks are empty."""
    n = len(t)
    sp = np.full(n, np.nan)
    if masks is None:
        return sp
    c = np.full((n, 2), np.nan)
    for j in range(n):
        ys, xs = np.nonzero(masks[j])
        if len(xs):
            c[j] = xs.mean(), ys.mean()
    for j in range(n):
        lo = next((k for k in range(j - 1, -1, -1) if t[k] < t[j]), j)
        hi = next((k for k in range(j + 1, n) if t[k] > t[j]), j)
        if hi != lo and np.isfinite(c[[lo, hi]]).all():
            sp[j] = np.linalg.norm(c[hi] - c[lo]) / (t[hi] - t[lo])
    return sp


def candidates(c, names, mesh, allow_unverified):
    """Valid candidate rows and left_from_object poses; refuses candidates not expressed in the --mesh frame (e.g. the cuboid proxy)."""
    ids, Wl, out, notes = mesh_ids(mesh), c.cams['left']['W'], {}, {}
    for name in names:
        if name == 'seed':
            asset = c.meta.get('asset') or {}
            ok = any(f.get('sha256') == ids['sha256'] for f in (asset.get('files') or {}).values())
            why = f"input.json asset {asset.get('id')}" if asset else 'input.json has no asset block (cuboid-proxy seed)'
            T = np.full((c.n, 4, 4), np.nan)
            j = int(c.meta.get('seed_index', 0))
            T[j] = np.array(c.meta['seed_pose'], float)
            valid, view = np.isfinite(T).all(axis=(1, 2)), None
            src = dict(file=rel(c.dir / 'input.json'), sha1=sha(c.dir / 'input.json', 'sha1'), seed_index=j, seed_source=c.meta.get('seed_source'),
                       seed_d2_branch=c.meta.get('seed_d2_branch'))
        else:
            f = c.dir / f'{name}.npz'
            if not f.exists():
                notes[name] = 'missing'
                continue
            with np.load(f, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            if not (np.array_equal(d['rows'], c.rows) and np.allclose(d['times'], c.times, rtol=0, atol=1e-9)):
                notes[name] = 'rows/times differ from input.npz'
                continue
            sf = f.with_name(SIDECAR.get(name, f'{name}.json'))
            side = json.loads(sf.read_text()) if sf.exists() else {}
            cfg = json.loads(str(d['config'])) if 'config' in d else {}
            if 'poses_cam' in d:
                view = cfg.get('view') or next((v for v in VIEWS if f'_{v}' in name), None)
                if view not in VIEWS:
                    notes[name] = 'poses_cam without a view'
                    continue
                T = np.einsum('ij,njk->nik', np.linalg.inv(Wl) @ c.cams[view]['W'], d['poses_cam'])  # camera_from_object -> left_from_object
            else:
                view, T = None, d['poses']  # two-view tracker: left_from_object
            n = c.n
            valid = np.isfinite(T).all(axis=(1, 2))
            for k in ('selected', 'completed'):
                if k in d:
                    valid &= d[k].astype(bool)
            if 'errors' in d:
                valid &= d['errors'].astype(str) == ''
            rec = dict(mesh_sha1=cfg.get('mesh_sha1') or side.get('mesh_sha1'), asset_id=side.get('asset_id'), mesh=cfg.get('mesh') or side.get('mesh'))
            ok = rec['mesh_sha1'] == ids['sha1'] or (ids['asset_id'] is not None and rec['asset_id'] == ids['asset_id']) or bool(
                rec['mesh'] and (P / rec['mesh']).resolve() == mesh)
            why = f'recorded {rec}'
            src = dict(file=rel(f), sha1=sha(f, 'sha1'), sidecar=rel(sf) if sf.exists() else None, recorded=rec, config=cfg, rows_valid=int(valid.sum()), n=n)
        if not ok and not allow_unverified:
            notes[name] = f'refused: frame not verified as the --mesh frame ({why})'
            continue
        out[name] = dict(T_left=T, valid=valid, view=view, frame_verified=bool(ok), frame_note=why, source=src,
                         time=c.clk[view] if view else c.clk['left'], own=view or 'left')
    return out, notes


def select_rows(c, cands, spec, pilot):
    """{clip index: label} for the requested rows (see config.json pilot.rules)."""
    idx, seed = np.arange(c.n), int(c.meta.get('seed_index', 0))
    sets = [v['valid'] for k, v in cands.items() if k != 'seed']
    pool = np.zeros(c.n, bool)
    if sets:
        pool = np.logical_and.reduce(sets)
        pool = pool if pool.any() else np.logical_or.reduce(sets)
    if 'seed' in cands:
        pool[seed] = True
    sel = {}

    def add(j, label):
        sel[int(j)] = f'{sel[int(j)]}+{label}' if int(j) in sel else label

    if spec == 'seed':
        add(seed, 'seed')
    elif spec == 'all':
        for j in np.flatnonzero(pool):
            add(j, str(c.phase[j]))
    elif spec == 'motion3':
        for j in np.flatnonzero(pool & c.motion & (idx % pilot['motion_stride'] == 0)):
            add(j, 'motion3')
    elif spec == 'pilot':
        add(seed, 'seed_static')
        sp = c.speed['left'] if np.isfinite(c.speed['left']).any() else c.speed['right']
        mot = np.flatnonzero(pool & c.motion)
        if len(mot):
            s = np.where(np.isfinite(sp[mot]), sp[mot], -1.0)
            fast = int(mot[np.argmax(s)]) if (s > 0).any() else int(mot[len(mot) // 2])
            later = [int(m) for m in mot if m > fast and np.isfinite(sp[m]) and sp[m] < pilot['landing_fraction'] * sp[fast]]
            add(fast, 'fast_flight')
            add(later[0] if later else int(mot[-1]), 'landing')
        rest = np.flatnonzero(pool & (c.phase == 'rest'))
        if len(rest) or pool.any():
            add(rest[-1] if len(rest) else np.flatnonzero(pool)[-1], 'settled')
    else:  # "0,3,6" for every run or "run11:0,15;run12:3"
        for part in spec.split(';'):
            run, _, js = part.rpartition(':')
            if run in ('', c.run):
                for j in js.split(','):
                    if j.strip():
                        add(int(j), 'requested')
    return {j: lab for j, lab in sorted(sel.items()) if 0 <= j < c.n}


def plan(c, cand, variant, j, max_px, allow_async):
    """Views (name, clip index) of one refinement and the fusion gate. Each view uses the capture nearest to the candidate's source capture."""
    tc = cand['time'][j]
    rows = {v: int(np.argmin(np.abs(c.clk[v] - tc))) for v in VIEWS}
    if cand['view'] in VIEWS:
        rows[cand['view']] = j  # its own capture
    use = {'both': VIEWS, 'left': ('left',), 'right': ('right',), 'own': (cand['own'],)}[variant]
    views = [(v, rows[v]) for v in use]
    tv = [c.clk[v][r] for v, r in views]
    dt = max(tv) - min(tv)
    sp = [c.speed[v][r] for v, r in views]
    known = [s for s in sp if np.isfinite(s)]
    shift = max(known) * dt if len(views) > 1 and known else (0.0 if len(views) == 1 else np.nan)
    part = '' if len(known) == len(sp) else f' (speed of {len(known)}/{len(sp)} views)'
    if len(views) == 1:
        ok, gate = True, 'single capture: mono refinement, no fusion'
    elif np.isfinite(shift):
        ok = shift <= max_px
        gate = (f'gate {"passed" if ok else "blocked"}: SAM2 centroid shift {shift:.2f} px over the {dt * 1e3:.1f} ms capture offset (limit {max_px} px)'
                f'{part}; rotation/blur not measured')
    elif c.phase[j] == 'rest':  # after the reviewed motion; before release the hand may still move the box
        ok, gate = True, f'gate passed: centroid speed unavailable, at rest after the reviewed motion, {dt * 1e3:.1f} ms offset; rotation/blur not measured'
    else:
        ok, gate = False, f'gate blocked: centroid speed unavailable in phase {c.phase[j]}, {dt * 1e3:.1f} ms offset'
    forced = bool(not ok and allow_async)
    if forced:
        ok, gate = True, gate + ' | FORCED ASYNCHRONOUS DIAGNOSTIC FUSION: the two captures are NOT simultaneous'
    if len(views) == 1:
        scope = 'mono'
    elif not ok:
        scope = 'not_evaluated_async'
    elif forced:
        scope = 'forced_async'
    else:
        scope = {'pre_release': 'fused_near_static', 'rest': 'fused_near_static', 'motion': 'fused_moving_gate_passed'}.get(c.phase[j], 'fused_unknown_phase')
    diag = {v: rows[v] for v in VIEWS}  # silhouette/depth diagnostics in both views (used ones at the refined captures)
    diag.update(dict(views))
    return dict(views=views, diag=diag, async_ms=dt * 1e3, shift_px=shift, ok=ok, gate=gate, forced=forced, scope=scope,
                init_offset_ms=max(abs(c.clk[v][r] - tc) for v, r in views) * 1e3)


# ----------------------------------------------------------------------------- refinement with the official modules
class Refiner:
    def __init__(self, ap, cfg, d, rv, device):
        import torch
        o = cfg['official']['refine_opts']['values']
        self.ap, self.device, self.torch = ap, device, torch
        self.opts = ap.RefineOpts(input_path='unused: candidates come from the prepared clip NPZ files', version=o['version'], repre_version=rv,
                                  object_dataset=DATASET, path_to_models=model_tpath(d), extractor_name=o['extractor_name'],
                                  grid_cell_size=o['grid_cell_size'], crop_size=tuple(o['crop_size']), crop_rel_pad=o['crop_rel_pad'],
                                  loss_fn=o['loss_fn'], num_iters=o['num_iters'], nms=False, nms_threshold=o['nms_threshold'], vis_results=False, debug=False)
        t = time.perf_counter()
        self.objects = ap.object_dataset.ObjectDataset(dataset_name=DATASET, model_tpath=model_tpath(d), object_ids=[OBJ])
        self.objects.load_representations(repre_version=rv, device=device)
        self.mv = ap.MultiviewPoseRefiner(opts=self.opts, object_database=self.objects, device=device)  # DINOv2 extractor + 420x420 renderer
        self.obj = self.objects.objects[OBJ]
        self.sil = ap.renderer_builder.build(renderer_type=ap.renderer_builder.RendererType.PYRENDER_RASTERIZER, model_path=None)
        self.sil.add_object_model(OBJ, self.obj.model_path)  # separate full-image renderer, only for the silhouette diagnostics
        self.load_s = time.perf_counter() - t
        self._views = {}

    def view(self, c, name, row):
        import cv2
        key = (c.run, name, row)
        if key not in self._views:
            K, W, bgr = c.cams[name]['K'], c.cams[name]['W'], c.images[name][row]
            cam = self.ap.structs.PinholePlaneCameraModel(width=bgr.shape[1], height=bgr.shape[0], f=(K[0, 0], K[1, 1]), c=(K[0, 2], K[1, 2]),
                                                          T_world_from_eye=to_mm(W))  # = BOP cam_K + inv([cam_R_w2c | cam_t_w2c]) in mm
            img = self.ap.SceneDataset._normalize_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))  # official image normalisation (BOP/custom loaders)
            self._views = {k: v for k, v in self._views.items() if k[0] == c.run}
            self._views[key] = self.ap.View(camera_id=name, camera=cam, image_id=int(row), image=img)
        return self._views[key]

    def render(self, cam, T_wm):
        """(silhouette bool, z-depth in metres) of the model at world_from_object T_wm (mm) in a full-image camera; diagnostics only."""
        T_cm = np.linalg.inv(cam.T_world_from_eye) @ T_wm
        if T_cm[2, 3] <= 0:
            return None
        r = self.sil.render_object(obj_id=OBJ, pose_m2c=T_cm, camera_intrinsics=cam, render_types=[self.ap.RenderType.MASK, self.ap.RenderType.DEPTH])
        return np.asarray(r[self.ap.RenderType.MASK], bool), np.asarray(r[self.ap.RenderType.DEPTH], np.float32) / 1e3  # renderer depth is mm

    def refine(self, views, T_wm, keep=False):
        """One official multi-view refinement of world_from_object T_wm (mm) on the given View objects (as MultiviewPoseRefiner.refine_object_pose
        / run_mv_refinement, but keeping the per-view cost sequence; a failed refinement keeps the initial pose, as upstream)."""
        torch, ap = self.torch, self.ap
        cuda = self.device == 'cuda'
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        pose = ap.structs.ObjectPose(R=T_wm[:3, :3], t=T_wm[:3, 3:])
        sync()
        t0 = time.perf_counter()
        per_view = {}
        for v in views:
            vc, query, template, bad = self.mv.view_processor(view=v, cand_object=self.obj, object_pose_wm=T_wm)
            if not bad:
                per_view[v.camera_id] = (vc, query, template)
        sync()
        t1 = time.perf_counter()
        out = dict(T=T_wm, failed=True, cost0={}, cost1={}, steps=-1, error='', used=list(per_view), vis=per_view if keep else None)
        if not per_view:
            out['error'] = 'no view produced template features (candidate outside the view?)'
        else:
            names = list(per_view)
            res, failed, costs = ap.featuremetric_refiner_wrapper.refine_multiview_wrapper(
                initial_pose_wm=pose, templates=[per_view[n][2] for n in names], queries=[per_view[n][1] for n in names],
                cameras=[per_view[n][0] for n in names], num_iter=self.opts.num_iters, loss_fn=self.opts.loss_fn)
            out['failed'] = bool(failed)
            if not failed:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = np.asarray(res.R, float), np.asarray(res.t, float).reshape(3)
                out.update(T=T, steps=len(costs) - 1, cost0=dict(zip(names, costs[0].detach().cpu().numpy().tolist())),
                           cost1=dict(zip(names, costs[-1].detach().cpu().numpy().tolist())))
            else:
                out['error'] = 'official refine_multiview failed (exception or < 10 valid points); initial pose kept'
        sync()
        out.update(process_s=t1 - t0, optimize_s=time.perf_counter() - t1, gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else np.nan)
        return out


def iou(a, b):
    if a is None or b is None or not b.any():
        return np.nan
    return float((a & b).sum() / max((a | b).sum(), 1))


def save_vis(path, c, res, sils):
    import cv2
    rows = []
    for name, (vc, query, template) in res['vis'].items():
        full = c.images[name][res['rows'][name]].copy()
        for colour, m in ((( 0, 0, 255), sils[name][0]), ((0, 255, 0), sils[name][1])):
            if m is not None:
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(full, cs, -1, colour, 1)
        both = np.zeros(full.shape[:2], bool)
        for m in sils[name]:
            if m is not None:
                both |= m
        ys, xs = np.nonzero(both) if both.any() else (np.array([0, full.shape[0] - 1]), np.array([0, full.shape[1] - 1]))
        cx, cy, r = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2, max(xs.max() - xs.min(), ys.max() - ys.min(), 40)
        crop = full[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r]
        rows.append(np.hstack([cv2.cvtColor(query.rgb, cv2.COLOR_RGB2BGR), cv2.cvtColor(template.rgb, cv2.COLOR_RGB2BGR), cv2.resize(crop, (420, 420))]))
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def empty_arrays(c):
    n = c.n
    nb = c.images['left'][0].size // 3 // 8  # packed silhouette bytes per view
    return dict(rows=c.rows, times=c.times, left_capture_s=c.clk['left'], right_capture_s=c.clk['right'], phase=c.phase.astype('<U12'),
                selected=np.zeros(n, bool), completed=np.zeros(n, bool), failed=np.zeros(n, bool), status=np.full(n, 'not_selected', '<U20'),
                scope=np.full(n, '', '<U28'), forced_async=np.zeros(n, bool), label=np.full(n, '', '<U40'), poses=np.full((n, 4, 4), np.nan),
                poses_world=np.full((n, 4, 4), np.nan), poses_init=np.full((n, 4, 4), np.nan), view_rows=np.full((n, 2), -1),
                view_source_rows=np.full((n, 2), -1), view_capture_s=np.full((n, 2), np.nan), view_used=np.zeros((n, 2), bool),
                async_ms=np.full(n, np.nan), shift_px=np.full(n, np.nan), init_offset_ms=np.full(n, np.nan), gate=np.full(n, '', '<U400'),
                cost_init=np.full((n, 2), np.nan), cost_final=np.full((n, 2), np.nan), score=np.full(n, np.nan), steps=np.full(n, -1),
                dt_mm=np.full(n, np.nan), dr_deg=np.full(n, np.nan), iou_init=np.full((n, 2), np.nan), iou_final=np.full((n, 2), np.nan),
                depth_p50_init=np.full((n, 2), np.nan), depth_p50_final=np.full((n, 2), np.nan), depth_absmed_init=np.full((n, 2), np.nan),
                depth_absmed_final=np.full((n, 2), np.nan), depth_px_init=np.zeros((n, 2), int), depth_px_final=np.zeros((n, 2), int),
                sil_init=np.zeros((n, 2, nb), np.uint8), sil_final=np.zeros((n, 2, nb), np.uint8),
                process_s=np.full(n, np.nan), optimize_s=np.full(n, np.nan), diag_s=np.full(n, np.nan), gpu_peak_mb=np.full(n, np.nan),
                errors=np.full(n, '', '<U200'))


def cmd_refine(a):
    cfg, mesh = config(a.out), a.mesh.resolve()
    d = asset_dir(a.out, mesh)
    minfo = model_info(d, mesh)
    tv, rv, standard, vp, ip = versions(cfg, a)
    pilot = dict(cfg['pilot'])
    names = a.candidates.split(',') if a.candidates else pilot['candidates']
    variants = a.variants.split(',') if a.variants else pilot['variants']
    if set(variants) - set(VARIANTS):
        raise SystemExit(f'unknown variant(s) {set(variants) - set(VARIANTS)}; choose from {VARIANTS}')
    max_px = pilot['max_async_px'] if a.max_async_px is None else a.max_async_px
    tag = a.tag or (a.rows if a.rows in ('seed', 'pilot', 'motion3', 'all') else 'custom')
    tdir = a.out / 'refine' / d.name / (tag + ('' if standard else f'_NONSTANDARD_{vp}x{ip}'))
    tinfo_f = d / f'templates_{tv}.json'
    repre = d / 'object_repre' / DATASET / rv / OBJ / 'repre.pth'
    if not a.plan_only and not (repre.exists() and tinfo_f.exists()):
        raise SystemExit(f'{rel(repre)} missing: run "templates --mesh {a.mesh}" first')
    tinfo = json.loads(tinfo_f.read_text()) if tinfo_f.exists() else {}
    ref, budget, planned = None, a.limit, []
    if not a.plan_only:
        import torch
        gpu_guard(a)
        torch.manual_seed(0)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        ref = Refiner(alignpose(d), cfg, d, rv, device)
        envi = env_info()
        print(f'MODEL LOADED in {ref.load_s:.1f} s on {device}', flush=True)
    for run in a.runs.split(','):
        if not (a.root / run / 'input.json').exists():
            print('SKIP', run, 'not prepared under --root', flush=True)
            continue
        c = clip(a.root, run)
        cands, notes = candidates(c, names, mesh, a.allow_unverified_frame)
        sel = select_rows(c, cands, a.rows, pilot)
        print(f'{run}: rows {sel} candidates {list(cands)} skipped {notes}', flush=True)
        save_json(tdir / run / 'selection.json', dict(rows={str(k): v for k, v in sel.items()}, rules=pilot['rules'], spec=a.rows, skipped_candidates=notes,
                                                      motion_source=c.motion_source, clock_axis=c.clk['axis'], clock_source=c.clk['source'],
                                                      mask_source=c.mask_source, speed_px_s={v: np.round(c.speed[v], 1) for v in VIEWS}))
        for name, cand in cands.items():
            for var in variants:
                key = hashlib.sha1(json.dumps(dict(mesh=minfo['source']['sha256'], repre=tinfo.get('repre_sha256'), opts=cfg['official']['refine_opts'],
                                                   candidate=cand['source'].get('sha1', cand['source']['file']), variant=var, max_px=max_px, code=CODE_VERSION,
                                                   allow_async=a.allow_async, unverified=a.allow_unverified_frame), sort_keys=True, default=plain).encode()).hexdigest()
                f = tdir / run / f'{name}__{var}.npz'
                A = empty_arrays(c)
                if f.exists() and not a.plan_only:
                    side = json.loads(f.with_suffix('.json').read_text())
                    if side.get('config_key') != key:
                        raise SystemExit(f'{rel(f)} was written with another configuration; use another --tag instead of mixing outputs')
                    with np.load(f, allow_pickle=False) as z:
                        A.update({k: z[k].copy() for k in z.files})
                for j, label in sel.items():
                    A['selected'][j], A['label'][j] = True, label
                    if A['completed'][j]:
                        continue
                    if not cand['valid'][j]:
                        A['status'][j] = 'no_candidate'
                        continue
                    p = plan(c, cand, var, j, max_px, a.allow_async)
                    A['view_rows'][j] = [p['diag'][v] for v in VIEWS]
                    A['view_source_rows'][j] = [c.rows[p['diag'][v]] for v in VIEWS]  # recording row IDs of the captures
                    A['view_capture_s'][j] = [c.clk[v][p['diag'][v]] for v in VIEWS]
                    A['view_used'][j] = [v in dict(p['views']) for v in VIEWS]
                    A['async_ms'][j], A['shift_px'][j], A['init_offset_ms'][j], A['gate'][j] = p['async_ms'], p['shift_px'], p['init_offset_ms'], p['gate']
                    A['scope'][j], A['forced_async'][j] = p['scope'], p['forced']
                    T0 = c.cams['left']['W'] @ cand['T_left'][j]  # world_from_object (m)
                    A['poses_init'][j] = cand['T_left'][j]
                    planned.append(dict(run=run, row=j, label=label, phase=c.phase[j], candidate=name, variant=var, views=p['views'], gate=p['gate'], ok=p['ok'],
                                        scope=p['scope']))
                    if not p['ok']:
                        A['status'][j] = 'not_evaluated_async'  # blocked fusion: not evaluated, not a failure
                        continue
                    if a.plan_only:
                        A['status'][j] = 'planned'
                        continue
                    if budget is not None and budget <= 0:
                        A['status'][j] = 'pending'
                        continue
                    views = [ref.view(c, v, r) for v, r in p['views']]
                    try:
                        r = ref.refine(views, to_mm(T0), keep=a.save_vis)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as e:  # noqa: BLE001 - one bad candidate must not end the batch; recorded per row
                        A['completed'][j], A['failed'][j], A['status'][j], A['errors'][j] = True, True, 'exception', f'{type(e).__name__}: {e}'[:200]
                        print(f'  {run} row {j} {name} {var} EXCEPTION {type(e).__name__}: {e}', flush=True)
                        continue
                    t = time.perf_counter()
                    T1 = to_m(r['T'])
                    sils = {}
                    for i, v in enumerate(VIEWS):
                        rv_ = p['diag'][v]
                        cam = ref.view(c, v, rv_).camera
                        r0, r1 = ref.render(cam, to_mm(T0)), ref.render(cam, r['T'])
                        sils[v] = (r0[0] if r0 else None, r1[0] if r1 else None)
                        for k_, s_ in (('sil_init', sils[v][0]), ('sil_final', sils[v][1])):
                            if s_ is not None:
                                A[k_][j, i] = np.packbits(s_.reshape(-1))
                        ref_mask = c.masks[v][rv_] if c.masks[v] is not None else None
                        A['iou_init'][j, i], A['iou_final'][j, i] = iou(sils[v][0], ref_mask), iou(sils[v][1], ref_mask)
                        meas = (c.depth['maps'][v][rv_] * c.depth['scale_m_per_unit']).astype(np.float32) if c.depth['maps'] and c.depth['valid'][v][rv_] else None
                        d0, d1 = depth_stats(r0, ref_mask, meas), depth_stats(r1, ref_mask, meas)
                        A['depth_p50_init'][j, i], A['depth_absmed_init'][j, i], A['depth_px_init'][j, i] = d0[1], d0[3], d0[4]
                        A['depth_p50_final'][j, i], A['depth_absmed_final'][j, i], A['depth_px_final'][j, i] = d1[1], d1[3], d1[4]
                        A['cost_init'][j, i], A['cost_final'][j, i] = r['cost0'].get(v, np.nan), r['cost1'].get(v, np.nan)
                    A['diag_s'][j] = time.perf_counter() - t
                    A['completed'][j], A['failed'][j] = True, r['failed']
                    A['status'][j] = 'failed' if r['failed'] else 'refined'
                    A['poses_world'][j], A['poses'][j] = T1, np.linalg.inv(c.cams['left']['W']) @ T1
                    A['score'][j] = 0.0 if r['failed'] else 1.0 - float(np.mean(list(r['cost1'].values())))  # official score = 1 - mean final cost
                    A['steps'][j], A['errors'][j] = r['steps'], r['error'][:200]
                    A['dt_mm'][j], A['dr_deg'][j] = 1e3 * np.linalg.norm(T1[:3, 3] - T0[:3, 3]), rot_deg(T0, T1)
                    A['process_s'][j], A['optimize_s'][j], A['gpu_peak_mb'][j] = r['process_s'], r['optimize_s'], r['gpu_peak_mb']
                    if budget is not None:
                        budget -= 1
                    if a.save_vis and r['vis']:
                        r['rows'] = dict(p['views'])
                        save_vis(tdir / run / 'vis' / f'{name}__{var}__row{j:03d}.jpg', c, r, sils)
                    print(f"  {run} row {j:3d} {label:18s} {name:36s} {var:4s} {p['scope']:24s} {A['status'][j]:7s} cost {np.round(A['cost_init'][j], 4)} -> "
                          f"{np.round(A['cost_final'][j], 4)} steps {r['steps']:2d} dt {A['dt_mm'][j]:6.1f} mm dR {A['dr_deg'][j]:5.2f} deg IoU "
                          f"{np.round(A['iou_init'][j], 3)} -> {np.round(A['iou_final'][j], 3)} |depth res| mm {np.round(1e3 * A['depth_absmed_init'][j], 1)} -> "
                          f"{np.round(1e3 * A['depth_absmed_final'][j], 1)} {r['process_s'] + r['optimize_s']:.2f} s", flush=True)
                if a.plan_only:
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f.stem + '.tmp.npz')
                np.savez_compressed(tmp, **A)
                tmp.replace(f)
                save_json(f.with_suffix('.json'), dict(
                    script='exposure223_alignpose.py refine', config_key=key, updated=time.strftime('%Y-%m-%d %H:%M:%S'), run=run, candidate=name,
                    variant=var, candidate_view=cand['view'], frame_verified=cand['frame_verified'], frame_note=cand['frame_note'], candidate_source=cand['source'],
                    mesh=minfo['source'], model=rel(d / 'models'), templates=tinfo, refine_opts=ref.opts._asdict(), max_async_px=max_px,
                    allow_async=a.allow_async, model_load_s=ref.load_s, clock_axis=c.clk['axis'], motion_source=c.motion_source, mask_source=c.mask_source,
                    counts={s: int((A['status'] == s).sum()) for s in np.unique(A['status'])},
                    notes=('AlignPose refines each candidate independently (no averaging of rotations, no temporal smoothing). poses/poses_world are the '
                           'refined left/world_from_object in metres; rows the official refiner reports as failed keep the initial pose (upstream '
                           'behaviour); rows that raised an exception stay NaN with the message in errors. cost_* are the official per-view '
                           'mean robust featuremetric costs (initial / last accepted step), score = 1 - mean final cost (official). iou_* compare the '
                           'model silhouette with the SAM2 mask of that capture: a consistency proxy, not accuracy (no ground truth; SAM2 can fail). '
                           'depth_* = measured minus rendered depth (m) over rendered silhouette, eroded SAM2 mask and valid depth (p50 signed, absmed = '
                           'median |residual|); AlignPose never uses depth; depth scale 0.001 m/unit is the recorded assumption and the known depth-vs-RGB '
                           'model offset is not corrected. view_rows / view_source_rows / view_capture_s: clip index, recording row ID and capture time '
                           'per view (left, right); only view_used views enter the refinement. sil_*: packbits of the rendered silhouettes. '
                           'status not_evaluated_async = fusion blocked by the gate (not a failure); failed = official refiner failure flag; exception = '
                           'raised error. ' + GATE_NOTE), scopes=SCOPES, env=envi))
    if a.plan_only:
        save_json(tdir / 'plan.json', dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), spec=a.rows, candidates=names, variants=variants, max_async_px=max_px,
                                           n_refinements=sum(p['ok'] for p in planned), n_not_evaluated_async=sum(not p['ok'] for p in planned), plan=planned))
        print(f"PLAN {rel(tdir / 'plan.json')}: {sum(p['ok'] for p in planned)} refinements, {sum(not p['ok'] for p in planned)} fusions blocked by the gate")
        return
    summary(tdir)


# ----------------------------------------------------------------------------- summary
def stats(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return dict(n=len(x), median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90))) if len(x) else dict(n=0)


def collect(tdir):
    """One record per selected row of every output of a refine tag, plus the poses of refined static rows (for same-frame candidate pairs)."""
    lines, static = [], {}
    for f in sorted(tdir.glob('run*/*__*.npz')):
        name, var = f.stem.split('__')
        with np.load(f, allow_pickle=False) as z:
            A = {k: z[k] for k in z.files}
        for j in np.flatnonzero(A['selected']):
            st = str(A['status'][j])
            row = dict(tag=tdir.name, run=f.parent.name, clip_row=int(j), source_row=int(A['rows'][j]), label=str(A['label'][j]), phase=str(A['phase'][j]),
                       candidate=name, variant=var, scope=str(A['scope'][j]) if 'scope' in A else '', forced_async=bool(A['forced_async'][j]) if 'forced_async' in A else False,
                       status=st, official_failed=bool(A['failed'][j]) if st in ('refined', 'failed') else '', async_ms=round(float(A['async_ms'][j]), 2),
                       shift_px=round(float(A['shift_px'][j]), 2), steps=int(A['steps'][j]), score=round(float(A['score'][j]), 4),
                       dt_mm=round(float(A['dt_mm'][j]), 2), dr_deg=round(float(A['dr_deg'][j]), 3), features_s=round(float(A['process_s'][j]), 3),
                       optimize_s=round(float(A['optimize_s'][j]), 3), diagnostics_s=round(float(A['diag_s'][j]), 3), gpu_peak_mb=round(float(A['gpu_peak_mb'][j]), 0),
                       error=str(A['errors'][j]), gate=str(A['gate'][j]))
            for i, v in enumerate(VIEWS):
                row.update({f'{v}_used': bool(A['view_used'][j, i]), f'{v}_clip_row': int(A['view_rows'][j, i]),
                            f'{v}_source_row': int(A['view_source_rows'][j, i]) if 'view_source_rows' in A else -1,
                            f'{v}_capture_s': round(float(A['view_capture_s'][j, i]), 6) if 'view_capture_s' in A else np.nan,
                            f'cost_init_{v}': round(float(A['cost_init'][j, i]), 5), f'cost_final_{v}': round(float(A['cost_final'][j, i]), 5),
                            f'iou_init_{v}': round(float(A['iou_init'][j, i]), 4), f'iou_final_{v}': round(float(A['iou_final'][j, i]), 4)})
                for k in ('depth_absmed', 'depth_p50'):
                    for when in ('init', 'final'):
                        row[f'{k}_{when}_mm_{v}'] = round(1e3 * float(A[f'{k}_{when}'][j, i]), 2) if f'{k}_{when}' in A else np.nan
            lines.append(row)
            if st == 'refined' and A['phase'][j] in ('pre_release', 'rest'):
                static.setdefault((f.parent.name, int(j), var), []).append((name, A['poses_init'][j], A['poses'][j]))
    return lines, static


def pairs_of(static):
    out = []
    for (run, j, var), items in sorted(static.items()):
        pairs = [(a, b) for i, a in enumerate(items) for b in items[i + 1:]]
        if pairs:
            out.append(dict(run=run, clip_row=j, variant=var, pairs=[dict(
                a=a[0], b=b[0], init_dt_mm=round(1e3 * float(np.linalg.norm(a[1][:3, 3] - b[1][:3, 3])), 2), init_dr_deg=round(rot_deg(a[1], b[1]), 3),
                refined_dt_mm=round(1e3 * float(np.linalg.norm(a[2][:3, 3] - b[2][:3, 3])), 2), refined_dr_deg=round(rot_deg(a[2], b[2]), 3)) for a, b in pairs]))
    return out


def group(L):
    """Status counts of the rows L and, over the refined ones, SAME-ROW paired changes (after minus before on identical captures and views)."""
    R = [ln for ln in L if ln['status'] == 'refined']

    def paired(key, v, tol, higher_better, used=None):
        """v: column suffix per view (or 'used'/'other': the views that entered / did not enter the refinement, pooled over views)."""
        cols = [(ln, s) for ln in R for s in ([v] if used is None else [s_ for s_, x in ((f'_{x}' if key != 'depth_absmed' else f'_mm_{x}', x) for x in VIEWS)
                                                                         if ln[f'{x}_used'] == used])]
        x = [(ln[f'{key}_init{s}'], ln[f'{key}_final{s}']) for ln, s in cols if np.isfinite(ln[f'{key}_init{s}']) and np.isfinite(ln[f'{key}_final{s}'])]
        dlt = [b - a for a, b in x]
        good = sum((d > tol) if higher_better else (d < -tol) for d in dlt)
        bad = sum((d < -tol) if higher_better else (d > tol) for d in dlt)
        return dict(n=len(x), before=stats([a for a, _ in x]), after=stats([b for _, b in x]), change=stats(dlt), better=int(good), worse=int(bad),
                    unchanged=int(len(x) - good - bad), tolerance=tol)
    return dict(rows=len(L), status={s: sum(ln['status'] == s for ln in L) for s in sorted({ln['status'] for ln in L})}, refined=len(R),
                cost={v: paired('cost', f'_{v}', 0.0, False) for v in VIEWS}, iou={v: paired('iou', f'_{v}', 0.01, True) for v in VIEWS},
                depth_absres_mm={v: paired('depth_absmed', f'_mm_{v}', 1.0, False) for v in VIEWS},
                refined_views=dict(iou=paired('iou', None, 0.01, True, used=True), depth_absres_mm=paired('depth_absmed', None, 1.0, False, used=True)),
                other_view=dict(iou=paired('iou', None, 0.01, True, used=False), depth_absres_mm=paired('depth_absmed', None, 1.0, False, used=False)),
                dt_mm=stats([ln['dt_mm'] for ln in R]),
                dr_deg=stats([ln['dr_deg'] for ln in R]), score=stats([ln['score'] for ln in R]), steps=stats([ln['steps'] for ln in R]),
                runtime_s=dict(features=stats([ln['features_s'] for ln in R]), optimization=stats([ln['optimize_s'] for ln in R]),
                               diagnostics=stats([ln['diagnostics_s'] for ln in R])))


def summary(tdir):
    lines, static = collect(tdir)
    if not lines:
        return
    with open(tdir / 'summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    agg = {f'{c_}__{v_}': {sc: group([ln for ln in lines if (ln['candidate'], ln['variant'], ln['scope']) == (c_, v_, sc)])
                           for sc in sorted({ln['scope'] for ln in lines if (ln['candidate'], ln['variant']) == (c_, v_)})}
           for c_, v_ in sorted({(ln['candidate'], ln['variant']) for ln in lines})}
    save_json(tdir / 'summary.json', dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), groups=agg, static_cross_candidate_pairs=pairs_of(static), scopes=SCOPES,
                                          note='Consistency only: no ground truth. cost = official AlignPose featuremetric cost (lower is better within one '
                                               'candidate/view set, not comparable across view sets). IoU against SAM2 masks and measured-vs-rendered depth are '
                                               'proxies; changes are paired on the same rows. ' + GATE_NOTE))
    print(f'SUMMARY {rel(tdir / "summary.csv")} ({len(lines)} rows)', flush=True)


# ----------------------------------------------------------------------------- report (CPU): alignpose_comparison.{json,html,csv} + sentinel
SOURCE_METHODS = {'m3t': 'M3T region+texture, two-view RGB temporal tracker, every row (pose given in the left frame)',
                  'megapose_rgbd_left_stride3': 'MegaPose-1.0 RGB-D, independent per frame from the left view, every 3rd row',
                  'megapose_rgbd_right_stride3': 'MegaPose-1.0 RGB-D, independent per frame from the right view, every 3rd row',
                  'foundationpose_register_left_stride3': 'FoundationPose register (RGB-D, left view, per frame from its SAM2 mask), every 3rd row',
                  'foundationpose_register_right_stride3': 'FoundationPose register (RGB-D, right view, per frame from its SAM2 mask), every 3rd row'}


def write_h264(frames, path, fps=30):
    """Browser-playable H.264/yuv420p MP4 from BGR frames (PNG intermediates in a temporary directory), frame count checked by ffprobe."""
    import cv2, tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='alignpose_video_', dir='/tmp') as tmp:
        n = 0
        for fr in frames:
            cv2.imwrite(f'{tmp}/{n:05d}.png', fr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            n += 1
        part = path.with_name(f'.{path.stem}.part.mp4')
        enc = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-framerate', str(fps), '-i', f'{tmp}/%05d.png', '-c:v', 'libx264',
                              '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(part)], capture_output=True, text=True)
        probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=codec_name,nb_read_frames', '-of',
                                'json', str(part)], capture_output=True, text=True) if not enc.returncode else None
        s = (json.loads(probe.stdout or '{}').get('streams') or [{}])[0] if probe else {}
        if enc.returncode or (s.get('codec_name'), s.get('nb_read_frames')) != ('h264', str(n)):
            part.unlink(missing_ok=True)
            raise RuntimeError(f'{path.name}: ffmpeg {enc.returncode} {enc.stderr[-300:]} probe {s}')
        part.replace(path)
    return n


def async_video(tdir, root, run, path):
    """Every clip row around the diagnostic rows at recorded pacing (left capture clock, 30 fps hold): one tile row per candidate, one tile
    per view at the capture that refinement used; red initial / green refined outline; rows without AlignPose output say so."""
    import cv2
    c = clip(root, run)
    outs = {}
    for f in sorted((tdir / run).glob('*__both.npz')):
        with np.load(f, allow_pickle=False) as z:
            outs[f.stem.split('__')[0]] = {k: z[k] for k in z.files}
    sel = sorted(set().union(*[set(np.flatnonzero(A['selected']).tolist()) for A in outs.values()])) if outs else []
    if not sel:
        return 0
    lo, hi = max(sel[0] - 3, 0), min(sel[-1] + 3, c.n - 1)
    H, Wd = c.images['left'].shape[1:3]

    def frames():
        for j in range(lo, hi + 1):
            rows_ = []
            for name, A in outs.items():
                done = A['status'][j] == 'refined'
                tiles = []
                for i, v in enumerate(VIEWS):
                    r_ = int(A['view_rows'][j, i]) if done else j
                    t = c.images[v][r_].copy()
                    if done:
                        for col, key in (((0, 0, 255), 'sil_init'), ((0, 255, 0), 'sil_final')):
                            m = np.unpackbits(A[key][j, i])[:H * Wd].reshape(H, Wd).astype(np.uint8)
                            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                            cv2.drawContours(t, cs, -1, col, 1)
                    ys, xs = np.nonzero(c.masks[v][r_]) if c.masks[v] is not None and c.masks[v][r_].any() else ([H // 2], [Wd // 2])
                    x0, y0 = int(np.clip(np.mean(xs) - 120, 0, Wd - 240)), int(np.clip(np.mean(ys) - 90, 0, H - 180))  # fixed 240x180 window on the SAM2 mask
                    t = cv2.resize(t[y0:y0 + 180, x0:x0 + 240], (480, 360), interpolation=cv2.INTER_NEAREST)
                    txt = [(f'{run} {name} | {v}', (255, 255, 255)), ('ASYNC DIAGNOSTIC: captures not simultaneous', (80, 80, 255)),
                           (f'clip {j} rec row {int(c.rows[r_])} {v} capture {c.clk[v][r_]:.3f} s', (255, 255, 255)),
                           ((f'{A["scope"][j]} {A["async_ms"][j]:.1f} ms, shift {A["shift_px"][j]:.1f} px; red init / green AlignPose' if done
                             else f'AlignPose not estimated on this row ({A["status"][j]})'), (255, 255, 255))]
                    for k, (s_, col) in enumerate(txt):
                        cv2.putText(t, s_, (6, 16 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
                    tiles.append(t)
                rows_.append(np.hstack(tiles))
            fr = np.vstack(rows_)
            for _ in range(max(1, int(round((c.clk['left'][j + 1] - c.clk['left'][j]) * 30))) if j < c.n - 1 else 1):
                yield fr
    return write_h264(frames(), path)


def cmd_report(a):
    import html
    cfg, mesh = config(a.out), a.mesh.resolve()
    d = asset_dir(a.out, mesh)
    minfo = model_info(d, mesh)
    tv, rv, standard, vp, ip = versions(cfg, a)
    tinfo = json.loads((d / f'templates_{tv}.json').read_text())
    base = a.out / 'refine' / d.name
    lines, completeness, pairs, loads, examples = [], {}, {}, {}, {}
    for tag, req in REQUIRED.items():
        tdir = base / tag
        L, S = collect(tdir) if tdir.exists() else ([], {})
        lines += L
        pairs[tag] = pairs_of(S)
        probs = []
        for run in req['runs']:
            sf = tdir / run / 'selection.json'
            if not sf.exists():
                probs.append(f'{run}: not run')
                continue
            sel = json.loads(sf.read_text())
            if sel.get('spec') != req['rows']:
                probs.append(f'{run}: rows spec {sel.get("spec")} is not {req["rows"]}')
            for cand in req['candidates']:
                if cand in sel.get('skipped_candidates', {}):
                    probs.append(f'{run} {cand}: {sel["skipped_candidates"][cand]}')
                    continue
                for var in req['variants']:
                    f = tdir / run / f'{cand}__{var}.npz'
                    if not f.exists():
                        probs.append(f'{run} {cand} {var}: no output')
                        continue
                    side = json.loads(f.with_suffix('.json').read_text())
                    loads.setdefault(tag, {})[run] = side.get('model_load_s')
                    if tag == 'async_diagnostic' and not side.get('allow_async'):
                        probs.append(f'{run} {cand} {var}: not run with --allow-async')
                    st = [ln['status'] for ln in L if (ln['run'], ln['candidate'], ln['variant']) == (run, cand, var)]
                    if not st or any(s_ in ('pending', 'planned') for s_ in st):
                        probs.append(f'{run} {cand} {var}: selected rows not all attempted ({st})')
        completeness[tag] = dict(complete=not probs, problems=probs, **req)
        examples[tag] = [rel(p) for p in sorted(tdir.glob('run*/vis/*.jpg'))] if tdir.exists() else []
    complete = all(v['complete'] for v in completeness.values())
    videos = {}
    for run in REQUIRED['async_diagnostic']['runs']:
        p = a.out / 'videos' / f'async_diagnostic_{run}.mp4'
        try:
            n = async_video(base / 'async_diagnostic', a.root, run, p) if (base / 'async_diagnostic' / run).exists() else 0
            videos[run] = dict(path=rel(p), frames=n) if n else dict(error='no diagnostic output')
        except Exception as e:  # noqa: BLE001 - a missing video must not hide the numerical results
            videos[run] = dict(error=f'{type(e).__name__}: {e}'[:300])
    settings = {}
    for run in RUNS.split(','):
        if (a.root / run / 'input.json').exists():
            m = json.loads((a.root / run / 'input.json').read_text())
            settings[run] = {k: m.get(k) for k in ('exposure_setting', 'exposure_unit_us', 'exposure_time_ms', 'gain')}

    def by(T, *keys):
        out = {}
        for ln in T:
            out.setdefault('|'.join(str(ln[k]) for k in keys), []).append(ln)
        return dict(sorted(out.items()))

    results = {}
    for tag in REQUIRED:
        T = [ln for ln in lines if ln['tag'] == tag]
        att = [ln for ln in T if ln['status'] in ('refined', 'failed', 'exception')]
        results[tag] = dict(
            counts=dict(selected_row_candidate_variant=len(T), frames=len({(ln['run'], ln['clip_row']) for ln in T}), refinements_attempted=len(att),
                        refined=sum(ln['status'] == 'refined' for ln in T), official_failed=sum(ln['status'] == 'failed' for ln in T),
                        exceptions=sum(ln['status'] == 'exception' for ln in T), not_evaluated_async=sum(ln['status'] == 'not_evaluated_async' for ln in T),
                        no_candidate=sum(ln['status'] == 'no_candidate' for ln in T)),
            by_scope={k: group(v) for k, v in by(T, 'scope').items()}, by_run_scope={k: group(v) for k, v in by(T, 'run', 'scope').items()},
            by_candidate_scope={k: group(v) for k, v in by(T, 'candidate', 'scope').items()},
            fail_reasons={k: len(v) for k, v in by([ln for ln in T if ln['status'] in ('failed', 'exception')], 'status', 'error').items()},
            not_evaluated_by_phase={k: len(v) for k, v in by([ln for ln in T if ln['status'] == 'not_evaluated_async'], 'phase').items()},
            init_model_load_s=stats(list((loads.get(tag) or {}).values())))
    csv_f, json_f, html_f = a.out / 'alignpose_comparison.csv', a.out / 'alignpose_comparison.json', a.out / 'alignpose_comparison.html'
    if lines:
        with open(csv_f, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(lines[0]))
            w.writeheader()
            w.writerows(lines)
    deviations = ['Environment: Python 3.12, torch 2.7.1+cu126, numpy 1.26.4, scikit-learn 1.9.1, PyOpenGL 3.1.10, pyglet 2.0.15 (official conda: '
                  'py3.9, torch 2.8, PyOpenGL 3.1.0); no xformers (DINOv2 standard attention fallback, same weights); faiss/cuML not on the path',
                  'BOP csv / scene-dataset I/O and 3-D NMS not used: views are built from the prepared clips with the official image normalisation, and '
                  'every candidate is refined separately (no candidate selection, no rotation averaging)',
                  'mono rows are the official refiner with ONE view: single-view featuremetric refinement, not the multi-view method',
                  'official OUTPUT_DIR redirected to results/.../alignpose/assets/<mesh tag>; no other change to official code',
                  'templates: official default (57 viewpoints x 14 in-plane = 798, DINOv2 vitl14-reg layer 18, PCA 256) - no deviation' if standard
                  else f'NON-STANDARD templates {vp} x {ip}']
    limitations = ['No pose ground truth: AlignPose costs and scores are not calibrated accuracy; costs are only comparable within one candidate and view set',
                   'IoU against SAM2 masks and measured-vs-rendered depth are consistency proxies; SAM2 can fail; MegaPose/FoundationPose candidates came '
                   'from the same SAM2 masks of their source view', 'Depth scale 0.001 m/unit is the recorded assumption; the known residual measured-depth '
                   'vs RGB-model offset is not corrected', GATE_NOTE, 'forced_async rows (async_diagnostic) fuse non-simultaneous captures: diagnostic of '
                   'fast-motion behaviour only, NOT synchronous evidence and NOT camera-ranking evidence', 'mono rows during motion: the other view (shown '
                   'for cross-view consistency) is a different capture time', 'Different throws per setting confound exposure/gain effects; the core '
                   'pilot uses 4 rows per clip (seed/static, fast flight, landing, settled)', 'Asset scale 0.01 is the OBJ centimetre->metre conversion '
                   'with static overlay QA, not an independent measurement', 'External left/right cameras only; wrist not benchmarked']
    rep = dict(title='AlignPose (official multi-view featuremetric refiner) before/after on the collection223 camera-setting clips', created=time.strftime('%Y-%m-%d %H:%M:%S'),
               status='complete' if complete else 'incomplete', completeness=completeness,
               method=dict(alignpose=alignpose_info(), refine_opts=cfg['official']['refine_opts']['values'], templates=dict(
                   version=tv, standard=standard, count=tinfo['templates'], repre_sha256=tinfo['repre_sha256'], pca_explained_variance=tinfo['pca_explained_variance_ratio_sum']),
                   deviations=deviations), asset=minfo['source'], model_extents_mm=minfo['model_extents_mm'], scopes=SCOPES,
               gate=dict(max_async_px=cfg['pilot']['max_async_px'], note=GATE_NOTE), source_methods=SOURCE_METHODS, camera_settings=settings,
               results=results, same_frame_static_candidate_pairs=pairs, examples={k: v[:200] for k, v in examples.items()}, videos=videos,
               runtime_definition='init = model load per invocation (repre + DINOv2 + renderers); features = official ViewProcessor (crop, DINOv2 query, '
                                  'online template render + DINOv2 + PCA) for all used views; optimization = official refine_multiview_wrapper (PixLoc LM)',
               limitations=limitations, files=dict(csv=rel(csv_f), html=rel(html_f), per_row=f'{rel(base)}/<tag>/<run>/<candidate>__<variant>.npz|.json'))
    save_json(json_f, rep)

    def f_(x, nd=3):
        return '' if not isinstance(x, (int, float)) or not np.isfinite(x) else f'{x:.{nd}f}'

    def m_(s):
        return s.get('median', np.nan) if isinstance(s, dict) else np.nan

    def trow(name, g, extra=()):
        def pv(part, k, nd):
            s = g[part][k]
            return '' if not s['n'] else f"{f_(m_(s['before']), nd)}&rarr;{f_(m_(s['after']), nd)} (+{s['better']}/&minus;{s['worse']}, n={s['n']})"
        return [html.escape(name), *extra, g['rows'], g['refined'], g['status'].get('failed', 0), g['status'].get('exception', 0),
                g['status'].get('not_evaluated_async', 0), ' / '.join(f_(m_(g['cost'][v]['change']), 4) for v in VIEWS), pv('refined_views', 'iou', 3),
                pv('other_view', 'iou', 3), pv('refined_views', 'depth_absres_mm', 1), pv('other_view', 'depth_absres_mm', 1),
                f_(m_(g['dt_mm']), 1), f_(m_(g['dr_deg']), 2), f_(m_(g['runtime_s']['features']), 2), f_(m_(g['runtime_s']['optimization']), 2)]

    head = ['group', 'rows', 'refined', 'official failed', 'exception', 'not evaluated (gate)', 'cost change L / R', 'IoU vs SAM2, refined view(s) '
            'before&rarr;after (better/worse &plusmn;0.01)', 'IoU, other view (mono only)', '|depth residual| mm, refined view(s) (better/worse &plusmn;1 mm)',
            '|depth residual| mm, other view (mono only)', 'pose change mm', 'pose change deg', 'features s', 'optimization s']

    def table(hd, rows):
        return ('<table><tr>' + ''.join(f'<th>{x}</th>' for x in hd) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c_}</td>' for c_ in r) + '</tr>' for r in rows)
                + '</table>')

    parts = [f'<h1>{html.escape(rep["title"])}</h1><p><b>Status: {rep["status"]}</b> &middot; {rep["created"]} &middot; asset {html.escape(str(minfo["source"]["asset_id"]))} '
             f'&middot; AlignPose {rep["method"]["alignpose"]["commit"][:10]} &middot; templates {tinfo["templates"]} (standard={standard})</p>',
             '<p>' + '<br>'.join(html.escape(x) for x in limitations) + '</p>', '<h2>Scopes</h2>' + table(['scope', 'meaning'], [[k, html.escape(v)] for k, v in SCOPES.items()]),
             '<h2>Completeness</h2>' + table(['tag', 'complete', 'problems'], [[t, v['complete'], html.escape('; '.join(v['problems']) or '-')] for t, v in completeness.items()])]
    for tag, R in results.items():
        parts.append(f'<h2>{tag}: counts</h2>' + table(list(R['counts']), [list(R['counts'].values())]))
        parts.append(f'<h3>{tag}: by scope (same-row before/after)</h3>' + table(head, [trow(k, g) for k, g in R['by_scope'].items()]))
        parts.append(f'<h3>{tag}: by camera setting and scope</h3>' + table(['run|scope', 'exposure', 'gain'] + head[1:], [
            trow(k, g, (html.escape(str(settings.get(k.split('|')[0], {}).get('exposure_time_ms') or settings.get(k.split('|')[0], {}).get('exposure_setting'))),
                        settings.get(k.split('|')[0], {}).get('gain'))) for k, g in R['by_run_scope'].items()]))
        parts.append(f'<h3>{tag}: by source method and scope</h3>' + table(head, [trow(k, g) for k, g in R['by_candidate_scope'].items()]))
        parts.append(f'<h3>{tag}: failure reasons / blocked fusion by phase</h3><pre>' + html.escape(json.dumps(dict(fail_reasons=R['fail_reasons'],
                                                                                                               not_evaluated_by_phase=R['not_evaluated_by_phase']), indent=1)) + '</pre>')
        imgs = examples[tag]
        pick = [p for p in imgs if '__both__' in p][:6] + [p for p in imgs if '__own__' in p][:6]
        parts.append(f'<h3>{tag}: before/after examples (query crop | render at initial pose | red initial / green refined)</h3>'
                     + ''.join(f'<p>{html.escape(p)}<br><img src="{html.escape(os.path.relpath(P / p, a.out))}" width="900"></p>' for p in pick))
    parts.append('<h2>Asynchronous diagnostic videos (NOT synchronous evidence)</h2>' + ''.join(
        f'<p>{r}: ' + (f'<br><video src="{html.escape(os.path.relpath(P / v["path"], a.out))}" controls width="960"></video>' if 'path' in v else html.escape(v['error']))
        + '</p>' for r, v in videos.items()))
    parts.append('<h2>Method and deviations</h2><pre>' + html.escape(json.dumps(rep['method'], indent=1, default=plain)) + '</pre>')
    html_f.write_text('<!doctype html><meta charset="utf-8"><title>AlignPose comparison</title><style>body{font-family:sans-serif;font-size:13px;margin:16px}'
                      'table{border-collapse:collapse;margin:6px 0}td,th{border:1px solid #bbb;padding:3px 6px;vertical-align:top}th{background:#eee}</style>'
                      + ''.join(parts))
    st = dict(created=rep['created'], status=rep['status'], completeness=completeness, comparison=rel(json_f), html=rel(html_f), csv=rel(csv_f),
              counts={t: r['counts'] for t, r in results.items()}, videos=videos)
    save_json(a.out / 'required_comparison_status.json', st)
    if complete:
        save_json(a.out / 'required_comparison_done.json', st)
    print('REPORT', rel(json_f), rep['status'], json.dumps({t: r['counts'] for t, r in results.items()}), flush=True)


# ----------------------------------------------------------------------------- check (CPU)
def cmd_check(a):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only
    import torch
    t0 = time.perf_counter()
    ap = alignpose(a.out / 'check_no_outputs')
    from pixloc.pixlib.geometry import Camera, Pose
    import_s = time.perf_counter() - t0
    rep = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), root=rel(a.root), import_s=import_s, env=env_info(), alignpose=alignpose_info(), runs={})
    if WEIGHTS.exists():
        rep['env']['dinov2_weights']['sha256'] = sha(WEIGHTS)
    worst = dict(foundpose_px=0.0, pixloc_px=0.0, crop_warp_px=0.0, crop_centre_mm=0.0, round_trip=0.0)
    for run in a.runs.split(','):
        if not (a.root / run / 'input.json').exists():
            rep['runs'][run] = 'not prepared under --root'
            continue
        c = clip(a.root, run)
        T_left = np.array(c.meta['seed_pose'], float)
        T_w = c.cams['left']['W'] @ T_left
        X_obj = np.random.default_rng(0).uniform(-0.05, 0.05, (400, 3))  # metres, object frame
        X_w = X_obj @ T_w[:3, :3].T + T_w[:3, 3]
        r = dict(clock_axis=c.clk['axis'], motion_source=c.motion_source, phases={p: int((c.phase == p).sum()) for p in np.unique(c.phase)},
                 mask_source=c.mask_source, seed_index=int(c.meta.get('seed_index', 0)), asset=(c.meta.get('asset') or {}).get('id'), views={})
        worst['round_trip'] = max(worst['round_trip'], float(np.abs(to_m(to_mm(T_w)) - T_w).max()))
        for v in VIEWS:
            K, W = c.cams[v]['K'], c.cams[v]['W']
            ours = project(K, np.linalg.inv(W), X_w)  # metres, our convention
            cam = ap.structs.PinholePlaneCameraModel(width=640, height=480, f=(K[0, 0], K[1, 1]), c=(K[0, 2], K[1, 2]), T_world_from_eye=to_mm(W))
            fp = cam.world_to_window(X_w * 1e3)  # FoundPose camera, millimetres
            px = Camera(torch.tensor([[640, 480, K[0, 0], K[1, 1], K[0, 2], K[1, 2]]], dtype=torch.float32))  # as refine_multiview builds it
            Tcw = Pose.from_4x4mat(torch.tensor(np.linalg.inv(cam.T_world_from_eye), dtype=torch.float32)[None])
            Tow = Pose.from_4x4mat(torch.tensor(to_mm(T_w), dtype=torch.float32)[None])
            p2d, _ = px.world2image(Tcw * (Tow * torch.tensor(X_obj * 1e3, dtype=torch.float32)[None]))
            box = ap.misc.get_object_bbox_in_camera(vertices=X_obj * 1e3, pose_cm=np.linalg.inv(cam.T_world_from_eye) @ to_mm(T_w), camera=cam)
            vc = ap.misc.construct_crop_camera(box=ap.misc.calc_crop_box(box=box, make_square=True), camera_model_c2w=cam, viewport_size=(420, 420),
                                               viewport_rel_pad=0.2)
            back = cam.eye_to_window(cam.world_to_eye(vc.eye_to_world(vc.window_to_eye(vc.world_to_window(X_w * 1e3)))))  # what warp_image samples
            e = dict(foundpose_px=float(np.abs(fp - ours).max()), pixloc_px=float(np.abs(p2d[0].numpy() - ours).max()),
                     crop_warp_px=float(np.abs(back - fp).max()), crop_centre_mm=float(np.abs(vc.T_world_from_eye[:3, 3] - cam.T_world_from_eye[:3, 3]).max()))
            for k in e:
                worst[k] = max(worst[k], e[k])
            inside = (ours[:, 0] >= 0) & (ours[:, 0] < 640) & (ours[:, 1] >= 0) & (ours[:, 1] < 480)
            r['views'][v] = dict(e, seed_points_in_image=float(inside.mean()), crop_focal_px=list(vc.f), rotation_orthonormal_err=float(np.abs(W[:3, :3].T @ W[:3, :3] - np.eye(3)).max()))
        same = [int(np.argmin(np.abs(c.clk['right'] - t))) == j for j, t in enumerate(c.clk['left'])]
        off = (c.clk['right'] - c.clk['left']) * 1e3
        gate = {}
        for ph in np.unique(c.phase):
            js = np.flatnonzero(c.phase == ph)
            sh = np.array([np.nanmax([c.speed['left'][j], c.speed['right'][j]]) * abs(off[j]) / 1e3 if np.isfinite([c.speed['left'][j], c.speed['right'][j]]).any()
                           else np.nan for j in js])  # same-row pair (refine uses the nearest capture pair)
            gate[ph] = dict(rows=len(js), fused_ok=int(np.sum(sh <= 1.0)), unknown=int(np.sum(~np.isfinite(sh))),
                            shift_px=stats(sh), speed_px_s_left=stats(c.speed['left'][js]), right_minus_left_ms=stats(off[js]))
        r.update(right_minus_left_ms=dict(min=float(off.min()), median=float(np.median(off)), max=float(off.max())),
                 nearest_right_capture_is_same_row=int(sum(same)), rows=c.n, repeated_right_captures=int(np.sum(np.diff(c.clk['right']) <= 1e-6)),
                 fusion_gate_at_1px=gate)
        rep['runs'][run] = r
    rep['worst'] = worst
    rep['passed'] = bool(worst['foundpose_px'] < 1e-6 and worst['pixloc_px'] < 1e-2 and worst['crop_warp_px'] < 1e-6 and worst['crop_centre_mm'] < 1e-6
                         and worst['round_trip'] < 1e-12)
    if a.mesh:
        mesh = a.mesh.resolve()
        mtl, tex = referenced(mesh)
        import trimesh
        m = trimesh.load(mesh, process=False)
        d = asset_dir(a.out, mesh)
        f = d / 'models' / 'model_info.json'
        rep['mesh'] = dict(mesh_ids(mesh), extents_m=m.extents.tolist(), bbox_centre_m=m.bounds.mean(0).tolist(), texture=rel(tex),
                           visual=m.visual.kind, model=json.loads(f.read_text())['checks'] if f.exists() else 'run "model" to convert')
    out = a.out / 'checks' / f'check_{a.root.name}.json'
    save_json(out, rep)
    print(json.dumps(dict(passed=rep['passed'], worst=worst, import_s=round(import_s, 1),
                          runs={k: (v if isinstance(v, str) else dict(clock=v['clock_axis'], offset_ms=[round(v['right_minus_left_ms'][q], 1) for q in ('min', 'median', 'max')],
                                                                     same_row_nearest=f"{v['nearest_right_capture_is_same_row']}/{v['rows']}",
                                                                     fused_ok={p: f"{g['fused_ok']}/{g['rows']}" for p, g in v['fusion_gate_at_1px'].items()}))
                                for k, v in rep['runs'].items()}), indent=1, default=plain))
    print('CHECK', rel(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['check', 'model', 'templates', 'refine', 'report'])
    ap.add_argument('--mesh', type=Path, help='metric (metre) textured visual OBJ with its MTL/texture; required for model/templates/refine')
    ap.add_argument('--root', type=Path, help='prepared clip root with runN/input.{json,npz} and candidate NPZs (check/refine)')
    ap.add_argument('--out', type=Path, default=OUT, help=f'AlignPose data/config/results root (default {rel(OUT)})')
    ap.add_argument('--runs', default=RUNS)
    ap.add_argument('--rows', default='pilot', help='seed | pilot | motion3 | all | "0,3,6" | "run11:0,15;run12:3"')
    ap.add_argument('--candidates', help=f'comma list of candidate NPZ stems and/or seed (default config pilot.candidates: {",".join(CANDIDATES)})')
    ap.add_argument('--variants', help=f'comma list of {VARIANTS} (default config pilot.variants)')
    ap.add_argument('--max-async-px', type=float, help='fuse two views only below this image shift over the capture offset (default config, 1.0 px)')
    ap.add_argument('--allow-async', action='store_true', help='diagnostic only: also fuse non-simultaneous captures (flagged in every output)')
    ap.add_argument('--allow-unverified-frame', action='store_true', help='diagnostic only: accept candidates whose frame is not verified as the --mesh frame')
    ap.add_argument('--viewpoints', type=int, help='NON-STANDARD template viewpoints (official 57)')
    ap.add_argument('--inplane', type=int, help='NON-STANDARD in-plane rotations (official 14)')
    ap.add_argument('--tag', help='output folder name under refine/<mesh tag>/ (default: the --rows name)')
    ap.add_argument('--limit', type=int, help='stop after this many refinements (smoke tests); the rest stays pending and resumes later')
    ap.add_argument('--plan-only', action='store_true', help='refine: write the plan (rows, views, fusion gate) without loading models (CPU)')
    ap.add_argument('--save-vis', action='store_true', help='refine: per refinement a JPEG (query crop | render at the initial pose | red initial / green refined outline)')
    ap.add_argument('--allow-shared-gpu', action='store_true')
    a = ap.parse_args()
    if a.command in ('model', 'templates', 'refine', 'report') and not a.mesh:
        ap.error('--mesh (the metric textured asset) is required')
    if a.command in ('check', 'refine', 'report') and not a.root:
        ap.error('--root (prepared clip root) is required')
    a.out = a.out.resolve()
    if a.root:
        a.root = a.root.resolve()
    if a.mesh and not a.mesh.exists():
        ap.error(f'{a.mesh} does not exist')
    dict(check=cmd_check, model=cmd_model, templates=cmd_templates, refine=cmd_refine, report=cmd_report)[a.command](a)


if __name__ == '__main__':
    main()
