"""Optional-import adapters around two official pose backends.

Both expect meshes in metres with the geometric centre at the mesh origin.
The M3T adapter uses RGB and optionally aligned raw depth; MegaPose optionally accepts aligned metric depth.
All poses are 4x4 numpy arrays, rows/cols in metres.

M3TTracker  -- temporal region(+texture) tracker (pym3t, M3T). Needs an
               image-derived initial pose at the first frame; afterwards each
               step refines the previous pose. Multi-camera: one shared body,
               one DummyColorCamera + RegionModality per view. Headless: no
               viewers are created (M3T still opens a hidden GLFW context, so
               run under Xvfb on CPU hosts).
MegaPoseRGB -- independent single-image estimator (RGB default, optional RGB-D model).
               Needs an object bbox per call; no temporal state; CUDA only.

FoundationPoseRGBD -- official model-based FoundationPose: single-view RGB-D registration
               from an object mask, then frame-to-frame refinement. Container
               sia-foundationpose only (image wenbowen123/foundationpose, CUDA).

Imports of pym3t / torch / megapose happen lazily inside the classes so this
module can be imported anywhere. Tracking-step failures propagate as
RuntimeError carrying the failed M3T call; no confidence is invented.

Prerequisite local patches (both under external/, git-ignored):
  pym3t/src/pym3t.cpp exposes Tracker.StartTracking (rebuild the wheel in sia-m3t-benchmark);
  megapose/.../training/training_config.py uses field(default_factory=HardwareConfig) (py3.12 dataclass rule).

Runner (``python scripts/pose_backends.py -h``); results/pose_benchmark/<clip> must already be prepared:
  docker exec -it sia-m3t-benchmark xvfb-run -a python3.10 scripts/pose_backends.py m3t --clip run2_tray_0_90 --limit 5
  docker exec -it sia-m3t-benchmark xvfb-run -a python3.10 scripts/pose_backends.py m3t --clip run2_tray_0_90
  .venv/bin/python scripts/pose_backends.py megapose --clip run11_recovery_350_439 --frame 360
  .venv/bin/python scripts/pose_backends.py megapose --clip run11_recovery_350_439
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def _as_T(T, name):
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {T.shape}")
    return T


def _import_pym3t():
    try:
        import pym3t  # noqa: F401
    except ImportError as e:
        raise ImportError("pym3t not importable; run inside container sia-m3t-benchmark") from e
    # Binding classes live in the compiled submodule; the package re-exports most of them.
    from pym3t import _pym3t_mod as m
    return m


class M3TTracker:
    """Multi-view M3T region(+texture)(+depth) tracker over one rigid body.

    intrinsics_by_view:        {view: 3x3 K}
    world_from_camera_by_view: {view: 4x4 camera2world}
    initial_world_from_object: 4x4 body2world used at initialize()
    cache_dir:                 where RegionModel (and DepthModel) sparse-view binaries are written
    texture:                   also add a TextureModality per view
    image_size:                (width, height) of every view's images
    depth_scale:               optional metres per raw depth unit (M3T DepthCamera::depth_scale). When set, every view also
                               gets a DummyDepthCamera for depth aligned to its colour image (same intrinsics and camera2world
                               as the colour camera) and a DepthModality sharing one DepthModel; initialize()/step() then need
                               depth_by_view. None (default) keeps the RGB tracker unchanged.
    Images are uint8 HxWx3 BGR (OpenCV convention), one per view, same keys; depth images are raw uint16 HxW on the same
    pixel grid (0 = missing; a zero back-projects to the camera centre, far outside the correspondence distances).
    """

    def __init__(self, mesh_path, intrinsics_by_view, world_from_camera_by_view,
                 initial_world_from_object, cache_dir, texture=True, image_size=(640, 480), depth_scale=None):
        m = self._m = _import_pym3t()
        mesh_path = Path(mesh_path)
        if not mesh_path.exists():
            raise FileNotFoundError(mesh_path)
        if set(intrinsics_by_view) != set(world_from_camera_by_view):
            raise ValueError("intrinsics_by_view and world_from_camera_by_view keys differ")
        self.views = sorted(intrinsics_by_view)
        self.init_T = _as_T(initial_world_from_object, "initial_world_from_object")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        w, h = int(image_size[0]), int(image_size[1])
        self.image_size = (w, h)
        self.depth_scale = None if depth_scale is None else float(depth_scale)
        if self.depth_scale is not None and not (np.isfinite(self.depth_scale) and self.depth_scale > 0):
            raise ValueError(f"depth_scale must be positive metres per raw unit, got {depth_scale}")
        name = mesh_path.stem

        # synchronize_cameras=False: DummyColorCamera has no clock, we set images ourselves.
        self.tracker = m.Tracker("tracker", synchronize_cameras=False)
        self.body = m.Body(name=name, geometry_path=mesh_path.as_posix(),
                           geometry_unit_in_meter=1.0, geometry_counterclockwise=True,
                           geometry_enable_culling=True, geometry2body_pose=np.eye(4))
        self.link = m.Link(name + "_link", self.body)
        geometry = m.RendererGeometry("renderer_geometry") if texture else None
        if geometry is not None:
            geometry.AddBody(self.body)
        region_model = m.RegionModel(name + "_region_model", self.body,
                                     (self.cache_dir / f"{name}_region_model.bin").as_posix())
        depth_model = None if self.depth_scale is None else m.DepthModel(
            name + "_depth_model", self.body, (self.cache_dir / f"{name}_depth_model.bin").as_posix())
        self.cameras, self.depth_cameras, self.depth_modalities = {}, {}, {}
        self._keep = []  # renderers/modalities must outlive SetUp (shared_ptr held python-side)
        for v in self.views:
            K = np.asarray(intrinsics_by_view[v], dtype=np.float64)
            if K.shape != (3, 3):
                raise ValueError(f"K[{v}] must be 3x3")
            intrinsics = dict(fu=float(K[0, 0]), fv=float(K[1, 1]), ppu=float(K[0, 2]), ppv=float(K[1, 2]), width=w, height=h)
            cam = m.DummyColorCamera(f"cam_{v}")
            cam.intrinsics = m.Intrinsics(**intrinsics)
            cam.camera2world_pose = _as_T(world_from_camera_by_view[v], f"world_from_camera[{v}]")
            self.cameras[v] = cam
            region = m.RegionModality(f"{name}_region_{v}", self.body, cam, region_model)
            self.link.AddModality(region)
            self._keep.append(region)
            if depth_model is not None:  # depth aligned to colour: the colour grid, intrinsics and pose
                dcam = m.DummyDepthCamera(f"depth_{v}", depth_scale=self.depth_scale)
                dcam.intrinsics = m.Intrinsics(**intrinsics)
                dcam.camera2world_pose = _as_T(world_from_camera_by_view[v], f"world_from_camera[{v}]")
                depth = m.DepthModality(f"{name}_depth_{v}", self.body, dcam, depth_model)
                self.link.AddModality(depth)
                self.depth_cameras[v], self.depth_modalities[v] = dcam, depth
                self._keep.append(depth)
            if texture:
                sil = m.FocusedSilhouetteRenderer(f"silhouette_{v}", geometry, cam)
                sil.AddReferencedBody(self.body)
                tex = m.TextureModality(f"{name}_texture_{v}", self.body, cam, sil)
                self.link.AddModality(tex)
                self._keep += [sil, tex]
        self.optimizer = m.Optimizer(name + "_optimizer", self.link)
        self.tracker.AddOptimizer(self.optimizer)
        self._geometry, self._region_model, self._depth_model = geometry, region_model, depth_model
        self._images = {}
        self._iteration = 0
        self.initialized = False
        # Tracker.SetUp sets up geometry, cameras, body, models (sparse views are generated
        # or loaded from cache_dir), renderers, modalities, link and optimizer. No viewers.
        if not self.tracker.SetUp():
            raise RuntimeError("pym3t Tracker.SetUp() failed (see stderr from M3T)")

    def _push_images(self, images_by_view, depth_by_view=None):
        missing = [v for v in self.views if v not in images_by_view]
        if missing:
            raise ValueError(f"missing images for views {missing}")
        if bool(self.depth_cameras) != (depth_by_view is not None):
            raise ValueError("depth_by_view is required exactly when the tracker was built with depth_scale")
        for v in self.views:
            img = np.ascontiguousarray(images_by_view[v])
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"image[{v}] must be uint8 HxWx3 BGR, got {img.dtype} {img.shape}")
            self._images[v] = img  # cv::Mat wraps this buffer without copy; keep it alive
            self.cameras[v].image = img
            if self.depth_cameras:
                d = np.ascontiguousarray(depth_by_view[v])  # the caster ignores strides, so the buffer must be C-contiguous
                if d.dtype != np.uint16 or d.shape != (self.image_size[1], self.image_size[0]):
                    raise ValueError(f"depth[{v}] must be raw uint16 HxW on the colour grid, got {d.dtype} {d.shape}")
                self._images["depth_" + v] = d
                self.depth_cameras[v].image = d
        if not self.tracker.UpdateCameras(True):
            raise RuntimeError("pym3t Tracker.UpdateCameras() failed")

    def depth_hessian_abs_sum(self):
        """{view: sum |Hessian| of its DepthModality after the last optimisation}; 0 means no depth correspondence contributed."""
        return {v: float(np.abs(np.asarray(mod.hessian)).sum()) for v, mod in self.depth_modalities.items()}

    def initialize(self, images_by_view, depth_by_view=None):
        """Set first-frame images, place the body at the initial pose and start
        modalities (histograms / texture keyframe) from those images. Returns the pose."""
        self.initialized = False
        self._push_images(images_by_view, depth_by_view)
        self.body.body2world_pose = self.init_T
        self._iteration = 0
        # Upstream ExecuteStartingStep only acts on optimizers named via StartTracking
        # (exposed by the local pym3t.cpp patch; pass an explicit set, None does not convert).
        self.tracker.StartTracking({self.optimizer.name})
        if not self.tracker.ExecuteStartingStep(0):
            raise RuntimeError("pym3t Tracker.ExecuteStartingStep(0) failed")
        self.initialized = True
        return np.array(self.body.body2world_pose, dtype=np.float64)

    def step(self, images_by_view, depth_by_view=None):
        """One tracking cycle on new images; returns refined 4x4 body2world."""
        if not getattr(self, "initialized", False):
            raise RuntimeError("M3TTracker.step() before a successful initialize()")
        self._push_images(images_by_view, depth_by_view)
        self._iteration += 1
        if not self.tracker.ExecuteTrackingStep(self._iteration):
            raise RuntimeError(f"pym3t Tracker.ExecuteTrackingStep({self._iteration}) failed")
        return np.array(self.body.body2world_pose, dtype=np.float64)


class MegaPoseRGB:
    """Single-image RGB pose estimation with official megapose-1.0-RGB (coarse + refiner).

    The model and Panda3D batch renderer (offscreen, n_workers subprocesses) are loaded on
    the first estimate() call. Because the renderer spawns workers, any script that uses
    this class must guard its entry point with ``if __name__ == "__main__":``.
    estimate(rgb_uint8 HxWx3 RGB, K 3x3, bbox_xyxy, depth_m=None) -> 4x4 camera_from_object.
    RGB-D models require depth_m in metres on the RGB pixel grid (zero = missing).
    """

    MODEL = "megapose-1.0-RGB"
    N_POINTS = 20000  # surface points resampled into the mesh DB (cropping only)

    def __init__(self, mesh_path, label="object", n_workers=1, batch_size=8, model_name=None):
        self.mesh_path = Path(mesh_path)
        if not self.mesh_path.exists():
            raise FileNotFoundError(self.mesh_path)
        self.label, self.n_workers, self.batch_size = label, int(n_workers), int(batch_size)
        self._estimator = None
        self._params = None
        self.model_name = model_name or self.MODEL
        self.requires_depth = None  # Resolved lazily so M3T-only imports remain lightweight.

    @staticmethod
    def _env():
        root = Path(__file__).resolve().parents[1]
        os.environ.setdefault("MEGAPOSE_DATA_DIR", str(root / "checkpoints" / "megapose"))
        os.environ.setdefault("CONDA_PREFIX", sys.prefix)  # megapose.config reads it at import
        # torch>=2.6 defaults torch.load(weights_only=True); official checkpoints need the legacy path.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    def _load(self):
        self._env()
        try:
            import torch
            from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
            from megapose.utils.load_model import NAMED_MODELS, load_named_model
        except ImportError as e:
            raise ImportError("megapose/torch not importable; use the host .venv") from e
        if not torch.cuda.is_available():
            raise RuntimeError("MegaPoseRGB requires CUDA")
        if self.model_name not in NAMED_MODELS:
            raise ValueError(f"Unknown MegaPose model: {self.model_name}")
        self.requires_depth = bool(NAMED_MODELS[self.model_name]["requires_depth"])
        ds = RigidObjectDataset([RigidObject(label=self.label, mesh_path=self.mesh_path, mesh_units="m")])
        est = load_named_model(self.model_name, ds, n_workers=self.n_workers, bsz_images=self.batch_size)
        est.bsz_objects = 1
        # Official mesh DB resampling: cropping needs >=2000 surface points, a procedural box has
        # 8 vertices. Rendering still uses the exact mesh. Seeded once, global RNG state restored.
        from megapose.lib3d.rigid_mesh_database import MeshDataBase
        state = np.random.get_state(); np.random.seed(0)
        try:
            dsdb = MeshDataBase.from_object_ds(ds).batched(resample_n_points=self.N_POINTS).cuda()
        finally:
            np.random.set_state(state)
        est.coarse_model.mesh_db = dsdb
        est.refiner_model.mesh_db = dsdb
        self._estimator = est.cuda().eval()
        self._params = dict(NAMED_MODELS[self.model_name]["inference_parameters"])

    def estimate(self, rgb_uint8, K, bbox_xyxy, depth_m=None):
        """Camera_from_object pose; RGB-D models require aligned metric depth (zero = missing)."""
        if self._estimator is None:
            self._load()
        import torch
        from megapose.datasets.scene_dataset import ObjectData
        from megapose.inference.types import ObservationTensor
        from megapose.inference.utils import make_detections_from_object_data

        rgb = np.ascontiguousarray(rgb_uint8)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be uint8 HxWx3, got {rgb.dtype} {rgb.shape}")
        bbox = np.asarray(bbox_xyxy, dtype=np.float32).reshape(4)
        if not (bbox[2] > bbox[0] and bbox[3] > bbox[1]):
            raise ValueError(f"degenerate bbox {bbox.tolist()}")
        depth = None
        if self.requires_depth:
            if depth_m is None:
                raise ValueError(f"{self.model_name} requires depth in metres aligned to RGB")
            depth = np.asarray(depth_m, dtype=np.float32)
            if depth.shape != rgb.shape[:2]:
                raise ValueError(f"Depth shape {depth.shape} differs from RGB {rgb.shape[:2]}")
            if not np.isfinite(depth).all() or (depth < 0).any():
                raise ValueError("Depth must be finite, nonnegative metres; zero means missing")
            depth = np.ascontiguousarray(depth)
        obs = ObservationTensor.from_numpy(rgb, depth, np.asarray(K, dtype=np.float32)).cuda()
        det = make_detections_from_object_data([ObjectData(label=self.label, bbox_modal=bbox)]).cuda()
        with torch.no_grad():
            out, _ = self._estimator.run_inference_pipeline(obs, detections=det, **self._params)
        if len(out.poses) != 1:
            raise RuntimeError(f"expected one pose, got {len(out.poses)}")
        return out.poses[0].detach().cpu().numpy().astype(np.float64)


class FoundationPoseRGBD:
    """Model-based FoundationPose (official NVlabs code; refiner 2023-10-28-18-33-37, scorer 2024-01-11-20-02-45).

    estimate(rgb, K, mask, depth_m) -> global single-view registration (rotation hypotheses refined, then ranked).
    track(rgb, K, depth_m)          -> refines the previous pose on the next frame: no mask, no re-detection, no
                                       loss signal, so it can drift or follow the wrong surface silently.
    Both return 4x4 camera_from_object for the mesh as given (metres). rgb is uint8 HxWx3 RGB; depth_m is float
    metres on the RGB pixel grid (zero = missing). One real camera per instance, no multi-view fusion.
    symmetry_tfs (N x 4 x 4, identity included) only removes equivalent rotation hypotheses at registration.
    The mesh is rendered with its own texture/vertex colours; an untextured mesh is rendered uniform grey.
    max_batch caps how many hypotheses the refiner and scorer crop and encode at once (GPU memory only: same
    hypotheses, weights and ranking over all of them; None = the official all-at-once batches).

    Runs inside container sia-foundationpose (see external/FoundationPose, weights linked from
    checkpoints/foundationpose). The container needs LD_LIBRARY_PATH to start with /usr/lib because the image
    ships empty libcuda stubs that otherwise shadow the injected driver libraries.
    """

    requires_depth = True

    def __init__(self, mesh_path, symmetry_tfs=None, est_refine_iter=5, track_refine_iter=2, max_batch=64):
        self.mesh_path = Path(mesh_path)
        if not self.mesh_path.exists():
            raise FileNotFoundError(self.mesh_path)
        self.symmetry_tfs = None if symmetry_tfs is None else np.asarray(symmetry_tfs, dtype=np.float64).reshape(-1, 4, 4)
        self.est_refine_iter, self.track_refine_iter = int(est_refine_iter), int(track_refine_iter)
        if max_batch is not None and int(max_batch) < 1:
            raise ValueError("max_batch must be a positive int or None")
        self.max_batch = None if max_batch is None else int(max_batch)
        self._est = None
        self.last_score = None  # ranking score of the selected hypothesis at the last estimate(); not a calibrated confidence
        self.n_hypotheses = None

    def _load(self):
        repo = Path(__file__).resolve().parents[1] / "external" / "FoundationPose"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            import logging, tempfile
            import torch
            import trimesh
            import nvdiffrast.torch as dr
            import estimater
        except ImportError as e:
            raise ImportError("FoundationPose not importable; run inside container sia-foundationpose") from e
        if not torch.cuda.is_available():
            raise RuntimeError("FoundationPoseRGBD requires CUDA")
        logging.getLogger().setLevel(logging.WARNING)  # the official code logs every step at INFO
        mesh = trimesh.load(self.mesh_path, force="mesh")
        scorer, refiner = estimater.ScorePredictor(), estimater.PoseRefinePredictor()
        scorer.max_batch = refiner.max_batch = self.max_batch
        self._est = estimater.FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals, symmetry_tfs=self.symmetry_tfs, mesh=mesh,
            scorer=scorer, refiner=refiner, glctx=dr.RasterizeCudaContext(),
            debug=0, debug_dir=tempfile.mkdtemp(prefix="foundationpose_"))
        self.n_hypotheses = int(len(self._est.rot_grid))

    @staticmethod
    def _inputs(rgb_uint8, K, depth_m):
        rgb = np.ascontiguousarray(rgb_uint8)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be uint8 HxWx3, got {rgb.dtype} {rgb.shape}")
        if depth_m is None:
            raise ValueError("FoundationPose requires depth in metres aligned to RGB")
        depth = np.ascontiguousarray(depth_m, dtype=np.float32)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"Depth shape {depth.shape} differs from RGB {rgb.shape[:2]}")
        if not np.isfinite(depth).all() or (depth < 0).any():
            raise ValueError("Depth must be finite, nonnegative metres; zero means missing")
        K = np.asarray(K, dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError("K must be 3x3")
        return rgb, K, depth

    def estimate(self, rgb_uint8, K, mask, depth_m):
        """Register from scratch; also (re)starts the track. Raises if the mask has no usable depth."""
        if self._est is None:
            self._load()
        rgb, K, depth = self._inputs(rgb_uint8, K, depth_m)
        mask = np.asarray(mask).astype(bool)
        if mask.shape != depth.shape:
            raise ValueError(f"Mask shape {mask.shape} differs from depth {depth.shape}")
        self._est.pose_last = None
        pose = self._est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=self.est_refine_iter)
        if self._est.pose_last is None:  # official code returns a translation-only guess here; never report it as a pose
            raise RuntimeError("fewer than 4 masked pixels with valid depth after erosion; no registration")
        self.last_score = float(self._est.scores[0])
        return np.asarray(pose, dtype=np.float64).reshape(4, 4)

    def track(self, rgb_uint8, K, depth_m):
        """Refine the previous pose on a new frame. Requires a successful estimate() first."""
        if self._est is None or self._est.pose_last is None:
            raise RuntimeError("FoundationPoseRGBD.track() before a successful estimate()")
        rgb, K, depth = self._inputs(rgb_uint8, K, depth_m)
        pose = self._est.track_one(rgb=rgb, depth=depth, K=K, iteration=self.track_refine_iter)
        return np.asarray(pose, dtype=np.float64).reshape(4, 4)


__all__ = ["M3TTracker", "MegaPoseRGB", "FoundationPoseRGBD"]


# ----------------------------------------------------------------------------- runner
def _inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4); out[:3, :3] = R.T; out[:3, 3] = -R.T @ t
    return out


def _bbox_from_mask(mask):
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _box_iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


def _proper(T):
    """Finite 4x4 with a right-handed orthonormal rotation (structural check, not correctness)."""
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9): return False
    R = T[:3, :3]
    return bool(np.max(abs(R.T @ R - np.eye(3))) < 1e-3 and abs(np.linalg.det(R) - 1) < 1e-3)


def _proj_box(T, K, verts):
    """Projected axis-aligned bbox of the box vertices, or None if any vertex is behind the camera."""
    xyz = verts @ T[:3, :3].T + T[:3, 3]
    if not _proper(T) or np.any(xyz[:, 2] <= 0): return None
    uv = (xyz @ K.T); uv = uv[:, :2] / uv[:, 2:3]
    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]


def _load_candidates(path, tids, tt, mesh_dims=None):
    """frame -> 4x4 from a backend/baseline NPZ: valid, finite, frame inside the clip, capture time matched (1e-6 s).
    Refuses stale_geometry=true files; if the file records dimensions_m / dimensions_in_file_m they must match mesh_dims (1e-6 m).
    Files without those fields (older MegaPose outputs) are accepted unchanged."""
    with np.load(path, allow_pickle=False) as d:
        if "stale_geometry" in d.files and bool(np.asarray(d["stale_geometry"]).ravel()[0]):
            raise SystemExit(f"{path}: stale_geometry=true (fitted with superseded object dimensions); refusing to seed any initialisation from it")
        for key in ("dimensions_m", "dimensions_in_file_m"):
            if key in d.files and mesh_dims is not None:
                rec = np.asarray(d[key], float).ravel()
                if rec.size == 3 and not np.allclose(np.sort(rec), np.sort(np.asarray(mesh_dims, float)), atol=1e-6):
                    raise SystemExit(f"{path}: {key} {rec.tolist()} differs from the clip mesh dimensions {list(mesh_dims)}; refusing to seed from it")
        fi, ti, pi, vi = d["frame_indices"].astype(int), d["times"].astype(float), d["poses_cam"].astype(float), d["valid"].astype(bool)
    lookup = {int(f): k for k, f in enumerate(tids)}
    return {int(fi[j]): pi[j] for j in range(len(fi)) if vi[j] and np.isfinite(pi[j]).all() and int(fi[j]) in lookup
            and abs(ti[j] - tt[lookup[int(fi[j])]]) <= 1e-6}


def clip_events(clip_cfg):
    """Configured release->settling events: clip.events (preferred) or manual_control.events (compatibility). Validated:
    unique names, true integers (no float truncation) with start <= settled_frame < fit_end <= track_end, inside the clip [start, end)."""
    evs = clip_cfg.get("events") or (clip_cfg.get("manual_control") or {}).get("events") or []
    names = [e["name"] for e in evs]
    if len(set(names)) != len(names): raise SystemExit(f"{clip_cfg['name']}: duplicate event names {names}")
    for e in evs:
        bad = [k for k in ("start", "settled_frame", "fit_end", "track_end") if not isinstance(e.get(k), int) or isinstance(e.get(k), bool)]
        if bad: raise SystemExit(f"{clip_cfg['name']} event {e.get('name')}: fields {bad} must be integers, got {[e.get(k) for k in bad]}")
        s, sf, fe, te = (e[k] for k in ("start", "settled_frame", "fit_end", "track_end"))
        if not (s <= sf < fe <= te): raise SystemExit(f"{clip_cfg['name']} event {e['name']}: need start <= settled_frame < fit_end <= track_end, got {s},{sf},{fe},{te}")
        if s < int(clip_cfg["start"]) or te > int(clip_cfg["end"]): raise SystemExit(f"{clip_cfg['name']} event {e['name']}: [{s},{te}) outside clip [{clip_cfg['start']},{clip_cfg['end']})")
    return evs


def event_control(clip_cfg, name, manual=True):
    """Event-scoped control derived from manual_control (when manual and present) or from an empty / reference-only control:
    window = tracking context [start, track_end), segments = fit window [start, fit_end) plus validation context
    [fit_end, track_end) (excluded from the fit), reference_face (clip or manual_control) filtered to the event. Boundaries
    are visual approximations; a missed pose inside the event is missing data, not a new event."""
    ev = next((e for e in clip_events(clip_cfg) if e["name"] == name), None)
    if ev is None: raise SystemExit(f"unknown event {name}; configured: {[e['name'] for e in clip_events(clip_cfg)]}")
    base = dict(clip_cfg.get("manual_control") or {}) if manual else {}
    s, fe, te = int(ev["start"]), int(ev["fit_end"]), int(ev["track_end"])
    rf = clip_cfg.get("reference_face") or (clip_cfg.get("manual_control") or {}).get("reference_face") or []; rf = rf if isinstance(rf, list) else [rf]
    return dict(base, start=s, end=te, event=dict(ev), manual_check=bool(base.get("boxes_top")), boxes_top=base.get("boxes_top") or {}, boxes_side=base.get("boxes_side") or {},
                segments=[dict(name=f"{name}_fit", start=s, end=fe), dict(name=f"{name}_validation_context", start=fe, end=te)],
                reference_face=[r for r in rf if s <= int(r["top_frame"]) < te])


def main():
    """Run one backend over an already-prepared results/pose_benchmark/<clip>/ and write
    backends/<name>.npz in the benchmark convention (frame_indices, times, poses_cam, valid, runtime_s).
    Frames without a result are written with valid=False and NaN pose, never interpolated.

    --manual-boxes (needs clip manual_control in the config: start, end, boxes_top, thresholds) restricts the
    run to that window and uses the hand-checked top boxes as 2D references only (never 6-D truth):
      megapose --manual-boxes                      -> megapose_manual.npz   (exact checked box per frame, no SAM)
      m3t --manual-boxes --init-from NPZ           -> m3t_manual_init.npz   (one gated init, then free tracking)
      m3t --manual-boxes --recover-from NPZ        -> m3t_manual_recovery.npz (box-gated re-init from the same frame)
    A null/missing box means "unverified": no measurement, no recovery, raw prediction kept as diagnostic."""
    import argparse, json, time, traceback
    import cv2, yaml
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backend", choices=["m3t", "megapose"])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--config", default="configs/pose_benchmark.yaml")
    ap.add_argument("--limit", type=int, help="preflight: only the first N selected frames (output gets _SMOKE suffix)")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--frame", type=int, help="megapose: single top frame id (output gets _SMOKE suffix)")
    ap.add_argument("--views", default="top", choices=["top", "top+side"],
                    help="m3t cameras; top+side is NOT exposure-synchronised (side offset up to ~41 ms), top is the default")
    ap.add_argument("--texture", action="store_true", help="m3t: add TextureModality per view")
    ap.add_argument("--init-from", help="m3t: backend NPZ (e.g. megapose_rgb_SMOKE.npz) whose first valid pose on a clip frame "
                    "initialises the tracker instead of init_pose.json (which is not rewritten)")
    ap.add_argument("--manual-boxes", action="store_true", help="use clip manual_control 2D boxes (see module docstring)")
    ap.add_argument("--recover-from", help="m3t --manual-boxes: per-frame RGB candidate NPZ (megapose_manual.npz) for box-gated re-initialisation")
    ap.add_argument("--event", help="m3t --init-from: one release->settling event (clip.events or manual_control.events name); fresh tracker, "
                    "tracking restricted to [start, track_end), earliest proper candidate from that event only (box-gated only with --manual-boxes); excludes --recover-from")
    ap.add_argument("--init-frame", type=int, help="m3t --init-from: use the candidate at this top frame instead of the earliest usable one (must itself be usable)")
    ap.add_argument("--backward", action="store_true", help="m3t --event: after the forward pass, a second fresh tracker initialised at the same frame tracks backwards to the event start "
                    "(rows before the init frame get status 'tracked backward'; time order reversed, so these are not causal/online estimates)")
    a = ap.parse_args()
    if a.backward and not a.event: ap.error("--backward needs --event")
    if a.recover_from and not a.manual_boxes: ap.error("--recover-from requires --manual-boxes")
    if a.event and (a.recover_from or not (a.init_from and a.backend == "m3t")): ap.error("--event needs m3t --init-from and excludes --recover-from")
    manual = bool(a.manual_boxes)  # True: hand-checked top boxes gate the init and are measured; False: no box check is invented
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / a.config).read_text())
    clip_cfg = next(c for c in cfg["clips"] if c["name"] == a.clip)
    out = root / cfg["output_root"] / a.clip
    ts = np.load(out / "timestamps.npz"); tids, tt = ts["top_frame_ids"].astype(int), ts["top_times_s"].astype(float)
    sids, nearest = ts["side_frame_ids"].astype(int), ts["side_nearest_index"].astype(int)
    cams = json.loads((out / "cameras.json").read_text())
    K_top, K_side, side_from_top = (np.array(cams[k], float) for k in ("K_top", "K_side", "side_from_top"))
    mesh = next((out / "mesh").glob("*.obj"))
    init = json.loads((out / "init_pose.json").read_text())
    lookup = {int(f): k for k, f in enumerate(tids)}
    meta = json.loads(mesh.with_suffix(".json").read_text()); dims = meta["dimensions_m"]
    if meta.get("shape") == "annulus":  # outer/inner edge loops; projected box = outer silhouette bounds
        an = meta["annulus"]; ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        verts = np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full(36, z)], 1) for r in (an["outer_radius"], an["inner_radius"]) for z in (an["height"] / 2, -an["height"] / 2)])
    elif meta.get("shape") == "mesh": verts = np.array(meta["outline_points"], float)  # outline rings of the asset mesh (footprint + rim); projected box = their bounds
    else: verts = np.array([[x, y, z] for x in (-dims[0] / 2, dims[0] / 2) for y in (-dims[1] / 2, dims[1] / 2) for z in (-dims[2] / 2, dims[2] / 2)])
    mc = clip_cfg.get("manual_control") if a.manual_boxes else None
    if a.manual_boxes and not mc: raise SystemExit(f"{a.clip}: --manual-boxes but no manual_control in the config")
    if a.event: mc = event_control(clip_cfg, a.event, manual)  # window/segments/reference_face scoped to the event; annotations untouched
    mbox = {int(k): (None if v is None else [float(x) for x in v]) for k, v in (mc or {}).get("boxes_top", {}).items()} if manual else {}
    min_track, min_recov = (float(mc.get("min_track_box_iou", .5)), float(mc.get("min_recovery_box_iou", .65))) if manual else (None, None)
    sel = np.arange(len(tids))[::a.stride]
    if mc: sel = sel[(tids[sel] >= int(mc["start"])) & (tids[sel] < int(mc["end"]))]
    if a.init_from:  # in-memory override from an image-derived backend result; init_pose.json untouched
        init_hi = int(mc["event"]["fit_end"]) if a.event else None  # event init must come from the physical fit window, never from a resting/context frame
        cands = {f: T for f, T in _load_candidates(root / a.init_from, tids, tt, dims).items() if _proper(T) and (not mc or f in set(tids[sel])) and (init_hi is None or f < init_hi)}
        if manual:  # earliest window candidate whose projected top box agrees with the checked box
            ok_f = [f for f in sorted(cands) if mbox.get(f) and _proj_box(cands[f], K_top, verts) and _box_iou(_proj_box(cands[f], K_top, verts), mbox[f]) >= min_recov]
        else: ok_f = sorted(cands)  # no manual boxes: earliest proper candidate, no invented box check
        if not ok_f: raise SystemExit(f"--init-from {a.init_from}: no usable initialisation" + (f" in the physical fit window [{mc['start']},{init_hi})" if a.event else f" inside [{mc['start']},{mc['end']})" if mc else "")
                                      + (" passing the box gate" if manual else "") + "; a resting/context candidate is not allowed to fabricate motion coverage")
        if a.init_frame is not None and a.init_frame not in ok_f: raise SystemExit(f"--init-frame {a.init_frame}: not a usable candidate (usable: {ok_f})")
        f0 = ok_f[0] if a.init_frame is None else a.init_frame
        init = dict(available=True, top_frame=f0, clip_index=lookup[f0], time_s=float(tt[lookup[f0]]), top_from_object=cands[f0].tolist(),
                    source=dict(name="init-from", path=a.init_from, frame_id=f0, explicit_init_frame=a.init_frame, box_gate_iou=min_recov if manual else None, manual_check=manual, note="image-derived backend output, not ground truth"))
        print(f"  init from {a.init_from} frame {f0}")
    if a.frame is not None: sel = np.flatnonzero(tids == a.frame)
    if a.limit: sel = sel[:a.limit]
    smoke = a.limit is not None or a.frame is not None
    name = ("megapose_manual" if manual and a.backend == "megapose" else "m3t_manual_recovery" if a.recover_from else "m3t_manual_init" if manual
            else "m3t_" + a.views.replace("+", "_") if a.backend == "m3t" else "megapose_rgb")
    if manual and a.backend == "m3t" and a.views == "top+side": name += "_top_side"  # keep the default top-only names stable
    if a.event: name = f"m3t_event_{a.event}_{Path(a.init_from).stem}_{a.views.replace('+', '_')}"  # never overwrites whole-sequence controls
    name += "_SMOKE" if smoke else ""
    read = lambda cam, f: cv2.imread(str(out / f"frames/{cam}/{int(f):05d}.png"), cv2.IMREAD_COLOR)
    n = len(sel); poses = np.full((n, 4, 4), np.nan); valid = np.zeros(n, bool); per_frame = np.full(n, np.nan); log = []
    returned = np.zeros(n, bool); box_iou = np.full(n, np.nan); status = np.array(["not run"] * n, dtype=object); events = []; skipped = []
    settings = dict(backend=a.backend, clip=a.clip, stride=a.stride, limit=a.limit, frame=a.frame, mesh=str(mesh.relative_to(root)),
                    views=a.views, texture=a.texture, init_source=init.get("source"), init_from=a.init_from, recover_from=a.recover_from, notes=[],
                    init_frame=init.get("top_frame"), init_time_s=init.get("time_s"), init_top_from_object=init.get("top_from_object"),
                    manual_check=manual, window=None if not mc else [int(mc["start"]), int(mc["end"])],
                    manual_control=None if not manual else dict(window=[int(mc["start"]), int(mc["end"])], min_track_box_iou=min_track, min_recovery_box_iou=min_recov,
                        boxes_top={int(k): v for k, v in mbox.items()}, note="hand-checked 2D top boxes: consistency references only, never 6-D ground truth"),
                    backward=bool(a.backward), event=None if not a.event else dict(mc["event"], init_frame=init["top_frame"], candidate_source=str(a.init_from), manual_check=manual, backward=bool(a.backward),
                        reference_face_frames=[int(r["top_frame"]) for r in mc["reference_face"]],
                        fit_range=[int(mc["event"]["start"]) if a.backward else max(int(mc["event"]["start"]), int(init["top_frame"])), int(mc["event"]["fit_end"])], track_range=[int(mc["start"]), int(mc["end"])],
                        note="independent image-derived init per event, no rest/velocity priors; frames in [fit_end, track_end) are validation context, not fit data"
                             + ("" if manual else "; no manual box check: init is the earliest proper time-matched candidate, unverified against 2D annotations")))
    manual_box = np.array([mbox.get(int(tids[i])) or [np.nan] * 4 for i in sel], float).reshape(n, 4)
    t0 = time.perf_counter()
    if a.backend == "m3t":
        recov = _load_candidates(root / a.recover_from, tids, tt, dims) if a.recover_from else None
        if not init.get("available") and recov is None:
            print(f"SKIP {a.clip}: init_pose.json has no image-derived initial pose ({init.get('reason')}). "
                  "M3T needs one; run MegaPose first to provide an independent initialisation."); return
        start = 0
        if init.get("available"):
            init_idx = int(init["clip_index"]); start = int(np.searchsorted(sel, init_idx))
            if start >= n or sel[start] != init_idx:
                sel = np.insert(sel, start, init_idx); n += 1; poses = np.full((n, 4, 4), np.nan); valid = np.zeros(n, bool); per_frame = np.full(n, np.nan)
                returned = np.zeros(n, bool); box_iou = np.full(n, np.nan); status = np.array(["not run"] * n, dtype=object)
                manual_box = np.array([mbox.get(int(tids[i])) or [np.nan] * 4 for i in sel], float).reshape(n, 4)
            settings["notes"].append(f"frames before init frame {init['top_frame']} are " + ("tracked backward by a second fresh tracker (see below)" if a.backward else "left missing on purpose"))
        views = ["top"] + (["side"] if a.views == "top+side" else [])
        Ks = dict(top=K_top, side=K_side); w_from_c = dict(top=np.eye(4), side=_inv(side_from_top))
        if "side" in views: settings["notes"].append("side images are the nearest capture in time, not synchronised with top")
        if recov is not None: settings["notes"].append("recovery arm: box-gated re-init from the same-frame RGB candidate; a reset may change the symmetry branch, "
                                                       "so steps across resets are not physical motion; valid = returned AND box_consistent (gate), null box = unverified")
        tracker = M3TTracker(mesh, {v: Ks[v] for v in views}, {v: w_from_c[v] for v in views}, np.array(init["top_from_object"]) if init.get("available") else np.eye(4),
                             out / "backends" / "m3t_cache", texture=a.texture)
        setup_s = time.perf_counter() - t0

        def gated(T, f):  # candidate acceptable for (re)initialisation at frame f: proper, in front, box IoU >= min_recovery
            pb = _proj_box(T, K_top, verts); return pb is not None and mbox.get(f) is not None and _box_iou(pb, mbox[f]) >= min_recov

        needs_reinit = recov is not None and not init.get("available")  # recovery arm: lost-state flag (gap in checked boxes => target unverified)
        if recov is not None: settings["notes"].append("lost-state policy: during a checked-box gap M3T is suspended (no update, no returned pose) and flagged; after the gap a "
                                                       "gated same-frame RGB candidate is REQUIRED to re-initialise, a stale track overlapping the box is never accepted")
        for k in range(start, n):
            i = int(sel[k]); f = int(tids[i]); imgs = {"top": read("top", f)}
            if "side" in views: imgs["side"] = read("side", sids[nearest[i]])
            t1 = time.perf_counter(); st = "not run"
            try:
                if k == start and init.get("available"): poses[k] = tracker.initialize(imgs); st = "initialised"
                elif recov is not None and mbox.get(f) is None: st = "suspended (no checked box, needs reinit)"; needs_reinit = True
                elif recov is not None and needs_reinit: st = "lost, awaiting gated candidate"
                elif tracker.initialized: poses[k] = tracker.step(imgs); st = "tracked"
                else: st = "uninitialised"
            except Exception as e:  # noqa: BLE001 - logged verbatim, frame left invalid
                log.append(dict(frame=f, error=repr(e))); print("  frame", f, "failed:"); traceback.print_exc(); st = "exception"; poses[k] = np.nan
                if recov is None and k == start:
                    settings["notes"].append("initialisation failed; all frames left invalid"); print("  INIT FAILED, stopping"); break
            pb = _proj_box(poses[k], K_top, verts) if np.isfinite(poses[k]).all() else None
            if pb is not None and mbox.get(f) is not None: box_iou[k] = _box_iou(pb, mbox[f])
            if recov is not None and mbox.get(f) is not None and (st != "tracked" or not (box_iou[k] >= min_track)):
                cand = recov.get(f); ev = dict(frame=f, trigger=st if st != "tracked" else f"box_iou {box_iou[k]:.3f} < {min_track}", candidate=cand is not None)
                if cand is not None and gated(cand, f):
                    try:
                        tracker.init_T = cand; poses[k] = tracker.initialize(imgs); st = "reinitialised"; needs_reinit = False
                        box_iou[k] = _box_iou(_proj_box(poses[k], K_top, verts), mbox[f]); ev["accepted"] = True
                    except Exception as e:  # noqa: BLE001
                        log.append(dict(frame=f, error=repr(e))); traceback.print_exc(); st = "reinit failed"; ev["accepted"] = False
                else: st = "lost, no gated candidate"; ev["accepted"] = False
                if not ev["accepted"]: ev["stale_box_iou"] = None if np.isnan(box_iou[k]) else float(box_iou[k]); poses[k] = np.nan; needs_reinit = True  # stale state is never a returned pose
                events.append(ev)
            elif st in ("tracked", "initialised") and (not manual or mbox.get(f) is None): st += ", unverified (no manual check)" if not manual else ", unverified (no checked box)"
            returned[k] = np.isfinite(poses[k]).all(); status[k] = st; per_frame[k] = time.perf_counter() - t1
            if recov is None: valid[k] = returned[k]  # control arm: availability only; box_consistent is separate
            else: valid[k] = bool(returned[k] and box_iou[k] >= min_track)  # recovery arm: gated by box consistency, still not accuracy
        if a.backward and start > 0 and init.get("available"):  # second fresh tracker from the same init image/pose, stepping towards the event start
            settings["notes"].append(f"rows {int(tids[sel[0]])}-{int(tids[sel[start - 1]])} were tracked BACKWARD from the init frame {init['top_frame']} by a second fresh tracker (reverse time order, not causal)")
            tracker = M3TTracker(mesh, {v: Ks[v] for v in views}, {v: w_from_c[v] for v in views}, np.array(init["top_from_object"]), out / "backends" / "m3t_cache", texture=a.texture)
            i0 = int(sel[start]); imgs = {"top": read("top", int(tids[i0]))}
            if "side" in views: imgs["side"] = read("side", sids[nearest[i0]])
            try: tracker.initialize(imgs)
            except Exception as e:  # noqa: BLE001
                log.append(dict(frame=int(tids[i0]), error=repr(e))); settings["notes"].append("backward initialisation failed; earlier rows left missing"); tracker = None
            for k in range(start - 1, -1, -1):
                if tracker is None: break
                i = int(sel[k]); f = int(tids[i]); imgs = {"top": read("top", f)}
                if "side" in views: imgs["side"] = read("side", sids[nearest[i]])
                t1 = time.perf_counter()
                try: poses[k] = tracker.step(imgs); st = "tracked backward" + (", unverified (no manual check)" if not manual else "")
                except Exception as e:  # noqa: BLE001
                    log.append(dict(frame=f, error=repr(e))); traceback.print_exc(); st = "exception"; poses[k] = np.nan
                pb = _proj_box(poses[k], K_top, verts) if np.isfinite(poses[k]).all() else None
                if pb is not None and mbox.get(f) is not None: box_iou[k] = _box_iou(pb, mbox[f])
                returned[k] = np.isfinite(poses[k]).all(); status[k] = st; per_frame[k] = time.perf_counter() - t1
                valid[k] = returned[k] if recov is None else bool(returned[k] and box_iou[k] >= min_track)  # same gate as the forward pass (control arm: availability; recovery arm: box-consistent)
    else:
        masks = None
        if (out / "masks.npz").exists():
            with np.load(out / "masks.npz") as d:
                masks = dict(ids=d["top_frame_ids"].astype(int), m=np.unpackbits(d["top_masks"], axis=1, count=640 * 480).reshape(-1, 480, 640).astype(bool))
        seed = clip_cfg.get("seed_bbox")  # optional {top_frame: int, xyxy: [x0,y0,x1,y1]} used only on that exact frame
        est = MegaPoseRGB(mesh, label=clip_cfg["object"], n_workers=1, batch_size=8); setup_s = None
        settings["notes"].append("bboxes are the hand-checked manual_control top boxes (not GT); null/missing box = no detection, frame skipped" if manual else
                                 "bboxes from exported per-frame SAM2 top masks (not GT); frames with no/empty mask skipped")
        settings["mesh_db_resample_n_points"] = est.N_POINTS; input_box = np.full((n, 4), np.nan)
        for k, i in enumerate(sel):
            f = int(tids[i]); bbox = None
            if manual: bbox = mbox.get(f)
            elif masks is not None and f in masks["ids"]: bbox = _bbox_from_mask(masks["m"][int(np.flatnonzero(masks["ids"] == f)[0])])
            if bbox is None and not manual and seed and int(seed["top_frame"]) == f: bbox = list(seed["xyxy"])
            if bbox is None: skipped.append(dict(frame=f, reason="no bbox (" + ("null/missing checked box" if manual else "empty or missing mask") + ")")); status[k] = "no box"; continue
            input_box[k] = bbox; rgb = cv2.cvtColor(read("top", f), cv2.COLOR_BGR2RGB); t1 = time.perf_counter()
            try:
                poses[k] = est.estimate(rgb, K_top, bbox); valid[k] = returned[k] = True; status[k] = "estimated"
                pb = _proj_box(poses[k], K_top, verts); box_iou[k] = _box_iou(pb, bbox) if pb is not None else np.nan
            except Exception as e:  # noqa: BLE001
                log.append(dict(frame=f, error=repr(e))); print("  frame", f, "failed:"); traceback.print_exc(); status[k] = "exception"
            if setup_s is None: setup_s = time.perf_counter() - t1  # first call includes model load
            per_frame[k] = time.perf_counter() - t1
            if mc and (k + 1) % 8 == 0: print(f"  {k + 1}/{n} frames, {returned.sum()} returned, {time.perf_counter() - t0:.0f} s", flush=True)
        manual_box = input_box
    total = time.perf_counter() - t0
    (out / "backends").mkdir(exist_ok=True)
    extra = dict(returned=returned, box_iou_top=box_iou, box_consistent=np.nan_to_num(box_iou, nan=-1.) >= (min_track if min_track is not None else np.inf),
                 status=status.astype(str), input_box_top=manual_box, events=json.dumps(events)) if (mc or a.recover_from) else {}
    np.savez_compressed(out / "backends" / f"{name}.npz", frame_indices=tids[sel], times=tt[sel], poses_cam=poses, valid=valid, runtime_s=total,
                        per_frame_s=per_frame, setup_s=np.nan if setup_s is None else setup_s, settings=json.dumps(settings), failures=json.dumps(log), skipped=json.dumps(skipped), **extra)
    print(f"{name}: {valid.sum()}/{n} valid, {returned.sum()} returned, setup {setup_s} s, total {total:.1f} s, {len(skipped)} skipped (no box, expected), "
          f"{len(log)} errors/exceptions, {len(events)} recovery events -> backends/{name}.npz")


if __name__ == "__main__":
    main()
