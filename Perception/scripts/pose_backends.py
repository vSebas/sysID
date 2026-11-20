"""FoundationPose adapter (official NVlabs code, run inside container sia-foundationpose).

Meshes are in metres with the geometric centre at the mesh origin. Poses are 4x4 numpy arrays, camera_from_object (object-in-own-camera),
metres. Imports of torch / FoundationPose happen inside the class so this module can be imported anywhere.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

__all__ = ["FoundationPoseRGBD"]


class FoundationPoseRGBD:
    """Model-based FoundationPose (official NVlabs code; refiner 2023-10-28-18-33-37, scorer 2024-01-11-20-02-45).

    estimate(rgb, K, mask, depth_m) -> global single-view registration (rotation hypotheses refined, then ranked); returns 4x4
    camera_from_object for the mesh as given (metres). rgb is uint8 HxWx3 RGB; depth_m is float metres on the RGB pixel grid (zero =
    missing). One real camera per instance, no multi-view fusion. symmetry_tfs (N x 4 x 4, identity included) only removes equivalent
    rotation hypotheses at registration. The mesh is rendered with its own texture. max_batch caps how many hypotheses the refiner and scorer
    crop and encode at once (GPU memory only, patches/foundationpose-memory.patch: same hypotheses, weights and ranking; None = the official
    all-at-once batches).

    Runs inside container sia-foundationpose (external/FoundationPose, weights linked from checkpoints/foundationpose). The container needs
    LD_LIBRARY_PATH to start with /usr/lib because the image ships empty libcuda stubs that otherwise shadow the injected driver libraries.
    """

    requires_depth = True

    def __init__(self, mesh_path, symmetry_tfs=None, est_refine_iter=5, max_batch=64):
        self.mesh_path = Path(mesh_path)
        if not self.mesh_path.exists():
            raise FileNotFoundError(self.mesh_path)
        self.symmetry_tfs = None if symmetry_tfs is None else np.asarray(symmetry_tfs, dtype=np.float64).reshape(-1, 4, 4)
        self.est_refine_iter = int(est_refine_iter)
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
        """Register from scratch. Raises if the mask has no usable depth."""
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
