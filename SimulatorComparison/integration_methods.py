"""Reuse the numerical integrators used by the cube model."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "SysID/scripts"))
from models.free_motion import FreeMotionIntegrator, METHODS
