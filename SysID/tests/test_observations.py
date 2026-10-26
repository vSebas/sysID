"""Pose observation checks, without physics engines."""

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from task import Trial, observe_poses, orientation_error
from cube_sysid import load_data, residual


class ObservationTests(unittest.TestCase):
    def test_interpolation_and_backend_quaternion_order(self):
        rotations = Rotation.from_euler("z", [[0], [90]], degrees=True)
        q = np.column_stack(([[0, 0, 0], [1, 2, 3]], rotations.as_quat()))
        expected_rotation = Rotation.from_euler("z", 45, degrees=True).as_quat()
        for simulator in ("simple", "mujoco"):
            states = q if simulator == "simple" else q[:, [0, 1, 2, 6, 3, 4, 5]]
            poses = observe_poses({"t": np.array([0., 1.]), "q": states}, [.5], simulator)
            np.testing.assert_allclose(poses[0, :3], [.5, 1, 1.5])
            np.testing.assert_allclose(orientation_error(poses[0, 3:], expected_rotation), 0, atol=1e-15)

    def test_pose_residual_weights_and_quaternion_sign(self):
        observed = Rotation.identity().as_quat()[None, :]
        predicted = np.r_[[.02, 0, 0], Rotation.from_euler("z", 10, degrees=True).as_quat()][None, :]
        train = {"positions": np.zeros((1, 3)), "orientations": observed,
                 "sigma": .01, "sigma_orientation": np.deg2rad(5)}
        for sign in (1, -1):
            pose = predicted.copy()
            pose[:, 3:] *= sign
            with patch("cube_sysid.predict", return_value=pose):
                errors = residual([1, .5], train, {}, None)
            np.testing.assert_allclose(errors, [2, 0, 0, 0, 0, 2], atol=1e-14)

    def test_rotation_error_crosses_angle_wrap(self):
        observed = Rotation.from_euler("z", 179, degrees=True).as_quat()
        predicted = Rotation.from_euler("z", -179, degrees=True).as_quat()
        angle = np.rad2deg(np.linalg.norm(orientation_error(predicted, observed)))
        self.assertAlmostEqual(angle, 2)

    def test_pose_data_round_trip(self):
        orientations = Rotation.identity().as_quat()[None, :]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.npz"
            np.savez(
                path, trial_json=json.dumps(Trial(motion="toss").to_dict()),
                times=[0.], positions=np.zeros((1, 3)), orientations=orientations,
                sigma_position=.01, sigma_orientation=np.deg2rad(1), simulator="simple",
            )
            data = load_data(path)
            np.testing.assert_array_equal(data["orientations"], orientations)
            self.assertAlmostEqual(data["sigma"], .01)
            self.assertAlmostEqual(data["sigma_orientation"], np.deg2rad(1))
            self.assertEqual(data["simulator"], "simple")



if __name__ == "__main__":
    unittest.main()
