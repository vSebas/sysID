"""Estimate release state from initial noisy poses of a uniform cube in free flight."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

def estimate_release(times, positions, orientations, gravity_z, side, frames=8):
    """Known gravity; fit translation and constant world angular velocity separately.

    Poses use xyzw quaternions. Time zero is the known release instant. The window
    must be airborne, with inter-frame rotation below pi (otherwise spin aliases).
    This initializes the simulator; it does not replace any simulated trajectory.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or not 3 <= frames <= len(times):
        raise ValueError("release_state_frames must select at least 3 available poses.")
    t = np.asarray(times[:frames], dtype=float)
    p = np.asarray(positions[:frames], dtype=float)
    q = np.asarray(orientations[:frames], dtype=float)
    if (t.shape != (frames,) or p.shape != (frames, 3) or q.shape != (frames, 4)
            or not all(np.isfinite(a).all() for a in (t, p, q))
            or not np.isclose(t[0], 0., atol=1e-10) or np.any(np.diff(t) <= 0)):
        raise ValueError("Use finite ordered poses starting at release time zero.")
    rotations = Rotation.from_quat(q)
    clearance = p[:, 2] - side/2 * np.abs(rotations.as_matrix()[:, 2]).sum(axis=1)
    if np.any(clearance <= 0):
        raise ValueError("Release window may include floor contact; select fewer poses.")
    gravity = np.array([0., 0., gravity_z])
    design = np.column_stack((np.ones(frames), t))
    position, linear = np.linalg.lstsq(design, p - .5*t[:, None]**2*gravity, rcond=None)[0]
    increments = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    angular = increments.sum(axis=0) / (t[-1] - t[0])

    def predicted(values):
        initial = Rotation.from_rotvec(values[:3]) * rotations[0]
        return Rotation.from_rotvec(t[:, None]*values[3:]) * initial

    def residual(values):
        return (rotations.inv() * predicted(values)).as_rotvec().ravel()

    result = least_squares(residual, np.r_[np.zeros(3), angular], method="lm")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Release orientation/velocity fit failed: " + result.message)
    initial_rotation = Rotation.from_rotvec(result.x[:3]) * rotations[0]
    state = dict(initial_position=position.tolist(),
                 initial_orientation_deg=initial_rotation.as_euler("xyz", degrees=True).tolist(),
                 initial_linear_velocity=linear.tolist(), initial_angular_velocity=result.x[3:].tolist())
    position_error = position + t[:, None]*linear + .5*t[:, None]**2*gravity - p
    rotation_error = residual(result.x).reshape(-1, 3)
    diagnostics = dict(frames=frames, window_end_s=float(t[-1]),
        position_fit_rmse_cm=float(100*np.sqrt(np.mean(np.sum(position_error**2, axis=1)))),
        orientation_fit_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum(rotation_error**2, axis=1))))),
        minimum_observed_clearance_m=float(clearance.min()),
        maximum_observed_step_rotation_deg=float(np.rad2deg(np.linalg.norm(increments, axis=1)).max()))
    return state, diagnostics

def airborne_frames(train, margin_sigma=3.):
    """Initial prefix confidently above the known floor, using noisy poses only."""
    side=train["trial"].side
    rotation=Rotation.from_quat(train["orientations"])
    clearance=train["positions"][:,2]-side/2*np.abs(rotation.as_matrix()[:,2]).sum(axis=1)
    radius=side*np.sqrt(3)/2
    margin=margin_sigma*(train["sigma"]+radius*np.sqrt(3)*train["sigma_orientation"])
    nearby=np.flatnonzero(clearance<=margin)
    count=int(nearby[0]) if len(nearby) else len(clearance)
    if count<3:
        raise ValueError("Too few confidently airborne poses to estimate release.")
    return count


STATE_FIELDS = ("initial_position", "initial_orientation_deg",
                "initial_linear_velocity", "initial_angular_velocity")


def state_from_trial(trial):
    return {name: list(getattr(trial, name)) for name in STATE_FIELDS}


def _direct_state(times, positions, orientations, gravity_z):
    """First observed pose; velocity guesses from differences, not a trajectory fit."""
    span = float(times[-1] - times[0])
    rotations = Rotation.from_quat(orientations)
    increments = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    linear = (positions[-1] - positions[0]) / span
    linear = linear - .5 * span * np.array([0., 0., gravity_z])
    angular = increments.sum(axis=0) / span
    return dict(initial_position=positions[0].tolist(),
                initial_orientation_deg=rotations[0].as_euler("xyz", degrees=True).tolist(),
                initial_linear_velocity=linear.tolist(), initial_angular_velocity=angular.tolist())


def _state_delta(state, center):
    rotation = Rotation.from_euler("xyz", state["initial_orientation_deg"], degrees=True)
    reference = Rotation.from_euler("xyz", center["initial_orientation_deg"], degrees=True)
    return np.r_[np.asarray(state["initial_position"]) - center["initial_position"],
                 (rotation * reference.inv()).as_rotvec(),
                 np.asarray(state["initial_linear_velocity"]) - center["initial_linear_velocity"],
                 np.asarray(state["initial_angular_velocity"]) - center["initial_angular_velocity"]]


def direct_release_model(train, frames=3):
    """Build an observation-only starting state and local noise-propagation scales.

    Position/orientation come directly from the first noisy pose. Initial velocity
    guesses use the chosen early frames, known gravity and world relative rotations.
    The covariance scales the CEM search; it is not a calibrated state posterior.
    """
    available = airborne_frames(train)
    frames = available if frames == "auto" else frames
    if isinstance(frames, bool) or not isinstance(frames, int) or not 3 <= frames <= available:
        raise ValueError("release_state_frames must select >=3 confidently airborne observations")
    t = np.asarray(train["times"][:frames], dtype=float)
    p = np.asarray(train["positions"][:frames], dtype=float)
    q = np.asarray(train["orientations"][:frames], dtype=float)
    if not np.isclose(t[0], 0., atol=1e-10) or np.any(np.diff(t) <= 0):
        raise ValueError("Joint release fitting needs ordered observations starting at release time zero")
    if min(train["sigma"], train["sigma_orientation"]) <= 0:
        raise ValueError("Joint release search requires positive observation noise scales")
    gravity = train["trial"].gravity_z
    state = _direct_state(t, p, q, gravity)
    # Propagate independent pose measurement noise through this starting-state rule.
    # Columns correspond to unit position/rotation measurement-noise coordinates.
    columns = []
    epsilon = 1e-3
    for frame in range(frames):
        for component in range(6):
            states = []
            for sign in (-1, 1):
                positions, orientations = p.copy(), q.copy()
                if component < 3:
                    positions[frame, component] += sign * epsilon * train["sigma"]
                else:
                    delta = np.eye(3)[component-3] * sign * epsilon * train["sigma_orientation"]
                    orientations[frame] = (Rotation.from_rotvec(delta) * Rotation.from_quat(q[frame])).as_quat()
                states.append(_direct_state(t, positions, orientations, gravity))
            columns.append((_state_delta(states[1], state)-_state_delta(states[0], state))/(2*epsilon))
    jacobian = np.column_stack(columns)
    left, singular, _ = np.linalg.svd(jacobian, full_matrices=False)
    if len(singular) != 12 or singular[-1] <= 1e-10 * singular[0]:
        raise ValueError("Early observations do not supply finite local scales for all 12 state components")
    basis = left * singular
    return dict(state=state, basis=basis, diagnostics=dict(
        method="first observed pose; gravity-corrected position differences and relative rotations",
        frames=frames, window_end_s=float(t[-1]),
        state_standard_scales=np.sqrt(np.sum(basis**2, axis=1)).tolist(),
        scaling="local measurement-noise propagation for search coordinates, not a posterior"))


def corrected_release(trial, model, coordinates):
    """World translation/rotation and velocity corrections; return None below floor."""
    from dataclasses import replace
    state = model["state"]
    delta = model["basis"] @ np.asarray(coordinates, dtype=float)
    position = np.asarray(state["initial_position"]) + delta[:3]
    rotation = Rotation.from_euler("xyz", state["initial_orientation_deg"], degrees=True)
    if np.any(delta[3:6]):
        rotation = Rotation.from_rotvec(delta[3:6]) * rotation
        orientation = rotation.as_euler("xyz", degrees=True).tolist()
    else:
        orientation = state["initial_orientation_deg"]
    if position[2] - trial.side/2 * np.abs(rotation.as_matrix()[2]).sum() <= 0:
        return None
    return replace(trial, initial_position=position.tolist(), initial_orientation_deg=orientation,
        initial_linear_velocity=(np.asarray(state["initial_linear_velocity"])+delta[6:9]).tolist(),
        initial_angular_velocity=(np.asarray(state["initial_angular_velocity"])+delta[9:12]).tolist())


def joint_release_residual(values, trains, models, caches, simulate, mass):
    """Shared friction plus 12 corrections per toss; caches include every state value."""
    from cube_sysid import residual
    trials = [corrected_release(train["trial"], model, values[1+12*i:1+12*(i+1)])
              for i, (train, model) in enumerate(zip(trains, models))]
    if any(trial is None for trial in trials):
        # Out-of-domain starts receive a finite rejection cost; valid candidates
        # retain the unchanged observation objective and count each pose once.
        return np.full(sum(6*len(train["times"]) for train in trains), 1e6)
    return np.concatenate([residual([mass, float(values[0])], dict(train, trial=trial),
        cache.setdefault(tuple(values[1+12*i:1+12*(i+1)]), {}), simulate)
        for i, (train, trial, cache) in enumerate(zip(trains, trials, caches))])
