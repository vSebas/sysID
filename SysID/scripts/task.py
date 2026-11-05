from dataclasses import asdict, dataclass
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from utils import load_config

_DEFAULT = load_config()

@dataclass(frozen=True)
class Trial:
    side: float = _DEFAULT["object"]["side"]
    dt: float = _DEFAULT["simulation"]["dt"]
    duration: float = _DEFAULT["simulation"]["duration"]
    force_x: float = _DEFAULT["trials"]["force_x"]
    start: float = _DEFAULT["trials"]["start"]
    end: float = _DEFAULT["trials"]["end"]
    gravity_z: float = _DEFAULT["simulation"]["gravity_z"]
    motion: str = "push"

    # Choose one initial-state block; keep the other blocks commented.
    # Positions: m; orientations: extrinsic xyz degrees.
    # Linear/angular velocities: world-frame m/s and rad/s.

    # toss - fast flip
    initial_position: tuple = (0.0, 0.0, 0.35)
    initial_orientation_deg: tuple = (0.0, 0.0, 0.0)
    initial_linear_velocity: tuple = (1.0, 0.0, 1.0)
    initial_angular_velocity: tuple = (0.0, 50.0, 0.0)

    # low release without spin, more sliding
    # initial_position: tuple = (0.0, 0.0, 0.15)
    # initial_orientation_deg: tuple = (0.0, 0.0, 0.0)
    # initial_linear_velocity: tuple = (1.5, 0.0, 0.0)
    # initial_angular_velocity: tuple = (0.0, 0.0, 0.0)

    # initial_position: tuple = (0.0, 0.0, 0.1)
    # initial_orientation_deg: tuple = (45.0, 45.0, 0.0)
    # initial_linear_velocity: tuple = (1.0, 0.0, 2.0)
    # initial_angular_velocity: tuple = (0.0, 40.0, 0.0)
    
    # spin on vertex
    # initial_position: tuple = (0.0, 0.0, 0.1)
    # initial_orientation_deg: tuple = (45.0, 45.0, 0.0)
    # initial_linear_velocity: tuple = (0.0, 0.0, 1.0)
    # initial_angular_velocity: tuple = (0.0, 0.0, 10.0)

    def __post_init__(self):
        if self.motion not in ("push", "toss"):
            raise ValueError("trials.motion must be push or toss.")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values.setdefault("gravity_z", -9.81)
        return cls(**values)

    def initial_state(self):
        """Return position + xyzw quaternion, and world-frame linear/angular velocity."""
        if self.motion == "push":
            q = np.array([0.0, 0.0, self.side / 2, 0.0, 0.0, 0.0, 1.0])
            return q, np.zeros(6)

        vectors = [np.asarray(value, dtype=float) for value in (
            self.initial_position, self.initial_orientation_deg,
            self.initial_linear_velocity, self.initial_angular_velocity,
        )]
        if any(value.shape != (3,) or not np.isfinite(value).all() for value in vectors):
            raise ValueError("Toss position, orientation and velocities must be finite 3-vectors.")
        position, angles, linear, angular = vectors
        rotation = Rotation.from_euler("xyz", angles, degrees=True)
        lowest_corner = position[2] - self.side / 2 * np.abs(rotation.as_matrix()[2]).sum()
        if lowest_corner <= 0:
            raise ValueError("A toss must start with the entire cube above the floor.")
        return np.r_[position, rotation.as_quat()], np.r_[linear, angular]

    def force(self, t):
        # The toss starts at release; gravity and contact act without an applied force.
        if self.motion == "toss":
            return np.zeros(3)
        return np.array([
            self.force_x if self.start <= t < self.end else 0.0, 0.0, 0.0,
        ])

    def to_dict(self):
        return asdict(self)

# Position [m], xyz orientation [deg], world linear [m/s] and angular [rad/s] velocity.
TOSS_STATES = {
    "fast_flip": ((0, 0, .35), (0, 0, 0), (1, 0, 1), (0, 50, 0)),
    "slow_flip": ((0, 0, .35), (0, 0, 0), (1, 0, 1), (0, 15, 0)),
    "sliding_toss": ((0, 0, .15), (0, 0, 0), (1.5, 0, 0), (0, 0, 0)),
    "tilted_3d": ((0, 0, .25), (25, 30, 15), (.9, .3, .5), (12, 18, 8)),
    "diagonal_spin": ((-.12, .08, .45), (-20, 35, -15), (.6, -.5, 1.2), (6, -12, 10)),
    "side_release": ((.15, -.10, .30), (15, -25, 40), (-.8, .6, .7), (-9, 7, 4)),
    "low_glide": ((.05, .10, .16), (10, -15, 25), (1.6, .4, .25), (3, 4, -2)),
    "oblique_drop": ((-.10, -.12, .30), (35, 20, -30), (.2, -.15, .1), (2, -3, 1)),
    "tilted_high_spin": ((.10, 0, .40), (25, 30, 15), (1.1, -.3, 1.0), (10, 40, -6)),
}

def trials_from_config(config):
    values = dict(config["trials"])
    tosses = values.pop("tosses", None)
    states = values.pop("initial_states", [{}])
    if values.get("motion") == "toss" and tosses is not None:
        if (not isinstance(tosses, list) or not tosses
                or any(not isinstance(name, str) or name not in TOSS_STATES for name in tosses)):
            raise ValueError(f"trials.tosses must be a nonempty list chosen from {list(TOSS_STATES)}.")
        if "initial_states" in config["trials"]:
            raise ValueError("Choose trials.tosses or custom initial_states, not both.")
        fields = ("initial_position", "initial_orientation_deg",
                  "initial_linear_velocity", "initial_angular_velocity")
        states = [dict(zip(fields, TOSS_STATES[name])) for name in tosses]
    if not isinstance(states, list) or not states:
        raise ValueError("trials.initial_states must be a nonempty list.")
    allowed = {
        "initial_position", "initial_orientation_deg",
        "initial_linear_velocity", "initial_angular_velocity",
    }
    if any(not isinstance(state, dict) or set(state) - allowed for state in states):
        raise ValueError("Each initial state may only override position, orientation and velocities.")
    # Push retains its original resting state and known force pulse.
    if values.get("motion", "push") == "push":
        states = [{}]
    return [
        Trial(side=config["object"]["side"], **config["simulation"], **(values | state))
        for state in states
    ]

def trial_from_config(config):
    return trials_from_config(config)[0]

def observe_poses(trajectory, times, simulator):
    # Sample position and xyzw quaternion at observation timestamps
    times = np.asarray(times)
    positions = np.column_stack([
        np.interp(times, trajectory["t"], trajectory["q"][:, axis])
        for axis in range(3)
    ])
    columns = [4, 5, 6, 3] if simulator == "mujoco" else [3, 4, 5, 6]
    rotations = Rotation.from_quat(trajectory["q"][:, columns])
    orientations = Slerp(trajectory["t"], rotations)(times).as_quat()
    return np.column_stack((positions, orientations))

def orientation_error(predicted, observed):
    # Compute the rotation vector that rotates the predicted orientation to the observed orientation.
    # The optimizer will minimize the sum of squares of these residuals.
    # The rotation vector is the axis of rotation multiplied by the angle of rotation in radians.
    return (Rotation.from_quat(observed).inv() * Rotation.from_quat(predicted)).as_rotvec()
