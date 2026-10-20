from dataclasses import asdict, dataclass
import numpy as np
from cube_config import load_config

_DEFAULT = load_config()

@dataclass(frozen=True)
class Trial:
    side: float = _DEFAULT["object"]["side"]
    dt: float = _DEFAULT["simulation"]["dt"]
    duration: float = _DEFAULT["simulation"]["duration"]
    force_x: float = _DEFAULT["trials"]["train"]["force_x"]
    start: float = _DEFAULT["trials"]["train"]["start"]
    end: float = _DEFAULT["trials"]["train"]["end"]
    gravity_z: float = _DEFAULT["simulation"]["gravity_z"]

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values.setdefault("gravity_z", -9.81)
        return cls(**values)

    def initial_state(self):
        # Pinocchio quaternion order: x, y, z, w.
        q = np.array([0.0, 0.0, self.side / 2, 0.0, 0.0, 0.0, 1.0])
        return q, np.zeros(6)

    def force(self, t):
        return np.array([
            self.force_x if self.start <= t < self.end else 0.0, 0.0, 0.0,
        ])

    def to_dict(self):
        return asdict(self)

def trial_from_config(config, name="train"):
    return Trial(
        side=config["object"]["side"],
        **config["simulation"], **config["trials"][name],
    )

def observe_positions(trajectory, times):
    times = np.asarray(times)
    if np.any(times < trajectory["t"][0]) or np.any(times > trajectory["t"][-1]):
        raise ValueError("Observation times are outside the simulated trajectory.")
    return np.column_stack([
        np.interp(times, trajectory["t"], trajectory["q"][:, axis])
        for axis in range(3)
    ])
