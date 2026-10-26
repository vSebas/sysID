import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from task import trial_from_config
from utils import load_config

SIMULATOR_VERSION = mujoco.__version__

def make_simulator(parameters=None, trial=None, config=None):
    config = load_config() if config is None else config
    trial = trial_from_config(config) if trial is None else trial
    # Normal runs use YAML; fitting supplies candidate [mass, friction].
    mass, friction = (
        (config["object"]["mass"], config["object"]["friction"])
        if parameters is None else parameters
    )
    side = trial.side
    half = side / 2
    # Geom size is half-length. Both surfaces receive the same friction.
    # condim=3: normal + two sliding directions, without torsional/rolling friction.
    xml = f"""
    <mujoco model="cube_sysid">
      <option timestep="{trial.dt}" gravity="0 0 {trial.gravity_z}"
              integrator="implicitfast" solver="Newton" cone="elliptic"
              iterations="100" tolerance="1e-10"/>
      <default>
        <geom friction="{friction} 0 0" condim="3"
              solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
      </default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" rgba="0.65 0.68 0.72 1"/>
        <body name="cube" pos="0 0 {half}">
          <freejoint name="cube_joint"/>
          <geom name="cube_geom" type="box" size="{half} {half} {half}"
                mass="{mass}" rgba="0.10 0.35 0.95 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    # Recompilation consistently updates mass AND uniform-box inertia.
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    q, v_world = trial.initial_state()
    data.qpos[:3] = q[:3]
    data.qpos[3:7] = q[[6, 3, 4, 5]]  # MuJoCo quaternion order: w, x, y, z
    data.qvel[:3] = v_world[:3]
    # A MuJoCo free joint uses body-frame angular velocity.
    data.qvel[3:] = Rotation.from_quat(q[3:7]).inv().apply(v_world[3:])
    mujoco.mj_forward(model, data)
    return model, data


def rollout(trial, parameters=None, config=None, record_forces=False):
    """Fresh simulator per candidate; state arrays use MuJoCo conventions."""
    model, data = make_simulator(parameters, trial, config)
    steps = round(trial.duration / trial.dt)
    times = np.arange(steps + 1) * trial.dt
    qs = np.empty((steps + 1, model.nq))
    vs = np.empty((steps + 1, model.nv))
    forces = np.empty((steps, 3))
    contact_forces = np.zeros((steps, 3)) if record_forces else None
    qs[0], vs[0] = data.qpos, data.qvel
    cube_id = model.body("cube").id
    for k in range(steps):
        force_world = trial.force(times[k])
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[cube_id, :3] = force_world
        mujoco.mj_step(model, data)
        if record_forces:
            # Only cube-floor constraints; free-joint translation uses world axes.
            contact_forces[k] = data.qfrc_constraint[:3]
        qs[k + 1], vs[k + 1], forces[k] = data.qpos, data.qvel, force_world

    trajectory = {"t": times, "q": qs, "v": vs, "forces_world": forces}
    if record_forces:
        trajectory["contact_forces_world"] = contact_forces
    return trajectory
