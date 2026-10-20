import json

import mujoco
import numpy as np
import matplotlib.pyplot as plt

from cube_trial import trial_from_config
from cube_config import DEFAULT_CONFIG, load_config, output_path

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
    q, v = trial.initial_state()
    data.qpos[:3] = q[:3]
    data.qpos[3:7] = q[[6, 3, 4, 5]]  # MuJoCo quaternion order: w, x, y, z
    data.qvel[:] = v  # Shared trial starts at rest.
    mujoco.mj_forward(model, data)
    return model, data


def rollout(trial, parameters=None, config=None):
    """Fresh simulator per candidate; state arrays use MuJoCo conventions."""
    model, data = make_simulator(parameters, trial, config)
    steps = round(trial.duration / trial.dt)
    times = np.arange(steps + 1) * trial.dt
    qs = np.empty((steps + 1, model.nq))
    vs = np.empty((steps + 1, model.nv))
    forces = np.empty((steps, 3))
    qs[0], vs[0] = data.qpos, data.qvel
    cube_id = model.body("cube").id
    for k in range(steps):
        force_world = trial.force(times[k])
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[cube_id, :3] = force_world
        mujoco.mj_step(model, data)
        qs[k + 1], vs[k + 1], forces[k] = data.qpos, data.qvel, force_world

    return {"t": times, "q": qs, "v": vs, "forces_world": forces}

def plot_velocity(times, vs, mass, friction):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times, vs[:, :3])
    ax.set(
        title=f"MuJoCo velocity | mass={mass:.6g} kg | friction={friction:.6g}",
        xlabel="Time [s]",
        ylabel="Linear velocity [m/s]",
    )
    ax.legend(["x", "y", "z"])
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        "mujoco_velocity_plot.png",
        metadata={"mass_kg": str(mass), "friction": str(friction)},
    )
    plt.close(fig)
