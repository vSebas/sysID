import coal
import numpy as np
import pinocchio as pin
import simple

from cube_trial import trial_from_config
from cube_config import load_config

SIMULATOR_VERSION = simple.__version__

def make_simulator(parameters=None, trial=None, config=None):
    config = load_config() if config is None else config
    trial = trial_from_config(config) if trial is None else trial
    # Normal runs use YAML; fitting supplies candidate [mass, friction].
    mass, friction = (
        (config["object"]["mass"], config["object"]["friction"])
        if parameters is None else parameters
    )
    side = trial.side
    gravity_z = trial.gravity_z

    model = pin.Model()
    model.gravity.linear[2] = gravity_z
    joint = model.addJoint(
        0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "cube_joint"
    )
    model.appendBodyToJoint(
        joint, pin.Inertia.FromBox(mass, side, side, side), pin.SE3.Identity()
    )
    geometry = pin.GeometryModel()
    cube_id = geometry.addGeometryObject(pin.GeometryObject(
        "cube", joint, pin.SE3.Identity(), coal.Box(side, side, side)
    ))
    floor_id = geometry.addGeometryObject(pin.GeometryObject(
        "floor", 0, pin.SE3.Identity(), coal.Halfspace(0.0, 0.0, 1.0, 0.0)
    ))

    geometry.addCollisionPair(pin.CollisionPair(cube_id, floor_id))
    sim = simple.Simulator(model, geometry)
    sim.constraints_problem.setMaxNumberOfContactsPerCollisionPair(4)
    # Allocation initializes material defaults. Override every point afterward.

    for generic_contact in sim.constraints_problem.frictional_point_constraint_models:
        generic_contact.extract().set = pin.CoulombFrictionCone(float(friction))
    sim.admm_constraint_solver_settings.max_iter = 1000
    sim.admm_constraint_solver_settings.absolute_precision = 1e-8
    sim.admm_constraint_solver_settings.relative_precision = 1e-8

    return model, sim

def rollout(trial, parameters=None, config=None):
    model, sim = make_simulator(parameters, trial, config)
    q, v = trial.initial_state()
    steps = round(trial.duration / trial.dt)

    times = np.arange(steps + 1) * trial.dt
    qs = np.empty((steps + 1, model.nq))
    vs = np.empty((steps + 1, model.nv))
    forces = np.zeros((steps, 3))
    qs[0], vs[0] = q, v
    tau = np.zeros(model.nv)

    for k in range(steps):
        force_world = trial.force(times[k])
        # Free-flyer generalized forces use the local frame. The specified
        # physical input is world-frame force at the COM, with zero moment.

        rotation = pin.Quaternion(q[3:7]).toRotationMatrix()
        tau[:3] = rotation.T @ force_world
        tau[3:] = 0.0
        sim.step(q, v, tau, trial.dt)
        q, v = sim.qnew.copy(), sim.vnew.copy()
        qs[k + 1], vs[k + 1], forces[k] = q, v, force_world

    return {"t": times, "q": qs, "v": vs, "forces_world": forces}
