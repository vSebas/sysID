import coal
import numpy as np
import pinocchio as pin
import simple

from task import trial_from_config
from utils import load_config
from models.free_motion import FreeMotionIntegrator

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

    # Cube and floor default to plastic compliance 0 and elasticity 0
    geometry.addCollisionPair(pin.CollisionPair(cube_id, floor_id))
    sim = simple.Simulator(model, geometry)
    sim.constraints_problem.setMaxNumberOfContactsPerCollisionPair(4)   # per cube-floor collision pair
    # Allocation initializes material defaults. Override every point afterward.

    # Friction mechanisms:
    # - Sticking: tangential friction can remain below the limit.
    # - Sliding: Coulomb friction opposes slip at the limit.
    # - Flight: no contact means no contact-friction impulse; μ remains unchanged.

    # ### What our configuration assumes
    # - One constant coefficient for the cube–floor interaction. Handles sticking (static) and sliding
    # - The same coefficient at all contact points.
    # - No separate static and kinetic coefficients configured
    # - No viscous, rolling and torsional friction forces

    # We override friction

    # i think only coulumb contact and dry joint frictions are supported in SIMPLE. viscous can be supplied as external force/torque
    # rolling and torsional are not supported
    for generic_contact in sim.constraints_problem.frictional_point_constraint_models:  # each of the four generic contacts
        generic_contact.extract().set = pin.CoulombFrictionCone(float(friction))
        
    sim.admm_constraint_solver_settings.max_iter = 1000
    sim.admm_constraint_solver_settings.absolute_precision = 1e-6
    sim.admm_constraint_solver_settings.relative_precision = 1e-6

    return model, sim

def rollout(trial, parameters=None, config=None, record_forces=False):
    config = load_config() if config is None else config
    method = config.get("simple_integration", "native")
    if method not in ("native", "rk4"):
        raise ValueError("simple_integration must be native or rk4.")
    model, sim = make_simulator(parameters, trial, config)
    if method == "rk4":
        # RK4 for airborne motion; contact steps keep SIMPLE's native update.
        sim = FreeMotionIntegrator(model, sim, method)
    q, v_world = trial.initial_state()
    rotation = pin.Quaternion(q[3:7]).toRotationMatrix()
    # Pinocchio free-flyer velocities are expressed in the body frame
    v = np.r_[rotation.T @ v_world[:3], rotation.T @ v_world[3:]]
    steps = round(trial.duration / trial.dt)

    times = np.arange(steps + 1) * trial.dt
    qs = np.empty((steps + 1, model.nq))
    vs = np.empty((steps + 1, model.nv))
    forces = np.zeros((steps, 3))
    contact_forces = np.zeros((steps, 3)) if record_forces else None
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
        if record_forces:
            # Net contact force in Newtons; free-flyer generalized forces are local.
            contact_forces[k] = rotation @ sim.tau_constraints[:3]
        q, v = sim.qnew.copy(), sim.vnew.copy()
        qs[k + 1], vs[k + 1], forces[k] = q, v, force_world

    trajectory = {"t": times, "q": qs, "v": vs, "forces_world": forces}
    if record_forces:
        trajectory["contact_forces_world"] = contact_forces
    return trajectory
