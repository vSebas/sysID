"""Influence of the contact model on the friction estimate: MuJoCo in place of SIMPLE, everything else the same.

Same observation files, windows and throws as the stored default fits (results/friction: the white paper collection232 run 16 = first_pass, the
tablecloth collection231 run 1 = second_collection231_run1, both cameras, positions and orientation), the same start states (the first observed
pose with the local-fit start velocities, lifted out of the table: scripts/friction.py measured_start), the same cost (scripts/video_sysid.py
residual_factory: 0.5 * sum((dp / 0.005 m)^2 + (drot / 0.05 rad)^2) over every observed row) and one friction parameter, found by the same
bounded scalar search (a 20-point grid on 0.05-1.0, then a bounded minimisation within +-0.06 of the best grid point) on BOTH simulators, so that
the difference is the simulator and not the optimizer. Then a contact-setting sensitivity on the white paper (cone, contact dimension, solver
softness) and the pipeline's own leave-one-out predictions (scripts/friction.py predictions: stop prediction with five start frames, mid-slide
split at half the distance) run with every backend (SIMPLE again too), next to SIMPLE's stored ones (results/tests/week8_v2/rot/pred_f5).

MuJoCo model: the same box (uniform density, the fit config's dimensions and mass, inertia from the geometry) as a free body on a plane, gravity
9.81 along -z of the table frame, time step 1 ms (the fit config's dt), integrator implicitfast, solver Newton; baseline contact = elliptic
cone, condim 3 (sliding friction only, as SIMPLE), geom friction mu on both geoms, solref 0.02 1 / solimp 0.9 0.95 0.001 0.5 2 (MuJoCo
defaults: soft contact). Start state: position and quaternion as given; MuJoCo's free joint takes the linear velocity in the world frame and the
angular velocity in the body frame (SIMPLE's free-flyer takes both in the body frame; both are set from the same world-frame start state).

Isaac Sim model (third backend, PhysX, Jedi only): the same box as an exact box collider with the mass and the inertia set explicitly, on an
infinite static plane, one contact material on both (static = dynamic friction = mu, combine mode average, no restitution), CPU dynamics, no
damping, no sleeping, the 1 ms time step as one PhysX step per row, never rendered; rigid contact and PhysX's patch friction (PHYSX: solver,
iteration counts, contact offsets). Every throw starts from a fresh state in one Isaac Sim process that lives as long as the run.

Simulators are backends (BACKENDS): every simulated number comes from simulate(backend, cfg, friction, starts, durations), which returns the
pose series of each throw; a further simulator is one more function of that signature. A backend whose simulator lives in another Python
environment runs there as a worker (the environment variable SIM_WORKER_<NAME> = the command that starts this script with --serve NAME in it).

Runs from Perception/, in any environment with numpy, scipy and PyYAML plus the simulators of the backends that are not served by a worker:
  python scripts/sim_comparison/mujoco_fit.py --pilot      # three throws, left camera: start, direction, end error by eye (record -> numbers.json 'pilot')
  python scripts/sim_comparison/mujoco_fit.py --validate   # every backend against known answers and against the others, before any fit (validation.json)
  python scripts/sim_comparison/mujoco_fit.py --all        # fits (search end point, and fine cost scan with a smooth fit), sensitivity, predictions, figures, numbers.json
  python scripts/sim_comparison/mujoco_fit.py --isaac-sensitivity   # after --all with Isaac Sim: the white paper fits with other PhysX settings (isaac_sensitivity.json)
  python scripts/sim_comparison/mujoco_fit.py --figures    # the figures again from numbers.json
ISAAC_VARIANT=<a row of PHYSX> in the environment: Isaac Sim with those PhysX settings in place of the baseline (recorded as isaac_variant).
--friction DIR: another fit folder of the layout of results/friction (configs/, observations/, fits/); --fits-only: no sensitivity, no predictions.
Pacman: inside the sia-simple container (MuJoCo 3.16, SIMPLE; no worker). Jedi: scripts/sim_comparison/run_jedi.sh --all (this script in
sim_env on the host with MuJoCo 3.16, SIMPLE as a worker in the udocker container); ISAAC=1 run_jedi.sh ... adds Isaac Sim as a worker in isaac_env.
Outputs in results/tests/sim_comparison/ (--out DIR: another folder): numbers.json, validation.json and, with N simulators, fig_friction_Nsim.png,
fig_cost_Nsim.png, fig_error_time_Nsim.png (fig_friction.png, fig_cost.png, fig_error_time.png are the figures of 2026-12-04, no longer drawn)."""
import argparse, atexit, hashlib, json, os, pickle, platform, struct, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
sys.path.insert(0, 'scripts')
import video_sysid as VS
import friction as FR

OUT = Path('results/tests/sim_comparison')
FRICTION = Path('results/friction')
WEEK8 = Path('results/tests/week8_v2/rot/pred_f5')   # SIMPLE's stored predictions (identical to results/friction/fits: same fits, same plan)
FITS = {'white_paper': {'left': 'first_pass', 'right': 'first_pass_right'}, 'cloth_run1': {'left': 'second_collection231_run1', 'right': 'second_collection231_run1_right'}}
VARIANTS = {   # MuJoCo contact settings: the baseline and the sensitivity variants (white paper only)
    'baseline': dict(cone='elliptic', condim=3, torsional=0.0, solref='0.02 1', solimp='0.9 0.95 0.001 0.5 2'),
    'pyramidal_cone': dict(cone='pyramidal', condim=3, torsional=0.0, solref='0.02 1', solimp='0.9 0.95 0.001 0.5 2'),
    'condim4_torsional_0.005': dict(cone='elliptic', condim=4, torsional=0.005, solref='0.02 1', solimp='0.9 0.95 0.001 0.5 2'),
    'stiffer_contact': dict(cone='elliptic', condim=3, torsional=0.0, solref='0.005 1', solimp='0.99 0.999 0.001 0.5 2')}
PHYSX = {   # PhysX settings of the Isaac Sim backend: the baseline (Isaac Sim's solver and iteration defaults; contact offset per shape) and the sensitivity variants
    'baseline': dict(solver='TGS', position_iterations=16, velocity_iterations=1, contact_offset_m=0.001, rest_offset_m=0.0),
    'pgs_solver': dict(solver='PGS', position_iterations=16, velocity_iterations=1, contact_offset_m=0.001, rest_offset_m=0.0),
    'iterations_64': dict(solver='TGS', position_iterations=64, velocity_iterations=1, contact_offset_m=0.001, rest_offset_m=0.0),
    'contact_offset_0.02': dict(solver='TGS', position_iterations=16, velocity_iterations=1, contact_offset_m=0.02, rest_offset_m=0.0)}
_models, _isaac = {}, {}


# --------------------------------------------------------------------------------------------------------------------- MuJoCo in the video_sysid interface
def mj_model(cfg, mu, variant):
    import mujoco   # here, not at the top: the worker of another backend runs without MuJoCo
    key = (variant, round(float(mu), 9), float(cfg['dt']), float(cfg['gravity_m_s2']), tuple(cfg['box']['dimensions_m']), float(cfg['box']['mass_kg']))
    if key not in _models:
        v, (lx, ly, lz) = VARIANTS[variant], cfg['box']['dimensions_m']
        xml = f'''<mujoco>
  <option timestep="{cfg['dt']}" gravity="0 0 {-cfg['gravity_m_s2']}" integrator="implicitfast" solver="Newton" cone="{v['cone']}"/>
  <default><geom condim="{v['condim']}" friction="{mu} {v['torsional']} 0" solref="{v['solref']}" solimp="{v['solimp']}"/></default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.01"/>
    <body name="box" pos="0 0 0.1"><freejoint name="box"/><geom name="box" type="box" size="{lx / 2} {ly / 2} {lz / 2}" mass="{cfg['box']['mass_kg']}"/></body>
  </worldbody>
</mujoco>'''
        _models[key] = mujoco.MjModel.from_xml_string(xml)
    return _models[key]


def mj_rollout(cfg, friction, state, duration, velocities=False, variant='baseline'):
    """MuJoCo stepping of one throw from a world (table-frame) start state, the same steps and sampling as video_sysid.rollout: (times, q[N,7] with
    xyzw quaternions; with velocities the world-frame linear and angular velocity per step)."""
    import mujoco
    model = mj_model(cfg, friction, variant)
    data = mujoco.MjData(model)
    q = np.asarray(state['quaternion'], float)
    R = Rotation.from_quat(q).as_matrix()
    data.qpos[:3] = state['position']
    data.qpos[3:7] = q[[3, 0, 1, 2]]   # MuJoCo quaternion order w, x, y, z
    data.qvel[:3] = state['linear_velocity']            # free joint: linear velocity in the world frame
    data.qvel[3:6] = R.T @ np.asarray(state['angular_velocity'], float)   # angular velocity in the body frame
    mujoco.mj_forward(model, data)
    dt = float(cfg['dt'])
    steps = int(np.ceil(duration / dt)) + 1
    qs, vb = np.empty((steps + 1, 7)), np.empty((steps + 1, 6))
    qs[0, :3], qs[0, 3:7], vb[0] = data.qpos[:3], data.qpos[[4, 5, 6, 3]], data.qvel[:6]
    for k in range(steps):
        mujoco.mj_step(model, data)
        qs[k + 1, :3], qs[k + 1, 3:7], vb[k + 1] = data.qpos[:3], data.qpos[[4, 5, 6, 3]], data.qvel[:6]
    times = np.arange(steps + 1) * dt
    if not velocities:
        return times, qs
    Rw = Rotation.from_quat(qs[:, 3:7]).as_matrix()
    return times, qs, np.c_[vb[:, :3], np.einsum('nij,nj->ni', Rw, vb[:, 3:])]


# --------------------------------------------------------------------------------------------------------------------- Isaac Sim (PhysX) in the same interface
def isaac_scene(cfg, variant):
    """Isaac Sim, started once in this process (headless, never rendered), holding the scene of cfg with the PhysX settings PHYSX[variant]. The
    prims are written here from the USD physics schemas and not through Isaac Sim's object classes (their cuboid authors a 0.1 m contact offset
    and a torsional contact patch, their ground plane a second collider without the material): a unit Cube scaled to the edge lengths (a PhysX
    box geometry) as a rigid body with mass, centre of mass and inertia set explicitly; an infinite Plane at z = 0 as the static table; one
    contact material bound to both (static = dynamic friction, combine mode average, no restitution); CPU dynamics, no damping, no sleeping, no
    torsional patch, the fit config's time step as one PhysX step. The settings are written to the stage, the simulation is (re)started, and
    what the stage and PhysX then hold is read back and checked ('settings': the record describe() returns)."""
    key = (variant, tuple(float(v) for v in cfg['box']['dimensions_m']), float(cfg['box']['mass_kg']), float(cfg['dt']), float(cfg['gravity_m_s2']))
    S = _isaac
    if S.get('key') == key:
        return S
    t0 = time.time()
    if 'app' not in S:
        sys.argv = sys.argv[:1]   # Isaac Sim reads the command line too
        from isaacsim import SimulationApp   # here and never at the top: Isaac Sim takes over the process it starts in (a worker, started through isaac_run.sh)
        S['app'] = SimulationApp({'headless': True, 'limit_cpu_threads': int(os.environ.get('ISAAC_THREADS', 32))})   # 32 = Isaac Sim's own limit of its task and TBB threads; they wait busily between the steps
        atexit.register(S['app'].close)
        S['start_seconds'] = round(time.time() - t0, 1)
    import carb, isaacsim, omni.kit.app, omni.physics.tensors
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    from isaacsim.core.api import World
    (_, (lx, ly, lz), m, dt, g), P = key, PHYSX[variant]
    inertia = [m / 12 * (b * b + c * c) for b, c in ((ly, lz), (lx, lz), (lx, ly))]
    if 'world' not in S:
        S['world'] = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.0, backend='numpy', device='cpu')
        stage = S['world'].stage
        S['material'] = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(stage, '/World/contact').GetPrim())
        plane = UsdGeom.Plane.Define(stage, '/World/table')
        plane.CreateAxisAttr('Z')
        cube = UsdGeom.Cube.Define(stage, '/World/box')
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
        cube.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
        S['scale'] = cube.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        for prim in (cube.GetPrim(), plane.GetPrim()):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(S['material'].GetPrim()), UsdShade.Tokens.weakerThanDescendants, 'physics')
    else:   # other settings in the same process: stop, write them, start again
        S['world'].stop()
        S['world'].set_simulation_dt(physics_dt=dt, rendering_dt=dt)
    world, stage = S['world'], S['world'].stage
    box, table, contact = stage.GetPrimAtPath('/World/box'), stage.GetPrimAtPath('/World/table'), S['material'].GetPrim()
    S['scale'].Set(Gf.Vec3d(lx, ly, lz))
    pc = world.get_physics_context()
    pc.set_gravity(-g); pc.set_solver_type(P['solver']); pc.enable_gpu_dynamics(False); pc.set_broadphase_type('SAP'); pc.enable_ccd(False); pc.enable_stablization(False)
    pc.set_physx_update_transformations_settings(update_to_usd=False, update_velocities_to_usd=False)   # the states are read from PhysX itself, never through the stage
    S['material'].CreateRestitutionAttr().Set(0.0)
    pm = PhysxSchema.PhysxMaterialAPI.Apply(contact)
    pm.CreateFrictionCombineModeAttr().Set('average'); pm.CreateRestitutionCombineModeAttr().Set('average')
    ma = UsdPhysics.MassAPI.Apply(box)
    ma.CreateMassAttr().Set(m); ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(0, 0, 0)); ma.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*inertia)); ma.CreatePrincipalAxesAttr().Set(Gf.Quatf(1, 0, 0, 0))
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(box)
    for name, value in dict(LinearDamping=0.0, AngularDamping=0.0, SleepThreshold=0.0, StabilizationThreshold=0.0, SolverPositionIterationCount=P['position_iterations'],
                            SolverVelocityIterationCount=P['velocity_iterations'], EnableCCD=False, EnableSpeculativeCCD=False, EnableGyroscopicForces=True, DisableGravity=False).items():
        getattr(rb, f'Create{name}Attr')().Set(value)
    for prim in (box, table):   # PhysX makes contact points below the sum of the two shapes' contact offsets
        co = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        co.CreateContactOffsetAttr().Set(P['contact_offset_m']); co.CreateRestOffsetAttr().Set(P['rest_offset_m'])
        co.CreateTorsionalPatchRadiusAttr().Set(0.0); co.CreateMinTorsionalPatchRadiusAttr().Set(0.0)
    world.reset()
    if not world.is_playing():
        raise RuntimeError('Isaac Sim did not start the simulation')
    S['sim_view'] = omni.physics.tensors.create_simulation_view('numpy')
    S['view'] = view = S['sim_view'].create_rigid_body_view('/World/box')
    mass, I, com = float(view.get_masses()[0, 0]), view.get_inertias()[0].reshape(3, 3).astype(float), view.get_coms()[0].astype(float)
    offsets = [float(view.get_contact_offsets()[0, 0]), float(view.get_rest_offsets()[0, 0])]
    if (view.count != 1 or view.get_contact_offsets().shape != (1, 1) or abs(mass - m) > 1e-6 * m or not np.allclose(I, np.diag(inertia), rtol=1e-5, atol=1e-11)
            or not np.allclose(com[:3], 0, atol=1e-7) or not np.allclose(offsets, [P['contact_offset_m'], P['rest_offset_m']], rtol=1e-6, atol=1e-9)):
        raise RuntimeError(f'PhysX holds {view.count} box(es) with {view.get_contact_offsets().shape[1]} shape(s), mass {mass}, inertia {I.tolist()}, centre of mass {com.tolist()} and '
                           f'contact / rest offset {offsets}, not one box with one shape, {m}, {inertia}, 0 and {P["contact_offset_m"]} / {P["rest_offset_m"]}')

    def plain(v):   # a USD value as plain Python
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float):
            return v if np.isfinite(v) else str(v)
        if hasattr(v, 'GetImaginary'):
            return [float(v.GetReal()), *(float(x) for x in v.GetImaginary())]
        try:
            return [plain(x) for x in v]
        except TypeError:
            return str(v)

    def attributes(prim, also=()):   # the physics attributes of a prim: the ones written here or by Isaac Sim, and the ones left at the schema's default
        keep = [a for a in prim.GetAttributes() if a.GetName().startswith(('physics:', 'physx')) and not a.GetName().startswith('physxScene:gpu') or a.GetName() in also]
        return dict(authored={a.GetName(): plain(a.Get()) for a in keep if a.HasAuthoredValue()}, schema_default={a.GetName(): plain(a.Get()) for a in keep if not a.HasAuthoredValue()})

    bound = lambda prim: [str(t) for t in prim.GetRelationship('material:binding:physics').GetTargets()]
    direction, magnitude = pc.get_gravity()
    S['settings'] = dict(
        isaac_sim=(Path(isaacsim.__file__).parent / 'VERSION').read_text().strip(), omni_physx=omni.kit.app.get_app().get_extension_manager().get_enabled_extension_id('omni.physx'),
        variant=variant, requested=dict(P), start_seconds=S['start_seconds'], setup_seconds=round(time.time() - t0, 1),
        precision='PhysX computes in single precision; the series are its values as float64', physx_threads_setting=carb.settings.get_settings().get('/persistent/physics/numThreads'),
        processors_allowed=len(os.sched_getaffinity(0)), task_threads_setting=carb.settings.get_settings().get('/plugins/carb.tasking.plugin/threadCount'),
        tbb_threads_setting=carb.settings.get_settings().get('/plugins/omni.tbb.globalcontrol/maxThreadCount'),
        stepping='one world.step(render=False) = one PhysX step of the time step per returned row; never rendered; before every throw the box is held 5 m above the table for one step',
        scene=dict(attributes(pc.get_current_physics_scene_prim()), gravity_direction=[float(v) for v in direction], gravity_m_s2=float(magnitude), physics_dt=float(world.get_physics_dt())),
        box=dict(attributes(box, ('size', 'xformOp:scale')), prim=box.GetTypeName(), contact_material=bound(box),
                 read_back_from_physx=dict(mass_kg=mass, inertia_kg_m2=np.diag(I).tolist(), inertia_off_diagonal_largest=float(np.abs(I - np.diag(np.diag(I))).max()),
                                           centre_of_mass_m=com[:3].tolist(), contact_offset_m=offsets[0], rest_offset_m=offsets[1], shapes=int(view.get_contact_offsets().shape[1]))),
        table=dict(attributes(table, ('axis',)), prim=table.GetTypeName(), contact_material=bound(table)),
        material=dict(attributes(contact), friction='static = dynamic = the friction of the call; read back from PhysX for the box shape after every change'))
    S['key'], S['friction'] = key, None
    return S


def isaac_rollout(cfg, friction, state, duration, velocities=False, variant='baseline'):
    """PhysX stepping of one throw from a world (table-frame) start state, the same steps and sampling as video_sysid.rollout. A fresh state
    per throw: the box is first held far above the table for one step, so that PhysX keeps no contact points or friction anchors of the throw
    before, then set to the start state through the tensor interface (position + xyzw quaternion; linear velocity of the centre of mass +
    angular velocity, both along the world axes, rad/s). Row 0 is that state as PhysX holds it (single precision)."""
    S = isaac_scene(cfg, variant)
    world, view, one = S['world'], S['view'], np.zeros(1, np.uint32)
    if S['friction'] != friction:
        S['material'].CreateStaticFrictionAttr().Set(float(friction)); S['material'].CreateDynamicFrictionAttr().Set(float(friction))
    view.set_transforms(np.array([[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0]]), one)
    view.set_velocities(np.zeros((1, 6)), one)
    world.step(render=False)
    if S['friction'] != friction:   # the new friction must have reached PhysX with that step
        got = view.get_material_properties()[0, 0]
        if not np.allclose(got[:2], friction, rtol=1e-6, atol=0) or got[2] != 0:
            raise RuntimeError(f'PhysX holds static friction, dynamic friction and restitution {got.tolist()} for the box, not {friction}, {friction}, 0')
        S['friction'] = friction
    view.set_transforms(np.r_[state['position'], state['quaternion']][None], one)
    view.set_velocities(np.r_[state['linear_velocity'], state['angular_velocity']][None], one)
    dt = float(cfg['dt'])
    steps = int(np.ceil(duration / dt)) + 1
    qs, vs = np.empty((steps + 1, 7)), np.empty((steps + 1, 6))
    qs[0], vs[0] = view.get_transforms()[0], view.get_velocities()[0]
    for k in range(steps):
        world.step(render=False)
        qs[k + 1], vs[k + 1] = view.get_transforms()[0], view.get_velocities()[0]
    times = np.arange(steps + 1) * dt
    return (times, qs, vs) if velocities else (times, qs)


# --------------------------------------------------------------------------------------------------------------------- simulator backends
# What a backend models (the MuJoCo one above is the pattern; SIMPLE's is scripts/video_sysid.py make_box_simulator): one rigid box of
# cfg['box']['dimensions_m'] (full edge lengths along its own x, y, z) and cfg['box']['mass_kg'], uniform density (centre of mass at the
# centre, inertia m/12 (b^2 + c^2) per axis), free in space, on the fixed infinite plane z = 0 of the table frame with gravity
# cfg['gravity_m_s2'] along -z; Coulomb sliding friction `friction` in the box-table contact and nothing else (no torsional or rolling
# friction, no restitution, no damping); fixed time step cfg['dt'].
def simple_backend(cfg, friction, starts, durations, velocities=False):
    """SIMPLE: scripts/video_sysid.py rollout, one throw after the other."""
    return [VS.rollout(cfg, friction, st, dur, velocities) for st, dur in zip(starts, durations)]


def mujoco_backend(cfg, friction, starts, durations, velocities=False, variant='baseline'):
    """MuJoCo: mj_rollout, one throw after the other; variant = the contact settings (VARIANTS)."""
    return [mj_rollout(cfg, friction, st, dur, velocities, variant) for st, dur in zip(starts, durations)]


def isaac_backend(cfg, friction, starts, durations, velocities=False, variant='baseline'):
    """Isaac Sim (PhysX): isaac_rollout, one throw after the other in the one Isaac Sim process of this worker; variant = the PhysX settings (PHYSX)."""
    return [isaac_rollout(cfg, friction, st, dur, velocities, variant) for st, dur in zip(starts, durations)]


def isaac_describe(cfg, variant='baseline'):
    return isaac_scene(cfg, variant)['settings']


# A further simulator: one more function of this signature, registered here (and named in LABEL, COLOR, MARKER for the figures). The validation,
# the fits, the predictions, the error curves and the figures then carry it; the pilot names simple and mujoco, and each sensitivity its own simulator.
BACKENDS = {'simple': simple_backend, 'mujoco': mujoco_backend, 'isaac': isaac_backend}
WORKER_ONLY = ('isaac',)   # these run only as a worker (Isaac Sim takes over the process it starts in) and are part of a run when SIM_WORKER_<NAME> is set
DESCRIBE = {'isaac': isaac_describe}   # backends that keep a record of their settings, as set and as read back from the simulator
# ISAAC_VARIANT=<a row of PHYSX>: the Isaac Sim of this run with those settings wherever no variant is named (the record: isaac_variant)
OPTIONS = {'isaac': dict(variant=os.environ['ISAAC_VARIANT'])} if os.environ.get('ISAAC_VARIANT') else {}


def simulate(backend, cfg, friction, starts, durations, velocities=False, **options):
    """The one simulator interface of this script: friction and one start state per throw in, one simulated pose series per throw out.
      backend    a name of BACKENDS
      cfg        the fit config (video_sysid.load_config); a backend reads box.dimensions_m, box.mass_kg, gravity_m_s2 and dt from it
      friction   the friction coefficient of the box-table contact (the one fitted parameter)
      starts     per throw a dict in the table frame (z up, table surface z = 0; m, s, rad): position (3, the box centre), quaternion (4, xyzw, box
                 axes in the table frame), linear_velocity (3, of the centre) and angular_velocity (3), both along the table axes. The lowest corner
                 is at or above the table (measured_start lifts a start that lies below it)
      durations  per throw the time to simulate (s)
      options    backend-specific keywords (MuJoCo, Isaac Sim: variant)
    Returns per throw (times, q): times[N] = k dt for k = 0 .. ceil(duration / dt) + 1, row 0 the start state and one row per step after it;
    q[N, 7] = position and xyzw quaternion of the box centre in the table frame. With velocities=True (times, q, v), v[N, 6] = the linear and
    the angular velocity per row along the table axes. The same arguments must give the same series (the search compares costs), and no
    state may pass from one call or throw to the next.
    A backend named in REMOTE is asked in its worker; the others are called here."""
    options = {**OPTIONS.get(backend, {}), **options}
    if backend in REMOTE:
        return REMOTE[backend].simulate(cfg, friction, starts, durations, velocities, options)
    return BACKENDS[backend](cfg, friction, starts, durations, velocities, **options)


def describe(backend, cfg, **options):
    """The settings record of a backend for cfg (DESCRIBE; None for a backend without one), from its worker if it has one."""
    options = {**OPTIONS.get(backend, {}), **options}
    if backend in REMOTE:
        return REMOTE[backend].ask('describe', own(cfg), options)
    return DESCRIBE[backend](cfg, **options) if backend in DESCRIBE else None


def own(cfg):
    """A fit config without the _dir / _path video_sysid.load_config adds (what a worker is sent)."""
    return {k: v for k, v in cfg.items() if not k.startswith('_')}


def environment(backend):
    """The process that runs a backend: machine, Python, numpy, scipy, the BLAS kernel choice (OPENBLAS_CORETYPE; None = by the CPU) and the
    simulator's own modules; differences between two machines' numbers start here."""
    modules = dict(simple=('simple', 'pinocchio', 'coal'), mujoco=('mujoco',)).get(backend, ())   # Isaac Sim: its versions are in its settings record
    rev = Path('/opt/simple-build/source-revisions.txt')   # the SIMPLE image's record of the pinocchio and SIMPLE commits it was built from (Dockerfile)
    return dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, openblas_coretype=os.environ.get('OPENBLAS_CORETYPE'),
                **{m: __import__(m).__version__ for m in modules},
                **(dict(source_revisions=dict(line.split() for line in rev.read_text().splitlines() if line.strip())) if backend == 'simple' and rev.exists() else {}))


# A backend whose simulator lives in another Python environment (Jedi: SIMPLE in its udocker container, this script and MuJoCo on the host) is
# served by a worker: this script started in that environment with --serve NAME, by the command in the environment variable SIM_WORKER_<NAME>.
# Requests ('simulate' or 'describe' and their arguments) and replies are length-prefixed pickles of plain Python on the worker's stdin / stdout,
# arrays as their raw float64 bytes (bit-exact, and the two environments need not share a numpy version).
READY = b'SIM-WORKER-READY\n'


def pack(x):
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x, float)
        return ('array', a.shape, a.tobytes())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: pack(v) for k, v in x.items()}
    return [pack(v) for v in x] if isinstance(x, (list, tuple)) else x


def unpack(x):
    if isinstance(x, tuple):   # only arrays travel as tuples (pack turns every other tuple into a list)
        return np.frombuffer(x[2]).reshape(x[1]).copy()
    if isinstance(x, dict):
        return {k: unpack(v) for k, v in x.items()}
    return [unpack(v) for v in x] if isinstance(x, list) else x


def send(f, obj):
    b = pickle.dumps(pack(obj), protocol=4)
    f.write(struct.pack('>Q', len(b)) + b)
    f.flush()


def receive(f):
    head = f.read(8)
    return unpack(pickle.loads(f.read(struct.unpack('>Q', head)[0]))) if len(head) == 8 else None


class Worker:
    """The asking side of a remote backend: starts `command` at the first request and ends it with this process."""
    def __init__(self, backend, command):
        self.backend, self.command, self.proc, self.environment = backend, command, None, None

    def start(self):
        if self.proc is None:
            self.proc = subprocess.Popen(self.command, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            atexit.register(self.stop)
            while True:   # whatever the launcher prints before the worker answers goes to stderr
                line = self.proc.stdout.readline()
                if line.endswith(READY):
                    break
                if not line:
                    raise RuntimeError(f'the {self.backend} worker did not start: {self.command}')
                sys.stderr.write(line.decode(errors='replace'))
            self.environment = receive(self.proc.stdout)
        return self

    def ask(self, *request):
        self.start()
        send(self.proc.stdin, list(request))
        reply = receive(self.proc.stdout)
        if reply is None or not reply[0]:
            raise RuntimeError(f'the {self.backend} worker failed: {reply[1] if reply else "it ended without a reply"}')
        return reply[1]

    def simulate(self, cfg, friction, starts, durations, velocities, options):
        return [tuple(series) for series in self.ask('simulate', own(cfg), friction, starts, durations, velocities, options)]

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:   # a simulator that does not come down by itself
                self.proc.kill()


REMOTE = {name: Worker(name, os.environ[f'SIM_WORKER_{name.upper()}']) for name in BACKENDS if os.environ.get(f'SIM_WORKER_{name.upper()}')}


def serve(backend):
    """The answering side (--serve NAME, in the environment that has the simulator): requests from stdin until it closes. The requests and
    the replies keep the original stdin and stdout to themselves: anything else this process (the simulator) prints goes to stderr, and its
    stdin is empty."""
    out, requests = os.fdopen(os.dup(1), 'wb'), os.fdopen(os.dup(0), 'rb')
    os.dup2(2, 1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    out.write(READY)
    send(out, environment(backend))
    for what, *args in iter(lambda: receive(requests), None):
        try:
            if what == 'simulate':
                cfg, friction, starts, durations, velocities, options = args
                send(out, [True, BACKENDS[backend](cfg, friction, starts, durations, velocities, **options)])
            else:   # 'describe'
                send(out, [True, DESCRIBE[backend](args[0], **args[1]) if backend in DESCRIBE else None])
        except Exception:
            send(out, [False, traceback.format_exc()])


def shim(backend='mujoco', **options):
    """The video_sysid interface scripts/friction.py predictions / measured_start / cd_start / simulate use, with `backend` as the simulator
    (rollout: one throw, video_sysid's signature; rollouts: every throw in one backend call)."""
    return SimpleNamespace(load_config=VS.load_config, load_throws=VS.load_throws, initial_guess=VS.initial_guess, lowest_vertex_z=VS.lowest_vertex_z,
                           sample=VS.sample, Rotation=Rotation,
                           rollout=lambda cfg, mu, st, dur, velocities=False: simulate(backend, cfg, mu, [st], [dur], velocities, **options)[0],
                           rollouts=lambda cfg, mu, sts, durs, velocities=False: simulate(backend, cfg, mu, sts, durs, velocities, **options))


SIMS = {name: shim(name) for name in BACKENDS if name in REMOTE or name not in WORKER_ONLY}   # the simulators of this run


# --------------------------------------------------------------------------------------------------------------------- the scalar friction fit
def heading(q):
    R = Rotation.from_quat(q).as_matrix()
    return np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))


def throw_residuals(V, cfg, th, st, mu, series=None):
    """Per observed row: the whitened position and rotation residuals of one throw simulated from the start state st with friction mu (series:
    its simulated series, when already made), and the sampled simulated series (for the per-coordinate errors)."""
    w = cfg['observation_weights']
    times, qs = series or V.rollout(cfg, mu, st, th['times'][-1])
    if not np.isfinite(qs).all():
        return None
    p, R = V.sample(times, qs, th['times'])
    dp = (p - th['positions']) / w['position_m']
    dr = (R.inv() * Rotation.from_quat(th['quaternions'])).as_rotvec() / w['rotation_rad']
    return dict(dp=dp, dr=dr, p=p, q=R.as_quat())


def whitened_cost(V, cfg, throws, starts, mu):
    """0.5 * sum of the squared whitened residuals over every row of every throw (optimizers.py's cost of the EKI fit); the throws are
    simulated in one backend call."""
    total = 0.0
    for th, st, series in zip(throws, starts, V.rollouts(cfg, mu, starts, [th['times'][-1] for th in throws])):
        r = throw_residuals(V, cfg, th, st, mu, series)
        if r is None:
            return float('inf')
        total += float(np.sum(r['dp'] ** 2) + np.sum(r['dr'] ** 2))
    return 0.5 * total


def scalar_fit(V, cfg, throws, starts):
    """The bounded scalar search of scripts/friction.py one_parameter_fit on the whitened cost: a 20-point grid on the friction bounds, then a
    bounded minimisation within +-0.06 of the best grid point (xatol 1e-3)."""
    lo, hi = cfg['friction']['bounds']
    grid = np.linspace(lo, hi, 20)
    costs = [whitened_cost(V, cfg, throws, starts, m) for m in grid]
    m0 = float(grid[int(np.argmin(costs))])
    f = lambda m: whitened_cost(V, cfg, throws, starts, m)
    r = minimize_scalar(f, bounds=(max(lo, m0 - 0.06), min(hi, m0 + 0.06)), method='bounded', options=dict(xatol=1e-3))
    per = []
    for th, st in zip(throws, starts):
        q = throw_residuals(V, cfg, th, st, float(r.x))
        per.append(dict(throw=th['name'], rows=len(th['times']), rms_position_mm=round(float(np.sqrt(np.mean(np.sum((q['dp'] * cfg['observation_weights']['position_m']) ** 2, 1)))) * 1000, 2),
                        rms_rotation_deg=round(float(np.degrees(np.sqrt(np.mean(np.sum((q['dr'] * cfg['observation_weights']['rotation_rad']) ** 2, 1))))), 2)))
    return dict(friction=round(float(r.x), 6), cost=round(float(r.fun), 4), evaluations=int(r.nfev) + len(grid), grid=[round(float(g), 4) for g in grid],
                grid_cost=[round(float(c), 3) for c in costs], throws=len(throws), median_rms_position_mm=round(float(np.median([p['rms_position_mm'] for p in per])), 2),
                median_rms_rotation_deg=round(float(np.median([p['rms_rotation_deg'] for p in per])), 2), per_throw=per)


SCAN = dict(half_width=0.02, step=0.0005)   # the fine scan: the cost on this friction grid around the end point of the search


def smooth_minimum(friction, cost, degree, robust=False, draws=500):
    """The minimum of a polynomial of `degree` fitted to the points of a cost scan: by least squares or, robust, with the points that lie off the
    curve of the majority weighted down to nothing (Tukey's biweight on the residuals, scale 1.4826 x their median absolute deviation, iterated
    from the least-squares fit), so that a stretch of the scan on which the cost has jumped to another branch leaves the fit of the main branch
    alone. sd_bootstrap = what the roughness of the scan does to that minimum: its standard deviation over `draws` fits with the residuals of
    the points used drawn again at random (the same draws every time)."""
    friction, cost = np.asarray(friction, float), np.asarray(cost, float)
    origin = float(friction.mean())
    x = friction - origin

    def fit(y):
        c, w = np.polyfit(x, y, degree), np.ones(len(x))
        for _ in range(30 if robust else 0):
            r = y - np.polyval(c, x)
            scale = 4.685 * max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-4 * float(np.median(y)))
            w = np.where(np.abs(r) < scale, (1 - (r / scale) ** 2) ** 2, 0.0)
            if np.count_nonzero(w > 0.05) < degree + 3:
                return np.polyfit(x, y, degree), np.ones(len(x))
            c, before = np.polyfit(x, y, degree, w=np.sqrt(w)), c
            if np.allclose(c, before, rtol=1e-9, atol=0):
                break
        return c, w

    def lowest(c):
        inside = [float(r.real) for r in np.roots(np.polyder(c)) if abs(r.imag) < 1e-9 and x[0] <= r.real <= x[-1] and np.polyval(np.polyder(c, 2), r.real) > 0]
        return min(inside or [float(x[0]), float(x[-1])], key=lambda r: float(np.polyval(c, r))), bool(inside)

    c, w = fit(cost)
    used, model = w > 0.05, np.polyval(c, x)
    at, interior = lowest(c)
    rng, again = np.random.default_rng(0), []
    for _ in range(draws):
        y = cost.copy()
        y[used] = model[used] + rng.choice((cost - model)[used], int(used.sum()))
        again.append(lowest(fit(y)[0])[0])
    return dict(friction=round(origin + at, 6), cost=round(float(np.polyval(c, at)), 4), sd_bootstrap=round(float(np.std(again)), 6), interior=interior, degree=degree, robust=robust,
                points=len(x), points_used=int(used.sum()), rms_about_fit_pct=round(100 * float(np.sqrt(np.mean((cost - model)[used] ** 2)) / np.polyval(c, at)), 3), origin=origin,
                coefficients=[float(v) for v in c])


def fine_scan(V, cfg, throws, starts, centre):
    """The cost on a fine friction grid around `centre` (the multiples of SCAN's step within +-half_width) and the minimum of a smooth fit through
    it: a robust cubic over the whole window (smooth) and, to see what the form of the fit does, the least-squares cubic (least_squares) and a
    least-squares parabola over the central half of the window (parabola_central). The window moves once, to the minimum of the smooth fit, if
    that lies in its outer quarter; the costs computed before are used again."""
    half, step = SCAN['half_width'], SCAN['step']
    (lo, hi), done, n = cfg['friction']['bounds'], {}, round(half / step)
    for move in range(2):
        k0 = round(centre / step)
        ks = [k for k in range(k0 - n, k0 + n + 1) if lo <= k * step <= hi]
        for k in ks:
            if k not in done:
                done[k] = whitened_cost(V, cfg, throws, starts, round(k * step, 6))
        mus, costs = np.array([round(k * step, 6) for k in ks]), np.array([done[k] for k in ks])
        smooth = smooth_minimum(mus, costs, 3, robust=True)
        if abs(smooth['friction'] - k0 * step) <= 0.75 * half:
            break
        centre = smooth['friction']
    central = np.abs(mus - smooth['friction']) <= half / 2 + 1e-9
    d, i = np.abs(np.diff(costs)), int(np.argmin(costs))
    return dict(centre=round(k0 * step, 6), half_width=half, step=step, moved=bool(move), evaluations=len(done), friction=[float(v) for v in mus], cost=[round(float(c), 4) for c in costs],
                smooth=smooth, least_squares=smooth_minimum(mus, costs, 3), parabola_central=smooth_minimum(mus[central], costs[central], 2), lowest_point=dict(friction=float(mus[i]), cost=round(float(costs[i]), 4)),
                neighbour_step_median_pct=round(100 * float(np.median(d) / costs.min()), 3), neighbour_step_max_pct=round(100 * float(d.max() / costs.min()), 3))


def load_fit(name):
    cfg = VS.load_config(str(FRICTION / 'configs' / f'{name}_eki.yaml'))
    throws = VS.load_throws(cfg)
    starts = [FR.measured_start(VS, cfg, th)[0] for th in throws]   # the same start state for both simulators (observed first pose + local-fit velocities, lifted out of the table)
    return cfg, throws, starts


def eki_reference(name):
    s = json.load(open(FRICTION / 'fits' / name / 'eki' / 'summary.json'))
    return dict(friction=s['friction'], cost=round(float(s['cost']), 4), throws=len(s['throws']), note='the stored EKI fit: friction and 12 start coordinates per throw fitted together; its cost is not comparable with the scalar fits, whose start states are the measured ones')


# --------------------------------------------------------------------------------------------------------------------- pilot
def pilot():
    """Three throws of the white paper, left camera, at the stored EKI friction: both simulators from the same start state, printed to check by
    eye (start, direction, end error, the first 50 ms); the same numbers returned as a record (numbers.json 'pilot')."""
    cfg, throws, starts = load_fit('first_pass')
    mu = eki_reference('first_pass')['friction']
    print(f'PILOT white paper, left camera, first three throws, friction {mu:.4f} (the stored SIMPLE EKI value), both simulators from the same start state')
    rec = dict(settings='white paper (first_pass), left camera, the first three throws, friction = the stored SIMPLE EKI value, both simulators from the same measured start state; '
                        'errors = simulated minus observed at the last observed row (table frame, mm / deg); first_50ms = SIMPLE minus MuJoCo after 50 ms from the start state',
               friction=mu, throws={})
    for th, st in list(zip(throws, starts))[:3]:
        print(f'\n{th["name"]}: {len(th["times"])} rows, {th["times"][-1]:.3f} s; observed start {np.round(th["positions"][0] * 1000, 1)} mm, heading {heading(th["quaternions"][0]):+.1f} deg; '
              f'start state used: position {np.round(st["position"] * 1000, 1)} mm (lifted {1000 * (st["position"][2] - th["positions"][0][2]):.2f} mm), v0 {np.round(st["linear_velocity"], 3)} m/s, w0 {np.round(st["angular_velocity"], 2)} rad/s')
        obs_d = th['positions'][-1] - th['positions'][0]
        print(f'  observed end {np.round(th["positions"][-1] * 1000, 1)} mm, travelled {np.round(obs_d[:2] * 1000, 1)} mm, heading at the end {heading(th["quaternions"][-1]):+.1f} deg')
        e = rec['throws'][th['name']] = dict(rows=len(th['times']), duration_s=round(float(th['times'][-1]), 3), lifted_mm=round(1000 * float(st['position'][2] - th['positions'][0][2]), 3),
                                             start_speed_m_s=round(float(np.linalg.norm(st['linear_velocity'][:2])), 3), observed_travel_mm=[round(float(v), 1) for v in obs_d[:2] * 1000],
                                             observed_heading_change_deg=round(float(heading(th['quaternions'][-1]) - heading(th['quaternions'][0])), 2))
        for name, V in SIMS.items():
            r = throw_residuals(V, cfg, th, st, mu)
            sim_d = r['p'][-1] - r['p'][0]
            cosang = float(sim_d[:2] @ obs_d[:2] / max(np.linalg.norm(sim_d[:2]) * np.linalg.norm(obs_d[:2]), 1e-9))
            print(f'  {name:7s} start {np.round(r["p"][0] * 1000, 1)} mm -> end {np.round(r["p"][-1] * 1000, 1)} mm, travelled {np.round(sim_d[:2] * 1000, 1)} mm '
                  f'(direction cosine against the observed {cosang:+.3f}), heading at the end {heading(r["q"][-1]):+.1f} deg; end error x {1000 * (r["p"][-1, 0] - th["positions"][-1, 0]):+.1f} '
                  f'y {1000 * (r["p"][-1, 1] - th["positions"][-1, 1]):+.1f} z {1000 * (r["p"][-1, 2] - th["positions"][-1, 2]):+.2f} mm, heading {heading(r["q"][-1]) - heading(th["quaternions"][-1]):+.1f} deg; '
                  f'cost contribution {0.5 * float(np.sum(r["dp"] ** 2) + np.sum(r["dr"] ** 2)):.1f}')
            e[name] = dict(travel_mm=[round(float(v), 1) for v in sim_d[:2] * 1000], direction_cosine=round(cosang, 4),
                           end_error_mm=[round(float(v), 2) for v in (r['p'][-1] - th['positions'][-1]) * 1000],
                           end_heading_error_deg=round(float(heading(r['q'][-1]) - heading(th['quaternions'][-1])), 2), cost=round(0.5 * float(np.sum(r['dp'] ** 2) + np.sum(r['dr'] ** 2)), 2))
        # the two simulators over the first 50 ms from the same state (gravity, contact, the start velocity): should agree closely
        ts, qa = SIMS['simple'].rollout(cfg, mu, st, 0.05)
        tm, qb = SIMS['mujoco'].rollout(cfg, mu, st, 0.05)
        print(f'  first 50 ms, SIMPLE against MuJoCo: position difference {1000 * np.linalg.norm(qa[-1, :3] - qb[-1, :3]):.2f} mm, heading difference {heading(qa[-1, 3:]) - heading(qb[-1, 3:]):+.2f} deg')
        e['first_50ms'] = dict(position_difference_mm=round(1000 * float(np.linalg.norm(qa[-1, :3] - qb[-1, :3])), 3), heading_difference_deg=round(float(heading(qa[-1, 3:]) - heading(qb[-1, 3:])), 3))
    return rec


# --------------------------------------------------------------------------------------------------------------------- fits and sensitivity
def fits():
    out = {}
    for surface, cams in FITS.items():
        out[surface] = {}
        for cam, name in cams.items():
            cfg, throws, starts = load_fit(name)
            e = out[surface][cam] = dict(fit=name, throws=len(throws), simple_eki_reference=eki_reference(name))
            for sim, V in SIMS.items():
                t0 = time.time()
                e[sim] = scalar_fit(V, cfg, throws, starts)
                e[sim]['seconds'] = round(time.time() - t0, 1)
                t0 = time.time()
                f = e[sim]['fine_scan'] = fine_scan(V, cfg, throws, starts, e[sim]['friction'])
                f['seconds'] = round(time.time() - t0, 1)
                print(f'FIT {surface} {cam} {sim}: search end point {e[sim]["friction"]:.4f} (cost {e[sim]["cost"]:.2f}); fine scan: smooth minimum {f["smooth"]["friction"]:.4f} +- '
                      f'{f["smooth"]["sd_bootstrap"]:.4f} (cost {f["smooth"]["cost"]:.2f}, {f["smooth"]["points_used"]} of {f["smooth"]["points"]} points, rms {f["smooth"]["rms_about_fit_pct"]} %), '
                      f'least squares {f["least_squares"]["friction"]:.4f}, central parabola {f["parabola_central"]["friction"]:.4f}, lowest point {f["lowest_point"]["friction"]:.4f} '
                      f'(cost {f["lowest_point"]["cost"]:.2f}), neighbouring points differ by {f["neighbour_step_median_pct"]} % ({len(throws)} throws, {e[sim]["seconds"]} + {f["seconds"]} s)', flush=True)
    return out


def sensitivity(fit_results, sim='mujoco', variants=VARIANTS, scan=False):
    """The scalar fit of the white paper with the other contact settings of one simulator (MuJoCo: VARIANTS, Isaac Sim: PHYSX); with scan also
    the minimum of the smooth fit through the fine scan."""
    keys = ('friction', 'cost', 'median_rms_position_mm', 'median_rms_rotation_deg')
    smooth = lambda f: dict(fine_scan_friction=f['smooth']['friction'], fine_scan_sd=f['smooth']['sd_bootstrap'], fine_scan_cost=f['smooth']['cost']) if scan else {}
    out = {}
    for cam, name in FITS['white_paper'].items():
        cfg, throws, starts = load_fit(name)
        out[cam] = {'baseline': dict({k: fit_results['white_paper'][cam][sim][k] for k in keys}, **smooth(fit_results['white_paper'][cam][sim]['fine_scan']))}
        for variant in [v for v in variants if v != 'baseline']:
            V = shim(sim, variant=variant)
            r = scalar_fit(V, cfg, throws, starts)
            out[cam][variant] = dict({k: r[k] for k in keys}, **(smooth(fine_scan(V, cfg, throws, starts, r['friction'])) if scan else {}))
            print(f'SENSITIVITY white paper {cam} {sim} {variant}: {out[cam][variant]}', flush=True)
        if sim == 'mujoco':
            out[cam]['simple'] = {k: fit_results['white_paper'][cam]['simple'][k] for k in keys}
    out['_settings'] = variants
    return out


# --------------------------------------------------------------------------------------------------------------------- predictions
def end_errors(arrays, clips, kind):
    """Per throw the signed error at the last observed row of the run: x, y (table frame, mm) and heading (deg), and the error curves over time."""
    rows, curves = {}, {}
    for c in clips:
        g = lambda k: arrays.get(f'{kind}/{c}/{k}')
        if g('p_obs') is None:
            continue
        t, po, ps, qo, qs = g('times_obs'), g('p_obs'), g('p_sim_at_obs'), g('q_obs'), g('q_sim_at_obs')
        dh = np.degrees(np.unwrap(np.radians(heading(qs) - heading(qo))))
        dh = dh - dh[0]
        ex, ey = (ps[:, 0] - po[:, 0]) * 1000, (ps[:, 1] - po[:, 1]) * 1000
        d = po[-1, :2] - po[0, :2]
        u = d / max(float(np.linalg.norm(d)), 1e-9)   # the observed direction of travel over the window
        e = np.array([ex[-1], ey[-1]])
        ho = np.unwrap(np.radians(heading(qo)))
        turn = float(np.degrees(ho[-1] - ho[0]))     # the observed heading change over the window
        rows[c] = dict(x_mm=round(float(ex[-1]), 2), y_mm=round(float(ey[-1]), 2), heading_deg=round(float(dh[-1]), 2),
                       along_mm=round(float(e @ u), 2), across_mm=round(float(-e[0] * u[1] + e[1] * u[0]), 2), toward_plus_x=bool(u[0] > 0),
                       observed_turn_deg=round(turn, 2), turns_further_deg=round(float(np.sign(turn) * dh[-1]), 2))
        curves[c] = dict(t=t, x=ex, y=ey, heading=dh)
    summary = {}
    for k in ('x_mm', 'y_mm', 'heading_deg', 'along_mm', 'across_mm', 'turns_further_deg'):
        v = np.array([r[k] for r in rows.values()])
        summary[k] = dict(n=len(v), mean_signed=round(float(v.mean()), 2), mean_abs=round(float(np.abs(v).mean()), 2), median_signed=round(float(np.median(v)), 2),
                          se_of_mean=round(float(v.std(ddof=1) / np.sqrt(len(v))), 2) if len(v) > 1 else None, positive_in=int(np.sum(v > 0))) if len(v) else None
    for plus, name in ((True, 'throws_toward_plus_x'), (False, 'throws_toward_minus_x')):   # the x bias against the direction of travel
        v = np.array([r['along_mm'] for r in rows.values() if r['toward_plus_x'] == plus])
        summary[name] = dict(n=len(v), mean_along_mm=round(float(v.mean()), 2), mean_x_mm=round(float(np.mean([r['x_mm'] for r in rows.values() if r['toward_plus_x'] == plus])), 2)) if len(v) else dict(n=0)
    summary['turns_less_than_observed_in'] = int(sum(r['turns_further_deg'] < 0 for r in rows.values()))
    return summary, rows, curves


def mean_curves(curves, key, dt=0.01):
    tmax = max(c['t'][-1] for c in curves.values())
    grid = np.arange(0, tmax + dt / 2, dt)
    vals = np.full((len(curves), len(grid)), np.nan)
    for i, c in enumerate(curves.values()):
        m = grid <= c['t'][-1] + 1e-9
        vals[i, m] = np.interp(grid[m], c['t'], c[key])
    n = np.sum(np.isfinite(vals), 0)
    keep = n >= max(3, len(curves) // 2)
    signed, absolute = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    signed[keep] = np.nanmean(vals[:, keep], 0)
    absolute[keep] = np.nanmean(np.abs(vals[:, keep]), 0)
    return grid, signed, absolute


def pct_table(r):
    th = {c: v for c, v in r['stop_prediction']['throws'].items() if v.get('travel_error_pct') is not None}
    pct, mm = np.array([v['travel_error_pct'] for v in th.values()]), np.array([v['stop_along_mm'] for v in th.values()])
    ms = {c: v for c, v in r['mid_slide']['throws'].items() if v.get('travel_error_pct') is not None}
    mp, mmm = np.array([v['travel_error_pct'] for v in ms.values()]), np.array([v['stop_along_mm'] for v in ms.values()])
    return dict(stop=dict(n=len(th), mean_abs_pct=round(float(np.mean(np.abs(pct))), 2), median_pct=round(float(np.median(pct)), 2), mean_abs_mm=round(float(np.mean(np.abs(mm))), 2),
                          median_mm=round(float(np.median(mm)), 2), per_throw={c: dict(pct=v['travel_error_pct'], mm=v['stop_along_mm'], mu_others=v['mu_others']) for c, v in th.items()}),
                mid=dict(n=len(ms), mean_abs_pct=round(float(np.mean(np.abs(mp))), 2), median_pct=round(float(np.median(mp))), mean_abs_mm=round(float(np.mean(np.abs(mmm))), 2),
                         median_mm=round(float(np.median(mmm)), 2), path_rms_median_mm=round(float(np.median([v['rms_position_mm'] for v in ms.values()])), 2),
                         per_throw={c: dict(pct=v['travel_error_pct'], mm=v['stop_along_mm'], split_frame=v['split_frame']) for c, v in ms.items()}),
                not_evaluated=list(r.get('not_evaluated', {})))


def agreement(pred):
    """Do the simulators make the same error throw by throw? Per camera and pair of simulators, over the throws of the stop prediction: the
    correlation of the signed end errors of the two, their mean and largest absolute difference and the mean of second minus first (x, y and
    along the travel in mm; heading and turn in deg)."""
    out = {}
    for cam, e in pred.items():
        sims, out[cam] = [s for s in SIMS if s in e], {}
        for i, a in enumerate(sims):
            for b in sims[i + 1:]:
                ra, rb = e[a]['end_error_stop_per_throw'], e[b]['end_error_stop_per_throw']
                common = [c for c in ra if c in rb]
                d = out[cam][f'{a}|{b}'] = dict(throws=len(common))
                for k in ('x_mm', 'y_mm', 'along_mm', 'heading_deg', 'turns_further_deg'):
                    va, vb = np.array([ra[c][k] for c in common]), np.array([rb[c][k] for c in common])
                    d[k] = dict(correlation=round(float(np.corrcoef(va, vb)[0, 1]), 3), mean_abs_difference=round(float(np.abs(vb - va).mean()), 2),
                                largest_abs_difference=round(float(np.abs(vb - va).max()), 2), mean_difference=round(float((vb - va).mean()), 2), same_sign_in=int(np.sum(np.sign(va) == np.sign(vb))))
    return out


def predictions():
    plan = json.load(open(FRICTION / 'plan.json'))
    stored = json.load(open(WEEK8 / 'predictions.json'))
    out, curves_all = {}, {}
    for cam, fit in FITS['white_paper'].items():
        variant = 'corr_left' if cam == 'left' else 'corr_right'
        key = f'{fit}|{variant}'
        z = np.load(WEEK8 / f'predictions_{fit}_{variant}.npz')
        runs = [('simple_stored', stored[key], {k: z[k] for k in z.files})]   # SIMPLE's stored run, next to SIMPLE run again here like every backend
        for sim, V in SIMS.items():
            t0 = time.time()
            res, arrays = FR.predictions(V, FRICTION, fit, plan)
            print(f'PREDICT {sim} {cam}: stop {res["stop_prediction"]["summary"]}, mid {res["mid_slide"]["summary"]} ({time.time() - t0:.0f} s)', flush=True)
            runs.append((sim, res, arrays))
        e = out[cam] = {}
        for sim, r, arr in runs:
            clips = list(r['stop_prediction']['throws'])
            s_stop, rows_stop, cv_stop = end_errors(arr, clips, 'stop')
            s_mid, rows_mid, cv_mid = end_errors(arr, [c for c in r['mid_slide']['throws'] if 'travel_error_pct' in r['mid_slide']['throws'][c]], 'mid')
            e[sim] = dict(pct_table(r), end_error_stop=s_stop, end_error_mid=s_mid, end_error_stop_per_throw=rows_stop, end_error_mid_per_throw=rows_mid,
                          one_parameter_fits=r.get('one_parameter_fits'))
            curves_all[(cam, sim)] = cv_stop
    # the error curves averaged over the throws (figure 3 and numbers.json)
    series = {}
    for cam in FITS['white_paper']:
        series[cam] = {}
        for coord in ('x', 'y', 'heading'):
            d = {}
            for sim in SIMS:
                grid, signed, absolute = mean_curves(curves_all[(cam, sim)], coord)
                d['grid_s'] = [round(float(g), 3) for g in grid]
                d[f'{sim}_signed'] = [None if not np.isfinite(v) else round(float(v), 3) for v in signed]
                d[f'{sim}_abs'] = [None if not np.isfinite(v) else round(float(v), 3) for v in absolute]
            series[cam][coord] = d
    return out, series


# --------------------------------------------------------------------------------------------------------------------- validation of the backends
def state(position, rotvec=(0, 0, 0), linear=(0, 0, 0), angular=(0, 0, 0)):
    """A start state of simulate(): the box centre, its orientation as a rotation vector, the velocities along the table axes."""
    return dict(position=np.array(position, float), quaternion=Rotation.from_rotvec(np.array(rotvec, float)).as_quat(), linear_velocity=np.array(linear, float),
                angular_velocity=np.array(angular, float))


def torque_free(inertia, start, T):
    """The orientation at time T of a free rigid body with the principal inertias `inertia` that starts in `start`: Euler's equations integrated to
    a tolerance of 1e-12 (the reference of the tumbling test)."""
    from scipy.integrate import solve_ivp
    I = np.asarray(inertia, float)

    def rate(t, y):   # orientation xyzw, angular velocity along the body axes
        (qx, qy, qz, qw), w = y[:4], y[4:]
        return np.r_[0.5 * np.array([qw * w[0] + qy * w[2] - qz * w[1], qw * w[1] + qz * w[0] - qx * w[2], qw * w[2] + qx * w[1] - qy * w[0], -qx * w[0] - qy * w[1] - qz * w[2]]),
                     np.cross(I * w, w) / I]

    y0 = np.r_[start['quaternion'], Rotation.from_quat(start['quaternion']).inv().apply(start['angular_velocity'])]
    y = solve_ivp(rate, (0, T), y0, method='DOP853', rtol=1e-12, atol=1e-14).y[:, -1]
    return Rotation.from_quat(y[:4] / np.linalg.norm(y[:4]))


def planar_coulomb(mu, g, m, izz, corners, heading0, velocity, spin, T, h=2e-5):
    """Reference model of a flat box that slides and turns: its four corners carry equal parts of the weight and each has isotropic Coulomb friction
    mu (planar: the box does not tilt and the load does not shift between the corners; the friction is smoothed below 1 mm/s). Returns the times
    and the rows x, y, heading, vx, vy, spin (RK4, step h)."""
    c = np.asarray(corners, float)

    def rate(y):
        cs, sn = np.cos(y[2]), np.sin(y[2])
        r = np.c_[cs * c[:, 0] - sn * c[:, 1], sn * c[:, 0] + cs * c[:, 1]]
        v = np.c_[y[3] - y[5] * r[:, 1], y[4] + y[5] * r[:, 0]]
        F = -mu * m * g / len(c) * v / np.sqrt((v ** 2).sum(1) + 1e-6)[:, None]
        return np.array([y[3], y[4], y[5], F[:, 0].sum() / m, F[:, 1].sum() / m, (r[:, 0] * F[:, 1] - r[:, 1] * F[:, 0]).sum() / izz])

    n = int(round(T / h))
    out = np.empty((n + 1, 6))
    y = out[0] = np.array([0, 0, heading0, velocity[0], velocity[1], spin], float)
    for k in range(n):
        k1 = rate(y); k2 = rate(y + h / 2 * k1); k3 = rate(y + h / 2 * k2); k4 = rate(y + h * k3)
        y = out[k + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.arange(n + 1) * h, out


def fingerprint(series):
    """sha256 (16 hex digits) of simulated series: equal in two runs = the same numbers bit for bit."""
    return hashlib.sha256(b''.join(np.ascontiguousarray(a, float).tobytes() for one in series for a in one)).hexdigest()[:16]


def validate():
    """Every simulator of the run against known answers and against the others, before any fit: (a) free flight far above the table, (b) a flat
    slide against v0^2 / (2 mu g), (c) frame and units of the velocities by a spinning box, (d) the same input again, (e) the resistance to turning
    of a flat box that spins, or slides and spins, (f) the speed, (g) the measured start states against their mirror images; and the resting height
    on three faces. Box, mass, gravity and time step of the white paper fit of the left camera; the throws of (d), (f) and (g) are its measured start states."""
    name = FITS['white_paper']['left']
    cfg, throws, starts = load_fit(name)
    durations = [float(th['times'][-1]) for th in throws]
    g, dt, m = float(cfg['gravity_m_s2']), float(cfg['dt']), float(cfg['box']['mass_kg'])
    lx, ly, lz = (float(v) for v in cfg['box']['dimensions_m'])
    I = m / 12 * np.array([ly ** 2 + lz ** 2, lx ** 2 + lz ** 2, lx ** 2 + ly ** 2])
    rc, corners, ez = float(np.hypot(lx, ly) / 2), [(sx * lx / 2, sy * ly / 2) for sx in (1, -1) for sy in (1, -1)], np.array([0, 0, 1.0])
    run = lambda sim, mu, sts, durs, **o: simulate(sim, cfg, mu, sts, durs, True, **o)
    rot = Rotation.from_quat
    turn = lambda q: np.degrees(np.unwrap(np.radians(heading(q))))   # the heading over time, continuous
    r3 = lambda v, n=3: [round(float(x), n) for x in np.atleast_1d(v)]
    deg = lambda r: float(np.degrees(r.magnitude()))

    def stop_ms(t, speed):   # the time from which a speed stays below 1 % of its start value
        above = np.flatnonzero(np.abs(speed) >= 0.01 * abs(speed[0]))
        return round(1000 * float(t[min(above[-1] + 1, len(t) - 1)]), 1) if len(above) else 0.0

    V = dict(note='Validation of the simulator backends before any fit, all through simulate(): the same box, mass, gravity and time step as the fits. Lengths in the units of the key '
                  '(mm, um, m), angles in deg unless the key says rad. _reference / _expected / four_corner_coulomb / planar_four_corner_coulomb are the known answers or reference models.',
             run=run_record(), fit=name, box=dict(edges_m=[lx, ly, lz], mass_kg=m, inertia_kg_m2=I.tolist(), gravity_m_s2=g, dt=dt, half_diagonal_of_the_large_face_m=rc))
    S = V['start_states_of_the_fits'] = dict(note='median and largest values over the measured start states of each fit: horizontal speed (m/s), spin (rad/s, all axes and about the vertical), '
                                                  'tilt of the thin box axis against the vertical (deg), duration of the window (s)')
    for surface, cams in FITS.items():
        for cam, fit in cams.items():
            _, th2, st2 = load_fit(fit)
            q = dict(speed=[np.linalg.norm(st['linear_velocity'][:2]) for st in st2], spin=[np.linalg.norm(st['angular_velocity']) for st in st2], spin_vertical=[abs(st['angular_velocity'][2]) for st in st2],
                     tilt=[np.degrees(np.arccos(min(1.0, abs(rot(st['quaternion']).as_matrix()[2, 2])))) for st in st2], duration=[th['times'][-1] for th in th2])
            S[f'{surface}|{cam}'] = dict(throws=len(st2), **{k: dict(median=round(float(np.median(v)), 3), largest=round(float(np.max(v)), 3)) for k, v in q.items()})
    typical = (S['white_paper|left']['speed']['median'], S['white_paper|left']['spin_vertical']['median'])

    # (a) free flight: 3 m above the table (the table is there, never nearer than 1.2 m)
    T = 0.6
    fall, spin, tumble = state([0.1, -0.2, 3.0], linear=[1.2, -0.7, 2.0]), state([0, 0, 3.0], angular=[0, 0, 10.0]), state([0, 0, 3.0], rotvec=[0.3, -0.5, 0.8], angular=[6.0, 9.0, 4.0])
    A = V['a_free_flight'] = dict(note='0.6 s from 3 m above the table. Throw: start velocity 1.2, -0.7, 2.0 m/s, no spin: largest position error against p0 + v0 t - g t^2 / 2 and against the '
                                       'semi-implicit Euler steps of the same dt (velocity first, then position), largest velocity error against v0 - g t. Spin: 10 rad/s about the vertical = '
                                       'the thin (principal) box axis, error of the angle at the end. Tumble: start orientation rotvec 0.3, -0.5, 0.8, spin 6, 9, 4 rad/s along the table axes: '
                                       'orientation at the end against Euler\'s equations integrated to 1e-12 with the inertia of the fit box, change of angular momentum and rotational energy.')
    for sim in SIMS:
        (t, q1, v1), (_, q2, v2), (_, q3, v3) = run(sim, 0.36, [fall, spin, tumble], [T] * 3)
        k, line = np.arange(len(t)), fall['position'] + np.outer(t, fall['linear_velocity'])
        Rb = rot(q3[:, 3:])
        wb = Rb.inv().apply(v3[:, 3:])   # the tumble's angular velocity along the body axes
        L, E = Rb.apply(I * wb), 0.5 * np.sum(I * wb ** 2, 1)
        A[sim] = dict(position_error_against_exact_mm=round(1000 * float(np.linalg.norm(q1[:, :3] - (line - 0.5 * g * np.outer(t ** 2, ez)), axis=1).max()), 4),
                      position_error_against_semi_implicit_euler_mm=round(1000 * float(np.linalg.norm(q1[:, :3] - (line - g * dt * dt * np.outer(k * (k + 1) / 2, ez)), axis=1).max()), 4),
                      velocity_error_mm_s=round(1000 * float(np.linalg.norm(v1[:, :3] - (fall['linear_velocity'] - g * np.outer(t, ez)), axis=1).max()), 4),
                      gravity_measured_m_s2=round(float((v1[0, 2] - v1[-1, 2]) / t[-1]), 6), orientation_change_of_the_throw_deg=round(float(np.degrees(rot(q1[:, 3:]).magnitude().max())), 5),
                      lowest_height_m=round(float(min(q[:, 2].min() for q in (q1, q2, q3))), 3), seconds_simulated=round(float(t[-1]), 4),
                      spin_angle_error_deg=round(deg(rot(q2[-1, 3:]) * Rotation.from_rotvec(spin['angular_velocity'] * t[-1]).inv()), 5),
                      tumble_orientation_error_deg=round(deg(rot(q3[-1, 3:]) * torque_free(I, tumble, t[-1]).inv()), 4),
                      tumble_angular_momentum_change_pct=round(100 * float(np.linalg.norm(L[-1] - L[0]) / np.linalg.norm(L[0])), 4), tumble_energy_change_pct=round(100 * float(E[-1] / E[0] - 1), 4))
    A['_reference'] = dict(exact_minus_semi_implicit_euler_at_the_end_mm=round(1000 * g * dt * float(t[-1]) / 2, 4),
                           check_of_the_tumble_reference_deg=round(deg(torque_free(I, spin, t[-1]) * Rotation.from_rotvec(spin['angular_velocity'] * t[-1]).inv()), 9))

    # (b) flat slide
    v0 = 1.0
    B = V['b_flat_slide'] = dict(note='The box flat on the table (centre at half its thickness), 1 m/s along the table, no spin, until 0.15 s after the exact stop time. distance against '
                                      'v0^2 / (2 mu g) (error_pct) and against the same with semi-implicit Euler steps (v0^2 / (2 mu g) - v0 dt / 2); friction_from_deceleration = the slope of '
                                      'the speed between 20 and 60 % of the stop time, over g; height_change = the centre at the end against half the thickness.')
    for sim in SIMS:
        B[sim] = {}
        for mu, direction, yaw0 in ((0.2, 0, 0), (0.36, 0, 0), (0.58, 0, 0), (0.36, 90, 0), (0.36, 30, 50)):
            u = np.array([np.cos(np.radians(direction)), np.sin(np.radians(direction)), 0.0])
            t, q, v = run(sim, mu, [state([0, 0, lz / 2], rotvec=[0, 0, np.radians(yaw0)], linear=v0 * u)], [v0 / (mu * g) + 0.15])[0]
            d, speed, exact, h = q[-1, :3] - q[0, :3], np.linalg.norm(v[:, :2], axis=1), v0 ** 2 / (2 * mu * g), turn(q[:, 3:])
            mid = (t >= 0.2 * v0 / (mu * g)) & (t <= 0.6 * v0 / (mu * g))
            B[sim][f'mu {mu}, travel at {direction} deg, box turned {yaw0} deg'] = dict(
                distance_mm=round(1000 * float(d[:2] @ u[:2]), 3), exact_mm=round(1000 * exact, 3), error_pct=round(100 * float(d[:2] @ u[:2] / exact - 1), 3),
                error_against_semi_implicit_euler_mm=round(1000 * float(d[:2] @ u[:2] - (exact - v0 * dt / 2)), 3), stop_ms=stop_ms(t, speed), exact_stop_ms=round(1000 * v0 / (mu * g), 1),
                friction_from_deceleration=round(float(-np.polyfit(t[mid], speed[mid], 1)[0] / g), 5), sideways_mm=round(1000 * float(-d[0] * u[1] + d[1] * u[0]), 3),
                heading_change_deg=round(float(h[-1] - h[0]), 3), height_change_um=round(1e6 * float(q[-1, 2] - lz / 2), 2))

    # (c) frame and units of the velocities
    R0, T, lin, ang = Rotation.from_rotvec([0, -np.pi / 2, 0]), 0.5, np.array([0.3, 0.2, 0.0]), np.array([0, 0, 2.0])
    C = V['c_velocity_frame_and_units'] = dict(
        note='3 m above the table, the box turned so that its long axis points up (rotation of -90 deg about y); start state: linear velocity 0.3, 0.2, 0 m/s and angular velocity 0, 0, 2 rad/s '
             'along the table axes. After 0.5 s: the rotation since the start as a rotation vector along the table axes, the horizontal displacement, and the velocities the backend reports.',
        _expected=dict(rotation_vector_rad=dict(if_table_axes_and_rad_per_s=r3(ang * T), if_box_axes=r3(R0.apply(ang * T)), if_deg_per_s=r3(np.radians(ang * T), 4)),
                       displacement_xy_m=dict(if_table_axes=r3(lin[:2] * T), if_box_axes=r3(R0.apply(lin)[:2] * T)), reported_velocity_at_0p5_s=r3(np.r_[lin[:2], -g * T, ang], 4)))
    for sim in SIMS:
        t, q, v = run(sim, 0.36, [state([0, 0, 3.0], rotvec=R0.as_rotvec(), linear=lin, angular=ang)], [T])[0]
        i = int(round(T / dt))
        C[sim] = dict(rotation_vector_rad=r3((rot(q[i, 3:]) * R0.inv()).as_rotvec(), 4), displacement_xy_m=r3(q[i, :2] - q[0, :2], 5), reported_velocity_first_row=r3(v[0], 4),
                      reported_velocity_at_0p5_s=r3(v[i], 4))

    # (d) the same input again
    same = lambda a, b: bool(all(np.array_equal(x, y) for sa, sb in zip(a, b) for x, y in zip(sa, sb)))
    D = V['d_same_input_again'] = dict(note=f'The {len(starts)} measured start states of the fit (poses and velocities per step): at friction 0.36, then in reversed order at 0.52, then the first call '
                                            'again, then 0.52 in the first order; identical = every number bit for bit. fingerprint = sha256 of the first call (the run record of a later run '
                                            'carries the same fingerprint if its simulator process gives the same numbers). Isaac Sim also: the first call again after the PhysX settings were '
                                            'changed (PGS solver) and changed back.')
    for sim in SIMS:
        A1 = run(sim, 0.36, starts, durations); B1 = run(sim, 0.52, starts[::-1], durations[::-1]); A2 = run(sim, 0.36, starts, durations); B2 = run(sim, 0.52, starts, durations)
        D[sim] = dict(throws=len(starts), rows=int(sum(len(one[0]) for one in A1)), identical_when_repeated=same(A1, A2), identical_in_reversed_order=same(B1[::-1], B2),
                      largest_difference=float(max(np.abs(x - y).max() for a_, b_ in ((A1, A2), (B1[::-1], B2)) for sa, sb in zip(a_, b_) for x, y in zip(sa, sb))), fingerprint=fingerprint(A1))
        if sim == 'isaac':
            C1 = run(sim, 0.36, starts, durations, variant='pgs_solver'); A3 = run(sim, 0.36, starts, durations)
            D[sim].update(identical_after_other_physx_settings=same(A1, A3),
                          pgs_against_tgs_largest_position_difference_mm=round(1000 * float(max(np.abs(x[1][:, :3] - y[1][:, :3]).max() for x, y in zip(A1, C1))), 3))

    # (e) resistance to turning
    mu = 0.36
    face = [((i + 0.5) / 12 * lx - lx / 2, (j + 0.5) / 6 * ly - ly / 2) for i in range(12) for j in range(6)]   # 72 support points spread evenly over the large face
    alpha = {'four_corner_coulomb': mu * m * g * rc / I[2], 'uniform_pressure_coulomb': mu * m * g * float(np.mean(np.hypot(*np.array(face).T))) / I[2]}
    E = V['e_resistance_to_turning'] = dict(
        note='The box flat on the table at friction 0.36. spin: spin about the vertical only (rad/s, box turned by yaw deg at the start). slide_and_spin: the same with a velocity along x '
             f'(m/s; the last case = the median start speed and vertical spin of the fit: {typical[0]} m/s, {typical[1]} rad/s). turned = the heading change until the end; the stop times = '
             'from when the spin (the speed) stays below 1 % of its start value; deceleration = the slope of the spin between 20 and 60 % of the four-corner stop time; distance and sideways '
             '= the travel of the centre along x and y. Reference models (not the truth of the simulators, which have the real box, whose contact points carry unequal loads while it brakes): '
             'the box carried in equal parts by its four corners (four_corner_coulomb) or by 72 points spread evenly over its large face (uniform_pressure_coulomb), isotropic Coulomb friction '
             'at each; spin: closed form, slide_and_spin: planar model without tilting, integrated. isaac_variants: the same cases with the other PhysX settings (PHYSX).',
        friction=mu, spin={}, slide_and_spin={}, isaac_variants={})
    spins = ((3.0, 0), (10.0, 0), (10.0, 45), (10.0, 90), (-10.0, 0))
    slides = ((1.0, 3.0, 0), (1.0, -3.0, 0), (-1.0, 3.0, 0), (1.0, 3.0, 30), (1.0, 3.0, 90), (1.0, 10.0, 0), (0.5, 10.0, 0), (typical[0], typical[1], 0))
    every = lambda t, h: r3(np.interp(np.arange(0.05, t[-1], 0.05), t, h - h[0]), 2)

    def spin_case(sim, w0, yaw0, **o):
        t, q, v = run(sim, mu, [state([0, 0, lz / 2], rotvec=[0, 0, np.radians(yaw0)], angular=[0, 0, w0])], [0.4], **o)[0]
        h, mid = turn(q[:, 3:]), (t >= 0.2 * abs(w0) / alpha['four_corner_coulomb']) & (t <= 0.6 * abs(w0) / alpha['four_corner_coulomb'])
        return dict(turned_deg=round(float(h[-1] - h[0]), 3), spin_stop_ms=stop_ms(t, v[:, 5]), deceleration_rad_s2=round(float(abs(np.polyfit(t[mid], v[mid, 5], 1)[0])), 1),
                    centre_moved_mm=round(1000 * float(np.linalg.norm(q[-1, :2] - q[0, :2])), 3))

    def slide_case(sim, vx, w0, yaw0, **o):
        t, q, v = run(sim, mu, [state([0, 0, lz / 2], rotvec=[0, 0, np.radians(yaw0)], linear=[vx, 0, 0], angular=[0, 0, w0])], [abs(vx) / (mu * g) + 0.15], **o)[0]
        h = turn(q[:, 3:])
        return dict(turned_deg=round(float(h[-1] - h[0]), 3), spin_stop_ms=stop_ms(t, v[:, 5]), slide_stop_ms=stop_ms(t, np.linalg.norm(v[:, :2], axis=1)),
                    distance_mm=round(1000 * float(q[-1, 0] - q[0, 0]), 3), sideways_mm=round(1000 * float(q[-1, 1] - q[0, 1]), 3), turned_every_50_ms_deg=every(t, h))

    for w0, yaw0 in spins:
        e = E['spin'][f'{w0} rad/s, yaw {yaw0}'] = {k: dict(turned_deg=round(float(np.sign(w0) * np.degrees(w0 ** 2 / (2 * a_))), 3), spin_stop_ms=round(1000 * abs(w0) / a_, 1), deceleration_rad_s2=round(a_, 1))
                                                    for k, a_ in alpha.items()}
        e.update({sim: spin_case(sim, w0, yaw0) for sim in SIMS})
    for vx, w0, yaw0 in slides:
        e = E['slide_and_spin'][f'{vx} m/s, {w0} rad/s, yaw {yaw0}'] = {}
        for k, points in (('planar_four_corner_coulomb', corners), ('planar_uniform_pressure_coulomb', face)):
            t, y = planar_coulomb(mu, g, m, I[2], points, np.radians(yaw0), [vx, 0.0], w0, abs(vx) / (mu * g) + 0.15)
            e[k] = dict(turned_deg=round(float(np.degrees(y[-1, 2] - y[0, 2])), 3), spin_stop_ms=stop_ms(t, y[:, 5]), slide_stop_ms=stop_ms(t, np.hypot(y[:, 3], y[:, 4])),
                        distance_mm=round(1000 * float(y[-1, 0]), 3), sideways_mm=round(1000 * float(y[-1, 1]), 3), turned_every_50_ms_deg=every(t, np.degrees(y[:, 2])))
        e.update({sim: slide_case(sim, vx, w0, yaw0) for sim in SIMS})
    if 'isaac' in SIMS:
        for variant in [v for v in PHYSX if v != 'baseline']:
            E['isaac_variants'][variant] = dict(settings=PHYSX[variant], spin={f'{w0} rad/s, yaw {yaw0}': spin_case('isaac', w0, yaw0, variant=variant) for w0, yaw0 in spins},
                                                slide_and_spin={f'{vx} m/s, {w0} rad/s, yaw {yaw0}': slide_case('isaac', vx, w0, yaw0, variant=variant) for vx, w0, yaw0 in slides})

    # (g) mirror images: the measured start states of the fit and their reflections in the vertical plane y = 0
    Fm = np.diag([1.0, -1.0, 1.0])
    mirror = lambda st: dict(st, position=Fm @ np.asarray(st['position'], float), quaternion=Rotation.from_matrix(Fm @ rot(st['quaternion']).as_matrix() @ Fm).as_quat(),
                             linear_velocity=Fm @ np.asarray(st['linear_velocity'], float), angular_velocity=-Fm @ np.asarray(st['angular_velocity'], float))
    mirrored = [mirror(st) for st in starts]
    Mi = V['g_mirror_images'] = dict(note=f'The {len(starts)} measured start states of the fit and their mirror images (reflection in the vertical plane y = 0: y, the velocity along y and the spins '
                                          'about x and z change sign) at friction 0.36. A box of uniform density is its own mirror image, so the two motions must be mirror images of each other. '
                                          'turn_difference_deg = the heading change of a throw plus that of its mirror image; end_position_difference_mm = the end position against the end position '
                                          'of the image mirrored back (mean and largest over the throws); turn_per_throw_deg = per throw the heading change and, sign reversed, that of its image. '
                                          'isaac_other_settings: the same with the other rows of PHYSX.')

    def mirror_case(sim, **o):
        pairs = list(zip(run(sim, mu, starts, durations, **o), run(sim, mu, mirrored, durations, **o)))
        turns = [(float(turn(a[1][:, 3:])[-1] - turn(a[1][:, 3:])[0]), -float(turn(b[1][:, 3:])[-1] - turn(b[1][:, 3:])[0])) for a, b in pairs]
        dturn, dpos = [abs(x - y) for x, y in turns], [1000 * float(np.linalg.norm(a[1][-1, :3] - Fm @ b[1][-1, :3])) for a, b in pairs]
        return dict(turn_difference_deg=dict(mean=round(float(np.mean(dturn)), 3), largest=round(float(np.max(dturn)), 3)),
                    end_position_difference_mm=dict(mean=round(float(np.mean(dpos)), 3), largest=round(float(np.max(dpos)), 3)), turn_per_throw_deg=[r3(x, 2) for x in turns])

    for sim in SIMS:
        Mi[sim] = mirror_case(sim)
    if 'isaac' in SIMS:
        Mi['isaac_other_settings'] = {variant: mirror_case('isaac', variant=variant) for variant in PHYSX if variant != OPTIONS.get('isaac', {}).get('variant', 'baseline')}

    # (f) speed
    steps = int(sum(np.ceil(d / dt) + 1 for d in durations))
    F = V['f_speed'] = dict(note=f'The {len(starts)} throws of the fit ({steps} steps of 1 ms) at friction 0.36, poses only, timed where simulate() is called (a worker: with the transfer): in one call, '
                                 'and in one call per throw.')
    for sim in SIMS:
        t0 = time.time(); simulate(sim, cfg, 0.36, starts, durations); one = time.time() - t0
        t0 = time.time(); [simulate(sim, cfg, 0.36, [st], [d]) for st, d in zip(starts, durations)]; each = time.time() - t0
        F[sim] = dict(steps=steps, steps_per_second=round(steps / one), steps_per_second_one_call_per_throw=round(steps / each))

    # resting height on three faces: the collider's three half extents
    G = V['resting_height'] = dict(note='The box at rest 1 mm above the table on each of three faces, 0.5 s: the centre at the end against half the edge that stands upright (um), the '
                                        'tilt against the start orientation and the remaining speed.')
    for sim in SIMS:
        G[sim] = {}
        for face, rv, edge in (('flat, z up', [0, 0, 0], lz), ('on a long side, y up', [np.pi / 2, 0, 0], ly), ('on its end, x up', [0, np.pi / 2, 0], lx)):
            t, q, v = run(sim, 0.36, [state([0, 0, edge / 2 + 0.001], rotvec=rv)], [0.5])[0]
            G[sim][face] = dict(height_error_um=round(1e6 * float(q[-1, 2] - edge / 2), 2), tilt_deg=round(deg(rot(q[-1, 3:]) * Rotation.from_rotvec(rv).inv()), 4),
                                speed_mm_s=round(1000 * float(np.linalg.norm(v[-1, :3])), 4))
    for test in ('a_free_flight', 'b_flat_slide', 'c_velocity_frame_and_units', 'd_same_input_again', 'e_resistance_to_turning', 'g_mirror_images', 'f_speed', 'resting_height'):
        print(f'\nVALIDATION {test}: {V[test].get("note", "")}')
        for k, rec in V[test].items():
            if k != 'note':
                print(f'  {k}: {json.dumps(rec)}', flush=True)
    return V


# --------------------------------------------------------------------------------------------------------------------- figures
LABEL = {'simple': 'SIMPLE', 'mujoco': 'MuJoCo', 'isaac': 'Isaac Sim'}
COLOR = {'simple': '#257de0', 'mujoco': '#f47230', 'isaac': '#00b894'}   # one colour per simulator in every figure (a set checked for colour-vision deficiencies); the marker repeats the identity
MARKER = {'simple': 'o', 'mujoco': 's', 'isaac': 'D'}
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'


def figures(N):
    """For the simulators of the run (n of them): the friction of every fit (fig_friction_<n>sim.png), the cost against friction on the search
    grid and on the fine scan (fig_cost_<n>sim.png) and, with the predictions, the error of the stop prediction over time (fig_error_time_<n>sim.png)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.titlesize': 9.5, 'axes.titlecolor': INK, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'legend.frameon': False, 'legend.fontsize': 8})
    panels = [(surface, cam, e) for surface, cams in N['fits'].items() for cam, e in cams.items()]
    sims = [s for s in LABEL if s in panels[0][2]]
    names = ', '.join(LABEL[s] + (f' ({N["isaac_variant"].replace("_", " ")})' if s == 'isaac' and N.get('isaac_variant') else '') for s in sims)
    head = lambda surface, cam, e: f'{surface.replace("_", " ")}, {cam} camera ({e["throws"]} throws)'

    def tidy(ax, grid='both'):
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=0, labelsize=8)

    # 1. the friction of every fit: the minimum of the smooth fit through the fine scan (filled; bar = +-1 SD from the roughness of the scan) and the end point of the search (open, below)
    values = [[e[s]['friction'] for s in sims] + [e[s]['fine_scan']['smooth']['friction'] for s in sims] + [e['simple_eki_reference']['friction']] for _, _, e in panels]
    half = 0.004 + max(max(v) - min(v) for v in values) / 2   # the same friction span in every panel
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 2.0 + 0.66 * len(sims)), sharey=True)
    for ax, (surface, cam, e), v in zip(np.atleast_1d(axes), panels, values):
        eki = e['simple_eki_reference']['friction']
        ax.axvline(eki, color=AXIS, lw=1.4, zorder=1)
        ax.text(eki, -0.95, f' EKI {eki:.4f}', ha='left', va='bottom', fontsize=7.5, color=INK2)
        for i, s in enumerate(sims):
            y, f = len(sims) - 1 - i, e[s]['fine_scan']['smooth']
            ax.plot([f['friction'] - f['sd_bootstrap'], f['friction'] + f['sd_bootstrap']], [y, y], '-', color=COLOR[s], lw=2.2, solid_capstyle='round', zorder=2)
            ax.plot(f['friction'], y, MARKER[s], ms=9, color=COLOR[s], mec='white', mew=1.5, zorder=4)
            ax.plot(e[s]['friction'], y - 0.3, MARKER[s], ms=7, mfc='white', mec=COLOR[s], mew=1.6, zorder=3)
            ax.annotate(f'{f["friction"]:.4f}', (f['friction'], y), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8, color=INK)
        ax.set_xlim((min(v) + max(v)) / 2 - half, (min(v) + max(v)) / 2 + half)
        ax.set_ylim(-1.02, len(sims) - 0.45)
        ax.set_yticks(range(len(sims)), [LABEL[s] for s in sims][::-1])
        ax.set_title(head(surface, cam, e))
        ax.set_xlabel('friction coefficient')
        tidy(ax, 'x')
        ax.tick_params(axis='y', labelcolor=INK, labelsize=9)
    key = [Line2D([], [], marker='o', ls='-', color=INK2, mec='white', mew=1.5, ms=9, lw=2.2, label='minimum of the smooth fit through the fine cost scan (bar: +-1 SD from the roughness of the scan)'),
           Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, mew=1.6, ms=7, label='end point of the bounded search (the value quoted on 4 Dec)'),
           Line2D([], [], ls='-', color=AXIS, lw=1.4, label='SIMPLE EKI fit of results/friction (start states fitted too)')]
    fig.legend(handles=key, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f'Friction from the same observations, start states and cost: {names} (the same friction span in every panel)', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(OUT / f'fig_friction_{len(sims)}sim.png', dpi=130)
    plt.close(fig)

    # 2. cost against friction: the 20-point grid of the search (top, log scale) and the fine scan with its smooth fit (bottom)
    fig, axes = plt.subplots(2, len(panels), figsize=(3.7 * len(panels), 6.8), squeeze=False)
    for j, (surface, cam, e) in enumerate(panels):
        ax = axes[0, j]
        for s in sims:
            ax.plot(e[s]['grid'], e[s]['grid_cost'], '-', color=COLOR[s], lw=1.8, label=LABEL[s])
            ax.plot(e[s]['friction'], e[s]['cost'], MARKER[s], ms=8, color=COLOR[s], mec='white', mew=1.4)
        ax.set_yscale('log')
        ax.set_title(head(surface, cam, e))
        tidy(ax)
        ax = axes[1, j]
        for s in sims:
            f = e[s]['fine_scan']
            x = np.linspace(f['friction'][0], f['friction'][-1], 200)
            ax.plot(f['friction'], f['cost'], MARKER[s], ms=3, color=COLOR[s], alpha=0.55, mew=0)
            ax.plot(x, np.polyval(f['smooth']['coefficients'], x - f['smooth']['origin']), '-', color=COLOR[s], lw=1.8)
            ax.plot(f['smooth']['friction'], f['smooth']['cost'], MARKER[s], ms=8, color=COLOR[s], mec='white', mew=1.4)
        ax.set_xlabel('friction coefficient')
        tidy(ax)
    axes[0, 0].set_ylabel('cost on the 20-point search grid (log scale)')
    axes[1, 0].set_ylabel('cost on the fine scan around the optimum')
    axes[0, 0].legend(handles=[Line2D([], [], marker=MARKER[s], ls='-', color=COLOR[s], mec='white', mew=1.4, ms=8, lw=1.8, label=f'{LABEL[s]} (marker: end point of the search)') for s in sims], loc='upper right')
    axes[1, 0].legend(handles=[Line2D([], [], marker='o', ls='', color=INK2, ms=3, mew=0, alpha=0.6, label=f'cost every {SCAN["step"]} of friction'), Line2D([], [], ls='-', color=INK2, lw=1.8, label='smooth fit (robust cubic)'),
                               Line2D([], [], marker='o', ls='', color=INK2, mec='white', mew=1.4, ms=8, label='its minimum')], loc='upper center')
    fig.suptitle(f'Cost (0.5 x sum of squared whitened residuals) against friction: {names}', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f'fig_cost_{len(sims)}sim.png', dpi=130)
    plt.close(fig)
    if 'error_time' not in N:
        return

    # 3. white paper, stop prediction: predicted minus observed per coordinate over time, the average signed error and the average size, per camera
    cams = list(N['error_time'])
    fig, axes = plt.subplots(3, 2 * len(cams), figsize=(4.1 * 2 * len(cams), 8.6), sharex=True, squeeze=False)
    for c, cam in enumerate(cams):
        for k, (kind, what) in enumerate((('signed', 'average signed error'), ('abs', 'average size of the error'))):
            for i, (coord, unit) in enumerate((('x', 'mm'), ('y', 'mm'), ('heading', 'deg'))):
                ax, d = axes[i, 2 * c + k], N['error_time'][cam][coord]
                g = np.array(d['grid_s'])
                for s in sims:
                    v = np.array([np.nan if u is None else u for u in d[f'{s}_{kind}']])
                    last = np.flatnonzero(np.isfinite(v))[-1]
                    ax.plot(g, v, '-', color=COLOR[s], lw=1.8)
                    ax.plot(g[last], v[last], MARKER[s], ms=7, color=COLOR[s], mec='white', mew=1.3)
                if kind == 'signed':
                    ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
                else:
                    ax.set_ylim(bottom=0)
                tidy(ax)
                ax.set_ylabel(f'{coord} ({unit})')
                if i == 0:
                    ax.set_title(f'{cam} camera, {what} ({N["predictions"][cam][sims[0]]["stop"]["n"]} throws)')
                if i == 2:
                    ax.set_xlabel('s since the first slide frame')
    axes[0, 0].legend(handles=[Line2D([], [], marker=MARKER[s], ls='-', color=COLOR[s], mec='white', mew=1.3, ms=7, lw=1.8, label=LABEL[s]) for s in sims], loc='best')
    fig.suptitle(f'White paper, stop prediction (leave one throw out, 5 start frames): predicted minus observed over time, {names}', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / f'fig_error_time_{len(sims)}sim.png', dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------------- main
DIFFERENCES = [
    'Time step: both 1 ms (the fit config dt); sampling at the capture times by linear position interpolation and quaternion slerp in both (video_sysid.sample).',
    'Box: both a uniform-density box of the fit config dimensions and mass (SIMPLE pinocchio Inertia.FromBox, MuJoCo inertiafromgeom); the same body, the same gravity 9.81 m/s^2 along -z of the table frame.',
    'Start state: the same world-frame position, orientation and velocities; SIMPLE takes both velocities in the body frame, MuJoCo the linear one in the world frame and the angular one in the body frame (both set from the same state).',
    'Contact: SIMPLE = rigid contact with its ADMM solver (precision 1e-6, up to 4 contact points of the box face, Coulomb cone, no torsional or rolling friction); MuJoCo = soft constraints (solref 0.02 s time constant, solimp 0.9-0.95; the resting box sinks a fraction of a millimetre, visible in the z residual), Newton solver, elliptic cone, condim 3 (no torsional or rolling friction), up to 4 box-plane contact points; MuJoCo clamps zero friction to a small positive value.',
    'Integrator: SIMPLE its own implicit stepping; MuJoCo implicitfast. Both deterministic; no multithreading in either run.',
    'Optimizer: the same bounded scalar search on the same whitened cost with the same measured start states for both simulators (not the EKI, which also fits 12 start coordinates per throw); the EKI values of results/friction are quoted for reference only.']
ISAAC_DIFFERENCES = [
    'Isaac Sim (third simulator): the same box (an exact box collider, mass, centre of mass and inertia set explicitly and read back), gravity, time step, start states, cost and search. PhysX computes in single precision (SIMPLE and MuJoCo in double); the start state is set as the world-frame pose with the world-frame linear and angular velocity; one PhysX step per 1 ms row, never rendered, CPU dynamics, a fresh state per throw in one process.',
    'Isaac Sim contact: rigid contact (no compliance, no restitution, no damping, no sleeping, no torsional contact patch) between the box and an infinite plane, contact points within the contact offsets (PHYSX), TGS solver with 16 position and 1 velocity iteration per step in the baseline; friction = the patch friction of PhysX, the only friction type of this version, static = dynamic coefficient on both shapes, combine mode average. Everything set and read back: run.backends.isaac.settings; the measured behaviour against known answers and against the other two simulators: validation.json (--validate).']


def run_record():
    """Machine, environment and versions of this run: of this process and of every simulator of the run (a remote one: its worker's, and the command
    that starts it; its settings record if it keeps one; fingerprint = that of the series it returns for the throws of the first fit at friction
    0.36), and the sha256 (first 16 hex digits) of the code and observation files read, so that two runs can be told to be on the same."""
    cfg, throws, starts = load_fit(next(iter(next(iter(FITS.values())).values())))
    files = [Path(os.path.relpath(__file__)), Path('scripts/video_sysid.py'), Path('scripts/friction.py'), *[f for f in (FRICTION / 'plan.json',) if f.exists()],
             *sorted((FRICTION / 'observations').glob('*.npz')), *[FRICTION / 'configs' / f'{name}_eki.yaml' for cams in FITS.values() for name in cams.values()]]
    backends = {}
    for name in SIMS:
        t0 = time.time()
        rec = backends[name] = dict(REMOTE[name].start().environment, worker=REMOTE[name].command) if name in REMOTE else dict(environment(name), worker=None)
        settings = describe(name, cfg)
        if settings is not None:
            rec['settings'] = settings
        rec['fingerprint'] = fingerprint(simulate(name, cfg, 0.36, starts, [float(th['times'][-1]) for th in throws], True))
        rec['start_seconds'] = round(time.time() - t0, 1)
    return dict(started=time.strftime('%Y-%m-%dT%H:%M:%S'), script=environment(None), backends=backends, fit_folder=str(FRICTION),
                inputs_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files})


def main():
    global OUT, FRICTION
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--validate', action='store_true', help='the simulators against known answers and against each other (validation.json)')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--fits-only', action='store_true', help='with --all: the fits and their two figures only')
    ap.add_argument('--isaac-sensitivity', action='store_true', help='the white paper fits with the other PhysX settings (isaac_sensitivity.json; needs the fits of --all in the output folder)')
    ap.add_argument('--variant-scans', action='store_true', help='with --isaac-sensitivity: the fine scan for the variants too')
    ap.add_argument('--figures', action='store_true', help='draw the figures again from the numbers.json of the output folder')
    ap.add_argument('--out', default=str(OUT), help='output folder')
    ap.add_argument('--friction', default=str(FRICTION), help='the fit folder: configs/, observations/ and fits/ as in results/friction')
    ap.add_argument('--serve', metavar='BACKEND', choices=list(BACKENDS), help='answer the requests for this backend on stdin / stdout (started through SIM_WORKER_<NAME>)')
    a = ap.parse_args()
    if a.serve:
        return serve(a.serve)
    OUT, FRICTION = Path(a.out), Path(a.friction)
    OUT.mkdir(parents=True, exist_ok=True)
    variant = dict(isaac_variant=OPTIONS['isaac']['variant'], physx_variant=PHYSX[OPTIONS['isaac']['variant']]) if 'isaac' in OPTIONS and 'isaac' in SIMS else {}
    if a.figures:
        figures(json.loads((OUT / 'numbers.json').read_text()))
        print('figures written to', OUT)
        return
    if a.pilot:
        rec = pilot()
        f = OUT / 'numbers.json'   # the pilot record joins numbers.json (the --all sections stay as they are)
        N = json.loads(f.read_text()) if f.exists() else {}
        N['pilot'] = rec
        f.write_text(json.dumps(N, indent=1, allow_nan=False))
        print('\npilot record written to', f)
        return
    if a.validate:
        t0 = time.time()
        V = validate()
        V['seconds'] = round(time.time() - t0, 1)
        V.update(variant)   # with ISAAC_VARIANT: the Isaac Sim of every test that names no variant
        (OUT / 'validation.json').write_text(json.dumps(V, indent=1, allow_nan=False))
        print('\nvalidation.json written to', OUT)
        return
    if a.all:
        t0, run = time.time(), run_record()
        N = dict(note=f'Contact-model check: friction fitted with {", ".join(LABEL[s] for s in SIMS)} on the same observation files, windows, start states and cost ({FRICTION}, positions and '
                      'orientation): per simulator the bounded scalar search and a fine cost scan with a smooth fit' + ('' if a.fits_only else '; contact-setting sensitivity on the white paper; '
                      'the pipeline predict protocol with every simulator, next to the stored SIMPLE run (results/tests/week8_v2/rot/pred_f5 = results/friction/fits)') +
                      '. One process per simulator environment (run), one step after the other. In predictions, simple is SIMPLE run again in this run like every backend and simple_stored '
                      'is the stored SIMPLE run.',
                 run=run, cost='0.5 * sum over rows of ((dp / 0.005 m)^2 + (rotvec / 0.05 rad)^2)', scalar_search='20-point grid on 0.05-1.0, then bounded minimisation within +-0.06 of the best grid point, xatol 1e-3',
                 fine_scan=f'the cost every {SCAN["step"]} of friction within +-{SCAN["half_width"]} of the search end point (fits.*.*.<simulator>.fine_scan); smooth = the minimum of a cubic fitted to these '
                           'costs robustly (points off the curve of the majority, such as a stretch on which the cost has jumped to another branch, get no weight; points_used), sd_bootstrap = its '
                           'standard deviation over 500 fits with the residuals drawn again (what the roughness of the cost does to it); least_squares = the same cubic by plain least squares, '
                           'parabola_central = a least-squares parabola over the central half of the window; lowest_point = the lowest single cost of the scan',
                 start_states='observed first pose with the local-fit start velocities, lifted out of the table (scripts/friction.py measured_start), the same for every simulator',
                 differences=DIFFERENCES + (ISAAC_DIFFERENCES if 'isaac' in SIMS else []), mujoco_baseline=VARIANTS['baseline'], **(dict(physx_baseline=PHYSX['baseline']) if 'isaac' in SIMS else {}), **variant)
        save = lambda: (OUT / 'numbers.json').write_text(json.dumps(N, indent=1, allow_nan=False))   # after every part: a long run that stops keeps what it had
        N['fits'] = fits()
        save()
        if not a.fits_only:
            N['sensitivity_white_paper'] = sensitivity(N['fits'])
            save()
            N['predictions'], N['error_time'] = predictions()
            N['agreement'] = agreement(N['predictions'])
            N['predictions']['_note'] = ('white paper, leave one throw out, 5 start frames (scripts/friction.py predictions with the simulator swapped; the per-throw one-parameter '
                                         'fits, the start rule and the mid-slide split are the pipeline code); simple, mujoco, isaac = the simulators run here, simple_stored = the stored '
                                         'SIMPLE run (results/tests/week8_v2/rot/pred_f5); end_error_* = predicted minus observed '
                                         'at the last observed row (x, y in the table frame, mm; heading of the long axis, deg), averaged over the throws (mean_signed = the bias); '
                                         'along_mm / across_mm = the same end error projected on the observed direction of travel of the window (positive along = the simulated '
                                         'box ends further along the throw) and to its left; turns_further_deg = the heading error signed with the observed turning direction '
                                         '(positive = the simulated box turns further than the observed one, negative = less); throws_toward_plus_x / minus_x split the along '
                                         'and x errors by the direction of travel. agreement = the same end errors compared between the simulators throw by throw.')
        N['run']['seconds'] = round(time.time() - t0, 1)
        save()
        figures(N)
        print(f'numbers.json and the figures written to {OUT} ({N["run"]["seconds"]} s)', flush=True)
        return
    if a.isaac_sensitivity:   # a run of its own (the slowest part): reads the baseline fits of --all, writes isaac_sensitivity.json
        t0, run = time.time(), run_record()
        out = sensitivity(json.loads((OUT / 'numbers.json').read_text())['fits'], 'isaac', PHYSX, scan=a.variant_scans)
        (OUT / 'isaac_sensitivity.json').write_text(json.dumps(dict(
            note='The scalar friction fit of the white paper with Isaac Sim under other PhysX settings (_settings; baseline = the fit of numbers.json): the end point of the bounded search and, '
                 'with fine_scan_*, the minimum of the smooth fit through the fine cost scan. Same observations, start states, cost and search as numbers.json.',
            run=dict(run, seconds=round(time.time() - t0, 1)), sensitivity_white_paper_isaac=out), indent=1, allow_nan=False))
        print('isaac_sensitivity.json written to', OUT, flush=True)


if __name__ == '__main__':
    main()
