# Numerical integration prototypes

Date: 2026-10-31.

## Scope and compatibility

The production SIMPLE wrapper, Pinocchio, and SIMPLE C++ sources are unchanged. Existing scripts still use native SIMPLE. An optional `stepper_factory` argument was added to the standalone contact benchmark; omitting it retains the previous implementation. All 18 shared native contact cases match the prior saved numerical metrics within 1e-10 tolerance.

`integration_methods.py` implements numerical RK2 (explicit midpoint), classical RK4, and nonlinear implicit midpoint for a single free rigid body. Accelerations are evaluated by Pinocchio ABA. Position and quaternion kinematics are integrated with the velocity state; stage quaternions are normalized for physical dynamics evaluations and the final quaternion is normalized. No analytic trajectory, constant-spin formula or observation is inserted into the simulated state.

**This is an experimental free-motion integration layer, not a new global SIMPLE contact integrator.** Every step first executes native SIMPLE for collision detection. If contacts are active, the native state update is retained. Otherwise the selected numerical method advances the state. Collision transitions are still resolved at the native discrete times; this is not continuous collision detection. The prototype supports one free body and the current unforced/constant-world-wrench step interface, not general articulated robots or bilateral constraints.

The implicit method is **implicit midpoint**, not MuJoCo's `implicitfast`. The latter includes MuJoCo-specific force derivatives and solver coupling; it cannot be selected as a ready-made SIMPLE option.

## Results

Completed 36 uniform-cube free-flight cases, 72 contact-transition cases and 12 nonspherical-inertia cases, plus three extra native-substepping points. No parameter fitting or compilation was performed.

At 50 rad/s, dt=1 ms and 0.4 s of flight:

| Method | Maximum position error | Maximum orientation error | Recorded step-loop wall time |
|---|---:|---:|---:|
| Native SIMPLE | 84.8407 mm | About 2.7e-12 degrees | 0.00635 s |
| RK2 | 0.61098 mm | 0.11934 degrees | 0.06069 s |
| RK4 | 0.00011581 mm | 0.00000373 degrees | 0.09896 s |
| Implicit midpoint | 0.37336 mm | 0.05968 degrees | 0.39079 s |

The observed timestep convergence orders are approximately 1 for native stepping, 2 for RK2/midpoint, and 4 for RK4. Native uniform-cube rotation is already nearly exact; the large native error here is translation. RK2/midpoint improve translation substantially but introduce a small rotational phase error. RK4 gives the strongest overall accuracy in this test.

These wall times include Python, data recording, and a redundant native prediction used to obtain the contact state. They are illustrative measurements, not intrinsic C++ integrator costs or robust timing statistics. At a comparable measured budget, native substepping at 0.125 ms costs 0.0685 s and gives 9.396 mm error, versus RK2's 0.611 mm at 0.0607 s. Native stepping at 0.0625 ms costs 0.1228 s and gives 4.660 mm error, versus RK4's 0.000116 mm at 0.0990 s.

### Generality check

A torque-free body with box dimensions 0.10 x 0.07 x 0.04 m, tilted initial orientation and world spin (12,18,8) rad/s checks nonspherical inertia. At 1 ms:

| Method | COM error | Relative angular-momentum error | Relative rotational-energy error |
|---|---:|---:|---:|
| Native | 22.063 mm | 0.00435 | 0.00428 |
| RK2 | 0.1542 mm | 8.67e-6 | 5.54e-6 |
| RK4 | 0.00000496 mm | 2.09e-10 | 2.81e-11 |
| Implicit midpoint | 0.0740 mm | 1.62e-5 | 2.05e-15 |

The rotation is not constant in this check. Constant angular momentum and rotational energy are used as invariants, not as state updates. A separate constant-world-force test at nontrivial orientation/mass verifies frame handling; final quaternion norms remain within 2.3e-16 of one. See `validation.json`.

### Contact transitions

At 1 ms, Coulomb-slide stopping-distance errors remain approximately 0.484 mm with the prototypes versus 0.487 mm natively. Normal-drop penetration changes from 1.637 mm to about 0.528 mm because the incoming free-flight state/contact timing changes; this is not a higher-order contact solve.

For the fast toss, energy above its initial kinetic-plus-gravitational value changes from 1.343 J natively to 0.00230 J with RK2 and roundoff with RK4/midpoint. Native contact updates remain active for about 661-662 of the 1200 steps; the other steps use the numerical free-motion method.

**The zero-friction anomaly persists and can worsen.** At 1 ms the frictionless slider's excess energy is 0.227 J natively and about 0.353 J with all three prototypes. Higher-order free flight does not fix the contact/stabilization issue. Do not promote the whole contact model as validated based on the flight improvement.

## Recommendation

The interactive cube YAML now selects SIMPLE with `simple_integration: rk4`, using RK4 for free motion and native SIMPLE on active-contact steps. Configurations without this setting retain native integration. New cube runs save under `results/cube_rgbd_rk4`, and saved datasets record their integration method. Existing native datasets/results are preserved. RK4 is the best accuracy candidate from these tests; RK2 is a cheaper option if sub-millimetre flight error is sufficient. Implicit midpoint preserves rotational energy particularly well but is expensive in the current nonlinear Python solve and is not the first practical choice for this task.

The selected cube option explicitly uses the limited free-motion/native-contact split. A general engine integrator would require a proper integration hook inside SIMPLE. A full engine-level option must consistently assemble predicted velocities, effective inertia, contact Jacobians and configuration updates, including active contact steps. Keep NCP/ADMM and compare against native substepping. This would require a rebuild, which the user handles. No compiled engine extension has been claimed here.

An optional integrator with the native default can preserve the API. Opting into different numerical dynamics changes trajectories and fitted-parameter/posterior results, so matching datasets and provenance are still required.

## Run and outputs

```sh
python /workspace/SimulatorComparison/integrator_experiments.py
```

Edit `integrators.yaml`. New outputs are confined to `results/integration_methods/`:

- `free_flight.csv`, `contacts.csv`, `asymmetric_body.csv`, `accuracy_cost.csv`.
- `free_flight.png`, `contact_energy.png`, `asymmetric_body.png`, `accuracy_cost.png`.
- `config.yaml`, `metadata.json`, `validation.json` (the latter records the additional bounded validation).

The old native SIMPLE/MuJoCo comparisons, SysID observations and fitted results are unchanged. The implementation is shared in `SysID/scripts/models/free_motion.py`; the benchmark imports the same class. Native benchmark constructors remain native.


## Enabled for cube runs

`SysID/scripts/config.yaml` selects `simulator: simple` and `simple_integration: rk4`. Run `python cube_sysid.py` as usual inside the existing container from `/workspace/SysID/scripts`. No image rebuild is required because the implementation is Python in the mounted workspace. `make_simulator()` still returns the native SIMPLE simulator; `rollout()` applies the selected free-motion wrapper.

A bounded integration smoke check reproduced the 50 rad/s, 0.4 s flight errors: native 84.8407305 mm, RK4 0.000115806 mm. Contact rollout, normalized quaternions, native fallback, temporary dataset generation and integration-mismatch rejection also passed. No optimization or posterior batch was rerun.
