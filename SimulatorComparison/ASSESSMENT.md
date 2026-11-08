# Native SIMPLE / MuJoCo benchmark assessment

Date: 2026-10-31. The analytic-flight correction was removed at the user's request. `models/cube_simple.py` again matches the original native wrapper. No SIMPLE C++ code or contact solver was changed. The approved SysID noise settings (5 mm / 3 degrees per component) remain in place, but this benchmark uses no measurement noise.

## Scope

36 free-flight cases: 0, 15 and 50 rad/s, timesteps 1 / 0.5 / 0.25 / 0.125 ms, native SIMPLE and MuJoCo implicitfast / RK4. The analytic uniform-cube solution is the reference.

96 contact cases: six scenarios, the same four timesteps, native SIMPLE and three MuJoCo settings. The extra MuJoCo variant reduces contact `solref` time constant from 20 ms to 5 ms, keeping the damping ratio and other contact parameters fixed. Six additional native SIMPLE runs probe zero versus near-zero friction.

All cases produced finite states. Every recorded force sample with zero active contacts is exactly zero. These checks do not establish real-world physical fidelity.

## Findings

At 1 ms:

| Diagnostic | SIMPLE native | MuJoCo implicitfast | MuJoCo RK4 | MuJoCo implicitfast, stiffer contact |
|---|---:|---:|---:|---:|
| Fast-spin free-flight max position error over 0.4 s | 84.841 mm | 1.962 mm | Numerical precision | Not separately tested |
| Resting support-force error | 0.0158% | <0.000001% | <0.000001% | <0.000001% |
| Coulomb-slide stopping-distance error vs ideal rigid model | 0.487 mm | 0.272 mm | 0.376 mm | 0.487 mm |
| Flat-drop maximum penetration | 1.637 mm | 15.521 mm | 15.920 mm | 3.669 mm |
| Fast-toss energy above its initial kinetic + gravitational energy | 1.343 J | 0 | Roundoff | 0 |

The flat-slide orientation remained within one degree of its initial orientation in all Coulomb-slide runs, supporting comparison with the rigid flat-slide reference. Its ideal stopping distance is $v_0^2/(2\mu g)$, approximately 0.10194 m here. The initial gap is only 1 nm; finite-step startup/contact compliance can still affect this ideal-limit comparison.

**SIMPLE's rigid-contact behavior has a concrete advantage in these drop configurations:** it limits penetration much more tightly than the default compliant MuJoCo model. At 0.125 ms, native SIMPLE flat-drop penetration is about 0.112 mm, while MuJoCo's default remains roughly 15?16 mm. This is evidence about rigid-limit constraint enforcement, not proof that SIMPLE is closer to an unknown real material.

**MuJoCo's default penetration is principally model compliance, not simply a bad integrator.** RK4 does not remove it; decreasing the contact time constant reduces it substantially. Both models would need calibration against the same real experiment before a physical-accuracy ranking. MuJoCo's documented time constant controls softness: [solver parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters).

**SIMPLE's high-spin integration remains a demonstrated numerical limitation.** Its contact-free error decreases as the timestep shrinks. Fast-toss excess energy drops from 1.343 J at 1 ms to 0.139 J at 0.125 ms. The energy gain already starts before the first impact. A better contact solver alone cannot correct that flight behavior.

**Zero friction exposes a separate pathological case in the tested SIMPLE configuration.** With no initial vertical velocity and negligible rotation, the frictionless slider rises from 0.05 m to 0.07282 m at 1 ms, adding 0.227 J above its initial energy. At 0.125 ms it reaches 0.24531 m and adds 1.917 J. With friction 0.001, both probes show no energy above the initial value. This cannot be explained solely by high spin and needs a separate contact/stabilization/zero-cone investigation. The probe diagnoses sensitivity; it does not establish the internal cause, and the production friction was not changed to hide it. See `zero_friction_probe.csv`.

**Smaller timesteps are not a universal cure.** They improve fast-spin flight and many drop/sliding quantities, but the zero-friction edge case worsens. Self-convergence curves are differences against the finest run of the same method, not external errors. Fast-toss trajectories can amplify small differences in impact timing; do not rank contact accuracy solely by their long-horizon trajectory separation.

Force plots use native solver samples. RK4's exposed force is from its final stage, so it must not be interpreted as a step-averaged force or used directly for an impulse-accuracy ranking. Near-roundoff positive energy values are not meaningful energy generation.

## Should SIMPLE gain other integrators?

**Yes: the benchmarks justify a small, optional integrator investigation. They do not justify replacing its contact formulation or assuming RK4 is the answer.**

The SIMPLE paper explicitly uses a symplectic Euler scheme to need only one expensive dynamics/contact evaluation. It notes that more involved implicit methods could improve stability at additional cost: [Carpentier, Le Lidec and Montaut, section III](https://simple-robotics.github.io/publications/simple-contact-solver/static/paper/simplecontacts2024.pdf). The inspected public Python/C++ stepping interface offers no integrator selector.

Recommended development sequence:

1. Keep native SIMPLE as the reproducible baseline. Share the high-spin free-flight and zero-friction reproductions with Ajay; keep their diagnoses separate.
2. Prototype a general, configuration-aware smooth-dynamics integration option. Compare a Lie-group midpoint/RK2 formulation and an implicit-in-velocity formulation. Preserve valid quaternion/manifold states; do not integrate quaternion coefficients as ordinary independent coordinates or substitute analytic cube trajectories.
3. Couple the chosen option consistently to SIMPLE's contact step. Free velocity, constraint Jacobians, effective inertia and position update must refer to compatible states. Retain the current NCP/ADMM law, but recognize that changing discretization may require changing its assembled step quantities.
4. Compare optional integration against native substepping at equal wall-time and accuracy budgets. Include translation, angular momentum/energy on free bodies, penetration, support/sliding accuracy, and robustness at contact transitions. Extend to nonspherical inertia before claiming generality.
5. Treat RK4 as a smooth-dynamics comparison, not an automatic fourth-order hard-contact method. Impact discontinuities and unilateral constraints need consistent handling. MuJoCo's RK4 results use its continuous/compliant formulation; they cannot simply be transplanted into an impulse-based update.

A useful acceptance criterion is substantially smaller high-spin numerical error at the same compute budget, without degrading rigid-contact enforcement or introducing new energy gain. Resolve the zero-friction issue independently before describing the full contact suite as validated. No new SIMPLE integrator has been implemented in this work.

## Files and rerun commands

```sh
python /workspace/SimulatorComparison/compare.py
python /workspace/SimulatorComparison/contact_benchmarks.py
```

Free-flight figures/table are under `results/`; contact figures, 96-case table, configuration, source hashes and near-zero-friction probe are under `results/contacts/`. Existing SysID datasets and fits were not rerun or overwritten.


## Subsequent numerical prototypes

Optional Python RK2, RK4 and implicit-midpoint free-motion prototypes have since been evaluated; production SIMPLE remains native. See [INTEGRATION_EXPERIMENTS.md](INTEGRATION_EXPERIMENTS.md) for scope, contact-transition results, conservation checks and cost. These are not a compiled SIMPLE engine extension.
