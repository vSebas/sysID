# Simulator comparisons

## Start here: two separate comparisons

Open these folders under `results/`:

1. `1 - NATIVE SIMPLE VS MUJOCO`: native SIMPLE versus our MuJoCo baseline (implicitfast integrator, Newton solver).
2. `2 - IMPROVED SIMPLE VS MUJOCO`: the same baseline plus improved SIMPLE (RK4 flight / native contact). Native SIMPLE remains as a dashed reference; MuJoCo RK4 is also shown to isolate the integrator effect.

Each contains `free_flight.png`, `contacts.png`, `contact_energy.png`, matching CSV tables and a short README. Colors are consistent: native SIMPLE gray, improved SIMPLE green, MuJoCo implicitfast blue, MuJoCo RK4 purple. Analytic motion is only an error reference. Penetration compares rigid and compliant models and does not rank physical accuracy; the zero-friction anomaly is still present.

These overview figures reuse the saved studies at common timesteps (1, 0.5, 0.25 ms), after checking matching native baselines. To regenerate only these figures:

```sh
python /workspace/SimulatorComparison/plot_comparisons.py
```

Solver and integrator are separate choices. Keep SIMPLE's existing ADMM contact solver and the selected RK4-flight/native-contact cube wrapper. Keep Newton as the MuJoCo contact solver and implicitfast as its general baseline integrator. MuJoCo 3.16.0 factory defaults were verified locally: Newton solver, Euler integrator, pyramidal cone. Our model explicitly chooses implicitfast and an elliptic cone; it is not a factory-default MuJoCo configuration. See the [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option) and [integration guidance](https://mujoco.readthedocs.io/en/stable/computation/index.html#numerical-integration).

Both scripts use native SIMPLE stepping. No analytic trajectory is inserted into either simulator. Analytic solutions are used only as independent references where applicable. Measurement noise and parameter fitting are excluded.

Inside the existing Docker container, from any directory:

```sh
python /workspace/SimulatorComparison/compare.py
python /workspace/SimulatorComparison/contact_benchmarks.py
```

## Free flight

`compare.py` reads `config.yaml`: 3 spin rates, 4 timesteps and 3 methods (SIMPLE, MuJoCo implicitfast, MuJoCo RK4). The raised cube stays out of contact. The reference is analytic translation and constant-spin rotation of a uniform cube.

Outputs under `results/`: `trajectories.png`, `error_vs_time.png`, `error_vs_timestep.png`, `summary.csv` and the used `config.yaml`.

## Contacts

`contact_benchmarks.py` reads `contacts.yaml`: rest, frictionless slide, Coulomb slide, normal drop, tilted drop and fast toss. Each runs at 4 timesteps with SIMPLE, MuJoCo implicitfast, MuJoCo RK4, and a stiffer MuJoCo implicitfast contact variant. The 5 ms/20 ms labels describe the MuJoCo contact time constant, not the simulation timestep. SIMPLE uses its existing rigid contact configuration.

Outputs under `results/contacts/`:

- `contact_motion.png`: support/sliding/drop motion and energy changes.
- `penetration.png`: geometric penetration versus timestep.
- `self_convergence.png`: position difference against each method's own finest run. The finest run is not ground truth.
- `contact_forces.png`: solver normal and tangential force samples. RK4 samples come from its final dynamics stage; they are not step-averaged impulses. Peak force is not an accuracy ranking.
- `summary.csv`: all 96 cases and diagnostic metrics.
- `zero_friction_probe.csv`: six additional SIMPLE runs near zero friction, investigating unexpected vertical energy gain.
- `config.yaml`, `metadata.json`: used settings, engine versions and source hashes.

MuJoCo uses normal-only contact (`condim=1`) for zero-friction cases; its frictional contact model otherwise clamps zero friction to a small positive coefficient. Positive-friction cases use `condim=3`, with rolling/torsional friction disabled.

These are numerical/model diagnostics, not experimental validation against real objects. Finite penetration in a compliant contact model is not by itself an implementation error. Ideal rigid-slide/drop curves are limiting-case references; long-horizon tossing differences can also reflect sensitivity to contact events. The energy diagnostic tracks kinetic plus gravitational energy and omits stored compliant-contact energy; it is not a detailed compliant-energy balance.

See `ASSESSMENT.md` for findings and integration recommendations. Rerunning overwrites only the corresponding comparison outputs; existing SysID datasets/fits are untouched.

## Optional integration experiments

`integration_methods.py` contains RK2, RK4 and implicit-midpoint numerical free-motion prototypes, with native SIMPLE updates on active-contact steps. The implementation is shared with `SysID/scripts/models/free_motion.py`; the cube YAML selects its RK4 free-motion/native-contact option. Native benchmark constructors remain native. No analytic trajectory is inserted. Run `python /workspace/SimulatorComparison/integrator_experiments.py`; settings are in `integrators.yaml` and outputs in `results/integration_methods/`. Read `INTEGRATION_EXPERIMENTS.md` for measured accuracy, cost, scope and compatibility limits.
