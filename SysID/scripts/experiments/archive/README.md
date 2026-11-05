# Historical experiments

These studies are outside the current supplied-state CEM workflow. Code and YAML settings are retained for reference and possible reuse. Dataset/result folders have not moved.

| Files | Earlier study |
|---|---|
| `toss_motions.py` / YAML | Optimizer tuning and motion comparison. |
| `multi_toss.py` / YAML | Original shared-parameter experiment. |
| `posterior.py` / YAML, `bayesian.py` | Original conditional/joint emcee inference implementation and runner. |
| `plot_saved_results.py` | Replay/plot the earlier result layout. |
| `rk4_baseline.py`, `cem_refinement.py` / YAML | Initial RK4 baseline and CEM budget study. |
| `release_states.py` / YAML | Supplied versus pose-estimated initialization. |
| `joint_release.py`, `joint_model.py` / YAML | Joint state/friction refinement. |
| `joint_posterior.py` / YAML | Joint Bayesian pilot. |
| `forward_sensitivity.py` | Numerical sensitivity diagnostic around previous fitted states. |

Run from `/workspace/SysID/scripts`, for example:

```sh
python -u experiments/archive/toss_motions.py
```

The joint refinement runner reads `joint_release.yaml`. To select the retained CMA-ES or continuation configuration, replace that YAML's contents with one of:

```yaml
configuration: joint_cmaes.yaml
```

```yaml
configuration: horizon_continuation.yaml
```

Those two configurations now use the shared driver; their forwarding-only Python wrappers were removed. The old viewer with a hardcoded dated result path was also removed. Use the normal YAML-driven `cube_sysid.py` visualization for current runs.

`bayesian.py` is retained as one implementation file. `joint_model.py` contains the joint-refinement library and is not a separate runnable experiment. The root `release_state.py` remains available for optional initialization in the main workflow.

Original source-identity checks still apply. Old checkpoints may reject current code; restore the corresponding version or choose new output paths rather than changing recorded hashes. Moving this code does not imply that the unsuccessful joint-posterior pilots became validated.
