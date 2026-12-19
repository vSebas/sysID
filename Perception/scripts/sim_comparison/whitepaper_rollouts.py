"""White-paper throws (collection232 run 16, one recording) rolled out in several simulators from the same measured start states.

Only the simulator changes. Per throw: the start state measured from the recording (mujoco_fit.load_fit: first observed slide pose plus the
local-fit start velocities, lifted out of the table), one friction for all, the box / time step of the fit config. Nothing is fitted.

Run on Jedi from Perception/ (SIMPLE in its container and Isaac Sim in isaac_env are started as workers by the lines of run_jedi.sh):
  cd /data/franka/sebasmp/sysID/Perception
  source <(head -n -1 scripts/sim_comparison/run_jedi.sh)                    # SIMPLE and MuJoCo
  nice -n 19 $D/sim_env/bin/python scripts/sim_comparison/whitepaper_rollouts.py
With Isaac Sim as well: before the source line,  export ISAAC=1 ISAAC_CPUS=40-43
Options:
  --camera left|right     whose measured start states and observed poses (default left)
  --friction 0.35         the friction for every simulator (default: the stored EKI friction of that camera)
  --sims simple,mujoco    which simulators (default: all that this run has)
  --throws 0,3,7          positions of the throws to run (default: all)
  --extra 0.3             seconds simulated after the last observed row, so that the box is at rest (default 0.3)
  --out FILE.npz          default results/tests/sim_comparison/whitepaper_rollouts_<camera>.npz
Output: a table on the screen and the .npz with, per throw, the observed series (obs/<throw>/times, positions, quaternions), the start state
(start/<throw>/...) and per simulator the simulated series (<sim>/<throw>/times, positions, quaternions; table frame, m, xyzw), plus 'friction'.
Table columns per simulator: distance travelled along the slide (mm) and the error at the last observed row along the slide, in mm and in % of
the observed slide distance (positive = the simulated box is ahead).
"""
import sys
sys.dont_write_bytecode = True
import argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, 'scripts/sim_comparison')
import mujoco_fit as M   # noqa: E402  the simulators and the loading of the stored fits

NAMES = M.FITS['white_paper']   # camera -> name of the stored white-paper fit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', choices=list(NAMES), default='left')
    ap.add_argument('--friction', type=float)
    ap.add_argument('--sims')
    ap.add_argument('--throws')
    ap.add_argument('--extra', type=float, default=0.3)
    ap.add_argument('--out')
    a = ap.parse_args()
    sims = a.sims.split(',') if a.sims else list(M.SIMS)
    missing = [s for s in sims if s not in M.SIMS]
    if missing:
        sys.exit(f'not available in this run: {missing}; available: {list(M.SIMS)} (Isaac Sim needs ISAAC=1 before the source line)')
    name = NAMES[a.camera]
    cfg, throws, starts = M.load_fit(name)
    mu = a.friction if a.friction is not None else float(M.eki_reference(name)['friction'])
    pick = [int(i) for i in a.throws.split(',')] if a.throws else range(len(throws))
    out = Path(a.out or f'results/tests/sim_comparison/whitepaper_rollouts_{a.camera}.npz')
    data = dict(friction=np.float64(mu))
    print(f'white paper, {a.camera} camera ({name}), friction {mu:.4f}, simulators: {", ".join(sims)}')
    print(f'{"throw":28s} {"observed":>9s}  ' + '  '.join(f'{s + ": travel, error mm, %":>30s}' for s in sims))
    errs = {s: [] for s in sims}
    for i in pick:
        th, st = throws[i], starts[i]
        key = th['name']
        for k in ('times', 'positions', 'quaternions'):
            data[f'obs/{key}/{k}'] = np.asarray(th[k], float)
        for k, v in st.items():
            data[f'start/{key}/{k}'] = np.asarray(v, float)
        d = th['positions'][-1][:2] - th['positions'][0][:2]
        dist = float(np.linalg.norm(d)); u = d / dist
        line = f'{key:28s} {1000 * dist:7.1f}mm  '
        for s in sims:
            V = M.SIMS[s]
            times, qs = V.rollout(cfg, mu, st, float(th['times'][-1]) + a.extra)
            data[f'{s}/{key}/times'], data[f'{s}/{key}/positions'], data[f'{s}/{key}/quaternions'] = times, qs[:, :3], qs[:, 3:]
            p, _ = V.sample(times, qs, th['times'])
            travel = float((qs[-1, :2] - qs[0, :2]) @ u)
            e = float((p[-1, :2] - th['positions'][-1][:2]) @ u)
            errs[s].append(100 * e / dist)
            line += f'{1000 * travel:12.1f} {1000 * e:+8.1f} {100 * e / dist:+7.1f}  '
        print(line)
    print('mean of |error| in %: ' + ', '.join(f'{s} {np.mean(np.abs(errs[s])):.2f}' for s in sims))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print('written', out)


if __name__ == '__main__':
    main()
