"""Time series of a whitepaper_rollouts_<camera>.npz: per throw, distance along the slide and heading change against time, observed and simulated.
  $D/sim_env/bin/python scripts/sim_comparison/whitepaper_rollouts_plot.py [FILE.npz]     # writes FILE_distance.png and FILE_heading.png"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

f = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/tests/sim_comparison/whitepaper_rollouts_left.npz')
d = np.load(f)
throws = sorted({k.split('/')[1] for k in d.files if k.startswith('obs/')})
sims = [s for s in ('simple', 'mujoco', 'isaac') if any(k.startswith(s + '/') for k in d.files)]
LABEL = dict(simple='SIMPLE', mujoco='MuJoCo', isaac='Isaac Sim')
STYLE = dict(simple=dict(color='#1f77d4', lw=2.2), mujoco=dict(color='#e8590c', lw=1.3, ls=(0, (4, 2))), isaac=dict(color='#1e9e6a', lw=1.3, ls=(0, (1, 1.5))))
mu = float(d['friction'])


def heading(q):
    R = Rotation.from_quat(q).as_matrix()
    return np.degrees(np.unwrap(np.arctan2(R[..., 1, 0], R[..., 0, 0])))


def figure(kind):
    cols = 5; rows = int(np.ceil(len(throws) / cols))
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.25 * rows + 0.9), dpi=140, sharex=True)
    axes = np.atleast_2d(axes)
    for ax in axes.flat[len(throws):]:
        ax.axis('off')
    handles = {}
    for ax, th in zip(axes.flat, throws):
        to, po, qo = d[f'obs/{th}/times'], d[f'obs/{th}/positions'], d[f'obs/{th}/quaternions']
        u = po[-1, :2] - po[0, :2]; u = u / np.linalg.norm(u)
        end = ''
        for s in sims:
            ts, ps, qs = d[f'{s}/{th}/times'], d[f'{s}/{th}/positions'], d[f'{s}/{th}/quaternions']
            if kind == 'distance':
                y = (ps[:, :2] - po[0, :2]) @ u * 1000
                yo = (po[:, :2] - po[0, :2]) @ u * 1000
            else:
                y = heading(qs) - heading(qs)[0]
                yo = heading(qo) - heading(qo)[0]
            handles[LABEL[s]], = ax.plot(ts, y, **STYLE[s])
            e = np.interp(to[-1], ts, y) - yo[-1]
            end += f'{e:+.1f} / '
        handles['observed'], = ax.plot(to, yo, 'o', color='k', ms=3.2, mec='white', mew=0.5, zorder=5)
        ax.axvline(to[-1], color='0.6', lw=0.7, ls=':')
        ax.set_title(th[-8:], fontsize=8.5, loc='left', pad=2)
        unit = 'mm' if kind == 'distance' else 'deg'
        ax.set_title(f'{end.strip(" /")} {unit}', fontsize=7.5, loc='right', pad=2, color='0.25')
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel('seconds since the first slide frame')
    for r in range(rows):   # x labels also under the last filled panel of each column
        for c in range(cols):
            if r * cols + c < len(throws) and (r + 1) * cols + c >= len(throws):
                axes[r, c].set_xlabel('seconds since the first slide frame'); axes[r, c].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel('distance along the slide (mm)' if kind == 'distance' else 'heading change (deg)')
    title = ('Distance along the slide' if kind == 'distance' else 'Turn of the box about the vertical') + \
        f': white paper, {f.stem.split("_")[-1]} camera, measured start states, friction {mu:.4f}. Dotted line: last observed frame. Top right of each panel: error there (' + ' / '.join(LABEL[s] for s in sims) + ').'
    fig.suptitle(title, fontsize=10.5, x=0.01, ha='left')
    fig.legend(handles.values(), handles.keys(), loc='center', ncol=1, frameon=False, fontsize=10, bbox_to_anchor=(0.9, 0.14))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = f.with_name(f'{f.stem}_{kind}.png')
    fig.savefig(out, facecolor='white')
    print('written', out)


figure('distance')
figure('heading')
