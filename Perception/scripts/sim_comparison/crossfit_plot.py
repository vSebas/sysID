"""Cross-fits on 15 flat slides (simulation only, no noise): poses made by one simulator, friction fitted by another.
Numbers copied from the stored files on Jedi (sim_only_study.json B.scan, crossfit_fine.json, crossfit_isaac.json; smooth-fit friction). Plot only."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MU = np.array([0.2, 0.35, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0])
ORANGE, BLUE = '#e8590c', '#1f77d4'   # colour = the simulator that is fitted: MuJoCo, SIMPLE
PANELS = (
    ('Poses from SIMPLE or MuJoCo', (
        ("MuJoCo fitted to SIMPLE's poses", ORANGE, [0.19981, 0.35038, 0.45132, 0.50163, 0.60284, 0.70621, 0.81718, 1.039]),
        ("SIMPLE fitted to MuJoCo's poses", BLUE, [0.2002, 0.34975, 0.44827, 0.49785, 0.59645, 0.69273, 0.78773, 0.97404]))),
    ('Poses from Isaac Sim', (
        ('MuJoCo fitted', ORANGE, [0.20119, 0.35358, 0.45664, 0.51, 0.60822, 0.72382, 0.82374, 1.03992]),
        ('SIMPLE fitted', BLUE, [0.20131, 0.35349, 0.4548, 0.50443, 0.60572, 0.70748, 0.8088, 1.00978]))),
)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=170, sharey=True)
for ax, (title, series) in zip(axes, PANELS):
    for label, col, fit in series:
        pct = (np.array(fit) / MU - 1) * 100
        ax.plot(MU, pct, '-o', color=col, lw=2, ms=5, mec='white', mew=0.8, label=label)
        ax.annotate(f'{pct[-1]:+.1f}%', (MU[-1], pct[-1]), xytext=(7, 0), textcoords='offset points', va='center', fontsize=9.5, color='0.2')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_title(title, fontsize=10.5, loc='left')
    ax.set_xticks(MU); ax.set_xticklabels([f'{m:g}' for m in MU], fontsize=8)
    ax.set_xlim(0.16, 1.12); ax.set_ylim(-5, 5); ax.grid(alpha=0.25)
    ax.set_xlabel('true friction')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:+.0f}%' if v else '0')
    ax.legend(frameon=False, fontsize=9.5, loc='lower left')
axes[0].set_ylabel('error of the fitted friction')
fig.tight_layout()
fig.savefig(sys.argv[1], facecolor='white')
print('written')
