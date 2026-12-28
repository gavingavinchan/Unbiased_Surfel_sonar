"""763 figures: four-view synthetic scene / start / final per half (6), sim-vs-real strict pipes chart (main picture)."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = json.loads((E / 'outputs/post763.json').read_text()); H = P['halves']; real = {(r['dive'].lower(), r['half']): r for r in P['real_three_dive_table']}
NM = dict(nov25='Nov25', dec8='Dec8', nov18='Nov18')
for k, r in H.items():
    d, h = k.split('_')
    EV.fourview(None, {'start (converted sim map)': E / f'outputs/{d}/start763_{h}.npz', 'free fit, seed 0': E / f'outputs/{d}/arms/final_{h}_s0_TRUE.npz'},
                E / f'figs/763_fourview_{d}_{h}.png', f'SIMULATION {NM[d]} half {h}: strict {r["strict_start"]} -> {r["strict_final"]} of 12')
fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), dpi=110, sharey=True)
keys = list(H); x = np.arange(len(keys))
for ax, (title, get) in zip(axs, (('SIMULATED perfect cube (this run)', lambda k: (H[k]['strict_start'], H[k]['strict_final'])),
                                  ('REAL pool cube (774 / 759 / 760)', lambda k: (real[tuple(k.split('_'))]['strict_start'], real[tuple(k.split('_'))]['strict_free'])))):
    v = np.array([get(k) for k in keys])
    b0 = ax.bar(x - .2, v[:, 0], .38, color='0.65', label='start'); b1 = ax.bar(x + .2, v[:, 1], .38, color='#1f77b4', label='after free fit')
    ax.bar_label(b0, fontsize=9); ax.bar_label(b1, fontsize=9)
    ax.axhline(8, color='k', ls='--', lw=1); ax.text(-.4, 8.2, 'twin bar: 8 of 12', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f'{NM[k.split("_")[0]]}\n{k.split("_")[1]}' for k in keys]); ax.set_ylim(0, 12.5); ax.set_title(title, fontsize=11); ax.legend(fontsize=9, loc='upper right')
axs[0].set_ylabel('strict pipes found (10 mm / 2°), of 12')
fig.suptitle('Free-surfel fit, same recipe: simulation vs real, per dive half'); fig.tight_layout(); fig.savefig(E / 'figs/763_sim_vs_real.png'); plt.close(fig)
print('ok')
