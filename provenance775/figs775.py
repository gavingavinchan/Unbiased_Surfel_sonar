"""775 figures: four-view start/final pictures (eval771.fourview, unchanged) and the 2x2 strict-count grid per half."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = json.loads((E / 'outputs/post775.json').read_text()); A = P['arms']; XS = P['xs_reused_763']; F = E / 'figs'; F.mkdir(exist_ok=True)
for d, h in (('nov18', 'B'), ('nov25', 'B')):
    for k in ('MS', 'MT'):
        a = f'{d}_{h}_{k}'
        if a not in A: continue
        r = A[a]; EV.fourview(None, {'start': E / f'outputs/{d}/{k.lower()}_start_{h}.npz', 'final (300 s fit)': E / f'outputs/{d}/arms/final_{h}_s0_{k}.npz'},
                              F / f'775_fourview_{d}_{h}_{k}.png', title=f'{d.capitalize()} {h}, {"mapper start" if k == "MS" else "true-cube start"}, own-law echoes: strict pipes {r["strict_start"]} -> {r["strict_final"]}')
halves = [('nov18', 'B'), ('nov25', 'B'), ('dec8', 'A'), ('dec8', 'B'), ('nov18', 'A'), ('nov25', 'A')]
fig, axs = plt.subplots(2, 3, figsize=(11, 7.6), dpi=110)
for ax, (d, h) in zip(axs.ravel(), halves):
    cells = {('M', 'map'): A.get(f'{d}_{h}_MS'), ('M', 'truth'): A.get(f'{d}_{h}_MT'), ('X', 'truth'): A.get(f'{d}_{h}_XT'), ('X', 'map'): XS.get(f'{d}_{h}')}
    for i, fr in enumerate(('M', 'X')):
        for j, s in enumerate(('map', 'truth')):
            c = cells[(fr, s)]
            if c is None: txt, col = 'not in design', '0.9'
            else:
                lost = len(c['lost']) if isinstance(c['lost'], list) else 0; txt = f"{c['strict_start']} -> {c['strict_final']}\n{'lost ' + str(lost) if lost else 'none lost'}"
                col = '#f4b6b6' if lost or c['strict_final'] < c['strict_start'] else ('#b9e3b9' if c['strict_final'] > c['strict_start'] else '#f2f2c8')
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=col, ec='k')); ax.text(j + .5, 1.5 - i, txt, ha='center', va='center', fontsize=12)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_xticks([.5, 1.5]); ax.set_xticklabels(['mapper start', 'true-cube start'])
    ax.set_yticks([1.5, .5]); ax.set_yticklabels(['own-law\nechoes', '743-law\nechoes\n(763)']); ax.set_title(f'{d.capitalize()} half {h}', fontsize=12)
fig.suptitle('Strict pipes (of 12) before -> after the 300-s free-surfel fit', fontsize=13); fig.tight_layout(); fig.savefig(F / '775_strict_2x2.png'); plt.close(fig)
print('ok')
