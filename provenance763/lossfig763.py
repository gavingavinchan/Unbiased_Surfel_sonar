"""763 diagnostic figure + table: TRAIN loss of profiled start, final free fit and the true-axis surfel map (same profile, same frames)."""
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = Path(__file__).resolve().parents[1]; P = json.loads((E / 'outputs/post763.json').read_text())['halves']; NM = dict(nov25='Nov25', dec8='Dec8', nov18='Nov18')
rows = []
for k, r in P.items():
    d, h = k.split('_'); t = json.loads((E / f'outputs/diag/truthprof763_{d}.json').read_text())['results'][h]['loss_truth']
    rows.append(dict(half=k, start=r['arm']['loss_start'], final=r['arm']['loss_final'], truth=t, final_below_truth=r['arm']['loss_final'] < t))
(E / 'outputs/diag/loss_table763.json').write_text(json.dumps(rows, indent=1)); print(json.dumps(rows, indent=1))
fig, ax = plt.subplots(figsize=(9, 4.4), dpi=110); x = np.arange(len(rows))
for j, (key, col, lab) in enumerate((('start', '0.65', 'start (seed map)'), ('final', '#1f77b4', 'after free fit'), ('truth', '#2ca02c', 'true cube axes (diagnostic)'))):
    v = [r[key] for r in rows]; b = ax.bar(x + (j - 1) * .27, v, .26, color=col, label=lab); ax.bar_label(b, fmt='%.3f', fontsize=7, rotation=90, padding=2)
ax.set_xticks(x); ax.set_xticklabels([f'{NM[r["half"].split("_")[0]]} {r["half"].split("_")[1]}' for r in rows]); ax.set_ylim(.15, .40); ax.set_ylabel('training loss (lower = images fit better)')
ax.set_title('SIMULATION: the fitting loss prefers the drifted surfels to the true cube'); ax.legend(fontsize=8, loc='lower right'); fig.tight_layout(); fig.savefig(E / 'figs/763_loss_truth_vs_fit.png'); plt.close(fig)
