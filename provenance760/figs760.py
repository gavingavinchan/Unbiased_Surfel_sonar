"""760 figures: four-view reference/start/final per half + scoreboard chart."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sc = lambda l, h: json.loads((E / f'outputs/score760_{l}_{h}.json').read_text())
for h in 'AB':
    EV.fourview(None, {'start (k=8 profile)': E / f'outputs/start760_{h}.npz', 'free fit, seed 0': E / f'outputs/arms/final_{h}_s0_TRUE.npz'},
                E / f'figs/760_fourview_{h}.png', f'Nov18 half {h}: grey = cube pipes, red = start, blue = free fit')
# scoreboard
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=110)
labs = ['start', 'no motion', 'free fit']; keys = ['start', 'final_NOMOTION', 'final_TRUE']
for ax, tier, nm in ((axs[0], 'strict_historical_lib744_10mm_2deg', 'strict 10 mm / 2°'), (axs[1], 'published30_pipe_table_v1', '30 mm table')):
    for j, h in enumerate('AB'):
        v = [sc(k, h)['readout']['active'][tier]['found'] for k in keys]
        b = ax.bar(np.arange(3) + j * .38, v, .36, label=f'half {h}', color=['#4c72b0', '#dd8452'][j])
        ax.bar_label(b, fontsize=10)
    ax.axhline(3, color='k', ls='--', lw=1); ax.text(2.6, 3.1, 'bar: 3', fontsize=9)
    ax.set_xticks(np.arange(3) + .19); ax.set_xticklabels(labs); ax.set_ylim(0, 12.5); ax.set_ylabel('pipes found (of 12)'); ax.set_title(nm); ax.legend(fontsize=9)
fig.suptitle('Nov18 free-surfel fit, seed 0, stride 8: pipes found'); fig.tight_layout(); fig.savefig(E / 'figs/760_pipe_counts.png'); plt.close(fig)
print('ok')
