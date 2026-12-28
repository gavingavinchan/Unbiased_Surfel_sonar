"""777 figures: four-view start / new-optimizer final / old-optimizer final (eval771.fourview, grey = true cube pipes) for XS and MT on Nov18 B and
Nov25 B, and a strict-count panel (old vs new optimizer per cell)."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X775 = E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'; X763 = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
P = json.loads((E / 'outputs/post777.json').read_text()); A = P['arms']; F = E / 'figs'; F.mkdir(exist_ok=True)
NAME = dict(MT='true-cube start, own-law echoes', XS='mapper start, 743-law echoes', MS='mapper start, own-law echoes', XT='true-cube start, 743-law echoes')
def oldfinal(d, h, k):
    return X763 / f'outputs/{d}/arms/final_{h}_s0_TRUE.npz' if k == 'XS' else X775 / f'outputs/{d}/arms/final_{h}_s0_{k}.npz'
for d, h in (('nov18', 'B'), ('nov25', 'B')):
    for k in ('XS', 'MT'):
        a = f'{d}_{h}_{k}'
        if a not in A: continue
        r = A[a]; sp = X763 / f'outputs/{d}/start763_{h}.npz' if k == 'XS' else X775 / f'outputs/{d}/mt_start_{h}.npz'
        mp = {'start': sp, f'calm-step fit (777): {r["strict_final"]}/12': E / f'outputs/{d}/arms/final_{h}_s0_{k}.npz'}
        of = oldfinal(d, h, k)
        if of.exists() and r['old']: mp[f'old optimizer ({"763" if k == "XS" else "775"}): {r["old"]["strict_final"]}/12'] = of
        EV.fourview(None, mp, F / f'777_fourview_{d}_{h}_{k}.png', title=f'{d.capitalize()} {h}, {NAME[k]}: strict pipes {r["strict_start"]} -> {r["strict_final"]}')
cells = [a for a in json.loads((E / 'configs/seal777.json').read_text())['order'] if a in A]
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=110); x = np.arange(len(cells)); w = .38
st = [A[a]['strict_start'] for a in cells]; new = [A[a]['strict_final'] for a in cells]; old = [A[a]['old']['strict_final'] if A[a]['old'] else np.nan for a in cells]
ax.bar(x - w / 2, old, w, color='#bbbbbb', label='old optimizer (775 / 763)'); ax.bar(x + w / 2, new, w, color='#1f77b4', label='calm-step optimizer (777)')
ax.scatter(x, st, marker='_', s=900, color='k', zorder=3, label='start (before fitting)')
for i, a in enumerate(cells):
    if A[a]['lost']: ax.text(x[i] + w / 2, new[i] + .2, f"-{len(A[a]['lost'])}", ha='center', color='#c00', fontsize=10)
ax.set_xticks(x); ax.set_xticklabels([f"{a.split('_')[0].capitalize()} {a.split('_')[1]}\n{a.split('_')[2]}" for a in cells], fontsize=9)
ax.set_ylabel('strict pipes found (of 12)'); ax.set_ylim(0, 13); ax.axhline(12, color='0.7', lw=.8, ls=':'); ax.legend(loc='upper center', fontsize=9, ncol=3)
ax.set_title('Simulated cube: strict pipes after the 300-s fit, old vs calm-step optimizer\nMT/XT = start on the true cube; MS/XS = mapper start; red = pipes lost from the start', fontsize=11)
fig.tight_layout(); fig.savefig(F / '777_strict_old_vs_new.png'); plt.close(fig); print('ok')
# loss excess over the true cube (gate O1 allows +1e-4)
mt = [a for a in cells if a.endswith('_MT')]
fig, ax = plt.subplots(figsize=(8, 5), dpi=110); x = np.arange(len(mt))
ex_old = [A[a]['old']['loss_final'] - A[a]['truth_loss_same_frames'] for a in mt]; ex_new = [A[a]['loss_final'] - A[a]['truth_loss_same_frames'] for a in mt]
ax.bar(x - w / 2, ex_old, w, color='#bbbbbb', label='old optimizer (775)'); ax.bar(x + w / 2, ex_new, w, color='#1f77b4', label='calm-step optimizer (777)')
ax.axhline(1e-4, color='#c00', lw=1.5, ls='--', label='gate O1 allowance (+0.0001)')
for i in range(len(mt)):
    ax.text(x[i] - w / 2, ex_old[i], f'+{ex_old[i]:.4f}', ha='center', va='bottom', fontsize=10); ax.text(x[i] + w / 2, ex_new[i], f'+{ex_new[i]:.4f}', ha='center', va='bottom', fontsize=10)
ax.set_xticks(x); ax.set_xticklabels([f"{a.split('_')[0].capitalize()} {a.split('_')[1]}, start on true cube" for a in mt]); ax.set_ylabel('final fit loss minus true-cube loss')
ax.set_title('Both fits still climb away from the true cube (loss goes up)\nown-law simulated echoes, same frames, 300-s fit', fontsize=11); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(F / '777_loss_excess_over_truth.png'); plt.close(fig); print('ok2')
