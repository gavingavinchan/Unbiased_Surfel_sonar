"""760: all-three-dive outcome table + chart from SAVED rows only (774 Nov25, 759 Dec8, 760 Nov18). No refit, no rescoring."""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X = Path(__file__).resolve().parents[2]
D = [('Nov25', '774', next(X.glob('774-*'))), ('Dec8', '759', next(X.glob('759-*'))), ('Nov18', '760', next(X.glob('760-*')))]
rows = []
for dive, n, p in D:
    ho = json.loads((p / f'outputs/heldout{n}.json').read_text())
    for h in 'AB':
        s = {k: json.loads((p / f'outputs/score{n}_{k}_{h}.json').read_text()) for k in ('start', 'final_NOMOTION', 'final_TRUE')}
        st = lambda k, t: s[k]['readout']['active'][t]['found_pipes']
        S0, S1 = set(st('start', 'strict_historical_lib744_10mm_2deg')), set(st('final_TRUE', 'strict_historical_lib744_10mm_2deg'))
        d = ho[f'{h}_predicts_{"B" if h == "A" else "A"}']['diff']['TRUE-NOMOTION']
        rows.append(dict(dive=dive, half=h, brief=n, strict_start=len(S0), strict_nomotion=len(st('final_NOMOTION', 'strict_historical_lib744_10mm_2deg')), strict_free=len(S1),
                         t30_start=len(st('start', 'published30_pipe_table_v1')), t30_free=len(st('final_TRUE', 'published30_pipe_table_v1')),
                         lost=sorted(S0 - S1), gained=sorted(S1 - S0), heldout_free_minus_nomotion=d['point'], ci95=d['ci95'],
                         c41_start=s['start']['fixed_checks']['corrected41']['echo'], c41_free=s['final_TRUE']['fixed_checks']['corrected41']['echo'],
                         v1_start=s['start']['fixed_checks']['v1_nominal']['echo'], v1_free=s['final_TRUE']['fixed_checks']['v1_nominal']['echo'],
                         passes=bool(len(S1) >= 3 and not (S0 - S1) and len(S1) > len(S0) and d['point'] > 0)))
(X / '760-real-nov18-unchanged-free-surfel-fit/outputs/three_dive_table.json').write_text(json.dumps(rows, indent=1))
md = ['| Dive / half (brief) | Strict start → no motion → free | 30 mm start → free | Lost / gained strict | Held-out free − no motion [95%] | corrected41 start → free | v1 start → free | Half passes |', '|---|---|---|---|---|---|---|---|']
for r in rows:
    md.append(f"| {r['dive']} {r['half']} ({r['brief']}) | {r['strict_start']} → {r['strict_nomotion']} → **{r['strict_free']}** | {r['t30_start']} → {r['t30_free']} | {', '.join(r['lost']) or '–'} / {', '.join(r['gained']) or '–'} | {r['heldout_free_minus_nomotion']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['c41_start']:.3f} → {r['c41_free']:.3f} | {r['v1_start']:.3f} → {r['v1_free']:.3f} | {'yes' if r['passes'] else 'no'} |")
(X / '760-real-nov18-unchanged-free-surfel-fit/outputs/three_dive_table.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120); x = np.arange(len(rows))
ax.bar(x - .2, [r['strict_start'] for r in rows], .38, label='start (seed map)', color='#9e9e9e'); b = ax.bar(x + .2, [r['strict_free'] for r in rows], .38, label='after free fit', color='#2b6cb0')
ax.bar_label(b, fontsize=11); ax.axhline(3, color='k', ls='--', lw=1); ax.text(len(rows) - .6, 3.1, 'bar: 3 strict', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"{r['dive']}\nhalf {r['half']}" for r in rows], fontsize=10); ax.set_ylabel('pipes found within 10 mm / 2° (of 12)'); ax.set_ylim(0, 7)
ax.set_title('Free-surfel fit on three real dives (seed 0): strict pipes before and after'); ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(X / '760-real-nov18-unchanged-free-surfel-fit/figs/760_three_dives.png'); print('ok')
