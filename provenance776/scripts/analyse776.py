"""776 analysis: pool halves per dive, apply the sealed decision (configs/seal776.json), tables -> outputs/analysis776.json + outputs/tables776.md"""
import json, hashlib
from pathlib import Path
import numpy as np
E = Path(__file__).resolve().parents[1]; R = E.parents[1]
SEAL = json.loads((E / 'configs/seal776.json').read_text())
assert hashlib.sha256((E / 'configs/seal776.json').read_bytes()).hexdigest() == (E / 'configs/seal776.sha256').read_text().split()[0]
DIVES = ('nov25', 'dec8', 'nov18'); TYPES = ['top_corner', 'bottom_corner', 'pipe', 'ball', 'cord']; COMPACT = ['top_corner', 'bottom_corner', 'ball', 'cord']
C = {f.stem: json.loads(f.read_text()) for f in (E / 'outputs/census').glob('*.json')}
P = {(w, d): json.loads((E / f'outputs/prof776_{w}_{d}.json').read_text()) for w in ('real', 'twin') for d in DIVES}
EXP = {'nov25': ('774-nov25-free-surfel-pairs-after-recosting-772s-forecast', 'start774'), 'dec8': ('759-real-dec8-unchanged-free-surfel-fit', 'start759'), 'nov18': ('760-real-nov18-unchanged-free-surfel-fit', 'start760')}
L763 = {x['half']: x for x in json.loads((R / 'experiments/763-simulated-twin-of-the-free-surfel-real-cube-fit/outputs/diag/loss_table763.json').read_text())}
out = dict(losses=[], halves={}, dives={}, decision={})
# ---- losses and half availability
for w in ('real', 'twin'):
    for d in DIVES:
        for h in 'AB':
            pr = P[(w, d)]['results'][h]; avail = pr['coef_finite'] and pr['obj_energy'] > 0
            if w == 'real':
                ex, st = EXP[d]
                ls = json.loads(str(np.load(R / f'experiments/{ex}/outputs/{st}_{h}.npz')['info']))['loss']
                lf = json.loads(str(np.load(R / f'experiments/{ex}/outputs/arms/final_{h}_s0_TRUE.npz')['info']))['loss']
                o = dict(world=w, half=f'{d}_{h}', start=ls, free_final=lf, truth=pr['loss_truth'])
            else:
                q = L763[f'{d}_{h}']; o = dict(world=w, half=f'{d}_{h}', start=q['start'], free_final=q['final'], truth=pr['loss_truth'], truth_763=q['truth'],
                                              reproduces_763=abs(pr['loss_truth'] - q['truth']) <= 1e-6, abs_diff=abs(pr['loss_truth'] - q['truth']))
            o.update(truth_beats_start=o['truth'] < o['start'], truth_beats_free_final=o['truth'] < o['free_final'], available=avail, frames=pr['frames'],
                     coef_obj=pr['coef_obj'], threshold=C[f'{w}_{d}_{h}']['threshold'])
            out['losses'].append(o)
avail = {(o['world'], o['half']): o['available'] for o in out['losses']}


def pool(w, d, g):
    acc = {}
    for h in 'AB':
        if not avail[(w, f'{d}_{h}')]: continue
        for k, v in C[f'{w}_{d}_{h}'][g].items(): acc[k] = acc.get(k, 0.) + v
    return acc


def shares(a, sign='pos', en='e2', classes=TYPES):
    tot = a[f'{sign}|{en}|total']; amb = a[f'{sign}|{en}|ambiguous']; un = tot - amb
    o = dict(total=tot, unambiguous_total=un, ambiguous_share=amb / tot if tot else np.nan, none_share_of_unamb=a[f'{sign}|{en}|none'] / un if un else np.nan, cls={})
    for t in classes:
        an, u = a[f'{sign}|{en}|any|{t}'], a[f'{sign}|{en}|unamb|{t}']
        o['cls'][t] = dict(attributed=an, unambiguous=u, unamb_fraction=u / an if an else np.nan, available=bool(an > 0 and u / an >= .5),
                           share_of_unamb=u / un if un else np.nan, attributed_share_of_total=an / tot if tot else np.nan,
                           opportunity_any=a[f'opp|any|{t}'] / a['opp|all'], opportunity_unamb=a[f'opp|unamb|{t}'] / a['opp|all'])
    o['compact_share'] = sum(o['cls'][t]['share_of_unamb'] for t in COMPACT if t in o['cls'] and o['cls'][t]['available'])
    o['compact_available'] = [t for t in COMPACT if t in o['cls'] and o['cls'][t]['available']]
    o['corner_share'] = sum(o['cls'][t]['share_of_unamb'] for t in ('top_corner', 'bottom_corner'))
    # sensitivity: compact-only ambiguous pixels (no pipe) counted as compact
    o['compact_share_incl_compact_only_ambiguous'] = (sum(o['cls'][t]['unambiguous'] for t in COMPACT if t in o['cls']) + a[f'{sign}|{en}|ambiguous_compact_only']) / tot if tot else np.nan
    return o


for w in ('real', 'twin'):
    cls = TYPES if w == 'real' else TYPES[:3]
    for d in DIVES:
        A, N = pool(w, d, 'actual'), pool(w, d, 'null45')
        if not A: out['dives'][f'{w}_{d}'] = dict(available=False); continue
        r = dict(available=True)
        for sign in ('pos', 'neg'):
            for en in ('e2', 'e1'):
                r[f'{sign}_{en}'] = dict(actual=shares(A, sign, en, cls), null45=shares(N, sign, en, cls))
        r['pipeshell'] = {s: dict(actual=A[f'pos|e2|pipeshell|{s}'] / A['pos|e2|total'], null45=N[f'pos|e2|pipeshell|{s}'] / N['pos|e2|total'],
                                  actual_unamb=A[f'pos|e2|pipeshell_unamb|{s}'] / A['pos|e2|total']) for s in (10, 30, 60)}
        r['target_energy_share'] = dict(actual={t: A[f'tgt|e2|any|{t}'] / A['tgt|e2|total'] for t in cls}, null45={t: N[f'tgt|e2|any|{t}'] / N['tgt|e2|total'] for t in cls})
        inst = {}
        for g, G in (('actual', A), ('null45', N)):
            for k, v in G.items():
                if '|inst|' in k and k.startswith(('pos|e2', 'neg|e2')):
                    sign, _, _, kind, nm, mode = k.split('|'); inst.setdefault(f'{sign}|{kind}|{nm}', {})[f'{g}_{mode}'] = v / G[f'{sign}|e2|total']
                if k.startswith('opp|inst|'):
                    _, _, kind, nm = k.split('|'); inst.setdefault(f'pos|{kind}|{nm}', {})[f'{g}_opp'] = v / G['opp|all']
        r['instances'] = inst
        a, n = r['pos_e2']['actual'], r['pos_e2']['null45']
        r['compact'] = dict(share=a['compact_share'], null=n['compact_share'], ratio=a['compact_share'] / n['compact_share'] if n['compact_share'] > 0 else np.inf,
                            available_classes=a['compact_available'], null_available_classes=n['compact_available'])
        r['corner'] = dict(share=a['corner_share'], null=n['corner_share'], ratio=a['corner_share'] / n['corner_share'] if n['corner_share'] > 0 else np.inf)
        if w == 'real' and not a['compact_available']: r['available'] = False; r['why'] = 'no compact class available'
        out['dives'][f'{w}_{d}'] = r
# ---- sealed decision
rd = [out['dives'][f'real_{d}'] for d in DIVES]; av = [x for x in rd if x.get('available')]
pc = [x['compact']['share'] >= .30 and x['compact']['ratio'] >= 2 for x in av]; ext = [x['compact']['ratio'] < 2 for x in av]
if len(av) < 2: br = 'UNAVAILABLE'
elif all(pc): br = 'COMPACT'
elif all(ext): br = 'EXTENDED'
else: br = 'MIXED'
out['decision'] = dict(branch=br, available_dives=[d for d in DIVES if out['dives'][f'real_{d}'].get('available')],
                       per_dive={d: dict(compact_share=out['dives'][f'real_{d}']['compact']['share'], null=out['dives'][f'real_{d}']['compact']['null'],
                                         ratio=out['dives'][f'real_{d}']['compact']['ratio'],
                                         verdict=('UNAVAILABLE (' + out['dives'][f'real_{d}'].get('why', '') + ')' if not out['dives'][f'real_{d}'].get('available') else 'COMPACT' if out['dives'][f'real_{d}']['compact']['share'] >= .3 and out['dives'][f'real_{d}']['compact']['ratio'] >= 2 else
                                                  'EXTENDED' if out['dives'][f'real_{d}']['compact']['ratio'] < 2 else 'between (>=2x null, <30%)')) for d in DIVES},
                       twin_junction_misfit={d: ('UNAVAILABLE (corner classes below 50% unambiguous)' if not all(out['dives'][f'twin_{d}']['pos_e2']['actual']['cls'][t]['available'] for t in ('top_corner', 'bottom_corner'))
                                                 else bool(out['dives'][f'twin_{d}']['corner']['ratio'] >= 2)) for d in DIVES},
                       twin_corner_ratio_descriptive={d: out['dives'][f'twin_{d}']['corner'] for d in DIVES},
                       attributed_compact_share_descriptive={f'{w}_{d}': dict(actual=sum(out['dives'][f'{w}_{d}']['pos_e2']['actual']['cls'][t]['attributed_share_of_total'] for t in COMPACT if t in out['dives'][f'{w}_{d}']['pos_e2']['actual']['cls']),
                                                                         null45=sum(out['dives'][f'{w}_{d}']['pos_e2']['null45']['cls'][t]['attributed_share_of_total'] for t in COMPACT if t in out['dives'][f'{w}_{d}']['pos_e2']['null45']['cls'])) for w in ('real', 'twin') for d in DIVES},
                       twin_reproduces_763=all(o['reproduces_763'] for o in out['losses'] if o['world'] == 'twin'))
(E / 'outputs/analysis776.json').write_text(json.dumps(out, indent=1, default=lambda x: None if x != x else float(x)))
# ---- markdown tables
f = lambda x: '–' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{100 * x:.1f}%'
M = ['### Losses (k = 8 TRAIN frames, identical frames)', '| World | Half | Start | Free final | Truth | Truth < start | Truth < free final | Threshold |', '|---|---|---|---|---|---|---|---|']
for o in out['losses']:
    M.append(f"| {o['world']} | {o['half']} | {o['start']:.4f} | {o['free_final']:.4f} | {o['truth']:.4f}" + (f" (763 {o['truth_763']:.6f}, Δ {o['abs_diff']:.1e})" if o['world'] == 'twin' else '') +
             f" | {'yes' if o['truth_beats_start'] else 'no'} | {'yes' if o['truth_beats_free_final'] else 'no'} | {o['threshold']:.4f} |")
for sign, title in (('pos', 'Positive residual (echo the true cube does not explain)'), ('neg', 'Negative residual (predicted echo that is not there)')):
    M += ['', f'### {title}: unambiguous energy share, actual / rot45 null (halves pooled; "n/a" = class unavailable)',
          '| Dive | top corner | bottom corner | pipe skin | balls | cords | none | ambiguous (of total) | compact share / null / ratio |', '|---|---|---|---|---|---|---|---|---|']
    for w in ('real', 'twin'):
        for d in DIVES:
            r = out['dives'][f'{w}_{d}']; a, n = r[f'{sign}_e2']['actual'], r[f'{sign}_e2']['null45']
            cell = lambda t: (f"{f(a['cls'][t]['share_of_unamb'])} / {f(n['cls'][t]['share_of_unamb'])}" + ('' if a['cls'][t]['available'] else ' n/a')) if t in a['cls'] else '–'
            cs, cn = a['compact_share'], n['compact_share']
            M.append(f"| {w} {d} | {cell('top_corner')} | {cell('bottom_corner')} | {cell('pipe')} | {cell('ball')} | {cell('cord')} | {f(a['none_share_of_unamb'])} / {f(n['none_share_of_unamb'])} | {f(a['ambiguous_share'])} / {f(n['ambiguous_share'])} | {f(cs)} / {f(cn)} / {cs / cn if cn else float('inf'):.2f}× |")
M += ['', '### Class availability (unambiguous / attributed positive energy; available needs ≥ 50%)', '| Dive | top corner | bottom corner | pipe | balls | cords |', '|---|---|---|---|---|---|']
for w in ('real', 'twin'):
    for d in DIVES:
        a = out['dives'][f'{w}_{d}']['pos_e2']['actual']
        M.append(f"| {w} {d} | " + ' | '.join((f"{f(a['cls'][t]['unamb_fraction'])}" + ('' if a['cls'][t]['available'] else ' (unavailable)')) if t in a['cls'] else '–' for t in TYPES) + ' |')
M += ['', '### Opportunity (share of all pixels whose arc touches the class, any / unambiguous)', '| Dive | top corner | bottom corner | pipe | balls | cords |', '|---|---|---|---|---|---|']
for w in ('real', 'twin'):
    for d in DIVES:
        a = out['dives'][f'{w}_{d}']['pos_e2']['actual']
        M.append(f"| {w} {d} | " + ' | '.join(f"{100 * a['cls'][t]['opportunity_any']:.2f}% / {100 * a['cls'][t]['opportunity_unamb']:.2f}%" if t in a['cls'] else '–' for t in TYPES) + ' |')
M += ['', '### Pipe shells (positive energy within 10/30/60 mm of a pipe skin outside the corner zones, incl. ambiguous; actual / null)', '| Dive | 10 mm | 30 mm | 60 mm |', '|---|---|---|---|']
for w in ('real', 'twin'):
    for d in DIVES:
        s = out['dives'][f'{w}_{d}']['pipeshell']; M.append(f"| {w} {d} | " + ' | '.join(f"{f(s[k]['actual'])} / {f(s[k]['null45'])}" for k in (10, 30, 60)) + ' |')
M += ['', '### Per-corner positive residual energy (share of the dive\'s total positive energy: attributed / unambiguous; rotated-corner null attributed)']
names = sorted({k.split('|')[2] for k in out['dives']['real_dec8']['instances'] if k.startswith('pos|corner|')}, key=lambda s: (not s.startswith('top'), s))
M += ['| Dive | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 1) + '|']
for w in ('real', 'twin'):
    for d in DIVES:
        I = out['dives'][f'{w}_{d}']['instances']
        M.append(f"| {w} {d} | " + ' | '.join(f"{f(I[f'pos|corner|{n}']['actual_any'])} / {f(I[f'pos|corner|{n}']['actual_unamb'])} ({f(I[f'pos|corner|{n}']['null45_any'])})" for n in names) + ' |')
M += ['', '### Per-pipe positive residual energy (attributed / unambiguous, share of total positive energy)']
pn = [k.split('|')[2] for k in out['dives']['real_dec8']['instances'] if k.startswith('pos|pipe|')]
M += ['| Pipe | ' + ' | '.join(f'{w} {d}' for w in ('real', 'twin') for d in DIVES) + ' |', '|---' * 7 + '|']
for p in pn:
    M.append(f'| {p} | ' + ' | '.join(f"{f(out['dives'][f'{w}_{d}']['instances'][f'pos|pipe|{p}']['actual_any'])} / {f(out['dives'][f'{w}_{d}']['instances'][f'pos|pipe|{p}']['actual_unamb'])}" for w in ('real', 'twin') for d in DIVES) + ' |')
M += ['', '### Sensitivities (real, positive): compact share with |r| instead of r², and counting compact-only ambiguous pixels', '| Dive | e2 (decision) | e1 actual / null | e2 incl. compact-only ambiguous / null |', '|---|---|---|---|']
for d in DIVES:
    r = out['dives'][f'real_{d}']
    M.append(f"| {d} | {f(r['pos_e2']['actual']['compact_share'])} / {f(r['pos_e2']['null45']['compact_share'])} | {f(r['pos_e1']['actual']['compact_share'])} / {f(r['pos_e1']['null45']['compact_share'])} | {f(r['pos_e2']['actual']['compact_share_incl_compact_only_ambiguous'])} / {f(r['pos_e2']['null45']['compact_share_incl_compact_only_ambiguous'])} |")
M += ['', '### Alignment sanity: share of TARGET energy on pixels touching each class (actual / null)', '| Dive | top corner | bottom corner | pipe | balls | cords |', '|---|---|---|---|---|---|']
for w in ('real', 'twin'):
    for d in DIVES:
        t = out['dives'][f'{w}_{d}']['target_energy_share']; M.append(f"| {w} {d} | " + ' | '.join(f"{f(t['actual'][c])} / {f(t['null45'][c])}" if c in t['actual'] else '–' for c in TYPES) + ' |')
(E / 'outputs/tables776.md').write_text('\n'.join(M) + '\n')
print(json.dumps(out['decision'], indent=1, default=float))
