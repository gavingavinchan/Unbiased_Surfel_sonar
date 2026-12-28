"""763 S2(a) (evaluation only, CPU): readout of the unmasked converted simulated starts (eval771.readout = 758 rule) vs 743's own
saved counts/sets for the same maps (sim743_<dive>_rawfits.json cube|h: t30 = published 30 mm pipe table, t10 = 10 mm/2 deg)."""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; R = E.parents[1]; sys.path.insert(0, str(E / 'scripts'))
import eval771 as EV
X743 = next((R / 'experiments').glob('743-*'))
norm = lambda n: ' '.join([n.split()[0], '-'.join(sorted(n.split()[1].split('-')))]) if '-' in n else n
out = {}
for d in ('nov25', 'dec8', 'nov18'):
    raw = json.loads((X743 / f'outputs/sim743_{d}_rawfits.json').read_text())
    for h in 'AB':
        g = EV.load_map(E / f'outputs/start_{d}_{h}.npz'); ro, X = EV.readout(g)
        st = ro['strict_historical_lib744_10mm_2deg']; pb = ro['published30_pipe_table_v1']; e = raw[f'cube|{h}']
        o = dict(strict=st['found_pipes'], published30=pb['found_pipes'], expected_t10=e['t10']['found_pipes'], expected_t30=e['t30']['found_pipes'],
                 strict_set_match=sorted(map(norm, st['found_pipes'])) == sorted(map(norm, e['t10']['found_pipes'])),
                 t30_set_match=sorted(map(norm, pb['found_pipes'])) == sorted(map(norm, e['t30']['found_pipes'])), readout=ro)
        out[f'{d}_{h}'] = o
        print(d, h, len(o['strict']), len(o['expected_t10']), len(o['published30']), len(o['expected_t30']), o['strict_set_match'], o['t30_set_match'], o['strict'], o['published30'], flush=True)
out['all_match'] = all(out[k][q] for k in out for q in ('strict_set_match', 't30_set_match'))
(E / 'outputs/start_readout763.json').write_text(json.dumps(out, indent=1, default=float)); print('all_match', out['all_match'])
