"""760 S2(a): evaluation-only readout of the unmasked converted Nov18 starts (eval771.readout = 758 readout rule) vs the handoff's lib744 v2 start counts."""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; R = E.parents[1]; sys.path.insert(0, str(E / 'scripts'))
import eval771 as EV
exp = json.loads((R / 'data/echo_peak_move2_handoff_v2/evaluation/starts.json').read_text())['starts']['nov18']
norm = lambda n: ' '.join([n.split()[0], '-'.join(sorted(n.split()[1].split('-')))]) if '-' in n else n
out = {}
for h in 'AB':
    g = EV.load_map(E / f'outputs/start_{h}.npz'); ro, X = EV.readout(g)
    st = ro['strict_historical_lib744_10mm_2deg']; pb = ro['published30_pipe_table_v1']; e = exp[h]['v2']
    out[h] = dict(strict=st['found_pipes'], published30=pb['found_pipes'], expected_t10=e['t10_pipes'], expected_t30=e['t30_pipes'],
                  strict_count_match=len(st['found_pipes']) == e['t10'], t30_count_match=len(pb['found_pipes']) == e['t30'],
                  strict_set_match=sorted(map(norm, st['found_pipes'])) == sorted(map(norm, e['t10_pipes'])),
                  t30_set_match=sorted(map(norm, pb['found_pipes'])) == sorted(map(norm, e['t30_pipes'])), readout=ro)
    print(h, {k: out[h][k] for k in ('strict', 'published30', 'expected_t10', 'expected_t30', 'strict_set_match', 't30_set_match')})
out['all_match'] = all(out[h][k] for h in 'AB' for k in ('strict_set_match', 't30_set_match'))
(E / 'outputs/start_readout760.json').write_text(json.dumps(out, indent=1, default=float)); print('all_match', out['all_match'])
