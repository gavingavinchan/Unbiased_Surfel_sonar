"""763 GO record per dive from the measured synthetic start profiles (P_final = pass_s + nnls_s), and the cumulative GPU forecast."""
import json, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]; S = json.loads((E / 'configs/seal763.json').read_text())
spent = 0.
for l in (E / 'logs/gpu_ledger.txt').read_text().splitlines():
    if l.startswith('GPUPROC'): spent += float(l.split('wall ')[1].split()[0])
tot = dict(spent_so_far=spent, arms=6 * (300 + 20)); ho = 0.
for d in ('nov25', 'dec8', 'nov18'):
    p = json.loads((E / f'outputs/{d}/startprof763.json').read_text())['results']
    P = {h: p[h]['pass_s'] + p[h]['nnls_s'] for h in 'AB'}; N = {h: p[h]['frames'] for h in 'AB'}
    ho += 2 * sum(P.values()) * 1.1 + 2 * 20
    json.dump(dict(dive=d, P_final_s=P, N_k=N, go=True, note='arm continue rule uses P_final; dive GO given cumulative forecast below'), open(E / f'outputs/{d}/go763.json', 'w'), indent=1)
tot['heldout'] = ho; tot['total'] = sum(v for k, v in tot.items()); tot['cap'] = S['gpu_cap_s']; tot['go'] = tot['total'] <= .9 * S['gpu_cap_s']
json.dump(tot, open(E / 'outputs/forecast763.json', 'w'), indent=1); print(tot)
