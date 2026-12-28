"""776 step 1: readout of the 763 truth maps (eval771.readout = 758 rule) must be 12/12 strict and 12/12 published-30 in each half; input hashes."""
import sys, json, hashlib
from pathlib import Path
E = Path(__file__).resolve().parents[1]; R = E.parents[1]; sys.path.insert(0, str(E / 'scripts'))
import eval771 as EV
X = R / 'experiments/763-simulated-twin-of-the-free-surfel-real-cube-fit'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = dict(readout={}, sha256={})
for d in ('nov25', 'dec8', 'nov18'):
    for h in 'AB':
        p = X / f'outputs/diag/truth_{d}_{h}.npz'; g = EV.load_map(p); ro, _ = EV.readout(g)
        s = len(ro['strict_historical_lib744_10mm_2deg']['found_pipes']); t = len(ro['published30_pipe_table_v1']['found_pipes'])
        out['readout'][f'{d}_{h}'] = dict(strict=s, published30=t, ok=(s == 12 and t == 12)); out['sha256'][str(p.relative_to(R))] = sha(p); print(d, h, s, t, flush=True)
seal = json.loads((E / 'configs/seal776.json').read_text())
for w in ('real', 'twin'):
    for d, c in seal['configs'][w].items(): out['sha256'][c] = sha(R / c)
for p in ['data/cube_attachments_sim_v1/geometry.json', 'data/cube_frame_three_dives_v1/frame.json', 'data/real_pipe_table_v1/pipe_table.py',
          'experiments/774-nov25-free-surfel-pairs-after-recosting-772s-forecast/outputs/start774_A.npz', 'experiments/774-nov25-free-surfel-pairs-after-recosting-772s-forecast/outputs/start774_B.npz',
          'experiments/759-real-dec8-unchanged-free-surfel-fit/outputs/start759_A.npz', 'experiments/759-real-dec8-unchanged-free-surfel-fit/outputs/start759_B.npz',
          'experiments/760-real-nov18-unchanged-free-surfel-fit/outputs/start760_A.npz', 'experiments/760-real-nov18-unchanged-free-surfel-fit/outputs/start760_B.npz']:
    out['sha256'][p] = sha(R / p)
for ex in ('774-nov25-free-surfel-pairs-after-recosting-772s-forecast', '759-real-dec8-unchanged-free-surfel-fit', '760-real-nov18-unchanged-free-surfel-fit'):
    for h in 'AB': p = f'experiments/{ex}/outputs/arms/final_{h}_s0_TRUE.npz'; out['sha256'][p] = sha(R / p)
out['all_12_of_12'] = all(v['ok'] for v in out['readout'].values())
(E / 'outputs/verify776.json').write_text(json.dumps(out, indent=1)); print('all 12/12', out['all_12_of_12'])
