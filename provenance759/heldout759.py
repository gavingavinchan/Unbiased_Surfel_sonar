"""759 held-out analysis (CPU): cut per map/direction, differences TRUE-NOMOTION, TRUE-start, NOMOTION-start with 4000 five-second
block resamples (seed 758, all blocks retained)."""
import json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; D = E / 'outputs/heldout'
out = {}
for fit, on in (('A', 'B'), ('B', 'A')):
    L = {'start': f'start759_{fit}', 'TRUE': f'final_{fit}_s0_TRUE', 'NOMOTION': f'final_{fit}_s0_NOMOTION'}
    z = {k: np.load(D / f'pred_{v}_on_{on}.npz') for k, v in L.items()}
    ts = z['start']['ts']; assert all(np.array_equal(ts, z[k]['ts']) for k in z)
    yy = z['start']['yy']; assert all(np.allclose(yy, z[k]['yy']) for k in z)
    sse = {k: z[k]['sse'] for k in z}; cut = {k: float(1 - sse[k].sum() / yy.sum()) for k in z}
    blk = ((ts - ts.min()) // 5000).astype(int); ub = np.unique(blk); idx = [np.where(blk == b)[0] for b in ub]
    rng = np.random.default_rng(758); diffs = {q: [] for q in ('TRUE-NOMOTION', 'TRUE-start', 'NOMOTION-start')}
    for _ in range(4000):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ub), len(ub))]); c = {k: 1 - sse[k][s].sum() / yy[s].sum() for k in z}
        for q in diffs: a, b = q.split('-'); diffs[q].append(c[a] - c[b])
    out[f'{fit}_predicts_{on}'] = dict(frames=int(len(ts)), blocks=int(len(ub)), cut=cut,
        diff={q: dict(point=cut[q.split('-')[0]] - cut[q.split('-')[1]], ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]) for q, v in diffs.items()})
    out[f'{fit}_predicts_{on}']['TRUE_beats_NOMOTION'] = out[f'{fit}_predicts_{on}']['diff']['TRUE-NOMOTION']['point'] > 0
(E / 'outputs/heldout759.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
