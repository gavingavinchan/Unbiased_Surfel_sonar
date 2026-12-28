"""760 scoring (evaluation only, CPU). Usage: score760.py MAP.npz HALF LABEL START.npz CHECKPRED.npz
-> outputs/score760_LABEL_HALF.json: eval771.evaluate (readout strict/30 mm, S4 vs identical-mask and unmasked start, surface, mesh) +
fixed v1 (nominal, x1.072) + corrected41 on TRAIN-frozen check renders + left/right flip plumbing sanity."""
import sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts'))
import numpy as np, eval771 as EV
mp, half, label, start, cp = sys.argv[1:6]
t0 = time.process_time()
r = EV.evaluate(mp, half, label, start, E / 'outputs/meshes')
z = np.load(cp); fr = EV.check_frames()
pv = {arm: {int(i): z[f'v1|{arm}|{int(i)}'] for i in fr['v1']['ids']} for arm in ('nominal', 'x1.072')}
p41 = {int(i): z[f'corrected41|nominal|{int(i)}'] for i in fr['corrected41']['ids']}
g = EV.load_map(mp); m, _ = EV.surviving_mask(g); P = EV.quadrature(EV.subset(g, m))[0] if m.any() else np.zeros((0, 3))
r['fixed_checks'] = EV.fixed_checks(pv, p41, P, E / 'outputs/checks', f'{label}_{half}', workers=2, provenance=dict(map=mp, map_sha256=EV.sha(mp), checkpred=cp, adapter='configs/seal760.json check_adapter'))
# plumbing sanity: correlation of the nominal v1 prediction with the observed Dec8 image, as rendered vs left-right flipped
I = np.load(EV.V1_DIR / 'dataset.npz')['images']; c = []; cf = []
for i in fr['v1']['ids']:
    y = I[int(i)].astype(float); y = y[..., 0] if y.ndim == 3 else y; p = pv['nominal'][int(i)].astype(float)
    if p.std() > 0: c.append(np.corrcoef(p.ravel(), y.ravel())[0, 1]); cf.append(np.corrcoef(p[:, ::-1].ravel(), y.ravel())[0, 1])
r['check_orientation_sanity'] = dict(frames=len(c), corr_median=float(np.median(c)) if c else None, corr_flipped_median=float(np.median(cf)) if cf else None,
                                     pred_energy_frames_nonzero=len(c))
r['score_cpu_s'] = time.process_time() - t0
(E / f'outputs/score760_{label}_{half}.json').write_text(json.dumps(r, indent=1, default=float))
ra = r['readout']['active']; fc = r['fixed_checks']
print(label, half, 'strict', ra['strict_historical_lib744_10mm_2deg']['found_pipes'], '30mm', ra['published30_pipe_table_v1']['found_pipes'],
      'v1nom', round(fc['v1_nominal']['echo'], 4), 'v1x1.072', round(fc['v1_x1.072']['echo'], 4), 'c41', round(fc['corrected41']['echo'], 4), r['check_orientation_sanity'])
