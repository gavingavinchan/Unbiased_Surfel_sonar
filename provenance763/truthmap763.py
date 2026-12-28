"""763 evaluation-only DIAGNOSTIC (after all fits, never an initializer): convert the 12 TRUE pipe axes (pipe_table_v1, the synthetic
scene) with the identical convert760.convert, per dive/half frame list -> outputs/diag/truth_<dive>_<h>.npz. Used only to ask whether the
fitted loss prefers the true geometry over the start and the final map (truthprof763.py)."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts'))
import eval771 as EV, convert760 as CV
g = CV.convert(dict(geometry=[dict(kind='truth', A=list(map(float, a)), B=list(map(float, b))) for _, _, a, b in EV.PT.PIPES], weights=[1.0] * 12))
for d in ('nov25', 'dec8', 'nov18'):
    for h in 'AB':
        z = np.load(E / f'outputs/start_{d}_{h}.npz'); np.savez_compressed(E / f'outputs/diag/truth_{d}_{h}.npz', **g, frame_index=z['frame_index'], timestamps_ms=z['timestamps_ms'])
print(len(g['xyz']), 'surfels', len(g['points']), 'points')
