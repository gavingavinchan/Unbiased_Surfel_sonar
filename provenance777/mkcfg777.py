"""777 configs: the 775/763 source config of each arm kind, unchanged, plus geometry_eps = {A: M-or-X values of half A, B: ...} from calib777."""
import json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; X763 = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'; X775 = E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'
src = lambda d, k: X763 / f'configs/fit763_{d}.json' if k == 'XS' else X775 / f'configs/fit775_{d}_{dict(MS="M_map", MT="M_truth", XT="X_truth")[k]}.json'
for d in ('nov18', 'nov25', 'dec8'):
    v = json.loads((E / f'outputs/calib777_{d}.json').read_text())['values']
    for k in ('MS', 'MT', 'XT', 'XS'):
        fs = 'M' if k in ('MS', 'MT') else 'X'; C = json.loads(src(d, k).read_text())
        C['geometry_eps'] = {h: v[f'{fs}_{h}'] for h in 'AB'}; C['note777'] = f'777 {k}: {src(d, k).name} unchanged + geometry_eps ({fs} values, calib777 sealed rule)'
        (E / f'configs/fit777_{d}_{k}.json').write_text(json.dumps(C, indent=1))
print('ok')
