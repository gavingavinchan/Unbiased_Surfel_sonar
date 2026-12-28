"""775: per-dive configs derived from 763 fit763_<dive>.json (env, poses, frame, start, bearing unchanged); only starts and target source change.
  X_truth : 763 synthetic (743-law) frames, truth start            (XT arm; also the truth re-profile that defines M)
  G1      : matched NOISELESS treated targets, truth start          (gate G1 only)
  M_truth : matched noisy treated targets, truth start              (MT arm, G2)
  M_map   : matched noisy treated targets, 763 mapper start         (MS arm, G2)"""
import json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
for d in ('nov18', 'nov25', 'dec8'):
    C = json.loads((X / f'configs/fit763_{d}.json').read_text())
    truth = {h: str(X / f'outputs/diag/truth_{d}_{h}.npz') for h in 'AB'}
    mk = lambda starts, tt: {k: v for k, v in C.items() if k not in ('synthetic', 'starts', 'note763', 'label')} | dict(starts=starts) | (dict(treated_target=tt) if tt else dict(synthetic=C['synthetic']))
    tt = lambda v: {h: str(E / f'outputs/matched/{d}_{h}_{v}.npz') for h in 'AB'}
    out = dict(X_truth=mk(truth, None), G1=mk(truth, tt('clean')), M_truth=mk(truth, tt('noisy')), M_map=mk(C['starts'], tt('noisy')))
    for k, v in out.items():
        v['note775'] = f'775 {k}: derived from 763 fit763_{d}.json; env/poses/frame/range start/bearing unchanged'
        (E / f'configs/fit775_{d}_{k}.json').write_text(json.dumps(v, indent=1))
print('ok')
