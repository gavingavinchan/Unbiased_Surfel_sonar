"""775 regression: with treated_target absent, core771.Half.target of the 775 fork is byte-identical to the 763 fork (real PNG path and 763 synthetic path)."""
import sys, json, importlib.util, os
from pathlib import Path
import numpy as np, torch
E = Path(__file__).resolve().parents[1]; X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
C = json.loads((X / 'configs/fit763_nov18.json').read_text()); os.environ.update(C['env'])
def load(fork, name):
    sys.path.insert(0, str(fork)); spec = importlib.util.spec_from_file_location(name, fork / 'move2_fit/core771.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.path.pop(0); return m
new = load(E / 'fork', 'core_new'); old = load(X / 'fork', 'core_old')
real = {k: v for k, v in C.items() if k != 'synthetic'}; rp = E / 'outputs/regress_real_cfg.json'; rp.write_text(json.dumps(real))
res = {}
for lab, cfg in (('synthetic763', X / 'configs/fit763_nov18.json'), ('real_png', rp)):
    for h in 'AB':
        a = new.Half(cfg, h); b = old.Half(cfg, h); fr = list(range(0, a.N, 8))[:6]
        res[f'{lab}_{h}'] = all(torch.equal(a.target(j), b.target(j)) for j in fr)
res['all_identical'] = all(res.values()); json.dump(res, open(E / 'outputs/regress775.json', 'w'), indent=1); print(res)
