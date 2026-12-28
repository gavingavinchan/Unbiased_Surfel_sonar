import json,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1]; old=next(E.parent.glob('777-*')); s=json.loads((old/'configs/seal777.json').read_text()); eps={}
for rule in ('S','SO'):
 eps[rule]={}
 for d in ('nov18','nov25','dec8'):
  new=json.loads((E/f'outputs/calib780_{d}.json').read_text())['values']; eps[rule][d]={}
  for fs in ('M_A','M_B','X_A','X_B'):
   eps[rule][d][fs]={k:v for k,v in s['eps'][d][fs].items() if k in ('xyz','rotation')}
   eps[rule][d][fs]['scaling']=new[fs]['scaling']
   if rule=='SO': eps[rule][d][fs]['opacity']=new[fs]['opacity']
  for arm in ('MT','MS','XS','XT'):
   c=json.loads((old/f'configs/fit777_{d}_{arm}.json').read_text()); fs='M' if arm in ('MT','MS') else 'X'
   c['geometry_eps']={h:eps[rule][d][f'{fs}_{h}'] for h in 'AB'}
   (E/f'configs/fit780_{d}_{arm}_{rule}.json').write_text(json.dumps(c,indent=1))
s.update(brief='780',eps=eps,eps_values_count='24 inherited xyz/rotation + 12 scaling and 12 opacity candidates',gpu_cap_s=4800,cpu_cap_s=7200,
 calibration_policy='Float64 descending absolute gradients and cumulative squared energy, first entry reaching 50%. Reject any nonfinite gradient or zero/nonfinite total energy as UNAVAILABLE; no arms then. Four seed-0 mapper-start batches only.',
 selection='S first, SO only if S lacks valid manipulation AND O1. Both rules must have valid finite outputs, final completed NNLS over all strided frames, active_s<=300. Unrealized or unavailable is not OPT-FAIL-2.',
 manipulation780='Pooled MT per-surfel either-axis scale ratio outside [0.9,1.1] <=.20; pooled update-1 abs logscale median <=.0125; SO also pooled logit median <=.005. Also report every arm nonzero and energy-bearing step quantiles and zero-gradient shares; do not infer influential calmness from pooled median.',
 shrink_ladder='Reserve closure 100 GPU-s. Preserve selected MT pair + six XS + four MS. Drop XT Nov25 B then Nov18 B; if required cells cannot fit <=4800 stop partial/PAUSED. Never infer missing outcomes.',
 nomotion_S='Reuse historical path only with geometry_eps ABSENT, identical config/frames/treatment/coefficients. No no-motion scientific arm is run here.')
s['inputs780']={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for dr,pat in [('scripts','*.py'),('configs','fit780*'),('outputs','calib780*')] for p in (E/dr).glob(pat)}
(E/'configs/seal777.json').write_text(json.dumps(s,indent=1)); (E/'configs/seal780.sha256').write_text(hashlib.sha256((E/'configs/seal777.json').read_bytes()).hexdigest()+'\n')
