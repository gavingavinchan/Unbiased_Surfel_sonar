from pathlib import Path
import json
import numpy as np
import torch
E=Path(__file__).resolve().parents[1];O=E/'outputs';torch.set_num_threads(1)
rows=json.loads((O/'probes.json').read_text());S=np.load(O/'theta0.npz');D=np.load(O/'directions.npz');states=np.load(O/'probe_states.npz');checks=[]
for i,q in enumerate(rows):
 r=q['ray'];ray='full' if r.startswith('group_') else r;err={}
 for n in ['xyz','rotation','scaling','opacity','points']:
  d=D[f'{ray}_{n}'];d=d if not r.startswith('group_') or n==r[6:] else np.zeros_like(d)
  p=torch.from_numpy(S[n].copy());p.copy_(p+q['h']*torch.tensor(d,dtype=p.dtype))
  if n=='scaling':p.clamp_(np.log(.001),np.log(.03))
  if n=='opacity':p.clamp_(np.log(.001/.999),np.log(.999/.001))
  if n=='points':
   p0=torch.from_numpy(S['P0']);dd=p-p0;nn=dd.norm(dim=1,keepdim=True);p.copy_(torch.where(nn>.02,p0+dd*(.02/nn.clamp_min(1e-30)),p))
  err[n]=float(np.abs(p.numpy()-states[f'{i}_{n}']).max());assert err[n]<=(1e-12 if n=='points' else 0),(i,n,err[n])
 checks.append(dict(index=i,cpu_gpu_maxabs=err))
(O/'cpu_gpu_state_checks.json').write_text(json.dumps(checks,indent=2));print('all CPU/GPU constructed states agree',len(checks))
