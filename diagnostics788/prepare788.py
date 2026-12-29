import json,hashlib,subprocess
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];R=E.parents[1];X=R/'experiments/787-fixed-state-gradient-and-branch-probes'
hash=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks={}
for fn in ['provenance/inputs.json','provenance/source_seal.json','provenance/probe_receipt.json']:
 for k,v in json.loads((X/fn).read_text()).items():
  p=Path(k) if k.startswith('/') else X/k
  assert hash(p)==v,str(p);checks[str(p)]=v
review=R/'docs/planner-staging/8c4ebd36357e4dab85e7b5f14719aab7/REVIEW.md'
assert hash(review)=='9db5d118b1c58cf7a45045334655b9848d18517486c5e624f1a34b20a82d5ef0'
(E/'provenance/inputs.json').write_text(json.dumps(checks,indent=2))
print('verified',len(checks),'sealed inputs')
import torch
S=np.load(X/'outputs/theta0.npz');D=np.load(X/'outputs/directions.npz');groups=['xyz','rotation','scaling','opacity','points']
rd={n:D['full_'+n] if n in ['xyz','rotation'] else np.zeros_like(D['full_'+n]) for n in groups}
norm=lambda d:float(sum(np.square(a).sum() for a in d.values())**.5)
rounding={}
for h in [.001,-.001,.01,-.01]:
 actual={};audit={}
 for n in groups:
  t=torch.tensor(S[n]);t.copy_(t+h*torch.tensor(rd[n],dtype=t.dtype));before=t.clone()
  if n=='scaling':t.clamp_(np.log(.001),np.log(.03))
  if n=='opacity':t.clamp_(np.log(.001/.999),np.log(.999/.001))
  if n=='points':
   p0=torch.tensor(S['P0']);d=t-p0;nn=d.norm(dim=1,keepdim=True);t.copy_(torch.where(nn>.02,p0+d*(.02/nn.clamp_min(1e-30)),t))
  actual[n]=t.numpy()-S[n];req=h*rd[n]
  audit[n]=dict(hits=int((t!=before).sum()),rounded_zero=int(((req!=0)&(actual[n]==0)).sum()),relative_error=norm({n:actual[n]-req})/max(norm({n:req}),1e-300))
 rounding[str(h)]=dict(relative_error=norm({n:actual[n]-h*rd[n] for n in groups})/(abs(h)*norm(rd)),groups=audit)
(E/'outputs/rounding_geomA.json').write_text(json.dumps(rounding,indent=2))
grid=[dict(arm='F',ray=r,h=h) for r in ['grad','geomA','full'] for h in [.001,-.001,.01,-.01]]
grid[8:8]=[dict(arm='live',ray='geomA',h=h) for h in [.001,-.001,.01,-.01]]
(E/'configs/grid788.json').write_text(json.dumps(dict(rows=grid,V=dict(conditional='grad FROZEN-DESCENT only',radii=[.001,-.001,.01,-.01]),tau=1e-9,shrink_order=['V','full'],rounding_geomA=rounding),indent=2))
