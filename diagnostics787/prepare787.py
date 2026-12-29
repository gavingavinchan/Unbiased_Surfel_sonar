import json,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
E=Path(__file__).resolve().parents[1]; R=E.parents[1]; X=R/'experiments/784-fixed-truth-gradient-audit-for-the-january-decision'
def hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2))
assert hash(E/'configs/PROTOCOL.original.md')=='45676cb147ae680853832ab5c1902df35b1864ec7a9c5babfc1d764ec5890c92'
assert hash(E/'configs/REVIEW.binding.md')=='3b45b8f55e25ac0050b8f40e422a54c4c81d8ce3dc63b061db3000f1924421a0'
checks={}
for k,v in json.loads((X/'provenance/preflight.json').read_text()).items():
 p=Path(k) if k.startswith('/') else E/'fork'/k
 assert hash(p)==v,(p,hash(p),v); checks[str(p)]=v
for k,v in json.loads((X/'provenance/seal.json').read_text()).items():
 if k=='fork_commit':continue
 assert hash(X/k)==v,k
for p in (X/'outputs').iterdir():
 if p.is_file():checks[str(p)]=hash(p)
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text()); g=dict(np.load(C['starts']['B']))
s={n:np.asarray(g[k],dtype=np.float32) for n,k in [('xyz','xyz'),('rotation','rotation')]}
s['scaling']=np.log(g['scale']).astype(np.float32); op=np.asarray(g['opacity'],float); s['opacity']=np.log(op/(1-op)).astype(np.float32); s['points']=np.asarray(g['points'],dtype=np.float64)
P0=np.asarray(g.get('points0',g['points']),dtype=np.float64)
I=json.loads((X/'outputs/inputs.json').read_text()); groups=list(s)
for n in groups:assert sha(s[n])==I['state_hash'][n],n
G0=np.load(X/'outputs/gradients.npz'); G={n:G0[n].sum(axis=0,dtype=np.float64) for n in groups}; raw=np.load(X/'outputs/realized_raw_directions.npz')
dirs={ray:{n:raw[f'{ray}_{n}'] for n in groups} for ray in ['full','b1']}
norm=lambda d:float(sum(np.square(v).sum() for v in d.values())**.5)
alpha=norm(dirs['full'])/norm(G); dirs['grad']={n:-alpha*G[n] for n in groups}
np.savez_compressed(E/'outputs/theta0.npz',**s,P0=P0,coef=np.array(I['coef']))
np.savez_compressed(E/'outputs/directions.npz',**{f'{r}_{n}':a for r,d in dirs.items() for n,a in d.items()})
np.savez_compressed(E/'outputs/gradient.npz',**G)
def apply(d,h):
 out={}; audit={}
 for n,a in s.items():
  t=torch.from_numpy(a.copy()); dt=torch.tensor(d[n],dtype=t.dtype); t.copy_(t+h*dt)
  before=t.clone()
  if n=='scaling':t.clamp_(np.log(.001),np.log(.03))
  if n=='opacity':t.clamp_(np.log(.001/.999),np.log(.999/.001))
  if n=='points':
   p0=torch.from_numpy(P0); dis=t-p0; nn=dis.norm(dim=1,keepdim=True); t.copy_(torch.where(nn>.02,p0+dis*(.02/nn.clamp_min(1e-30)),t))
  v=t.numpy(); disp=v-a; req=h*d[n]; out[n]=disp
  audit[n]=dict(relative_error=float(np.linalg.norm(disp-req)/max(np.linalg.norm(req),1e-300)),hits=int((t!=before).sum()),rounded_zero=int(((req!=0)&(disp==0)).sum()),norm=float(np.linalg.norm(disp)),maxabs=float(np.abs(disp).max()))
 err=norm({n:out[n]-h*d[n] for n in groups})/max(abs(h)*norm(d),1e-300)
 return out,dict(relative_error=err,hits=sum(v['hits'] for v in audit.values()),groups=audit)
rounding={}; pairs={}; reuse=np.load(X/'outputs/realized_displacements.npz')
for r,d in dirs.items():
 rounding[r]={}
 for h in [1e-4,1e-3,1e-2]:
  rounding[r][str(h)]={str(sign):apply(d,sign*h)[1] for sign in [1,-1]}
 passing=[h for h in [1e-4,1e-3,1e-2] if all(v['relative_error']<=.01 and not v['hits'] for v in rounding[r][str(h)].values())]
 pairs[r]=passing[:2] if len(passing)>=2 else [1e-4,1e-3]
 if r in ['full','b1']:
  out,_=apply(d,1)
  for n in groups:assert np.array_equal(out[n],reuse[f'{r}_{n}']),('reuse',r,n)
readout=dict(alpha=alpha,gradient_norm=norm(G),full_norm=norm(dirs['full']),R=norm(dirs['full'])*norm(G)/abs(sum((G[n]*dirs['full'][n]).sum() for n in groups)),rays={r:dict(norm=norm(d),dot=float(sum((G[n]*d[n]).sum() for n in groups)),group_squared_norm_shares={n:float(np.square(d[n]).sum()/norm(d)**2) for n in groups}) for r,d in dirs.items()})
grid=[]
for r in dirs:
 for h in [1e-4,1e-3]:grid.append(dict(ray=r,h=h))
 for h in pairs[r]:grid.append(dict(ray=r,h=-h))
for h in [.01,.1,1]:
 for r in dirs:grid.append(dict(ray=r,h=h,reuse=h==1 and r in ['full','b1']))
for n in ['xyz','rotation','scaling','opacity']:grid.append(dict(ray='group_'+n,h=1))
dump(E/'outputs/rounding.json',dict(audit=rounding,pairs=pairs,readout=readout,reuse_bitwise=True)); dump(E/'configs/grid.json',grid); dump(E/'provenance/inputs.json',checks)
print(json.dumps(dict(pairs=pairs,readout=readout),indent=2))
