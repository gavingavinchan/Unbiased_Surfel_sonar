"""Target-free geometry eligibility. Never decompress target/pred/coef members."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np,json,glob,hashlib,time,resource
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1]
X=R/'experiments'; old=next(X.glob('776-*')); prior=next(X.glob('783-*')); twin=next(X.glob('763-*'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks={str(p):sha(p) for p in [R/'docs/planner-staging/67f3b2a971634bffb0b6e2a8ad222287/783-PROTOCOL.md',R/'docs/planner-staging/67f3b2a971634bffb0b6e2a8ad222287/REVIEW.md',E/'configs/783-PROTOCOL-amended.md']}
assert list(checks.values())==['450dbb16c55f99d9ddf15db20b523139c5657662857bd02cc612b7a89533a6c1','3e692c4853f86008c6b98008be3742e4b6af1e47cbe1cf0e6da50e7978355610','430928ec5e15a4b2146b5736f7a176f9539c8dce9838d5e4349fabfb691d17aa']
out={};data={}
for d in ('dec8','nov18','nov25'):
 for h in 'AB':
  tag=f'{d}_{h}';z=np.load(old/f'outputs/frames/twin_{tag}.npz');real=np.load(old/f'outputs/frames/real_{tag}.npz');gt=np.load(twin/f'outputs/diag/truth_{tag}.npz')
  ts=z['timestamps_ms'];assert np.array_equal(ts,gt['timestamps_ms'][::8]);assert np.array_equal(ts,real['timestamps_ms']);assert np.array_equal(z['c2w'],real['c2w']);assert np.array_equal(z['az'],real['az']);assert np.array_equal(z['rng'],real['rng'])
  blk=((ts-ts.min())//5000).astype(int);ub=np.unique(blk);folds=[int(np.sum(ub%5==i)) for i in range(5)]
  # Densely sample full cylindrical skins (65 axial x 128 ring). Recover axes from sealed ids and mean rings.
  skin=[]
  for p in np.unique(gt['ids'][:,0]):
   xyz=gt['xyz'][gt['ids'][:,0]==p].reshape(-1,8,3).mean(1);a=xyz[0];b=xyz[-1];v=(b-a)/np.linalg.norm(b-a);u=np.eye(3)[np.argmin(np.abs(v))];u=np.cross(v,u);u/=np.linalg.norm(u);w=np.cross(v,u)
   t=np.linspace(0,1,129);ang=np.arange(128)*2*np.pi/128
   skin.append(a[None,None,:]+t[:,None,None]*(b-a)+.01065*(np.cos(ang)[None,:,None]*u+np.sin(ang)[None,:,None]*w))
  P=np.concatenate([s.reshape(-1,3) for s in skin]+[gt['points']])
  spans=[]
  for c in z['c2w']:
   V=(P-c[:3,3])@c[:3,:3];az=np.degrees(np.arctan2(-V[:,0],V[:,2]));rg=np.linalg.norm(V,axis=1)
   # whole term padded footprint: both controls must clear all pipes/endpoint projection and fan edges.
   lo,hi=az.min()-6,az.max()+6
   choices={}
   for shift in (30,40,50):
    plus=(hi+shift<=60 and lo+shift>hi);minus=(lo-shift>=-60 and hi-shift<lo)
    choices[shift]=[int(s) for s,ok in ((-shift,minus),(shift,plus)) if ok]
   spans.append(dict(lo=float(lo),hi=float(hi),choices=choices))
  both30=sum(any(len(spans[j]['choices'][30])==2 for j in np.where(blk==b)[0]) for b in ub)
  out[tag]=dict(frames=len(ts),blocks=len(ub),block_ids=ub.tolist(),fold_blocks=folds,both30_blocks=both30,spans=spans)
  data[tag]=dict(ts=ts,blk=blk)
fallback=any(v['both30_blocks']<5 for v in out.values())
for tag,v in out.items():
 for s in v['spans']:
  choices=s['choices'];both=next((q for q in (30,40,50) if len(choices[q])==2),None)
  # both sides preferred, then smallest feasible single side as correction 5.
  s['selected']=choices[both] if both else next((choices[q] for q in (30,40,50) if choices[q]),[])
  if not fallback:s['selected']=choices[30]
 blk=data[tag]['blk'];v['eligible_control_blocks']=int(sum(any(len(v['spans'][j]['selected']) for j in np.where(blk==b)[0]) for b in np.unique(blk)))
 v['control_fold_blocks']=[int(sum(b%5==i and any(len(v['spans'][j]['selected']) for j in np.where(blk==b)[0]) for b in np.unique(blk))) for i in range(5)]
 v['block_gate']=v['blocks']>=5 and min(v['fold_blocks'])>=1
 v['control_gate']=v['eligible_control_blocks']>=5 and min(v['control_fold_blocks'])>=1
 v['thinning']={str(k):[int(j) for b in np.unique(blk) for j in np.where(blk==b)[0][::k]] for k in (1,2,4)}
record=dict(protocol_hashes=checks,target_arrays_read=False,fallback=fallback,halves=out,cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)
(E/'outputs/geometry.json').write_text(json.dumps(record,indent=1))
print([(t,v['blocks'],v['fold_blocks'],v['eligible_control_blocks'],v['control_fold_blocks']) for t,v in out.items()])
