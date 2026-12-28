"""Evaluation only, after converted-start hashes sealed. Never imported by inference."""
import sys,json
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];R=E.parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'data/real_pipe_table_v1'));import pipe_table as PT
out={}
for half in 'AB':
 g=dict(np.load(E/f'outputs/start_{half}.npz'));samples=[];axes=[]
 for i in sorted(set(g['ids'][:,0])):
  x=g['xyz'][g['ids'][:,0]==i];c=x.mean(0);_,_,V=np.linalg.svd(x-c,full_matrices=False);u=V[0];a=(x-c)@u
  if len(x)<3 or np.ptp(a)<.05:continue
  A=c+a.min()*u;B=c+a.max()*u;n=int(np.ceil(np.linalg.norm(B-A)/.005))+1;samples.extend(A+np.linspace(0,1,n)[:,None]*(B-A));axes.append([A.tolist(),B.tolist()])
 X=np.array(samples);np.save(E/f'outputs/axis_start_{half}.npy',X)
 def tier(side,med,ang):
  old=PT.SIDE,PT.FOUND_SIDE,PT.FOUND_ANG;PT.SIDE,PT.FOUND_SIDE,PT.FOUND_ANG=side,med,ang
  try:return PT.table(X)
  finally:PT.SIDE,PT.FOUND_SIDE,PT.FOUND_ANG=old
 strict=tier(.010,10.,2.);published=PT.table(X);band60=tier(.060,60.,5.)
 convertible=[q['pipe'] for q in published['pipes'] if q['found'] and q['pipe'] not in strict['found_pipes']]
 out[half]=dict(axes=axes,strict_historical_lib744_tier=strict,published30=published,convertible_at30=convertible,convertible_band60=[q['pipe'] for q in band60['pipes'] if q['pipe'] not in published['found_pipes'] and q['covered_m']>=.15],attribution_band60=band60,expected_strict=5 if half=='A' else 4,expected30=7 if half=='A' else 4)
 assert strict['found']==out[half]['expected_strict'] and published['found']==out[half]['expected30']
(E/'outputs/start_readout.json').write_text(json.dumps(out,indent=2));print({h:{k:out[h][k]['found_pipes'] for k in ['strict_historical_lib744_tier','published30']} for h in out})
