"""Bounded actual S backward cost pilot only; no stepped state."""
import os,sys,time,json
from pathlib import Path
E=Path(__file__).resolve().parents[1];O=E/'outputs';T=time.monotonic();C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
A=next(E.parent.glob('800-*'));S=np.load(next(E.parent.glob('787-*'))/'outputs/theta0.npz');H=K.Half(E/'configs/fit780_nov18_MT_S.json','B');sel=np.arange(0,H.N,8)
for n in ['timestamps_ms','frame_index']:H.g[n]=H.g[n][sel]
H.N=len(sel);M=K.Map(H.g);M.coef=torch.tensor(S['coef'],device='cuda',dtype=torch.float64);params=dict(M.params())
for n,p in params.items():assert np.array_equal(p.cpu().numpy(),S[n]);p.requires_grad_(n=='xyz')
target=np.load(A/'outputs/hard_truth_target800.npz')['target'];energy=float(np.square(target.astype(float)).sum())
rows=[]
for mode,j in [('disabled',0),('soft',0),('soft',60)]:
 K.MEMO.key=None;params['xyz'].grad=None;os.environ['SONAR_SOFT802']='1' if mode=='soft' else '0';t=time.monotonic()
 pred=M.predict(H,H.camera(j),True);loss=.5*(pred-torch.tensor(target[j],device='cuda',dtype=torch.float64)).square().sum()/energy
 loss.backward();torch.cuda.synchronize();g=params['xyz'].grad.detach().cpu().numpy().copy();assert np.isfinite(g).all()
 row=dict(mode=mode,frame=j,seconds=time.monotonic()-t,loss=float(loss.detach()),gradient_norm=float(np.linalg.norm(g.astype(float))),peak_vram_bytes=torch.cuda.max_memory_allocated());rows.append(row)
 if mode=='disabled':
  old=json.loads((A/'outputs/hard_truth_gate800.json').read_text())['rows'][j];assert row['loss']==old['loss'] and row['gradient_norm']==old['gradient_norm']
 (O/'soft_pilot802.json').write_text(json.dumps(dict(rows=rows,elapsed_s=time.monotonic()-T),indent=2));print(row,flush=True)
