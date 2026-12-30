"""Mandatory exact-zero truth gate, before perturbed gradients or S implementation.

No coefficient fitting or geometry updates. Target assembly is the contract's
float32 serialization of unchanged production hard predictions.
"""
import os,sys,json,time,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1];O=E/'outputs';T=time.monotonic()
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
CG=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
def cpu():return int((CG/'cpu.stat').read_text().split()[1])/1e6
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(n,v):
 p=O/n;q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def guard():
 assert not any(p.exists() for p in [R/'.paused',R/'queue/.paused']),'manual pause'
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert avail>=4*2**30,'host memory pressure; cursor saved, exit'
 assert time.monotonic()-T<1150 and cpu()<1750,'closure reserve'
def forbidden(*a,**kw):raise RuntimeError('optimizer/solve forbidden')
torch.optim.Adam.step=forbidden;K.Trainer.step=forbidden;K.profile=forbidden;K.SN.Statistics.solve=forbidden
H=K.Half(E/'configs/fit780_nov18_MT_S.json','B');sel=np.arange(0,H.N,8)
for n in ['timestamps_ms','frame_index']:H.g[n]=np.asarray(H.g[n])[sel]
H.N=len(sel);assert H.N==61
S=np.load(next(E.parent.glob('787-*'))/'outputs/theta0.npz');M=K.Map(H.g)
M.coef=torch.tensor(S['coef'],device='cuda',dtype=torch.float64)
params=dict(M.params())
for n,p in params.items():assert np.array_equal(p.cpu().numpy(),S[n]);p.requires_grad_(n=='xyz')
states={'theta0':S['xyz']}
for ax in [0,2]:
 for sg in [-1,1]:
  a=S['xyz'].copy();a[:,ax]+=np.float32(sg*.005);states[f'{"X" if ax==0 else "Z"}{sg:+d}']=a
np.savez(O/'states800.npz',**states)
dump('states_seal.json',dict(states={n:sha(a) for n,a in states.items()},fixed={n:sha(S[n]) for n in params if n!='xyz'},coef=sha(S['coef']),timestamps_ms=H.g['timestamps_ms'].tolist(),shared_frame=H.S.tolist()))
targets=[];timing=[];maxerr=[]
for j in range(61):
 guard();t=time.monotonic();K.MEMO.key=None
 with torch.no_grad():pred=M.predict(H,H.camera(j));target=pred.float();assert torch.isfinite(target).all()
 targets.append(target.cpu().numpy());maxerr.append(float((pred-target.double()).abs().max()))
 torch.cuda.synchronize();timing.append(time.monotonic()-t)
 dump('cursor.json',dict(phase='target',next_frame=j+1,target_hashes=[sha(x) for x in targets]))
 if j==3:
  forecast=time.monotonic()-T+57*max(timing)*1.2+61*max(timing)*4*1.2+150
  dump('truth_gate_forecast.json',dict(elapsed_s=time.monotonic()-T,forward_frame_s=timing,forecast_s=forecast,gate=1350,scope='target and mandatory truth backward only; remaining S science not admitted'))
  assert forecast<1350 and cpu()+forecast<1800,'truth gate forecast'
target=np.stack(targets);np.savez_compressed(O/'hard_truth_target800.npz',target=target,ms=H.g['timestamps_ms'])
energy=float(np.square(target.astype(np.float64)).sum());assert np.isfinite(energy) and energy>0
G=np.zeros_like(S['xyz'],dtype=np.float64);rows=[];bt=[]
for j in range(61):
 guard();t=time.monotonic();K.MEMO.key=None;params['xyz'].grad=None
 pred=M.predict(H,H.camera(j),True);tar=torch.tensor(target[j],device='cuda',dtype=torch.float64)
 residual=pred-tar;loss=.5*residual.square().sum()/energy;loss.backward();torch.cuda.synchronize()
 g=params['xyz'].grad.detach().cpu().numpy().copy();assert np.isfinite(g).all();G+=g
 rows.append(dict(frame=j,loss=float(loss),sse=float(residual.square().sum()),nonzero_residual=int((residual!=0).sum()),maxabs_residual=float(residual.abs().max()),gradient_norm=float(np.linalg.norm(g.astype(float)))))
 bt.append(time.monotonic()-t)
 # Atomic cursor includes ordered partial sum; an interruption never silently reuses a frame.
 tmp=O/'truth_checkpoint.tmp.npz';np.savez(tmp,gradient_sum=G,next_frame=j+1,losses=np.array([r['loss'] for r in rows]));tmp.replace(O/'truth_checkpoint.npz')
 dump('cursor.json',dict(phase='truth_backward',next_frame=j+1,target_file_sha256=hashlib.sha256((O/'hard_truth_target800.npz').read_bytes()).hexdigest(),rows=rows))
np.savez_compressed(O/'hard_truth_gradient800.npz',xyz=G)
passed=bool(np.all(G==0))
out=dict(status='PASS' if passed else 'UNAVAILABLE: HARD_TRUTH_NONZERO',hard_truth_exact_zero=passed,gradient_norm=float(np.linalg.norm(G)),gradient_maxabs=float(abs(G).max()),gradient_nonzero_coordinates=int((G!=0).sum()),energy=energy,normalized_data_loss=float(sum(r['loss'] for r in rows)),sse=float(sum(r['sse'] for r in rows)),prediction_dtype=str(pred.dtype),target_dtype=str(target.dtype),target_cast_maxabs=max(maxerr),rows=rows,forward_s=timing,backward_s=bt,peak_vram_bytes=torch.cuda.max_memory_allocated(),gpu_process_s_internal=time.monotonic()-T,whole_worker_cpu_s=cpu(),unrun=['four perturbed hard gradients','S implementation and fixtures','S gradients','all steps and geometry scores','F and derivative probes'])
dump('hard_truth_gate800.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['rows','forward_s','backward_s']}),flush=True)
