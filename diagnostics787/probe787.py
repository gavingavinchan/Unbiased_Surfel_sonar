import os,sys,time,json,hashlib,traceback
from pathlib import Path
T=time.monotonic(); CPU=time.process_time(); E=Path(__file__).resolve().parents[1]; R=E.parents[1]; O=E/'outputs'; X=R/'experiments/784-fixed-truth-gradient-audit-for-the-january-decision'
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
from gaussian_renderer.move2_points771 import point_beam_and_coords
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(name,v):
 p=O/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def forbidden(*a,**k):raise RuntimeError('optimizer/trainer step and coefficient solve forbidden in 787')
torch.optim.Adam.step=forbidden;K.Trainer.step=forbidden;K.profile=forbidden;K.SN.Statistics.solve=forbidden
for f,v in json.loads((E/'provenance/source_seal.json').read_text()).items():assert hashlib.sha256((E/f).read_bytes()).hexdigest()==v,f
def guard():
 assert time.monotonic()-T<580,'GPU process cap guard'
 assert time.process_time()-CPU<1650,'CPU guard'
 assert not any(p.exists() for p in [R/'.paused',R/'queue/.paused']),'manual pause'
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert avail>=4*2**30,'host memory pressure'
def receipt(status):
 torch.cuda.synchronize();dump('cost.json',dict(status=status,process_s=time.monotonic()-T,cpu_s=time.process_time()-CPU,peak_vram_bytes=torch.cuda.max_memory_allocated()))
try:
 H=K.Half(E/'configs/fit780_nov18_MT_S.json','B'); sel=np.arange(0,H.N,8)
 for n in ['timestamps_ms','frame_index']:H.g[n]=np.asarray(H.g[n])[sel]
 H.N=len(sel);assert H.N==61
 I=json.loads((X/'outputs/inputs.json').read_text());assert list(H.g['timestamps_ms'])==I['timestamps_ms']
 M=K.Map(H.g);M.coef=torch.tensor(I['coef'],device='cuda',dtype=torch.float64); coef=M.coef.clone();energy=I['energy'];assert energy==485.75579107112014
 params=dict(M.params());saved={n:p.clone() for n,p in params.items()}; groups=list(params)
 S=np.load(O/'theta0.npz');G=dict(np.load(O/'gradient.npz'));D=np.load(O/'directions.npz');rounding=json.loads((O/'rounding.json').read_text())
 def verify():
  for n,p in params.items():assert sha(p.cpu().numpy())==I['state_hash'][n],n
  assert sha(M.coef.cpu().numpy())==I['state_hash']['coef']
 def restore():
  for n,p in params.items():p.copy_(saved[n])
  verify()
 verify(); assert all(np.array_equal(p.cpu().numpy(),S[n]) for n,p in saved.items())
 pen=K.PENALTY*float(coef[2:2+H.K].square().sum())
 TRACE={};origRD=K.MEMO.fn
 def rd(*a,**kw):kw['return_decisions']=True;return origRD(*a,**kw)
 K.MEMO.fn=rd
 def observe(key,t):
  a=t.detach().cpu().numpy();TRACE.setdefault(key,[]).append(dict(hash=sha(a),shape=list(a.shape),nonzero=int(np.count_nonzero(a))))
 origRaster=K.GR._rasterize_sonar_event_volume_matched_fallback
 def raster(*a,**kw):
  out=origRaster(*a,**kw)
  observe('deposition_support_zero',out[2]==0);observe('deposition_returns_zero',out[0]==0)
  return out
 K.GR._rasterize_sonar_event_volume_matched_fallback=raster
 origRender=K.GR.render_sonar
 def render(*a,**kw):
  out=origRender(*a,**kw)
  for k,v in K.MEMO.val[1]['decisions'].items():observe('visibility_'+k,v)
  observe('renderer_zero',out['render']==0);observe('renderer_saturation',out['render']==1)
  return out
 K.GR.render_sonar=render
 def frame(j):
  guard();TRACE.clear();t=time.monotonic();cam=H.camera(j)
  with torch.no_grad():
   pred=M.predict(H,cam);loss=float(.5*(pred-H.target(j)).square().sum()/energy)
   pr,_=point_beam_and_coords(M.P,cam,H.cfg)
   for k,v in [('valid',pr.valid),('row_cell',pr.row.clamp(0,199).floor()),('col_cell',pr.col.clamp(0,255).floor())]:observe('point_'+k,v)
  torch.cuda.synchronize();return loss,dict(TRACE),time.monotonic()-t
 base=[];bs=[];bt=[]
 for j in range(4):
  l,s,t=frame(j);base.append(l);bs.append(s);bt.append(t)
 elapsed=time.monotonic()-T;forecast=elapsed+(24*61-4)*max(bt[1:])*1.2+15
 dump('forecast.json',dict(elapsed_s=elapsed,pilot_frame_s=bt,remaining_frames=24*61-4,forecast_process_s=forecast,forecast_cpu_s=forecast,gate_gpu_s=520,gate_cpu_s=1500,closure_s=15,headroom=1.2))
 print('FORECAST',forecast,bt,flush=True)
 if forecast>520 or forecast>1500:raise RuntimeError('PAUSED complete forecast infeasible; scientific set unchanged')
 for j in range(4,61):
  l,s,t=frame(j);base.append(l);bs.append(s);bt.append(t)
 l0=float(np.sum(base,dtype=np.float64)+pen);assert abs(l0-.22536421484552138)<=1e-9,('baseline parity',l0)
 dump('baseline.json',dict(loss=l0,frames=base,signatures=bs,times_s=bt,penalty=pen,tau=max(1e-9,10*abs(l0-.22536421484552138))))
 rows=[];disps={};states={};old=json.loads((X/'outputs/realized.json').read_text());oldDisp=np.load(X/'outputs/realized_displacements.npz')
 for idx,q in enumerate(json.loads((E/'configs/grid.json').read_text())):
  guard();assert time.monotonic()-T+61*max(bt[1:])*1.2+8<590,'remaining cost insufficient'
  restore();r=q['ray'];h=q['h'];ray='full' if r.startswith('group_') else r;d={n:D[f'{ray}_{n}'] if not r.startswith('group_') or n==r[6:] else np.zeros_like(D[f'{ray}_{n}']) for n in groups}
  audit={};actual={};requested={}
  for n,p in params.items():
   requested[n]=h*d[n];p.copy_(saved[n]+h*torch.tensor(d[n],device='cuda',dtype=p.dtype)); before=p.clone()
   if n=='scaling':p.clamp_(K.LO_S,K.HI_S)
   if n=='opacity':p.clamp_(K.LO_O,K.HI_O)
   if n=='points':
    dd=M.P-M.P0;nn=dd.norm(dim=1,keepdim=True);M.P.copy_(torch.where(nn>K.POINT_BALL,M.P0+dd*(K.POINT_BALL/nn.clamp_min(1e-30)),M.P))
   disp=(p-saved[n]).cpu().numpy();actual[n]=disp;req=requested[n]
   audit[n]=dict(hits=int((p!=before).sum()),relative_error=float(np.linalg.norm(disp-req)/max(np.linalg.norm(req),1e-300)),rounded_zero=int(((req!=0)&(disp==0)).sum()),unchanged=bool((disp==0).all()),norm=float(np.linalg.norm(disp)),maxabs=float(np.abs(disp).max()))
   disps[f'{idx}_{n}']=disp;states[f'{idx}_{n}']=p.cpu().numpy().copy()
  norm=lambda dd:float(sum(np.square(v).sum() for v in dd.values())**.5)
  rel=norm({n:actual[n]-requested[n] for n in groups})/max(norm(requested),1e-300)
  dot=float(sum((G[n]*actual[n]).sum() for n in groups));vals=[];sig=[];times=[];changes={k:[] for k in bs[0]}
  if q.get('reuse'):
   assert all(np.array_equal(actual[n],oldDisp[f'{r}_{n}']) for n in groups),'reuse identity'
   loss=old[r]['loss'];changes=None
  else:
   for j in range(61):
    l,s,t=frame(j);assert np.isfinite(l);vals.append(l);sig.append(s);times.append(t)
    for k in bs[j]:
     if s[k]!=bs[j][k]:changes[k].append(j)
   loss=float(np.sum(vals,dtype=np.float64)+pen)
  restore()
  row=dict(**q,loss=loss,delta=loss-l0,delta_over_O1=(loss-l0)/1e-4,dot=dot,remainder=loss-l0-dot,relative_error=rel,audit=audit,frames=vals,signatures=sig,changed_frames=changes,times_s=times)
  rows.append(row);dump('probes.json',rows);np.savez_compressed(O/'displacements.npz',**disps);np.savez_compressed(O/'probe_states.npz',**states)
  receipt('in progress');print('PROBE',idx,r,h,row['delta'],time.monotonic()-T,flush=True)
 restore();receipt('complete')
except BaseException:
 (E/'logs/error.txt').write_text(traceback.format_exc());receipt('partial');raise
