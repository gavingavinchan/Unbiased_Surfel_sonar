import os,sys,time,json,hashlib,traceback,pickle,gzip
from pathlib import Path
T=time.monotonic();CPU=time.process_time();E=Path(__file__).resolve().parents[1];R=E.parents[1];X=R/'experiments/787-fixed-state-gradient-and-branch-probes';O=E/'outputs'
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
import gaussian_renderer.move2_points771 as PT
from gaussian_renderer.frozen788 import HOOK as hook,install,Transform
import ast

torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def dump(n,v):
 p=O/n;q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def forbidden(*a,**kw):raise RuntimeError('forbidden full-state optimization/backward/solve')
torch.optim.Adam.step=forbidden;K.Trainer.step=forbidden;K.profile=forbidden;K.SN.Statistics.solve=forbidden
# No full-state backward is ever called. Fixture-only autograd.grad below.
def guard():
 assert time.monotonic()-T<680 and time.process_time()-CPU<1700
 assert not any(p.exists() for p in [R/'.paused',R/'queue/.paused'])
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert avail>=4*2**30

def cost(status):
 if torch.cuda.is_initialized():torch.cuda.synchronize()
 dump('cost.json',dict(status=status,process_s=time.monotonic()-T,cpu_s=time.process_time()-CPU,peak_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0))
try:
 H=K.Half(E/'configs/fit780_nov18_MT_S.json','B');sel=np.arange(0,H.N,8)
 for n in ['timestamps_ms','frame_index']:H.g[n]=np.asarray(H.g[n])[sel]
 H.N=len(sel);assert H.N==61
 I=json.loads((R/'experiments/784-fixed-truth-gradient-audit-for-the-january-decision/outputs/inputs.json').read_text());assert list(H.g['timestamps_ms'])==I['timestamps_ms']
 M=K.Map(H.g);M.coef=torch.tensor(I['coef'],device='cuda',dtype=torch.float64)
 params=dict(M.params());saved={n:p.clone() for n,p in params.items()};coef=M.coef.clone();energy=I['energy']
 def verify():
  for n,p in params.items():assert sha(p.cpu().numpy())==I['state_hash'][n]
  assert sha(M.coef.cpu().numpy())==I['state_hash']['coef']
 def restore():
  for n,p in params.items():p.copy_(saved[n])
  verify();K.MEMO.key=None
 verify();pen=K.PENALTY*float(coef[2:2+H.K].square().sum())
 def frame(j):
  guard();t=time.monotonic()
  with torch.no_grad():
   pred=M.predict(H,H.camera(j));assert torch.isfinite(pred).all()
   loss=float(.5*(pred-H.target(j)).square().sum()/energy)
  torch.cuda.synchronize();return loss,time.monotonic()-t
 base=[];bt=[]
 if '--resume' in sys.argv:
  old=json.loads((O/'production.json').read_text());base=old['frames'];bt=old['times_s']
 else:
  for j in range(61):
   l,t=frame(j);base.append(l);bt.append(t)
 l0=float(np.sum(base,dtype=np.float64)+pen);assert abs(l0-.22536421484552138)<=1e-9
 dump('production.json',dict(loss=l0,frames=base,times_s=bt,penalty=pen))
 print('PRODUCTION',l0,flush=True)
 # Tiny CPU fixture covers covariance conditioning, support event selection,
 # continuous renormalization, dense deposition, clipping, and point bilinear cells.
 os.environ['SONAR_DEPOSITION_CHECKPOINT']='0' # fixture-only checkpoint recomputation avoidance
 originals={n:getattr(K.GR,n) for n in ['_condition_sigma_2d','_build_multibin_support_weights_batch','_rasterize_sonar_event_volume_matched_fallback']}
 install(K.GR,PT);K.point_basis=PT.point_basis
 def fixture(x):
  sig=torch.stack((x[0]+1.1,x[1]*.03,x[1]*.03,x[2]+1.8)).reshape(1,2,2)
  sig=K.GR._condition_sigma_2d(sig)
  mu=torch.stack((x[3]+2.2,x[4]+2.7)).reshape(1,2)
  vals=K.GR._rasterize_sonar_event_volume_matched_fallback(mu,sig,x.new_tensor([1.]),torch.tensor([0]),torch.tensor([0]),(x[5]+.4).reshape(1),x.new_tensor([.7]),6,6,1)[0]
  return (vals.square()*torch.arange(36,dtype=x.dtype).reshape(6,1,6)).sum()
 xx=torch.tensor([.2,.4,.3,.1,.2,.1],dtype=torch.float64,requires_grad=True)
 hook.begin('off');f=fixture(xx);g=torch.autograd.grad(f,xx)[0]
 hook.begin('capture');fc=fixture(xx);trace=hook.current.copy();gc=torch.autograd.grad(fc,xx)[0]
 hook.begin('freeze',trace);ff=fixture(xx);gf=torch.autograd.grad(ff,xx)[0]
 err=float((gf-g).abs().max());assert float(ff)==float(f) and err<1e-10
 dump('fixture.json',dict(production=float(f),capture=float(fc),frozen=float(ff),max_gradient_error=err,gradient=g.tolist(),frozen_gradient=gf.tolist(),decisions=len(trace)))
 os.environ['SONAR_DEPOSITION_CHECKPOINT']=C['env']['SONAR_DEPOSITION_CHECKPOINT']
 # ray-depth outputs are detached discrete summaries; replay the four operative
 # sample arrays and recompute their arithmetic reduction, never cache fraction.
 rd=K.MEMO.fn
 def visibility(*a,**kw):
  kw['return_decisions']=True;y,d=rd(*a,**kw)
  masks={n:hook.pick('visibility/'+n,v) for n,v in d['decisions'].items()}
  weights=torch.where(masks['ok']&~masks['hidden'],1/masks['multiplicity'].clamp_min(1).double(),0.)
  y=weights.reshape(len(a[0]),256).mean(-1).to(y.dtype)
  return y,d
 K.MEMO.fn=visibility
 # Existing nonfinite sanitizers must fail instead of hiding nonfinite inputs.
 nt=torch.nan_to_num
 def finite_only(x,*a,**kw):
  assert torch.isfinite(x).all(),'nonfinite forbidden'
  return nt(x,*a,**kw)
 torch.nan_to_num=finite_only
 captures=[];caploss=[];captimes=[]
 for j in range(61):
  K.MEMO.key=None;hook.begin('capture');l,t=frame(j)
  trace=hook.current.copy()
  with gzip.open(O/f'decisions_{j:02}.pkl.gz','wb',compresslevel=1) as f:pickle.dump(trace,f,protocol=5)
  caploss.append(l);captimes.append(t)
  assert abs(l-base[j])<=1e-9,('capture parity',j,l,base[j])
  if j==3:
   # mandatory prefix: remaining capture, F0, F1, grad F, geomA F/live;
   # optional full and V in sealed shrink order. Include fixture/setup so far.
   elapsed=time.monotonic()-T+sum(json.loads(p.read_text())['process_s'] for p in (E/'provenance').glob('attempt*_cost.json'));mx=max(captimes[1:]); forecasts={}
   for name,passes in [('all',23),('drop_V',19),('drop_V_full',15)]:
    forecasts[name]=elapsed+((passes*61)-4)*mx*1.2+20
   dump('forecast.json',dict(elapsed_s=elapsed,pilot_s=captimes,max_s_frame=mx,forecasts_s=forecasts,gate_s=600))
   print('FORECAST',forecasts,flush=True)
   if forecasts['drop_V_full']>600:
    dump('decision.json',dict(label='FROZEN-UNAVAILABLE',blocker='implemented hook mandatory-prefix forecast exceeds 600 GPU-process-s gate',forecasts=forecasts));cost('unavailable');sys.exit(0)
 dump('capture.json',dict(loss=float(np.sum(caploss)+pen),frames=caploss,times_s=captimes))
 # F0 actual frozen baseline replay (not capture parity alone).
 f0=[];f1=[];flips=[];states=np.load(X/'outputs/probe_states.npz')
 for mode in ['F0','F1']:
  restore()
  if mode=='F1':
   for n,p in params.items():p.copy_(torch.tensor(states['0_'+n],device=p.device))
  vals=[];changes=[]
  for j in range(61):
   with gzip.open(O/f'decisions_{j:02}.pkl.gz','rb') as f:tr=pickle.load(f)
   hook.begin('freeze',tr);K.MEMO.key=None;l,t=frame(j);vals.append(l)
   changes.append({k:v for k,v in hook.flips.items() if v})
  restore();target=base if mode=='F0' else json.loads((X/'outputs/probes.json').read_text())[0]['frames']
  err=max(abs(a-b) for a,b in zip(vals,target));dump(mode+'.json',dict(frames=vals,max_frame_error=err,changed=changes))
  if err>1e-9 or (mode=='F1' and any(changes)):
   dump('decision.json',dict(label='FROZEN-UNAVAILABLE',blocker=mode+' expanded-trace/parity gate fails',max_frame_error=err,changed_frames=sum(bool(c) for c in changes)));cost('unavailable');sys.exit(0)
 dump('decision.json',dict(label='FROZEN-UNAVAILABLE',blocker='gates passed; ray execution not yet implemented'))
 cost('gates complete')
except BaseException:
 (E/'logs/error.txt').write_text(traceback.format_exc());cost('error');raise
