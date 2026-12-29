"""Sealed fixed-state audit; no optimizer steps or coefficient fitting."""
import os,sys,json,time,hashlib,traceback
from pathlib import Path
TSTART=time.monotonic(); CPUSTART=time.process_time()
E=Path(__file__).resolve().parents[1]; R=E.parents[1]
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text()); os.environ.update(C['env'])
sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
from gaussian_renderer.move2_points771 import point_beam_and_coords

torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
O=E/'outputs'; O.mkdir(exist_ok=True)
def dump(name,obj):
 p=O/name; q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x))); q.replace(p)
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def guard():
 assert time.monotonic()-TSTART<290,'cumulative process guard 290 s'
 assert time.process_time()-CPUSTART<3500,'CPU cap'
 assert not (R/'.paused').exists() and not (R/'queue/.paused').exists(),'manual pause'
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert avail>=4*2**30,'host pressure'
def receipt(status):
 torch.cuda.synchronize(); dump('cost.json',dict(status=status,process_s=time.monotonic()-TSTART,cpu_s=time.process_time()-CPUSTART,peak_vram_bytes=torch.cuda.max_memory_allocated()))
# Saved truth construction is Map(H.g), not Map(profile): identical to load_start780.
H=K.Half(E/'configs/fit780_nov18_MT_S.json','B'); sel=np.arange(0,H.N,8)
for key in ('timestamps_ms','frame_index'): H.g[key]=np.asarray(H.g[key])[sel]
H.N=len(sel); assert H.N==61
X775=R/'experiments/775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'
X780=R/'experiments/780-calm-size-steps-on-the-twin-truth-starts-last-optimizer-fix'
st=dict(np.load(X775/'outputs/nov18/mt_start_B.npz')); info=json.loads(str(st['info'])); energy=info['energy']
assert np.array_equal(st['timestamps_ms'],H.g['timestamps_ms'])
M=K.Map(H.g); M.coef=torch.tensor(st['coef'],device='cuda',dtype=torch.float64)
tr=K.Trainer(H,M,0,energy)
# Prevent any accidental trajectory, including through Trainer.
def forbidden(*a,**kw): raise RuntimeError('optimizer.step forbidden in 784')
tr.opt.step=forbidden; tr.step=forbidden
params=dict(M.params()); saved={n:p.detach().clone() for n,p in params.items()}; coef=M.coef.clone()
statehash={n:sha(p.cpu().numpy()) for n,p in saved.items()}; statehash['coef']=sha(coef.cpu().numpy())
def restore():
 with torch.no_grad():
  for n,p in params.items(): p.copy_(saved[n]); p.grad=None
 assert all(sha(p.detach().cpu().numpy())==statehash[n] for n,p in params.items())
 assert torch.equal(M.coef,coef)
restore()
batches=[tr.batch(u)[0] for u in range(16)]; weights=np.array([len(b)/H.N for b in batches]); assert sorted(sum(batches,[]))==list(range(61))
old=json.loads((X780/'outputs/S/nov18/arms/arm_B_s0_MT.json').read_text()); assert [r['batch'] for r in old['records'][:16]]==batches
EPS={g['name']:g['eps'] for g in tr.opt.param_groups}; LR=K.LR
pen=K.PENALTY*float(M.coef[2:2+H.K].square().sum())
dump('inputs.json',dict(N=H.N,timestamps_ms=H.g['timestamps_ms'],batches=batches,weights=weights,energy=energy,coef=st['coef'],state_hash=statehash,eps=EPS,lr=LR,profile_loss=info['loss']))
# Boundary audit: exact visibility decisions plus renderer saturation/support masks and point bilinear cells.
TRACE=[]; origRD=K.MEMO.fn
# Memo retains the decisions in its value, so collect after its invocation on both channels.
def rd(*a,**kw):
 kw['return_decisions']=True
 return origRD(*a,**kw)
K.MEMO.fn=rd
origRender=K.GR.render_sonar
def render(*a,**kw):
 out=origRender(*a,**kw); dec=K.MEMO.val[1].get('decisions',{})
 TRACE.append({k:sha(v.detach().cpu().numpy()) for k,v in dec.items()})
 x=out['render']; TRACE.append(dict(zero=sha((x==0).cpu().numpy()),sat=sha((x==1).cpu().numpy())))
 return out
K.GR.render_sonar=render
def psig(cam):
 with torch.no_grad():
  pr,_=point_beam_and_coords(M.P,cam,H.cfg)
  return [sha(v.cpu().numpy()) for v in (pr.valid,pr.row.clamp(0,199).floor(),pr.col.clamp(0,255).floor())]
def signature(cam): return dict(surfel=list(TRACE),point=psig(cam))
cache={}; baselineSig={}; grads={n:[] for n in params}; timing=[]; Lframes=[]
def frame(j):
 guard(); restore(); TRACE.clear(); cam=H.camera(j); t=time.monotonic()
 a,b,pts=M.channels(H,cam,True)
 pred=K.blur3(coef[0]*a+coef[1]*b+torch.tensordot(coef[2:2+H.K],pts,1))+(H.BGX@coef[2+H.K:]).reshape(200,256)
 loss=.5*(pred-H.target(j)).square().sum()/energy
 baselineSig[j]=signature(cam); cache[j]=(a.detach().cpu(),b.detach().cpu())
 loss.backward(); torch.cuda.synchronize()
 for n,p in params.items():
  assert p.grad is not None and torch.isfinite(p.grad).all(),f'nonfinite/missing gradient {j} {n}'
  grads[n].append(p.grad.detach().cpu().numpy().copy())
 Lframes.append(float(loss)); timing.append(time.monotonic()-t)
for j in range(4): frame(j)
# Bitwise point-channel reuse check at disposable point perturbation on timing frames.
tp=time.monotonic(); reuse=[]; forward=[]
for j in range(4):
 restore()
 with torch.no_grad(): M.P.add_(.00005)
 TRACE.clear(); t=time.monotonic(); a,b,pt=M.channels(H,H.camera(j)); torch.cuda.synchronize(); forward.append(time.monotonic()-t)
 ca,cb=cache[j]; reuse.append(torch.equal(a.cpu(),ca) and torch.equal(b.cpu(),cb))
restore(); assert all(reuse),'point reuse bitwise check failed'
# Forecast counts remaining gradients, original accumulation4, baseline repeat122, FD joint244,
# realized joint122; cached points FD244 + realized122. Use measured costs plus conservative cache estimate.
fwd=max(forward); grad=max(timing); elapsed=time.monotonic()-TSTART
forecast=elapsed+57*grad+4*grad+(122+244+122)*fwd+366*.012+10
forecastrec=dict(elapsed_s=elapsed,gradient_frame_s=timing,forward_frame_s=forward,point_reuse_bitwise=reuse,forecast_process_s=forecast,threshold_s=250)
dump('forecast.json',forecastrec); print('FORECAST',forecastrec,flush=True)
assert forecast<=250,'PAUSED forecast >250 s; no shrink allowed'
for j in range(4,61):
 frame(j)
 if j%10==0: print('grad',j,time.monotonic()-TSTART,flush=True)
G={n:np.stack(v).astype(np.float64) for n,v in grads.items()}; np.savez_compressed(O/'gradients.npz',**G)
full={n:a.sum(axis=0,dtype=np.float64) for n,a in G.items()}; GB={n:np.stack([a[b].sum(axis=0)*61/len(b) for b in batches]) for n,a in G.items()}
noise={}; directions={}
for n in params:
 g=full[n]; gb=GB[n]; agg=np.tensordot(weights,gb,1); err=agg-g
 ab=float(np.abs(err).max()); rel=float(np.linalg.norm(err)/max(np.linalg.norm(g),1e-300)); assert ab<=1e-6 and (np.linalg.norm(g)==0 or rel<=1e-5)
 scatter=float(np.dot(weights,np.square(gb-g).reshape(16,-1).sum(1))); be=float(np.dot(weights,np.square(gb).reshape(16,-1).sum(1))); signal=float(np.square(g).sum())
 d=-LR[n]*gb/(np.abs(gb)+EPS[n]); directions[n]=d
 dots=(d*g).reshape(16,-1).sum(1)
 noise[n]=dict(aggregation_maxabs=ab,aggregation_relL2=rel,f=scatter/be if be>0 else None,null_f=15.25/16.25,rho=signal/(scatter/15.25) if scatter>0 else None,full_norm=float(np.linalg.norm(g)),mean_batch_norm=float(weights@np.linalg.norm(gb.reshape(16,-1),axis=1)),rms_batch_norm=be**.5,zero_share=float((G[n]==0).mean()),batch_dot=dots,non_descent_weight=float(weights[(dots>=0)&(np.linalg.norm(d.reshape(16,-1),axis=1)>0)].sum()))
dump('noise.json',noise); np.savez_compressed(O/'directions.npz',**{f'batch_{n}':d for n,d in directions.items()},**{f'full_{n}':-LR[n]*g/(np.abs(g)+EPS[n]) for n,g in full.items()})
# Original float32 accumulation and Adam first-step operations; no state/optimizer mutation.
restore()
for j in batches[0]:
 guard(); pred=M.predict(H,H.camera(j),True); loss=.5*(pred-H.target(j)).square().sum()/energy*61/len(batches[0]); loss.backward()
b1={}; repro={}; hist=np.load(X780/'outputs/S/nov18/arms/update1_B_MT.npz')
for n,p in params.items():
 g=p.grad.detach(); assert torch.isfinite(g).all()
 # torch Adam non-capturable algorithm: m=.1*g, v=.001*g*g; denom=sqrt(v)/sqrt(1-beta2)+eps; addcdiv(alpha=-lr/(1-beta1)).
 m=torch.zeros_like(g).lerp_(g,1-.9); v=torch.zeros_like(g).mul_(.999).addcmul_(g,g,value=1-.999)
 den=v.sqrt().div_((1-.999)**.5).add_(EPS[n]); dest=saved[n].clone().addcdiv_(m,den,value=-LR[n]/(1-.9))
 b1[n]=(dest-saved[n]).cpu().numpy().astype(np.float64)
 if n in ('scaling','opacity'):
  actual=np.abs(b1[n]); err=float(np.abs(actual-hist[n]).max()); assert err<=1e-6,f'update1 {n} {err}'
  ag=g.abs().double().flatten(); de=torch.tensor(actual,device='cuda').flatten(); order=torch.argsort(ag,descending=True); cum=ag[order].square().cumsum(0); mask=torch.zeros_like(ag,dtype=torch.bool)
  if float(cum[-1])>0: mask[order[:int(torch.searchsorted(cum,.5*cum[-1]))+1]]=True
  quant=lambda x:torch.quantile(x,torch.tensor([0,.1,.5,.9,.99,1],device='cuda',dtype=torch.float64)).tolist() if x.numel() else None
  obs=dict(step_quantiles_all=quant(de),step_quantiles_nonzero=quant(de[ag>0]),step_quantiles_energy=quant(de[mask]))
  oldq=old['steps'][0]['groups780'][n]; qerr=max(abs(x-y) for key,vv in obs.items() for x,y in zip(vv,oldq[key])); assert qerr<=1e-6
  repro[n]=dict(maxabs=err,quantile_maxabs=qerr,quantiles=obs)
dump('reproduction.json',repro); restore()
dfull={n:-LR[n]*g/(np.abs(g)+EPS[n]) for n,g in full.items()}
# Derivative direction is analytic float64 first batch, as original protocol. Realized b1 uses exact original rounding.
danalytic={n:d[0] for n,d in directions.items()}
np.savez_compressed(O/'realized_raw_directions.npz',**{f'full_{n}':v for n,v in dfull.items()},**{f'b1_{n}':v for n,v in b1.items()})
def apply(d,h,points=False,clamp=False):
 restore()
 with torch.no_grad():
  for n,p in params.items():
   if points and n!='points':continue
   p.copy_(saved[n]+h*torch.tensor(d[n],device='cuda',dtype=p.dtype))
  if clamp:
   M.m._scaling.clamp_(K.LO_S,K.HI_S); M.m._opacity.clamp_(K.LO_O,K.HI_O)
   dis=M.P-M.P0; norm=dis.norm(dim=1,keepdim=True)
   M.P.copy_(torch.where(norm>K.POINT_BALL,M.P0+dis*(K.POINT_BALL/norm.clamp_min(1e-30)),M.P))
 return {n:(p.detach()-saved[n]).cpu().numpy() for n,p in params.items()}
def evaluate(cached=False,check=False):
 vals=[]; changes=[]
 for j in range(61):
  guard(); TRACE.clear(); cam=H.camera(j)
  with torch.no_grad():
   if cached:
    a,b=cache[j]; a=a.to('cuda'); b=b.to('cuda'); pts=K.point_basis(M.P,cam,H.cfg)
    pred=K.blur3(coef[0]*a+coef[1]*b+torch.tensordot(coef[2:2+H.K],pts,1))+(H.BGX@coef[2+H.K:]).reshape(200,256)
   else: pred=M.predict(H,cam)
   vals.append(float(.5*(pred-H.target(j)).square().sum()/energy))
   if check:
    sig=signature(cam)
    changed=(sig['point']!=baselineSig[j]['point'] or (not cached and sig['surfel']!=baselineSig[j]['surfel']))
    if changed: changes.append(j)
 return float(np.sum(vals,dtype=np.float64)+pen),changes
restore(); l0,_=evaluate(); restore(); l02,_=evaluate(); tau=max(1e-9,10*abs(l0-l02)); dump('baseline.json',dict(loss=l0,repeat=l02,tau=tau,gradient_loss_sum=sum(Lframes)+pen,profile_loss=info['loss']))
fd={}
for point in (False,True):
 key='points' if point else 'joint'; ana=sum(float((full[n]*danalytic[n]).sum()) for n in params if not point or n=='points'); rows=[]
 for h in (.01,.005):
  apply(danalytic,h,point); lp,cp=evaluate(point,True); restore()
  apply(danalytic,-h,point); lm,cm=evaluate(point,True); restore()
  derivative=(lp-lm)/(2*h); rows.append(dict(h=h,plus=lp,minus=lm,derivative=derivative,error=abs(derivative-ana),within_bar=abs(derivative-ana)<=1e-6+.02*abs(ana),boundary_frames=sorted(set(cp+cm))))
 fd[key]=dict(analytic=ana,probes=rows,valid=all(r['within_bar'] and not r['boundary_frames'] for r in rows))
 dump('finite_difference.json',fd); print('FD',key,time.monotonic()-TSTART,flush=True)
real={}; disps={}
for name,d,point in [('full',dfull,False),('b1',b1,False),('full_points',dfull,True),('b1_points',b1,True)]:
 disp=apply(d,1,point,True); loss,_=evaluate(point); restore(); dot=sum(float((full[n]*disp[n]).sum()) for n in params)
 real[name]=dict(loss=loss,delta=loss-l0,g_dot_realized_d=dot,curvature_remainder=loss-l0-dot,split_available=fd['points' if point else 'joint']['valid'],raw_direction_dot=sum(float((full[n]*d[n]).sum()) for n in params if not point or n=='points'))
 for n in params:disps[f'{name}_{n}']=disp[n]
 dump('realized.json',real); print('REAL',name,real[name],time.monotonic()-TSTART,flush=True)
np.savez_compressed(O/'realized_displacements.npz',**disps)
assert all(np.isfinite(x['loss']) for x in real.values())
step=real['full']['delta']>tau; noiseRisk=real['full']['delta']<=tau<real['b1']['delta']; pointRisk=any(real[n]['delta']>tau and real[n+'_points']['delta']>=.5*real[n]['delta'] for n in ('full','b1'))
labels=(['STEP-RISK'] if step else [])+(['NOISE-RISK'] if noiseRisk else [])+(['POINT-RISK'] if pointRisk else [])
if not labels: labels=['NONE'] if real['full']['delta']<0 and real['b1']['delta']<0 else ['UNAVAILABLE: no sealed label covers boundary/flat case']
dump('decision.json',dict(labels=labels,tau=tau,fd_valid={k:v['valid'] for k,v in fd.items()},no_optimizer_steps=True,coefficients_frozen=True)); restore(); receipt('complete')
