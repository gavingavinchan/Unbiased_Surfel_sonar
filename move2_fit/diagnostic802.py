"""Prospectively sealed repeats, pilot, ordered hard gradients; no geometry updates."""
import os,sys,json,time,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1];A=next(E.parent.glob('800-*'));O=E/'outputs';T=time.monotonic()
C=json.loads((E/'configs/fit780_nov18_MT_S.json').read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import numpy as np
import torch
from move2_fit import core771 as K
from utils.general_utils import build_rotation
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
CG=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
def cpu():return int((CG/'cpu.stat').read_text().split()[1])/1e6
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(n,v):
 p=O/n;q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def guard():
 assert not any(p.exists() for p in [R/'.paused',R/'queue/.paused']),'manual pause'
 avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert avail>=4*2**30,'memory pressure; exit with cursor'
 assert time.monotonic()-T+64.62<1350 and cpu()+79.183601<1800,'reserve'
def forbidden(*a,**k):raise RuntimeError('solver/update forbidden')
torch.optim.Adam.step=forbidden;K.Trainer.step=forbidden;K.profile=forbidden;K.SN.Statistics.solve=forbidden
S=np.load(next(E.parent.glob('787-*'))/'outputs/theta0.npz');states=np.load(A/'outputs/states800.npz');seal=json.loads((A/'outputs/states_seal.json').read_text())
for n in states.files:assert sha(states[n])==seal['states'][n]
H=K.Half(E/'configs/fit780_nov18_MT_S.json','B');sel=np.arange(0,H.N,8)
for n in ['timestamps_ms','frame_index']:H.g[n]=np.asarray(H.g[n])[sel]
H.N=len(sel);assert H.N==61 and H.g['timestamps_ms'].tolist()==seal['timestamps_ms'];assert H.S.tolist()==seal['shared_frame']
M=K.Map(H.g);M.coef=torch.tensor(S['coef'],device='cuda',dtype=torch.float64);params=dict(M.params())
for n,p in params.items():assert np.array_equal(p.cpu().numpy(),S[n]);p.requires_grad_(n=='xyz')
for n in params:
 if n!='xyz':assert sha(S[n])==seal['fixed'][n]
assert sha(S['coef'])==seal['coef']
targetfile=A/'outputs/hard_truth_target800.npz';thash=hashlib.sha256(targetfile.read_bytes()).hexdigest();assert thash=='3a024d60b971551a7eea71f2fc45124f010966c1510533ad8a59619c48e463e9'
z=np.load(targetfile);target=z['target'];assert np.array_equal(z['ms'],H.g['timestamps_ms']);energy=float(np.square(target.astype(float)).sum())
old=json.loads((A/'outputs/hard_truth_gate800.json').read_text());assert energy==old['energy'] and len(old['rows'])==61
G0=np.load(A/'outputs/hard_truth_gradient800.npz')['xyz'];ck=np.load(A/'outputs/truth_checkpoint.npz');assert np.array_equal(G0,ck['gradient_sum']) and int(ck['next_frame'])==61
assert float(sum(ck['losses']))==old['normalized_data_loss'];assert np.linalg.norm(G0)==old['gradient_norm']
normal=build_rotation(params['rotation']).detach().cpu().numpy()[:,:,2].astype(float)
def call(state,j):
 guard()
 with torch.no_grad():params['xyz'].copy_(torch.tensor(states[state],device='cuda'))
 assert sha(params['xyz'].detach().cpu().numpy())==seal['states'][state]
 K.MEMO.key=None;params['xyz'].grad=None;t=time.monotonic();pred=M.predict(H,H.camera(j),True)
 residual=pred-torch.tensor(target[j],device='cuda',dtype=torch.float64);loss=.5*residual.square().sum()/energy;loss.backward();torch.cuda.synchronize()
 g=params['xyz'].grad.detach().cpu().numpy().copy();assert np.isfinite(g).all()
 row=dict(frame=j,loss=float(loss.detach()),gradient_norm=float(np.linalg.norm(g.astype(float))),seconds=time.monotonic()-t)
 return g,row,pred.detach().cpu().numpy()
repeats=[];eps=0.;warmup=None
for j in [0,60]:
 g1,r1,p1=call('theta0',j);g2,r2,p2=call('theta0',j)
 if warmup is None:warmup=r1['seconds']
 dp=abs(p1-p2);fliprows=[]
 for p in [p1,p2]:
  cast=p.astype(np.float32);flips=cast!=target[j];ulp=np.maximum(abs(np.spacing(cast)),abs(np.spacing(target[j])))
  assert not np.any(flips & ((abs(cast.astype(float)-target[j])>ulp)|(dp==0))), 'unexplained cast flip'
  fliprows.append(dict(count=int(flips.sum()),maxabs=float(abs(cast.astype(float)-target[j]).max()),saved_float64_maxabs=float(abs(p-target[j].astype(float)).max())))
 eps=max(eps,abs(r1['loss']-r2['loss']),abs(r1['loss']-old['rows'][j]['loss']),abs(r2['loss']-old['rows'][j]['loss']))
 repeats.append(dict(frame=j,rows=[r1,r2],float64_repeat_maxabs=float(dp.max()),cast_flips=fliprows,gradient_repeat_maxabs=float(abs(g1-g2).max()),gradient_repeat_l2=float(np.linalg.norm((g1-g2).astype(float))),historical_gradient_norm=old['rows'][j]['gradient_norm']))
tau=max(1e-9,10*eps);dump('repeats802.json',dict(repeats=repeats,epsilon_repeat=eps,tau=tau,warmup_s=warmup))
# Eight fixed pilot calls, reused exactly once in ordered summation.
pilots={};times=[]
for state in states.files[1:]:
 pilots[state]={}
 for j in [0,60]:
  g,row,p=call(state,j);pilots[state][j]=(g,row);times.append(row['seconds'])
np.savez_compressed(O/'pilot802.npz',**{f'{s}_{j}':v[0] for s,d in pilots.items() for j,v in d.items()})
forecast=dict(historical_gpu_s=64.62,historical_cpu_s=79.183601,elapsed_s=time.monotonic()-T,cpu_s=cpu(),warmup_s=warmup,steady_max_s=max(times),remaining_calls=236,reserve_gpu_s=150,reserve_cpu_s=200)
forecast['gpu_total_s']=64.62+time.monotonic()-T+236*max(times)*1.2+150
forecast['cpu_total_s']=79.183601+cpu()+236*max(times)*1.2+200
dump('hard_forecast802.json',forecast);assert forecast['gpu_total_s']<1350 and forecast['cpu_total_s']<1800,'hard completion forecast UNAVAILABLE'
results=[]
for state in states.files[1:]:
 G=np.zeros_like(G0,dtype=float);rows=[]
 for j in range(61):
  if j in pilots[state]:g,row=pilots[state][j]
  else:g,row,_=call(state,j)
  G+=g;rows.append(row)
  tmp=O/'hard_checkpoint.tmp.npz';np.savez(tmp,gradient_sum=G,next_frame=j+1,losses=np.array([r['loss'] for r in rows]),state=state,target_sha=thash);tmp.replace(O/'hard_checkpoint.npz')
  dump('cursor802.json',dict(state=state,next_frame=j+1,rows=rows,target_sha=thash,source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 np.savez_compressed(O/f'hard_{state}.npz',xyz=G)
 e=np.sum(normal*(states[state].astype(float)-states['theta0'].astype(float)),axis=1);truthward=-e[:,None]*normal
 active=np.linalg.norm(G,axis=1)>0
 eff=float(np.sum(-G*truthward)/(np.linalg.norm(G)*np.linalg.norm(truthward)))
 ceiling=float(np.linalg.norm(truthward[active])/np.linalg.norm(truthward))
 results.append(dict(state=state,gradient_norm=float(np.linalg.norm(G)),E_H=eff,C_H=ceiling,P_start_m=float(np.sqrt(np.mean(e*e))),zero_surfel_share=float((~active).mean()),zero_coordinate_share=float((G==0).mean()),loss=float(sum(r['loss'] for r in rows)),rows=rows))
 dump('hard_results802.json',dict(directions=results))
median=float(np.median([r['gradient_norm'] for r in results]));assert np.isfinite(median) and median>0
ratio=float(np.linalg.norm(G0)/median);passed=old['normalized_data_loss']<=tau and ratio<=1e-6
out=dict(directions=results,tau=tau,epsilon_repeat=eps,relative_truth_gradient=ratio,median_perturbed_gradient_norm=median,precision_control=passed,hard_truthward=all(r['E_H']>=.9 for r in results),visibility_only_margin=all(r['E_H']>r['C_H']-.1 for r in results),peak_vram_bytes=torch.cuda.max_memory_allocated(),elapsed_s=time.monotonic()-T,cpu_s=cpu(),status='HARD-TRUTHWARD' if passed and all(r['E_H']>=.9 for r in results) else 'S_REQUIRED' if passed else 'UNAVAILABLE_PRECISION')
dump('hard_results802.json',out);print(json.dumps({k:v for k,v in out.items() if k!='directions'}),flush=True)
