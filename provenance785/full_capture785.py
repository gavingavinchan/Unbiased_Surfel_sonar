"""Stride selected by timing only; one shared geometry pass for both target worlds."""
from common import *
import sys
seal=json.loads((OLD/'configs/seal776.json').read_text());geo=json.loads((E/'outputs/geometry.json').read_text())['halves'];stride=json.loads((E/'outputs/forecast.json').read_text())['chosen_stride'];assert stride
C=json.loads((R/seal['configs']['twin']['dec8']).read_text());os.environ.update(C['env']);sys.path.insert(0,str(E/'fork'))
import torch
from move2_fit import core771 as K
from gaussian_renderer.move2_points771 import point_basis
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
t0=time.monotonic();records=[];parity=[]
for d in ('dec8','nov18','nov25'):
 for h in 'AB':
  tag=f'{d}_{h}';H=K.Half(R/seal['configs']['twin'][d],h);gt=dict(np.load(TWIN/f'outputs/diag/truth_{tag}.npz'));M=K.Map(gt)
  H.g['timestamps_ms']=gt['timestamps_ms'][::8];H.N=len(H.g['timestamps_ms']);camref=np.load(OLD/f'outputs/frames/twin_{tag}.npz')
  M.m.emission_labels785=torch.tensor(gt['ids'][:,0],device='cuda',dtype=torch.long)
  idx=sorted(set(geo[tag]['thinning'][str(stride)]+[0,1]));out=E/'outputs/contributions'/tag;out.mkdir(parents=True,exist_ok=True)
  for j in idx:
   guard();assert time.monotonic()-t0<450,'GPU cumulative safety timeout';t=time.monotonic();p=E/f'outputs/pilot/{tag}_{j}.npz'
   with torch.no_grad():
    if p.exists():z=dict(np.load(p));parts=z['emissions'];full=z['channels'];pts=z['points']
    else:
     parts=[];full=[]
     for ch in ('narrow','faint'):
      M.m.move2_channel=ch;o=K.GR.render_sonar(H.camera(j),M.m,torch.zeros(3,device='cuda'),H.cfg,use_range_attenuation=False);parts.append(o['emissions785'].cpu().numpy());full.append(o['render'][0].cpu().numpy())
     parts=np.stack(parts);full=np.stack(full);pts=K.blur3(point_basis(M.P,H.camera(j),H.cfg)).cpu().numpy()
    recovered=np.clip(parts.sum(1,dtype=np.float64),0,1);recovered[:,:10]=0
    absval=float(np.abs(recovered-full).max());rel=float(np.linalg.norm(recovered-full)/max(1e-30,np.linalg.norm(full)))
    assert absval<=1e-6 and rel<=1e-5,(tag,j,absval,rel)
    absent=None
    if j==0:
     del M.m.emission_labels785;orig=[]
     for ch in ('narrow','faint'):
      M.m.move2_channel=ch;orig.append(K.GR.render_sonar(H.camera(j),M.m,torch.zeros(3,device='cuda'),H.cfg,use_range_attenuation=False)['render'][0].cpu().numpy())
     absent=bool(np.array_equal(np.stack(orig),full));assert absent,'absent-key regression';M.m.emission_labels785=torch.tensor(gt['ids'][:,0],device='cuda',dtype=torch.long)
    parity.append(dict(half=tag,frame=j,maxabs=absval,rel_l2=rel,absent_key_bitwise=absent))
    # Atomic contributions independent of world coefficients; points are already blurred.
    q=out/f'{j}.tmp.npz';np.savez_compressed(q,emissions=parts,channels=full,points=pts);q.replace(out/f'{j}.npz')
   records.append(dict(half=tag,frame=j,wall_s=time.monotonic()-t));
  print(tag,len(idx),'frames',time.monotonic()-t0,flush=True)
  del M,H;torch.cuda.empty_cache()
dump(E/'outputs/capture.json',dict(records=records,parity=parity,wall_s=time.monotonic()-t0,peak_vram_bytes=torch.cuda.max_memory_allocated(),target_arrays_read=False))
