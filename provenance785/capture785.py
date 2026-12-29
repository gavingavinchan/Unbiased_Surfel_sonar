"""Target-free first-two-frame timing pilot. Saves pre-clamp emissions and endpoint basis.
Full-scene blockers retained. Single GPU process for all six halves.
"""
from common import *
import sys
seal=json.loads((OLD/'configs/seal776.json').read_text());geo=json.loads((E/'outputs/geometry.json').read_text())
# identical runtime env across dives, asserted below.
configs=[json.loads((R/seal['configs']['twin'][d]).read_text()) for d in ('dec8','nov18','nov25')]
assert all(c['env']==configs[0]['env'] for c in configs);os.environ.update(configs[0]['env'])
sys.path.insert(0,str(E/'fork'))
import torch
from move2_fit import core771 as K
from gaussian_renderer.move2_points771 import point_basis
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
t0=time.monotonic();cpu0=time.process_time();records=[]
for d in ('dec8','nov18','nov25'):
 for h in 'AB':
  guard();H=K.Half(R/seal['configs']['twin'][d],h);gt=dict(np.load(TWIN/f'outputs/diag/truth_{d}_{h}.npz'));M=K.Map(gt)
  H.g['timestamps_ms']=gt['timestamps_ms'][::8];H.N=len(H.g['timestamps_ms'])
  assert np.array_equal(H.g['timestamps_ms'],np.load(OLD/f'outputs/frames/twin_{d}_{h}.npz')['timestamps_ms'])
  M.m.emission_labels785=torch.tensor(gt['ids'][:,0],device='cuda',dtype=torch.long)
  for j in (0,1):
   guard();torch.cuda.synchronize();t=time.monotonic();ct=time.process_time();cam=H.camera(j);parts=[];full=[]
   with torch.no_grad():
    for channel in ('narrow','faint'):
     M.m.move2_channel=channel
     o=K.GR.render_sonar(cam,M.m,torch.zeros(3,device='cuda'),H.cfg,use_range_attenuation=False)
     parts.append(o['emissions785'].cpu().numpy());full.append(o['render'][0].cpu().numpy())
    pts=K.blur3(point_basis(M.P,cam,H.cfg)).cpu().numpy()
   torch.cuda.synchronize();dt=time.monotonic()-t;cpu=time.process_time()-ct
   p=E/f'outputs/pilot/{d}_{h}_{j}.npz';p.parent.mkdir(exist_ok=True,parents=True)
   np.savez_compressed(p,emissions=np.stack(parts),channels=np.stack(full),points=pts,timestamp_ms=H.g['timestamps_ms'][j])
   records.append(dict(half=f'{d}_{h}',frame=j,wall_s=dt,cpu_s=cpu,path=str(p.relative_to(E))))
   print(records[-1],flush=True)
  del M,H
  torch.cuda.empty_cache()
dump(E/'outputs/pilot.json',dict(records=records,wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cpu0,peak_vram_bytes=torch.cuda.max_memory_allocated(),targets_read=False))
