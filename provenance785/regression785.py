"""No targets: small CPU/GPU deposition agreement and saturated full-scene regression."""
from common import *
import sys
s=json.loads((OLD/'configs/seal776.json').read_text());cfg=R/s['configs']['twin']['dec8'];os.environ.update(json.loads(cfg.read_text())['env']);sys.path.insert(0,str(E/'fork'))
import torch
from move2_fit import core771 as K
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
GR=K.GR
# Two overlapping Gaussian footprints in the same ray/depth layer; linear returns already visibility-weighted.
mu=torch.tensor([[12.,20.],[12.3,20.2]]);sig=torch.eye(2).repeat(2,1,1);ranges=torch.tensor([1.,1.01]);ix=torch.tensor([0,1]);rays=torch.tensor([0,0]);ret=torch.tensor([.3,.08]);share=torch.ones(2)
args=(mu,sig,ranges,ix,rays,ret,share)
cpu=GR._rasterize_sonar_event_volume_matched_fallback(*args,32,40,1)[0]
gpu=GR._rasterize_sonar_event_volume_matched_fallback(*[x.cuda() for x in args],32,40,1)[0].cpu();err=float((cpu-gpu).abs().max());assert err<=1e-6
H=K.Half(cfg,'A');gt=dict(np.load(TWIN/'outputs/diag/truth_dec8_A.npz'));M=K.Map(gt);M.m.move2_line_weights*=1e8;M.m.move2_channel='narrow';cam=H.camera(0)
with torch.no_grad():
 old=GR.render_sonar(cam,M.m,torch.zeros(3,device='cuda'),H.cfg,use_range_attenuation=False)
 M.m.emission_labels785=torch.tensor(gt['ids'][:,0],device='cuda',dtype=torch.long)
 new=GR.render_sonar(cam,M.m,torch.zeros(3,device='cuda'),H.cfg,use_range_attenuation=False)
 e=new['emissions785'];r=e.double().sum(0).clamp(0,1);r[:10]=0
 ab=float((r-new['render'][0]).abs().max());rl=float(torch.linalg.vector_norm(r-new['render'][0])/torch.linalg.vector_norm(new['render'][0]));assert ab<=1e-6 and rl<=1e-5;assert torch.equal(old['render'],new['render']);assert bool((e.sum(0)>1).any())
dump(E/'outputs/regression.json',dict(cpu_gpu_deposition_maxabs=err,saturated_pixels=int((e.sum(0)>1).sum()),saturated_parity_maxabs=ab,saturated_parity_rel_l2=rl,absent_key_bitwise=True,ray_depth_diagnostics=new['ray_depth_diagnostics'],peak_vram_bytes=torch.cuda.max_memory_allocated()))
