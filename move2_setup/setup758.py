import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',SONAR_RENDER_MODE='2dgs',SONAR_RETURN_MODEL='area_r4',SONAR_OCCLUSION_MODE='ray_binned',SONAR_VISIBILITY_RULE='ray_depth_layers',SONAR_VISIBILITY_PRECISION='shared64_409',SONAR_ELEV_MODEL='overlap_sum',SONAR_RASTER_FOOTPRINT_NORM='mass',SONAR_DEPOSITION_CONTRACT='intrinsic_screen_mass_c1_456_v1',SONAR_INTENSITY_GAIN='1',SONAR_ELEV_BINS='8',SONAR_USE_CUDA_RASTERIZER='0')
import sys,json,hashlib,shutil,time
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1];sys.dont_write_bytecode=True
import numpy as np,torch
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
sys.path.insert(0,str(E/'fork'))
from scene.gaussian_model import GaussianModel
import gaussian_renderer as GR
from utils.sonar_utils import build_debug_sonar_config
torch.set_num_threads(1);torch.set_num_interop_threads(1)
P=json.loads((E/'configs/setup.json').read_text());DEV=os.environ.get('TEST_DEVICE','cpu')
def dump(p,x):
 p=E/p;p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard():
 m=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
 assert m>=4*2**30 and not (R/'.paused').exists() and not (R/'queue/.paused').exists()
def model(x,q,s,op,w):
 m=GaussianModel(0)
 for k,v in dict(_xyz=x,_rotation=q,_scaling=s,_opacity=op).items():setattr(m,k,v)
 m.move2_line_weights=w
 return m
def fixture(t,kind):
 f=P['fixture'];x=torch.tensor(f['xyz'],dtype=torch.float32,device=DEV);B=np.array([[0,0,-1],[1,0,0],[0,-1,0]],float);q=torch.tensor(Rotation.from_matrix(B).as_quat()[[3,0,1,2]][None],dtype=torch.float32,device=DEV);s=torch.tensor(np.log([f['scale']]),dtype=torch.float32,device=DEV);op=torch.zeros((1,1),device=DEV)
 if kind=='centre':x=x+torch.stack([t*.01,t*0,t*0])[None]
 if kind=='rotation_tilts_u':
  a=t*np.pi/18/2; r=torch.stack([torch.cos(a),a*0,a*0,torch.sin(a)])
  # Hamilton product: rotate about world z, tilting longitudinal tangent toward range.
  aw,ax,ay,az=r;bw,bx,by,bz=q[0];q=torch.stack([aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw])[None]
 if kind=='scale':s=s+torch.stack([t*np.log(1.2),t*0])[None]
 if kind=='opacity':op=op+t
 w=torch.tensor([f['weight']],device=DEV)
 return model(x,q,s,op,w)
BASIS=np.eye(4);BASIS[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
cam=SimpleNamespace(image_height=200,image_width=256,world_view_transform=torch.tensor(np.linalg.inv(BASIS).T,dtype=torch.float32,device=DEV))
cfg=build_debug_sonar_config({'SONAR_RANGE_ORIGIN':'0','SONAR_RANGE_SPAN':'3','SONAR_PIXEL_CENTER_OFFSET':'.5','SONAR_POSE_MODE':'poses_are_sonar'},device=DEV)
def render(m):
 guard();return GR.render_sonar(cam,m,torch.zeros(3,device=DEV),cfg,use_range_attenuation=False)['render'][0]
def derivative():
 # Fixed weighted pixel functional exercises position and shape, not only conserved mass.
 rr=torch.arange(200,device=DEV)[:,None];cc=torch.arange(256,device=DEV)[None,:];W=torch.sin(rr*.27)+torch.cos(cc*.19)
 base=render(fixture(torch.tensor(0.,device=DEV),'centre')).detach();energy=float(base.square().double().sum());assert energy>0
 def fun(t,k):return (render(fixture(t,k)).double()*W).sum()/base.double().sum()
 rows=[]
 for k in ['centre','rotation_tilts_u','scale','opacity']:
  t=torch.tensor(0.,device=DEV,requires_grad=True);val=fun(t,k);ad=float(torch.autograd.grad(val,t)[0]);fd=[]
  for h in P['derivative']['h']:
   with torch.no_grad():fd.append(float((fun(torch.tensor(h,device=DEV),k)-fun(torch.tensor(-h,device=DEV),k))/(2*h)))
  close=lambda a,b:abs(a-b)<=max(1e-6,.05*max(abs(a),abs(b)))
  rows.append(dict(kind=k,ad=ad,fd=fd,settled=close(fd[-1],fd[-2]),agreement=close(ad,fd[-1]),passed=close(fd[-1],fd[-2]) and close(ad,fd[-1])))
 out=dict(device=DEV,rows=rows,passed=all(r['passed'] for r in rows),energy=energy,torch=torch.__version__,peak_vram_bytes=torch.cuda.max_memory_allocated() if DEV=='cuda' else 0)
 dump(Path('outputs')/f'derivative_{DEV}.json',out);np.save(E/f'outputs/fixture_{DEV}.npy',base.cpu().numpy());print(json.dumps(out,indent=2))
if __name__=='__main__':derivative()
