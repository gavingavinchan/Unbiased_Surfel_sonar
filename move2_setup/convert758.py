"""Bound loader -> independent free surfels. No evaluation imports."""
import sys,json,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
E=Path(__file__).resolve().parents[1];R=E.parents[1];PACK=R/'data/echo_peak_move2_handoff_v2';PIN='83d4092ae206bfc591013498b5c336f5b533cad9c892ed258289e0d5499fd7ad'
sys.dont_write_bytecode=True
assert hashlib.sha256((PACK/'loader.py').read_bytes()).hexdigest()=='f7e1ce77226b3aa931a001bfc2704e2a0b93ccd570f18e61f2f287b44c430224'
sys.path.insert(0,str(PACK));from loader import load_half_seed

def convert(r):
 x=[];q=[];weight=[];ids=[];ax=[];ends=[]
 for i,(g,w) in enumerate(zip(r['geometry'],r['weights'])):
  assert w==1.0
  a,b=np.asarray(g['A'],float),np.asarray(g['B'],float);L=np.linalg.norm(b-a);assert L>0
  u=(b-a)/L;v=np.cross(u,[1,0,0] if abs(u[0])<.7 else [0,1,0]);v/=np.linalg.norm(v);z=np.cross(u,v)
  n=int(np.ceil(L/.01))+1;t=np.linspace(0,1,n);ww=np.ones(n)*L/(n-1);ww[[0,-1]]*=.5
  for j,(tt,dl) in enumerate(zip(t,ww)):
   ax.append(a+tt*(b-a))
   for k in range(8):
    radial=np.cos(k*np.pi/4)*v+np.sin(k*np.pi/4)*z
    # u x circumferential = outward normal
    circum=np.cross(radial,u);B=np.stack([u,circum,radial],axis=1)
    x.append(a+tt*(b-a)+.01065*radial);q.append(Rotation.from_matrix(B).as_quat()[[3,0,1,2]]);weight.append(dl/8);ids.append([i,j,k])
  ends.extend([a,b])
 # Deterministic endpoint connected components at 5 mm, transitive.
 ends=np.array(ends);parent=list(range(len(ends)))
 def root(i):
  while parent[i]!=i:i=parent[i]
  return i
 for i in range(len(ends)):
  for j in range(i):
   if np.linalg.norm(ends[i]-ends[j])<=.005:parent[root(i)]=root(j)
 groups={}
 for i,p in enumerate(ends):groups.setdefault(root(i),[]).append(p)
 return dict(xyz=np.array(x),rotation=np.array(q),scale=np.tile([.005,.0084],(len(x),1)),opacity=np.full((len(x),1),.5),weights=np.array(weight),ids=np.array(ids),axis_samples=np.array(ax),points=np.array([np.mean(g,axis=0) for g in groups.values()]))

def main():
 report={}
 for half in 'AB':
  # Every exception escapes and aborts: no fallback or partial ingestion.
  r=load_half_seed(PACK,'nov25',half,'v2',expected_manifest_sha256=PIN);g=convert(r)
  np.savez_compressed(E/f'outputs/start_{half}.npz',**g,frame_index=r['frame_index'],timestamps_ms=r['timestamps_ms'])
  report[half]=dict(frames=len(r['frame_index']),segments=len(r['geometry']),surfels=len(g['xyz']),point_nuisances=len(g['points']),length_m=float(g['weights'].sum()),seed_sha256=r['seed_sha256'])
 # Temporary copies only; catch all exceptions to assert that caller aborted.
 tests=[]
 for case in ['missing','malformed']:
  tmp=E/'outputs'/('negative_'+case);shutil.copytree(PACK,tmp,dirs_exist_ok=True)
  
  for d in [tmp]+list(tmp.rglob('*')):
   if d.is_dir():d.chmod(0o755)
   else:d.chmod(0o644)
  p=tmp/'seeds/nov25_A_v2.json'
  if case=='missing':p.unlink()
  else:
   s=json.loads(p.read_text());s['segments'][0]['inert']=42;p.write_text(json.dumps(s))
  try:load_half_seed(tmp,'nov25','A','v2',expected_manifest_sha256=PIN)
  except Exception as e:tests.append(dict(case=case,aborted=True,exception=type(e).__name__,message=str(e)[:500]))
  else:raise AssertionError('ingestion did not abort')
  shutil.rmtree(tmp)
 (E/'outputs/conversion.json').write_text(json.dumps(dict(halves=report,negatives=tests),indent=2));print(json.dumps(report))
if __name__=='__main__':main()
