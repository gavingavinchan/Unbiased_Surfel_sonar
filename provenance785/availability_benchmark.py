"""Prediction-only attachment arc mask timing; exact 776 bands and aperture."""
from common import *
import importlib.util,sys
sp=importlib.util.spec_from_file_location('census776',OLD/'scripts/census776.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
G=C.geometry();EL=np.arange(-25.5,10.5+1e-9,1.)
def work(tag):
 t=time.process_time();z=np.load(OLD/f'outputs/frames/twin_{tag}.npz');rec=[]
 for j in (0,1):
  guard();c=z['c2w'][j];rg=z['rng'];rows=np.flatnonzero(np.abs(rg-np.linalg.norm(c[:3,3]))<=.67)
  X=C.arcs(c,z['az'],rg,rows,EL);mask=np.zeros((200,256),bool)
  hit=np.zeros(X.shape[:2],bool)
  for _,p in G['balls']:hit|=(np.linalg.norm(X-p,axis=-1)<=C.RB).any(-1)
  for _,_,a,b in G['cords']:hit|=(C.segdist(X,a,b)<=C.RC).any(-1)
  mask[rows]=hit
  np.savez_compressed(E/f'outputs/pilot/{tag}_{j}_attachment.npz',excluded=mask)
  rec.append(dict(frame=j,excluded_pixels=int(mask.sum())))
 return dict(half=tag,cpu_s=time.process_time()-t,frames=2,records=rec)
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p:r=list(p.map(work,[f'{d}_{h}' for d in ('dec8','nov18','nov25') for h in 'AB']))
 dump(E/'outputs/attachment_benchmark.json',r)
