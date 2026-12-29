from fit785 import *
from multiprocessing import Pool
import sys

def worker(tag):
 z=[np.load(E/f'outputs/pilot/{tag}_{j}.npz') for j in (0,1)];frames=[]
 for zz in z:
  e=zz['emissions'].astype(float);pts=zz['points'].astype(float);y=operator(e,np.ones(2),.75,2.3)+pts.sum(0)*.01
  frames.append((e,pts,y,np.ones((200,256),bool)))
 t=time.process_time();ans=fit(frames,np.ones(2),120/256,3/200)
 return dict(half=tag,cpu_s=time.process_time()-t,frames=2,**ans)
if __name__=='__main__':
 with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p:r=p.map(worker,[f'{d}_{h}' for d in ('dec8','nov18','nov25') for h in 'AB'])
 dump(E/'outputs/fit_benchmark_all.json',r)
