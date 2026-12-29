import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,time,hashlib,resource
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];R=E.parents[1];X=R/'experiments';OLD=next(X.glob('776-*'));TWIN=next(X.glob('763-*'))
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=1,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x)));q.replace(p)
def guard():
 m=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
 assert m>=4*2**30,'host memory pressure'
 assert not (R/'.paused').exists() and not (R/'queue/.paused').exists(),'manual pause'
 assert time.process_time()<4500,'process CPU cap'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
