from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
from scipy.spatial.transform import Rotation
E=Path(__file__).resolve().parents[1]
for h in 'AB':
 g=dict(np.load(E/f'outputs/start_{h}.npz'));B=Rotation.from_quat(g['rotation'][:,[1,2,3,0]]).as_matrix();z=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
 hw=np.sqrt(2*np.pi)*g['scale']/2;v=g['xyz'][:,None]+np.einsum('ka,na,nia->nki',z,hw,B[:,:,:2]);np.save(E/f'outputs/start_quads_{h}.npy',v)
 with open(E/f'outputs/start_unmasked_{h}.obj','w') as f:
  f.write('# UNFITTED converted independent patches; no active mask or surface claim\n')
  for x in v.reshape(-1,3):f.write('v %.9f %.9f %.9f\n'%tuple(x))
  for i in range(len(v)):
   k=4*i+1;f.write(f'f {k} {k+1} {k+2}\nf {k} {k+2} {k+3}\n')
