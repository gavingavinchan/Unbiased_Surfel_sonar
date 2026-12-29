"""Seal prediction-only widths and attachment/window masks before any target member read."""
from science785 import *
from multiprocessing import Pool

def work(half):
 z=np.load(OLD/f'outputs/frames/twin_{half}.npz');out=E/'outputs/windows'/half;out.mkdir(parents=True,exist_ok=True);rec=[]
 for j in geo[half]['thinning'][str(stride)]:
  guard();bad,wins=geometry(z['c2w'][j],z['az'],z['rng']);p=np.load(E/f'outputs/contributions/{half}/{j}.npz');e=p['emissions'].astype(float);sat=binary_dilation((e.sum(1)>=1).any(0),structure=np.ones((3,3),bool));np.savez_compressed(out/f'{j}.npz',attachment=bad,windows=wins,saturated=sat)
  # World-specific fixed coefficients, still no observed target array.
  r=dict(frame=j)
  for world in ('twin','real'):
   a=np.load(OLD/f'outputs/frames/{world}_{half}.npz')['coef'][:2];wl=[]
   for k in range(4):
    pp=uniform_filter(np.einsum('c,chw->hw',a,e[:,k]),size=3,mode='mirror');mask=wins[k]&~sat
    if world=='real':mask&=~bad
    wl.append(widths([pp],[mask]))
   r[world]=wl
  rec.append(r)
 widths_world={w:float(np.median([np.median([r[w][k] for r in rec if r[w][k] is not None]) for k in range(4) if any(r[w][k] is not None for r in rec)])) for w in ('twin','real')}
 return dict(half=half,w_leg_px=widths_world,records=rec)
if __name__=='__main__':
 with Pool(int(sys.argv[1])) as p:r=list(p.map(work,list(geo)))
 dump(E/'outputs/prediction_width_seal.json',dict(targets_read=False,halves={r['half']:r for r in r},source_hash=sha(E/'scripts/prepare_windows.py')))
