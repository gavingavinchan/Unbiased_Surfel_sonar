import sys,os,json
from pathlib import Path
E=Path(__file__).resolve().parents[1]; OLD=next(E.parent.glob('777-*')); sys.argv=[sys.argv[0],'none']
os.environ['CFG763']=str(OLD/'configs/fit777_nov18_MT.json')
exec((E/'scripts/run772.py').read_text().split("mode = sys.argv[1]")[0])
exec((E/'scripts/common777.py').read_text())
H=strided_half(CFG,'B'); M,i=load_start(H,'nov18','MT','B'); tr=K.Trainer(H,M,0,i['energy'])
ref=json.loads((OLD/'outputs/nov18/arms/arm_B_s0_MT.json').read_text()); keys=('u','batch','epoch','loss_batch_est','disp_median_mm','disp_p95_mm')
rows=[tr.step() for _ in range(2)]; exact=all(r[k]==ref['records'][j][k] for j,r in enumerate(rows) for k in keys)
H.C.pop('geometry_eps',None); Mn,_=load_start(H,'nov18','MT','B',motion=False); tn=K.Trainer(H,Mn,0,i['energy'])
assert not tn.geometry_eps and all(g['eps']==1e-15 for g in tn.opt.param_groups)
H.C['geometry_eps']={'B':dict(xyz=.001,rotation=.002,scaling=.003,opacity=.004)}
t=K.Trainer(H,M,0,i['energy']); applied={g['name']:g['eps'] for g in t.opt.param_groups}
assert applied==dict(xyz=.001,rotation=.002,scaling=.003,opacity=.004,points=1e-15)
assert exact
dump(E/'outputs/regress780.json',dict(exact_first_two_777=exact,nomotion_key_absent=True,overrides=applied,peak_vram=torch.cuda.max_memory_allocated()))
