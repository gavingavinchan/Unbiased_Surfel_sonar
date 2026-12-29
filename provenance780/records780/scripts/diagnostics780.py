import json,numpy as np
from pathlib import Path
E=Path(__file__).resolve().parents[1]; out={}
for p in E.glob('outputs/*/*/arms/arm_*.json'):
 a=json.loads(p.read_text()); tag=str(p.relative_to(E)); f=dict(np.load(p.with_name('final_'+p.name[4:]).with_suffix('.npz'))); st=dict(np.load(a['start']))
 q=lambda a:dict(zip(['min','p10','p50','p90','p99','max'],np.quantile(np.asarray(a).ravel(),[0,.1,.5,.9,.99,1]).tolist()))
 path=[dict(after_update=0,loss=a['loss_start'])]+[dict(after_update=r['after_update'],loss=r['loss']) for r in a['refits']]
 full=a['refits'];r=dict(scale_ratio=q(f['scale']/st['scale']),opacity_delta=q(f['opacity']-st['opacity']),loss_profiles=path,final_loss=a['loss_final'],last_two_complete_pass_loss_change=full[-1]['loss']-full[-2]['loss'] if len(full)>1 else None,last_two_complete_pass_slope_note='unavailable if fewer than two completed pass profiles',nonfinite_grad_zeroed=a['clamp_hits'].get('nonfinite_grad',0))
 raw=dict(np.load(p.parent/f"update1_{a['half']}_{a['arm']}.npz"));r['update1_pooled_coordinates']={n:q(v) for n,v in raw.items()};out[tag]=r
(E/'outputs/diagnostics780.json').write_text(json.dumps(out,indent=1))
