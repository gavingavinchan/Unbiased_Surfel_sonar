"""Timing-only complete forecast; no target members loaded.
Conservative projection uses per-half fit timing and 25% timing headroom.
Each true location: 4 training-frame equivalents for 5 folds + 3 residual plants
+ 1 full-half baseline. Each retained control: 4 training-frame equivalents.
Held-out scoring, width residuals/recovery, Gram/VIF and bootstrap add 20% fit allowance.
"""
from common import *
g=json.loads((E/'outputs/geometry.json').read_text())['halves'];p=json.loads((E/'outputs/pilot.json').read_text());f={r['half']:r for r in json.loads((E/'outputs/fit_benchmark_all.json').read_text())};a={r['half']:r for r in json.loads((E/'outputs/attachment_benchmark.json').read_text())}
out=[]
for stride in (1,2,4):
 gpu=0;cpu=0;terms={}
 for tag,v in g.items():
  idx=v['thinning'][str(stride)];n=len(idx);ctrl=sum(len(v['spans'][j]['selected']) for j in idx)
  render=max(r['wall_s'] for r in p['records'] if r['half']==tag)*n
  fit_rate=f[tag]['cpu_s']/2
  # 2 worlds true tests; real controls only; all-half baseline included conservatively as full fit.
  fit_work=fit_rate*(2*8*n+4*ctrl)
  mask_work=a[tag]['cpu_s']/2*n
  terms[tag]=dict(frames=n,control_frame_locations=ctrl,render_gpu_s=render,fit_cpu_s=fit_work,attachment_cpu_s=mask_work)
  gpu+=render;cpu+=render+mask_work+fit_work*1.2
 out.append(dict(stride=stride,gpu_s=1.25*gpu+15,cpu_s=1.25*cpu+100,terms=terms))
chosen=next((r['stride'] for r in out if r['gpu_s']<=500 and r['cpu_s']<=4800),None)
dump(E/'outputs/forecast.json',dict(ladder=out,chosen_stride=chosen,timing_headroom=1.25,extra_cpu_s=100,extra_gpu_s=15,decision='PAUSED_COST' if chosen is None else 'FIT'))
print([(r['stride'],r['gpu_s'],r['cpu_s']) for r in out],chosen)
