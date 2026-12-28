import json,sys,re,subprocess,hashlib,time
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(E/'scripts')); import eval771 as EV
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
old=next(E.parent.glob('777-*')); x775=next(E.parent.glob('775-*')); caps={}; gates={}; allrows={}
for rule in ('S','SO'):
 gp=E/f'outputs/{rule}/gate780.json'
 if not gp.exists(): continue
 gates[rule]=json.loads(gp.read_text()); rows=json.loads((E/f'outputs/{rule}/post777.json').read_text())['arms']; allrows[rule]=rows
 for key,r in rows.items():
  if r['kind'] not in ('MT','XS'): continue
  d,h,k=key.split('_'); p=E/f'outputs/{rule}/{d}/arms'; sp=x775/f'outputs/{d}/mt_start_{h}.npz' if k=='MT' else next(E.parent.glob('763-*'))/f'outputs/{d}/start763_{h}.npz'
  name=f'780_{rule}_{key}_fourview.png'
  EV.fourview(None,{'start':sp,f'{rule} final: {r["strict_final"]}/12':p/f'final_{h}_s0_{k}.npz'},E/'figs'/name,title=f'SIM ONLY: {d} {h}, {rule}, {k}: {r["strict_start"]} to {r["strict_final"]} strict pipes')
  caps[name]=f'Four views of the simulated PVC cube, in metres. Grey lines mark true pipe axes; coloured dots show the starting and final surface patch centres, as the legend states. A correct fit would follow all twelve grey edges. This fit retains {r["strict_final"]} strict pipes; the separate loss test determines whether it holds the true start.'
# loss excess chart
p777=json.loads((old/'outputs/post777.json').read_text())['arms']; p775=json.loads((x775/'outputs/post775.json').read_text())['arms']
fig,ax=plt.subplots(figsize=(8,5),dpi=140); x=np.arange(2); w=.19
series=[('775',p775),('777',p777)]+list(allrows.items())
for i,(label,rr) in enumerate(series):
 vals=[rr[f'{d}_B_MT']['loss_final']-rr[f'{d}_B_MT'].get('truth_loss_same_frames',rr[f'{d}_B_MT']['loss_start']) for d in ('nov18','nov25')]
 ax.bar(x+(i-(len(series)-1)/2)*w,vals,w,label=label)
ax.axhline(.0001,color='red',ls='--',label='allowed rise: 0.0001'); ax.set_xticks(x,['Nov18 B','Nov25 B']); ax.set_ylabel('Final TRAIN loss minus truth-start loss'); ax.set_title('Simulation only: loss must stay below the red allowance'); ax.legend(); fig.tight_layout(); fig.savefig(E/'figs/780_loss_excess.png'); plt.close(fig)
caps['780_loss_excess.png']='Loss change after fitting simulated sonar images of the true cube. The bars compare the old fit, calmer position steps, and the new size or size-plus-opacity steps; the red line is the allowed loss rise. A successful fit stays below that line while retaining every pipe. The four-view pictures show the accompanying geometry.'
(E/'figs/captions.json').write_text(json.dumps(caps,indent=2))
selected=(E/'outputs/selected_rule.txt').read_text().strip() if (E/'outputs/selected_rule.txt').exists() else None
statuses=[g['status'] for g in gates.values()]
branch='pending' if len(gates)<2 and not selected else 'OPT-FAIL-2' if not selected and statuses==['O1-FAIL','O1-FAIL'] else 'UNAVAILABLE' if 'UNAVAILABLE' in statuses else 'UNREALIZED' if not selected else 'selected; required cells pending'
(E/'outputs/decision780.json').write_text(json.dumps(dict(branch=branch,selected_rule=selected,gates=gates),indent=2))
print(branch,selected)
