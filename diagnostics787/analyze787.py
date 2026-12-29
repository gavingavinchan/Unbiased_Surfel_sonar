import json,hashlib,math
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];O=E/'outputs'
def dump(n,v):(O/n).write_text(json.dumps(v,indent=2))
rows=json.loads((O/'probes.json').read_text());grid=json.loads((E/'configs/grid.json').read_text());assert len(rows)==len(grid)==25
base=json.loads((O/'baseline.json').read_text());tau=base['tau'];rounding=json.loads((O/'rounding.json').read_text());pairs=rounding['pairs']
def resolved(q):return q['relative_error']<=.01 and any(not v['unchanged'] for v in q['audit'].values())
def eligible(q):return resolved(q) and abs(q['dot'])>10*tau and not any(v['hits'] for v in q['audit'].values()) and q['changed_frames'] is not None and not any(q['changed_frames'].values())
def get(r,h):return next(q for q in rows if q['ray']==r and q['h']==h)
readout={};labels=[]
for r in ['full','b1','grad']:
 rr=[q for q in rows if q['ray']==r];ds=[]
 for h in pairs[r]:
  p,m=get(r,h),get(r,-h);D=(p['loss']-m['loss'])/(2*h);A=(p['dot']-m['dot'])/(2*h);B=max(1e-6,.02*abs(A),10*tau/h)
  ds.append(dict(h=h,D=D,A=A,B=B,eligible=eligible(p) and eligible(m),error=abs(D-A),plus=p['delta'],minus=m['delta']))
 local=[]
 if get(r,1)['delta']>tau and any(q['h']>0 and q['h']<1 and q['delta']<-tau and resolved(q) for q in rr):local.append('SMALLER-RAY-DESCENT')
 if r=='grad' and any(get(r,h)['delta']<-tau and resolved(get(r,h)) for h in [1e-4,1e-3]):local.append('RAW-GRADIENT-DESCENT')
 if all(q['eligible'] and q['error']>q['B'] for q in ds):local.append('CONDITIONAL-DERIVATIVE-MISMATCH')
 if all(resolved(get(r,s*h)) and get(r,s*h)['delta']>tau and get(r,s*h)['changed_frames'] is not None and any(get(r,s*h)['changed_frames'].values()) for h in pairs[r] for s in [1,-1]):local.append('BRANCH-LIMITED')
 slopes={}
 for sign in [1,-1]:
  v=[q for q in rr if sign*q['h']>0 and resolved(q) and abs(q['delta'])>tau]
  if len(v)>=2:
   slope=float(np.polyfit(np.log([abs(q['h']) for q in v]),np.log([abs(q['delta']) for q in v]),1)[0]); slopes[str(sign)]=dict(slope=slope,label='jump-like' if slope<.5 else 'kink-like' if slope<=1.5 else 'smooth',radii=[q['h'] for q in v])
  else:slopes[str(sign)]=dict(slope=None,label='UNAVAILABLE')
 readout[r]=dict(labels=local or ['UNAVAILABLE/NO-LOCAL-RANKING'],derivatives=ds,slopes=slopes,largest_positive_under_O1=max([q['h'] for q in rr if q['h']>0 and q['delta']<=1e-4],default=None))
match=[]
for q in [q for q in rows if q['ray']=='grad' and q['h']>0 and resolved(q) and q['dot']!=0]:
 for r in ['full','b1']:
  candidates=[a for a in rows if a['ray']==r and a['h']>0 and resolved(a) and a['dot']!=0]
  a=min(candidates,key=lambda a:abs(math.log(abs(q['dot']/a['dot']))));match.append(dict(grad_h=q['h'],adam_ray=r,adam_h=a['h'],mismatch_factor=max(abs(q['dot']/a['dot']),abs(a['dot']/q['dot'])),grad_delta=q['delta'],adam_delta=a['delta']))
dump('readout.json',dict(rays=readout,matched_predicted_decrease=match,tau=tau,labels_qualified_by_branches=True))
# Independent saved-state arithmetic: no renderer or GPU.
S=np.load(O/'theta0.npz');dirs=np.load(O/'directions.npz');actual=np.load(O/'displacements.npz');states=np.load(O/'probe_states.npz');G=np.load(O/'gradient.npz');checks=[]
for i,q in enumerate(rows):
 dot=0
 for n in G.files:
  a=actual[f'{i}_{n}'];v=states[f'{i}_{n}'];assert np.array_equal(v-S[n],a);dot+=float((G[n]*a).sum())
 assert abs(dot-q['dot'])<1e-15
 assert np.isfinite(q['loss']);assert abs(q['delta']-(q['loss']-base['loss']))<1e-15
 checks.append(dict(index=i,finite=True,state_displacement_identity=True,dot_identity=True))
dump('checks.json',checks)
# Full radii and matched-dot pictures: inherited endpoint open markers.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11})
colors={'full':'#2374ab','b1':'#e18124','grad':'#2a9d65'};names={'full':'Full Adam','b1':'Batch Adam','grad':'Plain −gradient'}
fig,axs=plt.subplots(2,1,figsize=(7,9),layout='constrained')
for r in colors:
 for sign in [1,-1]:
  rr=sorted([q for q in rows if q['ray']==r and q['h']*sign>0],key=lambda q:abs(q['h']))
  for ax,x in zip(axs,[lambda q:abs(q['h']),lambda q:abs(q['dot'])]):
   ax.plot([x(q) for q in rr],[q['delta']/1e-4 for q in rr],color=colors[r],ls='-' if sign==1 else '--',marker='o',ms=4,label=names[r]+(' +h' if sign==1 else ' −h'))
   for q in rr:
    if q.get('reuse'):ax.scatter(x(q),q['delta']/1e-4,s=65,facecolors='white',edgecolors=colors[r],zorder=5)
    if not resolved(q):ax.scatter(x(q),q['delta']/1e-4,s=55,marker='x',c='black',zorder=6)
for ax in axs:
 ax.set_xscale('log');ax.set_yscale('symlog',linthresh=.01);ax.set_ylim(-.08,1600);ax.axhline(0,color='black',lw=.7);ax.axhline(1,color='red',ls=':',lw=1);ax.grid(alpha=.2);ax.set_ylabel('Loss change / 0.0001 allowance')
axs[0].plot([],[],marker='x',c='black',ls='',label='Rounding-limited');axs[0].set_xlabel('h: fraction of saved direction');axs[1].set_xlabel('|gradient · actual displacement|');axs[0].legend(fontsize=8,ncol=2)
fig.suptitle('Small Adam steps descend; plain-gradient ray rises',fontsize=14);fig.savefig(E/'figs/787_loss_rays.png',dpi=145,bbox_inches='tight',pad_inches=.15);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained');gr=[q for q in rows if q['ray'].startswith('group_')];ax.bar([q['ray'][6:] for q in gr],[q['delta']/1e-4 for q in gr],color='#677ca6');ax.axhline(1,color='red',ls=':');ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Loss change / 0.0001 allowance');ax.set_title('Each group moved alone by its full Adam step');fig.savefig(E/'figs/787_group_loss.png',dpi=145,bbox_inches='tight',pad_inches=.15)
print(json.dumps(readout,indent=2));print('MATCH',json.dumps(match,indent=2))
