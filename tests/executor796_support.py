import math
from executor794 import RADII

def readout(rows,l0,tau,valid):
 out=dict(loss_label='UNAVAILABLE',derivative_label='UNAVAILABLE',pairs=[],tau=tau)
 if not valid or len(rows)!=4 or {r['h'] for r in rows}!=set(RADII) or any(r['frames_count']!=61 for r in rows):return out
 for r in rows:
  r['delta']=r['loss']-l0;r['remainder']=r['delta']-r['dot']
  if not all(math.isfinite(r[k]) for k in ['loss','dot','relative_error','actual_norm']) or r['actual_norm']<=0 or r['hits'] or r['relative_error']>.01:return out
 for h in [.001,.01]:
  p=next(r for r in rows if r['h']==h);m=next(r for r in rows if r['h']==-h)
  D=(p['loss']-m['loss'])/(2*h);A=(p['dot']-m['dot'])/(2*h);B=max(1e-6,.02*abs(A),10*tau/h)
  flips=any(any(not k.startswith('visibility/') for k in f) for r in [p,m] for f in r['flips'])
  out['pairs'].append(dict(h=h,D=D,A=A,B=B,eligible=not flips and all(abs(r['dot'])>10*tau for r in [p,m]),agreement=abs(D-A)<=B,remaining_nonvisibility_flips=flips))
 p=next(r for r in rows if r['h']==.001)
 if p['delta'] < -tau and p['dot'] < -10*tau:out['loss_label']='visibility-only freezing is sufficient for loss descent at this state/ray'
 elif all(r['delta']>tau for r in rows if r['h']>0):out['loss_label']='OTHER-CATEGORIES'
 else:out['loss_label']='MIXED'
 if any(p['eligible'] and p['agreement'] for p in out['pairs']) and out['loss_label'].startswith('visibility-only'):out['derivative_label']='VIS-EXPLAINS'
 out['slopes']={str(s):math.log(abs(next(r['remainder'] for r in rows if r['h']==s*.01)/next(r['remainder'] for r in rows if r['h']==s*.001)))/math.log(10) for s in [-1,1] if all(next(r['remainder'] for r in rows if r['h']==s*h)!=0 for h in [.001,.01])}
 return out
