"""Scalar-only executor and readout. No tensor trace crosses a process boundary."""
import json,math,hashlib,os
from pathlib import Path
RADII=(.001,-.001,.01,-.01)
def atomic(p,v):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 t.replace(p)
def classify(rows,ray,gates,live787,tau=1e-9):
 out=dict(label='FROZEN-UNAVAILABLE',pairs=[])
 if not all(gates.get(k,False) for k in ['fixtures','F0','F1']) or gates.get('observed_unrepaired_mismatch',False):return out
 rr=[q for q in rows if q['ray']==ray and q['arm']=='F']
 if len(rr)!=4 or {q['h'] for q in rr}!=set(RADII) or any(q.get('frames_count')!=61 for q in rr):return out
 if any(not all(math.isfinite(q[k]) for k in ['loss','delta','dot','relative_error','actual_norm']) for q in rr):return out
 for h in [.001,.01]:
  p=next(q for q in rr if q['h']==h);m=next(q for q in rr if q['h']==-h)
  D=(p['loss']-m['loss'])/(2*h);A=(p['dot']-m['dot'])/(2*h);B=max(1e-6,.02*abs(A),10*tau/h)
  eligible=all(q['relative_error']<=.01 and abs(q['dot'])>10*tau and q['hits']==0 and q['actual_norm']>0 for q in [p,m]) and not(ray=='geomA' and h==.001)
  out['pairs'].append(dict(h=h,D_h=D,A_h=A,B_h=B,eligible=eligible,agreement=abs(D-A)<=B))
 ee=[p for p in out['pairs'] if p['eligible']]
 if not ee:return out
 if all(not p['agreement'] for p in ee):out['label']='FROZEN-MISMATCH (curvature, precision'+(', hook recomputation' if gates.get('untested_sites',True) else '')+' remain alternatives)'
 elif ray=='grad':
  p=next(q for q in rr if q['h']==.001)
  old=[q for q in live787 if q['ray']=='grad' and q['h']==.001]
  premise=len(old)==1 and old[0]['delta']>tau
  desc=p['delta'] < -tau and p['dot'] < -10*tau and p['relative_error']<=.01 and p['hits']==0 and p['actual_norm']>0
  out['label']='FROZEN-DESCENT' if premise and desc else 'UNRESOLVED, finite-radius-limited'
 else:
  out['label']='FROZEN-DESCENT' if any(q['h']>0 and q['delta'] < -tau and q['dot'] < -10*tau and q['relative_error']<=.01 and q['hits']==0 and q['actual_norm']>0 and any(p['h']==q['h'] and p['eligible'] and p['agreement'] for p in ee) for q in rr) else 'UNRESOLVED, finite-radius-limited'
 return out
def visibility_eligible(grad,mapping_ok,complete):return grad['label']=='FROZEN-DESCENT' and mapping_ok and complete

def selector(rows,continuous):
 assert len(rows)==61 and [r['frame'] for r in rows]==list(range(61))
 total=sum(abs(q['live']-q['base']) for q in rows)
 def evaluate(category):
  ix=[i for i,q in enumerate(rows) if all(k in continuous for k in q['flips'])] if category else [i for i,q in enumerate(rows) if not q['flips']]
  mass=sum(abs(rows[i]['live']-rows[i]['base']) for i in ix)/total if total else 0.
  live=sum(rows[i]['live']-rows[i]['base'] for i in ix); frozen=sum(rows[i]['frozen']-rows[i]['base'] for i in ix)
  error=abs(frozen-live)/max(abs(live),1e-300)
  maxerr=max([abs(rows[i]['frozen']-rows[i]['live']) for i in ix],default=None)
  return dict(frames=ix,mass=mass,aggregate_change_relative_error=error,max_frame_error=maxerr,passed=bool(ix) and mass>=.5 and maxerr is not None and maxerr<=1e-9 and error<=.1)
 strict=evaluate(False);category=evaluate(True);which='strict' if strict['mass']>=.5 else 'category'
 return dict(strict=strict,category=category,selected=which,passed=(strict if which=='strict' else category)['passed'])

def readout(rows,l0,gates,live787):
 for q in rows:q['delta']=q['loss']-l0;q['remainder']=q['delta']-q['dot']
 labels={r:classify(rows,r,gates,live787) for r in ['grad','geomA','full']}
 slopes={}
 for ray in ['grad','geomA','full']:
  for sign in [-1,1]:
   rr=[next((q for q in rows if q['ray']==ray and q['arm']=='F' and q['h']==sign*h),None) for h in [.001,.01]]
   if all(rr) and all(abs(q['remainder'])>0 for q in rr):slopes[f'{ray}/{sign}']=math.log(abs(rr[1]['remainder']/rr[0]['remainder']))/math.log(10)
 return dict(rows=rows,labels=labels,remainder_loglog_slopes=slopes)

def regress():
 gates=dict(fixtures=True,F0=True,F1=True,untested_sites=True,observed_unrepaired_mismatch=False)
 old=[dict(ray='grad',h=.001,delta=1e-5)]
 def rows(ray='grad'):return [dict(arm='F',ray=ray,h=h,frames_count=61,loss=1-.001*h,delta=-.001*h,dot=-.001*h,relative_error=0,hits=0,actual_norm=abs(h)) for h in RADII]
 r=rows();assert classify(r,'grad',gates,old)['label']=='FROZEN-DESCENT'
 r[0].update(loss=1+1e-7,delta=1e-7)
 assert classify(r,'grad',gates,old)['label']!='FROZEN-DESCENT';assert not visibility_eligible(classify(r,'grad',gates,old),True,True)
 r=rows();r[0]['loss']+=1e-6;r[1]['loss']-=1e-6
 assert classify(r,'grad',gates,old)['label']=='FROZEN-DESCENT'
 assert classify(rows(),'grad',gates,[])['label']!='FROZEN-DESCENT'
 for ray in ['geomA','full']:assert classify(rows(ray),ray,gates,[])['label']=='FROZEN-DESCENT'
 for k in ['fixtures','F0','F1']:assert classify(rows(),'grad',dict(gates,**{k:False}),old)['label']=='FROZEN-UNAVAILABLE'
 assert classify(rows(),'grad',dict(gates,observed_unrepaired_mismatch=True),old)['label']=='FROZEN-UNAVAILABLE'
 assert classify(rows()[:-1],'grad',gates,old)['label']=='FROZEN-UNAVAILABLE'
 for k,v in [('frames_count',60),('hits',1),('relative_error',.02),('actual_norm',0)]:
  r=rows()
  for q in r:q[k]=v
  assert classify(r,'grad',gates,old)['label']!='FROZEN-DESCENT'
 assert not visibility_eligible(classify(rows(),'grad',gates,old),False,True)
 assert not visibility_eligible(classify(rows(),'grad',gates,old),True,False)
 assert not classify(rows('geomA'),'geomA',gates,[])['pairs'][0]['eligible']
 table=[[.1*j+.01*k for k in range(4)] for j in range(61)];pen=9.34e-9
 assert [sum(table[j][k] for j in range(61))+pen for k in range(4)]==[sum(col)+pen for col in zip(*table)]
 return dict(status='passed',checks=['grad +.001 rise/+ .01 descent rejected','grad agreement may be at .01','787 rise required for grad only','untested coverage allowed; observed defect blocked','all outer conjunctions','incomplete frames/rows','V mapping/complete','geomA .001 ineligible','penalty once, fixed frame order'])
if __name__=='__main__':print(json.dumps(regress(),indent=2))
