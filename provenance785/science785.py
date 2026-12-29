"""Amended census; early unavailable gates are terminal, never negative results.
Controls/width readout only execute when prerequisite identifiability/recovery passes.
"""
from fit785 import *
from scipy.ndimage import binary_dilation
import sys,importlib.util
sp=importlib.util.spec_from_file_location('C776',OLD/'scripts/census776.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C);G=C.geometry();EL=np.arange(-25.5,10.5+1e-9,1.)
geo=json.loads((E/'outputs/geometry.json').read_text())['halves'];stride=json.loads((E/'outputs/forecast.json').read_text())['chosen_stride']

def widths(x,mask):
 out=[];col=np.arange(256)
 for im,m in zip(x,mask):
  v=np.maximum(im,0)*m;s=v.sum(1);good=s>1e-12
  if good.any():
   mu=(v@col)[good]/s[good];w=np.sqrt(np.maximum(0,(v@(col*col))[good]/s[good]-mu**2));out.extend(w.tolist())
 return float(np.median(out)) if out else None

def geometry(c,az,rg):
 rows=np.flatnonzero(np.abs(rg-np.linalg.norm(c[:3,3]))<=.67);X=C.arcs(c,az,rg,rows,EL);bad=np.zeros((200,256),bool);b=np.zeros(X.shape[:2],bool)
 for _,p in G['balls']:b|=(np.linalg.norm(X-p,axis=-1)<=C.RB).any(-1)
 for _,_,a,d in G['cords']:b|=(C.segdist(X,a,d)<=C.RC).any(-1)
 bad[rows]=b
 # Full pipe skins projected densely, prediction-independent row-wise bounds with geometric padding.
 wins=np.zeros((12,200,256),bool)
 for i,(_,a,d) in enumerate(G['pipes']):
  u=(d-a)/np.linalg.norm(d-a);v=np.eye(3)[np.argmin(abs(u))];v=np.cross(u,v);v/=np.linalg.norm(v);w=np.cross(u,v)
  t=np.linspace(0,1,129);ang=np.arange(128)*2*np.pi/128
  P=(a[None,None]+t[:,None,None]*(d-a)+.01065*(np.cos(ang)[None,:,None]*v+np.sin(ang)[None,:,None]*w)).reshape(-1,3)
  V=(P-c[:3,3])@c[:3,:3];A=np.arctan2(-V[:,0],V[:,2]);r=np.linalg.norm(V,axis=1)
  for row in range(200):
   keep=abs(r-rg[row])<=.030+abs(rg[1]-rg[0])/2
   if keep.any():wins[i,row]=(az>=A[keep].min()-np.radians(6))&(az<=A[keep].max()+np.radians(6))
 return bad,wins

def vif_gate(frames,a):
 # Gain and ratio Jacobians conditioned on identical 8 point + 12 background nuisance columns.
 D=22;gram=np.zeros((D,D));pipeinfo=np.zeros(12);pg=np.zeros((32,32))
 for e,pts,y,mask in frames:
  obj=operator(e,a,1,0);dr=operator(e,a,1.001,0)-operator(e,a,.999,0);dr/=.002
  xx=np.concatenate((obj.reshape(-1,1),dr.reshape(-1,1),pts.reshape(8,-1).T,BG),1)[mask.ravel()];gram+=xx.T@xx
  pipes=np.stack([uniform_filter(np.einsum('c,chw->hw',a,e[:,p]),size=3,mode='mirror') for p in range(12)])
  px=np.concatenate((pipes.reshape(12,-1).T,pts.reshape(8,-1).T,BG),1)[mask.ravel()];pg+=px.T@px
 N=gram[2:,2:];res=gram[:2,:2]-gram[:2,2:]@np.linalg.pinv(N,rcond=1e-10)@gram[2:,:2]
 den=np.diag(res);corr=res/np.sqrt(np.maximum(1e-300,den[:,None]*den[None,:]));vf=np.diag(np.linalg.pinv(corr,rcond=1e-10))
 ppres=pg[:12,:12]-pg[:12,12:]@np.linalg.pinv(pg[12:,12:],rcond=1e-10)@pg[12:,:12];pipeinfo=np.diag(ppres);pcorr=ppres/np.sqrt(np.maximum(1e-300,pipeinfo[:,None]*pipeinfo[None,:]));pvif=np.diag(np.linalg.pinv(pcorr,rcond=1e-10))
 ok=bool(np.all(den>1e-15) and np.linalg.matrix_rank(corr,tol=1e-10)==2 and max(vf)<=4 and min(pipeinfo)>0)
 return dict(pass_gate=ok,vif=vf,information=den,per_pipe_conditioned_information=pipeinfo,per_pipe_vif=pvif)

def run(tag):
 world,d,h=tag.split('_');half=f'{d}_{h}';t=time.process_time();idx=geo[half]['thinning'][str(stride)];z=np.load(OLD/f'outputs/frames/{tag}.npz');a=z['coef'][:2];frames=[];windows=[];preds=[];signed=[]
 az=z['az'];rg=z['rng'];assert np.allclose(np.diff(az),np.diff(az)[0],rtol=0,atol=1e-12)
 azstep=abs(np.degrees(az[1]-az[0]));rgstep=rg[1]-rg[0]
 storage=[];unmasked=[]
 for j in idx:
  guard();p=np.load(E/f'outputs/contributions/{half}/{j}.npz');e=p['emissions'].astype(float);pts=p['points'].astype(float);y=z['target'][j].astype(float)
  # Full coefficient reconstruction; float16 local ULP tolerance separately from unquantized channel gate.
  pred=operator(e,a,1,0)+(z['coef'][2:10,None,None]*pts).sum(0)+(BG@z['coef'][10:]).reshape(200,256)
  ref=z['pred'][j];ulp=np.abs(np.spacing(ref)).astype(float);err=np.abs(pred-ref.astype(float));storage.append(float(np.max(err-ulp-1e-6)));assert np.all(err<=ulp+1e-6),'float16 storage parity'
  wm=np.load(E/f'outputs/windows/{half}/{j}.npz');bad=wm['attachment'];win=wm['windows'];sat=wm['saturated'];m=win.any(0)&~sat
  unmasked.append(int(m.sum()))
  if world=='real':m&=~bad
  frames.append((e,pts,y,m));windows.append(win);preds.append(pred);signed.append(y-pred)
 # prediction-only width is computed before any fit; targets never inform windows or w_leg.
 wleg=json.loads((E/'outputs/prediction_width_seal.json').read_text())['halves'][half]['w_leg_px'][world]
 res=dict(tag=tag,frames=len(idx),a_n=float(a[0]),a_f=float(a[1]),w_leg_px=wleg,storage_max_excess=max(storage),unmasked_pixels=sum(unmasked),masked_pixels=sum(f[3].sum() for f in frames),status={'LEG':'UNAVAILABLE','AZIMUTH':'UNAVAILABLE'},reason=[],measurements_complete=False)
 if res['masked_pixels']==0:res['reason'].append('zero usable target pixels');return finish(res,t)
 gate=vif_gate(frames,a);res['conditioning']=gate
 if not gate['pass_gate']:res['reason'].append('nuisance-conditioned grouped VIF/information gate');return finish(res,t)
 base=fit(frames,a,azstep,rgstep,baseline_only=True);res['baseline']=base
 if base['bound']:res['reason'].append('baseline registration hits bound');return finish(res,t)
 _,coef,_=stats_model(frames,a,1,0,tuple(base['shift']));basepred=[]
 for e,pts,y,m in frames:basepred.append(coef[0]*operator(e,a,1,0,tuple(base['shift']))+(coef[1:9,None,None]*pts).sum(0)+(BG@coef[9:]).reshape(200,256))
 plants=[]
 for name,r,s in (('spread',1,3),('leg',.5,0),('null',1,0)):
  plantframes=[]
  for f,bp in zip(frames,basepred):
   e,pts,y,m=f;pl=coef[0]*operator(e,a,r,s,tuple(base['shift']))+(coef[1:9,None,None]*pts).sum(0)+(BG@coef[9:]).reshape(200,256)+(y-bp);plantframes.append((e,pts,pl,m))
  ans=fit(plantframes,a,azstep,rgstep);legok=abs(ans['r']-r)<=.1*r and (name!='spread' or ans['r']>(.6 if world=='twin' else .7));azok=(name=='spread' and abs(np.sqrt(wleg*wleg+ans['sigma']**2)/np.sqrt(wleg*wleg+9)-1)<=.1) or (name!='spread' and ans['sigma']<1.118*wleg)
  plants.append(dict(name=name,fit=ans,leg_pass=legok and not ans['bound'],azimuth_pass=azok and not ans['bound']))
 res['plants']=plants
 for term,key in (('LEG','leg_pass'),('AZIMUTH','azimuth_pass')):
  if not all(p[key] for p in plants):res['reason'].append(f'{term} realistic-residual planted recovery failed')
 if all(any(not p[key] for p in plants) for key in ('leg_pass','azimuth_pass')):return finish(res,t)
 # Width availability remains independent of the compact-source sigma qualification.
 counts=[];clipped=[];raw=[]
 for p in range(12):
  nrow=0;edge=False;wp=[];wy=[]
  for f,win,pr,rs in zip(frames,windows,preds,signed):
   e,pts,y,m=f;mask=win[p]&m;pp=uniform_filter(np.einsum('c,chw->hw',a,e[:,p]),size=3,mode='mirror');other=pr-pp
   target=np.maximum(y-other,0);rowmass=(pp*mask).sum(1);good=rowmass>1e-12;nrow+=int(good.sum())
   # Any geometric fan clipping or >5% mass in outermost one degree invalidates width.
   for row in np.flatnonzero(good):
    cols=np.flatnonzero(win[p,row]);v=target[row]*mask[row];total=v.sum()
    if len(cols) and (cols[0]==0 or cols[-1]==255):edge=True
    if len(cols) and total>0:
     outer=(np.arange(256)<=cols[0]+1/azstep)|(np.arange(256)>=cols[-1]-1/azstep)
     if v[outer].sum()/total>.05:edge=True
   pv=widths([pp],[mask]);yv=widths([target],[mask])
   if pv is not None and yv is not None and pv>0:wp.append(pv);wy.append(yv)
  counts.append(nrow);clipped.append(edge);raw.append(float(np.median(wy)/np.median(wp)) if wp else None)
 res['widths']=dict(usable_frame_rows=counts,clipped=clipped,raw_ratio=raw)
 informative=[p for p in range(12) if counts[p]>=20 and not clipped[p] and raw[p] is not None]
 width_ok=len(informative)>=10 and sum(p<4 for p in informative)>=3 and sum(p>=4 for p in informative)>=6
 if not width_ok:res['reason'].append('AZIMUTH insufficient unclipped informative pipe windows')
 # Five-fold held-out TRAIN comparisons. Baseline shifts fitted on training only.
 ts=z['timestamps_ms'][idx];blocks=((ts-z['timestamps_ms'].min())//5000).astype(int);foldrec=[]
 def sse(ff,a,r,s,sh,v):
  out=[]
  for e,pts,y,m in ff:
   pr=v[0]*operator(e,a,r,s,tuple(sh))+(v[1:9,None,None]*pts).sum(0)+(BG@v[9:]).reshape(200,256);out.append(float(np.square((y-pr)[m]).sum()))
  return out
 for fold in range(5):
  tr=[f for f,b in zip(frames,blocks) if b%5!=fold];te=[f for f,b in zip(frames,blocks) if b%5==fold];tb=[b for b in blocks if b%5==fold]
  if not tr or not te:res['reason'].append('fold attrition');return finish(res,t)
  ans=fit(tr,a,azstep,rgstep);sh=tuple(ans['shift']);r=ans['r'];ss=ans['sigma'];models={}
  for name,rr,sig in [('joint',r,ss),('no_leg',1,ss),('no_azimuth',r,0),('baseline',1,0)]:
   _,v,_=stats_model(tr,a,rr,sig,sh);models[name]=sse(te,a,rr,sig,sh,v)
  foldrec.append(dict(fold=fold,fit=ans,blocks=[int(b) for b in tb],sse=models,energy=[float(np.square(f[2][f[3]]).sum()) for f in te]))
 res['folds']=foldrec
 if any(v['fit']['bound'] for v in foldrec):res['reason'].append('fold fit bound hit');return finish(res,t)
 if world=='real' and not geo[half]['control_gate']:res['reason'].append('off-template control fold attrition');return finish(res,t)
 # Qualification cannot precede controls. Control implementation uses identical fits/masks per translated location.
 if world=='real':
  control_rows=[]
  for side in (-1,1):
   cf=[];cb=[];real_indices=[]
   for ii,(j,f,b) in enumerate(zip(idx,frames,blocks)):
    shifts=geo[half]['spans'][j]['selected'];deg=next((q for q in shifts if np.sign(q)==side),None)
    if deg is None:continue
    e,pts,y,m=f;pix=-deg/azstep
    ec=imshift(e,(0,0,0,pix),order=1,mode='constant',cval=0,prefilter=False);mc=imshift(m.astype(float),(0,pix),order=0,mode='constant',cval=0,prefilter=False)>0
    cf.append((ec,pts,y,mc));cb.append(b);real_indices.append(ii)
   if len(np.unique(cb))<5 or any(not any(b%5==fold for b in cb) for fold in range(5)):continue
   for fold in range(5):
    tr=[f for f,b in zip(cf,cb) if b%5!=fold];te=[f for f,b in zip(cf,cb) if b%5==fold];ix=[i for i,b in zip(real_indices,cb) if b%5==fold]
    ans=fit(tr,a,azstep,rgstep)
    if ans['bound']:res['reason'].append('control fit bound hit');return finish(res,t)
    ms={}
    for name,rr,sig in [('joint',ans['r'],ans['sigma']),('no_leg',1,ans['sigma']),('no_azimuth',ans['r'],0)]:
     _,v,_=stats_model(tr,a,rr,sig,tuple(ans['shift']));ms[name]=sse(te,a,rr,sig,tuple(ans['shift']),v)
    control_rows.append(dict(side=side,indices=ix,sse=ms))
  res['controls']=control_rows
  if not control_rows:res['reason'].append('control attrition');return finish(res,t)
 for term,key,model in [('LEG','leg_pass','no_leg'),('AZIMUTH','azimuth_pass','no_azimuth')]:
  if not all(p[key] for p in plants) or (term=='AZIMUTH' and not width_ok):continue
  kval=[v['fit']['r'] if term=='LEG' else v['fit']['sigma'] for v in foldrec];qual=all(q<=(.6 if world=='twin' else .7) for q in kval) if term=='LEG' else all(q>=1.118*wleg for q in kval)
  if term=='AZIMUTH' and world=='twin' and min(kval)<1.5:res['reason'].append('twin spread sensitivity below 1.5 pixels');continue
  gains=[];blockgain={};bden={}
  for v in foldrec:
   for b,x,y,den in zip(v['blocks'],v['sse'][model],v['sse']['joint'],v['energy']):
    if den<=0:continue
    blockgain[b]=blockgain.get(b,0)+x-y;bden[b]=bden.get(b,0)+den
  gains=[blockgain[b]/bden[b] for b in blockgain];res[term+'_gain']=float(np.mean(gains)) if gains else None
  transfer=True
  if world=='real':
   cg={}
   for cr in res['controls']:
    for i,x,y in zip(cr['indices'],cr['sse'][model],cr['sse']['joint']):cg.setdefault(int(blocks[i]),[]).append(x-y)
   paired=[(blockgain[b]-np.mean(cg[b]))/bden[b] for b in blockgain if b in cg]
   if len(paired)<5:res['reason'].append(term+' paired control block attrition');continue
   rng=np.random.default_rng(758);sample=np.asarray(paired);boots=sample[rng.integers(0,len(sample),(4000,len(sample)))].mean(1);lo=float(np.quantile(boots,.025));res[term+'_control_lower95']=lo;transfer=lo>0
  res['status'][term]='YES' if qual and gains and np.mean(gains)>0 and transfer else 'NO'
 res['measurements_complete']=True
 return finish(res,t)
def finish(res,t):
 res['cpu_s']=time.process_time()-t;dump(E/f"outputs/half/{res['tag']}.json",res);print(res['tag'],res['reason'],flush=True);return res
if __name__=='__main__':
 from multiprocessing import Pool
 tags=sys.argv[2:] or [f'{w}_{d}_{h}' for w in ('twin','real') for d in ('dec8','nov18','nov25') for h in 'AB']
 if int(sys.argv[1])==1:r=[run(t) for t in tags]
 else:
  with Pool(int(sys.argv[1])) as p:r=list(p.imap_unordered(run,tags))
 dump(E/'outputs/science.json',r)
