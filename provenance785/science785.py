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
 D=22;gram=np.zeros((D,D));pipeinfo=np.zeros(12)
 for e,pts,y,mask in frames:
  obj=operator(e,a,1,0);dr=operator(e,a,1.001,0)-operator(e,a,.999,0);dr/=.002
  xx=np.concatenate((obj.reshape(-1,1),dr.reshape(-1,1),pts.reshape(8,-1).T,BG),1)[mask.ravel()];gram+=xx.T@xx
  for p in range(12):
   pp=uniform_filter(np.einsum('c,chw->hw',a,e[:,p]),size=3,mode='mirror');pipeinfo[p]+=np.square(pp[mask]).sum()
 N=gram[2:,2:];res=gram[:2,:2]-gram[:2,2:]@np.linalg.pinv(N,rcond=1e-10)@gram[2:,:2]
 den=np.diag(res);corr=res/np.sqrt(np.maximum(1e-300,den[:,None]*den[None,:]));vf=np.diag(np.linalg.pinv(corr,rcond=1e-10))
 ok=bool(np.all(den>1e-15) and np.linalg.matrix_rank(corr,tol=1e-10)==2 and max(vf)<=4 and min(pipeinfo)>0)
 return dict(pass_gate=ok,vif=vf,information=den,per_pipe_energy=pipeinfo)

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
  bad,win=geometry(z['c2w'][j],az,rg);sat=binary_dilation((e.sum(1)>=1).any(0),structure=np.ones((3,3),bool));m=win.any(0)&~sat
  unmasked.append(int(m.sum()))
  if world=='real':m&=~bad
  frames.append((e,pts,y,m));windows.append(win);preds.append(pred);signed.append(y-pred)
 # prediction-only width is computed before any fit; targets never inform windows or w_leg.
 legwidth=[]
 for p in range(4):
  val=widths([uniform_filter(np.einsum('c,chw->hw',a,f[0][:,p]),size=3,mode='mirror') for f in frames],[w[p]&f[3] for w,f in zip(windows,frames)])
  if val is not None:legwidth.append(val)
 wleg=float(np.median(legwidth)) if legwidth else None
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
 # Do not manufacture an eligible result if secondary recovery/windows/controls remain unfinished.
 res['reason'].append('remaining width/control/fold gates not executed; implementation unavailable')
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
