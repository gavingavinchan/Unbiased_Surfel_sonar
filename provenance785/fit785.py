"""Exact preclip azimuth/leg operator; CPU timing-only synthetic bench supported.
NNLS nuisance uses inherited point penalty; no target is read by benchmark.
"""
from common import *
from scipy.ndimage import convolve1d,shift as imshift,uniform_filter
from scipy.optimize import minimize_scalar,minimize,nnls
from scipy.interpolate import BSpline
from math import ceil
BG=BSpline.design_matrix(np.arange(200)/199,[0,0,0,0,1/9,2/9,3/9,4/9,5/9,6/9,7/9,8/9,1,1,1,1],3).toarray()
BG=uniform_filter(np.broadcast_to(BG.T[:,:,None],(12,200,256)).copy(),size=(1,3,3),mode='mirror').reshape(12,-1).T

def gaussian(x,sigma):
 if sigma<1e-8:return x
 rad=int(ceil(3*sigma));a=np.arange(-rad,rad+1);w=np.exp(-.5*(a/sigma)**2);w/=w.sum()
 return convolve1d(x,w,axis=-1,mode='mirror')
def operator(e,a,r,sigma,shift=(0,0),blob=False):
 z=e[:,4:].sum(1)+r*e[:,:4].sum(1)
 if blob:
  # BLOB675 fixed +-12-px kernel, both axes reflect101.
  for axis,s in ((-2,2.),(-1,3.)):
   v=np.arange(-12,13);w=np.exp(-.5*(v/s)**2);w/=w.sum();z=convolve1d(z,w,axis=axis,mode='mirror')
 else:z=gaussian(z,sigma)
 if shift!=(0,0):z=imshift(z,(0,shift[0],shift[1]),order=1,mode='constant',cval=0,prefilter=False)
 z=np.clip(z,0,1);z[:,:10]=0
 return uniform_filter(np.einsum('c,chw->hw',a,z),size=3,mode='mirror')

def stats_model(frames,a,r,sigma,sh=(0,0),blob=False):
 G=np.zeros((21,21));c=np.zeros(21);yy=0
 for e,pts,y,mask in frames:
  guard();obj=operator(e,a,r,sigma,sh,blob)
  design=np.concatenate((obj.reshape(-1,1),pts.reshape(8,-1).T,BG),1)[mask.ravel()]
  v=y.ravel()[mask.ravel()];G+=design.T@design;c+=design.T@v;yy+=v@v
 if yy<=0:raise ValueError('zero target energy')
 gp=G.copy();gp[np.arange(1,9),np.arange(1,9)]+=2*yy*.001
 val,V=np.linalg.eigh(gp);keep=val>np.finfo(float).eps*21*max(1,val.max())*32
 A=np.sqrt(val[keep])[:,None]*V[:,keep].T;b=(V[:,keep].T@c)/np.sqrt(val[keep]);coef=nnls(A,b,maxiter=10000)[0]
 return float(yy-2*c@coef+coef@gp@coef),coef,yy

def fit(frames,a,azstep,rgstep,baseline_only=False):
 # Shift units are pixels. Physical bounds and all minimizers fixed before targets.
 bounds=[(-.030/rgstep,.030/rgstep),(-3/azstep,3/azstep)]
 calls=0
 def score(r,s,sh,blob=False):
  nonlocal calls;calls+=1
  return stats_model(frames,a,r,s,tuple(sh),blob)[0]
 z=minimize(lambda q:score(1,0,q),[0.,0.],method='Powell',bounds=bounds,options={'xtol':.05,'ftol':1e-6,'maxiter':20})
 sh=z.x;bound=any(abs(q-b[0])<.05 or abs(q-b[1])<.05 for q,b in zip(sh,bounds))
 if baseline_only:return dict(shift=sh,calls=calls,bound=bound)
 r=1.;s=0.
 for _ in range(2):
  ss=minimize_scalar(lambda v:score(r,v,sh),bounds=(0,6/azstep),method='bounded',options={'xatol':.05});s=ss.x
  rr=minimize_scalar(lambda v:score(v,s,sh),bounds=(0,4),method='bounded',options={'xatol':.001});r=rr.x
 score(1,0,sh,True) # recommended fixed BLOB675 comparison
 return dict(r=r,sigma=s,shift=sh,calls=calls,bound=bound or r>=3.999 or s>=6/azstep-.05)

def bench(path):
 z=np.load(path);e=z['emissions'].astype(float);pts=z['points'].astype(float)
 # Prediction-only artificial target; no real/twin target loaded.
 a=np.ones(2);y=operator(e,a,.75,2.3)+pts.sum(0)*.01
 mask=np.ones((200,256),bool);t=time.process_time()
 ans=fit([(e,pts,y,mask)],a,120/256,3/200)
 return dict(cpu_s=time.process_time()-t,**ans,benchmark_target='prediction-only artificial, not observed')
if __name__=='__main__':dump(E/'outputs/fit_benchmark.json',bench(__import__('sys').argv[1]))
