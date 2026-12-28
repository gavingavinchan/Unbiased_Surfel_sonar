"""TRAIN-only bounded sufficient statistics, no dataset or evaluation imports.
Not a validated full TRAIN adapter: caller must supply the declared image columns.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.interpolate import BSpline
KNOTS=[0.,0.,0.,0.,1/9,2/9,3/9,4/9,5/9,6/9,7/9,8/9,1.,1.,1.,1.]
def background():return BSpline.design_matrix(np.arange(200)/199,KNOTS,3).toarray()
class Statistics:
 def __init__(self,columns):
  self.G=np.zeros((columns,columns),np.float64);self.c=np.zeros(columns,np.float64);self.energy=0.;self.rows=0
 def add(self,X,y):
  X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64).reshape(-1)
  if X.ndim!=2 or X.shape!=(len(y),len(self.c)) or not np.isfinite(X).all() or not np.isfinite(y).all():raise ValueError('invalid TRAIN chunk')
  self.G+=X.T@X;self.c+=X.T@y;self.energy+=float(y@y);self.rows+=len(y)
 def solve(self,point_columns=()):
  if self.energy<=0:raise ValueError('zero target unavailable')
  G=self.G.copy()
  for j in point_columns:G[j,j]+=2*self.energy*1e-3
  eig,V=np.linalg.eigh(G);tol=np.finfo(float).eps*max(1,len(eig))*max(1.,float(eig.max()))*32
  if eig.min() < -tol:raise ValueError('non-PSD sufficient statistics')
  keep=eig>tol
  # Factor the same PSD quadratic, with no positive ridge or added objective.
  if not keep.any():return np.zeros(len(self.c)),dict(rank=0,zero_columns=len(self.c),kkt=0.)
  A=np.sqrt(eig[keep])[:,None]*V[:,keep].T;y=(V[:,keep].T@self.c)/np.sqrt(eig[keep]);v=nnls(A,y,maxiter=10000)[0];grad=G@v-self.c
  kkt=max(float(abs(grad[v>1e-10]).max(initial=0)),float(np.maximum(-grad[v<=1e-10],0).max(initial=0)))
  if kkt>1e-7*max(1.,float(abs(self.c).max())):raise RuntimeError('NNLS KKT tolerance failed')
  return v,dict(rank=int(keep.sum()),zero_columns=int((np.diag(self.G)==0).sum()),kkt=kkt,rows=self.rows,declared_point_penalty=1e-3,extra_ridge=0)
