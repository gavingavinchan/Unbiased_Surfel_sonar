"""804: the IDENTICAL 800/802 S law (soft802.H/admission/pair_terms unchanged), with bounded autograd residency.

Only storage changes: each candidate chunk is evaluated inside torch.utils.checkpoint (non-reentrant), so its pair
graph is freed after forward and recomputed during backward. The chunk's (sample, blocker) candidate list is also
regenerated deterministically during recompute from the same no-grad broad phase instead of being held, so no
per-pair tensor is resident between forward and backward. Same float64 arithmetic, same chunk boundaries, same
ordered segment reductions, nothing detached that 802 did not detach (only the candidate selection, as in 802).
"""
import math
import torch
from torch.utils.checkpoint import checkpoint
from .ray_depth_layers import _cone_bounds,_sample_candidates
from .soft802 import H,admission,pair_terms,ANGLE,DEPTH,TRANSVERSE

def _chunk_value(c,u,v,half,n,adm,p,src,ps,pj):
 first=int(ps.min());last=int(ps.max())+1;count=last-first
 k,near,tie,selfpair=pair_terms(c,u,v,half,n,adm,p,src,ps,pj)
 local=ps-first
 lengths=torch.bincount(local,minlength=count)
 product=torch.segment_reduce(torch.where(selfpair,torch.ones_like(k),1-k*near),'prod',lengths=lengths)
 denom=torch.segment_reduce(torch.where(selfpair,k,k*tie),'sum',lengths=lengths)
 numerator=torch.segment_reduce(torch.where(selfpair,k,torch.zeros_like(k)),'sum',lengths=lengths)
 ids=torch.arange(first,last,device=c.device);pn=p[ids].norm(dim=-1)
 g=H(((n[src[ids]]*p[ids]).sum(-1).abs()/pn-math.sin(ANGLE))/math.sin(ANGLE))*H(pn/DEPTH)
 zero=denom==0
 assert not torch.any(zero & (adm[src[ids]]*g!=0)), 'undefined source support with live admission/grazing'
 ratio=numerator/torch.where(zero,torch.ones_like(denom),denom)
 return adm[src[ids]]*g*product*ratio

def visibility(c,u,v,s,rho,*,all_pairs=False,chunk=8192,recompute=True,stats=None,**kw):
 dtype=kw.get('out_dtype',c.dtype)
 c,u,v,s=[x.to(torch.float64) for x in (c,u,v,s)]
 assert torch.isfinite(torch.cat([c,u,v,s],-1)).all() and (s>0).all()
 n=torch.linalg.cross(u,v);n=n/n.norm(dim=-1,keepdim=True)
 half=math.sqrt(2*math.pi)*s/2;adm=admission(c)
 grid=(torch.arange(16,device=c.device,dtype=torch.float64)+.5)/8-1
 gx,gy=torch.meshgrid(grid,grid,indexing='ij')
 p=(c[:,None,:]+(gx.flatten()[None,:]*half[:,0,None])[:,:,None]*u[:,None,:]+(gy.flatten()[None,:]*half[:,1,None])[:,:,None]*v[:,None,:]).reshape(-1,3)
 src=torch.arange(len(c),device=c.device).repeat_interleave(256)
 assert (p.norm(dim=-1)>0).all()
 P=len(p)
 if all_pairs:
  js=torch.nonzero(rho.reshape(-1)>0).flatten()
  def pairs(s0):
   ids=torch.arange(s0,min(s0+chunk,P),device=c.device)
   return ids.repeat_interleave(len(js)),js.repeat(len(ids))
 else:
  with torch.no_grad():
   directions,cone,glob=_cone_bounds(c.detach(),u.detach(),v.detach(),half.detach())
   candidates,_=_sample_candidates(p.detach(),src,directions,cone,glob,rho.reshape(-1).detach(),math.radians(2))
  def pairs(s0):
   with torch.no_grad():
    return next(iter(candidates(chunk,samples=torch.arange(s0,min(s0+chunk,P),device=c.device))))
 vals=[];pair_count=0;max_chunk_pairs=0
 def fn(s0,c_,u_,v_,half_,n_,adm_,p_):
  ps,pj=pairs(s0)
  return _chunk_value(c_,u_,v_,half_,n_,adm_,p_,src,ps,pj)
 for s0 in range(0,P,chunk):
  if stats is not None:
   with torch.no_grad():
    ps,_=pairs(s0);pair_count+=len(ps);max_chunk_pairs=max(max_chunk_pairs,len(ps));del ps
  if recompute and torch.is_grad_enabled():
   vals.append(checkpoint(fn,s0,c,u,v,half,n,adm,p,use_reentrant=False))
  else:
   vals.append(fn(s0,c,u,v,half,n,adm,p))
 out=torch.cat(vals).reshape(len(c),256).mean(-1)
 assert torch.isfinite(out).all()
 if stats is not None:stats.update(pairs=pair_count,max_chunk_pairs=max_chunk_pairs,samples=P)
 return out.to(dtype),dict(soft802=True,soft804_recompute=bool(recompute),pairs=pair_count)


class _FrameMemo:
 """Share one S visibility evaluation between the two channel renders of one frame when inputs are bitwise identical,
 exactly as core771.MEMO does for the hard production path (802's S import bypassed that memo and evaluated the
 identical function twice). Values are identical by construction; only compute changes. Callers reset key per frame."""
 def __init__(self,fn):self.fn=fn;self.key=None;self.val=None;self.hits=0;self.calls=0
 def __call__(self,*a,**k):
  self.calls+=1;rep=k.get('representation_error')
  if self.key is not None and len(a[0])==len(self.key[0][0]) and all(torch.equal(x,y) for x,y in zip(a,self.key[0])) \
     and (rep is None or all(torch.equal(x,y) for x,y in zip(rep,self.key[1]))) and torch.is_grad_enabled()==self.key[2]:
   self.hits+=1;return self.val[0],dict(self.val[1])
  y,d=self.fn(*a,**k)
  self.key=(tuple(x.detach().clone() for x in a),tuple(x.detach().clone() for x in rep) if rep is not None else (),torch.is_grad_enabled());self.val=(y,d)
  return y,dict(d)

MEMO=_FrameMemo(visibility)
