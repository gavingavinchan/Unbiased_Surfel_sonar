"""800's single compact inward admission/visibility law. No production default change."""
import math
import torch
from .ray_depth_layers import _cone_bounds,_sample_candidates
ANGLE=math.radians(120)/256/2
DEPTH=.015/2
TRANSVERSE=.001065

def H(x):
 z=x.clamp(0,1)
 return z*z*z*(10+z*(-15+6*z))

def admission(c,half_az=math.pi/3,el_lo=-math.radians(10.5),el_hi=math.radians(25.5),near=.04,far=3.04):
 r=c.norm(dim=-1);az=-torch.atan2(c[:,0],c[:,2]);el=torch.atan2(c[:,1],c[:,[0,2]].norm(dim=-1))
 return H((half_az-az.abs())/ANGLE)*H((el-el_lo)/ANGLE)*H((el_hi-el)/ANGLE)*H(c[:,2]/DEPTH)*H((r-near)/DEPTH)*H((far-r)/DEPTH)

def pair_terms(c,u,v,half,n,adm,p,src,ps,pj):
 pp=p[ps];jj=pj;ss=src[ps];pn=pp.norm(dim=-1)
 B=(n[jj]*pp).sum(-1);b=pn*math.sin(ANGLE)
 den=torch.where(B<0,-torch.maximum(B.abs(),b),torch.maximum(B.abs(),b))
 t=(n[jj]*c[jj]).sum(-1)/den
 self_pair=jj==ss;t=torch.where(self_pair,torch.ones_like(t),t)
 q=t[:,None]*pp-c[jj]
 safe=H((B.abs()-b)/b)
 k=H((half[jj,0]-(q*u[jj]).sum(-1).abs())/TRANSVERSE)*H((half[jj,1]-(q*v[jj]).sum(-1).abs())/TRANSVERSE)
 k=k*safe*H(t*pn/DEPTH)*adm[jj]
 d=(1-t)*pn
 return k,H(d/DEPTH),1-H(d.abs()/DEPTH),self_pair

def visibility(c,u,v,s,rho,*,all_pairs=False,chunk=8192,**kw):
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
 if all_pairs:
  def chunks():
   for i in range(0,len(p),chunk):
    ids=torch.arange(i,min(i+chunk,len(p)),device=c.device)
    js=torch.nonzero(rho.reshape(-1)>0).flatten()
    yield ids.repeat_interleave(len(js)),js.repeat(len(ids))
  batches=chunks()
 else:
  with torch.no_grad():
   directions,cone,glob=_cone_bounds(c,u,v,half)
   candidates,_=_sample_candidates(p.detach(),src,directions,cone,glob,rho.reshape(-1),math.radians(2))
  batches=candidates(chunk)
 vals=[];pair_count=0
 for ps,pj in batches:
  first=int(ps.min());last=int(ps.max())+1;count=last-first
  k,near,tie,selfpair=pair_terms(c,u,v,half,n,adm,p,src,ps,pj)
  local=ps-first;pair_count+=len(ps)
  product=torch.ones(count,device=c.device,dtype=torch.float64).scatter_reduce(0,local,torch.where(selfpair,torch.ones_like(k),1-k*near),reduce='prod',include_self=True)
  denom=torch.zeros_like(product).index_add(0,local,torch.where(selfpair,k,k*tie))
  numerator=torch.zeros_like(product).index_add(0,local,torch.where(selfpair,k,torch.zeros_like(k)))
  ids=torch.arange(first,last,device=c.device);pn=p[ids].norm(dim=-1)
  g=H(((n[src[ids]]*p[ids]).sum(-1).abs()/pn-math.sin(ANGLE))/math.sin(ANGLE))*H(pn/DEPTH)
  zero=denom==0
  assert not torch.any(zero & (adm[src[ids]]*g!=0)), 'undefined source support with live admission/grazing'
  ratio=numerator/torch.where(zero,torch.ones_like(denom),denom)
  vals.append(adm[src[ids]]*g*product*ratio)
 out=torch.cat(vals).reshape(len(c),256).mean(-1)
 assert torch.isfinite(out).all()
 return out.to(dtype),dict(soft802=True,pairs=pair_count)
