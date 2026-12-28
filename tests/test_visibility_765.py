"""Exact broad-phase regression against the retained pre-repair implementation."""
import importlib.util
from pathlib import Path
import torch

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_exact_cone_culling():
 root=Path(__file__).resolve().parents[1]/'gaussian_renderer'
 old=module('old765',root/'ray_depth_serial_765.py');new=module('new765',root/'ray_depth_layers.py')
 gen=torch.Generator().manual_seed(765)
 for count in (1,2,16):
  c=torch.randn(count,3,generator=gen,dtype=torch.float64)*.1+torch.tensor([1.5,0,0]);u,v=new.quaternion_tangents(torch.randn(count,4,generator=gen));s=torch.full((count,2),.0084);rho=torch.ones(count)
  for mode in ('random','coincident','occlusion'):
   if count>1 and mode!='random':
    c[1]=c[0]*(.99 if mode=='occlusion' else 1);u[1]=u[0];v[1]=v[0]
   for rep in (None,(torch.full((count,),1e-7),torch.full((count,),1e-6))):
    a,_=old.ray_depth_visibility(c,u,v,s,rho,representation_error=rep);b,_=new.ray_depth_visibility(c,u,v,s,rho,representation_error=rep)
    assert torch.equal(a,b)
