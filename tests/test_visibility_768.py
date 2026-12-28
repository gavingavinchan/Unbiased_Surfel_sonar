"""768 exact angular broad phase: serial equality on dense occluding clusters and cell-size invariance."""
import importlib.util
from pathlib import Path
import torch

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
root=Path(__file__).resolve().parents[1]/'gaussian_renderer'

def scene(count,seed):
 new=module('new768s',root/'ray_depth_layers.py');gen=torch.Generator().manual_seed(seed)
 c=torch.randn(count,3,generator=gen,dtype=torch.float64)*.03+torch.tensor([1.2,0,0]);u,v=new.quaternion_tangents(torch.randn(count,4,generator=gen))
 s=torch.full((count,2),.0084,dtype=torch.float64);rho=torch.ones(count,dtype=torch.float64);rho[0]=0
 return c,u,v,s,rho

def test_dense_cluster_matches_serial():
 old=module('old768',root/'ray_depth_serial_765.py');new=module('new768',root/'ray_depth_layers.py')
 c,u,v,s,rho=scene(48,768)
 for rep in (None,(torch.full((48,),1e-7,dtype=torch.float64),torch.full((48,),1e-6,dtype=torch.float64))):
  a,da=old.ray_depth_visibility(c,u,v,s,rho,representation_error=rep);b,db=new.ray_depth_visibility(c,u,v,s,rho,representation_error=rep)
  assert torch.equal(a,b)
  for k in ('invalid_source_samples','hidden_source_samples','coincident_front_samples'):assert da[k]==db[k]
  assert da['hidden_source_samples']>0

def test_cell_size_only_filters():
 new=module('new768c',root/'ray_depth_layers.py');c,u,v,s,rho=scene(48,769)
 ref=None
 for cell in (0.1,0.5,2.0,30.0):
  y,d=new.ray_depth_visibility(c,u,v,s,rho,return_decisions=True,cell_deg=cell,pair_chunk=997,sample_chunk=1031)
  cur=(y,d['decisions'])
  if ref is None:ref=cur;continue
  assert torch.equal(ref[0],cur[0])
  for k in ref[1]:assert torch.equal(ref[1][k],cur[1][k])
