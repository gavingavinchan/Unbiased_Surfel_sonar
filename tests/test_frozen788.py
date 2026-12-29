"""CPU regression for branch primitives, including tied minimum derivatives.
Load standalone module so this test needs no CUDA renderer import.
"""
import importlib.util
from pathlib import Path
import torch
s=importlib.util.spec_from_file_location('frozen788',Path(__file__).parents[1]/'gaussian_renderer/frozen788.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def test_frozen_branch_derivative_and_operand_recompute():
 h=m.Replay()
 x=torch.tensor([-.5, .2, 1.5],dtype=torch.float64,requires_grad=True)
 h.begin('capture');a=h.clamp('clip',x,min=0.,max=1.);tr=h.current.copy()
 g=torch.autograd.grad(a.sum(),x)[0]
 h.begin('freeze',tr);b=h.clamp('clip',x,min=0.,max=1.)
 assert torch.equal(a,b)
 assert torch.equal(g,torch.autograd.grad(b.sum(),x)[0])
 y=x.detach()+.01;y.requires_grad_(True)
 h.begin('freeze',tr);c=h.clamp('clip',y,min=0.,max=1.)
 assert c[1]!=b[1] # continuous output is not cached

def test_tied_extreme_preserves_split_derivative():
 h=m.Replay();x=torch.tensor([1.,2.],requires_grad=True);y=torch.tensor([1.,3.],requires_grad=True)
 baseline=torch.minimum(x,y);bg=torch.autograd.grad(baseline.sum(),(x,y))
 h.begin('capture');h.extreme('minimum',x,y);tr=h.current.copy()
 h.begin('freeze',tr);v=h.extreme('minimum',x,y)
 fg=torch.autograd.grad(v.sum(),(x,y))
 assert torch.equal(v,baseline)
 assert all(torch.equal(a,b) for a,b in zip(bg,fg))
