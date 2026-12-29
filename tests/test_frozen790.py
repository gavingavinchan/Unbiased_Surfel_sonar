"""CPU regression for the candidate recorder; no scientific readiness claim."""
import importlib.util
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[1]/'gaussian_renderer/frozen790.py'
spec=importlib.util.spec_from_file_location('recorder790',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_discrete_storage_roundtrip(tmp_path):
 h=m.Replay();h.begin('capture')
 for name,x in [('bool',torch.tensor([True,False])),('sign',torch.tensor([-1,0,1],dtype=torch.int8)),('cell',torch.tensor([2,5],dtype=torch.int32)),('identity',torch.tensor([13,8],dtype=torch.int64))]:h.pick(name,x)
 expected=h.current.copy();f=tmp_path/'trace.npz';h.export(f);got=h.load(f,'cpu')
 assert set(expected)==set(got)
 for k in got:assert torch.equal(got[k],expected[k])

def test_branch_derivatives_and_recompute():
 h=m.Replay();x=torch.tensor([-.2,.3,1.2],requires_grad=True)
 h.begin('capture');h.clamp('clip',x,min=0.,max=1.);saved=h.current.copy()
 h.begin('freeze',saved);y=h.clamp('clip',x,min=0.,max=1.)
 assert torch.equal(torch.autograd.grad(y.sum(),x)[0],torch.tensor([0.,1.,0.]))
 h.begin('freeze',saved);z=h.clamp('clip',x+.01,min=0.,max=1.)
 assert torch.allclose(z,torch.tensor([0.,.31,1.]))
