import importlib.util
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('recorder792',Path(__file__).resolve().parents[1]/'gaussian_renderer/frozen792.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_frame_local_choices():
 h=m.Replay();h.begin('capture');x=torch.tensor([-.2,.3,1.2],requires_grad=True);h.clamp('a',x,min=0,max=1);trace=h.current
 h.begin('freeze',trace);y=h.clamp('a',x,min=0,max=1)
 assert not h.current and torch.equal(torch.autograd.grad(y.sum(),x)[0],torch.tensor([0.,1.,0.]))
 assert not h.summary();h.begin('off');assert not h.saved and not h.current

def test_host_trace_io_prohibited(tmp_path):
 import pytest
 h=m.Replay()
 with pytest.raises(RuntimeError):h.export(tmp_path/'trace.npz')
 with pytest.raises(RuntimeError):h.load(tmp_path/'trace.npz','cpu')

def test_replay_recomputes_continuous_operands():
 h=m.Replay();h.begin('capture');h.extreme('min',torch.tensor([1.]),torch.tensor([2.]));tr=h.current
 h.begin('freeze',tr);assert torch.equal(h.extreme('min',torch.tensor([1.1]),torch.tensor([2.2])),torch.tensor([1.1]))

def test_live_identity_changes_are_discontinuous_and_frozen_strict():
 import pytest
 h=m.Replay();h.begin('capture');h.pick('admission',torch.tensor([True,False]));tr=h.current
 h.begin('live',tr);v=torch.tensor([True]);assert torch.equal(h.pick('admission',v),v)
 assert h.summary()=={'identity_shape/admission:0':1}
 h.begin('freeze',tr)
 with pytest.raises(RuntimeError):h.pick('admission',v)
 h.begin('live',tr);h.pick('other',v);assert h.summary()=={'identity_new/other:0':1}
