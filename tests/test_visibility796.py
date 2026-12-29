import torch
from visibility796_support import VisibilityMap

def test_original_identity_permutation_subset_and_rejection():
 m=VisibilityMap();ids=torch.tensor([5,1]);d={k:torch.arange(512) for k in ['hidden','multiplicity','ok','bad']};m.apply(ids,d,True)
 for ix in [torch.tensor([1,0]),torch.tensor([1])]:
  x={k:v.reshape(2,256)[ix].flatten() for k,v in d.items()}
  assert all(torch.equal(x[k],m.apply(ids[ix],x)[k]) for k in x)
 try:m.apply(torch.tensor([5,8]),d)
 except RuntimeError:pass
 else:raise AssertionError('unsupported identity accepted')
