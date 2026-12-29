"""Visibility decisions keyed by original surfel and fixed 16x16 sample order.
Only discrete capture buffers survive; all geometry is recomputed by production.
"""
import torch
class VisibilityMap:
    def __init__(self): self.ids=None; self.saved=None; self.mapped=0
    def apply(self,ids,decisions,capture=False):
        if ids.ndim!=1 or ids.dtype!=torch.int64 or ids.unique().numel()!=ids.numel():
            raise RuntimeError('unsupported original identity')
        if set(decisions)!= {'hidden','multiplicity','ok','bad'}: raise RuntimeError('partial visibility row')
        if any(v.numel()!=ids.numel()*256 for v in decisions.values()): raise RuntimeError('partial sample row')
        if capture:
            self.ids=ids.detach().clone();self.saved={k:v.detach().clone() for k,v in decisions.items()}
            return decisions
        if self.ids is None: raise RuntimeError('missing identity capture')
        sorted_ids,order=self.ids.sort(); pos=torch.searchsorted(sorted_ids,ids)
        if bool((pos>=len(sorted_ids)).any()) or not torch.equal(sorted_ids[pos],ids):
            raise RuntimeError('unsupported new visibility identity')
        rows=order[pos];self.mapped+=ids.numel()*256
        return {k:v.reshape(-1,256)[rows].reshape(decisions[k].shape) for k,v in self.saved.items()}
