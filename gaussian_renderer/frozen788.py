"""Experiment-only branch replay. Continuous operands are never stored.

AST installation is explicit and limited to the active image-forming functions.
Keys include source function/line and occurrence, preserving original identities.
"""
import ast, inspect, textwrap
from collections import namedtuple
import numpy as np
import torch
Pair = namedtuple('Pair', 'values indices')
class Replay:
    def __init__(self):
        self.mode='off'; self.saved={}; self.current={}; self.count={}; self.flips={}
    def begin(self, mode, saved=None):
        self.mode=mode; self.saved={} if saved is None else saved
        self.current={}; self.count={}; self.flips={}
    def pick(self, site, value):
        if self.mode=='off' or not isinstance(value,torch.Tensor): return value
        i=self.count.get(site,0); self.count[site]=i+1; key=f'{site}:{i}'
        a=value.detach().cpu().numpy().copy(); self.current[key]=a
        if self.mode=='capture': return value
        if key not in self.saved: raise RuntimeError('new operative branch '+key)
        old=self.saved[key]
        if a.shape!=old.shape: raise RuntimeError('identity/shape changed '+key)
        self.flips[key]=int(np.count_nonzero(a!=old))
        if self.mode=='live':return value
        return torch.as_tensor(old.copy(),device=value.device,dtype=value.dtype)
    def clamp(self, site, x, min=None, max=None):
        if self.mode=='off':return torch.clamp(x,min=min,max=max)
        lo=torch.zeros_like(x,dtype=torch.bool) if min is None else x<min
        hi=torch.zeros_like(x,dtype=torch.bool) if max is None else x>max
        code=self.pick(site,lo.to(torch.int8)-hi.to(torch.int8))
        y=x
        if min is not None:y=torch.where(code==1,torch.as_tensor(min,device=x.device,dtype=x.dtype),y)
        if max is not None:y=torch.where(code==-1,torch.as_tensor(max,device=x.device,dtype=x.dtype),y)
        return y
    def extreme(self,site,a,b,maximum=False):
        if self.mode=='off':return torch.maximum(a,b) if maximum else torch.minimum(a,b)
        code=self.pick(site,(a>b).to(torch.int8)-(a<b).to(torch.int8))
        # torch minimum/maximum divide the derivative equally at ties.
        return torch.where(code==0,(a+b)*.5,torch.where(code>0,a if maximum else b,b if maximum else a))
    def floor(self,site,x):return self.pick(site,torch.floor(x))
    def absolute(self,site,x):
        if self.mode=='off':return x.abs()
        return x*self.pick(site,x.sign())
    def topk(self,site,x,**kw):
        t=torch.topk(x,**kw);ids=self.pick(site,t.indices)
        return Pair(torch.gather(x,kw.get('dim',-1),ids),ids)
    def maxdim(self,site,x,dim,keepdim=False):
        t=x.max(dim=dim,keepdim=keepdim);ids=self.pick(site,t.indices)
        val=torch.gather(x,dim,ids if keepdim else ids.unsqueeze(dim))
        return Pair(val if keepdim else val.squeeze(dim),ids)
HOOK=Replay()
class Transform(ast.NodeTransformer):
    def __init__(self,name):self.name=name
    def call(self,n,method,args,kw=None):
        return ast.copy_location(ast.Call(ast.Attribute(ast.Name('_H788',ast.Load()),method,ast.Load()),[ast.Constant(f'{self.name}/{n.lineno}/{method}')]+args,kw or []),n)
    def visit_Compare(self,n):
        n=self.generic_visit(n);return self.call(n,'pick',[n])
    def visit_Assign(self,n):
        n=self.generic_visit(n)
        if any(isinstance(t,ast.Name) and t.id in ('visible_mask','in_fov') for t in n.targets):n.value=self.call(n,'pick',[n.value])
        return n
    def visit_Call(self,n):
        n=self.generic_visit(n)
        if not isinstance(n.func,ast.Attribute):return n
        a=n.func; method=a.attr; istorch=isinstance(a.value,ast.Name) and a.value.id=='torch'
        args=n.args if istorch else [a.value]+n.args
        if method in ('clamp','clamp_min','clamp_max'):
            if method=='clamp':return self.call(n,'clamp',args,n.keywords)
            return self.call(n,'clamp',[args[0]],[ast.keyword('min' if method=='clamp_min' else 'max',args[1])])
        if method in ('minimum','maximum') and istorch:return self.call(n,'extreme',args,[ast.keyword('maximum',ast.Constant(method=='maximum'))])
        if method=='floor':return self.call(n,'floor',args)
        if method=='abs':return self.call(n,'absolute',args)
        if method=='topk' and istorch:return self.call(n,'topk',args,n.keywords)
        if method=='max' and not istorch and any(k.arg=='dim' for k in n.keywords):return self.call(n,'maxdim',args,n.keywords)
        return n

def install(GR,PT):
    names=['_condition_sigma_2d','_quat_to_rotation_matrices','_project_points_to_sonar_batch',
      '_jacobian_sigma_footprint_batch','_elevation_sigma_batch','_elevation_overlap_weights',
      '_cap_support_weights_batched','_build_multibin_support_weights_batch',
      '_project_sonar_footprints_batch','_rasterize_sonar_event_volume_matched_fallback','render_sonar']
    for mod, ns in [(GR,names),(PT,['point_basis','point_beam_and_coords'])]:
        mod.__dict__['_H788']=HOOK
        for name in ns:
            src=textwrap.dedent(inspect.getsource(getattr(mod,name)))
            tree=Transform(name).visit(ast.parse(src));ast.fix_missing_locations(tree)
            exec(compile(tree,f'<frozen788:{name}>','exec'),mod.__dict__)
    original=PT.point_beam_and_coords
    def coordinates(*a,**k):
        p,b=original(*a,**k)
        # SonarProjection is a dataclass with mutable fields.
        p.valid=HOOK.pick('point/admission',p.valid)
        return p,b
    PT.point_beam_and_coords=coordinates
