"""Experiment-only branch replay. Continuous operands are never stored.

AST installation is explicit and limited to the active image-forming functions.
Keys include source function/line and occurrence, preserving original identities.
"""
import ast, inspect, textwrap
from collections import namedtuple
import numpy as np
from pathlib import Path
import torch
Pair = namedtuple('Pair', 'values indices')
class Replay:
    def __init__(self):
        self.admission_key='render_sonar/212/pick:0'; self.mode='off'; self.saved={}; self.current={}; self.count={}; self.flips={}
    def begin(self, mode, saved=None):
        self.mode=mode; self.saved={} if saved is None else saved
        self.current={}; self.count={}; self.flips={}
    def pick(self, site, value):
        if self.mode=='off' or not isinstance(value,torch.Tensor): return value
        i=self.count.get(site,0); self.count[site]=i+1; key=f'{site}:{i}'
        # Only discrete values. No host transfer or synchronisation per site.
        a=value.detach()
        if a.is_floating_point():
            a=a.to(torch.int32) # floor/sign only; never continuous quantities
        # Keep only the frame-local capture. Replay retains flip-count scalars.
        if self.mode=='capture': self.current[key]=a
        if self.mode=='capture': return value
        live_choice = self.mode=='live' or (self.mode in ('visibility','va') and not site.startswith('visibility/'))
        if key not in self.saved:
            if live_choice:
                self.flips['identity_new/'+key]=a.new_ones((),dtype=torch.int64)
                return value
            raise RuntimeError('new operative branch '+key)
        old=self.saved[key]
        if a.shape!=old.shape:
            if live_choice:
                self.flips['identity_shape/'+key]=a.new_ones((),dtype=torch.int64)
                return value
            raise RuntimeError('identity/shape changed '+key)
        self.flips[key]=(a!=old).sum()
        if live_choice:return value
        return old.to(dtype=value.dtype)
    def admission(self,value,projection,footprints):
        picked=self.pick('render_sonar/212/pick',value)
        # The original AST key is derived below by install, preserving F hashes.
        if self.mode not in ('va','live','capture'):return picked
        fixed=value if self.mode=='capture' else self.saved[self.admission_key]
        dropped=fixed & ~value
        entered=value & ~fixed
        changed=torch.where(value!=fixed)[0]
        self.admission_record=dict(live_ids=torch.where(value)[0].cpu().tolist(),fixed_ids=torch.where(fixed)[0].cpu().tolist(),entered=torch.where(entered)[0].cpu().tolist(),dropped=torch.where(dropped)[0].cpu().tolist(),causes={})
        for i in changed.cpu().tolist():
            self.admission_record['causes'][str(i)]={k:bool(getattr(projection,k)[i]) for k in ['valid','in_fov','in_front','in_bounds']}
            self.admission_record['causes'][str(i)]['skipped']=bool(footprints['skipped'][i])
        bad=dropped & footprints['skipped']
        finite=torch.isfinite(footprints['mu_2d']).all(-1) & torch.isfinite(footprints['sigma_2d']).all((-1,-2))
        bad=bad | (fixed & ~finite)
        if self.mode=='va' and bool(bad.any()):
            from .admission798 import DomainLimit
            raise DomainLimit('baseline footprint invalid for original IDs '+str(torch.where(bad)[0].cpu().tolist()))
        return fixed.to(value.dtype) if self.mode=='va' else picked
    def summary(self):
        if self.mode in ('visibility','va'):
            for key,old in self.saved.items():
                if key not in self.flips and not key.startswith('visibility/'):
                    self.flips['identity_missing/'+key]=old.new_ones((),dtype=torch.int64)
        keys=list(self.flips)
        if not keys:return {}
        vals=torch.stack([self.flips[k] for k in keys]).cpu().tolist()
        return {k:int(v) for k,v in zip(keys,vals) if v}
    def export(self,path):
        raise RuntimeError('host/disk trace export prohibited in 792')
    def legacy_export(self,path):
        # Coalesce transfers by discrete dtype, then bitpack booleans on host.
        meta={};arrays={}
        for dtype in [torch.bool,torch.int8,torch.int32,torch.int64]:
            entries=[(k,v) for k,v in self.current.items() if v.dtype==dtype]
            if not entries:continue
            name=str(dtype);offset=0
            for k,v in entries:
                meta[k]=[name,offset,list(v.shape),v.numel()];offset+=v.numel()
            data=torch.cat([v.reshape(-1) for _,v in entries]).cpu().numpy()
            arrays[name]=np.packbits(data) if dtype==torch.bool else data
        arrays['meta']=np.array(__import__('json').dumps(meta))
        tmp=Path(str(path)+'.tmp')
        with tmp.open('wb') as f:np.savez(f,**arrays)
        tmp.replace(path)
        return dict(arrays=len(meta),bytes=Path(path).stat().st_size)
    def load(self,path,device):
        raise RuntimeError('host/disk trace load prohibited in 792')
    def legacy_load(self,path,device):
        with np.load(path) as z:
            meta=__import__('json').loads(str(z['meta']));buf={}
            for name in {v[0] for v in meta.values()}:
                a=z[name];a=np.unpackbits(a).astype(bool) if name=='torch.bool' else a
                buf[name]=torch.as_tensor(a.copy(),device=device)
        return {k:buf[n][o:o+size].reshape(shape) for k,(n,o,shape,size) in meta.items()}
    def observe(self, site, value):
        if not hasattr(self,'observations'): return value
        if isinstance(value,torch.Tensor) and value.is_floating_point():
            i=self.obs_count.get(site,0);self.obs_count[site]=i+1;key=f'{site}:{i}'
            # Sitewise equality only where no upstream choice flipped. A whole
            # output is masked conservatively when an upstream flip exists.
            upstream=torch.stack(list(self.flips.values())).sum() if self.flips else value.new_zeros((),dtype=torch.int64)
            if self.observe_mode=='live':self.observations[key]=(value.detach().clone(),upstream)
            else:
                old,prior=self.observations[key]
                self.checks[key]=((value.detach()!=old).sum(),upstream+prior,value.numel())
        return value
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
        return x*self.pick(site,x.sign().to(torch.int8))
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
    def omit(self,n):
        # Relative render_sonar lines 368..502 and 586..620 form only
        # ancillary depth/normal/alpha buffers. Final image clamp stays hooked.
        return self.name=='render_sonar' and (368 <= n.lineno <= 502 or 586 <= n.lineno <= 620 or n.lineno >= 647)

    def call(self,n,method,args,kw=None):
        return ast.copy_location(ast.Call(ast.Attribute(ast.Name('_H788',ast.Load()),method,ast.Load()),[ast.Constant(f'{self.name}/{n.lineno}/{method}')]+args,kw or []),n)
    def visit_Compare(self,n):
        if self.omit(n): return n
        n=self.generic_visit(n);return self.call(n,'pick',[n])
    def visit_Assign(self,n):
        n=self.generic_visit(n)
        if any(isinstance(t,ast.Name) and t.id=='visible_idx' for t in n.targets):
            record=ast.Assign([ast.Attribute(ast.Name('_H788',ast.Load()),'original_ids',ast.Store())],ast.Name('visible_idx',ast.Load()))
            return [n,ast.copy_location(record,n)]
        if any(isinstance(t,ast.Name) and t.id in ('visible_mask','in_fov') for t in n.targets):n.value=(ast.Call(ast.Attribute(ast.Name('_H788',ast.Load()),'admission',ast.Load()),[n.value,ast.Name('projection',ast.Load()),ast.Name('footprints',ast.Load())],[]) if any(isinstance(t,ast.Name) and t.id=='visible_mask' for t in n.targets) else self.call(n,'pick',[n.value]))
        if any(isinstance(t,ast.Name) and t.id in ('incidence','cosine','angular','beam','intensity') for t in n.targets):
            target=next(t for t in n.targets if isinstance(t,ast.Name))
            obs=ast.Expr(self.call(n,'observe',[ast.Name(target.id,ast.Load())]))
            return [n,ast.copy_location(obs,n)]
        return n
    def visit_Call(self,n):
        if self.omit(n): return n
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
    names=['sonar_project_points','_condition_sigma_2d','_quat_to_rotation_matrices','_project_points_to_sonar_batch',
      '_jacobian_sigma_footprint_batch','_elevation_sigma_batch','_elevation_overlap_weights',
      '_cap_support_weights_batched','_build_multibin_support_weights_batch',
      '_project_sonar_footprints_batch','_rasterize_sonar_event_volume_matched_fallback','render_sonar','sonar_area_received_power']
    for mod, ns in [(GR,names),(PT,['point_basis','point_beam_and_coords'])]:
        mod.__dict__['_H788']=HOOK
        for name in ns:
            src=textwrap.dedent(inspect.getsource(getattr(mod,name)))
            tree=Transform(name).visit(ast.parse(src));ast.fix_missing_locations(tree)
            exec(compile(tree,f'<frozen788:{name}>','exec'),mod.__dict__)
    PT.sonar_project_points=GR.sonar_project_points
    helper_names=['_quat_to_rotation_matrices','_project_points_to_sonar_batch','_jacobian_sigma_footprint_batch','_elevation_sigma_batch','_elevation_overlap_weights','_project_sonar_footprints_batch','sonar_project_points']
    def wrap(fn,name):
        def observed(*a,**kw):
            y=fn(*a,**kw)
            def visit(v,path):
                if isinstance(v,torch.Tensor): HOOK.observe(name+path,v)
                elif isinstance(v,(tuple,list)):
                    for i,z in enumerate(v):visit(z,path+'/'+str(i))
                elif isinstance(v,dict):
                    for k,z in v.items():visit(z,path+'/'+str(k))
                elif hasattr(v,'__dataclass_fields__'):
                    for k in v.__dataclass_fields__:visit(getattr(v,k),path+'/'+k)
            visit(y,'');return y
        return observed
    for name in helper_names:setattr(GR,name,wrap(getattr(GR,name),name))
    PT.sonar_project_points=GR.sonar_project_points
    original=PT.point_beam_and_coords
    def coordinates(*a,**k):
        p,b=original(*a,**k)
        # SonarProjection is a dataclass with mutable fields.
        p.valid=HOOK.pick('point/admission',p.valid)
        return p,b
    PT.point_beam_and_coords=coordinates
