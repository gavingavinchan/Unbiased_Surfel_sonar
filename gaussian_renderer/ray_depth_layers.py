"""Opaque cell-average visibility, revision 371: filtered homogeneous predicates.

The stored decoded geometry is the material definition. Floating evaluation errors
trigger exact rational predicates, never a physical coincidence tolerance. See
SONAR_RAY_DEPTH_371.md. Visibility is discrete and has no boundary derivative.
"""
import math
from fractions import Fraction as F
import torch


def quaternion_tangents(q):
    q = torch.nn.functional.normalize(q.to(torch.float64), dim=-1)
    w, x, y, z = q.unbind(-1)
    u = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
    v = torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), -1)
    return u, v


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


@torch.no_grad()
def representation_coincidence(c, n_unit, half, delta_c, eps_dir, i):
    """Plane-level coincidence of source i with every stored blocker (409).

    Declared input-precision rule, not an acoustic merge width: planes i and j are
    one stored surface when their unit normals are parallel and each centre lies on
    the other's plane within the propagated float32 representation error of the
    stored parameters (delta_c: centre error in metres, eps_dir: normal direction
    error in radians, both computed from the stored world values by the caller).
    Symmetric in i,j and independent of sample index, so a pair is resolved the
    same way for every quadrature point. Separations above the bound are ordered
    by the exact 371 predicates; separations below it are not representable.
    """
    ni = n_unit[i]; d = c - c[i]
    eps = eps_dir + eps_dir[i]
    par = torch.linalg.cross(n_unit, ni.expand_as(n_unit), dim=-1).norm(dim=-1)
    lever = d.norm(dim=-1) + half.norm(dim=-1).clamp_min(half[i].norm())
    bound = delta_c + delta_c[i] + eps*lever
    # 4 float64 roundings per dot product on metre-scale values are far below bound.
    bound = bound*(1+1e-9) + 64*torch.finfo(torch.float64).eps*(c.abs().sum(-1)+c[i].abs().sum())
    off_on_j = (n_unit*d).sum(-1).abs()        # c_i relative to each plane j
    off_on_i = (ni[None,:]*d).sum(-1).abs()     # each c_j relative to plane i
    same = (par <= eps*(1+1e-9)+1e-15) & (off_on_j <= bound) & (off_on_i <= bound)
    return same, bound


def ray_depth_visibility(centres, tangent_u, tangent_v, scales, reflectance, representation_error=None, out_dtype=None):
    """16x16 midpoint mean. Exact predicates on ambiguous float64 evaluations.

    No scene identities or parent-plane labels. Each stored c/u/v/halfwidth is an
    exact binary number; cross(u,v) defines its plane without normalizing/dividing.
    Local tangent support is [-h0,h0) x [-h1,h1), with no support inflation.
    """
    dtype = centres.dtype if out_dtype is None else out_dtype
    c, u, v, s, rho = [a.detach().to(torch.float64) for a in
                       (centres, tangent_u, tangent_v, scales, reflectance)]
    n = torch.linalg.cross(u, v, dim=-1)
    half = math.sqrt(2*math.pi)*s/2
    count = len(c)
    if not count:
        return centres.new_zeros(0), {'samples': 0, 'invalid_source_samples': 0}
    if not bool(torch.isfinite(torch.cat((c,u,v,s),dim=-1)).all()) or bool((s<=0).any()):
        raise ValueError('ray_depth_layers requires finite positive-scale geometry')
    # Product-sum envelopes: |cross(u,v)| <= nab. p's envelope includes
    # source point construction. gamma_128 bounds the longest scalar expression
    # (<= 64 rounded operations plus envelope evaluation); no division by n.ray.
    eps = torch.finfo(torch.float64).eps
    gamma = 128*eps/(1-128*eps)
    nab = torch.stack((u[:,1].abs()*v[:,2].abs()+u[:,2].abs()*v[:,1].abs(),
                       u[:,2].abs()*v[:,0].abs()+u[:,0].abs()*v[:,2].abs(),
                       u[:,0].abs()*v[:,1].abs()+u[:,1].abs()*v[:,0].abs()), -1)
    grid = (torch.arange(16, device=c.device, dtype=torch.float64)+.5)/8-1
    gx, gy = torch.meshgrid(grid,grid,indexing='ij'); gx,gy=gx.flatten(),gy.flatten()
    du = (gx[None,:]*half[:,0,None])[:,:,None]*u[:,None,:]
    dv = (gy[None,:]*half[:,1,None])[:,:,None]*v[:,None,:]
    points = (c[:,None,:]+du+dv).reshape(-1,3)
    penv = (c[:,None,:].abs()+du.abs()+dv.abs()).reshape(-1,3)
    source = torch.arange(count,device=c.device).repeat_interleave(256)
    aa = (n*c).sum(-1)
    aenv = (nab*c.abs()).sum(-1)
    # Lazily transferred exact inputs. CPU fallback is bounded by one render;
    # it does not retain a CUDA allocation or detach any emission parameter path.
    exact = {}; coplanar = {}; exact_calls=0; coplanar_calls=0
    n_unit = n/n.norm(dim=-1,keepdim=True).clamp_min(1e-300)
    rep = None
    if representation_error is not None:
        rep = [torch.as_tensor(a,device=c.device,dtype=torch.float64).reshape(-1) for a in representation_error]
    rep_pairs=0; rep_inexact_pairs=0; max_rep_bound=0.; min_rep_gap=math.inf
    def cell(i):
        if i not in exact:
            cv,uv,vv,hv=[tuple(F(float(x)) for x in a[i].cpu().tolist()) for a in (c,u,v,half)]
            exact[i]=(cv,uv,vv,hv,_cross(uv,vv))
        return exact[i]
    def same_plane(i,j):
        nonlocal coplanar_calls
        key=(i,j)
        if key not in coplanar:
            ci,ui,vi,_,_=cell(i); cj,_,_,_,nj=cell(j)
            coplanar[key]=(_dot(nj,tuple(x-y for x,y in zip(ci,cj)))==0 and _dot(nj,ui)==0 and _dot(nj,vi)==0)
            coplanar_calls+=1
        return coplanar[key]
    def exact_hit(i,j,k):
        nonlocal exact_calls
        exact_calls+=1
        ci,ui,vi,hi,_=cell(i); cj,uj,vj,hj,nj=cell(j)
        ax=F(2*(k//16)+1,16)-1; ay=F(2*(k%16)+1,16)-1
        p=tuple(ci[l]+ax*hi[0]*ui[l]+ay*hi[1]*vi[l] for l in range(3))
        A=_dot(nj,cj); B=_dot(nj,p)
        if not B or A*B<=0:return False,False,False
        q=tuple(A*p[l]/B-cj[l] for l in range(3))
        hit=(-hj[0]<=_dot(q,uj)<hj[0] and -hj[1]<=_dot(q,vj)<hj[1])
        return hit,hit and A==B,hit and (B-A)*B>0
    # Exact-support broad phase only; no quadrature, predicate, or acoustic change.
    # Every rectangle point lies inside centre +/- h0*u +/- h1*v, hence inside
    # radius h0*|u|+h1*|v|. Cone half angle is asin(radius/|centre|).
    cn = c.norm(dim=-1)
    radius = half[:,0]*u.norm(dim=-1) + half[:,1]*v.norm(dim=-1)
    cone = torch.asin((radius/cn.clamp_min(1e-300)).clamp(max=1))
    directions = c/cn[:,None].clamp_min(1e-300)
    weights = torch.zeros(len(points),device=c.device,dtype=torch.float64)
    invalid=0; hidden_count=0; tie_count=0; max_filter=0.
    for start in range(0,len(points),256):
        p=points[start:start+256]; pe=penv[start:start+256]; src=source[start:start+256]
        i0=int(src[0])
        dots=directions@directions[i0]
        angular=cone+cone[i0]
        keep=(dots >= torch.cos(angular.clamp(max=math.pi))-1e-6) | (cn<=radius) | (cn[i0]<=radius[i0])
        keep = keep | (~torch.isfinite(dots)) | (~torch.isfinite(angular)) | (~torch.isfinite(cn)) | (~torch.isfinite(radius))
        if not bool(torch.isfinite(cn[i0]) & torch.isfinite(radius[i0])):
            keep = torch.ones_like(keep)
        keep[i0]=True
        js_keep=torch.nonzero(keep).flatten()
        local_src=int(torch.nonzero(js_keep==i0)[0])
        cj,uj,vj,nj,hj,nabj,aj,aej,rhoj=[x[js_keep] for x in (c,u,v,n,half,nab,aa,aenv,rho)]
        B=p@nj.T; be=pe@nabj.T
        D=(p[:,None,:]-cj[None,:,:])
        # Direct residual avoids subtracting two almost equal plane offsets.
        nearval=(D*nj[None,:,:]).sum(-1)
        de=gamma*(be+aej[None,:])
        sg=torch.where(B>=0,1.,-1.)
        A=aj[None,:].expand_as(B); ae=aej[None,:].expand_as(B)
        # Q = A (p-c) - (B-A)c, divided by B. Tangent coordinates
        # are tested after multiplying by positive |B|, avoiding grazing division.
        qnum=A[:,:,None]*D-nearval[:,:,None]*cj[None,:,:]
        U=(qnum*uj[None,:,:]).sum(-1)*sg
        V=(qnum*vj[None,:,:]).sum(-1)*sg
        HB=hj[None,:,:]*B.abs()[:,:,None]
        ue=gamma*(ae*(pe@uj.abs().T)+(be+2*ae)*(cj.abs()*uj.abs()).sum(-1)[None,:]+hj[None,:,0]*be)
        ve=gamma*(ae*(pe@vj.abs().T)+(be+2*ae)*(cj.abs()*vj.abs()).sum(-1)[None,:]+hj[None,:,1]*be)
        pos=A*sg; dep=nearval*sg
        cover=(B!=0)&(pos>0)&(U>=-HB[:,:,0])&(U<HB[:,:,0])&(V>=-HB[:,:,1])&(V<HB[:,:,1])&(rhoj[None,:]>0)
        # If any necessary inequality is certainly false, no exact work needed.
        possible=(pos>=-gamma*ae)&(U+HB[:,:,0]>=-ue)&(HB[:,:,0]-U>=-ue)&(V+HB[:,:,1]>=-ve)&(HB[:,:,1]-V>=-ve)&(rhoj[None,:]>0)
        uncertain_support=possible & ((B.abs()<=gamma*be)|(pos.abs()<=gamma*ae)|((U+HB[:,:,0]).abs()<=ue)|((HB[:,:,0]-U).abs()<=ue)|((V+HB[:,:,1]).abs()<=ve)|((HB[:,:,1]-V).abs()<=ve))
        near=cover&(dep>de); tie=torch.zeros_like(cover)
        ambiguous_depth=cover & (dep.abs()<=de)
        # Source identity only supplies its own constructed sample, not a semantic
        # equivalence class; all other candidates are tested geometrically.
        row=torch.arange(len(p),device=c.device)
        uncertain_support[row,local_src]=False; ambiguous_depth[row,local_src]=False
        coinc=None
        if rep is not None:
            i0=int(src[0]); assert bool((src==i0).all())
            same,bnd=representation_coincidence(c,n_unit,half,rep[0],rep[1],i0)
            same[i0]=False
            coinc=same[js_keep][None,:].expand_as(cover)
            if bool(same.any()):
                js=torch.nonzero(same).flatten()
                rep_pairs+=int(js.numel())
                offs=(n_unit[js]*(c[js]-c[i0])).sum(-1).abs()
                rep_inexact_pairs+=int((offs>0).sum())
                max_rep_bound=max(max_rep_bound,float(bnd[js].max()))
            nots=~same; nots[i0]=False
            if bool(nots.any()):
                # smallest separation ordered by exact predicates among parallel pairs
                par=torch.linalg.cross(n_unit,n_unit[i0].expand_as(n_unit),dim=-1).norm(dim=-1)<=1e-12
                cand=nots&par
                if bool(cand.any()):
                    g=(n_unit[cand]*(c[cand]-c[i0])).sum(-1).abs()
                    g=g[g>0]
                    if g.numel():min_rep_gap=min(min_rep_gap,float(g.min()))
            # Coincident stored surfaces never occlude each other: covered samples tie.
            tie=cover&coinc; near=near&~coinc; ambiguous_depth=ambiguous_depth&~coinc
            for rr,jj in torch.nonzero(uncertain_support&coinc,as_tuple=False).cpu().tolist():
                h,_,_=exact_hit(int(src[rr]),int(js_keep[jj]),(start+rr)%256); cover[rr,jj]=h; tie[rr,jj]=h
            uncertain_support=uncertain_support&~coinc
        for rr,jj in torch.nonzero(uncertain_support|ambiguous_depth,as_tuple=False).cpu().tolist():
            i=int(src[rr]); k=(start+rr)%256
            if not bool(uncertain_support[rr,jj]) and same_plane(i,int(js_keep[jj])):
                tie[rr,jj]=True; near[rr,jj]=False
            else:
                h,t,ne=exact_hit(i,int(js_keep[jj]),k);cover[rr,jj]=h;tie[rr,jj]=t;near[rr,jj]=ne
        cover[row,local_src]=rho[src]>0; tie[row,local_src]=rho[src]>0; near[row,local_src]=False
        # A source plane through the sonar has no positive-area ray-plane model.
        bad=(aa[src].abs()<=gamma*aenv[src])
        for rr in torch.nonzero(bad,as_tuple=False).flatten().cpu().tolist():
            ci,_,_,_,ni=cell(int(src[rr]));bad[rr]=_dot(ni,ci)==0
        mult=tie.sum(-1); hidden=near.any(-1);ok=(mult>0)&~bad
        invalid+=int((~ok&(rho[src]>0)).sum());hidden_count+=int((hidden&(rho[src]>0)).sum())
        tie_count+=int(((mult>1)&~hidden&(rho[src]>0)).sum())
        weights[start:start+len(p)]=torch.where(ok&~hidden,1/mult.clamp_min(1).double(),0.)
        max_filter=max(max_filter,float(de.max()))
    fraction=weights.reshape(count,256).mean(-1).to(dtype)
    return fraction,dict(samples=len(points),invalid_source_samples=invalid,hidden_source_samples=hidden_count,
        coincident_front_samples=tie_count,eta_m=0.,max_source_depth_tolerance_m=0.,
        max_residual_filter_m=max_filter,exact_point_predicates=exact_calls,exact_plane_pairs=coplanar_calls,
        support='half_open_opaque_area_equivalent_rectangle',quadrature='16x16_midpoint',
        numerical_rule='filtered_homogeneous_exact_371' if rep is None else 'filtered_homogeneous_exact_371+representation_coincidence_409',
        representation_coincident_pairs=rep_pairs,representation_inexact_coincident_pairs=rep_inexact_pairs,
        max_representation_bound_m=max_rep_bound,min_ordered_parallel_gap_m=(None if min_rep_gap==math.inf else min_rep_gap),visibility_boundary_gradient=False,
        ancillary_alpha_depth_available=False,training_validity=False)
