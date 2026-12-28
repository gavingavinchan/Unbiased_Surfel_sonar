"""Opaque cell-average visibility, revision 371 rule; 768 exact batched broad phase; 770 fused kernel.

The stored decoded geometry is the material definition. Floating evaluation errors
trigger exact rational predicates, never a physical coincidence tolerance. See
SONAR_RAY_DEPTH_371.md. Visibility is discrete and has no boundary derivative.
"""
import math
import os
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


def _rechunk(gen, size):
    for ps, pj in gen:
        for a in range(0, len(ps), size):
            yield ps[a:a+size], pj[a:a+size]


def _cone_bounds(c, u, v, half):
    """Enclosing-sphere cone of each stored rectangle, as in 765 (exact support)."""
    cn = c.norm(dim=-1)
    radius = half[:,0]*u.norm(dim=-1) + half[:,1]*v.norm(dim=-1)
    cone = torch.asin((radius/cn.clamp_min(1e-300)).clamp(max=1))
    directions = c/cn[:,None].clamp_min(1e-300)
    glob = (cn <= radius) | ~torch.isfinite(cn) | ~torch.isfinite(radius) | ~torch.isfinite(cone) | ~torch.isfinite(directions).all(-1)
    return directions, cone, glob


def _sample_candidates(points, source, directions, cone, glob, rho, cell_rad, pad=1e-6):
    """768 exact angular broad phase. Returns candidate (sample, blocker) pairs.

    A blocker j can cover sample p only if the ray through p meets rectangle j at
    q=(A/B)p with A/B>0, so dir(p)=dir(q) lies inside j's enclosing cone whenever
    j's sphere excludes the origin. Cells only FILTER: a blocker is listed in a
    cell when angle(cell centre, c_j) <= cone_j + cell radius (+pad), cell radius
    bounded by (d_az+d_el)/2 >= true angular radius; then every retained pair is
    re-tested against the sample's own direction (+pad) and passed to the
    unchanged predicates. Spheres containing the origin, nonfinite bounds and
    zero-length sample directions are candidates for every sample. Blockers with
    rho<=0 can never cover (cover requires rho_j>0) and are dropped; the source
    itself is always appended.
    """
    dev = points.device; P = len(points)
    pn = points.norm(dim=-1)
    pdir = points/pn[:,None].clamp_min(1e-300)
    pglob = ~(pn > 0) | ~torch.isfinite(pdir).all(-1)
    # Local spherical frame with its poles orthogonal to the mean direction.
    m = directions[~glob].mean(0) if bool((~glob).any()) else torch.tensor([1.,0.,0.],device=dev,dtype=torch.float64)
    m = m/m.norm().clamp_min(1e-300)
    if not bool(torch.isfinite(m).all()) or float(m.norm()) < .5:
        m = torch.tensor([1.,0.,0.],device=dev,dtype=torch.float64)
    a = torch.tensor([0.,0.,1.],device=dev,dtype=torch.float64)
    if abs(float(m@a)) > .9: a = torch.tensor([0.,1.,0.],device=dev,dtype=torch.float64)
    e1 = torch.linalg.cross(a, m); e1 = e1/e1.norm(); e2 = torch.linalg.cross(m, e1)
    def azel(d):
        return torch.atan2(d@e1, d@m), torch.asin((d@e2).clamp(-1,1))
    paz, pel = azel(pdir)
    ok = ~pglob
    naz = max(1, int(math.ceil(2*math.pi/cell_rad))); nel = max(1, int(math.ceil(math.pi/cell_rad)))
    daz = 2*math.pi/naz; delv = math.pi/nel
    ia = ((paz+math.pi)/daz).floor().clamp(0,naz-1).long(); ie = ((pel+math.pi/2)/delv).floor().clamp(0,nel-1).long()
    cell = ia*nel+ie
    occ, inv = torch.unique(cell[ok], return_inverse=True)
    # Cell centres and conservative angular radius bound.
    caz = (occ//nel).double()*daz - math.pi + daz/2; cel = (occ%nel).double()*delv - math.pi/2 + delv/2
    ccen = (torch.cos(cel)[:,None]*(torch.cos(caz)[:,None]*m + torch.sin(caz)[:,None]*e1) + torch.sin(cel)[:,None]*e2)
    crad = (daz+delv)/2
    live = (rho > 0)
    loc = torch.nonzero(live & ~glob).flatten()
    gl = torch.nonzero(live & glob).flatten()
    # Cell -> blocker incidence, chunked over blockers.
    rows=[]; cols=[]
    thr = torch.cos((cone[loc]+crad+pad).clamp(max=math.pi)) - pad
    full = (cone[loc]+crad+pad) >= math.pi
    bc = max(64, min(4096, int(5e7 // max(1, len(occ)))))   # bound the cell x blocker block (770)
    for s0 in range(0, len(loc), bc):
        d = ccen @ directions[loc[s0:s0+bc]].T
        hit = (d >= thr[None,s0:s0+bc]) | full[None,s0:s0+bc]
        r, cidx = torch.nonzero(hit, as_tuple=True); rows.append(r); cols.append(loc[s0+cidx])
    rows = torch.cat(rows) if rows else torch.zeros(0,dtype=torch.long,device=dev)
    cols = torch.cat(cols) if cols else torch.zeros(0,dtype=torch.long,device=dev)
    order = torch.argsort(rows, stable=True); rows=rows[order]; cols=cols[order]
    cnt = torch.bincount(rows, minlength=len(occ)); ptr = torch.zeros(len(occ)+1,dtype=torch.long,device=dev); ptr[1:] = cnt.cumsum(0)
    stats = dict(cells=int(len(occ)), cell_rad=float(cell_rad), global_blockers=int(len(gl)), global_samples=int(pglob.sum()))
    inv_full = torch.full((P,), -1, dtype=torch.long, device=dev); inv_full[ok] = inv
    lj = torch.nonzero(live & ~glob).flatten()
    NB = int(len(directions))+1
    def chunks(sample_chunk, samples=None):
        total = P if samples is None else len(samples)
        for s0 in range(0, total, sample_chunk):
            sl = (torch.arange(s0, min(P, s0+sample_chunk), device=dev) if samples is None
                  else samples[s0:s0+sample_chunk])
            okc = ok[sl]; so = sl[okc]; ic = inv_full[so]
            per = cnt[ic]
            ps = so.repeat_interleave(per)
            base = ptr[ic].repeat_interleave(per)
            off = torch.arange(len(ps),device=dev) - (per.cumsum(0)-per).repeat_interleave(per)
            pj = cols[base+off]
            keep = (pdir[ps]*directions[pj]).sum(-1) >= torch.cos((cone[pj]+pad).clamp(max=math.pi)) - pad
            keep |= (cone[pj]+pad) >= math.pi
            ps = ps[keep]; pj = pj[keep]
            es=[ps]; ej=[pj]
            if len(gl):
                es.append(sl.repeat_interleave(len(gl))); ej.append(gl.repeat(len(sl)))
            bad = sl[~okc]
            if len(bad):
                es.append(bad.repeat_interleave(len(lj))); ej.append(lj.repeat(len(bad)))
            es.append(sl); ej.append(source[sl])
            key = torch.unique(torch.cat(es)*NB+torch.cat(ej))
            yield key//NB, key%NB
    chunks.csr = dict(ptr=ptr, cols=cols, cnt=cnt, inv_full=inv_full, ok=ok, pdir=pdir, global_list=gl)
    return chunks, stats


def ray_depth_visibility(centres, tangent_u, tangent_v, scales, reflectance, representation_error=None, out_dtype=None,
                         return_decisions=False, cell_deg=None, pair_chunk=1_500_000, sample_chunk=65536, full_diagnostics=None,
                         kernel=None):
    """768 exact broad-phase evaluation of the frozen 371/409 rule.

    Same quadrature, support, float64 filters, exact rational fallback, source
    override and representation coincidence as ray_depth_serial_765.py; only the
    set of (sample, blocker) pairs evaluated is reduced by an exact conservative
    angular test, and pairs are evaluated in large batches instead of per source.
    Decisions are path-independent because every floating classification is
    either outside its proven error envelope or re-decided exactly.
    """
    dtype = centres.dtype if out_dtype is None else out_dtype
    c, u, v, s, rho = [a.detach().to(torch.float64) for a in
                       (centres, tangent_u, tangent_v, scales, reflectance)]
    rho = rho.reshape(-1)
    n = torch.linalg.cross(u, v, dim=-1)
    half = math.sqrt(2*math.pi)*s/2
    count = len(c)
    if not count:
        return centres.new_zeros(0), {'samples': 0, 'invalid_source_samples': 0}
    if not bool(torch.isfinite(torch.cat((c,u,v,s),dim=-1)).all()) or bool((s<=0).any()):
        raise ValueError('ray_depth_layers requires finite positive-scale geometry')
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
    exact = {}; coplanar = {}; exact_calls=0; coplanar_calls=0
    n_unit = n/n.norm(dim=-1,keepdim=True).clamp_min(1e-300)
    rep = None
    if representation_error is not None:
        rep = [torch.as_tensor(a,device=c.device,dtype=torch.float64).reshape(-1) for a in representation_error]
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
    if kernel is None:
        kernel = os.environ.get('SONAR_VISIBILITY_KERNEL', 'fused770').strip().lower()
    if kernel not in ('fused770', '768'):
        raise ValueError(f'unknown visibility kernel {kernel!r}')
    if kernel == 'fused770' and not (c.is_cuda and rep is not None):
        kernel = '768'   # fused path covers the shared64_409 CUDA case
    if cell_deg is None:
        cell_deg = 0.1 if kernel == 'fused770' else 0.5   # cells only filter candidates
    directions, cone, glob = _cone_bounds(c, u, v, half)
    chunks, bstats = _sample_candidates(points, source, directions, cone, glob, rho, math.radians(cell_deg))
    n_pairs = 0
    if rep is not None:
        hn = half.norm(dim=-1); cabs = c.abs().sum(-1)
    NP = len(points)
    mult = torch.zeros(NP, device=c.device, dtype=torch.long)
    hidden = torch.zeros(NP, device=c.device, dtype=torch.bool)
    max_filter = 0.
    if kernel == 'fused770' and len(chunks.csr['global_list']):
        kernel = '768'   # origin-containing/nonfinite cones: unchanged 768 evaluation
    fallback_samples = None
    if kernel == 'fused770':
        # 770: fused certified evaluation of every (sample, cell-candidate) pair in registers.
        # Samples whose pairs are not all certified (doubled 371 envelopes, coincidence-bound
        # margins, nonbinned samples) are re-evaluated below by the unchanged 768 pair code.
        from .ray_depth_fused770 import fused_visibility
        mult, hidden, flag, max_filter, n_pairs = fused_visibility(
            points, penv, source, c, u, v, n, half, nab, aa, aenv, rho, directions, cone,
            n_unit, rep, chunks.csr, gamma)
        fallback_samples = torch.nonzero(flag).flatten()
        mult[fallback_samples] = 0; hidden[fallback_samples] = False
        pair_source = chunks(sample_chunk, fallback_samples) if len(fallback_samples) else iter(())
    else:
        pair_source = chunks(sample_chunk)
    for sI, jI in _rechunk(pair_source, pair_chunk):
        n_pairs += len(sI); iI = source[sI]
        p = points[sI]; pe = penv[sI]
        cj,uj,vj,nj,hj,nabj,aj,aej,rhoj = [x[jI] for x in (c,u,v,n,half,nab,aa,aenv,rho)]
        B = (p*nj).sum(-1); be = (pe*nabj).sum(-1)
        D = p-cj
        nearval = (D*nj).sum(-1)
        de = gamma*(be+aej)
        sg = torch.where(B>=0,1.,-1.)
        A = aj; ae = aej
        qnum = A[:,None]*D-nearval[:,None]*cj
        U = (qnum*uj).sum(-1)*sg
        V = (qnum*vj).sum(-1)*sg
        HB = hj*B.abs()[:,None]
        ue = gamma*(ae*(pe*uj.abs()).sum(-1)+(be+2*ae)*(cj.abs()*uj.abs()).sum(-1)+hj[:,0]*be)
        ve = gamma*(ae*(pe*vj.abs()).sum(-1)+(be+2*ae)*(cj.abs()*vj.abs()).sum(-1)+hj[:,1]*be)
        pos = A*sg; dep = nearval*sg
        cover = (B!=0)&(pos>0)&(U>=-HB[:,0])&(U<HB[:,0])&(V>=-HB[:,1])&(V<HB[:,1])&(rhoj>0)
        possible = (pos>=-gamma*ae)&(U+HB[:,0]>=-ue)&(HB[:,0]-U>=-ue)&(V+HB[:,1]>=-ve)&(HB[:,1]-V>=-ve)&(rhoj>0)
        uncertain_support = possible & ((B.abs()<=gamma*be)|(pos.abs()<=gamma*ae)|((U+HB[:,0]).abs()<=ue)|((HB[:,0]-U).abs()<=ue)|((V+HB[:,1]).abs()<=ve)|((HB[:,1]-V).abs()<=ve))
        near = cover&(dep>de); tie = torch.zeros_like(cover)
        ambiguous_depth = cover&(dep.abs()<=de)
        selfp = (jI==iI)
        uncertain_support &= ~selfp; ambiguous_depth &= ~selfp
        if rep is not None:
            ci = c[iI]; d = cj-ci; ni = n_unit[iI]; nuj = n_unit[jI]
            epsd = rep[1][jI]+rep[1][iI]
            par = torch.linalg.cross(nuj, ni, dim=-1).norm(dim=-1)
            lever = d.norm(dim=-1)+torch.maximum(hn[jI], hn[iI])
            bound = rep[0][jI]+rep[0][iI]+epsd*lever
            bound = bound*(1+1e-9)+64*eps*(cabs[jI]+cabs[iI])
            off_on_j = (nuj*d).sum(-1).abs(); off_on_i = (ni*d).sum(-1).abs()
            coinc = (par<=epsd*(1+1e-9)+1e-15)&(off_on_j<=bound)&(off_on_i<=bound)&~selfp
            tie = cover&coinc; near = near&~coinc; ambiguous_depth = ambiguous_depth&~coinc
            for rr in torch.nonzero(uncertain_support&coinc).flatten().cpu().tolist():
                h,_,_ = exact_hit(int(iI[rr]),int(jI[rr]),int(sI[rr])%256); cover[rr]=h; tie[rr]=h
            uncertain_support = uncertain_support&~coinc
        for rr in torch.nonzero(uncertain_support|ambiguous_depth).flatten().cpu().tolist():
            i = int(iI[rr]); jj = int(jI[rr]); k = int(sI[rr])%256
            if not bool(uncertain_support[rr]) and same_plane(i,jj):
                tie[rr]=True; near[rr]=False
            else:
                h,t,ne = exact_hit(i,jj,k); cover[rr]=h; tie[rr]=t; near[rr]=ne
        srho = rho[iI]>0
        cover = torch.where(selfp, srho, cover); tie = torch.where(selfp, srho, tie); near = near&~selfp
        mult.index_add_(0, sI, tie.long())
        hidden.index_fill_(0, sI[near], True)
        if len(de): max_filter = max(max_filter, float(de.max()))
    src = source
    bad = (aa[src].abs()<=gamma*aenv[src])
    for rr in torch.nonzero(bad,as_tuple=False).flatten().cpu().tolist():
        ci,_,_,_,ni = cell(int(src[rr])); bad[rr] = _dot(ni,ci)==0
    srcrho = rho[src]>0
    ok = (mult>0)&~bad
    weights = torch.where(ok&~hidden, 1/mult.clamp_min(1).double(), 0.)
    invalid = int((~ok&srcrho).sum()); hidden_count = int((hidden&srcrho).sum())
    tie_count = int(((mult>1)&~hidden&srcrho).sum())
    fraction = weights.reshape(count,256).mean(-1).to(dtype)
    info = dict(samples=len(points),invalid_source_samples=invalid,hidden_source_samples=hidden_count,
        coincident_front_samples=tie_count,eta_m=0.,max_source_depth_tolerance_m=0.,
        max_residual_filter_m=max_filter,exact_point_predicates=exact_calls,exact_plane_pairs=coplanar_calls,
        support='half_open_opaque_area_equivalent_rectangle',quadrature='16x16_midpoint',
        numerical_rule='filtered_homogeneous_exact_371' if rep is None else 'filtered_homogeneous_exact_371+representation_coincidence_409',
        visibility_boundary_gradient=False, ancillary_alpha_depth_available=False,training_validity=False,
        broad_phase='768_exact_angular_cells', visibility_kernel=kernel,
        fallback_samples=(None if fallback_samples is None else int(len(fallback_samples))), candidate_pairs=int(n_pairs), path_dependent_fields=['max_residual_filter_m','exact_point_predicates','exact_plane_pairs','candidate_pairs','fallback_samples','visibility_kernel'], **bstats)
    if rep is None:
        info.update(representation_coincident_pairs=0,representation_inexact_coincident_pairs=0,max_representation_bound_m=0.,min_ordered_parallel_gap_m=None)
    elif full_diagnostics is None and os.environ.get('SONAR_VISIBILITY_DIAGNOSTICS', 'auto').strip().lower() == 'off':
        info.update(representation_statistics='skipped: SONAR_VISIBILITY_DIAGNOSTICS=off (diagnostic only; decisions unaffected)')
    elif full_diagnostics or (full_diagnostics is None and count <= 2048):
        info.update(_representation_stats(c, n_unit, half, rep))
    else:
        info.update(representation_statistics='skipped above 2048 patches (diagnostic only, O(N) per-source loop; full_diagnostics=True reproduces serial values)')
    if return_decisions:
        info['decisions'] = dict(hidden=hidden, multiplicity=mult, ok=ok, bad=bad)
    return fraction, info


@torch.no_grad()
def _representation_stats(c, n_unit, half, rep, chunk=64):
    """All-pairs diagnostics identical to the serial per-source statistics."""
    rep_pairs=0; rep_inexact=0; max_bound=0.; min_gap=math.inf
    for i0 in range(len(c)):
        same,bnd = representation_coincidence(c,n_unit,half,rep[0],rep[1],i0)
        same[i0]=False
        if bool(same.any()):
            js=torch.nonzero(same).flatten(); rep_pairs+=int(js.numel())
            offs=(n_unit[js]*(c[js]-c[i0])).sum(-1).abs(); rep_inexact+=int((offs>0).sum())
            max_bound=max(max_bound,float(bnd[js].max()))
        nots=~same; nots[i0]=False
        if bool(nots.any()):
            par=torch.linalg.cross(n_unit,n_unit[i0].expand_as(n_unit),dim=-1).norm(dim=-1)<=1e-12
            cand=nots&par
            if bool(cand.any()):
                g=(n_unit[cand]*(c[cand]-c[i0])).sum(-1).abs(); g=g[g>0]
                if g.numel(): min_gap=min(min_gap,float(g.min()))
    return dict(representation_coincident_pairs=rep_pairs,representation_inexact_coincident_pairs=rep_inexact,
        max_representation_bound_m=max_bound,min_ordered_parallel_gap_m=(None if min_gap==math.inf else min_gap))
