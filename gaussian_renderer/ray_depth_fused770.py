"""770 fused certified pair evaluation for the frozen 371/409 ray-depth visibility rule.

One Triton program lane per quadrature sample walks the sample's 768 angular-cell
candidate list and evaluates, in float64 registers, exactly the 768 per-pair
quantities (B, A, U, V, depth and their 371 rounding envelopes, plus the 409
representation-coincidence rule). Nothing is materialized per pair.

Certification (the kernel never decides an uncertain case):
- support/sign/depth envelopes are DOUBLED (2*gamma) relative to 768; any pair whose
  computed value lies inside a doubled envelope flags its whole sample (a depth tie only
  when the pair is not certified coincident, matching 768, which never depth-orders coincident pairs);
- the 409 coincidence comparisons, which 768 evaluates in plain float64 with no exact
  fallback, flag the sample when any comparison is within a relative 1e-7 of its
  threshold and the pair covers the sample;
- samples outside the cell binning (zero/nonfinite directions) are flagged;
- frames with origin-containing / nonfinite cones (global blockers) never reach here.
Flagged samples are re-evaluated by the unchanged 768 pair code (exact rational
fallback included), so every decision is either certified truth or the 768 result.
The fine cone test uses pad 2e-6 (768: 1e-6), so the evaluated set contains 768's.
All float constants are passed in a float64 tensor (Triton literals are float32).
"""
import math
import torch
import triton
import triton.language as tl

K = 32  # packed blocker table width


@triton.jit
def _fused(P, PE, PD, INV, SRC, NP, PTR, COLS, TAB, CONST,
           MULT, HID, FLAG, DEMAX, NPAIR, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < NP
    g = tl.load(CONST + 0); g2 = tl.load(CONST + 1); one9 = tl.load(CONST + 2)
    t15 = tl.load(CONST + 3); e64 = tl.load(CONST + 4); rel = tl.load(CONST + 5); tiny = tl.load(CONST + 6)
    zero = tl.load(CONST + 7)
    px = tl.load(P + offs * 3 + 0, mask=m, other=0.); py = tl.load(P + offs * 3 + 1, mask=m, other=0.); pz = tl.load(P + offs * 3 + 2, mask=m, other=0.)
    ex = tl.load(PE + offs * 3 + 0, mask=m, other=0.); ey = tl.load(PE + offs * 3 + 1, mask=m, other=0.); ez = tl.load(PE + offs * 3 + 2, mask=m, other=0.)
    dx = tl.load(PD + offs * 3 + 0, mask=m, other=0.); dy = tl.load(PD + offs * 3 + 1, mask=m, other=0.); dz = tl.load(PD + offs * 3 + 2, mask=m, other=0.)
    cell = tl.load(INV + offs, mask=m, other=-1)
    src = tl.load(SRC + offs, mask=m, other=0)
    okc = m & (cell >= 0)
    start = tl.load(PTR + cell, mask=okc, other=0)
    stop = tl.load(PTR + cell + 1, mask=okc, other=0)
    cnt = stop - start
    kmax = tl.max(cnt, axis=0)
    sb = src * 32
    cix = tl.load(TAB + sb + 0, mask=m, other=0.); ciy = tl.load(TAB + sb + 1, mask=m, other=0.); ciz = tl.load(TAB + sb + 2, mask=m, other=0.)
    nix = tl.load(TAB + sb + 25, mask=m, other=0.); niy = tl.load(TAB + sb + 26, mask=m, other=0.); niz = tl.load(TAB + sb + 27, mask=m, other=0.)
    r0i = tl.load(TAB + sb + 28, mask=m, other=0.); r1i = tl.load(TAB + sb + 29, mask=m, other=0.)
    hni = tl.load(TAB + sb + 30, mask=m, other=0.); cai = tl.load(TAB + sb + 31, mask=m, other=0.)
    rhoi = tl.load(TAB + sb + 19, mask=m, other=0.)
    mult = (m & (rhoi > zero)).to(tl.int32)          # source override: tie = rho_i > 0
    hid = offs < 0
    flag = m & (cell < 0)
    demax = tl.zeros([BLOCK], dtype=tl.float64)
    npair = tl.zeros([BLOCK], dtype=tl.int32)
    for k in range(0, kmax):
        act = okc & (k < cnt)
        j = tl.load(COLS + start + k, mask=act, other=0)
        act = act & (j != src)
        jb = j * 32
        drx = tl.load(TAB + jb + 20, mask=act, other=0.); dry = tl.load(TAB + jb + 21, mask=act, other=0.); drz = tl.load(TAB + jb + 22, mask=act, other=0.)
        csl = tl.load(TAB + jb + 23, mask=act, other=0.); full = tl.load(TAB + jb + 24, mask=act, other=0.)
        act = act & (((dx * drx + dy * dry + dz * drz) >= csl) | (full > zero))
        npair += act.to(tl.int32)
        cx = tl.load(TAB + jb + 0, mask=act, other=0.); cy = tl.load(TAB + jb + 1, mask=act, other=0.); cz = tl.load(TAB + jb + 2, mask=act, other=0.)
        ux = tl.load(TAB + jb + 3, mask=act, other=0.); uy = tl.load(TAB + jb + 4, mask=act, other=0.); uz = tl.load(TAB + jb + 5, mask=act, other=0.)
        vx = tl.load(TAB + jb + 6, mask=act, other=0.); vy = tl.load(TAB + jb + 7, mask=act, other=0.); vz = tl.load(TAB + jb + 8, mask=act, other=0.)
        nx = tl.load(TAB + jb + 9, mask=act, other=0.); ny = tl.load(TAB + jb + 10, mask=act, other=0.); nz = tl.load(TAB + jb + 11, mask=act, other=0.)
        h0 = tl.load(TAB + jb + 12, mask=act, other=0.); h1 = tl.load(TAB + jb + 13, mask=act, other=0.)
        bx = tl.load(TAB + jb + 14, mask=act, other=0.); by = tl.load(TAB + jb + 15, mask=act, other=0.); bz = tl.load(TAB + jb + 16, mask=act, other=0.)
        A = tl.load(TAB + jb + 17, mask=act, other=0.); ae = tl.load(TAB + jb + 18, mask=act, other=0.)
        rhoj = tl.load(TAB + jb + 19, mask=act, other=0.)
        B = px * nx + py * ny + pz * nz
        be = ex * bx + ey * by + ez * bz
        Dx = px - cx; Dy = py - cy; Dz = pz - cz
        nearval = Dx * nx + Dy * ny + Dz * nz
        de = g * (be + ae)
        sg = tl.where(B >= zero, 1.0 + zero, -1.0 + zero)
        qx = A * Dx - nearval * cx; qy = A * Dy - nearval * cy; qz = A * Dz - nearval * cz
        U = (qx * ux + qy * uy + qz * uz) * sg
        V = (qx * vx + qy * vy + qz * vz) * sg
        aB = tl.abs(B)
        HB0 = h0 * aB; HB1 = h1 * aB
        acu = tl.abs(cx) * tl.abs(ux) + tl.abs(cy) * tl.abs(uy) + tl.abs(cz) * tl.abs(uz)
        acv = tl.abs(cx) * tl.abs(vx) + tl.abs(cy) * tl.abs(vy) + tl.abs(cz) * tl.abs(vz)
        peu = ex * tl.abs(ux) + ey * tl.abs(uy) + ez * tl.abs(uz)
        pev = ex * tl.abs(vx) + ey * tl.abs(vy) + ez * tl.abs(vz)
        ue2 = g2 * (ae * peu + (be + 2.0 * ae) * acu + h0 * be)
        ve2 = g2 * (ae * pev + (be + 2.0 * ae) * acv + h1 * be)
        pos = A * sg; dep = nearval * sg
        live = act & (rhoj > zero)
        possible2 = live & (pos >= -g2 * ae) & (U + HB0 >= -ue2) & (HB0 - U >= -ue2) & (V + HB1 >= -ve2) & (HB1 - V >= -ve2)
        unc2 = possible2 & ((aB <= g2 * be) | (tl.abs(pos) <= g2 * ae) | (tl.abs(U + HB0) <= ue2) | (tl.abs(HB0 - U) <= ue2)
                            | (tl.abs(V + HB1) <= ve2) | (tl.abs(HB1 - V) <= ve2))
        cover = live & (B != zero) & (pos > zero) & (U >= -HB0) & (U < HB0) & (V >= -HB1) & (V < HB1) & (~unc2)
        amb2 = cover & (tl.abs(dep) <= 2.0 * de)
        # 409 representation coincidence (same formula as 768), margin-checked.
        ddx = cx - cix; ddy = cy - ciy; ddz = cz - ciz
        njx = tl.load(TAB + jb + 25, mask=cover, other=0.); njy = tl.load(TAB + jb + 26, mask=cover, other=0.); njz = tl.load(TAB + jb + 27, mask=cover, other=0.)
        r0j = tl.load(TAB + jb + 28, mask=cover, other=0.); r1j = tl.load(TAB + jb + 29, mask=cover, other=0.)
        hnj = tl.load(TAB + jb + 30, mask=cover, other=0.); caj = tl.load(TAB + jb + 31, mask=cover, other=0.)
        epsd = r1j + r1i
        crx = njy * niz - njz * niy; cry = njz * nix - njx * niz; crz = njx * niy - njy * nix
        par = tl.sqrt(crx * crx + cry * cry + crz * crz)
        lever = tl.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) + tl.maximum(hnj, hni)
        bound = (r0j + r0i + epsd * lever) * one9 + e64 * (caj + cai)
        offj = tl.abs(njx * ddx + njy * ddy + njz * ddz); offi = tl.abs(nix * ddx + niy * ddy + niz * ddz)
        tpar = epsd * one9 + t15
        coinc = (par <= tpar) & (offj <= bound) & (offi <= bound)
        border = (tl.abs(par - tpar) <= rel * tpar + tiny) | (tl.abs(offj - bound) <= rel * bound + tiny) | (tl.abs(offi - bound) <= rel * bound + tiny)
        flag = flag | unc2 | (cover & border) | (amb2 & (~coinc))
        mult += (cover & coinc).to(tl.int32)
        hid = hid | (cover & (~coinc) & (dep > de))
        demax = tl.maximum(demax, tl.where(act, de, zero))
    tl.store(MULT + offs, mult, mask=m)
    tl.store(HID + offs, hid.to(tl.int8), mask=m)
    tl.store(FLAG + offs, flag.to(tl.int8), mask=m)
    tl.store(DEMAX + offs, demax, mask=m)
    tl.store(NPAIR + offs, npair, mask=m)


@torch.no_grad()
def fused_visibility(points, penv, source, c, u, v, n, half, nab, aa, aenv, rho, directions, cone,
                     n_unit, rep, csr, gamma, pad=2e-6, block=None, warps=None):
    import os
    block = block or int(os.environ.get('FUSED770_BLOCK', '128')); warps = warps or int(os.environ.get('FUSED770_WARPS', '4'))
    """Returns (multiplicity long, hidden bool, flag bool, max_filter float, pairs int)."""
    dev = points.device; NP = len(points)
    coslim = torch.cos((cone + pad).clamp(max=math.pi)) - pad
    full = ((cone + pad) >= math.pi).double()
    hn = half.norm(dim=-1); cabs = c.abs().sum(-1)
    tab = torch.cat([c, u, v, n, half, nab, aa[:, None], aenv[:, None], rho[:, None], directions,
                     coslim[:, None], full[:, None], n_unit, rep[0][:, None], rep[1][:, None], hn[:, None], cabs[:, None]], 1)
    assert tab.shape[1] == K and tab.dtype == torch.float64
    tab = tab.contiguous()
    eps = torch.finfo(torch.float64).eps
    const = torch.tensor([gamma, 2 * gamma, 1 + 1e-9, 1e-15, 64 * eps, 1e-7, 1e-300, 0.0], dtype=torch.float64, device=dev)
    mult = torch.empty(NP, dtype=torch.int32, device=dev); hid = torch.empty(NP, dtype=torch.int8, device=dev)
    flag = torch.empty(NP, dtype=torch.int8, device=dev); demax = torch.empty(NP, dtype=torch.float64, device=dev)
    npair = torch.empty(NP, dtype=torch.int32, device=dev)
    _fused[(triton.cdiv(NP, block),)](points.contiguous(), penv.contiguous(), csr['pdir'].contiguous(),
                                     csr['inv_full'].contiguous(), source.contiguous(), NP,
                                     csr['ptr'].contiguous(), csr['cols'].contiguous(), tab, const,
                                     mult, hid, flag, demax, npair, BLOCK=block, num_warps=warps)
    # Self pair de for the diagnostic maximum (path dependent, as in 768).
    selfde = gamma * ((penv * nab[source]).sum(-1) + aenv[source])
    mf = float(torch.maximum(demax, selfde).max()) if NP else 0.
    return mult.long(), hid.bool(), flag.bool(), mf, int(npair.sum()) + NP
