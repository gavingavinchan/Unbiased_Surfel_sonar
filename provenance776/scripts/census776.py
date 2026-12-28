"""776 CPU census (sealed rules configs/seal776.json). usage: census776.py [workers=4] [only=world_dive_h ...]
Per half: empty-water threshold, positive/negative residual census, class attribution of each pixel's elevation arc, rot45 null.
-> outputs/census/<world>_<dive>_<h>.json"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
import sys, json, time
from pathlib import Path
import numpy as np
E = Path(__file__).resolve().parents[1]; R = E.parents[1]
sys.path.insert(0, str(R / 'data/real_pipe_table_v1')); import pipe_table as PT
SEAL = json.loads((E / 'configs/seal776.json').read_text())
GEO = json.loads((R / 'data/cube_attachments_sim_v1/geometry.json').read_text())
RJ, RP, RB, RC = .015975 + .030, .01065 + .030, .0146 + .030, .002 + .030
TYPES = ['top_corner', 'bottom_corner', 'pipe', 'ball', 'cord']; COMPACT = {'top_corner', 'bottom_corner', 'ball', 'cord'}
SHELLS = [.010, .030, .060]


def geometry(rot_deg=0.):
    pipes = [(n, np.asarray(a, float), np.asarray(b, float)) for n, _, a, b in PT.PIPES]
    cn = {}
    for n, a, b in pipes:
        for p in (a, b): cn[tuple(np.round(p, 6))] = p
    corners = sorted(cn.values(), key=lambda p: (-p[2], p[0], p[1]))
    cen = np.mean(corners, 0); c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]); f = lambda p: (np.asarray(p, float) - cen) @ Rz.T + cen
    cname = lambda p: ('top ' if p[2] > 0 else 'bottom ') + ('P' if p[0] > 0 else 'M') + ('P' if p[1] > 0 else 'M')
    G = dict(corners=[(cname(p), f(p)) for p in corners], pipes=[(n, f(a), f(b)) for n, a, b in pipes],
             balls=[(k, f(v)) for k, v in GEO['balls'].items()],
             cords=[(k, i, f(v[i]), f(v[i + 1])) for k, v in GEO['cords'].items() for i in range(len(v) - 1)])
    return G


def segdist(X, a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    d = b - a; t = np.clip(((X - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(X - (a + t[..., None] * d), axis=-1)


def arcs(c2w, az, rg, rows, el_up):
    el = -np.radians(el_up)   # renderer elevation (+down)
    A, Rr, L = np.meshgrid(az, rg[rows], el, indexing='xy')   # shape (nrow, 256, nel)
    v = np.stack([-Rr * np.sin(A) * np.cos(L), Rr * np.sin(L), Rr * np.cos(A) * np.cos(L)], -1)
    return (v @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)


def attribute(X, G, real):
    """X (nrow,256,nel,3) -> per-pixel masks"""
    sh = X.shape[:2]
    cd = np.stack([np.linalg.norm(X - p.astype(np.float32), axis=-1) for _, p in G['corners']], 0)            # (8,nrow,256,nel)
    incz = (cd <= RJ).any(0)
    corner_hit = (cd <= RJ).any(-1)                                                         # (8,nrow,256)
    pipe_d = np.stack([segdist(X, a, b) for _, a, b in G['pipes']], 0) - .01065              # skin distance
    pipe_d = np.where(incz[None], np.inf, pipe_d)
    pipe_min = pipe_d.min(-1)                                                               # (12,nrow,256)
    pipe_hit = pipe_min <= .030
    out = dict(corner=corner_hit, pipe=pipe_hit, pipe_min=pipe_min.min(0))
    if real:
        out['ball'] = np.stack([(np.linalg.norm(X - p, axis=-1) <= RB).any(-1) for _, p in G['balls']], 0)
        cords = sorted(set(k for k, *_ in G['cords']))
        out['cord'] = np.stack([np.any([(segdist(X, a, b) <= RC).any(-1) for k2, _, a, b in G['cords'] if k2 == k], 0) for k in cords], 0)
    T = np.zeros(sh, np.uint8)
    top = np.array([n.startswith('top') for n, _ in G['corners']])
    T |= corner_hit[top].any(0).astype(np.uint8) << 0; T |= corner_hit[~top].any(0).astype(np.uint8) << 1; T |= pipe_hit.any(0).astype(np.uint8) << 2
    if real: T |= out['ball'].any(0).astype(np.uint8) << 3; T |= out['cord'].any(0).astype(np.uint8) << 4
    out['types'] = T
    return out


def occupied(X, G):
    """empty-water test: any arc sample within 0.10 m of any cube axis segment, corner, ball or cord"""
    m = np.zeros(X.shape[:2], bool)
    for _, a, b in G['pipes']: m |= (segdist(X, a, b) <= .10).any(-1)
    for _, p in G['corners'] + G['balls']: m |= (np.linalg.norm(X - p, axis=-1) <= .10).any(-1)
    for _, _, a, b in G['cords']: m |= (segdist(X, a, b) <= .10).any(-1)
    return m


def run(tag):
    t0 = time.time(); world, dive, h = tag.split('_'); real = world == 'real'
    z = np.load(E / f'outputs/frames/{tag}.npz'); Y = z['target'].astype(np.float32); P = z['pred'].astype(np.float32); C = z['c2w']; az = z['az']; rg = z['rng']
    Rsd = Y - P; n = len(Y)
    G0 = geometry(0.); GN = geometry(45.)
    el_c = np.arange(-25.5, 10.5 + 1e-9, 1.0); el_e = np.arange(-30., 30. + 1e-9, 1.0)
    assert len(el_c) == 37
    # rows that can reach any geometry (+0.10 m) for actual or null: sphere bound around the cube centre
    rad = max(max(np.linalg.norm(p) for _, p in G['corners']) for G in (G0, GN)) + .12
    # pass 1: empty-water threshold
    emp = []
    rowsets = []
    for j in range(n):
        p = C[j, :3, 3]; dc = np.linalg.norm(p); rows = np.flatnonzero(np.abs(rg - dc) <= rad); rowsets.append(rows)
        occ = np.zeros((200, 256), bool)
        if len(rows): occ[rows] = occupied(arcs(C[j], az, rg, rows, el_e), G0)
        emp.append(Y[j][~occ])
    emp = np.concatenate(emp); thr = float(np.quantile(emp, .99))
    res = dict(tag=tag, frames=n, threshold=thr, empty_pixels=int(len(emp)), empty_share=float(len(emp) / (n * 51200)))
    for gname, G in (('actual', G0), ('null45', GN)):
        acc = {}
        def add(key, v): acc[key] = acc.get(key, 0.) + float(v)
        names = dict(corner=[c for c, _ in G['corners']], pipe=[p for p, _, _ in G['pipes']])
        if real: names['ball'] = [b for b, _ in G['balls']]; names['cord'] = sorted(set(k for k, *_ in G['cords']))
        for j in range(n):
            rows = rowsets[j]; T = np.zeros((200, 256), np.uint8); inst = {k: np.zeros((len(v), 200, 256), bool) for k, v in names.items()}
            pmin = np.full((200, 256), np.inf)
            if len(rows):
                o = attribute(arcs(C[j], az, rg, rows, el_c), G, real); T[rows] = o['types']; pmin[rows] = o['pipe_min']
                for k in names: inst[k][:, rows] = o[k]
            nt = np.zeros_like(T, dtype=np.int8)
            for b in range(5): nt += (T >> b) & 1
            # opportunity over all pixels
            add('opp|all', T.size); add('opp|none', (nt == 0).sum()); add('opp|ambiguous', (nt >= 2).sum())
            for b, t in enumerate(TYPES): add(f'opp|any|{t}', ((T >> b) & 1).sum()); add(f'opp|unamb|{t}', (T == (1 << b)).sum())
            ty = Y[j] ** 2   # alignment sanity only (target energy per class), not a decision input
            add('tgt|e2|total', ty.sum()); add('tgt|e2|none', ty[nt == 0].sum())
            for b, t in enumerate(TYPES): add(f'tgt|e2|any|{t}', ty[((T >> b) & 1) == 1].sum())
            for sign in ('pos', 'neg'):
                r = Rsd[j] if sign == 'pos' else -Rsd[j]; m = r > thr; e2 = np.where(m, r * r, 0.); e1 = np.where(m, r, 0.)
                for en, e in (('e2', e2), ('e1', e1)):
                    add(f'{sign}|{en}|total', e.sum()); add(f'{sign}|{en}|none', e[nt == 0].sum()); add(f'{sign}|{en}|ambiguous', e[nt >= 2].sum())
                    add(f'{sign}|{en}|ambiguous_compact_only', e[(nt >= 2) & ((T & 0b100) == 0)].sum())
                    for b, t in enumerate(TYPES):
                        add(f'{sign}|{en}|any|{t}', e[((T >> b) & 1) == 1].sum()); add(f'{sign}|{en}|unamb|{t}', e[T == (1 << b)].sum())
                add(f'{sign}|count|total', m.sum()); add(f'{sign}|count|none', (m & (nt == 0)).sum())
                for b, t in enumerate(TYPES): add(f'{sign}|count|any|{t}', (m & (((T >> b) & 1) == 1)).sum()); add(f'{sign}|count|unamb|{t}', (m & (T == (1 << b))).sum())
                for s in SHELLS: add(f'{sign}|e2|pipeshell|{int(s * 1000)}', e2[pmin <= s].sum()); add(f'{sign}|e2|pipeshell_unamb|{int(s * 1000)}', e2[(pmin <= s) & ((T & 0b11) == 0) & ((T >> 3) == 0)].sum())
                for k, nl in names.items():
                    bit = dict(corner=None, pipe=2, ball=3, cord=4)[k]
                    for i, nm in enumerate(nl):
                        hit = inst[k][i]
                        if k == 'corner': solo = (nt == 1) & ((T & 0b11) > 0)
                        else: solo = T == (1 << bit)
                        add(f'{sign}|e2|inst|{k}|{nm}|any', e2[hit].sum()); add(f'{sign}|e2|inst|{k}|{nm}|unamb', e2[hit & solo].sum())
                        if sign == 'pos': add(f'opp|inst|{k}|{nm}', hit.sum())
        res[gname] = acc
    res['wall_s'] = time.time() - t0
    (E / 'outputs/census').mkdir(exist_ok=True); (E / f'outputs/census/{tag}.json').write_text(json.dumps(res, indent=0))
    print(tag, f'thr {thr:.4f}', f"{res['wall_s']:.0f}s", flush=True); return tag


if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tags = sys.argv[2:] or [f'{w}_{d}_{h}' for w in ('real', 'twin') for d in ('nov25', 'dec8', 'nov18') for h in 'AB']
    if W == 1: [run(t) for t in tags]
    else:
        from multiprocessing import Pool
        with Pool(W) as p: list(p.imap_unordered(run, tags))
