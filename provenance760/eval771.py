#!/usr/bin/env python
"""eval771: EVALUATION-ONLY scoring of Nov25 free-surfel maps (brief 771).

NEVER import this module from inference/fitting code. It reads reference geometry (pipe table, nominal skins,
Dec8 fixed-check truth) that must not influence a fit.

Map npz (as experiments/765-*/outputs/start_{A,B}.npz): xyz (N,3) m shared Nov25 cube frame; rotation (N,4) wxyz
(normalised here); scale (N,2) m; opacity (N,1); ids (N,k) with ids[:,0] = segment id; optional obj_strength (N,)
= fitted total object strength per surfel (>=0). Without obj_strength the mask is finite & opacity>=0.05 only and the
output says so (obj_strength_present=False).

Protocol: docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/COMMON-PROTOCOL.md "Axis readout, real surface and
scoring" + REVIEW.md S2(a)/S4.

CLI:
  eval771.py MAP.npz HALF LABEL OUTJSON [--start START.npz] [--mesh-dir DIR]
  eval771.py --selftest            (reproduces 758 start readout on the unmasked 765 starts; asserts)
  eval771.py --v1smoke OUTDIR      (end-to-end fixed-check plumbing test with proxy-rendered start_A predictions)
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys
sys.dont_write_bytecode = True          # never write __pycache__ into data/ or other experiments
import json, csv, hashlib, time, subprocess, argparse
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
R = E.parents[1]
sys.path.insert(0, str(R / 'data/real_pipe_table_v1'))
import pipe_table as PT                  # published 30 mm interface (unchanged)

STRICT = (.010, 10., 2.)                 # historical lib744 't10' tier (readout758 monkeypatch)
BAND60 = (.060, 60., 5.)                 # S4 attribution band
OPACITY_MIN = .05
PIPE_R = .0213 / 2                       # 21.3 mm OD
JUNCTION_EXCL = .030                     # m of centreline excluded at each corner (disclosed choice)
SKIN_AX_STEP = .005                      # reverse-coverage skin sampling: 5 mm axial
SKIN_NCIRC = 24                          # x 24 around (2.79 mm arc)
QUAD_N = 8
MAX_POINTS = 2_000_000
CHECK_GEOM = dict(RangeMin=0., RangeBins=200, AzimuthBins=256, Azimuth=120., Elevation=20.)
RANGE_MAX = {'nominal': 3.0, 'x1.072': 3.0 * 1.072}
V1_DIR = R / 'data/real_check_dec8_v1'
SEAL720 = R / 'experiments/720-weekly-incumbent-check-and-corrected-pose-redraw/outputs/partB_seal.json'
FRAME = R / 'data/cube_frame_three_dives_v1/frame.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- map loading and mask
def rotmats(q):
    """wxyz quaternion (N,4) -> rotation matrices (N,3,3); columns 0,1 = tangents (scale[:,0], scale[:,1]), 2 = normal.
    Same convention as 636 geometry630.py / 758 export758.py (scipy from_quat on [x,y,z,w])."""
    from scipy.spatial.transform import Rotation
    q = np.asarray(q, float)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(n > 0, q / np.where(n > 0, n, 1), np.array([1., 0, 0, 0]))
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


def load_map(p):
    z = np.load(p, allow_pickle=False)
    g = dict(xyz=np.asarray(z['xyz'], float), rotation=np.asarray(z['rotation'], float),
             scale=np.asarray(z['scale'], float), opacity=np.asarray(z['opacity'], float).reshape(-1),
             ids=np.asarray(z['ids']), obj_strength=(np.asarray(z['obj_strength'], float).reshape(-1) if 'obj_strength' in z.files else None))
    n = np.linalg.norm(g['rotation'], axis=1, keepdims=True)
    g['quat_norm_raw'] = n.ravel()
    g['rotation'] = g['rotation'] / np.where(n > 0, n, 1)
    return g


def surviving_mask(g):
    """finite parameters & opacity>=0.05 & obj_strength>0 (if obj_strength present). Reference-independent."""
    fin = (np.isfinite(g['xyz']).all(1) & np.isfinite(g['rotation']).all(1) & np.isfinite(g['scale']).all(1)
           & np.isfinite(g['opacity']) & (g['quat_norm_raw'] > 0))
    m = fin & (g['opacity'] >= OPACITY_MIN)
    if g['obj_strength'] is not None:
        m &= np.isfinite(g['obj_strength']) & (g['obj_strength'] > 0)
    return m, dict(n=int(len(m)), finite=int(fin.sum()), opacity_ge_005=int((fin & (g['opacity'] >= OPACITY_MIN)).sum()),
                   obj_strength_present=g['obj_strength'] is not None,
                   obj_strength_positive=(int((g['obj_strength'] > 0).sum()) if g['obj_strength'] is not None else None),
                   surviving=int(m.sum()), inactive=int((~m).sum()))


def subset(g, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in g.items()}


# ---------------------------------------------------------------- axis readout (readout758 exactly)
def axis_lines(g):
    samples, axes = [], []
    for i in sorted(set(g['ids'][:, 0].tolist())):
        x = g['xyz'][g['ids'][:, 0] == i]
        c = x.mean(0); _, _, V = np.linalg.svd(x - c, full_matrices=False); u = V[0]; a = (x - c) @ u
        if len(x) < 3 or np.ptp(a) < .05:
            continue
        A = c + a.min() * u; B = c + a.max() * u; n = int(np.ceil(np.linalg.norm(B - A) / .005)) + 1
        samples.extend(A + np.linspace(0, 1, n)[:, None] * (B - A)); axes.append(dict(segment=int(i), A=A.tolist(), B=B.tolist(), n_centres=int(len(x))))
    return np.array(samples).reshape(-1, 3), axes


def tier(X, side, med, ang):
    old = PT.SIDE, PT.FOUND_SIDE, PT.FOUND_ANG
    PT.SIDE, PT.FOUND_SIDE, PT.FOUND_ANG = side, med, ang
    try:
        return PT.table(X)
    finally:
        PT.SIDE, PT.FOUND_SIDE, PT.FOUND_ANG = old


ROWKEYS = ('samples', 'sideways_median_mm', 'sideways_abs_median_mm', 'height_median_mm', 'heading_deg', 'tilt_deg', 'covered_m', 'covered3d_m', 'found')


def readout(g):
    X, axes = axis_lines(g)
    strict = tier(X, *STRICT); pub = PT.table(X); band = tier(X, *BAND60)
    def slim(t):
        return dict(found=t['found'], found_pipes=t['found_pipes'], legs=sum(q['found'] for q in t['pipes'] if q['kind'] == 'leg'),
                    per_pipe={q['pipe']: {k: q[k] for k in ROWKEYS} for q in t['pipes']})
    return dict(axes=axes, n_axes=len(axes), n_samples=int(len(X)),
                strict_historical_lib744_10mm_2deg=slim(strict), published30_pipe_table_v1=slim(pub),
                convertible_at30=[q['pipe'] for q in pub['pipes'] if q['found'] and q['pipe'] not in strict['found_pipes']],
                convertible_band60=[q['pipe'] for q in band['pipes'] if q['pipe'] not in pub['found_pipes'] and q['covered_m'] >= .15],
                band60_per_pipe={q['pipe']: {k: q[k] for k in ('samples', 'sideways_median_mm', 'covered_m')} for q in band['pipes']}), X


def conversion(start_ro, final_ro):
    """S4: start convertible sets -> how many become strict, starting strict lost, signed sideways change per pipe."""
    s0 = set(start_ro['strict_historical_lib744_10mm_2deg']['found_pipes']); s1 = set(final_ro['strict_historical_lib744_10mm_2deg']['found_pipes'])
    p0 = set(start_ro['published30_pipe_table_v1']['found_pipes']); p1 = set(final_ro['published30_pipe_table_v1']['found_pipes'])
    conv = sorted(set(start_ro['convertible_at30']) | set(start_ro['convertible_band60']))
    dside = {}
    for p in PT_NAMES:
        a = start_ro['published30_pipe_table_v1']['per_pipe'][p]['sideways_median_mm']; b = final_ro['published30_pipe_table_v1']['per_pipe'][p]['sideways_median_mm']
        dside[p] = dict(start=a, final=b, change=(None if a is None or b is None else b - a))
    return dict(start_convertible_at30=start_ro['convertible_at30'], start_convertible_band60=start_ro['convertible_band60'],
                convertible_made_strict=sorted(set(conv) & s1), n_convertible=len(conv), n_convertible_made_strict=len(set(conv) & s1),
                strict_gained_outside_convertible=sorted(s1 - s0 - set(conv)),
                start_strict_lost=sorted(s0 - s1), start30_lost=sorted(p0 - p1),
                strict_count_gain=len(s1) - len(s0), published30_count_gain=len(p1) - len(p0), signed_sideways_mm=dside)


PT_NAMES = [p[0] for p in PT.PIPES]


# ---------------------------------------------------------------- mesh, quadrature
def corners(g):
    B = rotmats(g['rotation']); h = np.sqrt(2 * np.pi) * g['scale'] / 2; sg = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return g['xyz'][:, None] + np.einsum('ka,na,nia->nki', sg, h, B[:, :, :2])


def write_obj(path, g, note):
    v = corners(g); Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write(f'# {note}\n# independent surfel quads, corners +/-sqrt(2pi)*sigma/2 along rotation columns 0,1; 2 triangles each\n')
        np.savetxt(f, v.reshape(-1, 3), fmt='v %.9f %.9f %.9f')
        k = 4 * np.arange(len(v))[:, None] + 1
        np.savetxt(f, np.c_[k, k + 1, k + 2, k, k + 2, k + 3].reshape(-1, 3), fmt='f %d %d %d')
    return dict(path=str(path), quads=int(len(v)), triangles=int(2 * len(v)), sha256=sha(path))


def quadrature(g, n=QUAD_N):
    """geometry630.quadrature: n x n midpoint grid over the full sqrt(2pi)*sigma quad, uniform Gaussian-area weights."""
    B = rotmats(g['rotation']); a = (np.arange(n) + .5) / n - .5; uv = np.stack(np.meshgrid(a, a, indexing='ij'), -1).reshape(-1, 2)
    hw = np.sqrt(2 * np.pi) * g['scale']; p = g['xyz'][:, None] + np.einsum('ka,na,nia->nki', uv, hw, B[:, :, :2])
    w = np.repeat((np.prod(hw, 1) / (n * n))[:, None], n * n, axis=1)
    return p.reshape(-1, 3), w.ravel()


def wquant(x, w, q):
    if not len(x): return None
    o = np.argsort(x); x = x[o]; c = np.cumsum(w[o]); c = c / c[-1]
    return float(x[min(np.searchsorted(c, q), len(x) - 1)])


# ---------------------------------------------------------------- nominal reference skins
def skin_distance(P):
    """Exact distance from points to the union of 12 open finite cylinders (r=10.65 mm) on the pipe_table axes with
    JUNCTION_EXCL removed at both ends. Returns (dist, nearest pipe index, in_junction_zone)."""
    D = np.full(len(P), np.inf); own = np.zeros(len(P), int); jz = np.zeros(len(P), bool)
    for k, (_, _, a, b) in enumerate(PT.PIPES):
        L = np.linalg.norm(b - a); u = (b - a) / L; t = (P - a) @ u; rho = np.linalg.norm(P - a - t[:, None] * u, axis=1)
        tc = np.clip(t, JUNCTION_EXCL, L - JUNCTION_EXCL); d = np.hypot(t - tc, rho - PIPE_R)
        better = d < D; D[better] = d[better]; own[better] = k
    corners_ = np.unique(np.array([q for _, _, a, b in PT.PIPES for q in (a, b)]), axis=0)
    for c in corners_: jz |= np.linalg.norm(P - c, axis=1) <= JUNCTION_EXCL + PIPE_R
    return D, own, jz


def skin_samples():
    out = []
    for _, _, a, b in PT.PIPES:
        L = np.linalg.norm(b - a); u = (b - a) / L; e1 = np.cross(u, [0, 0, 1.]) if abs(u[2]) < .9 else np.cross(u, [1., 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        t = np.arange(JUNCTION_EXCL, L - JUNCTION_EXCL + 1e-9, SKIN_AX_STEP); th = 2 * np.pi * np.arange(SKIN_NCIRC) / SKIN_NCIRC
        out.append((a + t[:, None, None] * u + PIPE_R * (np.cos(th)[None, :, None] * e1 + np.sin(th)[None, :, None] * e2)).reshape(-1, 3))
    return np.vstack(out)


def components(g):
    """Independent quads share no vertices, so mesh components == quads. Overlap proxy: union of surfels whose centre
    distance <= sum of their max half-extents (sqrt(2pi)*max sigma/2)."""
    from scipy.spatial import cKDTree
    if not len(g['xyz']): return 0
    h = np.sqrt(2 * np.pi) * g['scale'].max(1) / 2; pairs = cKDTree(g['xyz']).query_pairs(2 * h.max(), output_type='ndarray')
    if len(pairs): pairs = pairs[np.linalg.norm(g['xyz'][pairs[:, 0]] - g['xyz'][pairs[:, 1]], axis=1) <= h[pairs[:, 0]] + h[pairs[:, 1]]]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(g['xyz']); M = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])) if len(pairs) else ([], ([], [])), shape=(n, n))
    return int(connected_components(M, directed=False)[0])


def surface(g):
    from scipy.spatial import cKDTree
    n = len(g['xyz'])
    if n == 0:
        return dict(quads=0, triangles=0, overlap_components=0, area_m2=0., note='no surviving material: zero surface')
    P, w = quadrature(g); D, own, jz = skin_distance(P); S = skin_samples(); dS = cKDTree(P).query(S, k=1)[0]
    per = {}
    for k, nm in enumerate(PT_NAMES):
        m = own == k; ms = slice(None)
        per[nm] = dict(area_m2=float(w[m].sum()), dist_med_mm=(wquant(D[m], w[m], .5) * 1e3 if m.any() else None))
    return dict(quads=n, triangles=2 * n, overlap_components=components(g), area_m2=float(w.sum()), quadrature_points=int(len(P)),
                dist_area_weighted_median_mm=wquant(D, w, .5) * 1e3, dist_area_weighted_p95_mm=wquant(D, w, .95) * 1e3,
                dist_excluding_junction_zones=dict(area_fraction_in_junction_zones=float(w[jz].sum() / w.sum()),
                                                   median_mm=(wquant(D[~jz], w[~jz], .5) * 1e3 if (~jz).any() else None),
                                                   p95_mm=(wquant(D[~jz], w[~jz], .95) * 1e3 if (~jz).any() else None)),
                area_within_10mm_fraction=float(w[D <= .010].sum() / w.sum()), area_within_30mm_fraction=float(w[D <= .030].sum() / w.sum()),
                reverse_skin_coverage_10mm=float((dS <= .010).mean()), reverse_skin_coverage_30mm=float((dS <= .030).mean()),
                per_pipe_reverse_coverage_10mm={nm: float((dS[i0:i0 + c] <= .010).mean()) for nm, i0, c in _skin_slices()},
                per_pipe_reverse_coverage_30mm={nm: float((dS[i0:i0 + c] <= .030).mean()) for nm, i0, c in _skin_slices()},
                per_pipe_nearest=per,
                reference=dict(kind='nominal finite open pipe lateral skins, pipe_table_v1 axes (0.635 m centreline edge, shared cube frame)', od_mm=21.3,
                               junction_exclusion_m_each_end=JUNCTION_EXCL, skin_sampling=f'{SKIN_AX_STEP*1e3:.0f} mm axial x {SKIN_NCIRC} circumferential ({2*np.pi*PIPE_R/SKIN_NCIRC*1e3:.2f} mm arc), {len(S)} samples',
                               quadrature=f'{QUAD_N}x{QUAD_N} midpoint per quad, geometry630 Gaussian-area weights', alignment='none'))


def _skin_slices():
    i0 = 0
    for nm, _, a, b in PT.PIPES:
        L = np.linalg.norm(b - a); c = len(np.arange(JUNCTION_EXCL, L - JUNCTION_EXCL + 1e-9, SKIN_AX_STEP)) * SKIN_NCIRC
        yield nm, i0, c; i0 += c


def deformation(g, g0, m=None):
    if len(g['xyz']) != len(g0['xyz']) or not np.array_equal(g['ids'], g0['ids']):
        return dict(status='unavailable', reason='start and final surfel inventories differ')
    m = np.ones(len(g['xyz']), bool) if m is None else m
    if not m.any(): return dict(n=0)
    B = rotmats(g['rotation'][m]); B0 = rotmats(g0['rotation'][m])
    disp = np.linalg.norm(g['xyz'][m] - g0['xyz'][m], axis=1) * 1e3
    nang = np.degrees(np.arccos(np.clip(np.abs(np.einsum('ni,ni->n', B[:, :, 2], B0[:, :, 2])), 0, 1)))
    lr = np.log(g['scale'][m] / g0['scale'][m]); ar = np.prod(g['scale'][m], 1) / np.prod(g0['scale'][m], 1)
    q = lambda x, p: float(np.percentile(x, p))
    return dict(n=int(m.sum()), displacement_mm=dict(median=q(disp, 50), p95=q(disp, 95), max=float(disp.max())),
                normal_angle_deg=dict(median=q(nang, 50), p95=q(nang, 95)),
                log_scale_ratio=dict(median=[q(lr[:, 0], 50), q(lr[:, 1], 50)], p95_abs=[q(abs(lr[:, 0]), 95), q(abs(lr[:, 1]), 95)]),
                area_ratio=dict(median=q(ar, 50), p5=q(ar, 5), p95=q(ar, 95)),
                opacity_change=dict(median=q(g['opacity'][m] - g0['opacity'][m], 50)))


# ---------------------------------------------------------------- main evaluation
def evaluate(npz_path, half, label, start_npz=None, mesh_dir=None):
    """Score one map. Returns a JSON-serialisable dict with masked ('active') and unmasked readouts, surface diagnostics,
    optional S4 conversion and deformation against start_npz, and OBJ paths when mesh_dir is given."""
    t0 = time.process_time(); g = load_map(npz_path); m, counts = surviving_mask(g); ga = subset(g, m)
    out = dict(label=label, half=half, map=str(npz_path), map_sha256=sha(npz_path), mask=counts,
               mask_rule='finite params & opacity>=0.05 & obj_strength>0' + ('' if g['obj_strength'] is not None else ' (obj_strength ABSENT: opacity-only)'),
               inactive_area_m2=float((2 * np.pi * np.prod(g['scale'][~m], 1))[np.isfinite(g['scale'][~m]).all(1)].sum()))
    if m.all():
        ro, _ = readout(g); out['readout'] = dict(active=ro, unmasked=ro)
    else:
        out['readout'] = dict(active=readout(ga)[0], unmasked=readout(subset(g, np.isfinite(g['xyz']).all(1)))[0])
    out['surface'] = dict(active=surface(ga))
    if mesh_dir:
        md = Path(mesh_dir); out['mesh'] = dict(active=write_obj(md / f'{label}_{half}_active.obj', ga, f'{label} {half} active (surviving) quads'),
                                                 unmasked=write_obj(md / f'{label}_{half}_unmasked.obj', subset(g, np.isfinite(g['xyz']).all(1) & np.isfinite(g['scale']).all(1) & np.isfinite(g['rotation']).all(1)), f'{label} {half} all finite quads, no mask'))
    if start_npz:
        g0 = load_map(start_npz); m0, _ = surviving_mask(g0)
        r0a = readout(subset(g0, m0))[0]; r0u = readout(subset(g0, np.isfinite(g0['xyz']).all(1)))[0]
        out['vs_start'] = dict(start=str(start_npz), start_sha256=sha(start_npz),
                               conversion_vs_identical_mask_start=conversion(r0a, out['readout']['active']),
                               conversion_vs_unmasked_start=conversion(r0u, out['readout']['active']),
                               start_strict_counts=dict(active=r0a['strict_historical_lib744_10mm_2deg']['found'], unmasked=r0u['strict_historical_lib744_10mm_2deg']['found']),
                               deformation_all=deformation(g, g0), deformation_final_active=deformation(g, g0, m))
    out['cpu_s'] = time.process_time() - t0
    return out


# ---------------------------------------------------------------- fixed checks (Dec8 v1 and corrected41)
def _B():
    return np.array(json.loads(FRAME.read_text())['dives']['dec8']['shared_from_reference_v5_world'])


def shared_to_v5(X):
    Bi = np.linalg.inv(_B()); return np.asarray(X, float) @ Bi[:3, :3].T + Bi[:3, 3]


def corrected41_ids_poses():
    T = np.full((203, 4, 4), np.nan)
    for row in csv.DictReader((R / 'data/real_cube_dec8_ballpose_v1/poses.csv').open()):
        if row['curated'] == 'True':
            T[int(row['curated_frame'])] = np.array([[float(row[f'T{i}{j}']) for j in range(4)] for i in range(4)])
    ids = np.array(json.loads(SEAL720.read_text())['heldout'], int); return ids, T[ids]


def check_frames():
    """Frames and sonar poses the caller must render for the fixed checks.

    Returns dict with two sets:
      'v1'          : 42 curated Dec8 held-out indices (data/real_check_dec8_v1/split.json, index into dataset.npz);
                      poses = dataset.npz['poses'][ids] (camera-first, the ones the frozen scorer uses);
                      TWO range arms must be rendered: 'nominal' RangeMax 3.0 m and 'x1.072' RangeMax 3.216 m
                      (same geometry/strengths; projection sensitivity only, as 636 did).
      'corrected41' : 41 indices = experiments/720 partB_seal.json 'heldout' (C41 order), poses from
                      data/real_cube_dec8_ballpose_v1/poses.csv (corrected ball poses); nominal range only.
    Each set: ids (k,), poses_v5 (k,4,4) world-from-sonar FLU in Dec8 reference-v5 COLMAP world (rotation columns = sonar
    F,L,U axes), poses_shared (k,4,4) = B @ poses_v5 with B = frame.json dec8 'shared_from_reference_v5_world' (rigid);
    this is the SAME map->Dec8 transformation the 742/744 adapters use (they export shared points with B^-1).
    The Nov25 map is in the shared cube frame, so render it directly with poses_shared. Image: 200 rows (row 0 near,
    bin-centre r=(row+.5)/200*RangeMax) x 256 cols (col 0 = vehicle-left = +60 deg bearing, col=(60deg-atan2(y,x))/120deg*256),
    20 deg elevation aperture. Predictions: finite, nonnegative, grey/255 units, TRAIN-frozen amplitudes; no held-out refit."""
    d = np.load(V1_DIR / 'dataset.npz'); he = np.asarray(d['heldout'], int); split = json.loads((V1_DIR / 'split.json').read_text())
    assert he.tolist() == split['heldout_indices']
    B = _B(); i41, T41 = corrected41_ids_poses(); assert np.isfinite(T41).all()
    return dict(v1=dict(ids=he, poses_v5=d['poses'][he], poses_shared=B @ d['poses'][he], timestamps_ns=d['timestamps_ns'][he], ranges=dict(RANGE_MAX)),
                corrected41=dict(ids=i41, poses_v5=T41, poses_shared=B @ T41, ranges={'nominal': RANGE_MAX['nominal']}),
                geometry=dict(CHECK_GEOM), shared_from_reference_v5_world=B)


def _check_pred(a):
    a = np.asarray(a)
    if a.shape != (200, 256) or not np.isfinite(a).all() or (a < 0).any(): raise ValueError('prediction must be finite nonnegative 200x256')
    return a.astype(np.float32) if a.dtype not in (np.float32, np.float64) else a


def fixed_checks(preds_v1, preds41, points_shared, workdir, label, workers=1, provenance=None):
    """Score one map on the unchanged fixed v1 check and separately on corrected41.

    preds_v1     : {'nominal': {curated_id: (200,256) array}, 'x1.072': {...}} for ALL 42 check_frames()['v1']['ids'].
    preds41      : {curated_id: (200,256) array} for ALL 41 check_frames()['corrected41']['ids'] (nominal range), or None.
    points_shared: (M,3) quadrature points of the ACTIVE map in the shared frame (use quadrature(subset(g,mask))[0]);
                   exported to reference-v5 world as v1 points.ply (coverage/leg map). >2M -> fixed lexicographic evenly
                   spaced 2M sample (fraction recorded). Empty is a valid failure.
    workdir      : writable dir (technique dir + scorer output written under it).
    Runs bin/real_check.sh unchanged (its own metrics interpreter) and data/real_check_dec8_v1/scorer.echo_scores via the
    720/741 corrected41 recipe. Returns {'v1': rows per arm, 'corrected41': row, ...}."""
    fr = check_frames(); wd = Path(workdir).resolve(); td = wd / f'technique_{label}'; td.mkdir(parents=True, exist_ok=True)
    P = np.asarray(points_shared, float).reshape(-1, 3); frac = 1.
    if len(P) > MAX_POINTS:
        o = np.lexsort((P[:, 2], P[:, 1], P[:, 0])); P = P[o[np.linspace(0, len(P) - 1, MAX_POINTS).round().astype(int)]]; frac = MAX_POINTS / len(o)
    W = shared_to_v5(P)
    with open(td / 'points.ply', 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(W)}\nproperty double x\nproperty double y\nproperty double z\nend_header\n'); np.savetxt(f, W, fmt='%.9f')
    arms = {}
    for arm in RANGE_MAX:
        fd = td / f'{arm}_frames'; fd.mkdir(exist_ok=True)
        for i in fr['v1']['ids']: np.save(fd / f'{int(i):06d}.npy', _check_pred(preds_v1[arm][int(i)]))
        arms[arm] = dict(points='points.ply', predicted_frames=fd.name)
    cfg = json.dumps(dict(label=label, provenance=provenance or {}, point_fraction=frac), sort_keys=True, default=str)
    (td / 'technique.json').write_text(json.dumps(dict(name=f'771 free surfel {label}', version='1', config_hash=hashlib.sha256(cfg.encode()).hexdigest(),
        simulation_ladder_step='real Nov25 free-surfel map, cross-dive to Dec8 (uncalibrated amplitude transfer)', arms=arms,
        train_only=True, provenance=provenance or {}, points_note=f'active-map 8x8 quadrature, shared->reference-v5 world via inverse dec8 shared_from_reference_v5_world, fraction {frac}'), indent=1))
    out = wd / f'v1_{label}'; t = time.monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with open(wd / f'v1_{label}.log', 'w') as lf:
        r = subprocess.run([str(R / 'bin/real_check.sh'), str(td), '--output', str(out), '--workers', str(workers)], cwd=R, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0: raise RuntimeError(f'real_check failed rc={r.returncode}, see {wd}/v1_{label}.log')
    sc = json.loads((out / 'scores.json').read_text()); rows = dict(n_points=int(len(W)), point_fraction=frac, scores_json=str(out / 'scores.json'), scores_sha256=sha(out / 'scores.json'), v1_wall_s=time.monotonic() - t)
    for arm in RANGE_MAX:
        a = sc['ranges'][arm]; e = a['heldout_echoes']
        rows[f'v1_{arm}'] = dict(echo=e['score'], precision=e.get('precision'), recall=e.get('recall'), copy=e['nearest_pose_copy']['summary']['score'],
                                 contrast_vs_copy=e['nearest_pose_copy']['contrast']['difference'],
                                 nulls={k: v['summary']['score'] for k, v in e['fixed_nulls'].items()},
                                 labelled_echoes_detected_fraction=(a['labelled_echoes'].get('detected_fraction') if isinstance(a.get('labelled_echoes'), dict) else None))
    cv = sc['ranges']['nominal']['coverage']
    if cv.get('status') != 'unavailable':
        rows['coverage'] = dict(top=cv.get('top_covered50mm'), legs=cv.get('legs_covered50mm'), contiguous=cv.get('pipes_contiguous50pct30mm'))
    if preds41 is not None:
        rows['corrected41'] = corrected41(np.stack([_check_pred(preds41[int(i)]) for i in fr['corrected41']['ids']]), workers)
    return rows


def corrected41(pred, workers=1):
    """720/741 recipe (lib741.score41) on native predictions pred[41,200,256] in C41 order: echo, nearest-TRAIN-pose copy, contrast."""
    sys.path.insert(0, str(V1_DIR)); import scorer as S
    ds = np.load(V1_DIR / 'dataset.npz'); I = ds['images']; seal = json.loads(SEAL720.read_text()); C41 = np.array(seal['heldout']); C154 = np.array(seal['train'])
    T = np.full((203, 4, 4), np.nan)
    for row in csv.DictReader((R / 'data/real_cube_dec8_ballpose_v1/poses.csv').open()):
        if row['curated'] == 'True': T[int(row['curated_frame'])] = np.array([[float(row[f'T{i}{j}']) for j in range(4)] for i in range(4)])
    pdist = lambda a, b: np.linalg.norm(T[a, :3, 3] - T[b, :3, 3]) + .5 * np.arccos(np.clip((np.trace(T[a, :3, :3].T @ T[b, :3, :3]) - 1) / 2, -1, 1))
    groups = ds['blocks'][C41]; peaks = np.load(V1_DIR / 'historical_observations.npz')['peaks'][C41]
    echo = S.echo_scores(pred, I[C41], peaks, groups, workers)
    donors = [int(C154[np.argmin([pdist(i, j) for j in C154])]) for i in C41]; copy = S.echo_scores(I[donors].astype(np.float32) / 255, I[C41], peaks, groups, workers)
    return dict(echo=echo['score'], precision=echo.get('precision'), recall=echo.get('recall'), copy=copy['score'], contrast_vs_copy=S.difference(echo, copy)['difference'])


def proxy_render(points_shared, poses_shared, range_max):
    """Frozen 359 1 cm cell-footprint proxy (data/real_check_dec8_v1/render.py), evaluated in reference-v5 world. Smoke test only."""
    sys.path.insert(0, str(V1_DIR)); import render as RV
    W = shared_to_v5(points_shared).astype(np.float32); Bi = np.linalg.inv(_B()); g = dict(CHECK_GEOM, RangeMax=range_max)
    return [RV.render(W, Bi @ T, g) for T in poses_shared]


# ---------------------------------------------------------------- four-view figure
def fourview(ref, maps, out_png, title=None):
    """ref: None -> nominal 12 pipes (pipe_table axes); or array (M,2,3) of segments in shared frame.
    maps: {label: npz path or loaded dict}; active (surviving) centres plotted, one colour each, in insertion order.
    Panels: top (x-y), front (x-z), side (y-z), isometric from the (+x,-y,+z) corner looking down 35 deg. Identical scale."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    segs = np.array([[a, b] for _, _, a, b in PT.PIPES]) if ref is None else np.asarray(ref, float)
    e = np.array([1., -1., 1.]) / np.sqrt(3); rt = np.cross([0, 0, 1.], e); rt /= np.linalg.norm(rt); up = np.cross(e, rt); up /= np.linalg.norm(up)
    iso = np.stack([rt, up])     # orthographic view from the (+x,-y,+z) corner, looking down at 35.3 deg
    views = [('Top (looking down)', lambda X: X[:, [0, 1]], 'x (m)', 'y (m)'), ('Front (looking along +y)', lambda X: X[:, [0, 2]], 'x (m)', 'z (m)'),
             ('Side (looking along -x)', lambda X: X[:, [1, 2]], 'y (m)', 'z (m)'), ('Isometric (from a top corner)', lambda X: X @ iso.T, '', '')]
    cols = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b']
    fig, axs = plt.subplots(2, 2, figsize=(9, 9), dpi=110); lim = .62
    loaded = {k: (load_map(p) if not isinstance(p, dict) else p) for k, p in maps.items()}
    for ax, (nm, f, xl, yl) in zip(axs.ravel(), views):
        for a, b in segs:
            q = f(np.array([a, b])); ax.plot(q[:, 0], q[:, 1], color='0.55', lw=6, alpha=.6, solid_capstyle='round', zorder=1)
        for j, (k, g) in enumerate(loaded.items()):
            m, c = surviving_mask(g); q = f(g['xyz'][m]); ax.scatter(q[:, 0], q[:, 1], s=1.2, color=cols[j % len(cols)], alpha=.5, lw=0, zorder=2 + j,
                                                                    label=f'{k} ({c["surviving"]} active)' if nm.startswith('Top') else None)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal'); ax.set_title(nm, fontsize=12); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=.25)
        if nm.startswith('Iso'): ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].plot([], [], color='0.55', lw=6, alpha=.6, label='nominal cube pipes (0.635 m)')
    lg = axs[0, 0].legend(loc='upper left', fontsize=8, markerscale=8, framealpha=.85)
    if title: fig.suptitle(title, fontsize=13)
    fig.tight_layout(); Path(out_png).parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_png); plt.close(fig)
    assert Path(out_png).stat().st_size < 2e6
    return str(out_png)


# ---------------------------------------------------------------- self tests
def selftest():
    t0 = time.process_time(); S765 = sorted(R.glob('experiments/765-*'))[0] / 'outputs'; ref = json.loads((sorted(R.glob('experiments/758-*'))[0] / 'outputs/start_readout.json').read_text())
    exp = dict(A=(5, 7), B=(4, 4)); rep = {}
    for h in 'AB':
        g = load_map(S765 / f'start_{h}.npz'); ro, X = readout(g); st = ro['strict_historical_lib744_10mm_2deg']; pb = ro['published30_pipe_table_v1']
        assert (st['found'], pb['found']) == exp[h], (h, st['found'], pb['found'])
        assert st['found_pipes'] == ref[h]['strict_historical_lib744_tier']['found_pipes'] and pb['found_pipes'] == ref[h]['published30']['found_pipes']
        assert [[a['A'], a['B']] for a in ro['axes']] == ref[h]['axes']
        assert ro['convertible_at30'] == ref[h]['convertible_at30'] and ro['convertible_band60'] == ref[h]['convertible_band60']
        old = np.load(sorted(R.glob('experiments/758-*'))[0] / f'outputs/axis_start_{h}.npy'); assert np.array_equal(old, X)
        q = np.load(sorted(R.glob('experiments/758-*'))[0] / f'outputs/start_quads_{h}.npy'); assert np.allclose(corners(g), q, atol=1e-12)
        m, c = surviving_mask(g); assert m.all() and not c['obj_strength_present']
        rep[h] = dict(strict=st['found_pipes'], published30=pb['found_pipes'], conv30=ro['convertible_at30'], conv60=ro['convertible_band60'])
    # masked path with a synthetic obj_strength: zero strength => zero material, zero pipes
    g = load_map(S765 / 'start_A.npz'); g['obj_strength'] = np.zeros(len(g['xyz'])); m, c = surviving_mask(g); assert c['surviving'] == 0
    assert readout(subset(g, m))[0]['strict_historical_lib744_10mm_2deg']['found'] == 0
    # transformation check: pipe_table truth (shared) -> v5 world equals the v1 scorer's own reference centreline
    sys.path.insert(0, str(V1_DIR)); import scorer as S
    W = shared_to_v5(PT.truth_samples()); Tw = np.vstack([np.linspace(S.CORN[p['i']], S.CORN[p['j']], int(round(np.linalg.norm(S.CORN[p['j']] - S.CORN[p['i']]) / .005)) + 1) for p in S.PIPES]) @ S.U.T + S.C
    from scipy.spatial import cKDTree
    dtr = cKDTree(Tw).query(W)[0]; rep['shared_to_v5_vs_v1_reference_centreline_mm'] = dict(median=float(np.median(dtr) * 1e3), max=float(dtr.max() * 1e3))
    # skin distance sanity: points exactly on a lateral skin -> 0; centreline -> radius
    S0 = skin_samples(); d0 = skin_distance(S0)[0]; assert d0.max() < 1e-9
    fr = check_frames(); rep['check_frames'] = dict(v1=len(fr['v1']['ids']), corrected41=len(fr['corrected41']['ids']), ranges=fr['v1']['ranges'])
    ev = evaluate(S765 / 'start_A.npz', 'A', 'selftest_startA', start_npz=S765 / 'start_A.npz', mesh_dir=E / 'outputs/eval771_selftest')
    assert ev['vs_start']['conversion_vs_unmasked_start']['start_strict_lost'] == [] and ev['vs_start']['deformation_all']['displacement_mm']['max'] == 0
    rep['surface_startA'] = {k: ev['surface']['active'][k] for k in ('quads', 'overlap_components', 'area_m2', 'dist_area_weighted_median_mm', 'dist_area_weighted_p95_mm', 'reverse_skin_coverage_10mm', 'reverse_skin_coverage_30mm', 'area_within_30mm_fraction')}
    rep['mesh_startA'] = ev['mesh']
    fourview(None, {'start A': S765 / 'start_A.npz', 'start B': S765 / 'start_B.npz'}, E / 'outputs/eval771_selftest/fourview_selftest.png', 'Selftest: Nov25 converted starts A/B vs nominal cube')
    rep['cpu_s'] = time.process_time() - t0; rep['status'] = 'PASS'
    (E / 'outputs/eval771_selftest').mkdir(parents=True, exist_ok=True); (E / 'outputs/eval771_selftest/selftest.json').write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


def v1smoke(outdir):
    """End-to-end fixed-check plumbing on the unfitted start_A with the frozen PROXY renderer (not native, not a result)."""
    t0 = time.process_time(); S765 = sorted(R.glob('experiments/765-*'))[0] / 'outputs'; g = load_map(S765 / 'start_A.npz'); m, _ = surviving_mask(g)
    P = quadrature(subset(g, m))[0]; fr = check_frames(); Ps = P[::16]          # thinned for speed: smoke only
    pv = {arm: dict(zip(fr['v1']['ids'].tolist(), proxy_render(Ps, fr['v1']['poses_shared'], rm))) for arm, rm in RANGE_MAX.items()}
    p41 = dict(zip(fr['corrected41']['ids'].tolist(), proxy_render(Ps, fr['corrected41']['poses_shared'], 3.0)))
    rows = fixed_checks(pv, p41, P, outdir, 'smoke_startA_proxy', workers=1, provenance=dict(note='SMOKE TEST ONLY: proxy renders of unfitted start_A'))
    rows['cpu_s_this_process'] = time.process_time() - t0; Path(outdir, 'smoke_rows.json').write_text(json.dumps(rows, indent=1, default=float)); print(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest': selftest(); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == '--v1smoke': v1smoke(sys.argv[2]); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument('map'); ap.add_argument('half'); ap.add_argument('label'); ap.add_argument('outjson')
    ap.add_argument('--start'); ap.add_argument('--mesh-dir'); a = ap.parse_args()
    r = evaluate(a.map, a.half, a.label, a.start, a.mesh_dir); Path(a.outjson).write_text(json.dumps(r, indent=1, default=float))
    ra = r['readout']['active']; print(a.label, a.half, 'strict', ra['strict_historical_lib744_10mm_2deg']['found_pipes'], '30mm', ra['published30_pipe_table_v1']['found_pipes'])
