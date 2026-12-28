"""772 rerun (declared window [-25.5,10.5] el_up; reproduction bar 5e-8 m) of the 771 identity-specific S2(b) gate (rule sealed in configs/s2_identity_rule.json before this ran).
Re-runs the unchanged 745 fitter (imported read-only) on the Nov25 half peaks to recover the member identities that the
handoff seeds strip, checks the re-fit reproduces the saved geometry, then counts members recovered by their OWN segment's
axis-oracle projection (765 cpu_gates.py projection, 742 tolerances 30 mm / 2.5 deg).
Run: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -B scripts/s2_identity771.py   (from E)"""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
sys.dont_write_bytecode = True
import json, csv, hashlib, time, resource, atexit
from pathlib import Path
import numpy as np
from multiprocessing import Pool

E = Path(__file__).resolve().parents[1]; R = E.parents[1]
X745 = next((R / 'experiments').glob('745-*')); X742 = next((R / 'experiments').glob('742-*')); X765 = next((R / 'experiments').glob('765-*'))
PACK = R / 'data/echo_peak_move2_handoff_v2'
RULEF = E / 'configs/s2_identity_rule772.json'   # 772 rule copied byte-identical; 763 applies it to the 743/745 SIMULATED peaks and maps
DIVE = sys.argv[1]; X743 = next((R / 'experiments').glob('743-*'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
RULE_SHA = sha(RULEF)

# read-only import of the 745 fitter; disable lib675's atexit cost logger (it would append to 745's outputs/cost.jsonl)
sys.path.insert(0, str(X745 / 'scripts'))
import lib675
atexit.unregister(lib675._cost)
import lib745
from lib745 import Fitter745, dive_data, RULE as RULE742
assert lib675.OUT == X745 / 'outputs'

sys.path.insert(0, str(PACK)); from loader import load_half_seed
REPBAR = 5e-8   # 772 seal correction: 745's own parity bar (771 sealed 1e-9, below the fitter's run-to-run jitter)
EL_LO, EL_HI = -25.5, 10.5   # 772 declared window, el_up degrees
PIN = '83d4092ae206bfc591013498b5c336f5b533cad9c892ed258289e0d5499fd7ad'
BEAR = RULE742['bearing_deg'][DIVE]; START = json.loads((X743 / 'configs/seal743.json').read_text())['render_and_fit_start_m'][DIVE]
TOL_R, TOL_AZ = 0.030, 2.5
G = {}

def refit(h):
    """run745 job for ('true|h', h, None, 'real'): level + up0 only, same order/state as fit_two"""
    x = G['x']; P = G['P']; fr = P[:, 0].astype(int); m = x['half'][fr] == h; t0 = time.process_time()
    F = Fitter745(P[m], x['T'], x['t'], BEAR, START, RULE742); L = F.fit_lines(); used = F.used.copy()
    F.used = used.copy(); F.shift = 0.; U = F.fit_uprights()
    rows = np.flatnonzero(m)
    out = dict(level=[dict({k: v for k, v in q.items() if k != 'members'}, members_rows=rows[np.asarray(q['members'])].tolist()) for q in L],
               up0=[dict({k: v for k, v in q.items() if k != 'members'}, members_rows=rows[np.asarray(q['members'])].tolist()) for q in U],
               n_peaks=int(m.sum()), cpu_s=time.process_time() - t0)
    return h, out

def pose(rowsd, S, ms):
    r = rowsd[int(ms)]; return S @ np.array([[float(r[f'T{i}{j}']) for j in range(4)] for i in range(4)])

def project(axis, T):
    q = (axis - T[:3, 3]) @ T[:3, :3]; dist = np.linalg.norm(q, axis=1)
    az = -np.degrees(np.arctan2(q[:, 1], q[:, 0])) + BEAR; el = np.degrees(np.arcsin(q[:, 2] / dist)); rg = dist - .01065 - START
    return rg, az, el

def main():
    t_wall = time.time()
    x = dive_data(DIVE); G['x'] = {k: v for k, v in x.items() if k != 'D'}
    PF = X743 / f'outputs/sim_peaks_{DIVE}_cube.npy'; P = np.load(PF); G['P'] = P
    with Pool(2) as pool: FIT = dict(pool.map(refit, 'AB'))
    SF = X745 / f'outputs/sim745_{DIVE}.json'; saved = {('true|' + k.split('|')[1]): v for k, v in json.loads(SF.read_text())['fits'].items() if k.startswith('cube|') and k != 'cube|all'}
    C = json.loads((E / f'configs/fit763_{DIVE}.json').read_text()); rowsc = list(csv.DictReader(open(C['poses_csv'])))
    import re; rowsd = {int(r['timestamp_ms']): r for r in rowsc} if 'timestamp_ms' in rowsc[0] else {int(re.findall(r'(\d+)\.png', r['sonar_path'])[0]): r for r in rowsc}
    S = np.array(json.loads((R / 'data/cube_frame_three_dives_v1/frame.json').read_text())['dives'][DIVE]['shared_from_dive'])
    out = dict(rule=str(RULEF.relative_to(R)), rule_sha256=RULE_SHA, start=START, bearing=BEAR, tolerances=dict(range_m=TOL_R, bearing_deg=TOL_AZ),
               sources={k: [str(p.relative_to(R)), sha(p)] for k, p in dict(sim745=SF, peaks743=PF, lib742=X745 / 'scripts/lib742.py', lib745=X745 / 'scripts/lib745.py', run745=X745 / 'scripts/run745.py', rule742=X745 / 'configs/rule742.json', start_A=E / f'outputs/start_{DIVE}_A.npz', start_B=E / f'outputs/start_{DIVE}_B.npz', poses=Path(C['poses_csv'])).items()},
               halves={})
    for h in 'AB':
        f = FIT[h]; sv = saved[f'true|{h}']
        # simulated 'seed' = 745 sim level + up0 in order (setup763 used exactly these after R8); inert peaks = each segment's own 'peaks'
        seedj = [dict(q, component='level', original_index=i, fit_key=f'true|{h}', inert=dict(peaks=q['peaks']), suppressed_by_747=None) for i, q in enumerate(sv['level'])] + \
                [dict(q, component='upright', original_index=i, fit_key=f'true|{h}', inert=dict(peaks=q['peaks']), suppressed_by_747=None) for i, q in enumerate(sv['up0'])]
        g = dict(np.load(E / f'outputs/start_{DIVE}_{h}.npz')); seed = dict(geometry=[dict(A=r['A']) for r in seedj], frame_index=list(g['frame_index']))
        # ---- reproduction
        rep = []; ok = f['n_peaks'] == sv['n_peaks'] and len(f['level']) == len(sv['level']) and len(f['up0']) == len(sv['up0'])
        for comp, key in (('level', 'level'), ('upright', 'up0')):
            for i, (a, b) in enumerate(zip(f[key], sv[key])):
                dA = float(np.abs(np.subtract(a['A'], b['A'])).max()); dB = float(np.abs(np.subtract(a['B'], b['B'])).max())
                same = {k: a[k] == b[k] for k in ('peaks', 'frames', 'blocks')}
                good = max(dA, dB) <= REPBAR and all(same.values()) and len(a['members_rows']) == a['peaks']
                rep.append(dict(component=comp, original_index=i, max_endpoint_diff_m=max(dA, dB), peaks_saved=b['peaks'], peaks_refit=a['peaks'], counts_equal=same, ok=good))
                ok &= good
        # seed records vs re-fit (component, original_index)
        seed_ok = len(seedj) == len(seed['geometry']) == len(np.unique(g['ids'][:, 0]))
        segs = []
        for j, r in enumerate(seedj):
            q = f['level' if r['component'] == 'level' else 'up0'][r['original_index']]
            d = max(float(np.abs(np.subtract(q['A'], r['A'])).max()), float(np.abs(np.subtract(q['B'], r['B'])).max()))
            seed_ok &= d <= REPBAR and q['peaks'] == r['inert']['peaks'] and r['fit_key'] == f'true|{h}' and seed['geometry'][j]['A'] == r['A']
            segs.append((j, r, q, d))
        # adapter axis samples per segment (convert758 layout) and frame list
        ax = g['axis_samples']; axseg = g['ids'][::8, 0]; assert len(axseg) == len(ax) and (g['ids'][::8, 2] == 0).all()
        assert np.allclose(g['xyz'].reshape(-1, 8, 3).mean(1), ax, atol=1e-12)
        fi = np.asarray(g['frame_index']); ms = np.asarray(g['timestamps_ms']); assert list(fi) == list(seed['frame_index'])
        Tf = {int(a): pose(rowsd, S, b) for a, b in zip(fi, ms)}
        pose_diff = float(max(np.abs(Tf[int(a)] - x['T'][int(a)]).max() for a in fi))
        reproduced = bool(ok and seed_ok)
        H = dict(reproduced=reproduced, refit_cpu_s=f['cpu_s'], n_peaks_refit=f['n_peaks'], n_peaks_saved=sv['n_peaks'], reproduction=rep,
                 max_endpoint_diff_m=max(q['max_endpoint_diff_m'] for q in rep) if rep else None, seed_records_match_refit=bool(seed_ok),
                 adapter_vs_fitter_pose_max_abs_diff=pose_diff, inert_peaks_total=int(sum(r['inert']['peaks'] for r in seedj)),
                 integer_counts_all_equal=bool(f['n_peaks'] == sv['n_peaks'] and len(f['level']) == len(sv['level']) and len(f['up0']) == len(sv['up0']) and all(all(q['counts_equal'].values()) for q in rep)),
                 reported_not_gating_reproduced_at_745_parity_bar_5em8_m=bool(all(all(q['counts_equal'].values()) and q['max_endpoint_diff_m'] <= 5e-8 for q in rep) and max(d for *_, d in segs) <= 5e-8))
        # ---- identity count (computed regardless; gating only if reproduced)
        tot = rec = rec742 = 0; table = []
        for j, r, q, d in segs:
            A_ = ax[axseg == j]; mem = np.asarray(q['members_rows']); hit = hit742 = 0; nin = 0
            for a in np.unique(P[mem, 0].astype(int)):
                pp = P[mem[P[mem, 0].astype(int) == a]]; rg, az, el = project(A_, Tf[a])
                prr = (pp[:, 1] + .5) * .015; paz = (pp[:, 2] + .5) * 120 / 256 - 60
                M = (np.abs(prr[:, None] - rg[None]) <= TOL_R) & (np.abs(paz[:, None] - az[None]) <= TOL_AZ)
                base = (np.abs(az) <= 60) & (rg >= 0) & (rg <= 3)
                hit += int((M & (base & (el >= EL_LO) & (el <= EL_HI))[None]).any(1).sum()); hit742 += int((M & (base & (np.abs(el) <= 10))[None]).any(1).sum())
                nin += int(a in Tf)
            n = len(mem); tot += n; rec += hit; rec742 += hit742
            table.append(dict(seed_index=j, component=r['component'], original_index=r['original_index'], suppressed_by_747=r['suppressed_by_747'], inert_peaks=r['inert']['peaks'],
                              members=n, recovered=hit, fraction=hit / n if n else None, recovered_el742=hit742, axis_samples=int(len(A_)), seed_vs_refit_endpoint_diff_m=d))
        frac = rec / H['inert_peaks_total']
        H.update(members_total=tot, recovered_members=rec, fraction=frac, passed=(bool(frac >= .9) if reproduced else None),
                 passed_reason=None if reproduced else 'member identities not reproduced (see reproduction); identity count reported but not gating',
                 secondary_symmetric10_recovered=rec742, secondary_symmetric10_fraction=rec742 / H['inert_peaks_total'], per_segment=table)
        # ---- 765-style non-identity count, recomputed
        tot765 = hit765 = 0
        for a in fi:
            rg, az, el = project(ax, Tf[int(a)]); okk = (el >= EL_LO) & (el <= EL_HI) & (np.abs(az) <= 60) & (rg >= 0) & (rg <= 3)
            pp = P[P[:, 0] == a]; tot765 += len(pp)
            if okk.any() and len(pp):
                dr = np.abs((pp[:, 1, None] + .5) * .015 - rg[None, okk]); da = np.abs((pp[:, 2, None] + .5) * 120 / 256 - 60 - az[None, okk]); hit765 += int(((dr <= .03) & (da <= 2.5)).any(1).sum())
        H['non_identity_765_style'] = dict(recorded_peaks=tot765, recovered=hit765, over_inert=hit765 / H['inert_peaks_total'])
        out['halves'][h] = H
        print(h, dict(reproduced=reproduced, max_diff=H['max_endpoint_diff_m'], members=tot, inert=H['inert_peaks_total'], rec=rec, frac=frac, passed=H['passed'],
                      el742=rec742, nonid=hit765, pose_diff=pose_diff), flush=True)
    a = resource.getrusage(resource.RUSAGE_SELF); b = resource.getrusage(resource.RUSAGE_CHILDREN)
    out['cpu_s'] = a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime; out['wall_s'] = time.time() - t_wall; out['workers'] = 2; out['gpu'] = False
    (E / f'outputs/s2_identity763_{DIVE}.json').write_text(json.dumps(out, indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))
    print('cpu_s %.1f wall_s %.1f' % (out['cpu_s'], out['wall_s']))

if __name__ == '__main__':
    main()
