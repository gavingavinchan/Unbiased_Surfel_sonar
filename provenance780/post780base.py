"""777 post-processing (CPU): score every finished arm with eval771.evaluate unchanged (775 post775 row logic), compare with the 775/763 old-optimizer
cell (reused from post775.json, not rerun), manipulation check, gate O1, sealed branch. Incremental: runs on whatever arms exist.
Usage: post777.py [gate]   ('gate' writes outputs/gate777.json after the MT arms and exits 0/3/4: go on / O1 fail / manipulation fail)"""
import sys, json, numpy as np
from pathlib import Path
RULE = sys.argv[1]; sys.argv = sys.argv[:1]; E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
X775 = E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'; X763 = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
P775 = json.loads((X775 / 'outputs/post775.json').read_text()); P763 = json.loads((X763 / 'outputs/post763.json').read_text())
S = json.loads((E / 'configs/seal777.json').read_text()); MD = E / f'outputs/{RULE}/meshes'; MD.mkdir(parents=True, exist_ok=True)
src = (X775 / 'scripts/post775.py').read_text(); exec(src[src.index('ST = '):src.index('res = {}')])   # ST, PB, step_summary (775, unchanged)
def start_npz(d, k, h): return X763 / f'outputs/{d}/start763_{h}.npz' if k == 'XS' else X775 / f'outputs/{d}/{k.lower()}_start_{h}.npz'
def old_cell(d, h, k):
    if k == 'XS':
        r = P763['halves'][f'{d}_{h}'] if f'{d}_{h}' in P763['halves'] else next(v for v in P763['halves'].values() if v['dive'] == d and v['half'] == h)
        return dict(source='763 post763 (reused)', strict_start=r['strict_start'], strict_final=r['strict_final'], lost=r['lost_vs_identical_start'], strict_final_set=r['strict_sets']['final'],
                    convertible=r['convertible'], convertible_made_strict=r['convertible_made_strict'], loss_final=P775['xs_reused_763'][f'{d}_{h}']['loss_final'])
    r = P775['arms'].get(f'{d}_{h}_{k}')
    return None if r is None else dict(source='775 post775 (reused)', strict_start=r['strict_start'], strict_final=r['strict_final'], lost=r['lost'], strict_final_set=r['strict_sets']['final'],
                                       convertible=r['convertible'], convertible_made_strict=r['convertible_made_strict'], loss_final=r['loss_final'], displacement_mm=r['displacement_mm'], steps=r['steps'])
res = {}
for a in S['order']:
    d, h, k = a.split('_'); fn = E / f'outputs/{RULE}/{d}/arms/final_{h}_s0_{k}.npz'
    if not fn.exists(): continue
    sp = start_npz(d, k, h); arm = json.loads((E / f'outputs/{RULE}/{d}/arms/arm_{h}_s0_{k}.json').read_text())
    sc = E / f'outputs/{RULE}/{d}/score777_{k}_{h}.json'
    if sc.exists(): z = json.loads(sc.read_text()); rs, rf = z['start'], z['final']
    else:
        rs = EV.evaluate(sp, h, f'{d}_{k}_start', None, MD); rf = EV.evaluate(fn, h, f'{d}_{k}_final777', sp, MD); sc.write_text(json.dumps(dict(start=rs, final=rf), indent=1, default=float))
    ra0 = rs['readout']['active']; ra1 = rf['readout']['active']; conv = rf['vs_start']['conversion_vs_identical_mask_start']
    B = json.loads((X775 / f'outputs/{d}/build775.json').read_text())[h]
    truth_loss = B['mt_start']['loss'] if k in ('MS', 'MT') else B['xt_start']['loss']
    surf = lambda r: {q: r['surface']['active'][q] for q in ('overlap_components', 'dist_area_weighted_median_mm', 'dist_area_weighted_p95_mm', 'area_within_30mm_fraction', 'reverse_skin_coverage_30mm')}
    row = dict(arm=a, dive=d, half=h, kind=k, strict_start=ra0[ST]['found'], strict_final=ra1[ST]['found'], t30_start=ra0[PB]['found'], t30_final=ra1[PB]['found'],
               strict_sets=dict(start=ra0[ST]['found_pipes'], final=ra1[ST]['found_pipes']), t30_sets=dict(start=ra0[PB]['found_pipes'], final=ra1[PB]['found_pipes']),
               lost=conv['start_strict_lost'], gained=sorted(set(ra1[ST]['found_pipes']) - set(ra0[ST]['found_pipes'])),
               convertible=sorted(set(conv['start_convertible_at30']) | set(conv['start_convertible_band60'])), convertible_made_strict=conv['convertible_made_strict'],
               displacement_mm=rf['vs_start']['deformation_all'].get('displacement_mm'), surface_start=surf(rs), surface_final=surf(rf),
               per_pipe_final={p: {q: v[q] for q in ('sideways_median_mm', 'height_median_mm', 'found')} for p, v in ra1[PB]['per_pipe'].items()},
               updates=arm['updates'], passes=arm['passes'], label=arm['label'], active_s=arm['active_s'], within_300=arm['within_300'], clamp_hits=arm['clamp_hits'],
               loss_start=arm['loss_start'], loss_final=arm['loss_final'], truth_loss_same_frames=truth_loss, final_below_truth=arm['loss_final'] < truth_loss,
               eps_applied=arm['eps_applied'], peak_vram=arm['peak_vram'], denied=arm['denied'], steps=step_summary(arm.get('steps')), old=old_cell(d, h, k))
    res[a] = row; print(a, {q: row[q] for q in ('strict_start', 'strict_final', 'lost', 'gained', 'convertible_made_strict', 'loss_start', 'loss_final', 'truth_loss_same_frames', 'label')},
                       'old:', row['old'] and {q: row['old'][q] for q in ('strict_start', 'strict_final', 'lost')}, flush=True)
mt = [r for r in res.values() if r['kind'] == 'MT']
man = None
if len(mt) == 2:
    stp = [s for r in mt for s in json.loads((E / f'outputs/{RULE}/{r["dive"]}/arms/arm_{r["half"]}_s0_MT.json').read_text())['steps']]
    ss = step_summary(stp); u1 = float(np.median([json.loads((E / f'outputs/{RULE}/{r["dive"]}/arms/arm_{r["half"]}_s0_MT.json').read_text())['steps'][0]['disp_median_mm'] for r in mt]))
    man = dict(pooled=ss, ratio=ss['median_low_over_top_step'], update1_median_mm=u1, per_arm_update1=[r['steps']['first_update_median_step_mm'] for r in mt],
               passed=ss['median_low_over_top_step'] <= .2 and u1 <= 2., bars='ratio <= 0.2 (775: 0.508), update-1 median <= 2 mm (775: 8.66)')
O1 = None if len(mt) < 2 else dict(per_arm={r['arm']: dict(strict_final=r['strict_final'], loss_start=r['loss_start'], loss_final=r['loss_final'],
                                                           ok=r['strict_final'] == 12 and r['loss_final'] <= r['loss_start'] + 1e-4) for r in mt})
if O1: O1['passed'] = all(v['ok'] for v in O1['per_arm'].values())
ms = [r for r in res.values() if r['kind'] == 'MS']; xs = [r for r in res.values() if r['kind'] == 'XS']
pc = sum(len(r['convertible']) for r in xs); pm = sum(len(r['convertible_made_strict']) for r in xs)
union = sorted(set().union(*[r['strict_sets']['final'] for r in xs])) if xs else []
union_start = sorted(set().union(*[r['strict_sets']['start'] for r in xs])) if xs else []
old_union = sorted(set().union(*[old_cell(d, h, 'XS')['strict_final_set'] for d, h in (('nov18', 'B'), ('nov25', 'B'), ('dec8', 'A'), ('dec8', 'B'), ('nov18', 'A'), ('nov25', 'A'))]))
missing = [a for a in S['order'] if a not in res]
if man is not None and not man['passed']: br = 'UNREALIZED'
elif O1 is None: br = 'pending'
elif not O1['passed'] or any(r['lost'] for r in ms): br = 'OPT-FAIL'
elif any(r['lost'] for r in xs): br = 'LAW'
elif len(xs) < 6 or len(ms) < 4: br = 'pending'
elif pm < pc / 2 or len(union) < 8: br = 'HOLD'
else: br = 'GO-REAL'
dec = dict(branch=br, manipulation=man, O1=O1, ms_lost={r['arm']: r['lost'] for r in ms}, xs_lost={r['arm']: r['lost'] for r in xs}, xs_pooled_convertible=pc, xs_pooled_made_strict=pm,
           xs_R7=(pm >= pc / 2) if pc else None, xs_union_final=union, xs_union_start=union_start, xs_union_n=len(union), old_xs_union_final_763=old_union, missing_arms=missing)
(E / f'outputs/{RULE}/post777.json').write_text(json.dumps(dict(arms=res, decision=dec), indent=1, default=float)); print(json.dumps({q: v for q, v in dec.items() if q != 'manipulation'}, default=float))
if man: print('manipulation', json.dumps({q: man[q] for q in ('ratio', 'update1_median_mm', 'per_arm_update1', 'passed')}))
if len(sys.argv) > 1 and sys.argv[1] == 'gate':
    g = dict(manipulation_passed=man['passed'], O1_passed=O1['passed']); (E / 'outputs/gate777.json').write_text(json.dumps(g))
    sys.exit(0 if g['manipulation_passed'] and g['O1_passed'] else (4 if not g['manipulation_passed'] else 3))
