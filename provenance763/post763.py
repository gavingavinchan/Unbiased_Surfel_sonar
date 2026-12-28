"""763 post-processing (evaluation only, CPU): score starts/finals (eval771.evaluate, active mask, actual-skin exports), S4/R7 decision,
step-6 displacement along the mean TRAIN view, arm records (S3 update displacement/clamps), held-out TRUE-start resamples,
sim-vs-real table, run.json metrics."""
import sys, json, csv, re, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; R = E.parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
DIVES = ('nov25', 'dec8', 'nov18'); MD = E / 'outputs/meshes'; MD.mkdir(exist_ok=True)
ST = 'strict_historical_lib744_10mm_2deg'; PB = 'published30_pipe_table_v1'
res = {}
for d in DIVES:
    C = json.loads((E / f'configs/fit763_{d}.json').read_text()); S = np.array(json.loads(Path(C['frame_json']).read_text())['dives'][d]['shared_from_dive'])
    rows = list(csv.DictReader(open(C['poses_csv'])))
    rows = {int(r['timestamp_ms']): r for r in rows} if 'timestamp_ms' in rows[0] else {int(re.findall(r'(\d+)\.png', r['sonar_path'])[0]): r for r in rows}
    for h in 'AB':
        O = E / f'outputs/{d}'; s0 = E / f'outputs/start_{d}_{h}.npz'; sp = O / f'start763_{h}.npz'; fn = O / f'arms/final_{h}_s0_TRUE.npz'
        rs = EV.evaluate(sp, h, f'{d}_start', s0, MD); rf = EV.evaluate(fn, h, f'{d}_final_TRUE', sp, MD)
        for lab, r in (('start', rs), ('final_TRUE', rf)): (O / f'score763_{lab}_{h}.json').write_text(json.dumps(r, indent=1, default=float))
        arm = json.loads((O / f'arms/arm_{h}_s0_TRUE.json').read_text())
        # step 6: segment-centroid displacement along mean TRAIN view (negative = toward sonar)
        g0 = EV.load_map(sp); g = EV.load_map(fn); ts = np.load(sp)['timestamps_ms'][::8]
        pos = np.array([(S @ np.array([[float(rows[int(t)][f'T{i}{j}']) for j in range(4)] for i in range(4)]))[:3, 3] for t in ts]); per = {}
        m_act, _ = EV.surviving_mask(g)
        for sid in sorted(set(g0['ids'][:, 0].tolist())):
            m = g0['ids'][:, 0] == sid; c0 = g0['xyz'][m].mean(0); c1 = g['xyz'][m].mean(0); c1s = g['xyz'][m & m_act].mean(0) if (m & m_act).any() else c1 * np.nan
            u = c0 - pos; u /= np.linalg.norm(u, axis=1, keepdims=True); u = u.mean(0); u /= np.linalg.norm(u)
            dist = [np.linalg.norm(np.cross(c0 - a, (b - a) / np.linalg.norm(b - a))) for _, _, a, b in EV.PT.PIPES]
            per.setdefault(EV.PT_NAMES[int(np.argmin(dist))], []).append(dict(segment=sid, along_view_mm=float((c1 - c0) @ u * 1e3), total_mm=float(np.linalg.norm(c1 - c0) * 1e3),
                                                                                 surviving_vs_all_centroid_mm=float(np.linalg.norm(c1s - c1) * 1e3)))
        step6 = {p: dict(segments=len(v), median_along_view_mm=float(np.median([x['along_view_mm'] for x in v])), median_total_mm=float(np.median([x['total_mm'] for x in v])),
                         median_surviving_vs_all_mm=float(np.nanmedian([x['surviving_vs_all_centroid_mm'] for x in v])), rows=v) for p, v in per.items()}
        recs = arm['records']; dm = [x.get('disp_median_mm') for x in recs]; dp = [x.get('disp_p95_mm') for x in recs]
        ra0 = rs['readout']['active']; ra1 = rf['readout']['active']; ru0 = EV.readout(EV.load_map(s0))[0]
        conv = rf['vs_start']['conversion_vs_identical_mask_start']; convu = EV.conversion(ru0, ra1)
        res[f'{d}_{h}'] = dict(dive=d, half=h,
            strict_unmasked_converted=ru0[ST]['found'], strict_start=ra0[ST]['found'], strict_final=ra1[ST]['found'],
            t30_unmasked_converted=ru0[PB]['found'], t30_start=ra0[PB]['found'], t30_final=ra1[PB]['found'],
            strict_sets=dict(start=ra0[ST]['found_pipes'], final=ra1[ST]['found_pipes'], unmasked_converted=ru0[ST]['found_pipes']),
            t30_sets=dict(start=ra0[PB]['found_pipes'], final=ra1[PB]['found_pipes']),
            lost_vs_identical_start=conv['start_strict_lost'], lost_vs_unmasked=convu['start_strict_lost'], gained=sorted(set(ra1[ST]['found_pipes']) - set(ra0[ST]['found_pipes'])),
            convertible=sorted(set(conv['start_convertible_at30']) | set(conv['start_convertible_band60'])), convertible_made_strict=conv['convertible_made_strict'],
            convertible_unmasked=sorted(set(convu['start_convertible_at30']) | set(convu['start_convertible_band60'])), convertible_made_strict_unmasked=convu['convertible_made_strict'],
            strict_gained_outside_convertible=conv['strict_gained_outside_convertible'], signed_sideways_mm={p: v['change'] for p, v in conv['signed_sideways_mm'].items()},
            per_pipe_final={p: {k: v[k] for k in ('sideways_median_mm', 'height_median_mm', 'heading_deg', 'covered_m', 'covered3d_m', 'found')} for p, v in ra1[PB]['per_pipe'].items()},
            per_pipe_start={p: {k: v[k] for k in ('sideways_median_mm', 'height_median_mm', 'heading_deg', 'covered_m', 'covered3d_m', 'found')} for p, v in ra0[PB]['per_pipe'].items()},
            surface_start={k: rs['surface']['active'][k] for k in ('quads', 'overlap_components', 'dist_area_weighted_median_mm', 'dist_area_weighted_p95_mm', 'area_within_10mm_fraction', 'area_within_30mm_fraction', 'reverse_skin_coverage_10mm', 'reverse_skin_coverage_30mm')},
            surface_final={k: rf['surface']['active'][k] for k in ('quads', 'overlap_components', 'dist_area_weighted_median_mm', 'dist_area_weighted_p95_mm', 'area_within_10mm_fraction', 'area_within_30mm_fraction', 'reverse_skin_coverage_10mm', 'reverse_skin_coverage_30mm')},
            covered3d_final_m=float(sum(v['covered3d_m'] for v in ra1[PB]['per_pipe'].values())), covered3d_start_m=float(sum(v['covered3d_m'] for v in ra0[PB]['per_pipe'].values())),
            mask=dict(start=rs['mask'], final=rf['mask']), deformation=rf['vs_start']['deformation_all'],
            arm=dict(updates=arm['updates'], passes=arm['passes'], complete_passes=arm['complete_passes'], label=arm['label'], active_s=arm['active_s'], within_300=arm['within_300'],
                     loss_start=arm['loss_start'], loss_final=arm['loss_final'], clamp_hits=arm['clamp_hits'], peak_vram=arm['peak_vram'], denied=arm['denied'],
                     update_disp_median_mm=dict(median=float(np.median([x for x in dm if x is not None])) if any(x is not None for x in dm) else None,
                                                last_pass=float(np.median([x for x in dm[-max(1, len(dm) // max(1, arm['complete_passes'] or 1)):] if x is not None])) if any(x is not None for x in dm) else None),
                     update_disp_p95_mm=(float(np.median([x for x in dp if x is not None])) if any(x is not None for x in dp) else None), record_keys=sorted(recs[0].keys()) if recs else []),
            step6=step6, meshes=rf.get('mesh'))
        print(d, h, {k: res[f'{d}_{h}'][k] for k in ('strict_start', 'strict_final', 't30_start', 't30_final', 'lost_vs_identical_start', 'gained', 'convertible', 'convertible_made_strict')}, flush=True)
# held-out: TRUE - start, 4000 five-second block resamples, seed 758
ho = {}
for d in DIVES:
    D = E / f'outputs/{d}/heldout'
    for fit, on in (('A', 'B'), ('B', 'A')):
        z = {'start': np.load(D / f'pred_start763_{fit}_on_{on}.npz'), 'TRUE': np.load(D / f'pred_final_{fit}_s0_TRUE_on_{on}.npz')}
        ts = z['start']['ts']; yy = z['start']['yy']; assert np.array_equal(ts, z['TRUE']['ts'])
        sse = {k: z[k]['sse'] for k in z}; cut = {k: float(1 - sse[k].sum() / yy.sum()) for k in z}
        blk = ((ts - ts.min()) // 5000).astype(int); ub = np.unique(blk); idx = [np.where(blk == b)[0] for b in ub]; rng = np.random.default_rng(758); dd = []
        for _ in range(4000):
            s = np.concatenate([idx[i] for i in rng.integers(0, len(ub), len(ub))]); dd.append((1 - sse['TRUE'][s].sum() / yy[s].sum()) - (1 - sse['start'][s].sum() / yy[s].sum()))
        ho[f'{d}_{fit}_predicts_{on}'] = dict(frames=int(len(ts)), blocks=int(len(ub)), cut=cut, true_minus_start=cut['TRUE'] - cut['start'], ci95=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))])
        print(d, fit, '->', on, ho[f'{d}_{fit}_predicts_{on}'], flush=True)
# decisions (sealed in seal763.success)
halves = list(res.values())
sim_pass = all(r['strict_final'] >= 8 for r in halves) and all(not r['lost_vs_identical_start'] for r in halves)
union = sorted(set().union(*[set(r['strict_sets']['final']) for r in halves])); union_start = sorted(set().union(*[set(r['strict_sets']['start']) for r in halves]))
pooled_conv = sum(len(r['convertible']) for r in halves); pooled_made = sum(len(r['convertible_made_strict']) for r in halves)
refines = all(not r['lost_vs_identical_start'] for r in halves) and pooled_conv > 0 and pooled_made >= pooled_conv / 2
dec = dict(sim_pass=sim_pass, halves_reaching_8=sum(r['strict_final'] >= 8 for r in halves), union_strict_final=union, union_count=len(union), union_start=union_start, union_start_count=len(union_start),
           union_8_of_12=len(union) >= 8, any_start_strict_lost=any(r['lost_vs_identical_start'] for r in halves), pooled_convertible=pooled_conv, pooled_convertible_made_strict=pooled_made,
           refines_in_simulation=refines, coverage_limited=(not sim_pass) and refines)
# real rows (saved, nothing refit)
real = json.loads((next((R / 'experiments').glob('760-*')) / 'outputs/three_dive_table.json').read_text())
out = dict(halves=res, heldout=ho, decision=dec, real_three_dive_table=real)
(E / 'outputs/post763.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(dec, indent=1))
