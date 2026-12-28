"""775 post-processing (CPU, evaluation only): score every finished arm with 763's eval771.evaluate unchanged, reuse 763 XS rows byte-for-byte
from post763.json, step-size readout summary, sealed decision. Runs on whatever arms exist (incremental)."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'; P763 = json.loads((X / 'outputs/post763.json').read_text())
L763 = {r['half']: r for r in json.loads((X / 'outputs/diag/loss_table763.json').read_text())}
S = json.loads((E / 'configs/seal775.json').read_text()); MD = E / 'outputs/meshes'; MD.mkdir(exist_ok=True)
ST = 'strict_historical_lib744_10mm_2deg'; PB = 'published30_pipe_table_v1'
def step_summary(steps):
    """Sealed step readout. Repair R1: uses rank deciles when recorded; for arms run before R1 (nov18_B_MS, nov18_B_MT) the lowest NON-EMPTY
    value bucket stands in for the lowest decile (tied zero-gradient edges left buckets empty)."""
    if not steps: return None
    def low(s, key):
        if 'rank_' + key in s: return s['rank_' + key]
        v = s[key]; i = next(i for i in range(10) if s['n_by_decile'][i] > 0); return v[i:] + [v[-1]] * i, i
    fr, ratio, share, meds, zf, zs, src = [], [], [], [], [], [], set()
    for s in steps:
        if 'rank_disp_median_mm_by_decile' in s:
            m = s['rank_disp_median_mm_by_decile']; sm = s['rank_disp_sum_mm_by_decile']; f = s['rank_frac_low_decile_ge1mm']; src.add('rank'); zf.append(s['zero_grad_frac']); zs.append(s['zero_grad_disp_share'])
        else:
            i = next(i for i in range(10) if s['n_by_decile'][i] > 0); m = s['disp_median_mm_by_decile'][i:]; sm = s['disp_sum_mm_by_decile'][i:]; f = float('nan') if i else s['frac_low_decile_ge1mm']; src.add('value-bucket')
        fr.append(f); ratio.append(m[0] / max(m[-1], 1e-12)); share.append(sm[0] / max(sum(sm), 1e-12)); meds.append(s['disp_median_mm'])
    fr = np.array(fr, float)
    return dict(updates=len(steps), decile_source=sorted(src), median_frac_low_decile_ge1mm=float(np.nanmedian(fr)) if np.isfinite(fr).any() else None,
                frac_low_available_updates=int(np.isfinite(fr).sum()), median_low_over_top_step=float(np.median(ratio)), median_low_share_of_displacement=float(np.median(share)),
                first_update_median_step_mm=float(steps[0]['disp_median_mm']), last_update_median_step_mm=float(steps[-1]['disp_median_mm']), median_step_mm=float(np.median(meds)),
                median_zero_grad_frac=float(np.median(zf)) if zf else None, median_zero_grad_disp_share=float(np.median(zs)) if zs else None)
res = {}
for a in S['order']:
    d, h, k = a.split('_'); fn = E / f'outputs/{d}/arms/final_{h}_s0_{k}.npz'
    if not fn.exists(): continue
    sp = E / f'outputs/{d}/{k.lower()}_start_{h}.npz'; arm = json.loads((E / f'outputs/{d}/arms/arm_{h}_s0_{k}.json').read_text())
    rs = EV.evaluate(sp, h, f'{d}_{k}_start', None, MD); rf = EV.evaluate(fn, h, f'{d}_{k}_final', sp, MD)
    (E / f'outputs/{d}/score775_{k}_{h}.json').write_text(json.dumps(dict(start=rs, final=rf), indent=1, default=float))
    ra0 = rs['readout']['active']; ra1 = rf['readout']['active']; conv = rf['vs_start']['conversion_vs_identical_mask_start']
    B = json.loads((E / f'outputs/{d}/build775.json').read_text())[h]
    truth_loss = B['mt_start']['loss'] if k in ('MS', 'MT') else B['xt_start']['loss']
    surf = lambda r: {q: r['surface']['active'][q] for q in ('overlap_components', 'dist_area_weighted_median_mm', 'dist_area_weighted_p95_mm', 'area_within_30mm_fraction', 'reverse_skin_coverage_30mm')}
    row = dict(arm=a, dive=d, half=h, kind=k, strict_start=ra0[ST]['found'], strict_final=ra1[ST]['found'], t30_start=ra0[PB]['found'], t30_final=ra1[PB]['found'],
               strict_sets=dict(start=ra0[ST]['found_pipes'], final=ra1[ST]['found_pipes']), t30_sets=dict(start=ra0[PB]['found_pipes'], final=ra1[PB]['found_pipes']),
               lost=conv['start_strict_lost'], gained=sorted(set(ra1[ST]['found_pipes']) - set(ra0[ST]['found_pipes'])),
               convertible=sorted(set(conv['start_convertible_at30']) | set(conv['start_convertible_band60'])), convertible_made_strict=conv['convertible_made_strict'],
               displacement_mm=rf['vs_start']['deformation_all'].get('displacement_mm'), normal_deg=rf['vs_start']['deformation_all'].get('normal_angle_deg'),
               surface_start=surf(rs), surface_final=surf(rf), mask=rf['mask'],
               per_pipe_final={p: {q: v[q] for q in ('sideways_median_mm', 'height_median_mm', 'heading_deg', 'found')} for p, v in ra1[PB]['per_pipe'].items()},
               updates=arm['updates'], passes=arm['passes'], label=arm['label'], active_s=arm['active_s'], within_300=arm['within_300'], clamp_hits=arm['clamp_hits'],
               loss_start=arm['loss_start'], loss_final=arm['loss_final'], truth_loss_same_frames=truth_loss, final_below_truth=arm['loss_final'] < truth_loss,
               peak_vram=arm['peak_vram'], denied=arm['denied'], steps=step_summary(arm.get('steps')))
    res[a] = row; print(a, {q: row[q] for q in ('strict_start', 'strict_final', 'lost', 'gained', 'convertible_made_strict', 'loss_start', 'loss_final', 'truth_loss_same_frames', 'label')}, flush=True)
# XS rows reused from 763 (not rerun)
xs = {f'{r["dive"]}_{r["half"]}': dict(strict_start=r['strict_start'], strict_final=r['strict_final'], lost=r['lost_vs_identical_start'], convertible=r['convertible'],
       convertible_made_strict=r['convertible_made_strict'], label=r['arm']['label'], loss_start=L763[f'{r["dive"]}_{r["half"]}']['start'], loss_final=L763[f'{r["dive"]}_{r["half"]}']['final'],
       truth_loss_same_frames=L763[f'{r["dive"]}_{r["half"]}']['truth']) for r in P763['halves'].values()}
# sealed decision
ms = [r for a, r in res.items() if r['kind'] == 'MS']; mt = [r for a, r in res.items() if r['kind'] == 'MT']
ms_lost = any(r['lost'] for r in ms); mt_lost = any(r['strict_final'] < 12 for r in mt)
pc = sum(len(r['convertible']) for r in ms); pm = sum(len(r['convertible_made_strict']) for r in ms)
missing = [a for a in S['order'] if a not in res]
if ms_lost or mt_lost: br = 'F'
elif pc and pm >= pc / 2: br = 'L'
else: br = 'H'
stp = [s for r in mt for s in json.loads((E / f'outputs/{r["dive"]}/arms/arm_{r["half"]}_s0_MT.json').read_text())['steps']]
ss = step_summary(stp); step_opt = bool(ss and ss['median_frac_low_decile_ge1mm'] is not None and ss['median_frac_low_decile_ge1mm'] > .5 and ss['median_low_over_top_step'] >= .5)
dec = dict(branch=br, ms_any_start_strict_lost=ms_lost, mt_any_strict_lost=mt_lost, pooled_convertible=pc, pooled_made_strict=pm, missing_arms=missing,
           mt_pooled_steps=ss, step_rule_names=('optimizer change' if step_opt else 'constrained representation') if br == 'F' else 'n/a (branch not F)')
out = dict(arms=res, xs_reused_763=xs, decision=dec)
(E / 'outputs/post775.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(dec, indent=1, default=float))
