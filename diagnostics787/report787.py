from pathlib import Path
import json,time,csv,hashlib
import numpy as np
E=Path(__file__).resolve().parents[1];O=E/'outputs';load=lambda n:json.loads((O/n).read_text())
rows=load('probes.json');read=load('readout.json');rnd=load('rounding.json');cost=load('cost.json');f=load('forecast.json');base=load('baseline.json');rays=read['rays'];rd=rnd['readout']
ci=json.loads((E/'provenance/ci_source.json').read_text())['workflow_runs'][0]
with (O/'grid.csv').open('w') as out:
 fields=['ray','h','reuse','delta','delta_over_O1','dot','remainder','relative_error']+list(rows[0]['changed_frames'])
 w=csv.DictWriter(out,fieldnames=fields);w.writeheader()
 for q in rows:w.writerow({**{k:q.get(k,False) for k in fields[:8]},**{k:len(q['changed_frames'][k]) if q['changed_frames'] is not None else 'unavailable' for k in fields[8:]}})
labels='; '.join(r+': '+', '.join(rays[r]['labels']) for r in rays)
meanframe=float(np.mean([t for q in rows for t in q['times_s']]));maxframe=max(t for q in rows for t in q['times_s']);replay=14*61*maxframe*1.2+15
wall=int((time.time()-(E/'.attempt_started').stat().st_mtime)/60)
s=f'''# 787 — Fixed-state gradient and branch probes
Status: complete        Worker: codex   Wall time: {wall//60}:{wall%60:02d}

## Pre-flight
Read MISSION first, ROADMAP, CAMPAIGNS/current plan, standing/latest decisions and physical facts; 784 RESULTS/Opus REVIEW, finite differences, signed gradients/raw directions/displacements and seals; 780 RESULTS/Opus REVIEW; source config plus Nov18, shared-frame, camera_model_v2 and CAD-mount READMEs. The source experiment outputs have no additional README. Published protocol SHA256 45676cb147ae680853832ab5c1902df35b1864ec7a9c5babfc1d764ec5890c92 and independent-review SHA256 3b45b8f55e25ac0050b8f40e422a54c4c81d8ce3dc63b061db3000f1924421a0 match exactly. The later 786 result closes its controlled law census; it neither changes these inputs nor invalidates this fixed-state question.

All four 787 review corrections applied: (1) target-free CPU cast/clamp/projection audit chose symmetric radii 0.001/0.01 for all rays, preserving the positive grid and evaluation count; (2) report all loss changes relative to 1e-4, log slopes and largest acceptable radius; (3) report R/norm shares and compare rays by actual predicted decreases; (4) price a parked frozen-visibility replay. `outputs/rounding.json` and `configs/grid.json` were sealed before pilot timing or new loss. Every 784 source/input identity and h=1 CPU reuse identity passed. Historical analytic-b1 finite differences are distinct evidence, never reused as raw-b1 probes.

## Summary
All 25 prescribed states completed on the exact 61 Nov18 B matched-law truth frames, with two h=1 losses reused by bitwise displacement identity.
The baseline loss is {base['loss']:.15f}; coefficients and initial parameter hashes restore after every disposable probe.
{labels}.
At h=0.001 full/batch Adam descend by −4.90e-6/−7.72e-8; plain gradient rises +3.14e-5. Position alone at h=1 rises +4.88e-4; opacity alone falls −3.39e-5.
Derivative inference remains qualified by the recorded branches/precision; central slopes across changed decisions validate no derivative.
The mixed-unit plain-gradient ray has predicted decrease {rd['R']:.2f} times the full-Adam ray at equal h; matched-decrease pairs are reported below.
No optimizer step, backward pass, amplitude solve, trajectory, real fit or reconstruction export ran.
Decision changed: local descent witnesses retain a separately priced step-control question for January; the detailed labels and magnitude limits below qualify that ranking. No optimizer is selected, 781 remains closed, and the frozen-visibility correctness test remains parked.

## Setup
Method/source: Yang et al., https://arxiv.org/abs/2503.06587; https://github.com/gavingavinchan/Unbiased_Surfel_sonar. Scientific renderer/core bytes equal 784/780 source, including `visibility_boundary_gradient=False`; observers return unchanged outputs. Source branch `exp/787-fixed-state-probes`, pre-science commit 83c85e5fd4a7e53cd131082a47c2cacaf931f3b2 (pushed). Archived scripts/grid in fork/diagnostics787; executable originals and seals in scripts/, configs/ and provenance/. Source CI: {ci['status']}/{ci['conclusion']}, run {ci['id']}. Final evidence identity is appended at closure.

Read-only interpreter: `/home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python`. One process/CPU worker and one numerical-library thread; GPU used. Original surfels float32, points and scalar accumulation float64. Adam.step, Trainer.step, coefficient profile and solve are raising guards; no optimizer or optimizer state is constructed. The one-process sequential order is prescribed, so no CPU pool. Independent CPU construction agrees with every saved GPU state (outputs/cpu_gpu_state_checks.json); baseline parity validates the original rendering path, without a new CPU renderer.

Keep 0.635 m edge, 21.3 mm pipe, CAD mount, camera_model_v2, 3 m and nominal 120°×20°. Nov18 40 mm start, −0.7° bearing and expanded [−25.5°,10.5°] aperture are inherited experimental settings, not calibrations; 40 mm is below the 57–66 mm working range. Inverse-crime truth evidence establishes no real transfer, final-loss attribution, stationary-point/global-minimum certificate or convergence. Real stays 0/12, with 0 accepted surfaces; no fixed-check credit/debt change.

Exact run metadata:
```text
{(E/'provenance/run_meta.txt').read_text().strip()}
```

## What was run
`prepare787.py` verifies hashes, reconstructs theta0 without rendering, sums the saved 61 signed gradients in float64 and constructs three rays. It uses one alpha={rd['alpha']:.12g}, ||g||={rd['gradient_norm']:.12g} and ||d_full||={rd['full_norm']:.12g}. These Euclidean norms concatenate metres, quaternion entries, log-scales, opacity logits and metre-valued points; this is a mixed-unit optimizer-chart diagnostic, not a natural physical metric. No group normalization or new epsilon.

At h=1e-4 the global rounding error exceeds 1% on every ray; both signs of 0.001/0.01 pass with no clamp/projection hits. Per-group errors, zero-entry counts and clamp counts are retained even when the whole ray passes. Positive 1e-4 losses remain descriptive precision-limited observations. CPU casting uses theta0+h*cast(direction), followed by original clamps/projection, matching audit784.py. The corrected execution order keeps each ray's +1e-4,+1e-3 and selected negative pair first; positive .01/.1/1 follow by radius, then the four group probes.

Four baseline pilot frames (including warm-up {f['pilot_frame_s'][0]:.3f} s; maximum post-warm-up {max(f['pilot_frame_s'][1:]):.3f} s) forecast {f['forecast_process_s']:.2f} GPU-process-s and CPU-s, below 520/1500. The forecast includes 1460 remaining frames, 20% headroom and 15 s closure. Actual internal process wall {cost['process_s']:.2f} s, CPU {cost['cpu_s']:.2f} s, peak VRAM {cost['peak_vram_bytes']/2**30:.3f} GiB. External import/exit timing is logs/cost_external.txt; total cgroup CPU is appended at closure. Caps remain 600 GPU-process-s /1800 CPU-s.

Per-frame memory/manual-pause/time guards run before bounded work; completed states checkpoint atomically. No native controller, pause change or new automatic restart/protection claim. No interruption, failed scientific attempt, repair or rerun occurred.

## Results
Main phone picture: **figs/787_loss_rays.png**; group picture: figs/787_group_loss.png. Both are diagnostic loss charts, not reconstructions. Captions in figs/captions.json. Tau={base['tau']:.3g}; L0 parity absolute error={abs(base['loss']-.22536421484552138):.3g}.

Actual saved rule-S directions are opacity-dominated (98.66% of full-ray squared norm), superseding the review's rate-based estimate. Squared-norm shares of each raw direction (percent; group units differ; group norms can be recovered as sqrt(share) times the recorded global norm):

|Ray|xyz|rotation|scaling|opacity|points|
|---|---:|---:|---:|---:|---:|
'''
for r,v in rd['rays'].items():s+='|'+r+'|'+'|'.join(f"{100*v['group_squared_norm_shares'][n]:.5g}" for n in ['xyz','rotation','scaling','opacity','points'])+'|\n'
s+='\nFull grid; inherited h=1 rows have unavailable branch categories, never assumed unchanged. All remainders are algebraic differences, not curvature. Full category counts/hashes and per-frame losses are in outputs/probes.json; compact counts in outputs/grid.csv.\n\n|Ray|h|ΔL|ΔL / 1e-4|g·Δactual|Remainder|relative error|changed visibility frames|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for q in rows:
 changed='unavailable' if q['changed_frames'] is None else len(set(q['changed_frames']['visibility_hidden']+q['changed_frames']['visibility_multiplicity']+q['changed_frames']['visibility_ok']+q['changed_frames']['visibility_bad']))
 s+=f"|{q['ray']}{' (reuse)' if q.get('reuse') else ''}|{q['h']:g}|{q['delta']:+.8g}|{q['delta_over_O1']:+.5g}|{q['dot']:+.7g}|{q['remainder']:+.7g}|{q['relative_error']:.4g}|{changed}|\n"
s+='\nDerivative comparisons at the rounding-selected symmetric pairs:\n\n|Ray|h|central D|actual-dot A|bar B|eligible|\n|---|---:|---:|---:|---:|---|\n'
for r,v in rays.items():
 for q in v['derivatives']:s+=f"|{r}|{q['h']:g}|{q['D']:+.8g}|{q['A']:+.8g}|{q['B']:.5g}|{q['eligible']}|\n"
s+='\nNo conditional-derivative mismatch label is inferred where eligibility fails. Hidden/multiplicity, ok/bad, output zero/saturation, dense-deposition support/return-zero and point validity/row/column cells have separate hashes/counts. The active matched-fallback deposits on a dense 200×256 image; there is no extra explicit hard row-deposition mask on that path. Internal smooth taper values are not claimed as additional binary branch records. Counts identify changed categories, not the cause of loss changes.\n\nLog–log least-squares slopes of |ΔL| versus |h| use all nonzero-displacement rows with <=1% relative error and |ΔL|>tau, separately by sign. They are descriptive across the listed radii; they are not smoothness proofs. Reused endpoints participate as realized losses.\n\n|Ray|positive slope/class|negative slope/class|largest positive h with ΔL≤1e-4|\n|---|---|---|---:|\n'
for r,v in rays.items():
 a,b=v['slopes']['1'],v['slopes']['-1'];s+=f"|{r}|{a['slope']} / {a['label']}|{b['slope']} / {b['label']}|{v['largest_positive_under_O1']}|\n"
s+='\nMatched predicted-decrease comparisons: nearest positive Adam radius in log |g·Δactual| for each resolved plain-gradient radius. The mismatch factor is >=1; sparse grid pairs do not prove equal-size effects.\n\n|gradient h|Adam ray|Adam h|mismatch factor|gradient ΔL|Adam ΔL|\n|---:|---|---:|---:|---:|---:|\n'
for q in read['matched_predicted_decrease']:s+=f"|{q['grad_h']:g}|{q['adam_ray']}|{q['adam_h']:g}|{q['mismatch_factor']:.4g}|{q['grad_delta']:+.7g}|{q['adam_delta']:+.7g}|\n"
s+='\nActual full-radius changes, kept in separate physical/chart units:\n\n|ray|largest xyz vector mm|largest point vector mm|largest quaternion component|largest log-scale change|largest opacity-logit change|\n|---|---:|---:|---:|---:|---:|\n'
disp=np.load(O/'displacements.npz')
for i,q in enumerate(rows):
 if q['ray'] in rays and q['h']==1:
  v=lambda n:disp[f'{i}_{n}'];s+=f"|{q['ray']}|{1000*np.linalg.norm(v('xyz'),axis=-1).max():.6g}|{1000*np.linalg.norm(v('points'),axis=-1).max():.6g}|{np.abs(v('rotation')).max():.6g}|{np.abs(v('scaling')).max():.6g}|{np.abs(v('opacity')).max():.6g}|\n"
s+=f'''
Inherited points-only h=1 evidence stays separate: full −3.17919396e-9; first batch exactly 0 because its point direction is zero. Historical analytic-b1 h=±.005/±.01 losses in 784 are not identical to this raw rounded b1 ray. Group probes cannot be added into a causal joint-loss decomposition.

## Failures and dead ends
The positive 1e-4 grid lies below the sealed 1% displacement fidelity bar. Branch changes block derivative validation at larger eligible-precision radii; this was expected because the analytic gradient holds visibility fixed. Realized decreases/increases remain valid observations. Plain-gradient h=0.001 rises 0.314 of the allowance, versus 2.77 allowances at h=0.01. Small-radius branch-limited rises do not demote step control; all costs are shown in allowance units. No full-rate uphill observation proves every optimizer fails.

## Next steps (ranked)
1. Carry only the reported local labels and matched-decrease/magnitude qualifications to the 3 January ranking; step control/warm-up is a separately priced question, not released here.
2. A frozen-visibility replay is the direct derivative follow-up: save theta0 per-frame decisions, replay through an experiment-local hook, require bitwise baseline parity, and repeat the sealed symmetric radii. Two baseline/parity passes plus 12 signed ray passes cost 854 frame evaluations. Measured new-probe mean/max frame times are {meanframe:.5f}/{maxframe:.5f} s; rendering alone is {854*meanframe:.1f} s at the mean, or {854*maxframe:.1f} s at the observed maximum. A conservative provisional total is {replay:.1f} GPU-process-s (max ×1.2 plus 15 s), before separately priced hook engineering/regression. This is a forecast, not new authorization or an implemented replay. A perturbed-truth 5 mm/2° test remains a different alternative.
3. Keep 781, optimizer trajectories, epsilon variants, real fitting and corner work parked. No reconstruction export or fixed-check credit.

## Reproduce
From this experiment directory with the recorded read-only datasets/interpreter:
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python
"$PY" -B scripts/prepare787.py
# Recreate/verify provenance/source_seal.json against the archived source before compute.
scripts/run.sh > logs/probe.txt 2>&1
MPLCONFIGDIR="$PWD/.mplconfig" "$PY" -B scripts/analyze787.py > logs/readout.txt
"$PY" -B scripts/check_cpu_states.py
"$PY" -B scripts/report787.py
```
The GPU command requires a fresh authorized reproduction; it is not an automatic second funded run. The last three commands reproduce every reported metric/chart from saved arrays without GPU use. Input SHA256s: provenance/inputs.json; sealed source/grid identities: provenance/source_seal.json. Diagnostic states/directions/displacements and per-frame signatures are saved under outputs/, not exported as a reconstruction.

## Questions for Gavin
None.
'''
(E/'RESULTS.md').write_text(s)
(E/'run.json').write_text(json.dumps(dict(harness_commit=(E/'provenance/harness_commit.txt').read_text().strip(),fork_branch='exp/787-fixed-state-probes',fork_commit='83c85e5fd4a7e53cd131082a47c2cacaf931f3b2',dataset_versions=['real_cube_nov18_ballpose_v1','cube_frame_three_dives_v1','camera_model_v2','784 exact saved matched-law truth'],config_path='configs/fit780_nov18_MT_S.json',metrics=dict(labels={r:v['labels'] for r,v in rays.items()},cost=cost,baseline=base['loss'],R=rd['R'])),indent=2))
