import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import json,numpy as np,matplotlib.pyplot as plt
E=Path(__file__).resolve().parents[1]; O=E/'outputs'; F=E/'figs';F.mkdir(exist_ok=True)
read=lambda n:json.loads((O/n).read_text())
r=read('realized.json'); dec=read('decision.json'); noise=read('noise.json'); fd=read('finite_difference.json'); co=read('cost.json'); b=read('baseline.json'); rep=read('reproduction.json'); ip=read('inputs.json')
names=['full','b1','full_points','b1_points'];labels=['All frames\nall parameters','First batch\nall parameters','All frames\npoints only','First batch\npoints only']
y=[r[k]['delta'] for k in names]
fig,ax=plt.subplots(figsize=(7,7)); fig.subplots_adjust(left=.2,bottom=.24,top=.79,right=.97)
colors=['#be5148' if v>dec['tau'] else '#397c9e' for v in y];bars=ax.bar(range(4),y,color=colors,width=.7)
ax.axhline(0,color='black',lw=.7); ax.axhline(dec['tau'],color='#d39a00',ls='--',label=f"Tolerance = {dec['tau']:.1g}")
ax.set_xticks(range(4),labels,fontsize=11);ax.set_ylabel('Change in normalized frozen-coefficient loss',fontsize=11)
for bar,v in zip(bars,y):ax.annotate(f'{v:+.6f}',(bar.get_x()+bar.get_width()/2,v),xytext=(0,8 if abs(v)<1e-7 else (6 if v>0 else -16)),textcoords='offset points',ha='center',fontsize=11)
ax.set_ylim(min(0,min(y))*1.4,max(y)*1.35);ax.legend(fontsize=10,loc='upper right');fig.suptitle('First-step audit: '+', '.join(dec['labels']),fontsize=16,y=.95)
fig.text(.5,.845,'Simulated cube, 61 Nov18 frames\nPositive means worse; no optimizer trajectory',ha='center',fontsize=12)
fig.text(.5,.06,'Points are additive echoes, separate from the surface.\nEach trial uses the same start and frozen amplitudes.',ha='center',fontsize=11)
fig.savefig(F/'784_realized_loss.png',dpi=140);plt.close(fig)
caption='Four disposable first-step tests on the simulated PVC cube, scored on all 61 sonar frames. Red bars increase loss; blue bars reduce it, and the dashed gold line is the numerical tolerance. A safe first step would stay below that line. '+('Both complete steps increase loss, so reducing step size is a better local lead than changing batch size alone.' if 'STEP-RISK' in dec['labels'] else 'The bars separate the full-frame and original first-batch hypotheses without fitting a new map.')
(F/'captions.json').write_text(json.dumps({'784_realized_loss.png':caption},indent=2))
availability=read('availability.json')
rows='\n'.join(f"|{n}|{v['loss']:.12f}|{v['delta']:+.9g}|{v['g_dot_realized_d']:+.9g}|{v['curvature_remainder']:+.9g}|{False}|" for n,v in r.items())
nrows='\n'.join(f"|{n}|{v['f']:.6f}|{v['rho']:.6g}|{v['full_norm']:.6g}|{v['rms_batch_norm']:.6g}|{v['zero_share']:.5f}|" for n,v in noise.items())
fdrows='\n'.join(f"|{n}|{v['analytic']:+.8g}|{p['h']}|{p['derivative']:+.8g}|{p['within_bar']}|{len(p['boundary_frames'])}|" for n,v in fd.items() for p in v['probes'])
# Precision-aware sign readout: floating summation error bound. No risk label depends on signs.
g=np.load(O/'gradients.npz'); ds=np.load(O/'directions.npz');w=np.array(ip['weights']); signs={}
for n in noise:
 full=g[n].sum(0);d=ds['batch_'+n]; terms=(d*full).reshape(16,-1);dots=terms.sum(1); eps=np.finfo(float).eps; gamma=terms.shape[1]*eps/(1-terms.shape[1]*eps);tol=gamma*np.abs(terms).sum(1); valid=(np.abs(dots)>tol)&(np.linalg.norm(d.reshape(16,-1),axis=1)>0)
 signs[n]=dict(dot=dots.tolist(),sum_roundoff_bound=tol.tolist(),unavailable_weight=float(w[~valid].sum()),non_descent_weight=float(w[valid&(dots>=0)].sum()))
(O/'precision_signs.json').write_text(json.dumps(signs,indent=2))
pref=(E/'RESULTS.md').read_text().split('## Summary')[0];pref=pref.replace('Status: in progress','Status: complete').replace('Wall time: 0:06','Wall time: WALLTIME')
text=pref+f'''## Summary
The corrected fixed-state audit completed on all 61 Nov18 B matched-law truth TRAIN frames.
No optimizer step, amplitude refit, new epsilon, real evaluation or map was produced.
Verdict: {', '.join(dec['labels'])}; the full-frame and first-batch loss changes are {r['full']['delta']:+.7f} and {r['b1']['delta']:+.7f}.
Points-only changes are {r['full_points']['delta']:+.7f} and {r['b1_points']['delta']:+.7f}.
Signed per-frame gradients aggregate within the sealed bars; historical scale/opacity first steps and quantiles reproduce.
Joint derivative split unavailable from boundary crossings/numeric failure. The prescribed first-batch point direction is exactly zero: its passing numeric identity supplies no directional validation. Full-batch points have a small nonzero gradient but no dedicated sealed derivative probe.
This is local inverse-crime simulation evidence, not convergence, transfer or final-loss attribution.
Decision changed: {', '.join(dec['labels'])} ranks the corresponding January causal tests only. No optimizer is selected; 781 and all trajectories remain parked.

## Setup
Method: Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587; fork https://github.com/gavingavinchan/Unbiased_Surfel_sonar.
Scientific base 0f17e2b5b1ff0e4295e4441cd826853a09584c72; experiment branch exp/784-fixed-gradient-audit. Implementation/source identities: provenance/seal.json, provenance/preflight.json and git history. No old experiment/submodule modified.
Read-only Python interpreter: experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python. One process/CPU worker, one library thread; GPU used, peak allocation {co['peak_vram_bytes']/2**30:.3f} GiB. The sequential gradient path needs no CPU pool.
GPU-process internal wall {co['process_s']:.2f} s; CPU {co['cpu_s']:.2f} s. External process timing in logs/cost_external.txt is the charged cost including imports/exit. The four-frame forecast was {read('forecast.json')['forecast_process_s']:.2f} s, below 250 s; entire cap 300 s. Point reuse passed bitwise on all four timing frames. No CPU/GPU duplicate algorithm was introduced; exact historical-update regression validates the inherited GPU path.
Native worker protection is inherited, with per-frame 4 GiB host-memory/manual-pause guards and bounded 295-s process timeout. No native controller invoked and no pause changed; no new claim of automatic restart protection.

Run metadata:
```
{(E/'provenance/run_meta.txt').read_text().strip()}
```

## What was run
`scripts/preflight.py` verifies protocol, review, renderer/core against 780 scientific source, config equality and all input SHA256 identities. `scripts/run.sh` runs the sealed audit once. Signed gradients at the exact saved truth construction use the original frozen profile coefficients and total energy {ip['energy']:.12g}. TRAIN timestamps match the saved profile exactly; 15 four-frame batches and one singleton match original seed-0 epoch records, including N/n scaling.
The original float32 scaled losses are separately backpropagated on the original first batch. First Adam moments/rounding are reproduced analytically, then scale/opacity absolute deltas and all recorded step quantiles are compared to update1_B_MT.npz. The optimizer step is replaced with a function that raises.
All four realized steps pass the original scale/opacity clamps and 20-mm point projection. Points-only probes reuse the fixed surfel channels after four-frame bitwise verification; joint probes render both channels. All loss sums use float64 and include the unchanged coefficient penalty.
Source was committed/sealed before timing or statistics; protocol amended with all five review corrections before execution. The realized bars use the review replacements; f/rho never assign a label.

## Results
Main phone picture: figs/784_realized_loss.png; captions: figs/captions.json.
Baseline loss {b['loss']:.12f}; repeated loss {b['repeat']:.12f}; saved profile loss {b['profile_loss']:.12f}. Tolerance tau={dec['tau']:.12g}.

|Probe|Loss|Delta loss|g dot realized displacement|Remainder|Derivative split valid|
|---|---:|---:|---:|---:|---|
{rows}

All derivative splits are unavailable (see outputs/availability.json): the raw points split_available=True flag records a numeric zero identity and is explicitly superseded. Dots and remainders are algebraic descriptive values when the derivative split is unavailable. First-order terms use the actual rounded/projected displacement. Raw analytic-direction dots are separately saved in realized.json. Labels use only realized changes and tau, with points qualifying only when their own uphill change supplies at least half of an uphill complete step.

|Group|f|null-adjusted rho|Full gradient norm|RMS batch norm|Per-frame zero share|
|---|---:|---:|---:|---:|---:|
{nrows}

Null f=15.25/16.25=0.938462 for every group. Different group norms have different units; do not compare them as loss contributions. Full signed arrays, weights, group dots and directions are saved in outputs/gradients.npz, inputs.json, noise.json, directions.npz. Precision-limited/zero signs are unavailable in outputs/precision_signs.json, which supersedes the raw descriptive >=0 counts in noise.json.
Aggregation maxabs: {max(v['aggregation_maxabs'] for v in noise.values()):.3g}; worst relative L2: {max(v['aggregation_relL2'] for v in noise.values()):.3g}. Historical update1 maxabs: {max(v['maxabs'] for v in rep.values()):.3g}; quantile maxabs: {max(v['quantile_maxabs'] for v in rep.values()):.3g}.

|Direction|Analytic derivative|h|Central difference|Numeric bar passes|Changed boundary frames|
|---|---:|---:|---:|---|---:|
{fdrows}

Boundary signatures compare exact per-sample visibility hidden/multiplicity/ok/bad decisions, renderer zero/saturation masks, and point validity/bilinear cells against the initial frame. Any changed signature invalidates that split. This is conservative: a support-mask change alone may invalidate an otherwise numerically agreeing check. State and coefficient hashes are restored after every disposable probe. No nonfinite gradients were zeroed.

Reusable artifacts: inputs.json (coefficients, normalization, timestamps, permutations, initial hashes), gradients.npz, directions.npz, realized_raw_directions.npz, realized_displacements.npz, finite_difference.json, reproduction.json, baseline.json, realized.json, decision.json, cost.json and forecast.json. No exported map or mesh.

## Failures and dead ends
Post-run availability qualification corrects the raw script's points valid=True: the original first-batch point direction is zero, so the check is vacuous. Saved raw files are preserved; scripts/qualify784.py records the correction and verifies the zero direction from saved arrays without GPU work. Realized STEP-RISK is unchanged. A gh CLI branch-filter option was unsupported; the CI query used the API instead.
The queue-relative protocol filename is missing; recovery from staged bytes verified the exact required hash. The run logged a harmless PyTorch scalar-conversion warning; no numerical correction or scientific rerun was made. Boundary-crossing derivative splits are unavailable as recorded above; no radius was adapted. Fixed coefficients omit later S1 changes, and a first-step probe cannot identify the cause of final excess.

## Next steps (ranked)
1. Carry the realized labels to the 3 January decision: STEP-RISK suggests rate decay/step cap/trust region; NOISE-RISK suggests full/larger batches; POINT-RISK suggests point epsilon/freeze. Only labels actually reported above are nominated by this audit.
2. Keep all such causal trajectories parked pending that decision. No real-check debt or map credit; real remains 0/12.

## Reproduce
From this experiment directory, with the recorded read-only inputs and interpreter:
```bash
python3 scripts/preflight.py
scripts/run.sh > logs/audit.log 2>&1
python3 scripts/qualify784.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mplconfig" /home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python -B scripts/report784.py
```
The sealed GPU command is for a fresh authorized reproduction, not an automatic additional funded run. Figures/tables can be regenerated from saved arrays using only the last command. Array hashes/source identities are in provenance. Cost receipts cover the actual single execution, not this suggested reproduction.

## Questions for Gavin
None.
'''
(E/'RESULTS.md').write_text(text)
summary=f"The first-step audit of the simulated PVC cube found {', '.join(dec['labels'])}. Using all 61 frames changed normalized loss by {r['full']['delta']:+.6f}; the original first batch changed it by {r['b1']['delta']:+.6f}. Points alone changed loss by {r['full_points']['delta']:+.6f} and {r['b1_points']['delta']:+.6f}. This ranks the January tests only; no new fit or real map was run."
(E/'telegram_summary.txt').write_text(summary+'\n')
