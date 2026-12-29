from common import *
import subprocess
rs=sorted(json.loads((E/'outputs/science.json').read_text()),key=lambda r:r['tag']);cost=json.loads((E/'outputs/cost.json').read_text());cap=json.loads((E/'outputs/capture.json').read_text());geo=json.loads((E/'outputs/geometry.json').read_text())['halves'];reg=json.loads((E/'outputs/regression.json').read_text());fork=subprocess.check_output(['git','-C',str(E/'fork'),'rev-parse','HEAD'],text=True).strip();harness=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()
rows='\n'.join(f"| {r['tag']} | {r['frames']} | {max(r['conditioning']['vif']):.3f} | {r['status']['LEG']} | {r['status']['AZIMUTH']} |" for r in rs)
coeff='\n'.join(f"| {r['tag']} | {r['a_n']:.6g} | {r['a_f']:.6g} | {r['w_leg_px']:.4f} |" for r in rs)
blocks='\n'.join(f"| {k} | {v['frames']} | {v['blocks']} | {v['fold_blocks']} | {len(v['thinning']['4'])} | {v['eligible_control_blocks']} | {v['control_fold_blocks']} |" for k,v in geo.items())
meta=(E/'provenance/run_meta.txt').read_text();s=f'''# 785 — Resume full-scene pipe census after the completed gradient audit
Status: complete        Worker: codex   Wall time: 0:14

## Pre-flight
The scheduling-only stop is cleared: 784 is complete and peer-reviewed. Its STEP-RISK interpretation remains qualified by its review; this census does not test an optimizer remedy. Read 783 RESULTS/REVIEW/continuation, 784 RESULTS/REVIEW, 776/779 RESULTS/REVIEW, the rejected 782 review, MISSION, ROADMAP, standing/latest decisions, physical facts, telegram style and the pipe/shared-frame/three pose/attachment READMEs. No newer scientific instruction supersedes the eight accepted census corrections. No adopted physical value changes.

Exact protocol SHA256 checks passed: original `450dbb16c55f99d9ddf15db20b523139c5657662857bd02cc612b7a89533a6c1`, review `3e692c4853f86008c6b98008be3742e4b6af1e47cbe1cf0e6da50e7978355610`, amended `430928ec5e15a4b2146b5736f7a176f9539c8dce9838d5e4349fabfb691d17aa`. The relative queue protocol path is still missing; reused the exact-hash staged file. All source hashes from 783 and all 779 input hashes match, in provenance/source_verification.json and provenance/779_input_hash_verification.json. Geometry, timestamps, camera matrices and polar grids match between twin and real; truth timestamps[::8] match all six saved frame lists.

783 remains untouched. Its zero GPU-s and 30 CPU-s reservation carry forward; no weekly/per-move reset. Before work the GPU showed only Xorg/GNOME (164 MiB total, no compute process), 57,231 MiB available host RAM and 222 GiB free disk. No native controller, pause, quota or scheduling change was made.

Inherited starts Nov25/Dec8/Nov18 = 48.8/40/40 mm and bearings -1.8/-2.0/-0.7 degrees are experimental. They differ from working range estimates 40/~30/57–66 mm; the required ±30 mm / ±3 degree fit nuisances are retained. Edge 0.635 m, pipe OD 21.3 mm, CAD mount, camera_model_v2 and nominal 3 m / 120×20 degree fan remain unchanged. The wider elevation admission is a model choice.

## Summary
The census finishes UNAVAILABLE: neither leg strength nor azimuth spread can be nominated.
A visibility-preserving pass saved 169 geometry frames, covering all six halves and retained pilots.
All unquantized channel parity checks pass; worst absolute error is {max(v['maxabs'] for v in cap['parity']):.3g}.
Both twin Nov18 halves fail the grouped variance-inflation limit; the other halves fail at least one required realistic-residual planted recovery.
Two twin halves provide eligible negative LEG tests, but no complete twin-real A/B dive pair is eligible.
All six real halves are unavailable; this is not NONE and does not show that the laws agree.
The most useful next step is a separately reviewed test that can recover planted strength/spread in these structured residuals, using the saved contributions.
Decision changed: **none** — no transferring law discrepancy is identified. Law intervention, adoption, 781 and optimizer trajectories stay parked; real remains 0/12 with 0 accepted surfaces and no fixed-check debt paid.

## Setup
Method: Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587; sonar fork https://github.com/gavingavinchan/Unbiased_Surfel_sonar.
Read-only source base: exp/776-truth-residual-census `5bb52bc955e66e6ff0a9e171c1787a975bed8b45`. Experiment-local clone branch `exp/785-full-scene-census`; final commit recorded in run.json and provenance/final_fork.txt. No submodule modifications by this worker. The optional renderer attribute labels deposited returns after full-scene visibility; it never removes blockers or changes opacity. The existing matched Torch deposition contract remains unchanged.
Interpreter: read-only experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python. GPU capture: one process, one library thread. CPU stages: up to four workers per stage, one library thread each, single-worker debug path. Two small target-free benchmarks briefly overlapped (eight CPU workers total, below the shared ten-core ceiling); scientific fitting used four. GPU used; measured peak torch allocation {max(cap['peak_vram_bytes'],reg['peak_vram_bytes']):,} bytes. Guard checks host MemAvailable >=4 GiB and manual pause before bounded work. Exceptions exit processes and retained atomic contributions can be reused; no automatic native recovery/restart protection is claimed or installed.

Exact run metadata:
```text
{meta}```

## What was run
1. `geometry785.py`: target-free original block/fold checks, per-block thinning memberships and conservative whole-footprint control screen. Source/protocol checks occur here.
2. `capture785.py`: first two frames of every half, no targets. `benchmark_all.py` and `availability_benchmark.py`: prediction-only synthetic fitting and attachment-mask timing. Forecast ladder (GPU-s / CPU-s): stride1 216.1/12052.1, stride2 124.2/6554.9, stride4 80.7/4003.4. Selected stride4 using both mandatory bars, with every original block retained. Forecast includes 25% timing headroom; it is a forecast, not charged cost.
3. `full_capture785.py`: shared geometry for both target worlds, pre-clamp narrow/faint emissions by pipe, exact full channels and blurred endpoint columns. Every saved frame passes channel additivity; first frame of each half passes absent-key bitwise regression. Complete capture process 54.87 s, including imports/exit. The 12 pilot frames are preserved, including four not selected for fits.
4. `regression785.py`: CPU/GPU overlap deposition agreement; saturated full-scene regression with 709,776 hidden source samples, 133 saturated pixels, unchanged blockers and absent-key parity.
5. `prepare_windows.py`: prediction-only leg widths plus padded full-cylinder geometric windows and exact 776 ball/cord arc-band masks. Written and hashed before target-dependent fits. Real fits exclude attachment arcs and saturated pixels with their 3×3 neighbourhood.
6. `science785.py 4`: storage parity; gain/ratio Gram after nuisance projection, per-pipe conditioned information/VIF; all-TRAIN baseline registration; own-residual spread/leg/null recovery. Availability failures stop each term. Eligible twin Dec8 B/Nov25 A LEG terms additionally run five-fold held-out TRAIN comparisons. No eligible real term reaches control fitting/bootstrap.
7. `export_nuisance_clean.py`: explicit fixed channel/point/background coefficients and background images; clean743 treatment matches 779 bitwise on six halves. Clean = blur3((synthetic_raw - float16(reproduced_noise))/255). Primary recovery uses 776's saved float16 nonlinear noisy treated targets; this is **not** the clean signal. No clean-target law nomination is inferred. Clean preview files preserve the quantization caveat (0.03125–0.0625 grey half-ULP).

Source seals are incremental: pilot_seal.json, repair_seal.json, completed_gate_source_seal.json and target_gate_seal.json. Geometry/width seals precede target statistics. Source was committed locally before the applicable outputs; remote push happened later, so chronology evidence is local rather than an external pre-registration timestamp.

## Results
Most important phone picture: **figs/785_availability.png**. Representative physical sonar fans: figs/785_echo_fans.png. Both are under 2 MB, visually checked; captions.json explains their colours and limits. No reconstruction was produced.

| Half | Selected frames | Grouped VIF (max) | LEG | AZIMUTH |
|---|---:|---:|---|---|
{rows}

UNAVAILABLE never means zero gain. Eligibility requires the same >=2 dives, both A/B halves, in twin and real. **Eligible complete dive pairs: 0; qualifying pairs: 0 for either term.** The two NO entries apply only to those eligible twin LEG halves, not to a dive, transfer or global NONE verdict. No SIM-ONLY conclusion follows.

Example required-recovery failures (not fitted physical laws): on twin Dec8 A, planted (r=1,sigma=3 px) returns r=0.6650, sigma=4.9605 px; planted (r=0.5,sigma=0) returns r=0.2847, sigma=3.3410 px. Its null gives r=0.7839, sigma=2.6000 px. These fail the sealed recovery tolerances; structured mismatch remains confounded with the planted intervention. Twin Nov18 VIF is 14.35/15.27 against <=4 despite positive individual-pipe information.

Fixed coefficients and prediction-only leg width (pixels):

| Half | a_n | a_f | w_leg |
|---|---:|---:|---:|
{coeff}

Real Nov18 A has a_n=0, so both terms act only through the faint channel. Twin strengths and the 2×3-pixel blob were fitted from these same real dives; even a passing twin would not independently establish transfer.

Blocks and conservative pre-target control screen:

| Half | Original frames | Original blocks | Blocks per fold | Stride4 frames | Control blocks | Control blocks per fold |
|---|---:|---:|---|---:|---:|---|
{blocks}

The off-template screen uses the whole padded azimuth envelope and tests the prescribed 30/40/50-degree two-side-first/single-side fallback before targets. It is conservative relative to row-specific 2D footprint intersection and may overexclude controls; **no scientific verdict here rests on this screen**, because every real term already fails recovery. Dec8 B's screen misses two folds. This is not a complete validated control-transfer result. Sparse block counts are not independent validation; no confident population inference follows.

Parity and storage:
- Worst production channel maxabs {max(v['maxabs'] for v in cap['parity']):.9g}; worst rel-L2 {max(v['rel_l2'] for v in cap['parity']):.9g}, below 1e-6 / 1e-5. Six absent-key bitwise checks pass.
- Saturated full-scene maxabs {reg['saturated_parity_maxabs']:.9g}, rel-L2 {reg['saturated_parity_rel_l2']:.9g}; absent-key bitwise passes.
- Small overlapping CPU/GPU deposition maxabs {reg['cpu_gpu_deposition_maxabs']:.9g}.
- All selected world-specific full predictions agree with float16 storage within one local ULP plus 1e-6; outputs/half/*.json reports the signed maximum excess (all negative). Points and background are included separately, never assigned to pipe emissions.

Reusable outputs: outputs/contributions/<dive>_<half>/*.npz (169 frames; emissions shape 2×12×200×256), outputs/pilot/ (12 retained pilots and masks), outputs/windows/, outputs/nuisance/, outputs/prediction_width_seal.json, outputs/half/, outputs/science.json and outputs/decision.json. SHA256 manifest: provenance/final_artifact_manifest.json. No mesh/point-cloud export or dataset publication.

Resource accounting: external timed CPU {cost['measured_cpu_s']:.2f} s, plus 30 s carried from 783 and 100 s reserved for unmetered shell/closure = **{cost['charged_cpu_s']:.2f} cumulative CPU-s charged**, below original 5400 s. **{cost['gpu_process_s']:.2f} cumulative GPU-process-s**, including failed pilot, imports and exit, below 600 s. Exact per-command timings: outputs/cost.json and logs/*cost.txt. No budget exhaustion, new allocation or claimed unused-cost refund. No compute process remains; final resource snapshot in provenance/resource_release.txt.

## Failures and dead ends
- First diagnostic pilot failed with `RuntimeError: 785 diagnostic requires identical CUDA raster path`. The inherited config explicitly sets SONAR_USE_CUDA_RASTERIZER=0; the diagnostic implementation had incorrectly assumed the compiled path. Fixed to use the identical matched Torch deposition routine on returns already conditioned by all blockers. Preserved traceback/cost in logs/pilot_failed_raster_path.log and logs/pilot_failed_cost.txt; repair commit bae1442, repair_seal.json. Production, absent-key, saturated and CPU/GPU regressions now pass. No target/fold/window/threshold rescue.
- Nuisance collinearity and realistic-residual recovery are scientific failures under this provision. No recovery tolerance, scalar bound, mask or membership was relaxed after outputs.
- Direct target width ratios, unchanged/1.5x profile recovery, transferred held-out gains, paired bootstrap and fixed BLOB675 held-out ranking remain unestablished for unavailable terms. Internal optimizer calls evaluate the fixed blob, but its scores are not exported as an accepted comparison. Do not reuse the unexercised secondary code branches as validated transfer software. The terminal availability checks and reusable contributions are this result.
- Primary fits use inherited float16 treated targets, not a new unquantized target pass; source/treatment storage limits remain. Registration nuisances are experiment fits, not calibrations. Unmasked pixel counts are descriptive only; no unmasked law result is claimed.
- CI and delivery acknowledgments are recorded separately; no peer review is impersonated. No routine scheduling message is sent; the final unavailable measurement is a substantive result.

## Next steps (ranked)
1. Keep law adoption/intervention and real optimizer fits parked. A separately priced/reviewed proposal must show realistic-residual strength/spread recovery before using these recordings to nominate a term; no automatic repair of scientific failures.
2. Reuse the shared full-scene emissions instead of rendering isolated pipes or rerunning visibility. Complete exact row-wise control feasibility and all currently unexercised width/control validations before any positive transfer claim.
3. Retain January checkpoints and all existing v1/corrected41 real-check debts. No new-map, accepted-surface or debt credit is earned.

## Reproduce
```bash
cd {E}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python
$PY scripts/geometry785.py
# Existing sealed arrays suffice for all CPU results; no GPU rerun is needed:
$PY scripts/science785.py 4  # use 1 for the single-worker debug path
$PY scripts/report785.py
$PY scripts/verify_artifacts.py
# Original capture/timing commands, to reproduce only under a valid resource admission:
$PY scripts/capture785.py
$PY scripts/benchmark_all.py 4
$PY scripts/availability_benchmark.py 4
$PY scripts/forecast785.py
$PY scripts/full_capture785.py
$PY scripts/regression785.py
$PY scripts/prepare_windows.py 4  # must precede science785.py
$PY scripts/export_nuisance_clean.py
```
These reproduce metrics, not permission for another charged scientific attempt. Preserve current seals/outputs before any debug rerun. The branch is available remotely; local source pins/seals and run.json identify this completed attempt.

## Questions for Gavin
None.
'''
(E/'RESULTS.md').write_text(s)
dump(E/'run.json',dict(harness_commit=harness,fork_branch='exp/785-full-scene-census',fork_commit=fork,dataset_versions=['real_cube_dec8_ballpose_v1','real_cube_nov18_ballpose_v1','real_cube_nov25_ballpose_v1','cube_frame_three_dives_v1','real_pipe_table_v1','cube_attachments_sim_v1','camera_model_v2'],config_path='configs/783-PROTOCOL-amended.md',metrics=dict(decision='UNAVAILABLE',eligible_complete_dive_pairs=0,qualifying_dive_pairs=0,captured_geometry_frames=169,maps_added=0),cost=cost,source_seal='provenance/target_gate_seal.json'))
(E/'telegram_summary.txt').write_text('The pipe-echo census could not identify a reliable law correction. It saved separate contributions for all 12 pipes in 169 sonar views, with rendering errors below 0.000001 in normalized intensity. Two simulated halves could not separate overall brightness from leg strength, and the required planted-signal checks failed elsewhere. No correction, reconstruction or real-data fit is approved; the next useful test must first recover known changes in these saved echoes.\n')
dump(E/'continuation.json',dict(status='complete_scientific_unavailable',original_allocation='783',no_budget_reset=True,cost=cost,next='No automatic scientific continuation: separately price/review a recovery-identifiable test; reuse saved full-scene emissions',remaining_gpu_s=600-cost['gpu_process_s'],remaining_cpu_s=5400-cost['charged_cpu_s']))
