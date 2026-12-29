# 784 — Fixed-truth gradient audit
Status: complete        Worker: codex   Wall time: 0:07

## Pre-flight
Verified original protocol SHA256 867b7fa177b6e133cc8b3b53f2e2b435daf8640e477e5080bfd306d7f1408a15 and review SHA256 3e692c4853f86008c6b98008be3742e4b6af1e47cbe1cf0e6da50e7978355610. Relative queue protocol is missing; exact staged protocol recovered by hash. Review corrections supersede original labels: f/rho descriptive, four realized clamped probes, derivative split availability separate from realized verdicts. 780 complete, all O1 fail, selected rule none; retain influential-calmness UNREALIZED qualification. 783 review corrects its asserted mandatory order; this does not block 784. Read MISSION, ROADMAP, decisions standing rules/latest entries, plan, 780 reports and pose/shared-frame/camera READMEs. No physical value changes; Nov18 40 mm / -0.7 degrees are inherited experimental settings.

## Summary
The corrected fixed-state audit completed on all 61 Nov18 B matched-law truth TRAIN frames.
No optimizer step, amplitude refit, new epsilon, real evaluation or map was produced.
Verdict: STEP-RISK; the full-frame and first-batch loss changes are +0.0006232 and +0.0040326.
Points-only changes are -0.0000000 and +0.0000000.
Signed per-frame gradients aggregate within the sealed bars; historical scale/opacity first steps and quantiles reproduce.
Joint derivative split unavailable from boundary crossings/numeric failure. The prescribed first-batch point direction is exactly zero: its passing numeric identity supplies no directional validation. Full-batch points have a small nonzero gradient but no dedicated sealed derivative probe.
This is local inverse-crime simulation evidence, not convergence, transfer or final-loss attribution.
Decision changed: STEP-RISK ranks the corresponding January causal tests only. No optimizer is selected; 781 and all trajectories remain parked.

## Setup
Method: Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587; fork https://github.com/gavingavinchan/Unbiased_Surfel_sonar.
Scientific base 0f17e2b5b1ff0e4295e4441cd826853a09584c72; experiment branch exp/784-fixed-gradient-audit. Implementation/source identities: provenance/seal.json, provenance/preflight.json and git history. No old experiment/submodule modified.
Read-only Python interpreter: experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python. One process/CPU worker, one library thread; GPU used, peak allocation 1.210 GiB. The sequential gradient path needs no CPU pool.
GPU-process internal wall 164.30 s; CPU 164.27 s. External process timing in logs/cost_external.txt is the charged cost including imports/exit. The four-frame forecast was 208.51 s, below 250 s; entire cap 300 s. Point reuse passed bitwise on all four timing frames. No CPU/GPU duplicate algorithm was introduced; exact historical-update regression validates the inherited GPU path.
Native worker protection is inherited, with per-frame 4 GiB host-memory/manual-pause guards and bounded 295-s process timeout. No native controller invoked and no pause changed; no new claim of automatic restart protection.

Run metadata:
```
harness: 95c68088 (master)
third_party/Unbiased_Surfel_sonar: d8dea36c5 (remotes/origin/debug-multiframe-r2)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization: 2f8f2f04d (remotes/origin/sonar-additive-mode)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization/third_party/glm: 5c46b9c07 (0.9.5.3-2728-g5c46b9c0)
third_party/Unbiased_Surfel_sonar/submodules/simple-knn: 86710c2d4 (heads/main)
third_party/neusis: 8f34722d9 (heads/main)
third_party/sonar_splat: 8a46a2a11 (heads/main)
```

## What was run
`scripts/preflight.py` verifies protocol, review, renderer/core against 780 scientific source, config equality and all input SHA256 identities. `scripts/run.sh` runs the sealed audit once. Signed gradients at the exact saved truth construction use the original frozen profile coefficients and total energy 485.755791071. TRAIN timestamps match the saved profile exactly; 15 four-frame batches and one singleton match original seed-0 epoch records, including N/n scaling.
The original float32 scaled losses are separately backpropagated on the original first batch. First Adam moments/rounding are reproduced analytically, then scale/opacity absolute deltas and all recorded step quantiles are compared to update1_B_MT.npz. The optimizer step is replaced with a function that raises.
All four realized steps pass the original scale/opacity clamps and 20-mm point projection. Points-only probes reuse the fixed surfel channels after four-frame bitwise verification; joint probes render both channels. All loss sums use float64 and include the unchanged coefficient penalty.
Source was committed/sealed before timing or statistics; protocol amended with all five review corrections before execution. The realized bars use the review replacements; f/rho never assign a label.

## Results
Main phone picture: figs/784_realized_loss.png; captions: figs/captions.json.
Baseline loss 0.225364214846; repeated loss 0.225364214846; saved profile loss 0.225364214846. Tolerance tau=1e-09.

|Probe|Loss|Delta loss|g dot realized displacement|Remainder|Derivative split valid|
|---|---:|---:|---:|---:|---|
|full|0.225987411600|+0.000623196754|-0.000321800519|+0.000944997273|False|
|b1|0.229396809500|+0.00403259465|-0.000439225947|+0.0044718206|False|
|full_points|0.225364211666|-3.17919396e-09|-5.36691633e-09|+2.18772237e-09|False|
|b1_points|0.225364214846|+0|+0|+0|False|

All derivative splits are unavailable (see outputs/availability.json): the raw points split_available=True flag records a numeric zero identity and is explicitly superseded. Dots and remainders are algebraic descriptive values when the derivative split is unavailable. First-order terms use the actual rounded/projected displacement. Raw analytic-direction dots are separately saved in realized.json. Labels use only realized changes and tau, with points qualifying only when their own uphill change supplies at least half of an uphill complete step.

|Group|f|null-adjusted rho|Full gradient norm|RMS batch norm|Per-frame zero share|
|---|---:|---:|---:|---:|---:|
|xyz|0.922774|1.27626|0.00304636|0.0109622|0.55554|
|rotation|0.953583|0.742314|0.00105841|0.00491267|0.59645|
|scaling|0.938684|0.996153|4.13849e-06|1.6713e-05|0.79207|
|opacity|0.949175|0.816583|5.18757e-05|0.000230105|0.55554|
|points|0.970115|0.469778|8.81463e-07|5.09895e-06|0.94467|

Null f=15.25/16.25=0.938462 for every group. Different group norms have different units; do not compare them as loss contributions. Full signed arrays, weights, group dots and directions are saved in outputs/gradients.npz, inputs.json, noise.json, directions.npz. Precision-limited/zero signs are unavailable in outputs/precision_signs.json, which supersedes the raw descriptive >=0 counts in noise.json.
Aggregation maxabs: 6.78e-21; worst relative L2: 2.44e-16. Historical update1 maxabs: 4.77e-07; quantile maxabs: 2.42e-09.

|Direction|Analytic derivative|h|Central difference|Numeric bar passes|Changed boundary frames|
|---|---:|---:|---:|---|---:|
|joint|-0.00043922595|0.01|-0.00071868558|False|61|
|joint|-0.00043922595|0.005|-0.0012524553|False|61|
|points|+0|0.01|+0|True|0|
|points|+0|0.005|+0|True|0|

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

## Closure verification
Single GPU process exited normally (164.73 s external wall; 164.71 s external CPU). No scientific rerun or GPU repair was needed. Reporting/qualification/regression checks are CPU-only; total worker CPU is recorded separately below. Pre-science source e0bfcbb243c02d7e870c273eaac8c2fd475b89a4 was pushed; CI succeeded, run 52440330815. scripts/check784.py independently checked finite arrays, aggregation, source seal, update reproduction and zero point-direction availability. The chart was visually checked and tiny-value annotation overlap corrected before delivery.
