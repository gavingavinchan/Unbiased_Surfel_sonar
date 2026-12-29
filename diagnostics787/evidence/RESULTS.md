# 787 — Fixed-state gradient and branch probes
Status: complete        Worker: codex   Wall time: 0:09

## Pre-flight
Read MISSION first, ROADMAP, CAMPAIGNS/current plan, standing/latest decisions and physical facts; 784 RESULTS/Opus REVIEW, finite differences, signed gradients/raw directions/displacements and seals; 780 RESULTS/Opus REVIEW; source config plus Nov18, shared-frame, camera_model_v2 and CAD-mount READMEs. The source experiment outputs have no additional README. Published protocol SHA256 45676cb147ae680853832ab5c1902df35b1864ec7a9c5babfc1d764ec5890c92 and independent-review SHA256 3b45b8f55e25ac0050b8f40e422a54c4c81d8ce3dc63b061db3000f1924421a0 match exactly. The later 786 result closes its controlled law census; it neither changes these inputs nor invalidates this fixed-state question.

All four 787 review corrections applied: (1) target-free CPU cast/clamp/projection audit chose symmetric radii 0.001/0.01 for all rays, preserving the positive grid and evaluation count; (2) report all loss changes relative to 1e-4, log slopes and largest acceptable radius; (3) report R/norm shares and compare rays by actual predicted decreases; (4) price a parked frozen-visibility replay. `outputs/rounding.json` and `configs/grid.json` were sealed before pilot timing or new loss. Every 784 source/input identity and h=1 CPU reuse identity passed. Historical analytic-b1 finite differences are distinct evidence, never reused as raw-b1 probes.

## Summary
All 25 prescribed states completed on the exact 61 Nov18 B matched-law truth frames, with two h=1 losses reused by bitwise displacement identity.
The baseline loss is 0.225364214845521; coefficients and initial parameter hashes restore after every disposable probe.
full: SMALLER-RAY-DESCENT; b1: SMALLER-RAY-DESCENT; grad: BRANCH-LIMITED.
At h=0.001 full/batch Adam descend by −4.90e-6/−7.72e-8; plain gradient rises +3.14e-5. Position alone at h=1 rises +4.88e-4; opacity alone falls −3.39e-5.
Derivative inference remains qualified by the recorded branches/precision; central slopes across changed decisions validate no derivative.
The mixed-unit plain-gradient ray has predicted decrease 15.73 times the full-Adam ray at equal h; matched-decrease pairs are reported below.
No optimizer step, backward pass, amplitude solve, trajectory, real fit or reconstruction export ran.
Decision changed: local descent witnesses retain a separately priced step-control question for January; the detailed labels and magnitude limits below qualify that ranking. No optimizer is selected, 781 remains closed, and the frozen-visibility correctness test remains parked.

## Setup
Method/source: Yang et al., https://arxiv.org/abs/2503.06587; https://github.com/gavingavinchan/Unbiased_Surfel_sonar. Scientific renderer/core bytes equal 784/780 source, including `visibility_boundary_gradient=False`; observers return unchanged outputs. Source branch `exp/787-fixed-state-probes`, pre-science commit 83c85e5fd4a7e53cd131082a47c2cacaf931f3b2 (pushed). Archived scripts/grid in fork/diagnostics787; executable originals and seals in scripts/, configs/ and provenance/. Source CI: completed/success, run 52464058876. Final evidence identity is appended at closure.

Read-only interpreter: `/home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python`. One process/CPU worker and one numerical-library thread; GPU used. Original surfels float32, points and scalar accumulation float64. Adam.step, Trainer.step, coefficient profile and solve are raising guards; no optimizer or optimizer state is constructed. The one-process sequential order is prescribed, so no CPU pool. Independent CPU construction agrees with every saved GPU state (outputs/cpu_gpu_state_checks.json); baseline parity validates the original rendering path, without a new CPU renderer.

Keep 0.635 m edge, 21.3 mm pipe, CAD mount, camera_model_v2, 3 m and nominal 120°×20°. Nov18 40 mm start, −0.7° bearing and expanded [−25.5°,10.5°] aperture are inherited experimental settings, not calibrations; 40 mm is below the 57–66 mm working range. Inverse-crime truth evidence establishes no real transfer, final-loss attribution, stationary-point/global-minimum certificate or convergence. Real stays 0/12, with 0 accepted surfaces; no fixed-check credit/debt change.

Exact run metadata:
```text
harness: 67e08530 (master)
third_party/Unbiased_Surfel_sonar: d8dea36c5 (remotes/origin/debug-multiframe-r2)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization: 2f8f2f04d (remotes/origin/sonar-additive-mode)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization/third_party/glm: 5c46b9c07 (0.9.5.3-2728-g5c46b9c0)
third_party/Unbiased_Surfel_sonar/submodules/simple-knn: 86710c2d4 (heads/main)
third_party/neusis: 8f34722d9 (heads/main)
third_party/sonar_splat: 8a46a2a11 (heads/main)
```

## What was run
`prepare787.py` verifies hashes, reconstructs theta0 without rendering, sums the saved 61 signed gradients in float64 and constructs three rays. It uses one alpha=486.647278585, ||g||=0.00322540705568 and ||d_full||=1.56963556597. These Euclidean norms concatenate metres, quaternion entries, log-scales, opacity logits and metre-valued points; this is a mixed-unit optimizer-chart diagnostic, not a natural physical metric. No group normalization or new epsilon.

At h=1e-4 the global rounding error exceeds 1% on every ray; both signs of 0.001/0.01 pass with no clamp/projection hits. Per-group errors, zero-entry counts and clamp counts are retained even when the whole ray passes. Positive 1e-4 losses remain descriptive precision-limited observations. CPU casting uses theta0+h*cast(direction), followed by original clamps/projection, matching audit784.py. The corrected execution order keeps each ray's +1e-4,+1e-3 and selected negative pair first; positive .01/.1/1 follow by radius, then the four group probes.

Four baseline pilot frames (including warm-up 0.721 s; maximum post-warm-up 0.221 s) forecast 405.66 GPU-process-s and CPU-s, below 520/1500. The forecast includes 1460 remaining frames, 20% headroom and 15 s closure. Actual internal process wall 332.99 s, CPU 332.98 s, peak VRAM 1.174 GiB. External import/exit timing is logs/cost_external.txt; total cgroup CPU is appended at closure. Caps remain 600 GPU-process-s /1800 CPU-s.

Per-frame memory/manual-pause/time guards run before bounded work; per-state scalar/signature receipts checkpoint atomically. Diagnostic array archives are rewritten after each state; this execution had no interrupted save. No native controller, pause change or new automatic restart/protection claim. No interruption, failed scientific attempt, repair or rerun occurred.

## Results
Main phone picture: **figs/787_loss_rays.png**; group picture: figs/787_group_loss.png. Both are diagnostic loss charts, not reconstructions. Captions in figs/captions.json. Tau=1e-09; L0 parity absolute error=0.

Actual saved rule-S directions are opacity-dominated (98.66% of full-ray squared norm), superseding the review's rate-based estimate. Squared-norm shares of each raw direction (percent; group units differ; group norms can be recovered as sqrt(share) times the recorded global norm):

|Ray|xyz|rotation|scaling|opacity|points|
|---|---:|---:|---:|---:|---:|
|full|0.037679|1.281|0.015974|98.662|0.0030441|
|b1|0.41265|14.608|0.85694|84.123|0|
|grad|89.206|10.768|0.00016463|0.025868|7.4686e-06|

Full grid; inherited h=1 rows have unavailable branch categories, never assumed unchanged. All remainders are algebraic differences, not curvature. Full category counts/hashes and per-frame losses are in outputs/probes.json; compact counts in outputs/grid.csv.

|Ray|h|ΔL|ΔL / 1e-4|g·Δactual|Remainder|relative error|changed visibility frames|
|---|---:|---:|---:|---:|---:|---:|---:|
|full|0.0001|-3.2045436e-08|-0.00032045|-3.20409e-08|-4.53621e-12|0.01541|0|
|full|0.001|-4.9041899e-06|-0.049042|-3.218379e-07|-4.582352e-06|0.002853|61|
|full|-0.001|+1.136652e-05|+0.11367|+3.218183e-07|+1.10447e-05|0.002853|61|
|full|-0.01|+3.5804488e-05|+0.35804|+3.218015e-06|+3.258647e-05|0.0004396|61|
|b1|0.0001|-1.4285264e-06|-0.014285|-4.393046e-08|-1.384596e-06|0.02155|61|
|b1|0.001|-7.7170691e-08|-0.00077171|-4.392711e-07|+3.621004e-07|0.0029|61|
|b1|-0.001|+1.6026076e-05|+0.16026|+4.392698e-07|+1.558681e-05|0.0029|61|
|b1|-0.01|+2.3958545e-05|+0.23959|+4.392262e-06|+1.956628e-05|0.0003465|61|
|grad|0.0001|+2.2115906e-06|+0.022116|-5.062712e-07|+2.717862e-06|0.01193|61|
|grad|0.001|+3.1371946e-05|+0.31372|-5.062717e-06|+3.643466e-05|0.001687|61|
|grad|-0.001|+4.11055e-05|+0.41106|+5.062707e-06|+3.604279e-05|0.001686|61|
|grad|-0.01|+0.00090906487|+9.0906|+5.062713e-05|+0.0008584377|0.0002866|61|
|full|0.01|-4.0137874e-06|-0.040138|-3.218011e-06|-7.957759e-07|0.0004396|61|
|b1|0.01|+9.5790016e-06|+0.09579|-4.39225e-06|+1.397125e-05|0.0003465|61|
|grad|0.01|+0.00027681489|+2.7681|-5.062713e-05|+0.000327442|0.0002867|61|
|full|0.1|+3.4033846e-05|+0.34034|-3.218008e-05|+6.621393e-05|5.407e-05|61|
|b1|0.1|+0.00012787153|+1.2787|-4.392264e-05|+0.0001717942|4.252e-05|61|
|grad|0.1|+0.0048246248|+48.246|-0.0005062713|+0.005330896|4.39e-05|61|
|full (reuse)|1|+0.00062319675|+6.232|-0.0003218005|+0.0009449973|6.415e-06|unavailable|
|b1 (reuse)|1|+0.0040325947|+40.326|-0.0004392259|+0.004471821|0|unavailable|
|grad|1|+0.092307774|+923.08|-0.005062714|+0.09737049|5.444e-06|61|
|group_xyz|1|+0.00048771557|+4.8772|-9.210397e-05|+0.0005798195|3.338e-05|61|
|group_rotation|1|+1.1164026e-05|+0.11164|-0.0001852008|+0.0001963648|9.989e-06|61|
|group_scaling|1|+9.5105761e-07|+0.0095106|-8.208094e-08|+1.033139e-06|0.000497|26|
|group_opacity|1|-3.3869385e-05|-0.33869|-4.440831e-05|+1.053892e-05|1.97e-08|0|

Derivative comparisons at the rounding-selected symmetric pairs:

|Ray|h|central D|actual-dot A|bar B|eligible|
|---|---:|---:|---:|---:|---|
|full|0.001|-0.008135355|-0.00032182808|1e-05|False|
|full|0.01|-0.0019909138|-0.00032180131|6.436e-06|False|
|b1|0.001|-0.0080516234|-0.00043927044|1e-05|False|
|b1|0.01|-0.00071897717|-0.00043922561|8.7845e-06|False|
|grad|0.001|-0.004866777|-0.0050627119|0.00010125|False|
|grad|0.01|-0.031612499|-0.0050627127|0.00010125|False|

No conditional-derivative mismatch label is inferred where eligibility fails. Hidden/multiplicity, ok/bad, output zero/saturation, dense-deposition support/return-zero and point validity/row/column cells have separate hashes/counts. The active matched-fallback deposits on a dense 200×256 image; there is no extra explicit hard row-deposition mask on that path. Internal smooth taper values are not claimed as additional binary branch records. Counts identify changed categories, not the cause of loss changes.

Log–log least-squares slopes of |ΔL| versus |h| use all nonzero-displacement rows with <=1% relative error and |ΔL|>tau, separately by sign. They are descriptive across the listed radii; they are not smoothness proofs. Reused endpoints participate as realized losses.

|Ray|positive slope/class|negative slope/class|largest positive h with ΔL≤1e-4|
|---|---|---|---:|
|full|0.7240530371908335 / kink-like|0.4983099415239911 / jump-like|0.1|
|b1|1.5279850146098473 / smooth|0.17463323948809606 / jump-like|0.01|
|grad|1.164736454175805 / kink-like|1.3446949353139082 / kink-like|0.001|

Matched predicted-decrease comparisons: nearest positive Adam radius in log |g·Δactual| for each resolved plain-gradient radius. The mismatch factor is >=1; sparse grid pairs do not prove equal-size effects.

|gradient h|Adam ray|Adam h|mismatch factor|gradient ΔL|Adam ΔL|
|---:|---|---:|---:|---:|---:|
|0.001|full|0.01|1.573|+3.137195e-05|-4.013787e-06|
|0.001|b1|0.01|1.153|+3.137195e-05|+9.579002e-06|
|0.01|full|0.1|1.573|+0.0002768149|+3.403385e-05|
|0.01|b1|0.1|1.153|+0.0002768149|+0.0001278715|
|0.1|full|1|1.573|+0.004824625|+0.0006231968|
|0.1|b1|1|1.153|+0.004824625|+0.004032595|
|1|full|1|15.73|+0.09230777|+0.0006231968|
|1|b1|1|11.53|+0.09230777|+0.004032595|

Actual full-radius changes, kept in separate physical/chart units:

|ray|largest xyz vector mm|largest point vector mm|largest quaternion component|largest log-scale change|largest opacity-logit change|
|---|---:|---:|---:|---:|---:|
|full|2.33871|8.66025|0.00974423|0.00394344|0.02|
|b1|6.19746|0|0.0185443|0.0244188|0.02|
|grad|137.378|0.428962|0.0420053|0.000418186|0.00262162|

Inherited points-only h=1 evidence stays separate: full −3.17919396e-9; first batch exactly 0 because its point direction is zero. Historical analytic-b1 h=±.005/±.01 losses in 784 are not identical to this raw rounded b1 ray. Group probes cannot be added into a causal joint-loss decomposition.

## Failures and dead ends
The positive 1e-4 grid lies below the sealed 1% displacement fidelity bar. Branch changes block derivative validation at larger eligible-precision radii; this was expected because the analytic gradient holds visibility fixed. Realized decreases/increases remain valid observations. Plain-gradient h=0.001 rises 0.314 of the allowance, versus 2.77 allowances at h=0.01. Small-radius branch-limited rises do not demote step control; all costs are shown in allowance units. No full-rate uphill observation proves every optimizer fails.

## Next steps (ranked)
1. Carry only the reported local labels and matched-decrease/magnitude qualifications to the 3 January ranking; step control/warm-up is a separately priced question, not released here.
2. A frozen-visibility replay is the direct derivative follow-up: save theta0 per-frame decisions, replay through an experiment-local hook, require bitwise baseline parity, and repeat the sealed symmetric radii. Two baseline/parity passes plus 12 signed ray passes cost 854 frame evaluations. Measured new-probe mean/max frame times are 0.22206/0.26040 s; rendering alone is 189.6 s at the mean, or 222.4 s at the observed maximum. A conservative provisional total is 281.9 GPU-process-s (max ×1.2 plus 15 s), before separately priced hook engineering/regression. This is a forecast, not new authorization or an implemented replay. A perturbed-truth 5 mm/2° test remains a different alternative.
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

## Closure verification
External GPU-process charge: 333.50 s, external CPU 333.49 s, exit 0 (logs/cost_external.txt). Whole-worker cgroup CPU through report/checks: 344.39 s /1800 s. Source CI succeeded, run 52464058876. All 25 finite losses, saved state/displacement/dot identities and independent CPU/GPU state construction passed. Original source/input hashes remain unchanged (provenance/probe_receipt.json seals the outputs). Both pictures were visually inspected; no local compute process remains and GPU memory returned to its initial 164 MiB.
