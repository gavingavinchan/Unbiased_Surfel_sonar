# 780 — Calm size steps on the twin
Status: complete        Worker: codex   Wall time: 0:23

Decision changed: OPT-FAIL-2; selected rule: none. 781 remains closed unless the complete GO-REAL branch is reached. Failure concerns only these tested epsilon variants under this provision, not every free-surfel optimizer.

## Pre-flight
Applied every independent-review correction before arms: manipulation success AND valid O1 required; four MS and six XS cells retained, XT dropped first; finite arrays, final NNLS and 300-s provision enforced; float64 energy with nonfinite/zero-energy calibration rejected; per-arm nonzero/high-energy step readouts retained. 24 inherited xyz/rotation epsilon values remain unchanged. Size steps are a candidate cause. No newer data or adopted physical value changes these twin inputs. Read 763 REVIEW; 775 and 777 had no REVIEW.md at startup. The supplied opposite-backend plan review is binding.

## Summary
This is simulation only, with matched-law truth starts explicitly an inverse crime.
Tested energy-median scale epsilon (S), followed by scale-plus-opacity epsilon (SO) only if needed.
All twelve mapper-start calibrations were finite and positive-energy; no truth or held-out calibration.
Regression reproduces 777 Nov18 B's first two updates exactly without the new entries.
The historical S no-motion path keeps geometry_eps absent, preserving guard behavior as well as optimizer defaults.
The current decision is OPT-FAIL-2; a selected rule is not established.
Real 0/12 and accepted surfaces remain unchanged.

## Setup
Method: Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587; sonar fork https://github.com/gavingavinchan/Unbiased_Surfel_sonar.
Branch exp/780-calm-size-steps from 52fee3f. Core commit ffb4a17; pre-arm seal/source commit 0f17e2b. Fork CI green on ffb4a17, run 52411673441.
Read-only interpreter: experiments/024c-conservative-adaptive-quota-policy/.venv-surfel. Actual versions: 3.11.16 (main, Aug 25 2026, 14:00:53) [Clang 22.1.3 ] 2.10.0+cu128 1.26.4.
```
harness: 661274b8 (master)
third_party/Unbiased_Surfel_sonar: d8dea36c5 (remotes/origin/debug-multiframe-r2)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization: 2f8f2f04d (remotes/origin/sonar-additive-mode)
third_party/Unbiased_Surfel_sonar/submodules/diff-surfel-rasterization/third_party/glm: 5c46b9c07 (0.9.5.3-2728-g5c46b9c0)
third_party/Unbiased_Surfel_sonar/submodules/simple-knn: 86710c2d4 (heads/main)
third_party/neusis: 8f34722d9 (heads/main)
third_party/sonar_splat: 8a46a2a11 (heads/main)
```
Seal: configs/seal777.json (shared name for inherited scorer), SHA256 2f02933b4728124f762e9a37fb54095630306773bc27002a0bab7963cc946625.
All scientific inherited configs/scripts/core match seal777. The figure script differs from that seal but matches final 52fee3f exactly; this is recorded, not silently rewritten. All historical record hashes: provenance/inherited_hashes.json.
Resources: one GPU process at a time, one library thread, one CPU worker. GPU gradients are validated by exact historical-update regression; float64 energy reduction runs on CPU. No CPU pool is needed for the sequential minibatch fit. Native worker cgroup is the existing memory-managed service; no controller was invoked. Peak observed torch allocation 1.209 GiB. Host RAM began at 56 GiB available; GPU began at 164 MiB used. No pressure interruption observed.

## What was run
Scripts and exact command sequence are below. Calibration, regression and every arm are logged in logs/gpu_ledger.txt; cumulative GPU-process wall 1271.90 s of 4800, driver CPU 1014.43 s of 7200 plus separately reported readout CPU. Each arm checkpoints atomically every update; desktop guards check 4 GiB available and manual pause. Losses are final full strided-TRAIN NNLS profiles, with the identical starting loss as O1 comparator.

## Results
|Rule / cell|strict final|truth loss|final loss|excess|passes|active s|within 300|
|---|---|---|---|---|---|---|---|
|S nov18 B MT|12|0.22536421|0.22729338|+0.00192917|4.20|254.7|True|
|S nov25 B MT|12|0.32556131|0.33616044|+0.01059913|1.58|266.0|True|
|SO nov18 B MT|12|0.22536421|0.22708595|+0.00172174|4.20|254.0|True|
|SO nov25 B MT|12|0.32556131|0.33617691|+0.01061560|1.58|266.8|True|

Main picture: figs/780_loss_excess.png. Priority four-view pictures: figs/780_SO_nov25_B_MT_fourview.png, figs/780_S_nov25_B_MT_fourview.png, figs/780_SO_nov18_B_MT_fourview.png. Four-view truth/start/final pictures: figs/780_*_fourview.png; inherited display shows patch centres, while exported actual quads and skin metrics are in outputs/<rule>/meshes and score777_*.json.
Complete reused 775/763 comparisons, strict/30-mm sets, lost/convertible pipes, displacement, overlap and skin distances: outputs/<rule>/post777.json. 777 MT comparison is separately shown in the loss panel and historical outputs/post777.json. Step deciles, zero-gradient fractions, nonzero and energy-bearing quantiles for scales/opacity are in each arm record; xyz rank deciles remain inherited. Scale changed fraction and per-pass loss path/slope are below. The slope is informational only, final O1 remains unchanged.

### S nov18 B MT
Scale changed >10%: 2.52%. Valid: True; O1: False. Loss path: [0.22536421484552327, 0.2326029916492144, 0.22970454860305156, 0.2282071842266999, 0.22729338142792047]. Final-profile change from previous profile: -0.0009138027987794228. See outputs/diagnostics780.json for the last-two-complete-pass slope (unavailable with fewer than two passes), full scale ratios and opacity changes.

### S nov25 B MT
Scale changed >10%: 14.07%. Valid: True; O1: False. Loss path: [0.3255613097366575, 0.33521854066059253, 0.33616044448385385]. Final-profile change from previous profile: 0.0009419038232613142. See outputs/diagnostics780.json for the last-two-complete-pass slope (unavailable with fewer than two passes), full scale ratios and opacity changes.

### SO nov18 B MT
Scale changed >10%: 2.47%. Valid: True; O1: False. Loss path: [0.22536421484552327, 0.23358504061415533, 0.22977981884567136, 0.22788080604341654, 0.22708595403350287]. Final-profile change from previous profile: -0.0007948520099136658. See outputs/diagnostics780.json for the last-two-complete-pass slope (unavailable with fewer than two passes), full scale ratios and opacity changes.

### SO nov25 B MT
Scale changed >10%: 15.11%. Valid: True; O1: False. Loss path: [0.3255613097366575, 0.3360490045285572, 0.3361769077075292]. Final-profile change from previous profile: 0.00012790317897204417. See outputs/diagnostics780.json for the last-two-complete-pass slope (unavailable with fewer than two passes), full scale ratios and opacity changes.


## Failures and dead ends
Source verification initially stopped at the post-seal figure-script mismatch; final-commit parity resolved it without changing scientific input. A shell regression launch before script creation exited at 0 GPU-s; the completed regression took 8.92 s. Calibration output initially carried inherited p90 wording; explicit metadata corrections identify the actual energy-median calculation without changing any values. These are reporting/setup issues, not scientific failures.

## Next steps (ranked)
1. 781 stays closed; carry these tested variants and step evidence to the 3 January constrained-representation versus stop decision.
2. Direct step caps/trust regions and frozen size/opacity are competing future approaches, not authorized extras here.

## Reproduce
From a clean experiment copy, use the read-only datasets and 52fee3f fork, apply the recorded core patch, then:
```bash
. ./bin_env.sh
scripts/gpujob.sh regression "$PY" -B scripts/regress780.py
for d in nov18 nov25 dec8; do scripts/gpujob.sh calib_$d "$PY" -B scripts/calib780.py "$d"; done
python3 scripts/seal780.py
scripts/chain780.sh
# Only with selected_rule.txt: "$PY" -I scripts/rest780.py
"$PY" -I scripts/finish780.py
"$PY" -I scripts/report780.py
```
Every metric is reproduced by post780base.py <S|SO>, judge780.py <S|SO>, or finish780.py, using the saved arm arrays. Never rerun 775/777/763 arms. No reference import occurs in fitting (denied paths recorded per arm).

## Questions for Gavin
None.

## Final decision evidence
Selection requires valid arms, manipulation success and O1. Both tested rules have valid final profiles but neither meets O1; selected rule: none. XS × 6, MS × 4 and XT × 2 are skipped under the gate, not reported as zeros. This closes the tested epsilon variants under this provision and keeps 781 closed. It does not rule out every free-surfel optimizer.

|Rule|pooled >10% size change|first-step log-scale median|first-step logit median|manipulation|O1|
|---|---|---|---|---|---|
|S|8.29%|0|0.02|True|False|
|SO|8.79%|0|0.000202286|True|False|

The pooled zero median is dominated by stationary coordinates. It does not establish quarter-rate calmness for influential size steps. The following first-update medians explicitly isolate nonzero-gradient and energy-bearing entries; energy-bearing entries are the descending gradient coordinates making up the first 50% of squared-gradient energy, defined per update.

|Rule / arm|scale zero-gradient share|scale step median nonzero / energy-bearing|opacity step median nonzero / energy-bearing|
|---|---|---|---|
|S nov18_B_MT|43.85%|0 / 0.021081|0.02 / 0.02|
|S nov25_B_MT|48.35%|0 / 0.0142682|0.02 / 0.02|
|SO nov18_B_MT|43.85%|0 / 0.021081|0.000677063 / 0.0125456|
|SO nov25_B_MT|48.35%|0 / 0.0142682|0.000283075 / 0.00391339|

|Rule / arm|strict (775 → 777 → 780)|loss excess (777 → 780)|skin median mm|overlap components|scale / opacity / point clamps|
|---|---|---|---|---|---|
|S nov18_B_MT|9 → 12 → 12|+0.001983 → +0.001929|3.11|65|0 / 0 / 141|
|S nov25_B_MT|10 → 12 → 12|+0.011326 → +0.010599|7.24|412|0 / 0 / 207|
|SO nov18_B_MT|9 → 12 → 12|+0.001983 → +0.001722|3.13|75|0 / 0 / 144|
|SO nov25_B_MT|10 → 12 → 12|+0.011326 → +0.010616|7.76|506|0 / 0 / 218|

Final scale-ratio and opacity distributions, complete-pass loss slopes and nonfinite-gradient counts are in outputs/diagnostics780.json. The last-two-complete-pass loss change is:
- outputs/SO/nov25/arms/arm_B_s0_MT.json: None (None means fewer than two completed passes); nonfinite gradient entries zeroed: 0.
- outputs/SO/nov18/arms/arm_B_s0_MT.json: -0.0007948520099136658 (None means fewer than two completed passes); nonfinite gradient entries zeroed: 0.
- outputs/S/nov25/arms/arm_B_s0_MT.json: None (None means fewer than two completed passes); nonfinite gradient entries zeroed: 0.
- outputs/S/nov18/arms/arm_B_s0_MT.json: -0.0009138027987794228 (None means fewer than two completed passes); nonfinite gradient entries zeroed: 0.

Execution/accounting disclosure: the long-lived shell wrapper exited 143 during SO Nov18; its timeout/python child continued uninterrupted and produced the complete arm. No arm was restarted. Its GPU-process wall is conservatively charged as saved process_s + 2 s in the ledger; that receipt has no CPU sample. The whole worker cgroup CPU counter below bounds all child/scoring CPU and supplies the missing accounting. No native controller was invoked, no manual pause cleared, and no protection bypassed.
Whole worker CPU through closure: 1291.44 s of 7200 (includes GPU driver, model/tools and readouts; conservative bound, no CPU-budget breach).
