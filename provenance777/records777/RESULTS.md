# 777 — Calm geometry steps on the twin: does gradient-proportional Adam hold the true cube and refine the mapper start?
Status: complete        Worker: claude (Opus 5.5)   Wall time: 0:25 (14:37–15:02 CST, 28 Dec 2026)

**Simulation only. The matched-law arms are an "inverse crime". This brief adds no real map, no accepted surface and no pipe. Real 0/12 is unchanged.**

Decision changed: **yes. The sealed branch is OPT-FAIL** (`outputs/post777.json` `decision`). Calm steps do not hold the cube under its own law. 778 exits without a real application. On 3 January the fallback chooses between the constrained representation and stopping free surfels.
- **Manipulation check: passed.** The step change took effect:
  - pooled MT' lowest/top-decile step ratio **0.040** (bar ≤ 0.2; 775: 0.508);
  - update-1 median step **0.37 mm** (bar ≤ 2 mm; 775: 8.66 mm).
- **Gate O1: failed on the loss condition only.**
  - **Strict pipes:** both MT' arms keep **12/12**, against 9 and 10 with the old optimizer.
  - **Loss:** the TRAIN loss still climbs away from the true cube.
    - Nov18 B: 0.22536 → 0.22735 (+0.0020; 775: +0.0033).
    - Nov25 B: 0.32556 → 0.33689 (+0.0113; 775: +0.0155).
    - The allowance is +0.0001.
- **Skipped as sealed:** the XS', MS' and XT' arms (12 arms) were not run, and their budget is left unspent.

**Most important picture: `figs/777_loss_excess_over_truth.png`**. Then `figs/777_fourview_nov18_B_MT.png`, `figs/777_strict_old_vs_new.png` and `figs/777_fourview_nov25_B_MT.png`.

## Pre-flight
- **No relevant updates.** The brief was written 2 s before start. The only newer files are the planner's own staging for 777/778/779.
- **Inputs verified:**
  - seal775 `d0af68d2…` matches `seal775.sha256`;
  - seal763 `fb0c842d…`;
  - 775 core771 `e081485a…`;
  - fork `454b52a` (renderer c8fef50 unchanged).
- **Truth-start readout before fitting:** 12/12 strict on both MT' starts, by the same eval771 readout.

## Summary
- **What was tried:** one declared optimizer change on 775's twin. For each half and frame set, the Adam `eps` of the `xyz`, `rotation` and `scaling` groups is set to the 90th percentile of |gradient|. That percentile was measured at the mapper start over the first four seed-0 minibatches, without stepping. All 36 values are sealed in `configs/seal777.json`. Everything else is 775's recipe.
- **What worked:**
  - Position steps now scale with gradient size. Update-1 median step is 0.19 / 0.55 mm, against 8.66 mm before.
  - Median surfel displacement over the fit is 7.5 / 22 mm, against 61 / 51 mm.
  - Both truth-start fits keep all 12 pipes strict (775: 9 and 10). The level pipes no longer split vertically: final height offsets are −0.6…+1.3 mm on Nov18 B and −0.6…+4.4 mm on Nov25 B, against 775's +17…+49 mm tops and −8…−38 mm bottoms.
- **What did not work:** the fit still moves uphill from the true cube, so gate O1 fails and the branch is OPT-FAIL.
  - The loss excess shrinks by only about 30–40% (+0.0033 → +0.0020 and +0.0155 → +0.0113).
  - The truth is still a lower loss than the fitted cloud on the same frames.
  - The surface spreads: overlap components 1 → 76 and 1 → 271; skin distance median 1.9 → 3.7 and 1.9 → 7.1 mm.
- **Likely remaining mechanism (diagnosis, not a tested claim):** the sealed rule leaves the size and opacity steps sign-like.
  - The p90 rule gives `scaling` an eps of only 2e-17…4e-12, because 41–56% of scale gradients are exactly zero and most of the rest are tiny.
  - So scale steps are still near-full 5% sign steps. 57% / 74% of surfels changed size by more than 10% (775: 80% / 78%). Scale clamp hits were 292 / 40.
  - Opacity keeps eps 1e-15 by design.
  - On Nov18 B the loss also jumps after the first pass (0.2254 → 0.2319) and then falls each pass (0.2297, 0.2275), so part of the excess may be early-pass minibatch noise.
- **Single most useful next step:** the 3 January fallback, as sealed. If a further optimizer test is ever wanted, it would be a new declared rule that also calms the size and opacity steps, tested on this same MT' pair first. That is a new brief, not a retune of this one.

## Setup
- **`bin/run_meta.sh`** (`provenance/run_meta.txt`):
  - harness 2dc89a0f (master);
  - third_party/Unbiased_Surfel_sonar d8dea36c5;
  - neusis 8f34722d9;
  - sonar_splat 8a46a2a11.
  - No submodule edits.
- **Fork:** https://github.com/gavingavinchan/Unbiased_Surfel_sonar, branch **`exp/777-calm-geometry-steps`** from `454b52a`.
  - `288fd7d`: optional config key `geometry_eps` = {half: {xyz, rotation, scaling: eps}} in `core771.Trainer`. Absent, the 771 construction is unchanged. Opacity and points never take it.
  - `e2a0afc`: seal777, runners and calibration receipts, before any arm.
  - `bbd9649`: repair R1 (mkdir). `caba30a`: repair R2 (non-finite gradient guard). Both are described below.
  - **Seal re-hashed** after each repair, because `seal777.json` hashes the scripts and core771. No sealed value, arm, order, gate or branch changed. Seal SHA256 values: `4ee5d77d…` (e2a0afc, before any arm), then the R1 and R2 re-hashes; the current value is in `configs/seal777.sha256`.
  - `90f2201`: arm records, gate, decision, RESULTS (final). Fork CI: success on all five commits (final run 52384927220).
- **Regression (`outputs/regress777.json`, all pass):**
  - With the key absent, 775 MT Nov18 B's first two updates are reproduced exactly (batch, loss_batch_est, disp_median, disp_p95, update-1 step median).
  - The no-motion optimizer's groups, rates, betas, eps, weight decay and amsgrad are identical with and without the key.
  - With the key present, the geometry groups carry the given eps and opacity/points keep 1e-15.
  - After R2, with the key present, 777's own Nov18 B MT' first two updates are reproduced exactly (the guard is a no-op on finite gradients).
- **Method:** Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587, through Gavin's sonar fork. The trainer is the 771/772 core: Adam (0.9, 0.999), lr xyz 0.005 / rotation 0.02 / log-scale 0.05 / opacity 0.02 / points 0.005; clamps scale [1, 30] mm, opacity [0.001, 0.999]; point ball 20 mm; k = 8; seed 0; 300-s rule; S1 refits.
- **Interpreter:** `experiments/024c-…/.venv-surfel` (torch 2.10 cu128), read-only. Deterministic algorithms on, as in 772/775.
- **Resources:**
  - One GPU process at a time (`scripts/gpujob.sh`), 1 library thread, no CPU pool. Single-process path only.
  - Peak VRAM (`torch.cuda.max_memory_allocated`) 1.30 GB. The desktop was unaffected.
  - Nothing is left running. Experiment directory: 30 MB.

## What was run
| Step | Script | GPU-process s |
|---|---|---|
| Regression (key absent = 775; no-motion identical; key applied) | `regress777.py` | 8.9 |
| eps calibration, 36 values (no step, mapper starts only) | `calib777.py <dive>` ×3 | 212.7 |
| MT' Nov18 B (first launch died on a missing directory before any update) | `arm777.py nov18 B MT` | 2.2 + 267.2 |
| MT' Nov25 B, attempt 1: NaN at update 18, crashed | same | 61.0 |
| NaN diagnosis (deterministic replay to u17, gradient at u18) | `diagnan777.py` | 60.6 |
| Regression after R2 | `regress777.py` | 15.1 |
| MT' Nov25 B (with R2) | `arm777.py nov25 B MT` | 270.0 |
| Gate, scoring, figures (CPU) | `post777.py gate`, `figs777.py` | 0 |

- **GPU:** **898 GPU-process seconds** against the 4,500 cap. Wasted on the two failed launches and the diagnosis: 124 s.
- **CPU:** about 880 CPU-s inside GPU processes plus about 60 CPU-s of scoring, against the 7,200 cap.
- **Shrink ladder:** not reached, because the gate stopped the chain first.

### eps values (sealed, `configs/seal777.json` `eps`)
| Half | M xyz / rotation / scaling | X xyz / rotation / scaling |
|---|---|---|
| Nov18 A | 3.64e-4 / 1.81e-5 / 2.0e-13 | 6.07e-4 / 1.25e-5 / 4.1e-13 |
| Nov18 B | 4.06e-4 / 9.08e-5 / 2.6e-12 | 5.57e-4 / 9.67e-5 / 4.2e-12 |
| Nov25 A | 5.66e-5 / 3.09e-5 / 4.7e-17 | 1.08e-4 / 3.75e-5 / 1.1e-16 |
| Nov25 B | 9.73e-5 / 4.35e-5 / 3.2e-14 | 1.74e-4 / 4.40e-5 / 8.7e-14 |
| Dec8 A | 9.59e-5 / 5.64e-5 / 1.8e-14 | 2.09e-4 / 6.11e-5 / 8.9e-14 |
| Dec8 B | 5.03e-5 / 1.66e-5 / 2.0e-15 | 1.63e-4 / 3.62e-5 / 9.7e-15 |

- **Zero-gradient shares at calibration:** xyz/rotation 16–29% exactly zero (surfels not seen by those 16 frames), scaling 41–56%.
- **Per-group quantiles:** in `outputs/calib777_<dive>.json`.

## Results

### Manipulation check (pooled MT', rank deciles, 775 readout code)
| | Bar | 777 Nov18 B | 777 Nov25 B | Pooled | 775 pooled |
|---|---|---|---|---|---|
| Lowest/top-decile median step ratio (median over updates) | ≤ 0.2 | 0.016 | 0.136 | **0.040** | 0.508 |
| Update-1 median step | ≤ 2 mm | 0.19 mm | 0.55 mm | **0.37 mm** | 8.66 mm |
| Lowest-decile surfels moving ≥ 1 mm per update | (info) | 0.3% | 12.7% | | 66% |
| Median step per update | (info) | 0.19 mm | 0.69 mm | | ~1–2 mm late |

- **Passed**, and each arm asserted that the applied group eps equal the sealed values (`eps_applied` in the arm records).

### Gate O1 and the truth-start cells (old cell reused from 775, not rerun)
| Arm | Strict start → final | 30-mm | Loss start (truth) → final | Excess | O1 | 775 old cell |
|---|---|---|---|---|---|---|
| MT' Nov18 B | 12 → **12**, none lost | 12 → 12 | 0.22536 → 0.22735 | **+0.00198** | fail (loss) | 12 → 9, lost bottom MM-PM, leg PM, top MM-PM; +0.0033 |
| MT' Nov25 B | 12 → **12**, none lost | 12 → 12 | 0.32556 → 0.33689 | **+0.01133** | fail (loss) | 12 → 10, lost bottom MM-MP, leg PM; +0.0155 |

### Surface and motion (truth starts)
| Arm | Displacement median / p95 mm | Overlap components start → final | Skin distance median mm | Area ≤ 30 mm | Size change > 10% | Clamps scale / opacity / points | Non-finite grad entries zeroed | Updates / passes |
|---|---|---|---|---|---|---|---|---|
| 777 Nov18 B | **7.5 / 34** (775: 61 / 135) | 1 → 76 (775: 725) | 1.9 → 3.7 (775: 36.4) | 1.00 → 0.98 (775: 0.44) | 57% (775: 80%) | 292 / 0 / 119 | 0 | 63 / 4.13 |
| 777 Nov25 B | **22 / 57** (775: 51 / 149) | 1 → 271 (775: 1158) | 1.9 → 7.1 (775: 23.4) | 1.00 → 0.92 (775: 0.57) | 74% (775: 78%) | 40 / 0 / 198 | 7 | 60 / 1.58 |

- **Loss path:**
  - Nov18 B S1 refits went 0.2319 (after the first pass), 0.2297, 0.2275, final 0.2273. 775 went 0.2350, 0.2301, 0.2289, 0.2286, final 0.2287.
  - Nov25 B went 0.3361 after the pass, final 0.3369. 775 went 0.3399, final 0.3410.
  - The calmer optimizer is lower at every matching point but still above the truth.
- **Per-pipe height medians** (`per_pipe_final`): Nov18 B within −0.6…+1.3 mm, Nov25 B within −0.6…+4.4 mm. 775's vertical splitting is gone.
- **All arms** finished within 300 s (265 / 268 s active). No evaluator path was opened (`denied` empty).

### Cells not run (sealed skip under O1 failure)
- XS' (six halves), MS' (four halves) and XT' (two halves) were not run.
- R7, the XS' union and the MS'/XS' loss tests are therefore unmeasured. They are not zeros.
- The 763 XS union of 7/12 and 775's MS cells remain the latest values for those designs.

### Exports
- **Arm finals:** `outputs/<dive>/arms/final_B_s0_MT.npz`.
- **Arm records** (per-update steps, refits, eps_applied): `arm_B_s0_MT.json`.
- **Scores:** `outputs/<dive>/score777_MT_B.json`.
- **Meshes:** `outputs/meshes/`.
- **Decision record:** `outputs/post777.json`.
- **Gate:** `outputs/gate777.json`.
- **NaN evidence:** `outputs/diagnan777.json` and `outputs/nan_evidence_ckpt_nov25_B_MT_u18.pt`.

## Failures and dead ends
- **R1 (mechanical):** the first MT' launch died at `mkdir` (missing `outputs/nov18`) before any update. Fixed with `parents=True` and relaunched from scratch; 2 GPU-s lost.
- **R2 (mechanical, a renderer numerical edge case):** Nov25 B MT' attempt 1 produced a NaN gradient for one surfel at update 18 and then crashed in `eigvalsh`.
  - The NaN covered 3 xyz and 4 rotation entries; scale, opacity and points stayed finite.
  - The diagnosis replayed the run deterministically to update 17. The NaN arises in the backward pass of frame 129 for surfel 3269, which looks ordinary: unit quaternion, scales 6.0 × 10.2 mm, opacity 0.48, finite forward prediction.
  - Repair: only when `geometry_eps` is present, non-finite gradient entries are set to zero before the Adam step and counted (`clamp_hits.nonfinite_grad`). Regression shows it is a no-op on finite gradients. The 775 path is unaffected because the guard is inactive without the key.
  - The rerun zeroed 7 entries in total. Attempt 1 and the diagnosis cost 122 GPU-s.
  - **Disclosure:** the guard is a numerical-safety change that the sealed recipe did not foresee. It cannot have helped the gate, since the gate failed on loss in both arms, including Nov18 B where the guard never fired.
- **The rule's weak spot (diagnosis, not tested):** p90 of a mostly-zero gradient distribution gives the scale group an eps far below its typical non-zero gradient, so scales keep sign-like steps. The brief fixed one rule and one quantile, so this was not retuned.

## Next steps (ranked)
1. **OPT-FAIL fallback (3 January):** choose between the constrained representation (the ring-constrained tube baseline) and stopping free surfels. 778 exits.
2. **If another optimizer test is still wanted,** it should be a new declared rule that also covers scale and opacity, for example an eps from non-zero gradients only, or sign-free size steps. Test it on the same two MT' arms first, with O1 as the first gate (≈ 600 GPU-s). It should not be a retune of this one.
3. **The XS'/MS' questions** (law mismatch and refinement under calm steps) stay open and are only worth asking after O1 holds.

## Reproduce
```
cd ~/sonar-recon/experiments/777-calm-geometry-steps-on-the-twin-gradient-proportional-adam; . ./bin_env.sh
scripts/gpujob.sh regress $PY -B scripts/regress777.py      # needs outputs/nov18/arms/arm_B_s0_MT.json for part (4); parts 1-3 run without it
for d in nov18 nov25 dec8; do scripts/gpujob.sh calib_$d $PY -B scripts/calib777.py $d; done
python3 scripts/mkcfg777.py; python3 scripts/seal777.py
scripts/chain777.sh                                         # MT' arms, gate (post777.py gate), then the rest only if the gate passes
$PY -I scripts/post777.py; $PY -I scripts/figs777.py
```

## Questions for Gavin
None.
