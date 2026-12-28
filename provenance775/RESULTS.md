# 775 — Matched-law twin: does the free-surfel fit hold and refine the cube when the echoes come from its own law?
Status: complete        Worker: claude (Opus 5.5)   Wall time: 1:05 (11:35–12:40 CST, 28 Dec 2026)

**Simulation only (an "inverse crime" for the matched arms). It adds no real map, no accepted surface and no pipe. Real 0/12 is unchanged.**

Decision changed: **yes. Branch F, sealed in `configs/seal775.json` before any arm.** Free surfels drift off the cube even when the echoes come from their own law.
- **Evidence:** both matched truth-start arms (MT) lose strict pipes: Nov18 B 12 → 9 and Nov25 B 12 → 10. Two of six matched mapper-start halves (MS) also lose a starting strict pipe: Dec8 A and Dec8 B.
- **Next step (from the brief):** no further free-surfel real fit. The 2 January report chooses between a constrained representation and a declared optimizer change.
- **The sealed step-size rule names the optimizer change, but only just.** The pooled MT ratio of lowest-decile to top-decile step is 0.508 against a bar of 0.5 (Nov18 B alone gives 0.486). The other condition is met clearly: 66% of lowest-gradient surfels still move at least 1 mm per update, against a bar of 50%. Treat the choice as marginal.
- **Mismatch matters too, but it does not decide the branch.** Under the matched law the true cube has a lower loss than every final cloud in all six halves; under 763's law the clouds beat the truth in all six. MS refines 7 of 10 pooled convertible pipes, against 2 of 10 for 763's arms from the same starts. So 763's "truth loses" came from the law mismatch, and on top of that the optimizer drifts off the truth.

**Most important picture: `figs/775_strict_2x2.png`.** Then `figs/775_fourview_nov18_B_MT.png`, `figs/775_fourview_nov18_B_MS.png` and `figs/775_fourview_nov25_B_MT.png`.

## Pre-flight
- **No relevant updates.** The brief was written 1 s before start. No new decision, dataset or physical-fact row applies.
- **763 inputs verified:**
  - seal763 `fb0c842d…`, and all 30 of its sealed input hashes match;
  - core771 `ed4cb7fc…`;
  - protocol `96dc8e9b…`, which matches the brief;
  - fork `36cc1ae`;
  - truth maps `outputs/diag/truth_*`, starts `start_*_*.npz`, synthetic frames `synth/*`.
- **Truth coefficients:** 763 saved only the truth losses, not the coefficients. I re-profiled the truth map on 763's frames, and the loss reproduces `truthprof763` with |Δ| = 0.0 in all six halves.
- **Order deviation, disclosed:** the brief says "push before any GPU work". The Nov18 matched-frame build (190 GPU-s) started about 3 minutes before the first push (7da7b92). The seal (18cf044) was pushed before any arm.

## Summary
- **What was tried:** a 2×2 design on 763's twin. Frames are either the fitter's own forward prediction of the true cube plus the same empty-water noise (M), or 763's 743-law frames (X). Starts are either the mapper map (S) or the true cube (T). Trainer, rates, clamps, k = 8, seed 0, the 300-s rule, the S1 refits and the readout are all unchanged.
- **Gates passed:**
  - G1: the noiseless matched truth loss is ≤ 4e-16 in every half. The bar was 1e-4 × the 763 truth loss.
  - G2: on noisy M, the truth loss is below the mapper start in all six halves.
- **MS (own law, mapper start):**
  - Strict pipes went from 23 to 28 summed over halves (763: 23 to 18). Nov18 A 2 → 6, Nov18 B 4 → 6, Nov25 A/B 5 → 5, Dec8 A 4 → 4 (one lost, one gained), Dec8 B 3 → 2.
  - 7 of 10 pooled convertible pipes were made strict.
  - Dec8 loses the same pipes 763 lost: top PM-PP and top MM-MP.
- **MT (own law, truth start):**
  - 12 → 9 and 12 → 10 strict pipes, with median surfel moves of 61 and 51 mm.
  - **The TRAIN loss rises from its starting value** (0.2254 → 0.2287 and 0.3256 → 0.3410). The optimizer moves uphill away from the true cube.
- **XT (743 law, truth start):** 12 → 6 and 12 → 11, with the loss falling (0.2676 → 0.1909 and 0.3280 → 0.3197). The mismatched objective actively pulls surfels off the true cube.
- **Step readout:** on update 1 every surfel with a nonzero gradient moves 8.66 mm (√3 × the 5 mm rate). This is Adam's sign step under eps = 1e-15. Later steps are about 1–2 mm and only weakly depend on gradient size.
- **Single most useful next step:** one sealed simulation test of a declared optimizer change on this same 2×2, and a constrained-representation arm next to it, both from the MT truth start. The bar: keep 12/12 under the matched law, then refine MS. Real data comes only after that.

## Setup
- **`bin/run_meta.sh`** (`provenance/run_meta.txt`):
  - harness 2a90cf30 (master);
  - third_party/Unbiased_Surfel_sonar d8dea36c5;
  - neusis 8f34722d9;
  - sonar_splat 8a46a2a11.
  - No submodule edits.
- **Fork:** https://github.com/gavingavinchan/Unbiased_Surfel_sonar, branch **`exp/775-matched-law-twin`** from 763's `36cc1ae` (renderer c8fef50, unchanged).
  - `7da7b92`: optional config key `treated_target` in `core771.Half.target`, which returns an already-treated target. With the key absent the code path is unchanged. Regression check (`outputs/regress775.json`): targets are byte-identical to the 763 fork on the real PNG path and on the 763 synthetic path, halves A and B.
  - `18cf044`: seal775, runners and Nov18 gate receipts, pushed before any arm.
  - `4a63bb8`: readout repair R1 (below).
  - The final results commit is listed in `## Reproduce`.
- **Method:** Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587, through Gavin's sonar fork. The trainer is the 771/772 core (Adam (0.9, 0.999, 1e-15); lr xyz 0.005; clamps scale [1, 30] mm, opacity [0.001, 0.999]; point ball 20 mm).
- **Matched frames M** (`scripts/build775.py`):
  - Clean M = blur3(a_n·narrow + a_f·faint + Σ a_k·point_k) of 763's truth map, using the re-profiled 763 coefficients. The background splines are excluded because the noise supplies the background.
  - Noisy M = clean M + treat(Nr). Nr is 763's same-dive raw empty-water grey (lib742 `noise_images`, column map and seed 742), reproduced by `scripts/noise775.py`. Treat is core771's own treatment (row median, clamp, 3×3 blur, /255).
  - Check on Nr: wherever the 743 render is zero, the reproduced Nr equals 763's saved synthetic pixel in float16. That holds for 90–93% of pixels, and img − Nr ≥ 0 everywhere.
  - **G1 repair, declared fallback:** with the 763 coefficients as profiled, G1 failed in every half, only through the 1e-3 point-amplitude penalty. For example Nov18 A loss 1.65e-4 against bar 2.8e-5, of which the penalty was 1.39e-4. The construction was therefore redone with the 8 endpoint-point amplitudes zeroed, and G1 then passes at ≤ 4e-16. The object coefficients are recovered to 1e-8. Original failures are kept in `outputs/<dive>/build775.json`.
  - The fallback was observed on Nov18 before the seal and written into it.
- **Configs:** `configs/fit775_<dive>_{X_truth,G1,M_truth,M_map}.json`, derived from 763's `fit763_<dive>.json`. Env, poses, frame, range start and bearing are unchanged.
- **Seal:** `configs/seal775.json`, SHA256 `d0af68d2…`. It holds the arms, order, readouts, branch table with F precedence, the step rule operationalisation and the shrink ladder.
- **Interpreter:** `experiments/024c-…/.venv-surfel` (torch 2.10 cu128), read-only.
- **Resources:**
  - One GPU process at a time (`scripts/gpujob.sh`), 1 library thread. The noise reproduction used 3 concurrent CPU processes.
  - Peak VRAM (`torch.cuda.max_memory_allocated`) was 1.56 GB, and the desktop was unaffected.
  - No process is left running. Experiment directory: 290 MB, of which matched frames are 197 MB.

## What was run
| Step | Script | GPU-process s |
|---|---|---|
| Nr reproduction and check (CPU) | `noise775.py <dive>` | 0 |
| Regression (key absent = 763 fork) | `regress775.py` | 1.4 |
| Truth re-profile, M build, G1/G2, MS/MT/XT start profiles | `build775.py <dive>` | 190 + 478 + 127 |
| Ten arms, sealed order | `chain775.sh` → `arm775.py <dive> <half> MS/MT/XT` | 2,660 (10 × 259–268 s) |
| Scoring, decision, figures (CPU) | `post775.py`, `figs775.py` | 0 |

- **GPU:** 3,457 GPU-process seconds against the 4,500 cap (forecast 3,500).
- **CPU:** about 3,455 CPU-s inside GPU processes plus about 200 CPU-s of CPU stages, against the 7,200 cap.
- **Shrink ladder:** not triggered. Measured 264 s per arm after Nov18 B.
- **Readout repair R1 (mechanical, observer only, `4a63bb8`):**
  - The step readout's value-quantile deciles came out empty when 10% or more of surfels had exactly zero gradient, because the tied edges put them all into one bucket.
  - From Nov25 B MS onward the readout adds rank deciles and the zero-gradient share.
  - For the two arms run before the repair (Nov18 B MS and MT), the lowest non-empty bucket stands in for the lowest decile. This is disclosed in `decile_source`.
  - No fit computation changed.

## Results

### Gates (`outputs/<dive>/build775.json`)
| Half | Truth re-profile vs 763 | G1 at 763 coefficients (failed) | G1 with points zeroed | G2: truth / mapper loss on noisy M |
|---|---|---|---|---|
| Nov18 A / B | Δ 0 / 0 | 1.65e-4 / 1.84e-4 | 9.4e-17 / 1.8e-16 | 0.2464 < 0.2802 / 0.2254 < 0.2626 |
| Nov25 A / B | Δ 0 / 0 | 1.11e-3 / 1.31e-3 | −6.5e-17 / 1.8e-16 | 0.3405 < 0.3625 / 0.3256 < 0.3533 |
| Dec8 A / B | Δ 0 / 0 | 1.98e-3 / 1.85e-3 | 2.1e-16 / 4.0e-16 | 0.3218 < 0.3468 / 0.3239 < 0.3563 |

- **Truth-start readouts before fitting:** 12/12 strict and 12/12 at 30 mm for the MT and XT starts on Nov18 B and Nov25 B.

### The 2×2 (strict lib744 10 mm / 2°, active mask; every surfel survives)
| Half | MS: own law, mapper start | MT: own law, truth start | XT: 743 law, truth start | XS: 763 arm (reused) |
|---|---|---|---|---|
| Nov18 B | 4 → **6**, none lost, +leg MM, leg PP | 12 → **9**, lost bottom MM-PM, leg PM, top MM-PM | 12 → **6**, lost 4 legs, top MM-PM, top PM-PP | 4 → 2, lost bottom MP-PP, leg PM |
| Nov25 B | 5 → **5**, none lost | 12 → **10**, lost bottom MM-MP, leg PM | 12 → **11**, lost top MM-PM | 5 → 4, lost 2 |
| Dec8 A | 4 → 4, **lost top PM-PP**, +bottom PM-PP | – | – | 4 → 4, lost top PM-PP, +bottom PM-PP |
| Dec8 B | 3 → 2, **lost top MM-MP** | – | – | 3 → 2, lost top MM-MP |
| Nov18 A | 2 → **6**, none lost, +4 legs | – | – | 2 → 2 |
| Nov25 A | 5 → 5, none lost (**sub-epoch**, 0.99 pass, pre-labelled) | – | – | 5 → 4 (sub-epoch) |

- **Pooled MS:**
  - 23 → 28 strict (XS: 23 → 18).
  - Convertible made strict: 7 of 10 (XS: 2 of 10).
  - Union over the six halves: 8 → 10 of 12 (XS: 8 → 7).
- **Sealed branch (`outputs/post775.json` `decision`):** **F**. MS lost a starting pipe in 2 halves, and MT lost pipes in both arms. L and H both required no loss anywhere.

### Loss beside truth on the same frames (TRAIN, k = 8)
| Arm | Start | Final | Truth on the same frames | Final below truth? |
|---|---|---|---|---|
| Nov18 B MS / MT / XT | 0.2626 / 0.2254 / 0.2676 | 0.2321 / **0.2287** / 0.1909 | 0.2254 / 0.2254 / 0.2676 | no / no (rose) / **yes** |
| Nov25 B MS / MT / XT | 0.3533 / 0.3256 / 0.3280 | 0.3498 / **0.3410** / 0.3197 | 0.3256 / 0.3256 / 0.3280 | no / no (rose) / **yes** |
| Dec8 A / B MS | 0.3468 / 0.3563 | 0.3365 / 0.3416 | 0.3218 / 0.3239 | no / no |
| Nov18 A / Nov25 A MS | 0.2802 / 0.3625 | 0.2521 / 0.3574 | 0.2464 / 0.3405 | no / no |

- **Under the matched law the truth is the lowest loss in every half.** No fitted cloud beats it, the reverse of 763's diagnostic. The free fit nonetheless moves away from the truth even when it starts on it, and pays for that in loss. This is drift, not descent.

### Surface and motion
| Arm | Displacement median / p95 mm | Overlap comps start → final | Skin distance median mm | Area ≤ 30 mm | Clamps scale / opacity / points | Updates / passes |
|---|---|---|---|---|---|---|
| Nov18 B MS | 72 / 165 | 9 → 864 | 14.2 → 18.0 | 0.70 → 0.57 | 217/0/946 | 64 / 4.20 |
| Nov18 B MT | 61 / 135 | 1 → 725 | 1.9 → 36.4 | 1.00 → 0.44 | 461/0/244 | 67 / 4.39 |
| Nov18 B XT | 67 / 134 | 1 → 1087 | 1.9 → 34.5 | 1.00 → 0.44 | 534/0/317 | 64 / 4.20 |
| Nov25 B MS | 57 / 155 | 6 → 999 | 11.5 → 26.1 | 0.69 → 0.54 | 280/0/980 | 65 / 1.71 |
| Nov25 B MT | 51 / 149 | 1 → 1158 | 1.9 → 23.4 | 1.00 → 0.57 | 364/0/195 | 60 / 1.58 |
| Nov25 B XT | 66 / 153 | 1 → 1164 | 1.9 → 32.5 | 1.00 → 0.47 | 399/0/170 | 60 / 1.58 |
| Dec8 A MS | 56 / 120 | 9 → 1207 | 30.9 → 53.2 | 0.50 → 0.39 | 57/0/662 | 51 / 5.51 |
| Dec8 B MS | 63 / 129 | 18 → 1723 | 62.7 → 67.9 | 0.36 → 0.40 | 0/0/295 | 37 / 3.22 |
| Nov18 A MS | 65 / 188 | 7 → 959 | 25.4 → 12.4 | 0.57 → 0.60 | 434/0/890 | 61 / 3.87 |
| Nov25 A MS | 51 / 119 | 10 → 1431 | 23.4 → 29.8 | 0.54 → 0.50 | 5/0/494 | 36 / 0.99 (sub-epoch) |

- **Arm timing:** all arms finished within 300 s (259–268 s active). No evaluator path was opened (`denied` is empty).
- **Truth-start axis offsets** (per pipe; sideways / height medians in `outputs/post775.json` `per_pipe_final`):
  - Under the matched law, level pipes split **vertically outward**. Nov18 B tops move +29 to +49 mm and bottoms −12 to −38 mm; Nov25 B tops +17 to +27 mm and bottoms −8 to −13 mm.
  - Sideways offsets stay mostly under 10 mm, apart from Nov18 B top MM-PM at −22 mm.
  - Under the 743 law (XT, Nov18 B) the tops move down by 13–48 mm, and leg sideways offsets reach 11–16 mm.
  - Height along the sonar's elevation is the weakly observed direction, which fits a drift that the loss does not pull back.

### Step-size readout (sealed, informative; `steps` in each `arm_*.json`)
| Arm | Median fraction of lowest-gradient-decile surfels moving ≥ 1 mm | Median lowest/top-decile step ratio | Update-1 median step | Last-update median step |
|---|---|---|---|---|
| Nov18 B MT (value buckets) | 0.60 | 0.486 | 8.66 mm | 1.14 mm |
| Nov25 B MT (rank deciles) | 0.66 | 0.550 | 8.66 mm | 1.03 mm |
| **MT pooled (rule)** | **0.66 > 0.5** | **0.508 ≥ 0.5** | | |
| XT Nov18 B / Nov25 B | 0.74 / 0.60 | 0.69 / 0.43 | | |
| MS range across halves | 0.49–0.73 | 0.33–0.49 | | |

- **The sealed rule names the optimizer change**, but the ratio clears its bar by 0.008, and one of the two MT arms alone would not.
- Exactly-zero gradients cover a median 1.6% of surfels per update on Nov25 B MT, and those surfels contribute 1.1% of the displacement. Most drift comes from small-but-nonzero gradients taking near-full Adam steps.

### Exports
- **Meshes:** `outputs/meshes/<dive>_<arm>_{start,final}_<h>_{active,unmasked}.obj`.
- **Arm finals and checkpoints:** `outputs/<dive>/arms/`.
- **Scores:** `outputs/<dive>/score775_<arm>_<h>.json`.
- **Matched frames:** `outputs/matched/`.
- **Decision record:** `outputs/post775.json`.

## Failures and dead ends
- **G1 failed at the 763 coefficients in all halves**, only through the declared point penalty. It was repaired by zeroing the point amplitudes in the construction, as declared. The matched frames therefore contain no endpoint-point echoes.
- **Step readout R1:** empty value deciles under tied zero gradients, repaired (see above). The first two arms use the fallback reading.
- **The 300-s budget gives 36–67 updates**, about 1–5.5 passes. Nov25 A MS is sub-epoch, so its no-gain is not a rejection.
- **Not tested:** whether the MT drift would reverse with more updates or with decaying rates. The loss rising while the steps shrink (about 1 mm at the end) says it does not self-correct within this budget.

## Next steps (ranked)
1. **2 January report, under branch F:** one sealed simulation arm pair on this exact 2×2.
   - (a) A declared optimizer change, chosen marginally by the step rule. Examples: Adam eps raised so steps scale with gradient, or a trust-region / step cap below the 10 mm tolerance.
   - (b) The chair's deferred ring-constrained tube baseline, i.e. the constrained representation.
   - Bar: MT keeps 12/12 under the matched law, then MS refines with no loss.
   - Cost: about 10 arms, roughly 3,500 GPU-s, as measured here.
2. **Law/representation change after that.** XT and the loss table show the 743-law objective prefers drifted clouds over the truth (loss 0.268 → 0.191 from the truth). Once the optimizer holds the matched truth, 776's residual census should name the law term.
3. **No further free-surfel real fit** (branch F).

## Reproduce
```
cd ~/sonar-recon/experiments/775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube; . ./bin_env.sh
python3 scripts/mkcfg775.py
for d in nov18 nov25 dec8; do python3 -I scripts/noise775.py $d; done
CFG763=$PWD/configs/fit775_nov18_X_truth.json scripts/gpujob.sh build_nov18 $PY -B scripts/build775.py nov18
python3 scripts/seal775.py
scripts/chain775.sh                       # regression, nov25/dec8 builds, ten arms in sealed order
$PY -I scripts/post775.py; $PY -I scripts/figs775.py
```
Fork: branch `exp/775-matched-law-twin`, commits 7da7b92 → 18cf044 → 4a63bb8 → final results commit (see `git -C fork log -1`).

## Questions for Gavin
None.
