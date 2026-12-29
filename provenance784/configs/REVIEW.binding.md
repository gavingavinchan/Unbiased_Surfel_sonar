Headline: holds with corrections

Changes next step: yes. Both briefs ask useful questions, but as sealed each is likely to give a misleading answer.
- **784:** its NOISE-RISK label fires almost by construction. With 61 frames in fifteen 4-frame batches plus one single-frame batch, the noise fraction f comes out near 0.94 when the full gradient has no signal at all, which is above the 0.9 bar. The label also cannot tell apart the 780 review's two remedies (full-batch versus rate decay).
- **783:** it fits the leg-strength term (LEG) while azimuth spread is left unmodelled. The twin generator's known 3-pixel column blur alone predicts the leg dimming that 779 saw, so the census would probably nominate LEG for what is really azimuth spread.

With the corrections below, both can run without another plan review.

Run 784 first. A `Resources: gpu` brief holds the GPU token for its whole run, including implementation time. 783's amended implementation is the larger job, and 784 is the input the 3 January decision needs.

Brief: 783-full-scene-pipe-contributions-and-controlled-law-census.md | holds with corrections

What holds:
- **Decomposition is sound.** The rendered image is linear in per-surfel returns until `torch.clamp(rendered_image, 0, 1)` and the 10-row mask (776 fork `gaussian_renderer/__init__.py:2057-2062`). Visibility does not depend on intensity (`:1759-1768`).
- **Cost basis is right.** 776's six twin passes sum to 108.2 s (`prof776_twin_*.json`).
- **Carried demands.** The 782 review's demands on parity, windows, nuisance and fair complexity are all carried over.

Mandatory corrections. Where these conflict with 783-PROTOCOL.md they replace it. Seal the amended protocol before any statistic that uses targets, and record both hashes.

1. **Leg strength is confounded with azimuth spread.**
   - **What already matches.** The move2 law already copies the 743 law term for term: the 3° mirror lobe, the angular line measure and the (−7.5°, 9°) beam (renderer `:1568-1585`, matching `lib730.py:34`).
   - **Remaining known differences.** The main ones are two:
     - 675's blob: `lib677.py:31-33`, σ_row 2 px and σ_col 3 px ≈ 1.41°, truncated at ±12 px, applied in `lib730.image_cfg:109`.
     - Per-group strengths: 730/731 fitted these on real data (`gen763.py:18-20`), with the M5 LEGM/LEGE normalisation (`lib730.py:95-99`).
   - **Why it matters.** Blurring cuts the least-squares amplitude of a compact leg spot far more than that of an extended level-pipe arc. My estimate is a leg/level ratio of about 0.35–0.45 from the blob alone. That matches 779's leg geometric means of 0.41–0.47 and is below the 0.6 bar.
   - **Fit.** Use the combined operator A·B[Σ_c a_c·C(G_σ*(E_level,c + r·E_leg,c))]. Alternate for two rounds: σ given r = 1, then r given σ, then σ given r, then r given σ.
   - **Bars.** The LEG bars apply to r̂ at the final σ̂. The AZIMUTH bar applies to σ̂ at r̂.
   - **Held-out gains.** Use each term's unique contribution:
     - LEG gain = SSE(σ̂, 1) − SSE(σ̂, r̂)
     - AZIMUTH gain = SSE(0, r̂) − SSE(σ̂, r̂)

     If both terms transfer, these gains decide between them. An exact tie still goes to LEG.

2. **AZIMUTH statistic.**
   - **Problem.** For level pipes, the per-row RMS width about each row's own centroid is dominated by geometry: two branches near closest approach, and long crossings where a pipe lies across the beam. The median over at least 10 of 12 pipes can therefore stay below 1.5 even with the known 3-px kernel.
   - **Bar.** Qualify AZIMUTH on σ̂ ≥ 1.118·w_leg. That is the 1.5 width ratio translated to a compact source. Here w_leg is the half's median surfel per-row RMS leg width, computed from predictions only, before any target is read.
   - **Raw ratio.** Keep it as a descriptive readout, with legs and level pipes reported separately.
   - **Twin positive control.** If a twin dive gives σ̂ < 1.5 px, the test is insensitive there. Record that as UNAVAILABLE, not NO.

3. **Planted recovery must use realistic residuals.** Plant each case into the half's own baseline residual, fitted on all TRAIN blocks of that half:
   - σ = 3 px with r = 1: must give no LEG call, and r̂ within 10% of 1.
   - σ = 0 with r = 0.5: must give no AZIMUTH call, and r̂ within 10% of 0.5.
   - The null case.

   Any failure makes that term UNAVAILABLE.

4. **Confounds that hit the real dives.**
   - **Registration.** A bearing error of about 1° on a leg spot about 1 px wide costs more amplitude than the bar's margin.
     - The bearings are inherited experimental settings: Nov18 −0.7° and Nov25 −1.8°. The range-law row in physical-facts also records a 1.2° azimuth offset for Nov18.
     - Add shared shift nuisances, azimuth ±3° and range ±30 mm, on twin and real alike. Fit them inside the baseline on the training folds, then hold them fixed for the candidates.
     - A fit that hits either bound is UNAVAILABLE.
     - These are fit nuisances that the camera-first rule allows, not calibrations.
   - **Attachments.** The 18 balls, the cords just inside each leg and the crossed cords at the middles of the bottom pipes all fall inside the padded windows (physical-facts row; ball/cord bands in 776's seal).
     - In real halves, exclude pixels whose elevation arc touches those bands from both the fits and the width statistics.
     - Report the unmasked results as descriptive only.
     - A pipe left with too few usable rows is non-identifiable.

5. **Check that the off-target controls are feasible before reading any target.**
   - **Problem.** At the Dec8 distances of 1.30–1.93 m (735), the cube spans roughly 19–31° of azimuth (my estimate). With ±6° padding, a ±30° shift often lands on the cube itself or off the ±60° fan edge.
   - **Definition.** The control shifts the whole term, which both r and σ need.
   - **Feasibility count.** Count feasible blocks per half from geometry alone.
   - **Fallback.** If any real half keeps fewer than 5 blocks with both controls, use, frame by frame, the smallest shift in {30°, 40°, 50°} that clears both sides, or else the single side that clears. Seal this choice before any target is read.

6. **Blocks and stride.**
   - **Block definition.** Use the definition in `heldout774.py:13`: non-empty 5-second bins counted from the half's first frame.
   - **Current counts.** From the saved held-out tables:

     | Half | Frames | Blocks |
     |---|---|---|
     | Dec8 A | 37 | 6 |
     | Dec8 B | 46 | 10 |
     | Nov18 A | 63 | 13 |
     | Nov18 B | 61 | 8 |
     | Nov25 A | 145 | 19 |
     | Nov25 B | 152 | 37 |

   - **Stride rule.** A plain stride of 4 could leave Dec8 A with fewer than 5 blocks. Thin frames within blocks instead, keeping at least one frame in every non-empty block.
   - **Pre-seal check.** From timestamps, confirm at least 5 blocks per half and at least one per fold.

7. **CPU gate.** The pilot must also forecast CPU for the amended design. Apply the stride ladder if CPU exceeds 4,800 s, as well as if GPU exceeds 500 s.

8. **Disclosure.** Twin–real agreement is partly built in: the twin's strengths and blob were taken from these same real echoes. Passing on the twin validates the method but is not independent evidence of transfer. Also report a_n and a_f for each half: in 776's real Nov18 A, a_n = 0 (`prof776_real_nov18.json:12-15`), so both terms act only through the faint channel there.

Recommended competing approach: add a BLOB675 candidate with no free scalar (the fixed 2-px row / 3-px column kernel) to the held-out comparison. If it matches the fitted σ̂ gain on real data, the later intervention can use a known, reference-free kernel instead of a fitted width.

Brief: 784-fixed-truth-gradient-audit-for-the-january-decision.md | holds with corrections

What holds:
- **Inputs exist and match.** `update1_B_MT.npz` holds the absolute scaling and opacity steps before clamping (`arm780.py:22-53`). The 780 fork keeps 4-frame batches scaled by N/len(b), plus the per-group eps (`fork/move2_fit/core771.py:213-242`).
- **Formulas are right.** The brief's g_b and d = −lr·g/(|g| + eps) correctly reproduce torch's first Adam step.
- **Cost fits.** In 780's log, 4-frame updates take 3.0–3.6 s and a 61-frame forward pass takes 13.0 s. All gradients plus the eight probes come to roughly 190 s, under the 250 s bar.

Mandatory corrections. Where these conflict with 784-PROTOCOL.md they replace it. Seal before any statistic.

1. **Demote f.**
   - **Null value.** For this 15×4+1 partition, f ≈ 15.25/16.25 = 0.94 when the full gradient carries no signal. So f ≥ 0.9 only says the full gradient's signal energy is below about 0.69 of the per-frame scatter.
   - **Why it cannot discriminate.** The points and opacity groups use eps = 1e-15, and the calibrated groups still take at least half-rate steps on their influential entries. A gradient at noise level therefore still moves at nearly full step size.
   - **Reporting.** Report f per group against its null value, together with ρ = ‖g‖² / (Σ_b w_b‖g_b − g‖² / 15.25), which is about 1 at the null. Use neither for a label.

2. **Add four realized first-step probes at h = 1.** Each is passed through the trainer's scale and opacity clamps and its 20-mm point projection. Each uses all 61 frames, frozen coefficients and float64 sums. For each, report the loss change ΔL, the first-order term g·d, and the curvature remainder ΔL − g·d.

   | Probe | Step |
   |---|---|
   | (i) | Fresh-Adam full-batch step d_full |
   | (ii) | Original first-batch step d_b1, which must pass the update1 check |
   | (iii) | Points-only part of d_full |
   | (iv) | Points-only part of d_b1 |

3. **Replace the step-5 labels.** Let τ = max(1e-9, 10 × the difference between two evaluations of L(θ₀)).

   | Label | Condition | January action |
   |---|---|---|
   | STEP-RISK | ΔL_full > τ | Rate decay, step cap or trust region |
   | NOISE-RISK | ΔL_full ≤ τ < ΔL_b1 | Full-batch or larger-batch arm |
   | POINT-RISK | An uphill step whose points-only probe supplies ≥ 50% of its ΔL | Point eps or point freeze |
   | NONE | Both full-batch and first-batch steps go downhill; the excess develops later | No local ranking |
   | UNAVAILABLE | Reproduction or aggregation failure, or a non-finite loss | None |

   The finite-difference checks stay as gradient validation for the split between first-order and curvature terms. A boundary crossing makes that split unavailable but does not void the realized labels.

4. **Funding.** Point-only probes, both finite-difference and realized, may reuse the surfel channels at θ₀, because point echoes are outside the ray-depth visibility (docstring of `move2_points771.py`). First check bitwise on the four timing frames that the reused channels match. The forecast must include every probe.

5. **Picture.** Give a phone-readable bar chart of realized ΔL against τ, with captions.

Why this matters: a 300-s full-batch arm would get only about 5 updates, at roughly 52 s per 61-frame gradient, so its result would also be dominated by the first kick. These probes separate the review's arms (a) and (b) more cheaply.

Batch checks:
- **Four questions:** present in both briefs. The decision answers only hold after corrections 783-1/2 and 784-1/3.
- **Frozen plans versus changed mechanisms:**
  - 783 changes the mechanisms that got 782 rejected.
  - 784 never calls optimizer.step, and the added probes keep the free recipe parked.
- **Protected exploration:** neither brief is young. The forecast 30 December breach of the young-technique share goes to the 29 December checkpoint, with no filler.
- **Real-check debt and the trial:**
  - Neither brief pays any debt or counts as a real map. The 777/780 rows for v1/corrected41 will go MISSED on 2 January.
  - The 50% trial cannot be met anyway. It would need at least 14 more real-map briefs, plus one for each added diagnostic. Only about 9,160 GPU-s remain, and a real map costs 1,419–1,600 GPU-s per dive. The 2 January report should state this arithmetic.
  - A development run of 781, which the trial permits, is the only route that adds maps and pays the 780 debt. Its expected value is low, so that is the checkpoint's decision rather than a correction here.
- **Named fixes:** 779's two named next steps are carried once, since 782 never ran. The 780 review's three arms stay parked until 784 ranks them.
- **Physical facts and owner rules:** the adopted dimensions, mount and camera-first poses are used. The inherited range starts and bearings are labelled experimental. Both briefs are software-only and use existing recordings only. No question for Gavin.

Evidence and limits:
- **Read:** both briefs and protocols, the plan, RECONCILIATION and VALIDATION, the 782 review, and 779/780's RESULTS and REVIEW files.
- **Inspected code:** the renderer, core771 (both forks), `arm780.py`, `fit780_nov18_MT_S.json`, `prof776.py`, `seal776.json`, `lib677.py`/`lib730.py`, `gen763.py` and `heldout774.py`.
- **Where the numbers come from:** `prof776_*.json`, 780's arm log, and the RESULTS tables of 735, 759, 760 and 774.
- **Not verified:** I did not recompute the SHA256 hashes; VALIDATION.md is my only source for those. I loaded no arrays, so everything derived from arrays is indirect.
- **My own estimates:** the 0.35–0.45 leg ratio and the 19–31° cube span.

I ran nothing and edited nothing.
