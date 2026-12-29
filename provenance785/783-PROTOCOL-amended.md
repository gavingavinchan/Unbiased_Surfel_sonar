# Amended 783 numerical protocol — source preparation only

Original protocol follows unchanged. The independent review corrections appended below override conflicting clauses. No executable scientific implementation is sealed by this document; code, geometry, folds, controls and cost pilot still require sealing before targets.

# 783 — Full-scene pipe contributions: test relative leg strength and azimuth spread
Backend: codex
Campaign: Simulator gap register — surfel law versus echoes, proposed
Resources: gpu
Requires: 779-twin-law-parity-where-the-surfel-law-misplaces-the-true-cube-echo

## Goal
Replace rejected, unrun 782 with a visibility-preserving, nuisance-controlled census on the twin and the existing three real dives. Nominate at most one law component for a separately reviewed twin intervention. No reconstruction or law adoption here.

## Why
779 is MIXED. Its descriptive numbers are squared-intensity share ratios and effective areas, not measured amplitudes or azimuth widths. Its 36 pipe median range lags are within 5 mm; this does not bound every echo. The [782 rejection](../60e305a563a14c4ea2493e492cd74e97/REVIEW.md) identifies removal of occluders, endpoint/background contamination, clipped wings and confounded coefficients. This design changes those mechanisms rather than repeating arc attribution. Read that entire review and 776/779 result reviews before implementation.

## Scoreboard
The simulator gap register can gain one identified, transferring discrepancy. Real remains 0/12 and 0 accepted surfaces. Reference pipe labels are evaluation-only; no reference gain becomes inference-time supervision.

## Decision
Use LEG / AZIMUTH / SIM-ONLY / NONE / UNAVAILABLE. A nominated term requires the same two or more eligible dives in twin and real, with both A and B meeting its bars. If both transfer, compare equally parameterized held-out models below; select the larger median normalized SSE reduction across eligible twin+real halves, exact tie to LEG. No passing term means no declared law change. A positive census only commissions a later, newly priced proposal; it cannot reopen 781 or bypass the parked optimizer gate.

## Alternatives
Port all of 743 (expensive, non-identifying); reuse arc or isolated-pipe attribution (known confounds); choose a single full-scene contribution pass plus grouped brightness and controlled spread (chosen). The fixed-state optimizer audit is independent.

## Unavailable
Failed parity, nonfinite data, zero denominators, nuisance collinearity, failed planted recovery, clipped/empty windows, inadequate controls or infeasible forecast produce explicit per-term UNAVAILABLE, never zero or NONE. NONE requires eligible tests that miss their bars. Missing availability cannot be pooled away.

## Inputs
776 `configs/seal776.json`, `outputs/frames/`, `prof776_*`, and fork exp/776-truth-residual-census at 5bb52bc; 763 truth maps, synthetic frames and generator; 775 reproduced noise; 779 clean construction/checks. Verify hashes and timestamp membership. Reuse geometry for both target worlds only after verifying exact camera/map/runtime equality; retain each world's distinct 776 coefficients. Read `data/{real_pipe_table_v1,cube_frame_three_dives_v1}/README.md` and the pose READMEs. Inherited starts Nov25/Dec8/Nov18 =48.8/40/40 mm and bearings from the sealed configs are experimental settings, not revised calibration. Retain 0.635-m edge, 21.3-mm pipe, CAD mount, camera_model_v2, nominal 120°×20° and 3 m; the −25.5°…+10.5° admission and 730 weight are model choices.

Method/source: Yang et al., https://arxiv.org/abs/2503.06587; https://github.com/gavingavinchan/Unbiased_Surfel_sonar. Any diagnostic source change goes in an experiment-local fork branch exp/783-full-scene-contributions, never a submodule. Pin its commit and seal before quantitative output.

## Steps
1. Seal implementations, fold/window membership, controls, parity/recovery bars and cost ladder before reading new statistics. Use 776's k=8 TRAIN frames; retain all six halves. A timing-only pilot of the first two frames of each half chooses the first additional stride in {1,2,4} whose conservative complete forecast is ≤500 GPU-s, leaving 100 s for repairs/closure. Preserve pilot contributions; no outcome-based stride choice. If none fits, stop partial/PAUSED. Reuse valid saved work, not 776 profiles refitted anew.
2. Capture each pipe's narrow/faint deposited emissions **with all surfels and full-scene visibility retained**. Compute visibility once per frame; never remove blockers or change opacity to isolate emission. Save pre-clamp emissions E[p,c], endpoint columns and background separately. For baseline attribution only, share the channel's final saturation factor across contributions and apply its ten-row mask; disclose this convention. Exclude saturated pixels plus their 3×3-blur neighbourhood from identification. All fitted candidates use the exact operator in step 6, not frozen baseline saturation factors.
3. Gate on synthetic overlapping/occluded and saturated fixtures plus retained real frames: unquantized sums reproduce identical full-scene channels/predictions at maxabs≤1e-6, rel-L2≤1e-5 (zero reference: absolute gate). Quantized 776 predictions must agree within that unquantized error plus one local float16 ULP, elementwise. Separate points/background explicitly. Absent diagnostic key must reproduce the old render. Match clean743 treatment to 779, preserving its quantization bound; distinguish clean-signal census from the nonlinear noisy-target treatment. Do not rename either as identical.
4. Build world-specific pipe contributions with the fixed 776 narrow/faint coefficients. Fit the grouped ratio r using step 6's operator, common gain and identical endpoint/background nuisance columns with the inherited point penalty; per-pipe linear NNLS amplitudes are descriptive only. Compute normalized Gram/VIF after projecting out nuisance columns (SVD relative cutoff 1e-10); require grouped gain/ratio Jacobian VIF ≤4 and positive information from all four leg and eight level contributions. Require planted ratios 1 and 0.5 recovered within 10%, without a false LEG call at 1. Report individual pipe VIFs separately. LEG bar: fitted leg/level ratio r ≤0.6 twin and ≤0.7 real, independently in both halves of the same ≥2 dives; zero common gain is unavailable. An identifiable group need not have individually identifiable pipes.
5. AZIMUTH windows come from projected full pipe skins, padded ±6° azimuth and ±30 mm range, not a template intensity cutoff. Subtract other-pipe, endpoint and background predictions fitted on training blocks; use nonnegative residual profiles only after recording signed residuals. Width = intensity-weighted RMS azimuth about its own centroid per range row; aggregate equal-weight median across rows, then frames per pipe, then available pipes per half. Require ≥20 usable frame-row windows/pipe, ≥10/12 identifiable pipes including≥3 legs and≥6 levels, and no >5% profile mass in the outermost1° or image-edge clipping. Ratios require positive baseline width. Test known unchanged and 1.5×-width planted profiles (within10% recovery; no false spread at1). AZIMUTH bar: median target/surfel width≥1.5 in both halves on the same≥2 dives.
6. Define C(Z)=ten-row-mask*clamp(Z,0,1), B=the inherited 3×3 blur, and a_c=the fixed 776 channel coefficient. Before adding the identical fitted point/background nuisance, compare baseline A*B[Σ_c a_c*C(Σ_p E[p,c])], LEG A*B[Σ_c a_c*C(E[level,c]+r*E[leg,c])], and AZIMUTH A*B[Σ_c a_c*C(G_sigma*Σ_p E[p,c])]. Thus gain A acts after channel clipping; leg ratio/azimuth convolution act before it; nuisance is added after B. This exact operator governs fitting, planted recovery and validation. Each correction adds one scalar beyond A. Profile nonnegative A/nuisance at each scalar, with bounded scalar minimization (r∈[0,4], tolerance 1e-3; sigma∈[0,6°], tolerance 0.05 beam; upper-bound hits unavailable). Gaussian convolution is azimuth-only, reflect101, truncated at 3 sigma; verify the saved azimuth grid is uniform before converting degrees to beams. Fit on four folds of complete 5-s TRAIN blocks, test on the fifth (block index modulo 5, no fixed-check frames). Require ≥5 eligible original blocks per half and ≥1 in every fold; report small-sample uncertainty, not independent validation.
   Real transfer additionally requires positive held-out normalized SSE reduction and a positive lower 95% paired 5-s-block bootstrap bound on Δ_true−mean(Δ_plus,Δ_minus), 4000 resamples, seed 758. Here Δ=(SSE_baseline−SSE_candidate)/E_trueblock; use the same positive true-window target-energy denominator for its two controls. Controls translate emissions and geometric windows ±30° in azimuth at the same range, rejecting overlap with projected pipes/points or fan edges. Fix masks across baseline/candidate within each location and pair by original frame/window; require both controls in each eligible block. Controls use identical fitting/nuisance/fold rules. Failed controls or insufficient blocks mean UNAVAILABLE; width ratios alone remain descriptive. Publish every eligible/excluded count and both term verdicts.
7. Save contributions, sufficient statistics, planted recovery, per-half ratios/controls/folds, timings and source seals. RESULTS must say “Decision changed:” with evidence or none and the parked next step. Provide a phone-readable ratio/width chart and representative real/surfel/743 fans with plain captions, run.json and telegram_summary.txt. This diagnostic owes no new-map credit; retain existing fixed-check debts. Any later simulation improvement still owes its matching same-week/within-five-days v1 and corrected41 check.

## Success
A valid sealed verdict or an honest unavailable ending with reusable full-scene contributions and a named blocker. No physical material law, source identity or new surface is certified by reference-conditioned template fits.

## Budget
≤600 GPU-process-s and≤5400 CPU-s, all setup/repairs/closure included, replacing unspent782 within the unchanged weekly8 GPU-h/16 CPU-h. One GPU process; CPU fits up to4 workers, library threads1, single-worker debug path. Forecast evidence: 776's six twin passes total about108 s; decomposition must share visibility. If cost exceeds the remaining cap, checkpoint and report partial, not an extra allocation.

## Pitfalls
Do not use12 free amplitudes to beat a one-parameter blur in the selector. Do not treat real clutter wings, thresholded template support, common saturation attribution or synthetic known-coefficient recovery as physical transfer. Mechanical errors may be repaired within the same cumulative cap with regression evidence and preserved errors; scientific failures cannot change the sealed method/bars. No optimizer variant, new real refit or corner continuation is authorized here.


# Binding independent-review overrides

Run 784 first. A Resources: gpu brief holds the GPU token for its whole run, including implementation time.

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

