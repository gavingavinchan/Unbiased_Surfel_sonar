# 787 protocol — fixed-state rays and branch-qualified gradient readout

Proposed; the wrapper supplies opposite-backend review/publication under the standing procedure, including pending-review publication when ordinary independent-review admission is unavailable. This is a new, bounded diagnosis prompted by 784's result review, not continuation of an optimizer trajectory. It changes no inference law, physical value, epsilon, profile coefficient, target, real-fitting gate or map. The 780 O1 failure and influential-calmness UNREALIZED qualification remain. Labels below rank the 3 January alternatives only.

## 1. Question and fixed inputs

784's full and first-batch h=1 steps increased the fixed objective by 0.000623196754 and 0.00403259465. Its first-batch analytic-direction probes also rose on both sides at h=0.005, while every frame's boundary signature changed. This supports inspecting the relation between the loss and its gradient before recommending a smaller optimizer step; it does not establish a universally wrong gradient or identify a missing derivative.

Read 784 RESULTS.md, REVIEW.md and source seal, then 780 RESULTS.md/REVIEW.md and current CAMPAIGNS. Use only 784's exact Nov18 B MT construction: Map(H.g), the 61 saved timestamps in their saved order, the saved coefficients and energy 485.75579107112014, matched targets, config, rendering and normalization. Inherited Nov18 40-mm range start and -0.7-degree bearing are experimental settings, not adopted calibration. Hash all inputs before work. No target or fold selection occurs here.

Source experiment: `experiments/784-fixed-truth-gradient-audit-for-the-january-decision/`. Reuse `outputs/inputs.json`, `gradients.npz`, `realized_raw_directions.npz`, `realized_displacements.npz`, `baseline.json`, `realized.json`, `finite_difference.json`, `availability.json` and the sealed reconstruction code. Scientific source was `e0bfcbb243c02d7e870c273eaac8c2fd475b89a4`; final evidence commit `9e20cd0b70bd6280a319a76edda9261d050352a4`. Source-only instrumentation changes belong in an experiment-local fork branch; preserve originals.

Reproduce L0 to absolute 1e-9 against 0.22536421484552138 and all state/coefficient hashes before new probes. Keep the original float32 forward/parameter arithmetic, frozen coefficient penalty, and float64 scalar accumulation; do not silently upgrade the renderer to change this objective. No fresh gradients are required: sum the saved per-frame gradient arrays in float64. No optimizer, optimizer state, coefficient solve, refit, new map or on-the-fly ray search is allowed. Replace optimizer.step/Trainer.step with raising guards.

## 2. Three sealed rays in the same raw parameter chart

For groups xyz, rotation, scaling, opacity and points:

- `d_full`: arrays `full_<group>` from `realized_raw_directions.npz`.
- `d_b1`: arrays `b1_<group>` from that same file, reproducing the actual original first-batch float32 Adam displacement before its clamp/projection. This is deliberately not the unrounded analytic batch direction in `directions.npz`.
- `d_grad = -alpha*g`, where g is the sum of the 61 saved signed gradients, concatenated in the listed group order, and **one scalar** alpha = norm(d_full)/norm(g). Compute both Euclidean norms in float64 from the complete concatenation; save alpha, norms and hashes. No per-group or per-coordinate scaling, epsilon, clipping or normalization is permitted in this ray. A zero/non-finite denominator makes this ray unavailable without replacement.

These concatenated raw coordinates have different physical units. The global scaling is a reproducible diagnostic in the existing chart, not a natural metric or a candidate optimizer. Report physical xyz/point displacements and rotation/scaling/opacity changes separately.

Every state is a disposable copy made directly from theta0. Apply theta0+h*d in the inherited parameter dtype, then apply exactly the trainer's scaling/opacity clamps and 20-mm point projection. Evaluate all 61 frames with the fixed coefficients, then restore and hash-check theta0 and coefficients. Never use a probe as the next probe's start. Save both requested and actual rounded/projected displacements, clamp/projection hit counts and relative displacement error. Never zero non-finite gradients.

## 3. Complete probe set, sealed before timing or new loss statistics

Positive h grid, for all three rays: `{0.0001, 0.001, 0.01, 0.1, 1}`. The 0.3 radius suggested in review is omitted prospectively to leave honest forecast/closure headroom; it may not be added after viewing results.

Negative grid, for all three rays: h = `-0.0001, -0.001` only. Also evaluate h=1 of `d_full` restricted to each of xyz, rotation, scaling and opacity separately; every other group remains theta0. The points-only h=1 result already exists in 784 and is reported as inherited evidence, not rerun. Single-group losses cannot be summed into a causal decomposition of the joint loss.

This is 25 prescribed ray/group states. Reuse the exact saved h=1 full and b1 scalar losses and actual displacements after verifying their state-construction identities. **Do not rerender them merely to obtain missing signatures.** Their branch information remains unavailable. Thus there are 23 new full evaluations plus one fresh 61-frame baseline pass; baseline frames can supply pilot timing and baseline signatures. No new backward pass is needed.

Do not reuse 784's h=0.01/0.005 finite-difference losses as matching d_b1 probes: those used its analytic unrounded batch ray. Keep them separately labelled historical evidence. If exact h=1 reuse identities fail, stop unavailable; do not replace reuse with unpriced renders.

Order: baseline; each ray's positive smallest two and negative smallest two in ray order full, b1, grad; remaining new positives by ascending h then ray order; group probes in xyz, rotation, scaling, opacity order. Reused h=1 rows may be inserted by identity without compute. A resource stop retains this fixed prefix and reports the unsampled rows; no outcome-dependent subset, interpolation, radius replacement or completed-grid verdict is allowed.

## 4. Boundary and numerical evidence

For every new frame/probe compare against the fresh baseline, separately for:

1. exact per-quadrature hidden/multiplicity/ok/bad decisions, retaining counts and hashes per category rather than one aggregate changed flag;
2. renderer support-zero and saturation masks, plus any explicit row-deposition mask;
3. point validity and bilinear row/column cells;
4. parameter clamps/projection and float32 displacement rounding.

Boundary instrumentation must observe the unchanged renderer, not freeze, replace or differentiate its masks. A fixed-mask objective would be a different investigation and is not authorized. For h=1 reused rows, distinguish absent category records from unchanged categories. Hash changes alone show that a branch changed somewhere; they do not establish which changes caused a loss discrepancy.

Record per-frame losses as well as totals. Record how many requested parameter entries round to no change, which whole groups/rays are unchanged, and whether the actual displacement is approximately h*d. Zero/displacement-limited small probes supply no gradient validation.

Let tau = max(1e-9, 10*abs(L0_new-L0_saved)); the baseline parity bar above must pass first. A loss increase/decrease means delta L > tau / < -tau. Report g dot actual displacement and delta L minus that dot as algebraic quantities. Do not call the remainder curvature when branch signatures change or the derivative check is unavailable.

For each ray at the two symmetric radii h=0.0001 and 0.001 calculate D_h=(Lplus-Lminus)/(2h), A_h=(g dot displacement_plus-g dot displacement_minus)/(2h), and B_h=max(1e-6,0.02*abs(A_h),10*tau/h). Use actual rounded/projected displacements in A_h. Preserve the requested-ray derivative g dot d as a separate column.

A radius is derivative-eligible only when both signs have no observed branch-mask change, no clamp/projection, nonzero actual displacement, relative norm error norm(displacement-h*d)/norm(h*d)<=0.01, and abs(g dot displacement)>10*tau on both signs. Otherwise the conditional derivative comparison is unavailable. Crossing a branch does not erase the observed loss changes.

## 5. Readout and decision branches

Report the entire grid, its missing entries and every category qualification. Labels can coexist; no optimizer is selected and no trajectory/real fit is released:

- **SMALLER-RAY-DESCENT:** a ray has a prescribed positive h<1 with delta L<-tau, while its h=1 loss is >tau. This prioritizes a separately priced step-control question for that ray, without asserting convergence or blaming step size exclusively.
- **RAW-GRADIENT-DESCENT:** d_grad has delta L<-tau at either smallest radius. This supplies a local descent witness in the raw chart; if Adam rays do not descend at those same radii, their direction/preconditioning deserves priority over a universal gradient-rejection claim. Label comparisons require resolved actual displacements.
- **CONDITIONAL-DERIVATIVE-MISMATCH:** both symmetric radii of a ray are derivative-eligible and abs(D_h-A_h)>B_h at both. This is a reproducible mismatch at the tested radii under the observed branch audit, not a proof about the limit derivative or every scene. Prioritize a localized derivative/numerical audit before new optimizer work. Report convergence or failure to converge between radii; finite-radius curvature remains an alternative explanation.
- **BRANCH-LIMITED:** a ray's two smallest symmetric pairs are resolved, both sides rise above tau at both radii, and branch signatures change. Prioritize locating the relevant nonsmooth transition. This is consistent with a local kink/near-minimum and does not prove an incorrect autograd formula or establish which branch matters.
- **UNAVAILABLE/NO-LOCAL-RANKING:** baseline/source/reuse failure, non-finite values, insufficient runtime, rounded-zero or unresolved small probes, mixed evidence not meeting the above. Preserve numerical observations and name the missing test; never translate this into optimizer success or impossibility.

If d_grad also has both-side rises with changed branches, the correct next question concerns the local objective/branch behavior at this inverse-crime truth state; another epsilon/decay variant is not automatically justified. A perturbed-truth or frozen-mask audit remains a separately reviewed future test. Every report must state that this truth-local diagnosis is not real transfer, final-loss attribution, or a stationary-point/global-minimum certificate. January may still compare constrained representation versus stop.

## 6. Forecast, caps and artifacts

Cap **600 cumulative GPU-process-s / 1800 cumulative CPU-s**, including setup, failed commands, imports/exit, pilot, measurements, repairs, reporting and closure. No additional cap or refund of old costs. CPU workers one, library threads one for GPU measurements. Small source/report work need not hold a numerical CPU pool.

Time the first four baseline frames after source/input sealing; count the warm-up and all elapsed process time. Forecast all remaining baseline/probe frames, imports, instrumentation/transfers, exit and reporting with 20% timing headroom on remaining measured forward work and at least 15 s closure allowance. Use max measured post-warm-up frame time, not a favorable average. A full 24-pass equivalent at about 13 s/pass is approximately 312 s before headroom. The saved post-warm-up four-frame maximum is 0.21614 s/frame (784 outputs/forecast.json), already about 316 s for 24 passes before instrumentation/headroom/setup. The new 600-s cap and 520-s forecast gate price the complete work, rather than reusing the review’s underpriced 150-s suggestion; these are bounds, not promised runtimes. Require forecast <=520 GPU-process-s and <=1500 CPU-s. If either fails, write partial with the exact forecast, preserve the timing evidence and stop before new probe losses. Do not thin frames, remove groups, weaken instrumentation, shorten the sealed grid or raise bars to fit.

Check remaining cap before every bounded evaluation; checkpoint scalar/per-frame outputs atomically so resource preemption preserves a valid prefix. Mechanical bugs may be repaired only within these cumulative caps and unchanged method/grid/bars, preserving traceback, source identities and regression evidence. Scientific parity failures remain unavailable and cannot be repaired by changing targets or numerical method. No automatic native restart/protection is claimed.

Save input/source hashes, ray definitions, requested/realized displacement identities, baseline parity, timings/forecast, full per-frame/grid losses, per-category boundary counts, derivative eligibility, labels and cost/release receipts. Produce a phone-readable delta-loss-versus-h picture with inherited points distinguished and captions explaining the branch limitations. No reference/reconstruction image or new mesh is implied. RESULTS.md must contain Decision changed with the evidence and parked next step, or none with its reason. No fixed-check debt or real-map credit is earned.
