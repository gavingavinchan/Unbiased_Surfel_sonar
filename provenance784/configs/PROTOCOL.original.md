# 784 — Fixed-truth gradient audit: minibatch disagreement and the point direction
Backend: codex
Campaign: Surfel building blocks — optimizer diagnosis for the 3 January decision, proposed
Resources: gpu
Requires: 780-calm-size-steps-on-the-twin-truth-starts-last-optimizer-fix

## Goal
Measure whether stochastic gradients or the unchanged point group are plausible next mechanisms, using one fixed Nov18 B matched-law truth state. No optimizer trajectory, new epsilon rule, fitting horizon or real gate is introduced.

## Why
780's four arms keep12/12 strict but fail O1; the influential scale steps also miss the calm-step bar. Its Claude review proposes full-batch/decay and point variants. Those are scientific interventions, not mechanical repairs. Before the 3 January choice, an exact gradient decomposition can rank them without spending another optimization trial. Unlike775/777/780, this brief never calls optimizer.step or refits geometry/amplitudes.

## Scoreboard
The next simulation ladder decision can change from an assumed universal optimizer failure to a specified, priced hypothesis or a representation comparison. Real remains0/12. The matched-law target is an inverse crime; this is local numerical evidence, not transfer.

## Decision
Report NOISE-RISK and POINT-RISK independently, BOTH, NONE or UNAVAILABLE. NOISE-RISK prioritizes a future stochastic-floor test; POINT-RISK prioritizes a point-group intervention; both prioritize separating those mechanisms. NONE leaves the constrained-representation versus stop choice unresolved; it does not establish convergence or optimizer impossibility. Every result goes to the 3 January fallback; no result selects an optimizer, opens781, relaxes O1 or authorizes another fit now.

## Alternatives
Full-batch/decay arms (stronger causal test but another optimizer variant); new point epsilon/freeze (same objection); fixed-state gradient audit (chosen, cheap reusable evidence). A frozen size/opacity arm does not address the review's remaining candidates.

## Unavailable
Zero information, nonfinite derivatives, failed state/gradient reproduction, nonsmooth derivative probes, or insufficient budget remain explicit UNAVAILABLE per statistic. Do not apply777's nonfinite-gradient zeroing and call it derivative validation. No adaptive finite-difference radius, alternate half or lower bar after seeing results.

## Inputs
780 final evidence commit a36c7e020096df8474704aed19ccd76cfe83f522, scientific source0f17e2b5b1ff0e4295e4441cd826853a09584c72, branch exp/780-calm-size-steps; configs/seal777.json and fit780_nov18_MT_S.json; 775 outputs/nov18/mt_start_B.npz and matched target; 780 common777.py/arm780.py and decision780/diagnostics780. Verify all hashes, exact initial coefficients,61 k=8 TRAIN timestamps, seed0 batches and energy normalization. Use rule S only as the unchanged evaluation state. No new calibration. Inherited Nov18 start40 mm/bearing−0.7°, expanded model aperture and730 weight are experimental settings; adopted physical dimensions/mount remain unchanged. Read source/pose/shared-frame READMEs.

Method/source: Yang et al., https://arxiv.org/abs/2503.06587; https://github.com/gavingavinchan/Unbiased_Surfel_sonar. Add diagnostic code only in a new experiment-local clone/branch exp/784-fixed-gradient-audit; pin and seal before outputs, never alter a submodule or historical780.

## Steps
1. Verify780 complete, failed O1, no selected rule and the review's manipulation qualification. Seal the following calculations before new statistics. Reuse the saved start profile and coefficients; no refit, new batch order, target or frame subset. Restore/hash initial parameters before every frame and probe; clear gradients; no optimizer state accumulates. Time the first four frames and forecast full gradients, eight full-frame loss probes and closure within250 GPU-s, leaving50 s reserve. Otherwise report partial/PAUSED, without shrinking the61-frame scientific set.
2. Collect signed per-frame gradients for xyz, rotation, scaling, opacity and points, using the original frozen-coefficient objective and normalization. Accumulate float64. Let g_i be each frame's contribution to the full objective, g=Σ_i g_i; for original first-epoch disjoint seed0 batches use g_b=(N/n_b)Σ_i∈b g_i and w_b=n_b/N, including the one-frame final batch. Check Σ_b w_b*g_b equals g (maxabs≤1e-6, rel-L2≤1e-5; zero uses absolute bar). Do not confuse these fixed-state counterfactual batches with the saved moving-state trajectory.
3. Per group, report noise fraction f=Σ_b w_b||g_b−g||²/Σ_b w_b||g_b||², mean/RMS norms and zero shares. At this state compute fresh first-Adam directions analytically, d_b=−lr*g_b/(|g_b|+eps), with 780's actual group lr/eps; never call optimizer.step. Separately reconstruct the original first batch's float32 accumulation and parameter rounding. Compare its absolute scaling/opacity coordinate deltas to `outputs/S/nov18/arms/update1_B_MT.npz`, maxabs ≤1e-6; also reproduce recorded step quantiles. Float64 summation for the audit must not silently replace this historical check. Report batch weight with g_group·d_b,group≥0 for finite nonzero directions; precision-limited signs are unavailable, not non-descent wins.
4. Validate directional derivatives on the complete61-frame frozen-coefficient loss in the first-batch joint direction and its point-only component, central differences at h=0.01 and0.005 (eight full-frame forward probes total). Require both radii to agree with analytic derivatives within absolute1e-6 plus2% of derivative magnitude. Report clamp/visibility boundary changes; a boundary crossing invalidates that derivative verdict, not permission to retune h. Restore initial hashes after every probe; parameters/coefficients must match exactly. All probe states are disposable derivative tests, never maps or fit outputs.
5. Seal NOISE-RISK as positive finite batch-gradient energy and f ≥0.9 in both xyz and rotation, after gradient/state reproduction passes; report other groups independently. Directional signs/finite differences are separate diagnostics, not a noise-risk conjunction: symmetric noise can have half its signs in each direction, and zero mean makes signs undefined. For the original first-batch direction, sum positive group contributions max(g_group·d_group,0). POINT-RISK requires a positive finite denominator, valid point-only and joint derivative checks, and points supplying ≥50% of that positive sum. Invalid derivative evidence makes POINT-RISK unavailable without erasing a valid variance statistic. These labels rank local risks only, never the cause of final excess.
6. Save signed gradients, batch weights/directions, finite differences, hashes and source/cost receipts. RESULTS must contain “Decision changed:” or none plus the ranked January alternative. Make a phone-readable group noise/directional-contribution chart and captions, run.json, telegram_summary.txt. No new-map credit or payment of old fixed-check debt.

## Success
A validated local risk verdict with reusable signed gradients, or a precise unavailable blocker. No O1 or geometry pass is claimed, and no historical result is rewritten.

## Budget
≤300 GPU-process-s/3600 CPU-s from the week's remainder, including setup, probes, repairs and closure. One GPU process and one CPU/library thread; no independent loop needs a CPU pool. Mechanical repairs remain allowed within the same cumulative cap, with regression evidence and original errors retained. No continuation beyond this diagnostic is funded.

## Pitfalls
Gradient cancellation near a truth start does not prove a stochastic floor; local point derivatives do not prove the source of later loss. Fixed coefficients omit later S1 NNLS effects. Do not sum norms across parameter groups with different units; scalar directional loss contributions are comparable. Keep the free recipe parked and the optimizer-label disagreement explicit.
