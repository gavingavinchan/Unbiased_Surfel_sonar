Headline: holds with corrections
Changes next step: yes — both briefs should run, but only with the corrections below. As drafted, 786's "complete allowed convolution support" rule and its zero-gain/bound-hit rules would probably make every real control unavailable before any fit. That is the same by-construction defect this batch exists to remove from 785. 787's smallest symmetric radius is probably below float32 resolution, and its sign-only labels would let an expected BRANCH-LIMITED result push step control down the ranking. Yet the saved numbers put the O1 damage in the full-size first steps, not in the ~1e-5 rises at small radii: one step costs +0.0040, and both 780 Nov18 B arms are +0.0072/+0.0082 after their first pass and lower after every later pass.

Brief: 786-fitted-null-recovery-and-controlled-law-census.md | holds with corrections
Brief: 787-fixed-state-gradient-and-branch-probes.md | holds with corrections

## 1. Why the headline

Both briefs are the one-time fixes named by the 785 and 784 reviews, and both are priced honestly. Both pass the four-question gate. Both keep real fitting, optimizer trajectories and the corner work closed.

**786 holds on its diagnosis.**
- **The null plant equals the target.** At `science785.py:77`, the null plant is exactly y.
- **786's starting fit is already known.** 786's θ0 is the same deterministic procedure as 785's null fit, so r0/s0 are known from `decision.json`: real s0 3.48–5.05 px, twin 2.60–2.91 px.
- **The new plants remove both 785 failure modes.** Planting (0.5·r0, s0) and (r0, √(s0²+9)) through the full operator, with the shift held at q0, removes the stacked spread. It also removes the leg dimming that was planted at s=0 when the model's best spread is about 4 px.
- **The exclusion-unit change is right.** `science785.py:87–97` vetoes a whole pipe for one clipped row. That is why twin Dec8 B and Nov25 A mark 12/12 pipes clipped despite 227–1,350 usable rows each.
- **The CPU provision is plausible.** 785's twin Nov25 A took 137 CPU-s for its gate, plants, widths and five folds.

**787 holds on reuse and pricing.**
- **Saved gradients replace a backward pass.**
- **The forecast is honest.** The saved maximum is 0.216 s/frame (784 `forecast.json`), so 24 passes take about 316 s, within the 520 s gate.
- **Reuse is handled correctly.** The h=1 rows are reused; the analytic-b1 finite differences stay separate.
- **The group probes answer the right question.** They show which group's full-rate step causes the damage.

## 2. Mandatory corrections — 786 (apply and check before any target statistic)

**786-1. Control footprint support: prevents a by-construction UNAVAILABLE.**
- **Replace the rule.** Replace "complete allowed convolution support" with this sealed, target-free support:
  - the saved ±6°/±30 mm padded skin windows and point/attachment bands;
  - dilated by the ±3°/±30 mm registration bound;
  - plus 2 beams/2 rows for the bilinear shift and the 3×3 blur.
- **BLOB675 needs nothing extra.** The ±6° padding already covers BLOB675's ±12-beam column truncation (≈5.6°).
- **Do not dilate by the Gaussian truncation at the spread bound.**
  - At the 6° bound (≈12.8 beams at 0.47°/beam), `fit785.py:14` truncates at ceil(3σ)=39 beams ≈18°.
  - With registration that is ≈22° per side.
  - 785's screen used only 6° and already had to clear the whole padded cube inside ±60° (`geometry785.py:28–31`).
  - At 22° per side, almost no 30–50° shift can clear both the cube and the fan edge.
- **Tail overlap is safe to allow.** Overlap of a shifted template's tails with real echoes mainly raises the control's gain. That makes the paired bound stricter, not looser.
- **Report overlap, descriptive only.** For each control row, give the fraction of the shifted template's operator mass that lands inside true footprints, at the all-TRAIN ŝ and at BLOB675.
- **Seal the rule before targets.**

**786-2. Control availability rules: prevents a second by-construction UNAVAILABLE.**
- **The current rules defeat a clean control.**
  - The fitting contract makes "shift-bound hits, zero common gain … UNAVAILABLE".
  - 783 gives controls "identical fitting rules".
  - 785's never-exercised control path ends the whole half on one bound hit (`science785.py:136–137`).
  - A clean off-template control should have no signal: its gain can be exactly 0, and then shift, r and σ are unconstrained.
- **New rules, for controls only:**
  - Zero common gain is a valid outcome with held-out gain exactly 0, because the nested and joint predictions coincide.
  - Bound hits on r or σ are recorded, not UNAVAILABLE.
  - Each control's registration is held at the same fold's true-location baseline shift. Registration is a property of the frame and should not be fitted on empty water.
  - Only non-finite values, a failed profile audit (including 786-3) or missing paired blocks make a control unavailable.
- **True-location gates are unchanged.**

**786-3. One identifiability cutoff and an extrapolation screen.**
- **(a) Use one cutoff.** Three conventions are currently in play:
  - The solver keeps penalized-Gram eigenvalues above eps·21·32·max(1,λmax) ≈1.5e-13·λmax (`fit785.py:35`), i.e. singular values above ≈3.9e-7 relative.
  - The VIF gate applies pinv(rcond 1e-10) to Gram matrices (`science785.py:43–45`), ≈1e-5 on singular values.
  - The protocol's "relative SVD cutoff 1e-10" on the design is ≈1e-20 on eigenvalues.

  Gate on the solver's own threshold and report the other two descriptively.
- **(b) Add a target-free extrapolation screen, sealed before targets.**
  - For every held-out frame and profile, compute the maximum pixel leverage xᵀG⁺x against the training penalized Gram, using the solver's truncation.
  - Also compute the frame's prediction norm relative to the largest training-frame prediction norm.
  - Leverage above 1, or a norm ratio above 10, makes that comparison UNAVAILABLE (extrapolation).
  - Keep the row; never cap or delete it.
- **Why the screen is needed.** 785's twin Nov25 A fold-2 no-LEG frame (block 32) has a finite SSE of 1.42e24 and produces a 1.3e22 "gain". Overflow, non-finite and null-space tests can all pass it.
- **Regression fixture.** Rebuild that profile from the inputs saved in `decision.json` and show the screen flags it. If it does not, report that and treat every held-out comparison as unverified.

**786-4. Check whether the two-round fit has converged before blaming measurability.**
- **NULL proves nothing about false positives.** y* = y, so NULL returns (r0, s0) by determinism. Label it a reconstruction check; held-out gains and controls are what guard against false positives.
- **Two rounds may stop short.** LEG/AZIMUTH recovery depends on two coordinate rounds starting at r=1 reaching the planted optimum. The 783 review (correction 1) says r and σ are confounded, which is exactly when coordinate descent converges slowly.
- **Add a diagnostic only.** For the all-TRAIN data fit and each plant:
  - Evaluate a 3×3 objective grid around (r̂, ŝ), with δr = 5% of r̂ and δs = 0.3 beam.
  - Compute the quadratic-model step to the 2-D minimum.
  - Flag non-convergence when that step exceeds 2% in r or 0.2 beam in σ.
- **Keep the gate as sealed.** The sealed two-round fit stays the gate.
- **Name the blocker.** Classify each recovery failure as "two-round non-convergence" or "converged failure", and name that in the closing blocker.

**786-5. State the real feasibility, keep a descriptive minimum, report what matters.**
- **Feasibility.** Put these facts in Decision and Unavailable:
  - Twin Nov18 already fails grouped VIF (14.35/15.27), so a verdict needs all eight Dec8+Nov25 halves to pass in both worlds.
  - Real Dec8 A's blocks per fold are [2,1,1,1,1], so its paired control can lose at most one fold-0 block.
- **Descriptive minimum.** If an early stop rules out qualification, still run the following for every half that passes VIF:
  - the all-TRAIN joint fit;
  - the three fitted-joint plants;
  - in-sample baseline, AZIMUTH-only and BLOB675 objectives.

  Run no folds and no controls, label the result non-qualifying, and keep it within the same ≤4,500 CPU-s forecast. These are the numbers the 785 review called most informative. They are also what 3 January needs to decide whether a column-kernel intervention is worth pricing.
- **Report for all 12 halves** (VIF-failed halves as descriptive rows):
  - r0, and s0 in beams and in degrees;
  - w_leg and 1.118·w_leg;
  - NULL reconstruction maxabs;
  - each plant's recovered values;
  - the fraction of the planted change recovered: (ŝ²−s0²)/9 for AZIMUTH, r̂/r0 for LEG.
- **Disclose the AZIMUTH plant's power.** On real halves the plant changes total width by only ≈0.8–1.1 beams, against a 10% tolerance of ≈0.46–0.59 beam. A pass shows the effect is detectable; it does not calibrate its size.
- **Disclose BLOB675's range blur.** BLOB675 also blurs range (σ_row 2 px), so BLOB675-vs-AZIMUTH differences are not purely about azimuth width.

## 3. Mandatory corrections — 787 (apply and check before any new loss)

**787-1. Seal the symmetric radii from a target-free rounding and clamp audit.**
- **h=1e-4 is probably below float32 resolution.**
  - Surfel parameters are float32 (`core771.py:129–132`).
  - With Adam eps 1e-15 (`:220`), the first step moves every nonzero-gradient coordinate by about its learning rate (`:42`): xyz 5 mm, quaternion 0.02, log-scale 0.05, logit 0.02.
  - At h=1e-4 that is 0.5 µm in xyz (≈8–17 ulps at 0.3–0.6 m) and 5e-6 in log-scale (≈10 ulps).
  - That gives a few percent of norm error, above the protocol's own 1% bar. The derivative labels would then be unreachable for d_full and d_b1.
- **Audit on CPU before timing or any new loss.**
  - For h ∈ {1e-4, 1e-3, 1e-2}, per ray and per group, compute the actual float32 displacement. Use the cast order at `audit784.py:142`, then the clamps and projection.
  - Count clamp and projection hits.
- **Seal the pair.**
  - Each ray's symmetric pair is the two smallest radii that pass the 1% bar with no clamp hits. The count stays two negative probes per ray.
  - If fewer than two pass, keep the original pair and label the ray precision- or clamp-limited before evaluating any loss.
- **Keep the positive grid unchanged.**

**787-2. Read magnitudes, not just signs.**
- **O1 is a magnitude bar (+1e-4).** Labels set by τ=1e-9 and sign alone cannot rank step control.
- **The saved data look jump-like.**
  - The analytic first-batch ray rises +5.3e-6/+1.8e-5 at h=±0.005 and +9.6e-6/+2.4e-5 at ±0.01 (`finite_difference.json`), against +4.0e-3 at h=1 (`realized.json`).
  - When h doubles, the symmetric part grows ×1.45 and the antisymmetric part ×1.15. A smooth function gives ×4/×2 and a kink ×2/×2.
- **The O1 excess builds in the first pass.** The 780 Nov18 B arms are +0.0072/+0.0082 after pass 1, then fall every pass (780 RESULTS:51,57).
- **Add these readouts, with no new evaluations:**
  - every ΔL also expressed relative to 1e-4;
  - per ray and sign, the log–log slope of |ΔL| across resolved radii, labelled jump-like (<0.5), kink-like (0.5–1.5) or smooth (>1.5);
  - per ray, the largest grid radius with ΔL ≤ 1e-4.
- **Fix the decision table.** BRANCH-LIMITED with small-radius rises far below 1e-4 does not demote step control or warm-up; it only bounds the per-step cost at truth.

**787-3. Compare rays at matched predicted decrease, not matched h.**
- **The two rays are not on the same scale.**
  - α = ‖d_full‖/‖g‖ transfers a norm that, if every coordinate moves, is ≈70% log-scale, 23% quaternion, 6% logit and 1% xyz.
  - It transfers that norm onto g, whose group norms (784 RESULTS table, indirect) are 3.05e-3 xyz, 1.06e-3 rotation, 4e-6 scaling and 5e-5 opacity.
  - So at equal h, d_grad moves geometry far more, and its predicted decrease is larger by R = ‖d_full‖‖g‖/|g·d_full|.
- **Report R and each ray's per-group norm shares before any probe.**
- **Fix the RAW-GRADIENT-DESCENT comparison.** Pair each d_grad radius with the Adam radius whose |g·Δ_actual| is nearest in log, and state the remaining mismatch factor.
- **Plot ΔL against |g·Δ_actual| as well as against h.**
- **α stays as sealed.**

**787-4. Name the decisive follow-up now.**
- **The gradient ignores visibility changes by design.** `ray_depth_layers.py:319` sets `visibility_boundary_gradient=False`. The autograd gradient is therefore the gradient with visibility held fixed.
- **One label is probably unreachable.**
  - CONDITIONAL-DERIVATIVE-MISMATCH can only fire at a radius with no branch change.
  - 784 saw branch changes on 61/61 frames at h=0.005.
  - Unavailable must say this label is expected to end BRANCH-LIMITED or UNAVAILABLE.
- **Name and price the next test, but do not run it here.**
  - Under those outcomes, RESULTS must name a frozen-visibility replay: θ0's per-frame decisions replayed through an experiment-local hook, with bitwise baseline parity, at the sealed radii.
  - Price it from this run's measured per-frame times.

## 4. Competing approaches

- **786 — direct leg widths without the fitted operator.** This is the 785 review's next brief 2, on the Claude backend. It measures column widths of isolated real leg spots, row by row, with no fitted operator. If 786 ends on recovery or non-convergence, it becomes the decisive check of whether real spread exceeds the twin's.
- **786 — a column-only blob arm** (σ_col 3 px, no row blur). It costs one extra profile per fold and separates BLOB675's range blur from azimuth width. Optional, within the forecast.
- **787 — the frozen-visibility replay.** It is the only direct test of whether the gradient is correct when visibility is held fixed.
- **787 — the 784 review's perturbed-truth start** (5 mm/2°). This remains the alternative if January needs to know whether −g points back toward truth.
- **787 — a first-step warm-up or step-cap twin arm.** 787-2's readouts would supply its price. It is not authorized here.

## 5. Other checks

- **Frozen list.**
  - 786 changes the recovery mechanism, exclusion unit and control screen, and runs once as the diagnosed fix. If it fails after that, the line closes on evidence.
  - 787 is fixed-state only.
  - Neither opens 781, starts a trajectory, refits real data or continues the corner work.
- **Real-check debt.** Neither brief changes an inference method, so neither creates new debt or pays any. The 777/780 checks are still due 2 January.
- **Owner trial.** Neither brief makes a real map, so the count becomes 5/29. The plan says so. No reviewed real-map brief exists while the 780 O1 gate and the Move 3 stop stand.
- **Young share.** Neither brief is young. The projected 30 December breach worsens from 11/56 to 11/58. The 29 December checkpoint must decide, not just record the deficit.
- **Physical and owner rules.**
  - Adopted values are unchanged.
  - Inherited starts and bearings are labelled experimental; Nov18's 40 mm is below the 57–66 mm working estimate.
  - The registration shifts are fit nuisances, which the camera-first rule allows.
  - Both briefs are software-only and use the existing recordings only.
- **Resources.** 4 CPU workers plus one GPU process stays within the 10-core budget.

## 6. What I inspected, and what I could not verify

- **Read:**
  - both briefs and both protocols;
  - the plan, RECONCILIATION and VALIDATION;
  - 783/784/785 RESULTS and REVIEW, and the 783 amended protocol;
  - 785 `science785.py`, `fit785.py`, `geometry785.py` and `decision.json`;
  - 784 `audit784.py`, fork `core771.py`, `forecast.json`, `finite_difference.json` and `realized.json`;
  - a grep of the fork's `ray_depth_layers.py`;
  - the 780 RESULTS loss paths;
  - the 24 December trial entry in decisions.md.
- **Not verified:**
  - I did not recompute the protocol SHA256 values; I relied on VALIDATION.md.
  - I opened no binary arrays. The ulp counts and norm shares are estimates from learning rates and dtypes, and the worker must compute them.
  - I did not compute the control geometry. The attrition under full support is inferred from the protocol's own parameters and `geometry785.py`'s logic.
  - I did not re-derive the capacity base. Only the 784 cost (164.73/176.66) and the 785 cost (65.85/861.77) were checked against their RESULTS.
  - No experiment was run.
