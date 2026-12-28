"""775: seal arms, order, readouts, branch table, step-size rule and shrink ladder BEFORE any arm (written after the gates' build began, before any fit)."""
import json, hashlib, pathlib
E = pathlib.Path(__file__).resolve().parents[1]; X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
S763 = json.loads((X / 'configs/seal763.json').read_text())
seal = dict(brief='775', written_before_any_arm=True, k=S763['k'], seed=0,
  arm={q: S763['arm'][q] for q in ('budget_s', 'reserve_s', 'U_worst_s', 'S_worst_s', 'continue_rule', 'refit_rule', 'label_rule', 'checkpoint')} | dict(P_final_rule='P_final = pass_s + nnls_s of that arm\'s own start profile (build775.json)'),
  arms=dict(MS='matched noisy frames, 763 mapper start (six halves)', MT='matched noisy frames, truth start (nov18 B, nov25 B)',
            XT='763 743-law synthetic frames, truth start (nov18 B, nov25 B)', XS='763 TRUE arms, reused byte-for-byte, not rerun'),
  order=['nov18_B_MS', 'nov18_B_MT', 'nov18_B_XT', 'nov25_B_MS', 'nov25_B_MT', 'nov25_B_XT', 'dec8_A_MS', 'dec8_B_MS', 'nov18_A_MS', 'nov25_A_MS'],
  pre_labelled_sub_epoch=['nov25_A_MS (763 XS was 0.97 pass)'],
  shrink_ladder=['drop nov25_B_XT', 'then drop nov25_A_MS', 'never drop dec8/nov18 MS or nov18_B MT/XT'],
  matched_frames=dict(definition='M = blur3(a_n*narrow + a_f*faint + sum a_k*point_k) of the 763 truth map (763 convert of the 12 true axes) with the 763-profiled coefficients re-profiled on 763 frames (loss verified to 1e-6) + treat(same-dive raw empty-water grey Nr, lib742 noise_images column map, seed 742), treat = core771 own treatment; supplied via optional config key treated_target',
                      G1='noiseless truth TRAIN loss <= 1e-4 x 763 truth loss', G2='noisy: truth start loss < mapper start loss',
                      G1_fallback='if G1 fails only through the 1e-3 point-amplitude penalty, endpoint-point amplitudes are zeroed in construction (observed on nov18 A and B before sealing; original losses kept in build775.json)'),
  readouts='763 eval771.evaluate unchanged (strict lib744 10mm/2deg + 30-mm sets, starting strict lost, S4 convertible made strict, displacement, overlap components, skin distance, area<=30mm, clamps, final TRAIN loss vs truth loss on the same frames); truth starts: strict kept of 12, per-pipe sideways/height offsets',
  decision=dict(
    L='every MS half loses no starting strict pipe AND pooled S4 convertible made strict >= half of pooled convertible (763 R7) AND both MT arms keep 12/12 strict -> law/representation mismatch; next: one sealed law/representation change (2 Jan report, 776 census)',
    H='every MS half loses no starting strict pipe but pooled refinement fraction < 1/2, AND both MT arms keep 12/12 -> exact law holds geometry, 300-s optimizer does not refine; law change first, optimizer budget second limit',
    F='any MS half loses a starting strict pipe OR either MT arm loses a strict pipe -> free surfels fail under their own law; no further free-surfel real fit; choose constrained representation vs optimizer change by step rule',
    precedence='F is checked first; dropped arms (shrink ladder) are reported as missing, and a branch requiring them is reported as conditional on the arms run',
    XT='informative only'),
  step_rule=dict(readout='per update: surfel xyz-gradient-norm deciles, median displacement per decile, fraction of lowest-decile surfels moving >= 1 mm',
    operationalisation='over all updates of both MT arms pooled: "most drift from lowest-decile surfels moving full steps" := median over updates of frac_low_decile_ge1mm > 0.5 AND median over updates of (lowest-decile median step / top-decile median step) >= 0.5 (steps nearly gradient-independent). True -> optimizer change named; else constrained representation named. Used only under branch F.'),
  gpu_cap_s=4500., cpu_cap_s=7200.,
  inputs={'seal763': sha(X / 'configs/seal763.json'), 'core771_775': sha(E / 'fork/move2_fit/core771.py'), 'core771_763': sha(X / 'fork/move2_fit/core771.py'),
          'protocol': sha(E.parents[1] / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/COMMON-PROTOCOL.md')}
         | {f'scripts/{n}': sha(E / f'scripts/{n}') for n in ('arm775.py', 'build775.py', 'noise775.py', 'mkcfg775.py', 'run772.py', 'eval771.py', 'convert760.py', 'regress775.py', 'chain775.sh')}
         | {str(p.relative_to(E)): sha(p) for p in sorted((E / 'configs').glob('fit775_*.json'))})
(E / 'configs/seal775.json').write_text(json.dumps(seal, indent=1)); (E / 'configs/seal775.sha256').write_text(sha(E / 'configs/seal775.json') + '  seal775.json\n'); print(sha(E / 'configs/seal775.json'))
