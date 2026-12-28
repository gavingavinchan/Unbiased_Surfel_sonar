import json, hashlib
from pathlib import Path
E = Path(__file__).resolve().parents[1]; X775 = E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'; X763 = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
S775 = json.loads((X775 / 'configs/seal775.json').read_text())
eps = {d: json.loads((E / f'outputs/calib777_{d}.json').read_text())['values'] for d in ('nov18', 'nov25', 'dec8')}
assert sum(len(g) for v in eps.values() for g in v.values()) == 36
S = dict(brief='777', written_before_any_arm=True, k=8, seed=0, arm=S775['arm'] | dict(P_final_rule='P_final = pass_s + nnls_s of the arm start profile (775 build775.json for MS/MT/XT; 763 go763.json P_final_s for XS)'),
  eps_rule='per half and frame set (M = 775 matched noisy frames + 775 MS mapper start; X = 763 743-law frames + 763 mapper start): gradients of the first four seed-0 minibatches '
           '(core771 Trainer.batch u=0..3, loss scaling N_half/4, no step), each minibatch separately; eps_g = numpy linear 90th percentile of |grad| over all coordinates of g pooled over the 4 '
           'minibatches, g in {xyz, rotation, scaling}; opacity/points keep 1e-15; MS/MT use M values, XS/XT use X values',
  eps=eps, eps_values_count=36,
  arms=dict(MT='M frames, truth start (775 mt_start)', XS='X frames, mapper start (763 start763)', MS='M frames, mapper start (775 ms_start)', XT='X frames, truth start (775 xt_start)'),
  order=['nov18_B_MT', 'nov25_B_MT', 'nov18_B_XS', 'nov25_B_XS', 'dec8_A_XS', 'dec8_B_XS', 'nov18_A_XS', 'nov25_A_XS', 'nov18_B_MS', 'nov25_B_MS', 'dec8_A_MS', 'dec8_B_MS', 'nov18_B_XT', 'nov25_B_XT'],
  pre_labelled_sub_epoch=['nov25_A_XS (775/763: 0.97-0.99 pass)'],
  manipulation_check='pooled over both MT arms (step_summary of 775 post775, rank deciles): median over updates of lowest/top rank-decile median step <= 0.2 AND median of the two arms update-1 median step <= 2 mm; '
                     'each arm also asserts the applied group eps equal the sealed values. Failure: mechanical diagnosis/repair inside the cap; if no bug -> UNREALIZED, stop.',
  gate_O1='both MT arms strict_final == 12 AND loss_final <= loss_start (truth-start loss on the same frames) + 1e-4',
  branches=dict(order=['OPT-FAIL', 'LAW', 'HOLD', 'GO-REAL'],
    OPT_FAIL='O1 fails, or any MS half loses a starting strict pipe. If O1 fails, XS/MS/XT arms are skipped (budget unspent).',
    LAW='O1 holds, MS loses nothing, any XS half loses a starting strict pipe',
    HOLD='nothing lost in MS or XS, but XS pooled convertible made strict < half of pooled convertible (R7) OR XS strict union over six halves < 8/12',
    GO_REAL='O1 holds, nothing lost in MS or XS, XS meets R7 and XS union >= 8/12'),
  shrink_ladder=dict(measured_after='both MT arms', rule='c = max MT process wall s; while spent + c*remaining_arms > 4450: drop next of [nov25_B_XT, nov18_B_XT, nov25_B_MS, nov18_B_MS]; never drop MT or XS'),
  readouts='775 post775 readout (eval771.evaluate unchanged): strict lib744 10mm/2deg + 30-mm sets, starting strict lost, convertible made strict, union, displacement, overlap components, skin distance, clamp counts, final vs truth loss, step readout; each cell beside the 775/763 old-optimizer cell (reused, not rerun)',
  gpu_cap_s=4500., cpu_cap_s=7200.,
  inputs={'seal775': h(X775 / 'configs/seal775.json'), 'seal763': h(X763 / 'configs/seal763.json'), 'core771_777': h(E / 'fork/move2_fit/core771.py'), 'fork_commit_code': '288fd7d',
          **{f'scripts/{p.name}': h(p) for p in sorted((E / 'scripts').glob('*.py'))}, **{f'configs/{p.name}': h(p) for p in sorted((E / 'configs').glob('fit777_*.json'))},
          **{f'calib777_{d}': h(E / f'outputs/calib777_{d}.json') for d in ('nov18', 'nov25', 'dec8')}})
(E / 'configs/seal777.json').write_text(json.dumps(S, indent=1)); print(h(E / 'configs/seal777.json'))
