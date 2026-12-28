"""763: seal the twin before any surfel-fit GPU work: generator frozen (gen763.py + its synthetic outputs), inherited 760/774 arm rules,
k, seed 0 TRUE only, held-out rule, and the brief's decision bars (declared before fitting)."""
import json, hashlib, pathlib, subprocess
E = pathlib.Path(__file__).resolve().parents[1]; X = E.parent; R = X.parent
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
S760 = json.loads((E / 'configs/seal760.json').read_text())
inputs = {str(p.relative_to(E)): sha(p) for p in sorted(list((E / 'outputs').glob('start_*.npz')) + list((E / 'outputs/synth').glob('*.npz')) + list((E / 'configs').glob('fit763_*.json')) +
          [E / f'scripts/{n}' for n in ('gen763.py', 'setup763.py', 'convert760.py', 'run772.py', 'arm763.py', 'startprof763.py', 'predict763.py', 'eval771.py', 'readout763.py', 's2_identity763.py')])}
inputs.update({'protocol': sha(R / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/COMMON-PROTOCOL.md'), 'review': sha(R / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/REVIEW.md'),
               'seal760': sha(X / '760-real-nov18-unchanged-free-surfel-fit/configs/seal760.json'), 'seal774': sha(next(X.glob('774-*')) / 'configs/seal774.json'),
               'fork_core771': sha(E / 'fork/move2_fit/core771.py')})
seal = dict(brief='763', written_before_any_fit_gpu_work=True, generator_frozen=True,
    generator='gen763.py: 743 render verbatim (parity: peak counts per half identical on all dives; bitwise Dec8; Nov18 12 rows <=0.031 grey, Nov25 2 rows <=0.0028 grey, GPU rounding, saved 743 peaks kept); fit pixels = float16(255*untreated render + same-dive raw empty-water grey, same noise_images map/seed) -> core771 own-frame treatment unchanged',
    inherits='seal760/seal774 arm, k, held-out (every 8th opposite-half frame), deterministic algorithms; fit760 env unchanged',
    k=S760['k'], seeds_run=[0], seed_note='seed 1 omitted for budget (brief step 4), fixed prospectively', arms_run=['TRUE'], arms_note='no matched no-motion optimisation in the twin (brief step 4)',
    arm={k: v for k, v in S760['arm'].items() if k not in ('order', 'start')} | dict(order=['nov25_A', 'nov25_B', 'dec8_A', 'dec8_B', 'nov18_A', 'nov18_B'], start='outputs/<dive>/start763_<h>.npz (763 converted 743/745 sim map + k-strided start profile on synthetic frames)'),
    P_final_rule='P_final_s[h] = measured k-strided start profile pass_s + nnls_s on the synthetic half (as 760), written to outputs/<dive>/go763.json before arms',
    heldout=S760['heldout'] | dict(rows=['TRUE-start'], note='opposite-half synthetic frames; frozen coefficients; no nuisance refit'),
    success=dict(sim_pass='>=8/12 strict (lib744 10 mm/2 deg, active mask) pipes in BOTH halves of EVERY dive AND no strict-start pipe lost AND valid skin/readout diagnostics',
                 chair_union='>=8/12 strict pipes over the union of the six halves (reported, R7)',
                 refines_in_simulation='R7+S4: no starting strict pipe lost in ANY half AND >= half of the pooled S4 convertible pipes become strict',
                 coverage_limited='8/12 miss that still refines -> coverage-limited, not a method failure'),
    decision=dict(sim_pass_real_miss='select ONE diagnosed sim-to-real gap for a priced simulation with real transfer', sim_miss='inspect failing primitive/loss/export component before another surfel recipe'),
    disclosed=dict(starts_m=dict(nov25=.0488, dec8=.04, nov18=.04), bearings=dict(nov25=-1.8, dec8=-2.0, nov18=-0.7), note='generator and fitter share 742 starts/bearings (743 rendered at them): no range-start mismatch in the twin'),
    gpu_cap_s=3600., cpu_cap_s=7200., inputs=inputs)
(E / 'configs/seal763.json').write_text(json.dumps(seal, indent=1)); (E / 'configs/seal763.sha256').write_text(sha(E / 'configs/seal763.json') + '  seal763.json\n'); print(sha(E / 'configs/seal763.json'))
