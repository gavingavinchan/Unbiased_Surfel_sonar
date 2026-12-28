"""774 step 2: select k by the brief's rule from 772's saved measurements and write configs/seal774.json (rules only; the
check term is filled from step 3's measured frames by go774.py). Read-only on 772."""
import json, hashlib, pathlib
E = pathlib.Path(__file__).resolve().parents[1]; Q = next(E.parent.glob('772-*'))
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
F = json.loads((Q / 'outputs/forecast772.json').read_text()); PA = {h: json.loads((Q / f'outputs/pass772_{h}.json').read_text()) for h in 'AB'}
cap = 2300.001588
sel = {}
for k in (2, 4, 8):
    s = F['strides'][str(k)]; med = {h: s['arms'][f'{h}_median']['passes'] for h in 'AB'}
    slower = min(med, key=med.get)
    sel[k] = dict(gate_total_s=s['gate_total_s'], gate_passes=s['gate_total_s'] <= 270, median_arm_passes=med, slower_half=slower,
                  slower_median_completes_one_pass=med[slower] >= 1.0, eligible=s['gate_total_s'] <= 270 and med[slower] >= 1.0)
k = next(k for k in (2, 4, 8) if sel[k]['eligible'])
s = F['strides'][str(k)]
seal = dict(
    brief='774', written_before_any_gpu_work=True,
    inputs=dict(seal772_sha256=sha(Q / 'configs/seal772.json'), fit772_sha256=sha(E / 'configs/fit772.json'), forecast772_sha256=sha(Q / 'outputs/forecast772.json'),
                fork_base='c8fef501066d005673de6691926de85aaf4282cc', fork_branch='exp/774-nov25-free-surfel-pairs',
                coef_files={f'{h}_k{kk}': sha(Q / f'outputs/pass772_{h}_coef_k{kk}.npz') for h in 'AB' for kk in (2, 4, 8)}),
    stride_rule='smallest k in {2,4,8} passing 772 270-s gate AND slower half median arm >= 1 full strided pass (772 forecast arms)', stride_table=sel, k=k,
    N_k={h: s['arms'][f'{h}_median']['N_k'] for h in 'AB'}, P_final_s=s['P_s'], frame_mean_s_772=s['frame_mean_s'],
    arm=dict(budget_s=300., reserve_s=30., U_worst_s=F['U_s'], S_worst_s=F['S_s'], seed=0, order=['A_TRUE', 'A_NOMOTION', 'B_TRUE', 'B_NOMOTION'],
             start='765 start_{h}.npz geometry + 772 pass772_{h}_coef_k{k}.npz amplitudes and energy (no new start profile)',
             train_set='strided TRAIN positions range(0,N_half,k) (update772 convention); N_half = strided count',
             continue_rule='next update only if active + U_worst + S_worst + P_final + reserve <= 300',
             refit_rule='S1: amplitudes refitted (full strided NNLS profile) when a complete strided pass finishes; if after that refit no further update fits, that refit is the final profile; otherwise final profile at the end',
             label_rule='complete-pass arm if updates*4 >= N_k else sub-epoch development attempt', checkpoint='atomic after every update (core771 Trainer.save), lost interval since last checkpoint charged 30 s'),
    forecast=dict(cap_gpu_s=cap, line85_gpu_s=.85 * cap, start_profiles=0.0, arms='4*300',
                  heldout='3 maps (start,TRUE,NOMOTION) x sum_h ceil(N_full_h/every) x 772 frame_mean_s at k',
                  check_term='step3 actual GPU-s (ledger wall, all step-3 processes) + 4 maps x 125 renders x step-3 per-frame max excluding each process first frame',
                  startup='772 startup_s once per forecast GPU process', processes=dict(arms=4, heldout_per_ladder='ceil((heldout)/480)', final_checks=1),
                  ladder=dict(a=1, b=2, c=4, d=8), ladder_rule='first of a-d whose total fits 85% of cap, else NO-GO', startup_s=F['startup_s']),
    check_adapter=dict(frames='eval771.check_frames(): v1 42 ids x arms nominal (RangeMax 3.0) and x1.072 (3.216, the frozen scorer own arm, never a fit) + corrected41 41 ids nominal = 125 renders per map',
                       poses='poses_shared (world-from-sonar FLU, shared cube frame), no Nov25 bearing (-1.8 deg is Nov25-specific), range origin 0, span RangeMax, pixel centre .5',
                       prediction='blur3(a_n*narrow + a_f*faint + sum_k a_k*point_k) with TRAIN-frozen k-specific amplitudes; Nov25 range-spline background EXCLUDED (dive nuisance); no Dec8 refit',
                       points='8x8 quadrature of ACTIVE map (eval771.quadrature(subset(g,mask)))', scorer='eval771.fixed_checks -> bin/real_check.sh unchanged; corrected41 via eval771.corrected41',
                       note='these start-row scores cannot influence k or the ladder (k sealed here; ladder uses only timings)'),
    heldout=dict(metric='cut = 1 - sum((Y-F)^2)/sum(Y^2), opposite half, frozen coefficients, every-th frame of full opposite half per ladder', resamples=4000, block_s=5., seed=758,
                 rows=['TRUE-NOMOTION', 'TRUE-start', 'NOMOTION-start']),
    success=dict(development='>=3 strict pipes BOTH halves, no starting strict pipe lost, strict gain over unmasked converted start AND identical-mask profiled start, held-out cut TRUE>NOMOTION both directions'),
    env_invariants=dict(SONAR_VISIBILITY_DIAGNOSTICS='off', deterministic_algorithms=True, window='SONAR_ELEVATION_APERTURE_UP_DEG=-25.5,10.5'),
    disclosed=dict(range_start_m=.0488, bearing_deg=-1.8, x1072='frozen v1 scorer range arm only'))
(E / 'configs/seal774.json').write_text(json.dumps(seal, indent=1))
(E / 'configs/seal774.sha256').write_text(sha(E / 'configs/seal774.json') + '  seal774.json\n')
print('k =', k, json.dumps(sel, indent=0)); print(sha(E / 'configs/seal774.json'))
