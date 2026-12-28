"""759: seal the inherited 774 design applied unchanged to Dec8, before any GPU work. Only dive inputs differ."""
import json, hashlib, pathlib
E = pathlib.Path(__file__).resolve().parents[1]; X = E.parent; R = X.parent
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
S774 = json.loads((next(X.glob('774-*')) / 'configs/seal774.json').read_text())
seal = dict(brief='759', written_before_any_gpu_work=True, inherits='seal774 (SHA256 %s) design: k, arm rules, check adapter, held-out, success' % sha(next(X.glob('774-*')) / 'configs/seal774.json'),
    inputs=dict(fit759_sha256=sha(E / 'configs/fit759.json'), fit772_sha256_inherited_env=S774['inputs']['fit772_sha256'],
                start_A=sha(E / 'outputs/start_A.npz'), start_B=sha(E / 'outputs/start_B.npz'), protocol_sha256=sha(R / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/COMMON-PROTOCOL.md'),
                loader_sha256=sha(R / 'data/echo_peak_move2_handoff_v2/loader.py'), manifest_pin='83d4092ae206bfc591013498b5c336f5b533cad9c892ed258289e0d5499fd7ad',
                fork_base='8a22455 (exp/774-nov25-free-surfel-pairs, renderer/trainer = 772 c8fef50)', fork_branch='exp/759-real-dec8-free-surfel'),
    k=S774['k'], k_note='inherited unchanged (758 completion index: k=8, ladder d, seed 0); not re-selected on Dec8',
    seeds_run=[0], seeds_note='brief asks seeds 0/1; 758 adopted design is seed 0 only. Seed 1 (4 more 300-s arms + checks, ~1,450 GPU-s) does not fit 759 cap 2,700 GPU-s after seed 0 (~1,650 forecast); not run, no borrowing',
    P_final_rule='P_final_s[h] = measured k-strided start profile pass_s + nnls_s for Dec8 half h (the analogue of 772 P_s used by seal774), written to go759.json before arms',
    arm={kk: v for kk, v in S774['arm'].items() if kk != 'start'} | dict(start='759 start_{h}.npz geometry + k-strided start-profile amplitudes and energy (startprof759.py)'),
    check_adapter=S774['check_adapter'], check_adapter_note='unchanged 774 adapter (origin 0, no bearing, background excluded) so Dec8 rows compare with Nov25 rows; no Dec8 start/bearing added to the check',
    heldout=S774['heldout'] | dict(every=S774['k'], ladder='d (every 8th opposite-half frame)'), success=S774['success'], env_invariants=S774['env_invariants'],
    disclosed=dict(range_start_m=.04, bearing_deg=-2.0, why='742 rule start_joint_s0 / bearing_deg dec8: the Dec8 v2 seeds were mapped at these values (P1); physical-facts working Dec8 start ~30 mm not used', x1072='frozen v1 scorer range arm only'),
    gpu_cap_s=2700., cpu_cap_s=3600.)
(E / 'configs/seal759.json').write_text(json.dumps(seal, indent=1)); (E / 'configs/seal759.sha256').write_text(sha(E / 'configs/seal759.json') + '  seal759.json\n')
print(sha(E / 'configs/seal759.json'))
