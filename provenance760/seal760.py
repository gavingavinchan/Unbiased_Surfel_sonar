"""760: seal the inherited 774 design applied unchanged to Nov18, before any GPU work. Only dive inputs differ."""
import json, hashlib, pathlib
E = pathlib.Path(__file__).resolve().parents[1]; X = E.parent; R = X.parent
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
S774 = json.loads((next(X.glob('774-*')) / 'configs/seal774.json').read_text())
seal = dict(brief='760', written_before_any_gpu_work=True, inherits='seal774 (SHA256 %s) design: k, arm rules, check adapter, held-out, success' % sha(next(X.glob('774-*')) / 'configs/seal774.json'),
    inputs=dict(fit760_sha256=sha(E / 'configs/fit760.json'), fit772_sha256_inherited_env=S774['inputs']['fit772_sha256'],
                start_A=sha(E / 'outputs/start_A.npz'), start_B=sha(E / 'outputs/start_B.npz'), protocol_sha256=sha(R / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230/COMMON-PROTOCOL.md'),
                loader_sha256=sha(R / 'data/echo_peak_move2_handoff_v2/loader.py'), manifest_pin='83d4092ae206bfc591013498b5c336f5b533cad9c892ed258289e0d5499fd7ad',
                fork_base='1d1d6cd (exp/759-real-dec8-free-surfel; core771.Half dive inputs b4e9748; renderer/trainer = 772 c8fef50)', fork_branch='exp/760-real-nov18-free-surfel'),
    k=S774['k'], k_note='inherited unchanged (758 completion index: k=8, ladder d, seed 0); not re-selected on Nov18 (identical to 759)',
    seeds_run=[0], seeds_note='brief asks seeds 0/1; 758 adopted design is seed 0 only. Seed 1 (4 more 300-s arms + checks, ~1,400 GPU-s as measured on 759) does not fit 760 cap 2,700 GPU-s after seed 0 (forecast in go760.json); not run, no borrowing; identical to 759 so the three dives compare; not run, no borrowing',
    P_final_rule='P_final_s[h] = measured k-strided start profile pass_s + nnls_s for Nov18 half h (the analogue of 772 P_s used by seal774), written to go760.json before arms',
    arm={kk: v for kk, v in S774['arm'].items() if kk != 'start'} | dict(start='760 start_{h}.npz geometry + k-strided start-profile amplitudes and energy (startprof760.py)'),
    check_adapter=S774['check_adapter'], check_adapter_note='unchanged 774 adapter (origin 0, no bearing, background excluded) so Nov18 rows compare with Nov25/Dec8 rows; maps checked cross-dive on the Dec8 fixed checks via shared frame; no Nov18 start/bearing added to the check',
    heldout=S774['heldout'] | dict(every=S774['k'], ladder='d (every 8th opposite-half frame)'), success=S774['success'], env_invariants=S774['env_invariants'],
    disclosed=dict(range_start_m=.04, bearing_deg=-0.7, why='742 rule start_joint_s0 / bearing_deg nov18: the Nov18 v2 seeds were mapped at these values (P1); physical-facts working Nov18 start 57-66 mm not used (17-26 mm nearer); 743 perfect-cube strict ceiling in Nov18 half A = 2', frame='frame.json nov18 shared_from_dive (90 deg turn) applied once in core771.Half; S2(b) adapter-vs-742-fitter pose diff 0.0', x1072='frozen v1 scorer range arm only'),
    gpu_cap_s=2700., cpu_cap_s=3600.)
(E / 'configs/seal760.json').write_text(json.dumps(seal, indent=1)); (E / 'configs/seal760.sha256').write_text(sha(E / 'configs/seal760.json') + '  seal760.json\n')
print(sha(E / 'configs/seal760.json'))
