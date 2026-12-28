"""774 step 1: verify 772 (complete, go:false, seal), 773 (0 GPU-s), 758/765 seals + starts, protocol/companion/loader/manifest,
balance, and the six 772 coefficient files (energy, columns, mtime inside the passA/passB ledger windows). Read-only."""
import pathlib, json, hashlib, re, os
E = pathlib.Path(__file__).resolve().parents[1]; X = E.parent; R = X.parent
Q = next(X.glob('772-*')); T = next(X.glob('773-*')); H = next(X.glob('758-*')); P = next(X.glob('765-*'))
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
o = {}
res = (Q / 'RESULTS.md').read_text(); go = json.loads((Q / 'outputs/go772.json').read_text())
s772 = sha(Q / 'configs/seal772.json')
o['r772'] = dict(status_complete=res.splitlines()[1].startswith('Status: complete'), go=go['go'], decision=go['decision'],
                 seal772_sha256=s772, seal_matches_file=s772 == (Q / 'configs/seal772.sha256').read_text().split()[0],
                 seal_prefix_ok=s772.startswith('0eab9d92'), fit772_sha256=sha(Q / 'configs/fit772.json'),
                 fit772_copy_identical=sha(Q / 'configs/fit772.json') == sha(E / 'configs/fit772.json'),
                 fork_commit=json.loads((Q / 'run.json').read_text())['fork_commit'])
p773 = json.loads((T / 'outputs/preflight773.json').read_text())
o['r773'] = dict(gpu_s_spent=p773['gpu_s_spent'], arms_run=p773['arms_run'], writes_to_758=p773['writes_to_758'])
seal = json.loads((H / 'provenance/final_seal.json').read_text())
o['seal758_count'] = len(seal); o['seal758_all_match'] = all(sha(H / p) == s for p, s in seal.items())
s765 = json.loads((P / 'provenance/final_seal.json').read_text())
o['seal765_all_match'] = all((P / p).exists() and sha(P / p) == s for p, s in s765.items() if isinstance(s, str) and len(s) == 64)
exp = {'A': 'a69108d98c27d74a5919734baa18980b7aa866c70069049cdb29d95573fdfc38', 'B': '9e1678c9125c6ccd9d81e12294e2c2fc2ee17b8f26725a6e436b9e81a38e0fdb'}
o['starts_ok'] = all(sha(P / f'outputs/start_{h}.npz') == sha(H / f'outputs/start_{h}.npz') == exp[h] for h in 'AB')
o['results758_unchanged'] = sha(H / 'RESULTS.md') == '98c0d785ee68d3943776a7fe3154c7a267a8a6ec2978e3e6a7dbb899ac6e8714'
o['review758_unchanged'] = sha(H / 'REVIEW.md') == '192d53bfe55d030b9639d59d1d7df77e39aa424d823b6823710d4f99fce20238'
st = R / 'docs/planner-staging/62aec8dacd8c40fea8e8b71dcb2dc230'
o['protocol_ok'] = sha(st / 'COMMON-PROTOCOL.md') == '96dc8e9be7492877083b67570944f3396eacedb5ea5972e8b0c2074291bb8321'
comp = R / 'docs/planner-staging/524a44f6d10948b0b55314fe589a0a68/SURFEL-CONTINUATION.md'
o['companion_ok'] = sha(comp) == 'd868dc256d298c06707d12502e5546dbf0d2a43baab14ea577435b33d3a03d56'
PK = R / 'data/echo_peak_move2_handoff_v2'
o['loader_ok'] = sha(PK / 'loader.py') == 'f7e1ce77226b3aa931a001bfc2704e2a0b93ccd570f18e61f2f287b44c430224'
o['manifest_ok'] = any(p.is_file() and sha(p) == '83d4092ae206bfc591013498b5c336f5b533cad9c892ed258289e0d5499fd7ad' for p in PK.iterdir())
fc = json.loads((Q / 'outputs/forecast772.json').read_text()); cont = json.loads((Q / 'outputs/continuation.json').read_text())
o['balance'] = dict(gpu_s=fc['cap773'], cpu_s=5701.889624, continuation_gpu=cont['balances']['stageA_gpu_s_after'],
                    ok=abs(fc['cap773'] - 2300.001588) < 1e-6 and abs(cont['balances']['stageA_gpu_s_after'] - 2300.001588) < 1e-6)
led = (Q / 'logs/gpu_ledger.txt').read_text()
win = {h: (int(re.search(rf'(\d+) start pass{h}\n', led).group(1)), int(re.search(rf'(\d+) end pass{h} rc=0', led).group(1))) for h in 'AB'}
import numpy as np
coef = {}
for h, ncol in (('A', 78), ('B', 68)):
    PJ = json.loads((Q / f'outputs/pass772_{h}.json').read_text())
    for k in (2, 4, 8):
        f = Q / f'outputs/pass772_{h}_coef_k{k}.npz'; z = np.load(f); mt = os.stat(f).st_mtime
        coef[f'{h}_k{k}'] = dict(path=str(f), sha256=sha(f), columns=int(z['coef'].shape[0]), columns_ok=z['coef'].shape == (ncol,),
                                 energy=float(z['energy']), energy_ok=float(z['energy']) == PJ['results'][str(k)]['energy'],
                                 mtime=mt, ledger_window=win[h], mtime_ok=win[h][0] <= mt <= win[h][1] + 1,
                                 after_fit772=mt > os.stat(Q / 'configs/fit772.json').st_mtime)
        coef[f'{h}_k{k}']['ok'] = all(coef[f'{h}_k{k}'][q] for q in ('columns_ok', 'energy_ok', 'mtime_ok', 'after_fit772'))
o['coef'] = coef
o['all_ok'] = all([o['r772']['status_complete'], o['r772']['go'] is False, o['r772']['seal_matches_file'], o['r772']['seal_prefix_ok'], o['r772']['fit772_copy_identical'],
                   o['r773']['gpu_s_spent'] == 0, o['seal758_all_match'], o['seal765_all_match'], o['starts_ok'], o['results758_unchanged'], o['review758_unchanged'],
                   o['protocol_ok'], o['companion_ok'], o['loader_ok'], o['manifest_ok'], o['balance']['ok']] + [c['ok'] for c in coef.values()])
(E / 'outputs/preflight774.json').write_text(json.dumps(o, indent=1)); print(json.dumps({k: v for k, v in o.items() if k != 'coef'}, indent=0)); print({k: v['ok'] for k, v in coef.items()})
