"""777 shared setup: arm kinds -> (source config, start profile npz, P_final). Exec'd after the run772 preamble (needs E, K, np, torch, json)."""
X763 = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'; X775 = E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube'
SRC_CFG = {'MS': 'M_map', 'MT': 'M_truth', 'XT': 'X_truth'}
def src_config(dv, kind):          # calibration-free source configs (775 / 763, read-only)
    return X763 / f'configs/fit763_{dv}.json' if kind == 'XS' else X775 / f'configs/fit775_{dv}_{SRC_CFG[kind]}.json'
def start_npz(dv, kind, h):
    return X763 / f'outputs/{dv}/start763_{h}.npz' if kind == 'XS' else X775 / f'outputs/{dv}/{kind.lower()}_start_{h}.npz'
def p_final(dv, kind, h):
    if kind == 'XS': return json.loads((X763 / f'outputs/{dv}/go763.json').read_text())['P_final_s'][h]
    b = json.loads((X775 / f'outputs/{dv}/build775.json').read_text())[h][f'{kind.lower()}_start']; return b['pass_s'] + b['nnls_s']
def strided_half(cfg, h, k=8):
    H = K.Half(cfg, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); return H
def load_start(H, dv, kind, h, motion=True):
    st = dict(np.load(start_npz(dv, kind, h))); M = K.Map(H.g, motion=motion); M.coef = torch.tensor(st['coef'], dtype=torch.float64, device='cuda')
    return M, json.loads(str(st['info']))
