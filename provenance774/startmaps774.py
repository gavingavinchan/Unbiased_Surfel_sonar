"""774: build the k-specific start map npz (765 start geometry + 772 pass772 coef k, energy) for both halves. Needs CUDA (core771 Map)."""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
S = json.loads((E / 'configs/seal774.json').read_text()); k = S['k']; Q = next(E.parent.glob('772-*'))
for h in 'AB':
    H = K.Half(CFG, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    M = K.Map(H.g); cf = np.load(Q / f'outputs/pass772_{h}_coef_k{k}.npz'); M.coef = torch.tensor(cf['coef'], dtype=torch.float64, device='cuda')
    PJ = json.loads((Q / f'outputs/pass772_{h}.json').read_text())['results'][str(k)]
    K.export_npz(E / f'outputs/start774_{h}.npz', H, M, dict(source='772 pass772 k=%d coef' % k, energy=float(cf['energy']), loss=PJ['loss'], frames=len(sub)))
    log(f'start774_{h} written, K={H.K}, coef[:2]={cf["coef"][:2]}')
