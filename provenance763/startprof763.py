"""763: k-strided TRAIN NNLS start profile of the converted SIMULATED start on the synthetic frames (same K.profile as 774/759/760) -> outputs/<dive>/start763_HALF.npz. Usage: CFG763=configs/fit763_<dive>.json startprof763.py <dive>"""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV = sys.argv[1]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
S = json.loads((E / 'configs/seal763.json').read_text()); k = S['k']; res = {}
for h in 'AB':
    assert C['dive'] == DV and C.get('synthetic'); H = K.Half(CFG, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); M = K.Map(H.g)
    v, info, _ = K.profile(H, M, range(H.N), guard, log)
    info.update(source='763 k=%d strided start profile (synthetic)' % k, frames=H.N)
    K.export_npz(E / f'outputs/{DV}/start763_{h}.npz', H, M, info)
    res[h] = {q: info[q] for q in info if not hasattr(info[q], '__len__') or isinstance(info[q], str)}; res[h]['coef_obj'] = [float(v[0]), float(v[1])]
    log(f'{h} N_k={H.N} K={H.K} ' + json.dumps({q: info.get(q) for q in ('pass_s', 'nnls_s', 'loss', 'frame_median_s', 'frame_max_s', 'rank')}))
dump(E / f'outputs/{DV}/startprof763.json', dict(results=res, k=k, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED))
