"""760: k-strided TRAIN NNLS start profile of the converted Nov18 start (same K.profile used for 774 pass refits) -> outputs/start760_HALF.npz"""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
S = json.loads((E / 'configs/seal760.json').read_text()); k = S['k']; res = {}
for h in 'AB':
    H = K.Half(CFG, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); M = K.Map(H.g)
    v, info, _ = K.profile(H, M, range(H.N), guard, log)
    info.update(source='760 k=%d strided start profile' % k, frames=H.N)
    K.export_npz(E / f'outputs/start760_{h}.npz', H, M, info)
    res[h] = {q: info[q] for q in info if not hasattr(info[q], '__len__') or isinstance(info[q], str)}; res[h]['coef_obj'] = [float(v[0]), float(v[1])]
    log(f'{h} N_k={H.N} K={H.K} ' + json.dumps({q: info.get(q) for q in ('pass_s', 'nnls_s', 'loss', 'frame_median_s', 'frame_max_s', 'rank')}))
dump(E / 'outputs/startprof760.json', dict(results=res, k=k, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED))
