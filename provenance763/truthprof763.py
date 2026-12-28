"""763 DIAGNOSTIC (evaluation side, after all fits): same K.profile (k-strided TRAIN NNLS, synthetic frames) of the true-axis map, to compare its
loss with the profiled start (start763) and the final free fit (arm final profile). Usage: CFG763=... truthprof763.py <dive>"""
import sys, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV = sys.argv[1]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
k = 8; res = {}
for h in 'AB':
    H = K.Half(CFG, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); gt = dict(np.load(E / f'outputs/diag/truth_{DV}_{h}.npz')); assert np.array_equal(gt['timestamps_ms'][::k], H.g['timestamps_ms'])
    M = K.Map(gt); H.K = len(gt['points'])
    v, info, _ = K.profile(H, M, range(H.N), guard, log)
    res[h] = dict(loss_truth=info['loss'], frames=H.N, pass_s=info['pass_s'])
    log(f'{DV} {h} truth loss {info["loss"]:.6f}')
dump(E / f'outputs/diag/truthprof763_{DV}.json', dict(results=res, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED))
