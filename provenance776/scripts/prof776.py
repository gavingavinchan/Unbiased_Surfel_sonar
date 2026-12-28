"""776 GPU stage: NNLS-profile the 763 TRUE-axis map with the unchanged fitter path (core771.profile via the run772 header,
evaluator denial active) on a half's k=8 TRAIN frames, then save per-frame treated targets and predictions (float16) plus the
per-frame sonar->cube transform and the renderer's pixel polar grid for the CPU census.  usage: prof776.py real|twin <dive>"""
import sys, os, json
from pathlib import Path
E6 = Path(__file__).resolve().parents[1]; R6 = E6.parents[1]
WORLD, DV = sys.argv[1], sys.argv[2]
SEAL = json.loads((E6 / 'configs/seal776.json').read_text())
os.environ['CFG763'] = str(R6 / SEAL['configs'][WORLD][DV])
sys.argv = [sys.argv[0], 'none']
exec(open(E6 / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
X763 = R6 / 'experiments/763-simulated-twin-of-the-free-surfel-real-cube-fit'
k = 8; res = {}
for h in 'AB':
    H = K.Half(CFG, h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); gt = dict(np.load(X763 / f'outputs/diag/truth_{DV}_{h}.npz'))
    assert np.array_equal(gt['timestamps_ms'][::k], H.g['timestamps_ms'])
    M = K.Map(gt); H.K = len(gt['points'])
    cache = {}; orig = M.channels
    def chan(Hh, cam, grad=False, _o=orig):
        out = _o(Hh, cam, grad); cache[len(cache)] = tuple(x.detach().cpu() for x in out); return out
    M.channels = chan
    v, info, _ = K.profile(H, M, range(H.N), guard, log)
    M.channels = orig
    a = torch.tensor(v, dtype=torch.float64); Kp = H.K
    T16 = np.zeros((H.N, 200, 256), np.float16); P16 = np.zeros_like(T16); C2W = np.zeros((H.N, 4, 4)); obj_e = 0.; sse = 0.; yy = 0.
    for j in range(H.N):
        In, If, pts = cache[j]
        obj = a[0] * In + a[1] * If + torch.tensordot(a[2:2 + Kp], pts, 1)
        pred = (K.blur3(obj.to(K.DEV)) + (H.BGX @ a[2 + Kp:].to(K.DEV)).reshape(200, 256)).cpu()
        y = H.target(j).cpu()
        obj_e += float((obj ** 2).sum()); sse += float(((y - pred) ** 2).sum()); yy += float((y ** 2).sum())
        T16[j] = y.numpy().astype(np.float16); P16[j] = pred.numpy().astype(np.float16)
        C2W[j] = np.linalg.inv(H.camera(j).world_view_transform.T.double().cpu().numpy())
    col = torch.arange(256, dtype=torch.float64, device=K.DEV); row = torch.arange(200, dtype=torch.float64, device=K.DEV)
    az, _ = H.cfg.pixel_to_polar(col, torch.zeros_like(col)); _, rg = H.cfg.pixel_to_polar(torch.zeros_like(row), row)
    loss_chk = 0.5 * sse / yy + K.PENALTY * float(np.square(v[2:2 + Kp]).sum())
    np.savez_compressed(E6 / f'outputs/frames/{WORLD}_{DV}_{h}.npz', target=T16, pred=P16, c2w=C2W, az=az.cpu().numpy(), rng=rg.cpu().numpy(),
                        timestamps_ms=H.g['timestamps_ms'], coef=v)
    res[h] = dict(loss_truth=info['loss'], loss_recomputed_from_saved_channels=loss_chk, frames=H.N, pass_s=info['pass_s'], rank=info.get('rank'),
                  kkt=info.get('kkt'), coef_finite=bool(np.isfinite(v).all()), obj_energy=obj_e, coef_obj=v[:2].tolist(), coef_points=v[2:2 + Kp].tolist())
    log(f'{WORLD} {DV} {h} truth loss {info["loss"]:.6f} (recomputed {loss_chk:.6f}) obj_e {obj_e:.4g}')
    del cache
dump(E6 / f'outputs/prof776_{WORLD}_{DV}.json', dict(results=res, cfg=str(CFG), peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED))
