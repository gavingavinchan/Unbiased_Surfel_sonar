"""775 step 2 (GPU, one process per dive): build the matched frames M and run gates G1/G2. Usage: CFG763=configs/fit775_<d>_X_truth.json build775.py <dive>
 (1) truth re-profile (763 truth map, same K.profile, k=8 TRAIN frames) on 763's 743-law synthetic frames: loss must equal 763 truthprof to 1e-6
     (763 saved only the loss, not the coefficients). Exported as outputs/<d>/xt_start_<h>.npz (= XT arm start).
 (2) clean M = blur3(a_n*narrow + a_f*faint + sum_k a_k*point_k) of the truth map with those coefficients (background splines excluded: the
     noise supplies the background); noisy M = clean M + treat(Nr), treat = core771.Half.target's own treatment of the raw empty-water grey.
 (3) G1: truth profile on clean M, loss <= 1e-4 * 763 truth loss. Declared mechanical fallback if G1 fails only through the point-amplitude
     penalty: rebuild with endpoint-point amplitudes zeroed (original failure kept in the record).
 (4) G2: on noisy M, truth loss < mapper-start loss (profiles exported as MT / MS starts)."""
import sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV = sys.argv[1]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'; k = 8
T763 = json.loads((X / f'outputs/diag/truthprof763_{DV}.json').read_text())['results']
cfg = lambda v: E / f'configs/fit775_{DV}_{v}.json'
def half(v, h):
    H = K.Half(cfg(v), h); sub = list(range(0, H.N, k))
    for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
    H.N = len(sub); return H
def treat(im):   # exactly core771.Half.target (non-synthetic branch) on a raw grey frame
    t = (im - torch.quantile(im, .5, dim=1, keepdim=True)).clamp_min(0).double(); return K.blur3(t) / 255.
MD = E / 'outputs/matched'; MD.mkdir(parents=True, exist_ok=True); (E / f'outputs/{DV}').mkdir(exist_ok=True)
rep = dict(dive=DV)
def build(h, Hx, v, zero_points):
    M = K.Map(Hx.g); M.coef = torch.tensor(v, dtype=torch.float64, device='cuda'); Kp = Hx.K; a = M.coef.clone()
    if zero_points: a[2:2 + Kp] = 0
    nz = np.load(E / f'outputs/noise/{DV}_{h}.npz'); nidx = {int(m): i for i, m in enumerate(nz['ms'])}
    clean, noisy = [], []
    for j in range(Hx.N):
        guard(); In, If, pts = M.channels(Hx, Hx.camera(j))
        c = K.blur3(a[0] * In + a[1] * If + torch.tensordot(a[2:2 + Kp], pts, 1))
        nr = torch.from_numpy(nz['noise_raw'][nidx[int(Hx.g['timestamps_ms'][j])]]).to('cuda')
        clean.append(c.float().cpu().numpy()); noisy.append((c + treat(nr)).float().cpu().numpy())
    ms = np.asarray(Hx.g['timestamps_ms'], np.int64)
    np.savez(MD / f'{DV}_{h}_clean.npz', ms=ms, target=np.stack(clean)); np.savez(MD / f'{DV}_{h}_noisy.npz', ms=ms, target=np.stack(noisy))
for h in 'AB':
    r = {}
    Hx = half('X_truth', h); M = K.Map(Hx.g); v, info, _ = K.profile(Hx, M, range(Hx.N), guard, log)
    r['truth_reprofile_763frames'] = dict(loss=info['loss'], loss763=T763[h]['loss_truth'], abs_diff=abs(info['loss'] - T763[h]['loss_truth']),
                                          verified=abs(info['loss'] - T763[h]['loss_truth']) <= 1e-6, coef_object=[float(v[0]), float(v[1])],
                                          point_amplitudes=[float(x) for x in v[2:2 + Hx.K]], penalty=float(K.PENALTY * np.square(v[2:2 + Hx.K]).sum()))
    assert r['truth_reprofile_763frames']['verified'], r
    info.update(source='775 truth re-profile on 763 synthetic frames (XT start)'); K.export_npz(E / f'outputs/{DV}/xt_start_{h}.npz', Hx, M, info)
    attempts = []
    for zp in (False, True):
        build(h, Hx, v, zp)
        Hg = half('G1', h); Mg = K.Map(Hg.g); vg, ig, _ = K.profile(Hg, Mg, range(Hg.N), guard, log)
        resid = 0.5 * (ig['loss'] - K.PENALTY * float(np.square(vg[2:2 + Hg.K]).sum()))
        a = dict(zero_points=zp, loss=ig['loss'], bar=1e-4 * T763[h]['loss_truth'], passed=ig['loss'] <= 1e-4 * T763[h]['loss_truth'],
                 penalty_part=float(K.PENALTY * np.square(vg[2:2 + Hg.K]).sum()), coef_object=[float(vg[0]), float(vg[1])], coef_object_true=[float(v[0]), float(v[1])])
        attempts.append(a); log(f'{h} G1 zero_points={zp}: {json.dumps(a)}')
        if a['passed']: break
    r['G1'] = dict(attempts=attempts, passed=attempts[-1]['passed'], construction='zero endpoint-point amplitudes (declared fallback)' if attempts[-1]['zero_points'] else '763 coefficients as profiled')
    if not r['G1']['passed']: rep[h] = r; dump(E / f'outputs/{DV}/build775.json', rep); raise SystemExit('G1 failed')
    for v_, lab in (('M_truth', 'mt'), ('M_map', 'ms')):
        Hm = half(v_, h); Mm = K.Map(Hm.g); vm, im, _ = K.profile(Hm, Mm, range(Hm.N), guard, log)
        im.update(source=f'775 {lab} start profile on noisy matched frames'); K.export_npz(E / f'outputs/{DV}/{lab}_start_{h}.npz', Hm, Mm, im)
        r[f'{lab}_start'] = dict(loss=im['loss'], pass_s=im['pass_s'], nnls_s=im['nnls_s'], frames=Hm.N, surfels=int(len(Hm.g['xyz'])))
    r['G2'] = dict(truth=r['mt_start']['loss'], mapper=r['ms_start']['loss'], passed=r['mt_start']['loss'] < r['ms_start']['loss'])
    r['xt_start'] = dict(loss=info['loss'], pass_s=info['pass_s'], nnls_s=info['nnls_s'], frames=Hx.N)
    rep[h] = r; log(f'{h} G2 {r["G2"]}')
rep.update(peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
dump(E / f'outputs/{DV}/build775.json', rep)
