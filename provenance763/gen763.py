"""763 synthetic generator (GPU render, frozen before any fit). usage: gen763.py <dive>
A) 743 render() verbatim (same scene, real poses, all-frame '|mirror|all' strength keys, soft beam (-7.5,9), 742 treatment,
   same-dive empty-water difference noise, float16 stage) -> peaks; compared with 743's saved sim_peaks_<dive>_{cube,empty}.npy.
B) Fit pixels for the surfel fitter = synthetic RAW frame = 255*(same render, untreated) + same-dive raw empty-water grey
   (same noise_images column map and seed 742, applied to the raw PNG grey instead of the 675 difference image), stored
   float16. core771.Half.target then applies its UNCHANGED own-frame treatment (row median, clamp, 3x3 blur, /255).
   Saved for the k=8 TRAIN/held-out frames of each half (half membership order, [0::8]) -> outputs/synth/<dive>_<h>.npz."""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(__file__))
import torch; torch.cuda.set_per_process_memory_fraction(.37)
from lib742 import *
from lib730 import Law730, image_cfg, M5, PROJ
from PIL import Image
check_seal(); r = RULE; SE = json.loads((OUT / 'seal.json').read_text()); FL = SE['floors']['q999']; S7 = json.loads((E / 'configs/seal743.json').read_text())
X743 = R / 'experiments/743-which-rules-and-controls-the-simulated-true-cube-passes-on-each-dive'
F730 = R / 'experiments/730-real-beam-identified-on-training-halves-and-held-out-height-ranking/outputs/fit.json'
F731 = R / 'experiments/731-nov18-straddling-looks-height-ranking-with-frozen-real-beam/outputs/fit.json'
def strengths(d):
    if d == 'nov18': return json.loads(F731.read_text())['ident|mirror|all']['strengths']
    return json.loads(F730.read_text())[f'ident|{d}|mirror|all']['strengths']
def treat(F):
    F = (F - F.median(dim=2, keepdim=True).values).clamp_min(0); return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(F[:, None], (1, 1, 1, 1), mode='reflect'), 3, 1)[:, 0]
class RawLazy:
    """raw PNG grey (PIL channel 0, as core771.Half.target) for the needed frames only; zeros elsewhere
    (noise_images' column map depends on poses only, so the random offsets are identical to 743's call)."""
    def __init__(s, d, ms, skip, need):
        fl, st = files(d, skip); s.f = {}; s.need = set(int(i) for i in need)
        for i in s.need:
            j = int(abs(st - ms[i]).argmin()); assert st[j] == ms[i], ('raw frame not exact', ms[i], st[j]); s.f[i] = fl[j]
    def __getitem__(s, i):
        i = int(i)
        if i not in s.need: return np.zeros((200, 256), np.float32)
        im = np.asarray(Image.open(s.f[i])); im = im[..., 0] if im.ndim == 3 else im   # exactly core771.Half.target's read
        return im.astype(np.float32)
if __name__ == '__main__':
    d = sys.argv[1]; t0 = time.time(); x = dive_data(d); bear = r['bearing_deg'][d]; S0 = S7['render_and_fit_start_m'][d]
    mem = json.loads((R / f'data/echo_peak_move2_handoff_v2/half_membership/{d}.json').read_text())
    assert list(mem['timestamps_ms']) == [int(m) for m in x['ms']] and list(mem['half']) == list(x['half']), 'membership != 743 dive_data frames'
    need = {h: np.flatnonzero(x['half'] == h)[::8] for h in 'AB'}; allneed = np.concatenate([need['A'], need['B']])
    # ---------------- A) 743 render() verbatim, plus untreated raw kept for the needed frames
    T = x['T']; nb = neighbours(d, x['ms'], x['skip']); n = len(T); STR = strengths(d); tr = time.time()
    c5 = torch.as_tensor(PROJ['mirror'] @ np.array(STR), device='cuda', dtype=torch.float32); M = np.zeros((n, 200, 256), np.float16)
    RAW = {}
    for a in range(0, n, 160):
        ii = np.arange(a, min(a + 160, n)); Lw = Law730(T[ii], {}); Lw.prep(M5()); F = image_cfg(Lw, [(('soft', -7.5, 9.), S0, bear)])
        I = 255 * torch.einsum('k,knij->nij', c5, F[0]); M[ii] = treat(I).cpu().numpy().astype(np.float16)
        sel = np.isin(ii, allneed); Ic = I[torch.as_tensor(np.flatnonzero(sel), device='cuda')].cpu().numpy() if sel.any() else None
        for q, i in enumerate(ii[sel]): RAW[int(i)] = Ic[q]
        del Lw, F, I; torch.cuda.empty_cache()
    S = np.zeros((n, 200, 256), np.float16)
    for i in range(n): k = nb[i][nb[i] >= 0]; S[i] = M[i].astype(np.float32) - (M[k].astype(np.float32).mean(0) if len(k) else 0)
    del M; Nz, share = noise_images(x['D'], T, bear, np.arange(n)); qual = int((Nz[:, r['peak_row0']:] != 0).sum()); assert qual >= 10000
    Pc = extract_peaks((S.astype(np.float32) + Nz).astype(np.float16), FL, r['peak_K'], r['peak_nms_rows'], r['peak_row0']); Pe = extract_peaks(Nz.astype(np.float16), FL, r['peak_K'], r['peak_nms_rows'], r['peak_row0'])
    render_s = time.time() - tr; del S, Nz
    par = {}
    for nm, P in (('cube', Pc), ('empty', Pe)):
        Q = np.load(X743 / f'outputs/sim_peaks_{d}_{nm}.npy')
        eq = P.shape == Q.shape and bool(np.array_equal(P, Q))
        o = dict(regen=int(len(P)), saved743=int(len(Q)), bitwise_equal=eq)
        if not eq:
            o['per_half_regen'] = {h: int((x['half'][P[:, 0].astype(int)] == h).sum()) for h in 'AB'}; o['per_half_saved'] = {h: int((x['half'][Q[:, 0].astype(int)] == h).sum()) for h in 'AB'}
            if P.shape == Q.shape: o['max_abs_diff'] = float(np.abs(P - Q).max()); o['rows_differing'] = int((np.abs(P - Q).max(1) > 0).sum())
        par[nm] = o
    np.save(OUT / f'regen_peaks_{d}_cube.npy', Pc)
    print(d, 'parity', par, flush=True)
    # ---------------- B) synthetic raw fit frames
    Nr, share_r = noise_images(RawLazy(d, x['ms'], x['skip'], allneed), T, bear, np.arange(n))
    (OUT / 'synth').mkdir(exist_ok=True); syn = {}
    for h in 'AB':
        idx = need[h]; img = np.stack([(RAW[int(i)] + Nr[i]).astype(np.float16) for i in idx])
        np.savez(OUT / f'synth/{d}_{h}.npz', ms=x['ms'][idx].astype(np.int64), frame_index=idx, img=img)
        syn[h] = dict(frames=int(len(idx)), file=f'outputs/synth/{d}_{h}.npz', sha256=hashlib.sha256((OUT / f'synth/{d}_{h}.npz').read_bytes()).hexdigest(),
                      cube_energy_frac=float(np.mean([(RAW[int(i)] ** 2).sum() / max(((RAW[int(i)] + Nr[i]) ** 2).sum(), 1e-9) for i in idx])),
                      raw_max=float(max(RAW[int(i)].max() for i in idx)))
    o = dict(dive=d, start=S0, bearing=bear, strengths=STR, strength_key=('731 ident|mirror|all' if d == 'nov18' else f'730 ident|{d}|mirror|all'),
             frames=n, noise_share=share, noise_share_raw=share_r, noise_qualifying=qual, parity=par, synth=syn, render_s=render_s, wall_s=time.time() - t0,
             vram_gb=torch.cuda.max_memory_allocated() / 1e9)
    js(f'gen763_{d}.json', o); print(d, json.dumps({k: v for k, v in o.items() if k != 'strengths'}, default=float), flush=True)
