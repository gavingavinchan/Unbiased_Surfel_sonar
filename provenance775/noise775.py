"""775 step 2a (CPU): reproduce 763's same-dive raw empty-water grey field Nr (lib742.noise_images, column map + seed 742, applied to the raw
PNG grey exactly as gen763.py part B) for the k=8 TRAIN frames of each half, and check it against 763's saved synthetic frames
(img = float16(255*render + Nr)): wherever the 743 render is zero the saved pixel must equal float16(Nr). Writes outputs/noise/<dive>_<h>.npz.
Usage: noise775.py <dive>. Reads 763 code/caches read-only."""
import sys, json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; X = E.parent / '763-simulated-twin-of-the-free-surfel-real-cube-fit'
sys.path.insert(0, str(X / 'scripts'))
from lib742 import *          # noqa  (E/OUT inside lib742 point at 763, read-only use)
from PIL import Image
E775 = Path(__file__).resolve().parents[1]
class RawLazy:   # verbatim from 763 gen763.py
    def __init__(s, d, ms, skip, need):
        fl, st = files(d, skip); s.f = {}; s.need = set(int(i) for i in need)
        for i in s.need:
            j = int(abs(st - ms[i]).argmin()); assert st[j] == ms[i], ('raw frame not exact', ms[i], st[j]); s.f[i] = fl[j]
    def __getitem__(s, i):
        i = int(i)
        if i not in s.need: return np.zeros((200, 256), np.float32)
        im = np.asarray(Image.open(s.f[i])); im = im[..., 0] if im.ndim == 3 else im
        return im.astype(np.float32)
d = sys.argv[1]; x = dive_data(d); bear = RULE['bearing_deg'][d]; T = x['T']; n = len(T)
need = {h: np.flatnonzero(x['half'] == h)[::8] for h in 'AB'}; allneed = np.concatenate([need['A'], need['B']])
Nr, share = noise_images(RawLazy(d, x['ms'], x['skip'], allneed), T, bear, np.arange(n))
(E775 / 'outputs/noise').mkdir(parents=True, exist_ok=True); rep = {}
for h in 'AB':
    idx = need[h]; z = np.load(X / f'outputs/synth/{d}_{h}.npz'); assert np.array_equal(z['ms'], x['ms'][idx].astype(np.int64))
    N = Nr[idx]; img = z['img'].astype(np.float32); n16 = N.astype(np.float16).astype(np.float32)
    eq = img == n16; resid = img - n16
    rep[h] = dict(frames=int(len(idx)), pixels_equal_float16_noise=float(eq.mean()), min_render_part=float(resid.min()),
                  note='render part = img - float16(Nr) must be >= -float16 rounding (~0.125 at 255) and zero on most pixels')
    np.savez_compressed(E775 / f'outputs/noise/{d}_{h}.npz', ms=z['ms'], noise_raw=N.astype(np.float32))
json.dump(dict(dive=d, share=share, check=rep), open(E775 / f'outputs/noise/noise775_{d}.json', 'w'), indent=1); print(d, json.dumps(rep))
