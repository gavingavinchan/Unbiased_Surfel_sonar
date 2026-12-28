"""760 held-out: frozen-coefficient prediction of HALF frames (every EVERY-th of the full half) for several maps (fitted on the other half).
Usage: CFG763=configs/fit763_<dive>.json predict763.py <dive> HALF EVERY OUTTAG (763: synthetic frames) MAP1.npz [MAP2.npz ...] -> outputs/heldout/pred_<maplabel>_on_<HALF>.npz"""
import sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV, half, every, otag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; maps = sys.argv[5:]; sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
H = K.Half(CFG, half); fr = list(range(0, H.N, every)); HO = E / f'outputs/{DV}/heldout'; HO.mkdir(parents=True, exist_ok=True); assert C['dive'] == DV and C.get('synthetic')
Y = {}; rep = {}; ft = []
for mp in maps:
    g = dict(np.load(mp)); M = K.Map(g); M.coef = torch.tensor(g['coef'], dtype=torch.float64, device='cuda'); H.K = len(g['points'])
    sse = []; yy = []
    for j in fr:
        guard(); torch.cuda.synchronize(); t = time.monotonic()
        if j not in Y: Y[j] = H.target(j)
        f = M.predict(H, H.camera(j)); y = Y[j]
        sse.append(float((y - f).square().sum())); yy.append(float(y.square().sum())); torch.cuda.synchronize(); ft.append(time.monotonic() - t)
    sse = np.array(sse); yy = np.array(yy); lab = Path(mp).stem
    np.savez(HO / f'pred_{lab}_on_{half}.npz', frames=np.array(fr), ts=H.g['timestamps_ms'][fr], sse=sse, yy=yy)
    rep[lab] = dict(frames=len(fr), cut=1 - sse.sum() / yy.sum()); log(json.dumps({lab: rep[lab]}))
dump(HO / f'predict763_{otag}.json', dict(half=half, every=every, maps=rep, frame_mean_s=float(np.mean(ft)), frame_max_s=max(ft), process_s=time.monotonic() - T0, peak_vram=torch.cuda.max_memory_allocated(), denied=DENIED))
