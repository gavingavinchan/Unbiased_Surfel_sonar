"""763 step 4: one seed-0 300-s TRUE arm at the sealed stride on synthetic frames. Usage: CFG763=configs/fit763_<dive>.json arm763.py <dive> HALF TRUE
Start = outputs/<dive>/start763_HALF.npz (763 converted sim geometry + k-strided start profile). Rules: configs/seal763.json 'arm'. Evaluator denial hook active (run772 preamble)."""
import sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV, half, kind = sys.argv[1], sys.argv[2], sys.argv[3]; assert kind in ('TRUE', 'NOMOTION'); sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
S = json.loads((E / 'configs/seal763.json').read_text()); A = S['arm']; k = S['k']
GO = json.loads((E / f'outputs/{DV}/go763.json').read_text()); assert GO['go']
BUDGET, RES, U_w, S_w, P_f = A['budget_s'], A['reserve_s'], A['U_worst_s'], A['S_worst_s'], GO['P_final_s'][half]
assert C['dive'] == DV and C.get('synthetic'); H = K.Half(CFG, half); sub = list(range(0, H.N, k))
for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
H.N = len(sub); assert H.N == GO['N_k'][half]
st = dict(np.load(E / f'outputs/{DV}/start763_{half}.npz'))
M = K.Map(H.g, motion=(kind == 'TRUE')); M.coef = torch.tensor(st['coef'], dtype=torch.float64, device='cuda')
info0 = json.loads(str(st['info'])); energy = info0['energy']
tr = K.Trainer(H, M, 0, energy)
tag = f'{half}_s0_{kind}'; ck = E / f'outputs/{DV}/arms/ckpt_{tag}.pt'; ck.parent.mkdir(exist_ok=True)
active0 = 0.; refits = []
if ck.exists():
    blob = tr.restore(ck); active0 = blob['active_s'] + blob.get('lost_charge_s', 0.); refits = blob.get('refits', []); log(f'resumed {tag} at {tr.updates} updates, active {active0:.1f}')
torch.cuda.synchronize(); ta = time.monotonic(); act = lambda: active0 + time.monotonic() - ta
per_epoch = (H.N + 3) // 4
rec = []; final = None
fits = lambda: act() + U_w + S_w + P_f + RES <= BUDGET
while fits():
    guard(); t = time.monotonic(); r = tr.step(); torch.cuda.synchronize(); r['s'] = time.monotonic() - t; r['active_s'] = act(); rec.append(r)
    if tr.updates % per_epoch == 0:          # a complete strided pass just finished -> S1 refit
        v, info, _ = K.profile(H, M, range(H.N), guard, log); info['after_update'] = tr.updates; info['active_s'] = act(); refits.append(info)
        log(f'pass refit after u{tr.updates}: loss {info["loss"]:.6f} ({info["pass_s"]:.1f}s)')
        if not fits(): final = info; final['is_pass_refit'] = True
    tr.save(ck, dict(active_s=act(), lost_charge_s=30., refits=refits))
    log(f"u{r['u']} {r['s']:.2f}s act {r['active_s']:.1f} ep {r['epoch']} disp_med {r['disp_median_mm']:.3f}mm")
    if final is not None: break
t_upd = act()
if final is None:
    v, info, _ = K.profile(H, M, range(H.N), guard, log); info['is_pass_refit'] = False; final = info
t_end = act()
out = dict(dive=DV, synthetic=True, tag=tag, half=half, seed=0, kind=kind, k=k, N_k=H.N, updates=tr.updates, records=rec, refits=refits, update_phase_s=t_upd, final_profile=final,
           active_s=t_end, within_300=t_end <= BUDGET, frames_seen=4 * tr.updates, passes=4 * tr.updates / H.N, complete_passes=tr.updates // per_epoch,
           label='complete-pass arm' if 4 * tr.updates >= H.N else 'sub-epoch development attempt',
           loss_start=info0['loss'], loss_final=final['loss'], clamp_hits=tr.clamp_hits, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
K.export_npz(E / f'outputs/{DV}/arms/final_{tag}.npz', H, M, final)
dump(E / f'outputs/{DV}/arms/arm_{tag}.json', out)
log(json.dumps({q: out[q] for q in ('tag', 'updates', 'passes', 'active_s', 'within_300', 'loss_start', 'loss_final', 'label')}))
