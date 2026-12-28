"""775 step 4: one seed-0 300-s free arm (763 arm763.py logic unchanged; only the frames and start differ). Usage: arm775.py <dive> HALF MS|MT|XT
  MS: matched noisy frames, 763 mapper start    (config fit775_<d>_M_map,   start outputs/<d>/ms_start_<h>.npz)
  MT: matched noisy frames, truth start         (config fit775_<d>_M_truth, start outputs/<d>/mt_start_<h>.npz)
  XT: 763 743-law frames, truth start           (config fit775_<d>_X_truth, start outputs/<d>/xt_start_<h>.npz)
Step-size readout (informative, sealed): an observer wrapped around Adam.step records, per update, each surfel's xyz-gradient norm just
before the step and its xyz displacement over the step (no parameter, rate, clamp or order change)."""
import sys, os, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV, half, arm = sys.argv[1], sys.argv[2], sys.argv[3]; assert arm in ('MS', 'MT', 'XT')
CF = {'MS': 'M_map', 'MT': 'M_truth', 'XT': 'X_truth'}[arm]; os.environ['CFG763'] = str(E / f'configs/fit775_{DV}_{CF}.json'); sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
S = json.loads((E / 'configs/seal775.json').read_text()); A = S['arm']; k = S['k']
B = json.loads((E / f'outputs/{DV}/build775.json').read_text())[half]; assert B['G1']['passed'] and B['G2']['passed']
lab = arm.lower(); P_f = B[f'{lab}_start']['pass_s'] + B[f'{lab}_start']['nnls_s']
BUDGET, RES, U_w, S_w = A['budget_s'], A['reserve_s'], A['U_worst_s'], A['S_worst_s']
H = K.Half(CFG, half); sub = list(range(0, H.N, k))
for key in ('timestamps_ms', 'frame_index'): H.g[key] = np.asarray(H.g[key])[sub]
H.N = len(sub)
st = dict(np.load(E / f'outputs/{DV}/{lab}_start_{half}.npz'))
M = K.Map(H.g, motion=True); M.coef = torch.tensor(st['coef'], dtype=torch.float64, device='cuda')
info0 = json.loads(str(st['info'])); energy = info0['energy']
tr = K.Trainer(H, M, 0, energy)
# ---- step-size observer (read-only)
STEP = []; _orig = tr.opt.step
def observed_step(*a, **kw):
    x = M.m._xyz; g = x.grad.detach().norm(dim=1).double(); x0 = x.detach().clone()
    out = _orig(*a, **kw)
    with torch.no_grad():
        dsp = (x.detach() - x0).norm(dim=1).double() * 1e3
        q = torch.quantile(g.float(), torch.linspace(0, 1, 11, device='cuda')).double(); dec = torch.bucketize(g, q[1:-1], right=True)
        row = dict(u=tr.updates + 1, grad_decile_edges=q.tolist(), disp_median_mm_by_decile=[float(dsp[dec == i].median()) for i in range(10)],
                   disp_sum_mm_by_decile=[float(dsp[dec == i].sum()) for i in range(10)], n_by_decile=[int((dec == i).sum()) for i in range(10)],
                   frac_low_decile_ge1mm=float((dsp[dec == 0] >= 1.).double().mean()), disp_median_mm=float(dsp.median()), max_step_mm=float(dsp.max()))
        # 775 readout repair R1 (mechanical): value-quantile buckets are empty when >=10% of surfels have exactly zero gradient (tied edges);
        # add rank deciles (stable sort, ties by index) and the zero-gradient share/steps. Observer only; no fit change.
        n = len(g); rk = torch.empty(n, dtype=torch.long, device='cuda'); rk[torch.sort(g, stable=True).indices] = torch.arange(n, device='cuda'); rd = rk * 10 // n
        z = g == 0
        row.update(rank_disp_median_mm_by_decile=[float(dsp[rd == i].median()) for i in range(10)], rank_disp_sum_mm_by_decile=[float(dsp[rd == i].sum()) for i in range(10)],
                   rank_frac_low_decile_ge1mm=float((dsp[rd == 0] >= 1.).double().mean()), zero_grad_frac=float(z.double().mean()),
                   zero_grad_disp_median_mm=float(dsp[z].median()) if z.any() else None, zero_grad_frac_ge1mm=float((dsp[z] >= 1.).double().mean()) if z.any() else None,
                   zero_grad_disp_share=float(dsp[z].sum() / dsp.sum()))
    STEP.append(row); return out
tr.opt.step = observed_step
tag = f'{half}_s0_{arm}'; ck = E / f'outputs/{DV}/arms/ckpt_{tag}.pt'; ck.parent.mkdir(exist_ok=True)
active0 = 0.; refits = []
if ck.exists():
    blob = tr.restore(ck); active0 = blob['active_s'] + blob.get('lost_charge_s', 0.); refits = blob.get('refits', []); STEP = blob.get('steps', []); log(f'resumed {tag} at {tr.updates} updates, active {active0:.1f}')
torch.cuda.synchronize(); ta = time.monotonic(); act = lambda: active0 + time.monotonic() - ta
per_epoch = (H.N + 3) // 4
rec = []; final = None
fits = lambda: act() + U_w + S_w + P_f + RES <= BUDGET
while fits():
    guard(); t = time.monotonic(); r = tr.step(); torch.cuda.synchronize(); r['s'] = time.monotonic() - t; r['active_s'] = act(); rec.append(r)
    if tr.updates % per_epoch == 0:
        v, info, _ = K.profile(H, M, range(H.N), guard, log); info['after_update'] = tr.updates; info['active_s'] = act(); refits.append(info)
        log(f'pass refit after u{tr.updates}: loss {info["loss"]:.6f} ({info["pass_s"]:.1f}s)')
        if not fits(): final = info; final['is_pass_refit'] = True
    tr.save(ck, dict(active_s=act(), lost_charge_s=30., refits=refits, steps=STEP))
    log(f"u{r['u']} {r['s']:.2f}s act {r['active_s']:.1f} ep {r['epoch']} disp_med {r['disp_median_mm']:.3f}mm")
    if final is not None: break
t_upd = act()
if final is None:
    v, info, _ = K.profile(H, M, range(H.N), guard, log); info['is_pass_refit'] = False; final = info
t_end = act()
out = dict(dive=DV, arm=arm, config=str(CFG), tag=tag, half=half, seed=0, k=k, N_k=H.N, updates=tr.updates, records=rec, refits=refits, update_phase_s=t_upd, final_profile=final,
           active_s=t_end, within_300=t_end <= BUDGET, frames_seen=4 * tr.updates, passes=4 * tr.updates / H.N, complete_passes=tr.updates // per_epoch,
           label='complete-pass arm' if 4 * tr.updates >= H.N else 'sub-epoch development attempt', steps=STEP,
           loss_start=info0['loss'], loss_final=final['loss'], clamp_hits=tr.clamp_hits, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
K.export_npz(E / f'outputs/{DV}/arms/final_{tag}.npz', H, M, final)
dump(E / f'outputs/{DV}/arms/arm_{tag}.json', out)
log(json.dumps({q: out[q] for q in ('tag', 'updates', 'passes', 'active_s', 'within_300', 'loss_start', 'loss_final', 'label')}))
