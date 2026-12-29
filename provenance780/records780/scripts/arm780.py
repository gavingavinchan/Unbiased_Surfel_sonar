"""777 arm: one seed-0 300-s free arm, 775 arm775.py logic unchanged except the sealed per-half geometry Adam eps (config key geometry_eps).
Usage: arm777.py <dive> HALF MS|MT|XT|XS
  MS: matched noisy frames, mapper start (775 ms_start)   MT: matched noisy frames, truth start (775 mt_start)
  XT: 743-law frames, truth start (775 xt_start)           XS: 743-law frames, mapper start (763 start763)
  M arms use the M eps values of that half, X arms the X values (configs/seal777.json). Step-size observer = 775 readout incl. repair R1."""
import sys, os, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV, half, arm, RULE = sys.argv[1:5]; assert arm in ('MS', 'MT', 'XT', 'XS')
os.environ['CFG763'] = str(E / f'configs/fit780_{DV}_{arm}_{RULE}.json'); sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
exec(open(E / 'scripts/common777.py').read())
S = json.loads((E / 'configs/seal777.json').read_text()); A = S['arm']; k = S['k']
fs = 'M' if arm in ('MS', 'MT') else 'X'; EPS = S['eps'][RULE][DV][f'{fs}_{half}']; assert C['geometry_eps'][half] == EPS
P_f = p_final(DV, arm, half)
BUDGET, RES, U_w, S_w = A['budget_s'], A['reserve_s'], A['U_worst_s'], A['S_worst_s']
H = strided_half(CFG, half)
M, info0 = load_start(H, DV, arm, half); energy = info0['energy']
tr = K.Trainer(H, M, 0, energy)
EPS_APPLIED = {g['name']: g['eps'] for g in tr.opt.param_groups}
assert EPS_APPLIED == dict({'opacity':1e-15, 'points':1e-15}, **EPS), EPS_APPLIED   # manipulation: group eps really applied
# ---- step-size observer (read-only)
STEP = []; _orig = tr.opt.step
def observed_step(*a, **kw):
    x = M.m._xyz; g = x.grad.detach().norm(dim=1).double(); x0 = x.detach().clone()
    before = {n:(p.detach().clone(), p.grad.detach().abs().double().clone()) for n,p in M.params() if n in ('scaling','opacity')}
    out = _orig(*a, **kw)
    extra = {}; raw780 = {}
    for n,p in M.params():
        if n not in before: continue
        prev, ag = before[n]; raw780[n]=(p.detach()-prev).abs().cpu().numpy(); delta=(p.detach()-prev).abs().double().flatten(); ag=ag.flatten()
        order=torch.argsort(ag,descending=True); cum=torch.cumsum(ag[order].square(),0); mask=torch.zeros_like(ag,dtype=torch.bool)
        if float(cum[-1])>0:
            ix=int(torch.searchsorted(cum,.5*cum[-1])); mask[order[:ix+1]]=True
        quant=lambda x: torch.quantile(x,torch.tensor([0.,.1,.5,.9,.99,1.],dtype=torch.float64,device='cuda')).tolist() if x.numel() else None
        rk780=torch.empty(len(ag),dtype=torch.long,device='cuda'); rk780[torch.argsort(ag,stable=True)]=torch.arange(len(ag),device='cuda'); dec780=rk780*10//len(ag)
        extra[n]=dict(step_median_by_gradient_rank_decile=[float(delta[dec780==i].median()) for i in range(10)],zero_gradient_share=float((ag==0).double().mean()),step_quantiles_all=quant(delta),step_quantiles_nonzero=quant(delta[ag>0]),step_quantiles_energy=quant(delta[mask]),energy_share_coordinates=float(mask.double().mean()))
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
    row['groups780']=extra; STEP.append(row)
    if tr.updates == 0:
        dest=E/f'outputs/{RULE}/{DV}/arms'; dest.mkdir(parents=True,exist_ok=True); np.savez(dest/f'update1_{half}_{arm}.npz',**raw780)
    return out
tr.opt.step = observed_step
tag = f'{half}_s0_{arm}'; ck = E / f'outputs/{RULE}/{DV}/arms/ckpt_{tag}.pt'; ck.parent.mkdir(parents=True, exist_ok=True)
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
out = dict(dive=DV, arm=arm, eps_applied=EPS_APPLIED, start=str(start_npz(DV, arm, half)), config=str(CFG), tag=tag, half=half, seed=0, k=k, N_k=H.N, updates=tr.updates, records=rec, refits=refits, update_phase_s=t_upd, final_profile=final,
           active_s=t_end, within_300=t_end <= BUDGET, frames_seen=4 * tr.updates, passes=4 * tr.updates / H.N, complete_passes=tr.updates // per_epoch,
           label='complete-pass arm' if 4 * tr.updates >= H.N else 'sub-epoch development attempt', steps=STEP,
           loss_start=info0['loss'], loss_final=final['loss'], clamp_hits=tr.clamp_hits, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
K.export_npz(E / f'outputs/{RULE}/{DV}/arms/final_{tag}.npz', H, M, final)
dump(E / f'outputs/{RULE}/{DV}/arms/arm_{tag}.json', out)
log(json.dumps({q: out[q] for q in ('tag', 'updates', 'passes', 'active_s', 'within_300', 'loss_start', 'loss_final', 'label')}))
