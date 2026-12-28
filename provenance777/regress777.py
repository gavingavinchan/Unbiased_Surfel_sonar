"""777 regression (before any arm). (1) geometry_eps absent: 777 fork reproduces 775 MT Nov18 B's first two recorded updates exactly
(batch, loss_batch_est, disp_median_mm, disp_p95_mm) and its update-1 step-readout median. (2) no-motion optimizer: groups, rates, betas and eps
identical with and without the key. (3) key present on a motion map: geometry groups carry the given eps, opacity/points keep 1e-15."""
import sys, json, os
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.argv = [sys.argv[0], 'none']
os.environ['CFG763'] = str(E.parent / '775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube/configs/fit775_nov18_M_truth.json')
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
exec(open(E / 'scripts/common777.py').read())
ref = json.loads((X775 / 'outputs/nov18/arms/arm_B_s0_MT.json').read_text())
H = strided_half(CFG, 'B'); M, info0 = load_start(H, 'nov18', 'MT', 'B'); tr = K.Trainer(H, M, 0, info0['energy'])
res = dict(eps_absent_groups=[(g['name'], g['lr'], g['eps'], g['betas']) for g in tr.opt.param_groups])
rows = []
for i in range(2):
    x = M.m._xyz; x0 = x.detach().clone(); r = tr.step(); torch.cuda.synchronize(); r['step_median_mm'] = float((x.detach() - x0).norm(dim=1).double().median()) * 1e3; rows.append(r)
keys = ('u', 'batch', 'epoch', 'loss_batch_est', 'disp_median_mm', 'disp_p95_mm')
res['updates'] = [{q: (r[q], ref['records'][i][q]) for q in keys} for i, r in enumerate(rows)]
res['exact_first_two_updates'] = all(r[q] == ref['records'][i][q] for i, r in enumerate(rows) for q in keys)
res['update1_step_median'] = (rows[0]['step_median_mm'], ref['steps'][0]['disp_median_mm']); res['update1_step_median_exact'] = rows[0]['step_median_mm'] == ref['steps'][0]['disp_median_mm']
# (2) no-motion
dummy = {'B': dict(xyz=1e-3, rotation=2e-3, scaling=3e-3)}
gr = lambda t: [(g['name'], g['lr'], g['eps'], g['betas'], g['weight_decay'], g['amsgrad']) for g in t.opt.param_groups]
Mn, _ = load_start(H, 'nov18', 'MT', 'B', motion=False); a = gr(K.Trainer(H, Mn, 0, info0['energy']))
H.C = dict(H.C, geometry_eps=dummy); Mn2, _ = load_start(H, 'nov18', 'MT', 'B', motion=False); b = gr(K.Trainer(H, Mn2, 0, info0['energy']))
res['nomotion_groups_without'] = a; res['nomotion_groups_with'] = b; res['nomotion_identical'] = a == b
# (3) key applied
Mg, _ = load_start(H, 'nov18', 'MT', 'B'); g3 = {g['name']: g['eps'] for g in K.Trainer(H, Mg, 0, info0['energy']).opt.param_groups}
res['key_present_eps'] = g3; res['key_applied'] = g3 == dict(xyz=1e-3, rotation=2e-3, scaling=3e-3, opacity=1e-15, points=1e-15)
res['all_pass'] = res['exact_first_two_updates'] and res['update1_step_median_exact'] and res['nomotion_identical'] and res['key_applied']
res.update(peak_vram=torch.cuda.max_memory_allocated(), denied=DENIED); dump(E / 'outputs/regress777.json', res); print(json.dumps({k: res[k] for k in ('exact_first_two_updates', 'update1_step_median_exact', 'nomotion_identical', 'key_applied', 'all_pass')}))
# (4) repair R2 (non-finite gradient guard, active only with geometry_eps): no-op on finite gradients -> 777 Nov18 B MT first two recorded updates reproduce exactly
os.environ['CFG763'] = str(E / 'configs/fit777_nov18_MT.json'); C4 = Path(os.environ['CFG763'])
H4 = strided_half(C4, 'B'); M4, i4 = load_start(H4, 'nov18', 'MT', 'B'); t4 = K.Trainer(H4, M4, 0, i4['energy']); r777 = json.loads((E / 'outputs/nov18/arms/arm_B_s0_MT.json').read_text())
rows4 = [t4.step() for _ in range(2)]
res['R2_with_key_first_two_exact'] = all(r[q] == r777['records'][i][q] for i, r in enumerate(rows4) for q in keys); res['R2_nonfinite_hits'] = t4.clamp_hits.get('nonfinite_grad', 0)
res['all_pass'] = res['all_pass'] and res['R2_with_key_first_two_exact']
dump(E / 'outputs/regress777.json', res); print('R2', res['R2_with_key_first_two_exact'], res['R2_nonfinite_hits'], 'all_pass', res['all_pass'])
