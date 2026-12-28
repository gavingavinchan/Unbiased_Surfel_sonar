"""777 mechanical diagnosis of the Nov25 B MT NaN: deterministic replay of updates 1-17 (same Trainer, same sealed eps), then the update-18 gradient;
locate non-finite gradient entries and print the surfel's state. No checkpoint, no arm record."""
import sys, os, json
from pathlib import Path
E = Path(__file__).resolve().parents[1]; os.environ['CFG763'] = str(E / 'configs/fit777_nov25_MT.json'); sys.argv = [sys.argv[0], 'none']
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0]); exec(open(E / 'scripts/common777.py').read())
H = strided_half(CFG, 'B'); M, info0 = load_start(H, 'nov25', 'MT', 'B'); tr = K.Trainer(H, M, 0, info0['energy'])
for _ in range(17): tr.step()
m = M.m; out = dict(params_finite_after_17={n: bool(torch.isfinite(t).all()) for n, t in M.params()})
b, ep = tr.batch(17); tr.opt.zero_grad(set_to_none=True); per = {}
for j in b:
    pred = M.predict(H, H.camera(j), grad=True); per[j] = bool(torch.isfinite(pred).all())
    loss = 0.5 * (pred - H.target(j)).square().sum() / tr.E * H.N / len(b); loss.backward()
    bad = torch.nonzero(~torch.isfinite(m._xyz.grad).all(dim=1)).ravel().tolist(); per[f'{j}_bad_after'] = bad
idx = sorted(set(torch.nonzero(~torch.isfinite(m._xyz.grad).all(dim=1) | ~torch.isfinite(m._rotation.grad).all(dim=1)).ravel().tolist()))
out.update(batch=b, pred_finite=per, bad_surfels=idx)
st0 = dict(np.load(start_npz('nov25', 'MT', 'B')))
for i in idx:
    q = m._rotation[i].detach(); s = torch.exp(m._scaling[i].detach())
    out[f'surfel_{i}'] = dict(xyz=m._xyz[i].tolist(), quat=q.tolist(), quat_norm=float(q.norm()), scale_mm=(s * 1e3).tolist(), opacity=float(torch.sigmoid(m._opacity[i])),
        grad_xyz=m._xyz.grad[i].tolist(), grad_rot=m._rotation.grad[i].tolist(), grad_scale=m._scaling.grad[i].tolist(),
        adam_exp_avg_sq_rot=tr.opt.state[m._rotation]['exp_avg_sq'][i].tolist(), adam_exp_avg_sq_xyz=tr.opt.state[m._xyz]['exp_avg_sq'][i].tolist(),
        start_scale_mm=(np.asarray(st0['scale'][i]) * 1e3).tolist() if 'scale' in st0 else None)
print(json.dumps(out, indent=1, default=float)); dump(E / 'outputs/diagnan777.json', out)
