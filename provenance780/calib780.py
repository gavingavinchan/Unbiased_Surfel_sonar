"""777 step 2: sealed eps rule. For each half and frame set (M = 775 matched noisy frames with 775 MS start; X = 763 743-law frames with 763 mapper
start), at the MAPPER start and without stepping, evaluate the gradients of the first four minibatches of the seed-0 order (core771 Trainer.batch,
same 0.5*sum(res^2)/E * N/4 scaling as Trainer.step), each minibatch separately. eps_g = 90th percentile (numpy linear) of |gradient| over all
coordinates of group g in {xyz, rotation, scaling} pooled over those four minibatches. Never a truth start, never held-out frames.
Usage: calib780.py <dive>   -> outputs/calib780_<dive>.json"""
import sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; DV = sys.argv[1]; sys.argv = [sys.argv[0], 'none']
import os; os.environ['CFG763'] = str(E.parent / f'775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube/configs/fit775_{DV}_M_map.json')
exec(open(E / 'scripts/run772.py').read().split("mode = sys.argv[1]")[0])
exec(open(E / 'scripts/common777.py').read())
out = dict(dive=DV, rule='energy median: float64 cumulative squared gradient, descending |g|, first crossing 50%; first four seed-0 minibatches at mapper start, no step', values={}, detail={})
for fs, kind in (('M', 'MS'), ('X', 'XS')):
    cfg = src_config(DV, kind); Cc = json.loads(Path(cfg).read_text()); os.environ.update(Cc['env'])
    for h in 'AB':
        guard(); t0 = time.monotonic()
        H = strided_half(cfg, h); M, info0 = load_start(H, DV, kind, h)
        tr = K.Trainer(H, M, 0, info0['energy']); assert all(g['eps'] == 1e-15 for g in tr.opt.param_groups)
        x0 = {n: t.detach().clone() for n, t in M.params()}
        G = {n: [] for n in ('scaling', 'opacity')}; batches = []
        for u in range(4):
            b, ep = tr.batch(u); batches.append(b); tr.opt.zero_grad(set_to_none=True)
            for j in b:
                pred = M.predict(H, H.camera(j), grad=True)
                loss = 0.5 * (pred - H.target(j)).square().sum() / tr.E * H.N / len(b); loss.backward()
            for n, t in M.params():
                if n in G: G[n].append(t.grad.detach().abs().double().cpu().numpy().ravel())
        assert all(torch.equal(x0[n], t.detach()) for n, t in M.params()), 'calibration must not step'
        v = {}; energy_detail = {}
        for n in G:
            a = np.concatenate(G[n]); assert np.isfinite(a).all(), 'UNAVAILABLE nonfinite calibration'
            a = np.sort(a)[::-1].copy(); en = np.cumsum(a*a, dtype=np.float64)
            assert en[-1] > 0 and np.isfinite(en[-1]), 'UNAVAILABLE zero/invalid energy'
            ix = int(np.searchsorted(en, .5*en[-1])); v[n] = float(a[ix])
            energy_detail[n] = dict(total_energy=float(en[-1]), cutoff_index=ix, bearing_fraction=float((a>=a[ix]).mean()))
        out.setdefault('energy_detail', {})[f'{fs}_{h}'] = energy_detail
        out['values'][f'{fs}_{h}'] = v
        out['detail'][f'{fs}_{h}'] = dict(config=str(cfg), start=str(start_npz(DV, kind, h)), N_k=H.N, surfels=int(len(H.g['xyz'])), batches=batches,
            coords={n: int(sum(len(a) for a in G[n])) for n in G}, zero_frac={n: float((np.concatenate(G[n]) == 0).mean()) for n in G},
            quantiles={n: {q: float(np.quantile(np.concatenate(G[n]), q)) for q in (.5, .75, .9, .99)} for n in G}, s=time.monotonic() - t0)
        log(f'{fs} {h}: {v}')
out.update(peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
dump(E / f'outputs/calib780_{DV}.json', out)
