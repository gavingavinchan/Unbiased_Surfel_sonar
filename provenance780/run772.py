"""771 GPU runner. Modes:
  smoke HALF                     few-frame profile + 3 updates (discarded)
  start HALF                     full-half TRAIN NNLS profile of the unchanged converted start (also the pilot's
                                 full-half refit timing on B); saves outputs/start771_HALF.npz
  pilot HALF SEED                20 discarded updates + restart next-update equality; nothing kept
  arm HALF SEED TRUE|NOMOTION    one 300-s arm from the identical start; checkpoints each update; final profile
  predict MAP.npz HALF STRIDE OUT   frozen-coefficient prediction of HALF frames (every STRIDE-th)
An audit hook denies every evaluation/reference path for the whole process (evaluator denial).
"""
import os, sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]
CFG = Path(os.environ['CFG763'])   # 763: per-dive config
C = json.loads(CFG.read_text())
os.environ.update(C['env'])
DENY = ('real_pipe_table', 'real_check', '_reference_', 'reference_v', 'attachments', 'eval771', 'eval772', 'cube.json', 'objects.json',
        'real_peaks', 'v1_rows', 'start_readout', 'pipe_table')
DENIED = []


def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if any(d in p for d in DENY):
            DENIED.append(p)
            raise PermissionError(f'772 evaluator denial: {p}')


sys.addaudithook(hook)
sys.path.insert(0, str(E / 'fork'))
import numpy as np, torch
from move2_fit import core771 as K

torch.set_num_threads(1); torch.set_num_interop_threads(1)
if C.get('deterministic_algorithms', {}).get('enabled'):
    torch.use_deterministic_algorithms(True)   # 772 repair (configs/fit760.json)
T0 = time.monotonic()
R = E.parents[1]


def guard():
    m = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    assert m >= 4 * 2 ** 30, 'host RAM below 4 GiB'
    assert not (R / '.paused').exists() and not (R / 'queue/.paused').exists(), 'manual pause'


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); q = Path(str(p) + '.tmp'); q.write_text(json.dumps(x, indent=1, default=float)); q.replace(p)


def log(s):
    print(f'[{time.monotonic() - T0:7.1f}] {s}', flush=True)


mode = sys.argv[1]
if mode in ('smoke', 'start', 'pilot', 'arm'):
    half = sys.argv[2]
    H = K.Half(CFG, half)

if mode == 'smoke':
    M = K.Map(H.g)
    fr = list(range(0, H.N, H.N // 8))[:8]
    v, info, S = K.profile(H, M, fr, guard, log)
    log(f'profile {info}')
    tr = K.Trainer(H, M, 0, info['energy'] * H.N / len(fr))
    for _ in range(3):
        torch.cuda.synchronize(); t = time.monotonic(); r = tr.step(); torch.cuda.synchronize(); log(f'update {time.monotonic() - t:.2f}s {r}')
    dump(E / f'outputs/smoke_{half}.json', dict(info=info, coef=v.tolist(), peak_vram=torch.cuda.max_memory_allocated(), denied=DENIED))

elif mode == 'start':
    M = K.Map(H.g)
    v, info, S = K.profile(H, M, range(H.N), guard, log)
    info.update(process_s=time.monotonic() - T0, peak_vram=torch.cuda.max_memory_allocated(), denied=DENIED)
    K.export_npz(E / f'outputs/start771_{half}.npz', H, M, info)
    np.savez(E / f'outputs/start771_stats_{half}.npz', G=S.G, c=S.c, energy=S.energy, rows=S.rows)
    dump(E / f'outputs/start771_{half}.json', dict(coef=v.tolist(), **info))
    log(json.dumps({k: info[k] for k in ('pass_s', 'nnls_s', 'rank', 'kkt', 'loss', 'frame_median_s', 'frame_max_s')}))

elif mode == 'pilot':
    seed = int(sys.argv[3])
    st = dict(np.load(E / f'outputs/start771_{half}.npz'))
    M = K.Map(st); M.coef = torch.tensor(st['coef'], dtype=torch.float64, device='cuda')
    energy = json.loads(str(st['info']))['energy']
    tr = K.Trainer(H, M, seed, energy)
    rng0 = (torch.cuda.get_rng_state().clone(), torch.get_rng_state().clone())
    rec = []
    tr.step(); torch.cuda.synchronize()   # warm-up update, counted as pilot update 1
    rec.append(dict(u=1, s=None, note='warm-up (compile), untimed'))
    while tr.updates < 20:
        guard(); torch.cuda.synchronize(); t = time.monotonic(); r = tr.step(); torch.cuda.synchronize(); r['s'] = time.monotonic() - t; rec.append(r); log(r)
    sv = []
    ck = E / f'outputs/pilot_ckpt_{half}.pt'
    for _ in range(3):
        t = time.monotonic(); tr.save(ck, dict(active_s=0)); sv.append(time.monotonic() - t)
    # restart next-update equality: in-process next update vs restore-from-file next update (twice for the floor)
    r21 = tr.step(); a = M.state()
    tr.restore(ck); tr.step(); b = M.state()
    tr.restore(ck); tr.step(); c = M.state()
    diff = lambda x, y: max(float(np.abs(np.asarray(x[k], float) - np.asarray(y[k], float)).max()) for k in x)
    restart = dict(inprocess_vs_restored=diff(a, b), restored_vs_restored=diff(b, c), bar=1e-6)
    restart['passed'] = restart['inprocess_vs_restored'] <= restart['bar']
    ck.unlink()
    U = [x['s'] for x in rec if x.get('s')]
    out = dict(half=half, seed=seed, updates=rec, U_max_s=max(U), U_median_s=float(np.median(U)), S_max_s=max(sv), restart=restart,
               discarded=True, peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED,
               evaluator_denial=dict(patterns=DENY, attempts_blocked=len(DENIED)))
    # restore sealed geometry and random state (the pilot leaves nothing behind)
    M.load_state(dict(xyz=st['xyz'], rotation=st['rotation'], logscale=np.log(st['scale']), logit=np.log(st['opacity'] / (1 - st['opacity'])), points=st['points']))
    torch.cuda.set_rng_state(rng0[0]); torch.set_rng_state(rng0[1])
    dump(E / f'outputs/pilot771_{half}_seed{seed}.json', out)
    log(json.dumps({k: out[k] for k in ('U_max_s', 'U_median_s', 'S_max_s', 'restart')}))

elif mode == 'arm':
    seed = int(sys.argv[3]); kind = sys.argv[4]; assert kind in ('TRUE', 'NOMOTION')
    plan = json.loads((E / 'configs/seal771.json').read_text())
    P_final = plan['P_measured_s'][half]; U_w = plan['U_worst_s'][kind]; S_w = plan['S_worst_s']; reserve = plan['reserve_s']
    BUDGET = 300.
    st = dict(np.load(E / f'outputs/start771_{half}.npz'))
    M = K.Map(st, motion=(kind == 'TRUE')); M.coef = torch.tensor(st['coef'], dtype=torch.float64, device='cuda')
    energy = json.loads(str(st['info']))['energy']
    tr = K.Trainer(H, M, seed, energy)
    tag = f'{half}_s{seed}_{kind}'; ck = E / f'outputs/arms/ckpt_{tag}.pt'; ck.parent.mkdir(exist_ok=True)
    active0 = 0.
    if ck.exists():   # continuation after a lost process: the lost interval since the last checkpoint stays charged
        blob = tr.restore(ck); active0 = blob['active_s'] + blob.get('lost_charge_s', 0.); log(f'resumed {tag} at {tr.updates} updates, active {active0:.1f}')
    torch.cuda.synchronize(); ta = time.monotonic()
    act = lambda: active0 + time.monotonic() - ta
    rec = []
    while act() + U_w + S_w + P_final + reserve <= BUDGET:
        guard(); t = time.monotonic(); r = tr.step(); torch.cuda.synchronize(); r['s'] = time.monotonic() - t; r['active_s'] = act(); rec.append(r)
        tr.save(ck, dict(active_s=act(), lost_charge_s=30.))
        log(r)
    t_upd = act()
    v, info, S = K.profile(H, M, range(H.N), guard, log)
    t_end = act()
    complete = t_end <= BUDGET
    loss_start = json.loads(str(st['info']))['loss']
    out = dict(tag=tag, half=half, seed=seed, kind=kind, updates=tr.updates, records=rec, update_phase_s=t_upd, final_profile=info,
               active_s=t_end, within_300=complete, complete_final_profile=True, epochs=tr.updates * 4 / H.N,
               complete_passes=int(tr.updates * 4 // H.N), loss_start=loss_start, loss_final=info['loss'], clamp_hits=tr.clamp_hits,
               label=C['label'], peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0, denied=DENIED)
    K.export_npz(E / f'outputs/arms/final_{tag}.npz', H, M, info)
    dump(E / f'outputs/arms/arm_{tag}.json', out)
    log(json.dumps({k: out[k] for k in ('tag', 'updates', 'active_s', 'within_300', 'loss_start', 'loss_final')}))

elif mode == 'predict':
    mp, half, stride, outp = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    H = K.Half(CFG, half)
    g = dict(np.load(mp)); M = K.Map(g); M.coef = torch.tensor(g['coef'], dtype=torch.float64, device='cuda')
    # the map's own points: K must match its fitting half; held-out half uses the map's K
    H.K = len(g['points'])
    fr = list(range(0, H.N, stride)); sse = []; yy = []
    for j in fr:
        guard(); y = H.target(j); f = M.predict(H, H.camera(j))
        sse.append(float((y - f).square().sum())); yy.append(float(y.square().sum()))
    sse = np.array(sse); yy = np.array(yy)
    np.savez(outp, frames=np.array(fr), ts=H.g['timestamps_ms'][fr], sse=sse, yy=yy)
    log(json.dumps(dict(map=mp, half=half, frames=len(fr), cut=1 - sse.sum() / yy.sum(), process_s=time.monotonic() - T0)))
