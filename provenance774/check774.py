"""774 evaluation-only check renderer (step 3 start rows, step 5 final maps). NOT inference: reads Dec8 check poses via eval771.
Usage: check774.py OUTTAG MAP1.npz [MAP2.npz ...]   -> outputs/checkpred774_<label>.npz per map + outputs/checktime774_OUTTAG.json
Renders each map on all 125 check frames (v1 42 x {nominal 3.0, x1.072 3.216} + corrected41 nominal) per configs/seal774.json check_adapter."""
import os, sys, json, time
from pathlib import Path
E = Path(__file__).resolve().parents[1]; C = json.loads((E / 'configs/fit772.json').read_text()); os.environ.update(C['env'])
sys.path.insert(0, str(E / 'fork')); sys.path.insert(0, str(E / 'scripts'))
import numpy as np, torch
from types import SimpleNamespace
torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
T0 = time.monotonic()
from move2_fit import core771 as K
from utils.sonar_utils import build_debug_sonar_config
import eval771 as EV
R = E.parents[1]
def guard():
    m = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    assert m >= 4 * 2 ** 30, 'host RAM below 4 GiB'
    assert not (R / '.paused').exists() and not (R / 'queue/.paused').exists(), 'manual pause'
fr = EV.check_frames()
cfgs = {rm: SimpleNamespace(cfg=build_debug_sonar_config({'SONAR_RANGE_ORIGIN': '0', 'SONAR_RANGE_SPAN': repr(rm), 'SONAR_PIXEL_CENTER_OFFSET': '.5',
                                                           'SONAR_POSE_MODE': 'poses_are_sonar'}, device='cuda')) for rm in (3.0, 3.0 * 1.072)}
jobs = [('v1', 'nominal', 3.0), ('v1', 'x1.072', 3.0 * 1.072), ('corrected41', 'nominal', 3.0)]
def cam(T):
    return SimpleNamespace(image_height=200, image_width=256, world_view_transform=torch.tensor(np.linalg.inv(T @ K.BASIS).T, dtype=torch.float32, device='cuda'))
tag = sys.argv[1]; times = {}; first = None
for mp in sys.argv[2:]:
    g = dict(np.load(mp)); M = K.Map(g); a = torch.tensor(g['coef'], dtype=torch.float64, device='cuda'); Kp = len(g['points'])
    label = Path(mp).stem; out = {}; ft = []
    for st, arm, rm in jobs:
        for i, T in zip(fr[st]['ids'], fr[st]['poses_shared']):
            guard(); torch.cuda.synchronize(); t = time.monotonic()
            In, If, pts = M.channels(cfgs[rm], cam(T))
            p = K.blur3(a[0] * In + a[1] * If + torch.tensordot(a[2:2 + Kp], pts, 1)).float().cpu().numpy()
            torch.cuda.synchronize(); dt = time.monotonic() - t
            if first is None: first = dict(map=label, set=st, arm=arm, id=int(i), s=dt)
            else: ft.append(dt)
            assert np.isfinite(p).all() and p.min() >= -1e-12, (label, st, arm, int(i), p.min())
            out[f'{st}|{arm}|{int(i)}'] = np.maximum(p, 0)
    np.savez_compressed(E / f'outputs/checkpred774_{label}.npz', **out)
    times[label] = dict(renders=len(out), frame_s=ft, max_s=max(ft), mean_s=float(np.mean(ft)), sum_s=float(np.sum(ft)), coef_obj=a[:2].tolist(), coef_points_nonneg=bool((a[2:2 + Kp] >= 0).all()))
res = dict(tag=tag, maps=list(times), first_frame_excluded=first, per_map=times, per_frame_max_excl_first_s=max(v['max_s'] for v in times.values()),
           peak_vram=torch.cuda.max_memory_allocated(), process_s=time.monotonic() - T0)
(E / f'outputs/checktime774_{tag}.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'per_map'}), {k: (v['max_s'], v['mean_s']) for k, v in times.items()})
