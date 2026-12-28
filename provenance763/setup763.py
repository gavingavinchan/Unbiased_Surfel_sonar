"""763 setup (CPU, inference side): R8 check (743 rawfits cube|h map level+upright == 745 sim fits cube|h level+up0),
then the UNCHANGED 758/760 conversion (convert760.convert, imported) of the six simulated half maps, frames from the
handoff half membership (same 742 clock / 5-s blocks as the real seeds). Writes outputs/start_<dive>_<h>.npz and outputs/conversion763.json.
No reference, pipe table or evaluation file is opened here."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
E = Path(__file__).resolve().parents[1]; R = E.parents[1]
sys.path.insert(0, str(E / 'scripts'))
import convert760 as CV   # verbatim copy of 760's convert(); its import-time loader pin assert is also re-run
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
X743 = next((R / 'experiments').glob('743-*')); X745 = next((R / 'experiments').glob('745-*'))
PACK = R / 'data/echo_peak_move2_handoff_v2'
out = dict(sources={}, halves={}, r8={})
for d in ('nov25', 'dec8', 'nov18'):
    f743 = X743 / f'outputs/sim743_{d}_rawfits.json'; f745 = X745 / f'outputs/sim745_{d}.json'
    raw = json.loads(f743.read_text()); s745 = json.loads(f745.read_text())['fits']
    mem = json.loads((PACK / f'half_membership/{d}.json').read_text())
    out['sources'][d] = {str(f743.relative_to(R)): sha(f743), str(f745.relative_to(R)): sha(f745), f'half_membership/{d}.json': sha(PACK / f'half_membership/{d}.json')}
    for h in 'AB':
        mp = raw[f'cube|{h}']['map']; g7 = mp['level'] + mp['upright']; f5 = s745[f'cube|{h}']; g5 = f5['level'] + f5['up0']
        same = len(g7) == len(g5) and all(json.dumps(a['A']) == json.dumps(b['A']) and json.dumps(a['B']) == json.dumps(b['B']) and a['kind'] == b['kind'] for a, b in zip(g7, g5))
        maxd = max([float(np.abs(np.subtract(a['A'], b['A'])).max()) for a, b in zip(g7, g5)] + [float(np.abs(np.subtract(a['B'], b['B'])).max()) for a, b in zip(g7, g5)]) if len(g7) == len(g5) else None
        out['r8'][f'{d}_{h}'] = dict(n743=len(g7), n745=len(g5), levels=(len(mp['level']), len(f5['level'])), uprights=(len(mp['upright']), len(f5['up0'])),
                                     exact_equal=bool(same), max_abs_endpoint_diff_m=maxd, n_peaks=(mp['n_peaks'], f5['n_peaks']), used='743' if same else '745 (R8: differ -> 745)')
        geom = g7 if same else g5
        r = dict(geometry=[dict(kind=q['kind'], A=q['A'], B=q['B']) for q in geom], weights=[1.0] * len(geom))
        g = CV.convert(r)
        sel = [i for i, hh in enumerate(mem['half']) if hh == h]
        fi = np.array([mem['frame_index'][i] for i in sel]); ms = np.array([mem['timestamps_ms'][i] for i in sel])
        np.savez_compressed(E / f'outputs/start_{d}_{h}.npz', **g, frame_index=fi, timestamps_ms=ms)
        out['halves'][f'{d}_{h}'] = dict(frames=len(fi), frames_k8=len(fi[::8]), segments=len(geom), levels=sum(q['kind'] == 'level' for q in geom), uprights=sum(q['kind'] == 'upright' for q in geom),
                                         surfels=len(g['xyz']), point_nuisances=len(g['points']), length_m=float(g['weights'].sum()))
        print(d, h, out['r8'][f'{d}_{h}'], out['halves'][f'{d}_{h}'], flush=True)
# real-start comparison (piece count, length): real starts of 774 (Nov25), 759 (Dec8), 760 (Nov18)
REAL = dict(nov25=next((R / 'experiments').glob('758-*')) / 'outputs', dec8=next((R / 'experiments').glob('759-*')) / 'outputs', nov18=next((R / 'experiments').glob('760-*')) / 'outputs')
for d, p in REAL.items():
    for h in 'AB':
        f = p / f'start_{h}.npz'
        if f.exists():
            z = np.load(f); sim = np.load(E / f'outputs/start_{d}_{h}.npz')
            out['halves'][f'{d}_{h}']['real_start'] = dict(file=str(f.relative_to(R)), segments=int(len(np.unique(z['ids'][:, 0]))), surfels=int(len(z['xyz'])), length_m=float(z['weights'].sum()),
                                                          frames=int(len(z['timestamps_ms'])), same_frames=bool(np.array_equal(z['timestamps_ms'], sim['timestamps_ms'])))
            print(d, h, 'real', out['halves'][f'{d}_{h}']['real_start'])
(E / 'outputs/conversion763.json').write_text(json.dumps(out, indent=1, default=float))
