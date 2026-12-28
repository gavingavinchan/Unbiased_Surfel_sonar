"""760 step 6 (informative, evaluation-side): per pipe, start->final segment-centroid displacement along the half's mean TRAIN viewing
direction (sonar->centroid unit vector averaged over the strided TRAIN frames); negative = toward the sonar. Beside 772 S3 (+8.6/+8.5 mm)."""
import json, csv, sys, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(E / 'scripts')); import eval771 as EV
C = json.loads((E / 'configs/fit760.json').read_text()); S = np.array(json.loads(Path(C['frame_json']).read_text())['dives'][C['dive']][C['frame_key']])
rows = {int(r['timestamp_ms']): r for r in csv.DictReader(open(C['poses_csv']))}   # 760: Nov18 poses.csv carries timestamp_ms
k = json.loads((E / 'configs/seal760.json').read_text())['k']; out = {}
for h in 'AB':
    g0 = EV.load_map(E / f'outputs/start760_{h}.npz'); ts = np.load(E / f'outputs/start760_{h}.npz')['timestamps_ms']
    pos = np.array([(S @ np.array([[float(rows[int(t)][f'T{i}{j}']) for j in range(4)] for i in range(4)]))[:3, 3] for t in ts])
    out[h] = {}
    for kind in ('TRUE', 'NOMOTION'):
        g = EV.load_map(E / f'outputs/arms/final_{h}_s0_{kind}.npz'); per = {}
        for sid in sorted(set(g0['ids'][:, 0].tolist())):
            m = g0['ids'][:, 0] == sid; c0 = g0['xyz'][m].mean(0); c1 = g['xyz'][m].mean(0)
            u = c0 - pos; u /= np.linalg.norm(u, axis=1, keepdims=True); u = u.mean(0); u /= np.linalg.norm(u)
            dist = [np.linalg.norm(np.cross(c0 - a, (b - a) / np.linalg.norm(b - a))) for _, _, a, b in EV.PT.PIPES]
            per.setdefault(EV.PT_NAMES[int(np.argmin(dist))], []).append(dict(segment=sid, along_view_mm=float((c1 - c0) @ u * 1e3), total_mm=float(np.linalg.norm(c1 - c0) * 1e3)))
        out[h][kind] = {p: dict(segments=len(v), median_along_view_mm=float(np.median([x['along_view_mm'] for x in v])), median_total_mm=float(np.median([x['total_mm'] for x in v])), rows=v) for p, v in per.items()}
out['s3_772_near_skin_offset_mm_nov25_only'] = dict(A=8.6, B=8.5); out['sign'] = 'negative along_view = toward the sonar'
(E / 'outputs/step6_760.json').write_text(json.dumps(out, indent=1))
for h in 'AB': print(h, {p: (v['segments'], round(v['median_along_view_mm'], 2), round(v['median_total_mm'], 2)) for p, v in out[h]['TRUE'].items()})
