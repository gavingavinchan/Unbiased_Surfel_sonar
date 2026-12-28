from pathlib import Path
import json,hashlib
E=Path.cwd(); old=next(E.parent.glob('777-*')); h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); s=json.loads((old/'configs/seal777.json').read_text()); checks={'seal777':h(old/'configs/seal777.json')==(old/'configs/seal777.sha256').read_text().strip()}
for k,v in s['inputs'].items():
 if k.startswith(('scripts/','configs/')): checks[k]=h(old/k)==v
assert [k for k,v in checks.items() if not v]==['scripts/figs777.py']
assert h(old/'scripts/figs777.py')==h(E/'fork/provenance777/figs777.py')
checks['core']=h(old/'fork/move2_fit/core771.py')==s['inputs']['core771_777']; assert checks['core']
files=list((old/'outputs').glob('calib777_*.json'))+list((old/'outputs').glob('*/arms/arm_*.json'))+[old/'outputs/post777.json']
(E/'provenance/inherited_hashes.json').write_text(json.dumps({'checks':checks,'exception':'figs777 matches final 52fee3f; modified after seal, visualization only','files':{str(p):h(p) for p in files}},indent=2))
p=E/'fork/move2_fit/core771.py'; p.write_text(p.read_text().replace("{'xyz', 'rotation', 'scaling'}, ge","{'xyz', 'rotation', 'scaling', 'opacity'}, ge"))
t=(old/'scripts/calib777.py').read_text().replace('calib777','calib780').replace("('xyz', 'rotation', 'scaling')","('scaling', 'opacity')")
t=t.replace("v = {n: float(np.quantile(np.concatenate(G[n]), .9)) for n in G}","""v = {}; energy_detail = {}
        for n in G:
            a = np.concatenate(G[n]); assert np.isfinite(a).all(), 'UNAVAILABLE nonfinite calibration'
            a = np.sort(a)[::-1].copy(); en = np.cumsum(a*a, dtype=np.float64)
            assert en[-1] > 0 and np.isfinite(en[-1]), 'UNAVAILABLE zero/invalid energy'
            ix = int(np.searchsorted(en, .5*en[-1])); v[n] = float(a[ix])
            energy_detail[n] = dict(total_energy=float(en[-1]), cutoff_index=ix, bearing_fraction=float((a>=a[ix]).mean()))
        out.setdefault('energy_detail', {})[f'{fs}_{h}'] = energy_detail""")
(E/'scripts/calib780.py').write_text(t)
