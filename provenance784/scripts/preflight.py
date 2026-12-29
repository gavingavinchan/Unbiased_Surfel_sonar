import pathlib,hashlib,json,subprocess
E=pathlib.Path(__file__).resolve().parents[1]; R=E.parents[1]; X=R/'experiments/780-calm-size-steps-on-the-twin-truth-starts-last-optimizer-fix'
hash=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks={}
for fn in ('move2_fit/core771.py','gaussian_renderer/__init__.py','gaussian_renderer/ray_depth_layers.py','gaussian_renderer/move2_points771.py'):
 actual=hash(E/'fork'/fn); original=subprocess.check_output(['git','-C',str(X/'fork'),'show','0f17e2b5b1ff0e4295e4441cd826853a09584c72:'+fn]); assert actual==hashlib.sha256(original).hexdigest(); checks[fn]=actual
assert hash(E/'configs/PROTOCOL.original.md')=='867b7fa177b6e133cc8b3b53f2e2b435daf8640e477e5080bfd306d7f1408a15'
assert hash(E/'configs/REVIEW.binding.md')=='3e692c4853f86008c6b98008be3742e4b6af1e47cbe1cf0e6da50e7978355610'
assert hash(E/'configs/fit780_nov18_MT_S.json')==hash(X/'configs/fit780_nov18_MT_S.json')
paths=[X/'configs/seal777.json',E/'configs/fit780_nov18_MT_S.json',R/'experiments/775-matched-law-twin-does-the-free-surfel-fit-hold-its-own-cube/outputs/nov18/mt_start_B.npz',X/'outputs/S/nov18/arms/update1_B_MT.npz']
C=json.loads((paths[1]).read_text());paths += [pathlib.Path(C['starts']['B']),pathlib.Path(C['treated_target']['B']),pathlib.Path(C['poses_csv']),pathlib.Path(C['frame_json'])]
checks.update({str(p):hash(p) for p in paths})
(E/'provenance/preflight.json').write_text(json.dumps(checks,indent=2))
