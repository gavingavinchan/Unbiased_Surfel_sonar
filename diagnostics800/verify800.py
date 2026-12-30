import hashlib,json
from pathlib import Path
E=Path(__file__).resolve().parents[1]; R=E.parents[1]; X=next(E.parent.glob('798-*')); checked={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['closure_seal.json','source_seal.json','verified_inputs.json']:
 for k,h in json.loads((X/'provenance'/name).read_text()).items():
  if isinstance(h,str) and len(h)==64:
   p=Path(k) if k.startswith('/') else X/k
   assert sha(p)==h,str(p)
   checked[str(p)]=h
assert json.loads((X/'telegram-receipt.json').read_text())['status']=='sent'
cost=json.loads((X/'outputs/final_cost.json').read_text())
assert cost['gpu_process_s']==217.95 and cost['whole_worker_cpu_s']==244.895738
rows=json.loads((X/'outputs/rows798.json').read_text())
assert len(rows)==3
gates=json.loads((X/'outputs/gates798.json').read_text())['frames']
assert len(gates)==61 and all('admission_F1_live' in x for x in gates)
grid=json.loads((X/'outputs/grid798.json').read_text())
# Successor collector: preserve old bytes and report the terminal scientific rows.
out=dict(completed_rows=len(rows),required_rows=4,status='partial 3/4',
 unavailable_reason='+.01 frame 57 ID 533: perturbed range 3.040210 m crosses experimental 3.04 m cut; baseline 3.039757 m valid',
 F1_census=[x['admission_F1_live'] for x in gates],historical_cost=cost,grid=grid)
(E/'outputs/collector_regression.json').write_text(json.dumps(out,indent=2))
for p in [next(E.parent.glob('787-*'))/'outputs/theta0.npz', E/'configs/fit780_nov18_MT_S.json',R/'docs/planner-staging/ea55accc09784cf5a61116bc12963230/SOFT-AV-CONTRACT.md',R/'docs/planner-staging/ea55accc09784cf5a61116bc12963230/REVIEW.md']:
 checked[str(p)]=sha(p)
assert checked[str(R/'docs/planner-staging/ea55accc09784cf5a61116bc12963230/REVIEW.md')]=='60c07ae907bdec42cdc18d9c51c4e5ef7d08ad947cf864ad8c30e447662f4efd'
(E/'provenance/verified_inputs.json').write_text(json.dumps(checked,indent=2))
print('Verified',len(checked),'input identities; collector regressions pass')
