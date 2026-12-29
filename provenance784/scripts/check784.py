import pathlib,json,hashlib,numpy as np
E=pathlib.Path(__file__).resolve().parents[1];O=E/'outputs';load=lambda n:json.loads((O/n).read_text())
G=np.load(O/'gradients.npz');I=load('inputs.json');D=load('decision.json');R=load('realized.json');F=load('finite_difference.json')
assert all(a.shape[0]==61 and np.isfinite(a).all() for a in G.values())
assert len(I['batches'])==16 and len(I['batches'][-1])==1
for n,a in G.items():
 g=a.sum(0);b=np.stack([a[j].sum(0)*61/len(j) for j in I['batches']]);v=np.tensordot(I['weights'],b,1)
 assert np.max(abs(v-g))<=1e-6
assert D['labels']==['STEP-RISK'] and R['full']['delta']>D['tau'] and R['b1']['delta']>D['tau']
assert not F['joint']['valid'] and load('availability.json')['original_point_direction_zero']
assert max(v['maxabs'] for v in load('reproduction.json').values())<=1e-6
S=json.loads((E/'provenance/seal.json').read_text())
for p,v in S.items():
 if p=='fork_commit':continue
 assert hashlib.sha256((E/p).read_bytes()).hexdigest()==v,p
assert (E/'figs/784_realized_loss.png').stat().st_size<2_000_000
captions=json.loads((E/'figs/captions.json').read_text());assert all(len(v)<=600 for v in captions.values())
assert len((E/'telegram_summary.txt').read_text())<1000
print('PASS: inputs, finite gradients, aggregation, labels, reproduction, availability qualification, pre-science seal, picture/caption sizes')
