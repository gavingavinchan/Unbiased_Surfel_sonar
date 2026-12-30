"""CPU-only reproduction of the mandatory truth-gate readout and phone chart."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
E=Path(__file__).resolve().parents[1];O=E/'outputs'
v=json.loads((O/'hard_truth_gate800.json').read_text());g=np.load(O/'hard_truth_gradient800.npz')['xyz']
assert float(np.linalg.norm(g))==v['gradient_norm']
assert int((g!=0).sum())==v['gradient_nonzero_coordinates']
assert not v['hard_truth_exact_zero'] and len(v['rows'])==61
z=np.load(O/'hard_truth_target800.npz');assert z['target'].dtype==np.float32
assert float(np.square(z['target'].astype(float)).sum())==v['energy']
assert np.array_equal(g,np.load(O/'truth_checkpoint.npz')['gradient_sum'])
frames=np.array([r['frame'] for r in v['rows']]);grad=np.array([r['gradient_norm'] for r in v['rows']])
plt.rcParams.update({'font.size':13})
fig,ax=plt.subplots(figsize=(9,6));ax.bar(frames,grad*1e10,color='#d97732')
ax.set(xlabel='Simulated sonar frame (61 fixed training views)',ylabel='XYZ gradient norm × 10¹⁰',title='Truth check stops the geometry comparison')
ax.axhline(0,color='#1666aa',lw=3,label='Required exact zero');ax.legend(loc='upper right')
fig.text(.13,.015,f"Full-batch norm: {v['gradient_norm']:.3g} (required: 0)\nNo geometry steps; soft rule remains untested.",fontsize=13)
fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(E/'figs/truth_gate800.png',dpi=120);plt.close(fig)
caption='This chart checks simulated sonar images of the unchanged true PVC cube. Orange bars show the nonzero position gradient in each view; blue marks the required exact zero. A valid exact-truth control would have every bar at zero. Saving the double-precision predictions as single-precision targets leaves tiny rounding errors, so the mandatory control stops this comparison before any geometry step.'
(E/'figs/captions.json').write_text(json.dumps({'truth_gate800.png':caption},indent=2))
assert len(caption)<600 and (E/'figs/truth_gate800.png').stat().st_size<2_000_000
out=dict(status='passed',checks=['61-frame coverage','float32 target dtype','target energy exact reproduction','full gradient norm/nonzero count','atomic checkpoint gradient identity'],scientific_result=v['status'])
(O/'report_checks800.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
