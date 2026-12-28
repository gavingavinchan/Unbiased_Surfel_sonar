from pathlib import Path
import json,numpy as np
E=Path(__file__).resolve().parents[1];R=E.parents[1]
a=np.load(E/'outputs/fixture_cpu.npy');b=np.load(E/'outputs/fixture_cuda.npy');rel=float(np.linalg.norm(a-b)/np.linalg.norm(a));mx=float(abs(a-b).max())
r=json.loads((E/'outputs/start_readout.json').read_text());s=json.loads((R/'data/echo_peak_move2_handoff_v2/evaluation/starts.json').read_text())['starts']['nov25']
for h in 'AB':
 assert r[h]['strict_historical_lib744_tier']['found_pipes']==s[h]['v2']['t10_pipes']
 assert r[h]['published30']['found_pipes']==s[h]['v2']['t30_pipes']
out=dict(cpu_gpu_relative_L2=rel,cpu_gpu_max_abs=mx,start_found_set_parity=True);(E/'outputs/compare_setup.json').write_text(json.dumps(out,indent=2));print(out)
