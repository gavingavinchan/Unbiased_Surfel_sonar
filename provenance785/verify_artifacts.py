from common import *
import subprocess
checks={}
for seal in ('pilot_seal','target_gate_seal'):
 p=E/f'provenance/{seal}.json';checks[seal]=sha(p)
# The diagnostic-free renderer source remains read-only and byte-identical to 783's pin.
checks['base_renderer_sha256']=sha(OLD/'fork/gaussian_renderer/__init__.py');assert checks['base_renderer_sha256']=='1315f9480c981ab9030120a0b269a3f9e0801027fcae5739c44b1a1614e02f2f'
checks['baseline_fork_commit']=subprocess.check_output(['git','-C',str(OLD/'fork'),'rev-parse','HEAD'],text=True).strip()
checks['contribution_files']={str(p.relative_to(E)):sha(p) for p in sorted((E/'outputs/contributions').glob('*/*.npz'))}
checks['prediction_width_seal_sha256']=sha(E/'outputs/prediction_width_seal.json')
checks['manual_pause_paths_exist']=[str(p) for p in (R/'.paused',R/'queue/.paused') if p.exists()]
dump(E/'provenance/final_artifact_manifest.json',checks)
