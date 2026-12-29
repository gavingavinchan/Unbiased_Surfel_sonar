# Run required cells only after selected rule, preserving the corrected shrink ladder.
import json,re,subprocess,os
from pathlib import Path
E=Path(__file__).resolve().parents[1]; rule=(E/'outputs/selected_rule.txt').read_text().strip(); py=os.environ['PY']
required=['nov18_B_XS','nov25_B_XS','dec8_A_XS','dec8_B_XS','nov18_A_XS','nov25_A_XS','nov18_B_MS','nov25_B_MS','dec8_A_MS','dec8_B_MS']
optional=['nov18_B_XT','nov25_B_XT']
def spent(): return sum(float(v) for v in re.findall(r'GPUPROC \S+ wall ([\d.]+)',(E/'logs/gpu_ledger.txt').read_text()))
# 300 s provision plus process startup margin from the selected MT records; reserve closure.
c=max(310.,max(json.loads((E/f'outputs/{rule}/{d}/arms/arm_B_s0_MT.json').read_text())['process_s']+5 for d in ('nov18','nov25')))
if spent()+c*len(required)+100>4800:
 (E/'outputs/PAUSED.json').write_text(json.dumps(dict(reason='required ten cells cannot fit',spent=spent(),forecast_per_arm=c))); raise SystemExit(0)
for idx,a in enumerate(required+optional):
 if spent()+c+100>4800: break
 d,h,k=a.split('_'); subprocess.run([str(E/'scripts/gpujob.sh'),f'arm_{rule}_{a}',py,'-B',str(E/'scripts/arm780.py'),d,h,k,rule],check=True,stdout=(E/f'logs/arm_{rule}_{a}.log').open('w'),stderr=subprocess.STDOUT)
 subprocess.run([py,'-I',str(E/'scripts/post780base.py'),rule],check=True,stdout=(E/f'logs/post_{rule}_{a}.log').open('w'),stderr=subprocess.STDOUT)
 with (E/'RESULTS.md').open('a') as f:f.write(f'\nCompleted selected-rule {rule} {a}.\n')
