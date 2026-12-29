import sys,json,numpy as np
from pathlib import Path
E=Path(__file__).resolve().parents[1]; rule=sys.argv[1]; P=E/f'outputs/{rule}'; base=json.loads((P/'post777.json').read_text()); arms=base['arms']; rows={}; ds=[]; dl=[]; dop=[]
for d in ('nov18','nov25'):
 key=f'{d}_B_MT'; a=json.loads((P/f'{d}/arms/arm_B_s0_MT.json').read_text()); f=dict(np.load(P/f'{d}/arms/final_B_s0_MT.npz')); st=dict(np.load(a['start']))
 valid=all(np.isfinite(v).all() for v in f.values() if v.dtype.kind in 'fci') and a['within_300'] and a['active_s']<=300 and a['final_profile']['frames']==a['N_k'] and np.isfinite(a['final_profile']['kkt']) and not a['denied']
 ratio=f['scale']/st['scale']; changed=np.any((ratio<.9)|(ratio>1.1),axis=1); ds.extend(changed.tolist())
 # exact pooled median requires raw update-1 vectors saved by observer
 raw=dict(np.load(P/f'{d}/arms/update1_B_MT.npz')); dl.extend(raw['scaling'].ravel()); dop.extend(raw['opacity'].ravel())
 path=[a['loss_start']]+[x['loss'] for x in a['refits']]
 if not a['refits'] or not a['final_profile'].get('is_pass_refit'): path.append(a['loss_final'])
 row=dict(valid=bool(valid),scale_changed_fraction=float(changed.mean()),update1=a['steps'][0]['groups780'],loss_path=path,last_two_profile_slope=path[-1]-path[-2] if len(path)>1 else None,strict_final=arms[key]['strict_final'],loss_start=a['loss_start'],loss_final=a['loss_final'],passes=a['passes'])
 row['O1']=bool(valid and row['strict_final']==12 and a['loss_final']<=a['loss_start']+1e-4); rows[key]=row
man=dict(changed_fraction=float(np.mean(ds)),update1_logscale_median=float(np.median(dl)),update1_logit_median=float(np.median(dop)))
man['passed']=man['changed_fraction']<=.2 and man['update1_logscale_median']<=.0125 and (rule=='S' or man['update1_logit_median']<=.005)
valid=all(x['valid'] for x in rows.values()); o1=all(x['O1'] for x in rows.values()); status='UNAVAILABLE' if not valid else 'UNREALIZED' if not man['passed'] else 'PASS' if o1 else 'O1-FAIL'
r=dict(rule=rule,status=status,selected=status=='PASS',per_arm=rows,manipulation=man,O1=o1)
(P/'gate780.json').write_text(json.dumps(r,indent=1)); print(json.dumps(r,indent=1))
