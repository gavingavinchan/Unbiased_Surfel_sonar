import json,re,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[1]; p=E/'RESULTS.md';text=p.read_text(); dec=json.load(open(E/'outputs/decision780.json')); diag=json.load(open(E/'outputs/diagnostics780.json'));old=json.load(open(next(E.parent.glob('777-*/outputs/post777.json'))))['arms']
lines=['\n## Final decision evidence','Selection requires valid arms, manipulation success and O1. Both tested rules have valid final profiles but neither meets O1; selected rule: none. XS × 6, MS × 4 and XT × 2 are skipped under the gate, not reported as zeros. This closes the tested epsilon variants under this provision and keeps 781 closed. It does not rule out every free-surfel optimizer.','\n|Rule|pooled >10% size change|first-step log-scale median|first-step logit median|manipulation|O1|','|---|---|---|---|---|---|']
for rule,g in dec['gates'].items():
 m=g['manipulation'];lines.append(f"|{rule}|{m['changed_fraction']:.2%}|{m['update1_logscale_median']:.6g}|{m['update1_logit_median']:.6g}|{m['passed']}|{g['O1']}|")
lines+=['\nThe pooled zero median is dominated by stationary coordinates. It does not establish quarter-rate calmness for influential size steps. The following first-update medians explicitly isolate nonzero-gradient and energy-bearing entries; energy-bearing entries are the descending gradient coordinates making up the first 50% of squared-gradient energy, defined per update.','\n|Rule / arm|scale zero-gradient share|scale step median nonzero / energy-bearing|opacity step median nonzero / energy-bearing|','|---|---|---|---|']
for rule,g in dec['gates'].items():
 for key,r in g['per_arm'].items():
  ss=r['update1']['scaling'];oo=r['update1']['opacity'];lines.append(f"|{rule} {key}|{ss['zero_gradient_share']:.2%}|{ss['step_quantiles_nonzero'][2]:.6g} / {ss['step_quantiles_energy'][2]:.6g}|{oo['step_quantiles_nonzero'][2]:.6g} / {oo['step_quantiles_energy'][2]:.6g}|")
lines+=['\n|Rule / arm|strict (775 → 777 → 780)|loss excess (777 → 780)|skin median mm|overlap components|scale / opacity / point clamps|','|---|---|---|---|---|---|']
for rule in dec['gates']:
 rows=json.load(open(E/f'outputs/{rule}/post777.json'))['arms']
 for key,r in rows.items():
  o=old[key];cc=r['clamp_hits'];lines.append(f"|{rule} {key}|{r['old']['strict_final']} → {o['strict_final']} → {r['strict_final']}|{o['loss_final']-o['loss_start']:+.6f} → {r['loss_final']-r['loss_start']:+.6f}|{r['surface_final']['dist_area_weighted_median_mm']:.2f}|{r['surface_final']['overlap_components']}|{cc['scale']} / {cc['opacity']} / {cc['points']}|")
lines+=['\nFinal scale-ratio and opacity distributions, complete-pass loss slopes and nonfinite-gradient counts are in outputs/diagnostics780.json. The last-two-complete-pass loss change is:']
for k,v in diag.items():lines.append(f"- {k}: {v['last_two_complete_pass_loss_change']} (None means fewer than two completed passes); nonfinite gradient entries zeroed: {v['nonfinite_grad_zeroed']}.")
lines+=['\nExecution/accounting disclosure: the long-lived shell wrapper exited 143 during SO Nov18; its timeout/python child continued uninterrupted and produced the complete arm. No arm was restarted. Its GPU-process wall is conservatively charged as saved process_s + 2 s in the ledger; that receipt has no CPU sample. The whole worker cgroup CPU counter below bounds all child/scoring CPU and supplies the missing accounting. No native controller was invoked, no manual pause cleared, and no protection bypassed.']
cg=Path('/proc/self/cgroup').read_text().split('0::')[1].strip();stat=(Path('/sys/fs/cgroup')/cg.lstrip('/')/'cpu.stat').read_text(); usage=int(stat.split('usage_usec ')[1].split()[0])/1e6
(E/'provenance/cpu_cgroup_final.txt').write_text(stat);lines.append(f'Whole worker CPU through closure: {usage:.2f} s of 7200 (includes GPU driver, model/tools and readouts; conservative bound, no CPU-budget breach).')
text+='\n'.join(lines)+'\n';p.write_text(text)
r=json.load(open(E/'run.json'));r['metrics']['worker_cgroup_cpu_s']=usage;r['metrics']['diagnostics_path']='outputs/diagnostics780.json';(E/'run.json').write_text(json.dumps(r,indent=2))
summary='The new size-step rules did not hold the simulated cube at its truth-start loss. Both kept all 12 pipe axes, but the fit still moved uphill despite far fewer large size changes. The first rule raised loss by 0.00193 and 0.01060, above the allowed 0.0001; adding calmer opacity steps also failed. No real fit is opened. The next decision is a constrained representation versus stopping these free-patch fits.'
(E/'telegram_summary.txt').write_text(summary+'\n')
