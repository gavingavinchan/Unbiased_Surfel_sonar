import json,re,subprocess,datetime
from pathlib import Path
E=Path(__file__).resolve().parents[1]; old=next(E.parent.glob('777-*')); x775=next(E.parent.glob('775-*')); s=json.loads((E/'configs/seal777.json').read_text())
ledger=(E/'logs/gpu_ledger.txt').read_text(); gpu=sum(float(x) for x in re.findall(r'GPUPROC \S+ wall ([\d.]+)',ledger)); cpu=sum(float(a)+float(b) for a,b in re.findall(r'cpu ([\d.]+)\+([\d.]+)',ledger))
dec=json.loads((E/'outputs/decision780.json').read_text()) if (E/'outputs/decision780.json').exists() else dict(branch='pending',selected_rule=None)
complete=dec['branch'] in ('OPT-FAIL-2','UNREALIZED','UNAVAILABLE','HOLD','LAW','GO-REAL','OPT-FAIL')
rows=[]; details=[]; peak=0
for p in sorted((E/'outputs').glob('*/*/arms/arm_*.json')):
 a=json.loads(p.read_text()); rule=p.parts[-4]; d=a['dive']; k=a['arm']; h=a['half']; peak=max(peak,a['peak_vram']); gatep=E/f'outputs/{rule}/gate780.json'; gate=json.loads(gatep.read_text()) if gatep.exists() else None
 scorep=E/f'outputs/{rule}/{d}/score777_{k}_{h}.json'; strict='pending'
 if scorep.exists():
  z=json.loads(scorep.read_text()); strict=z['final']['readout']['active']['strict_historical_lib744_10mm_2deg']['found']
 rows.append(f"|{rule} {d} {h} {k}|{strict}|{a['loss_start']:.8f}|{a['loss_final']:.8f}|{a['loss_final']-a['loss_start']:+.8f}|{a['passes']:.2f}|{a['active_s']:.1f}|{a['within_300']}|")
 if gate and f'{d}_{h}_{k}' in gate['per_arm']:
  r=gate['per_arm'][f'{d}_{h}_{k}'];details.append(f"### {rule} {d} {h} {k}\nScale changed >10%: {r['scale_changed_fraction']:.2%}. Valid: {r['valid']}; O1: {r['O1']}. Loss path: {r['loss_path']}. Final-profile change from previous profile: {r['last_two_profile_slope']}. See outputs/diagnostics780.json for the last-two-complete-pass slope (unavailable with fewer than two passes), full scale ratios and opacity changes.\n")
wall=(datetime.datetime.now().timestamp()-(E/'.attempt_started').stat().st_mtime)/3600
text=f'''# 780 — Calm size steps on the twin
Status: {'complete' if complete else 'in progress'}        Worker: codex   Wall time: {int(wall)}:{int(wall%1*60):02d}

Decision changed: {dec['branch']}; selected rule: {dec['selected_rule'] or 'none'}. 781 remains closed unless the complete GO-REAL branch is reached. Failure concerns only these tested epsilon variants under this provision, not every free-surfel optimizer.

## Pre-flight
Applied every independent-review correction before arms: manipulation success AND valid O1 required; four MS and six XS cells retained, XT dropped first; finite arrays, final NNLS and 300-s provision enforced; float64 energy with nonfinite/zero-energy calibration rejected; per-arm nonzero/high-energy step readouts retained. 24 inherited xyz/rotation epsilon values remain unchanged. Size steps are a candidate cause. No newer data or adopted physical value changes these twin inputs. Read 763 REVIEW; 775 and 777 had no REVIEW.md at startup. The supplied opposite-backend plan review is binding.

## Summary
This is simulation only, with matched-law truth starts explicitly an inverse crime.
Tested energy-median scale epsilon (S), followed by scale-plus-opacity epsilon (SO) only if needed.
All twelve mapper-start calibrations were finite and positive-energy; no truth or held-out calibration.
Regression reproduces 777 Nov18 B's first two updates exactly without the new entries.
The historical S no-motion path keeps geometry_eps absent, preserving guard behavior as well as optimizer defaults.
The current decision is {dec['branch']}; a selected rule is {dec['selected_rule'] or 'not established'}.
Real 0/12 and accepted surfaces remain unchanged.

## Setup
Method: Yang et al., Unbiased Surfel, https://arxiv.org/abs/2503.06587; sonar fork https://github.com/gavingavinchan/Unbiased_Surfel_sonar.
Branch exp/780-calm-size-steps from 52fee3f. Core commit ffb4a17; pre-arm seal/source commit 0f17e2b. Fork CI green on ffb4a17, run 52411673441.
Read-only interpreter: experiments/024c-conservative-adaptive-quota-policy/.venv-surfel. Actual versions: { (E/'provenance/versions.txt').read_text().strip() }.
```
{(E/'provenance/run_meta.txt').read_text().strip()}
```
Seal: configs/seal777.json (shared name for inherited scorer), SHA256 {(E/'configs/seal780.sha256').read_text().strip()}.
All scientific inherited configs/scripts/core match seal777. The figure script differs from that seal but matches final 52fee3f exactly; this is recorded, not silently rewritten. All historical record hashes: provenance/inherited_hashes.json.
Resources: one GPU process at a time, one library thread, one CPU worker. GPU gradients are validated by exact historical-update regression; float64 energy reduction runs on CPU. No CPU pool is needed for the sequential minibatch fit. Native worker cgroup is the existing memory-managed service; no controller was invoked. Peak observed torch allocation {peak/2**30:.3f} GiB. Host RAM began at 56 GiB available; GPU began at 164 MiB used. No pressure interruption observed.

## What was run
Scripts and exact command sequence are below. Calibration, regression and every arm are logged in logs/gpu_ledger.txt; cumulative GPU-process wall {gpu:.2f} s of 4800, driver CPU {cpu:.2f} s of 7200 plus separately reported readout CPU. Each arm checkpoints atomically every update; desktop guards check 4 GiB available and manual pause. Losses are final full strided-TRAIN NNLS profiles, with the identical starting loss as O1 comparator.

## Results
|Rule / cell|strict final|truth loss|final loss|excess|passes|active s|within 300|
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Main picture: figs/780_loss_excess.png. Four-view truth/start/final pictures: figs/780_*_fourview.png; inherited display shows patch centres, while exported actual quads and skin metrics are in outputs/<rule>/meshes and score777_*.json.
Complete reused 775/763 comparisons, strict/30-mm sets, lost/convertible pipes, displacement, overlap and skin distances: outputs/<rule>/post777.json. 777 MT comparison is separately shown in the loss panel and historical outputs/post777.json. Step deciles, zero-gradient fractions, nonzero and energy-bearing quantiles for scales/opacity are in each arm record; xyz rank deciles remain inherited. Scale changed fraction and per-pass loss path/slope are below. The slope is informational only, final O1 remains unchanged.

{chr(10).join(details)}

## Failures and dead ends
Source verification initially stopped at the post-seal figure-script mismatch; final-commit parity resolved it without changing scientific input. A shell regression launch before script creation exited at 0 GPU-s; the completed regression took 8.92 s. Calibration output initially carried inherited p90 wording; explicit metadata corrections identify the actual energy-median calculation without changing any values. These are reporting/setup issues, not scientific failures.

## Next steps (ranked)
1. {'781 stays closed; carry these tested variants and step evidence to the 3 January constrained-representation versus stop decision.' if complete and not dec['selected_rule'] else 'Finish the sealed decision; do not infer missing cells or open 781 early.'}
2. Direct step caps/trust regions and frozen size/opacity are competing future approaches, not authorized extras here.

## Reproduce
From a clean experiment copy, use the read-only datasets and 52fee3f fork, apply the recorded core patch, then:
```bash
. ./bin_env.sh
scripts/gpujob.sh regression "$PY" -B scripts/regress780.py
for d in nov18 nov25 dec8; do scripts/gpujob.sh calib_$d "$PY" -B scripts/calib780.py "$d"; done
python3 scripts/seal780.py
scripts/chain780.sh
# Only with selected_rule.txt: "$PY" -I scripts/rest780.py
"$PY" -I scripts/finish780.py
"$PY" -I scripts/report780.py
```
Every metric is reproduced by post780base.py <S|SO>, judge780.py <S|SO>, or finish780.py, using the saved arm arrays. Never rerun 775/777/763 arms. No reference import occurs in fitting (denied paths recorded per arm).

## Questions for Gavin
None.
'''
(E/'RESULTS.md').write_text(text)
(E/'run.json').write_text(json.dumps(dict(harness_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=E).decode().strip(),fork_branch='exp/780-calm-size-steps',fork_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=E/'fork').decode().strip(),dataset_versions=['775 matched twin immutable outputs','763 twin immutable outputs','camera_model_v2','cube_frame_three_dives_v1'],config_path=str(E/'configs/seal777.json'),metrics=dict(decision=dec,gpu_process_s=gpu,cpu_driver_s=cpu,peak_vram=peak)),indent=2))
