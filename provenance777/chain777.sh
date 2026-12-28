#!/bin/bash
# 777 GPU chain, one GPU process at a time, sealed order; gate (manipulation + O1) after the two MT arms; shrink ladder measured there.
cd "$(dirname "$0")/.."; . ./bin_env.sh
run() { L=$1; shift; scripts/gpujob.sh $L "$@" > logs/$L.log 2>&1 || { echo "$(date +%s) FAIL $L" >> logs/chain.log; exit 1; }; echo "$(date +%s) done $L" >> logs/chain.log; }
arm() { IFS=_ read d h k <<< "$1"; [ -f outputs/drop_$1 ] && { echo "$(date +%s) dropped $1" >> logs/chain.log; return; }
        [ -f outputs/$d/arms/arm_${h}_s0_${k}.json ] || run arm_$1 $PY -B scripts/arm777.py $d $h $k; $PY -I scripts/post777.py > logs/post_after_$1.log 2>&1; }
for a in nov18_B_MT nov25_B_MT; do arm $a; done
$PY -I scripts/post777.py gate > logs/gate.log 2>&1; rc=$?
if [ $rc -ne 0 ]; then echo "$(date +%s) gate stop rc=$rc (3 = O1 fail -> OPT-FAIL, rest skipped; 4 = manipulation fail -> diagnose)" >> logs/chain.log; exit 0; fi
python3 - <<'PY'
import re; L = open('logs/gpu_ledger.txt').read(); w = {m[0]: float(m[1]) for m in re.findall(r'GPUPROC (\S+) wall ([\d.]+)', L)}
spent = sum(w.values()); c = max(w['arm_nov18_B_MT'], w['arm_nov25_B_MT']); rest = 12; drops = []
for a in ['nov25_B_XT', 'nov18_B_XT', 'nov25_B_MS', 'nov18_B_MS']:
    if spent + c * rest <= 4450: break
    drops.append(a); rest -= 1; open(f'outputs/drop_{a}', 'w').write('shrink ladder\n')
open('logs/chain.log', 'a').write(f'shrink ladder: spent {spent:.0f} c {c:.0f} remaining {rest} drops {drops}\n')
PY
for a in nov18_B_XS nov25_B_XS dec8_A_XS dec8_B_XS nov18_A_XS nov25_A_XS nov18_B_MS nov25_B_MS dec8_A_MS dec8_B_MS nov18_B_XT nov25_B_XT; do arm $a; done
echo "$(date +%s) chain complete" >> logs/chain.log
