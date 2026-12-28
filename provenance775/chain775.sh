#!/bin/bash
# 775 GPU chain, one GPU process at a time: regression, builds (G1/G2), then the sealed arm order.
cd "$(dirname "$0")/.."; . ./bin_env.sh
run() { L=$1; shift; scripts/gpujob.sh $L "$@" > logs/$L.log 2>&1 || { echo "$(date +%s) FAIL $L" >> logs/chain.log; exit 1; }; echo "$(date +%s) done $L" >> logs/chain.log; }
[ -f outputs/regress775.json ] || run regress $PY -B scripts/regress775.py
for d in nov25 dec8; do [ -f outputs/$d/build775.json ] || CFG763=$PWD/configs/fit775_${d}_X_truth.json run build_$d $PY -B scripts/build775.py $d; done
for a in nov18_B_MS nov18_B_MT nov18_B_XT nov25_B_MS nov25_B_MT nov25_B_XT dec8_A_MS dec8_B_MS nov18_A_MS nov25_A_MS; do
  IFS=_ read d h k <<< "$a"; [ -f outputs/drop_$a ] && { echo "$(date +%s) dropped $a" >> logs/chain.log; continue; }
  [ -f outputs/$d/arms/arm_${h}_s0_${k}.json ] || run arm_$a $PY -B scripts/arm775.py $d $h $k
done
echo "$(date +%s) chain complete" >> logs/chain.log
