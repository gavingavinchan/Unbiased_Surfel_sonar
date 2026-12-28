#!/bin/bash
# 763 GPU chain, one GPU process at a time: six seed-0 TRUE arms (sealed order), then held-out (start + final of each half on the opposite half)
cd "$(dirname "$0")/.."; PY=~/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python
run() { L=$1; shift; scripts/gpujob.sh $L "$@" > logs/$L.log 2>&1 || { echo "$(date +%s) FAIL $L" >> logs/chain.log; exit 1; }; echo "$(date +%s) done $L" >> logs/chain.log; }
for dh in "nov25 A" "nov25 B" "dec8 A" "dec8 B" "nov18 A" "nov18 B"; do set -- $dh; export CFG763=$PWD/configs/fit763_$1.json
  [ -f outputs/$1/arms/arm_${2}_s0_TRUE.json ] || run arm_$1_$2 $PY scripts/arm763.py $1 $2 TRUE
done
for d in nov25 dec8 nov18; do export CFG763=$PWD/configs/fit763_$d.json; O=outputs/$d
  [ -f $O/heldout/predict763_AonB.json ] || run pred_${d}_B $PY scripts/predict763.py $d B 8 AonB $O/start763_A.npz $O/arms/final_A_s0_TRUE.npz
  [ -f $O/heldout/predict763_BonA.json ] || run pred_${d}_A $PY scripts/predict763.py $d A 8 BonA $O/start763_B.npz $O/arms/final_B_s0_TRUE.npz
done
echo "$(date +%s) chain complete" >> logs/chain.log
