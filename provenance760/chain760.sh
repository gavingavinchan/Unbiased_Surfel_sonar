#!/bin/bash
# 760 GPU chain, one GPU process at a time: start check renders, 4 seed-0 arms (S7 order A pair, B pair), held-out, final check renders
cd "$(dirname "$0")/.."; PY=~/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python; O=outputs; A=outputs/arms
run() { L=$1; shift; scripts/gpujob.sh $L "$@" > logs/$L.log 2>&1 || { echo "$(date +%s) FAIL $L" >> logs/chain.log; exit 1; }; echo "$(date +%s) done $L" >> logs/chain.log; }
[ -f $O/checktime760_start.json ] || run checkstart $PY scripts/check760.py start $O/start760_A.npz $O/start760_B.npz
for a in "A TRUE" "A NOMOTION" "B TRUE" "B NOMOTION"; do set -- $a
  [ -f $A/arm_${1}_s0_${2}.json ] || run arm_${1}_${2} $PY scripts/arm760.py $1 $2
done
run predB $PY scripts/predict760.py B 8 AonB $O/start760_A.npz $A/final_A_s0_TRUE.npz $A/final_A_s0_NOMOTION.npz
run predA $PY scripts/predict760.py A 8 BonA $O/start760_B.npz $A/final_B_s0_TRUE.npz $A/final_B_s0_NOMOTION.npz
run checkfinal $PY scripts/check760.py final $A/final_A_s0_TRUE.npz $A/final_A_s0_NOMOTION.npz $A/final_B_s0_TRUE.npz $A/final_B_s0_NOMOTION.npz
echo "$(date +%s) chain complete" >> logs/chain.log
