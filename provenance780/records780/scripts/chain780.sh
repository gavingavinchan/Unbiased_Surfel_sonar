#!/bin/bash
set -e
cd "$(dirname "$0")/.."
. ./bin_env.sh
for rule in S SO; do
 for d in nov18 nov25; do
  scripts/gpujob.sh arm_${rule}_${d}_B_MT "$PY" -B scripts/arm780.py "$d" B MT "$rule" > logs/arm_${rule}_${d}_B_MT.log 2>&1
  "$PY" -I scripts/post780base.py "$rule" > logs/post_${rule}_${d}.log 2>&1
  echo "Completed $rule $d MT; saved arm and scoring records." >> RESULTS.md
 done
 "$PY" -I scripts/judge780.py "$rule" > logs/gate_${rule}.log 2>&1
 if "$PY" -c "import json; assert json.load(open('outputs/$rule/gate780.json'))['selected']"; then
  echo "$rule" > outputs/selected_rule.txt
  break
 fi
done
