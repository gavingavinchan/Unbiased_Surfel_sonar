#!/bin/bash
cd "$(dirname "$0")/.."; . bin_env.sh
for x in "twin nov25" "twin nov18" "real dec8" "real nov18" "real nov25"; do set -- $x; bash scripts/gpujob.sh ${1}_$2 $PY scripts/prof776.py $1 $2 >> logs/prof_${1}_$2.log 2>&1 || echo FAIL $x >> logs/chain.txt; done
echo done >> logs/chain.txt
