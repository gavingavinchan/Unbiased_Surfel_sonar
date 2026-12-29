#!/bin/bash
set -e
cd "$(dirname "$0")/.."
. ./bin_env.sh
while [ ! -f outputs/calib780_dec8.json ]; do
 if ! pgrep -f '[s]cripts/calib780.py' > /dev/null; then exit 2; fi
 sleep 5
done
python3 scripts/seal780.py
mkdir -p fork/provenance780
cp scripts/*.py scripts/*.sh configs/* outputs/calib780* outputs/regress780.json provenance/* fork/provenance780/
git -C fork add provenance780
git -C fork commit -m 'Seal 780 energy-median calibration, corrected gates and execution order'
git -C fork push
scripts/chain780.sh
if [ -f outputs/selected_rule.txt ]; then "$PY" -I scripts/rest780.py; fi
"$PY" -I scripts/finish780.py
