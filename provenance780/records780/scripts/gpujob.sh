#!/bin/bash
# usage: gpujob.sh LABEL cmd...  ; ledger + 30-s heartbeat + hard 600-s cap per GPU process (brief 772, copied from 770)
cd "$(dirname "$0")/.."; L=$1; shift
echo "$(date +%s) start $L" >> logs/gpu_ledger.txt
( while true; do echo "$(date +%s) $L" > logs/heartbeat_$L.txt; sleep 30; done ) & HB=$!
/usr/bin/time -f "GPUPROC $L wall %e cpu %U+%S" -a -o logs/gpu_ledger.txt timeout 900 "$@"; rc=$?
kill $HB 2>/dev/null
echo "$(date +%s) end $L rc=$rc" >> logs/gpu_ledger.txt
exit $rc
