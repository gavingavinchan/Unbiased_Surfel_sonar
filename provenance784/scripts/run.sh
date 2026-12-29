#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.mplconfig"
/usr/bin/time -f 'process_wall_s %e cpu_user_s %U cpu_sys_s %S exit %x' -o logs/cost_external.txt timeout 295 /home/gavin/sonar-recon/experiments/024c-conservative-adaptive-quota-policy/.venv-surfel/bin/python -B scripts/audit784.py
