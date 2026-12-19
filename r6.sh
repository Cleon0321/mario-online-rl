#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1
exec "$(cat runs/gate2b.python)" -u -m scripts.run_r6 "$@"
