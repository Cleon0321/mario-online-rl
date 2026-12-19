#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(hostname -s)" = lyg0326 || { echo 'R4 训练目标为 lyg0326'; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
mode=${1:-status}
if [[ "$mode" == setup || "$mode" == start || "$mode" == smoke ]]; then
  bash scripts/r4_setup.sh
  if [[ "$mode" == setup ]]; then exit 0; fi
fi
py="$HOME/mario-r4-env/.gate2b-env/bin/python"
if [[ "$mode" == status || "$mode" == web ]]; then py=python3; fi
exec "$py" -u -B -m scripts.run_r4 "$mode"
