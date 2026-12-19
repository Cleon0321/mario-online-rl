#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MARIO_PORT="${MARIO_PORT:-8771}"
py="${MARIO_PY:-$HOME/mario-8gpu/.gate2b-env/bin/python}"
if [[ ! -x "$py" ]]; then
  if [[ -s "$HOME/mario-warp-r2/runs/gate2b.python" ]]; then
    read -r py < "$HOME/mario-warp-r2/runs/gate2b.python"
  else
    py=python3
  fi
fi
exec "$py" -B -u -m scripts.run_r3 "${1:-status}"
