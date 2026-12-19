#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
export MARIO_PORT="${MARIO_PORT:-8769}" MARIO_ENTRY=warp.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == setup ]]; then
    if [[ -z "${MARIO_PY:-}" && ! -s runs/gate2b.python && -x "$HOME/mario-8gpu/.gate2b-env/bin/python" ]]; then
        export MARIO_PY="$HOME/mario-8gpu/.gate2b-env/bin/python"
    fi
    exec bash gate2b.sh setup
fi
py="${MARIO_PY:-}"
if [[ -z "$py" && -s runs/gate2b.python ]]; then
    read -r py < runs/gate2b.python
fi
if [[ "${1:-}" == train || "${1:-}" == smoke ]]; then
    if [[ -z "$py" || ! -x "$py" ]]; then
        echo '请先运行 bash warp.sh setup' >&2
        exit 1
    fi
fi
exec "${py:-python3}" -B -u scripts/run_warp.py "$@"
