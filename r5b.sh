#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(hostname -s)" = lyg0326 || { echo '目标机应为 lyg0326'; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
mode=${1:-status}
py="$HOME/mario-r4-env/.gate2b-env/bin/python"
case "$mode" in
 status|web) py=python3 ;;
 start|resume|smoke)
   if ! test -x "$py"; then bash scripts/r4_setup.sh; fi
   "$py" -c 'import torch,cv2,gym_super_mario_bros,imageio_ffmpeg; assert torch.cuda.is_available(), "CUDA unavailable"' ;;
 *) exit 2 ;;
esac
exec "$py" -u -B -m scripts.run_r5b "$mode"
