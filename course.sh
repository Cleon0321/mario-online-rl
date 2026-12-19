#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(hostname -s) = lyg0326 ]] || { echo '主机不符'; exit 2; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
py=python3
case "${1:-status}" in
  start|smoke|resume|switch)
    py="$HOME/mario-r4-env/.gate2b-env/bin/python"
    test -x "$py" || { echo "未找到 R4 环境 $py"; exit 1; }
    "$py" -c 'import torch, cv2, gym_super_mario_bros, imageio_ffmpeg, src.course_worker, src.train_ppo, src.train_dqn_v2; assert torch.cuda.is_available(), "CUDA unavailable"' ;;
  status|web) ;;
  *) exit 2 ;;
esac
exec "$py" -u -B -m scripts.course_run "${1:-status}"
