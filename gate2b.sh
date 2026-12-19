#!/usr/bin/env bash
# User-owned environment. Never install packages into system Python or a shared base.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode=${1:-}
python_path_file=runs/gate2b.python
local_env="$PWD/.gate2b-env"
py=""
if [[ -s "$python_path_file" ]]; then
  read -r py < "$python_path_file"
fi
if [[ -n "${MARIO_PY:-}" ]]; then
  py="$MARIO_PY"
fi

bootstrap() {
  if [[ ! -x "$local_env/bin/python" ]]; then
    local python_cmd
    for python_cmd in python3.10 python3.11 python3.9 python3; do
      if command -v "$python_cmd" >/dev/null && "$python_cmd" -c 'import venv,sys; assert (3,9)<=sys.version_info[:2]<=(3,11)' 2>/dev/null; then
        "$python_cmd" -m venv --without-pip "$local_env"
        break
      fi
    done
    if [[ ! -x "$local_env/bin/python" ]]; then
      if ! command -v conda >/dev/null; then
        echo '未找到可用的 Python 3.9–3.11 venv 或 conda，请参考 docs/GATE2B.md。' >&2
        return 1
      fi
      conda create -y -p "$local_env" -c conda-forge --override-channels python=3.10 pip
    fi
  fi
  py="$local_env/bin/python"
  if ! "$py" -m pip --version >/dev/null 2>&1; then
    if "$py" -c 'import ensurepip' 2>/dev/null; then
      "$py" -m ensurepip
    else
      "$py" scripts/seed_pip.py
    fi
  fi
  local cuda wheel
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1 \2/p' | head -1)
  read -r major minor <<< "$cuda"
  if [[ -n "${TORCH_CUDA:-}" ]]; then
    wheel="$TORCH_CUDA"
  elif (( major > 12 || (major == 12 && minor >= 8) )); then
    wheel=cu128
  elif (( major == 12 && minor >= 6 )); then
    wheel=cu126
  elif (( major >= 12 || (major == 11 && minor >= 8) )); then
    wheel=cu118
  else
    echo '无法匹配驱动，请指定已装好兼容 GPU 版 PyTorch 的 MARIO_PY。' >&2
    return 1
  fi
  case "$wheel" in
    cu118|cu126|cu128) ;;
    *) echo 'TORCH_CUDA 只支持 cu118、cu126 或 cu128' >&2; return 1 ;;
  esac
  echo "创建独立环境，安装 torch 2.7.1 ($wheel)"
  "$py" -m pip install 'pip<25.3' setuptools==75.3.0 'wheel<0.46'
  "$py" -m pip install torch==2.7.1 --index-url "https://download.pytorch.org/whl/$wheel"
  "$py" -m pip install --no-build-isolation -r requirements.txt
}

case "$mode" in
  setup)
    nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
    if [[ -z "$py" ]]; then
      if [[ -x ../mario-rl-preinforce/env/bin/python ]]; then
        py="$(cd ../mario-rl-preinforce/env && pwd)/bin/python"
      else
        bootstrap
      fi
    fi
    "$py" -c 'import torch,cv2,sys,gym,nes_py,imageio_ffmpeg as f; print(sys.executable,torch.__version__,torch.cuda.get_device_name(0),f.get_ffmpeg_exe()); print(torch.nn.Conv2d(4,32,8,4).cuda()(torch.zeros(4,4,84,84,device="cuda")).shape)'
    "$py" -B scripts/check_archive.py
    "$py" -B -m pytest -q tests --disable-warnings -p no:cacheprovider
    "$py" -c 'import sys; print(sys.executable)' > "$python_path_file"
    echo "环境检查通过。下一步运行 bash ${MARIO_ENTRY:-gate2b.sh} smoke"
    ;;
  smoke|train|web|status|multi-plan|multi-train|multi-status)
    if [[ -z "$py" && ( "$mode" == web || "$mode" == status || "$mode" == multi-plan || "$mode" == multi-status ) ]]; then
      py=python3
    fi
    if [[ -z "$py" ]]; then
      echo '请先运行 bash gate2b.sh setup' >&2
      exit 1
    fi
    exec "$py" -B -u scripts/manage_2b.py "$mode"
    ;;
  *) echo '用法 bash gate2b.sh setup|smoke|train|web|status|multi-plan|multi-train|multi-status' >&2; exit 1 ;;
esac
