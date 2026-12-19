#!/usr/bin/env bash
# Remote bootstrap, also usable before the experiment package arrives.
set -euo pipefail
test "$(hostname -s)" = lyg0326 || { echo '当前主机不是 lyg0326，停止安装'; exit 1; }
script_dir="$(cd "$(dirname "$0")" && pwd)"
dir="$HOME/mario-r4-env"
mkdir -p "$dir"
cd "$dir"
exec 9>.setup.lock
flock -n 9 || { echo '安装正在运行，请查看 ~/mario-r4-env/setup.log'; exit 1; }
exec > >(tee -a setup.log) 2>&1
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120
unset PYTHONPATH PYTHONHOME
export TMPDIR="$dir/tmp"
mkdir -p "$TMPDIR"
echo "[$(date)] 1/4 检查 Python、编译器、CUDA 驱动和空间"
nvidia-smi --query-gpu=index,name,driver_version,memory.free,utilization.gpu --format=csv
command -v g++
python3.10 - <<'PY'
import platform, shutil, sys
print(platform.machine(), sys.version)
assert platform.machine() == 'x86_64' and sys.version_info[:2] == (3,10)
assert shutil.disk_usage('.').free > 30*2**30, '安装空间不足'
PY
py="$dir/.gate2b-env/bin/python"
if [[ -s .ready-v1 && -x "$py" ]] && "$py" -c 'import torch, cv2, gym_super_mario_bros, imageio_ffmpeg; assert torch.version.cuda=="12.8" and torch.cuda.is_available()'; then
  echo "已验证环境 $py"
  exit 0
fi
echo '2/4 在用户目录创建独立 Python 3.10 环境'
if [[ ! -x "$py" ]]; then
  if ! python3.10 -m venv --without-pip .gate2b-env; then
    python3.10 -m pip install --target "$dir/build-tools" virtualenv==20.28.1
    PYTHONPATH="$dir/build-tools" python3.10 -m virtualenv --no-seed .gate2b-env
  fi
fi
"$py" -c 'import sys, pathlib; assert sys.prefix!=sys.base_prefix and pathlib.Path(sys.prefix).resolve()==pathlib.Path(".gate2b-env").resolve()'
if ! "$py" -m pip --version; then
  mkdir -p scripts
  cp "$script_dir/seed_pip.py" scripts/seed_pip.py
  "$py" scripts/seed_pip.py
fi
"$py" -c 'import os, sysconfig; print(sysconfig.get_path("include"))'
"$py" -m pip install pip==25.2 setuptools==75.3.0 wheel==0.45.1
echo '3/4 安装 CUDA 12.8 版 PyTorch 和模拟器，首次下载可能需要几分钟'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1
"$py" -m pip install numpy==1.23.5 opencv-python-headless==4.6.0.66 imageio==2.35.1 imageio-ffmpeg==0.5.1 pillow==10.4.0 pytest==7.4.4
"$py" -m pip install --no-build-isolation gym==0.25.1 nes-py==8.2.1 gym-super-mario-bros==7.4.0
echo '4/4 核对依赖、GPU 可见性和录像编码器'
"$py" -m pip check
"$py" - <<'PY'
import torch, cv2, imageio_ffmpeg, gym_super_mario_bros
print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), imageio_ffmpeg.get_ffmpeg_version())
assert torch.version.cuda == '12.8' and torch.cuda.is_available()
PY
"$py" -m pip freeze > .ready-v1
echo "R4 环境准备完成 $py"
