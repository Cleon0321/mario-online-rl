# 1-2 PPO 四组复现实验

1-2 DQN 请按 [Gate 2B 部署指南](GATE2B.md) 运行。

在仓库根目录运行。原实验使用 Linux x86_64、Python 3.8.20、PyTorch 1.10.0+cu113、A100。训练从随机初始化开始，16 个训练环境在 CPU 上收集数据，GPU 更新参数。确定性评估使用 15 个并行环境，随机采样评估为串行。显卡空闲时也要留意 CPU 配额和共享内存。上一轮四组结果约占 520 MiB。

## 登录与取代码

在目标机用自己的 GitHub 账号运行 `gh auth status`。未登录时执行 `gh auth login --hostname github.com --git-protocol https --web`，在浏览器确认账号后完成设备授权。不要复制原服务器的 hosts.yml。

```bash
gh repo clone Cleon0321/mario-online-rl
cd mario-online-rl
git rev-parse HEAD
python3 scripts/check_archive.py
nvidia-smi
nproc
df -h . /dev/shm
```

## 安装与验证

如果两台机器共享已有环境，直接用该环境的 Python 运行后面的检查。否则在独立环境中安装依赖。需要匹配 GPU 的 CUDA 版 PyTorch 和可编译 nes-py 的 C++ 编译器。下列示例针对与原机兼容的 A100 服务器。其他 GPU 应先核实驱动和 PyTorch 兼容性。

```bash
conda create -y -n mario-plan-a python=3.8.20 pip
conda activate mario-plan-a
python -m pip install setuptools==75.3.0 wheel
python -m pip install torch==1.10.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

对照环境原来安装的是 opencv-python 4.6.0.66。新装环境用相同版本的无图形界面包。已有 OpenCV 时无需并装两种包。

```bash
python start.py check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

## 先短测

以下示例选择可用 GPU 0。使用作业调度器时，保留调度器分配的 CUDA_VISIBLE_DEVICES。短测使用独立目录，共 16,384 步。正式实验依次执行 A0、A2、A1、A3，每组 200 万步，训练种子 0，四组共 960 局评估。六小时总预算从正式启动时计算，不复用历史截止时间。

```bash
export CUDA_VISIBLE_DEVICES=0
python start.py smoke
```

检查 `runs/exp_check8_*_seed0/completion.json` 状态、权重哈希变化、视频和算力。短测每局上限只有 48 步，不能作为通关成绩。若短测失败，先核对 GPU 计算能力、torch 版本、OpenCV、FFmpeg、C++ 编译环境和磁盘，不要启动完整训练。

## 选择一条训练命令

| 目的 | 命令 | 输出 |
|---|---|---|
| 单独复验 A2，用新训练种子 1 | `python start.py trial --group A2 --seed 1` | `runs/exp_trial_a2_seed1/` |
| 对照组同种子 | `python start.py trial --group A0 --seed 1` | `runs/exp_trial_a0_seed1/` |
| 从头重跑 A0、A2、A1、A3 | `python start.py train --hours 6` | `runs/exp_plan_a/` 及四个单组目录 |
| 复跑 Gate 1A | `python scripts/run_fast.py 1a repeat_1a` | `runs/exp_repeat_1a_seed0/` |
| 复跑 Gate 1B，使用优化回放 | `python scripts/run_fast.py 1b repeat_1b` | `runs/exp_repeat_1b_seed0/` |
| 复跑原 Gate 2A | `python scripts/run_fast.py 2a repeat_2a` | `runs/exp_repeat_2a_seed0/` |

单组 trial 保持 200 万步和相同评估种子，没有六小时时限。需要做重复实验时给出新的训练种子。整组 train 只用于种子 0，保留 90 秒收尾时间。完整队列或单组同名目录已存在时会拒绝覆盖。再次跑同组同种子请使用新的克隆目录。Gate 系列通过 run_fast 单独运行，不等待旧机器上的前置文件。Gate 1B 使用 4 环境优化路径，与存档的正式 CPU 回放版本分开看待。Gate 2B 有独立启动入口。

在已激活环境的终端执行直接脚本前，设置 `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。start.py 会自动设置。长任务可以在 tmux 内先激活环境，再执行表中选定的命令，或提交给所在集群的调度器。检查 `runs/exp_plan_a/queue.json`、各组日志和每个实验的 `completion.json`。预算不足或中途停止时单独标记。新版 PPO 入口仅支持从零启动，不自动续训。

## 监控

在服务器相同目录的另一个终端用 `python start.py serve --port 8766` 启动只读服务。它只监听本机回环地址。在个人电脑上运行 `ssh -N -L 8766:127.0.0.1:8766 用户名@服务器`，或在远程编辑器中转发端口 8766，打开[实验列表](http://127.0.0.1:8766/)。整组队列另有 [四组看板](http://127.0.0.1:8766/exp_plan_a/live.html) 与 `runs/exp_plan_a/SUMMARY.md`。在实验目录中查看 `progress.json`、`events.jsonl` 和 `tb/`。训练权重、视频和日志会留在新服务器，默认不随 Git 上传。

需要汇总时用 `python scripts/export_results.py runs/exp_trial_a2_seed1 --out runs/report_seed1`。输入一个或多个已完成的独立实验目录，输出目录中不能已有同名表格。四组主指标为 200 万步末次确定性正常触旗率。分析路线时还需复核录像。跳关需结合目标世界与关卡记录确认。
