# Gate 2B · 从 Mac 连接 GPU 服务器运行 1-2

本轮只跑一次训练种子 0，先拿 DQN 对照结果，再决定是否做重复实验。无需在 GPU 机器安装 Codex。所有命令都在自己的账号下执行，不需要 sudo。

只运行单组时使用本页。若准备同时跑 8 个配置，使用[八卡部署与监控](MULTI.md)，不要先设置单卡可见或执行单组正式训练。

## 1　在 Mac 终端登录

假设 Mac 已有对应 SSH 别名。把示例里的别名换成你的目标机器。Mac 本机 18767 端口连接远端回环地址 8767，网页保持只读。

```bash
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:18767:127.0.0.1:8767 GPU服务器别名
```

## 2　在 GPU 服务器取代码

```bash
hostname
nvidia-smi
df -h "$HOME" /dev/shm
nproc
gh auth status
```

如尚未登录，用 `gh auth login --hostname github.com --git-protocol https --web` 完成新账号的设备授权。第一次部署用新目录，避免和其他服务器的共享目录冲突。

```bash
cd "$HOME"
gh repo clone Cleon0321/mario-online-rl mario-gate2b
cd "$HOME/mario-gate2b"
git rev-parse --short HEAD
```

若已克隆本项目，进入自己的工作目录，先确认没有进行中的训练及未提交改动，再用 `git pull --ff-only`。也可以直接解压原服务器提供的源码包，跳过 GitHub 登录，后续均在解压后的项目根目录执行。

## 3　选择一张卡并准备环境

只在没有调度器分配、且已有权限使用的情况下设置 GPU 编号。例如空闲卡为 0 时用 `export CUDA_VISIBLE_DEVICES=0`。若集群已经设置 CUDA_VISIBLE_DEVICES 则保留它。GPU 之外还需要 CPU 和共享内存，训练有 4 个仿真环境，确定性评估有 15 个仿真环境。

```bash
bash gate2b.sh setup
```

脚本优先使用明确指定的 `MARIO_PY`、先前成功验证的解释器，或同级历史工程的已有环境。已有完整依赖时可以运行 `MARIO_PY=/绝对路径/bin/python bash gate2b.sh setup`。不会往已有解释器安装新包。

新装环境使用项目内 `.gate2b-env`，需 Linux x86_64、可访问软件源、C++ 编译器、Python 3.9 至 3.11 的 venv 或 conda。自动选择 PyTorch 2.7.1 的 cu118、cu126 或 cu128 安装源。可参考 [PyTorch 官方发行包](https://pytorch.org/get-started/previous-versions/) 或显式指定 TORCH_CUDA。最终用 GPU 上实际的卷积运算验证。若检查失败，请保留错误日志，先处理驱动、编译器或依赖问题。

原机短测使用 Python 3.8 和 PyTorch 1.10.0+cu113 的既有环境，新装路径仍需在实际硬件上检查。安装环境和依赖可能需要数 GB 磁盘。若受限于站点规定，改用管理员提供的环境。

## 4　先短测，在 Mac 打开网页

```bash
bash gate2b.sh smoke
```

此命令先启动看板，然后在前台跑 15,000 步。打开 [Gate 2B 监控](http://127.0.0.1:18767/gate2b.html)，每 5 秒刷新。等待终端显示「短测通过」。短测使用 400,000 容量的回放池，预填 10,000 步后更新 1,250 次，检查权重变化与 6 段回放。单局限制 96 步，成绩不用于比较。

若旧版程序在第 15,000 步出现 `Unsupported operand 149` 和 `pickle protocol 4`，说明读回权重失败。该次短测未通过。新版使用协议 2 保存策略和优化器，仅含大型 NumPy 回放的旧训练存档仍使用协议 4。更新源码后重新运行短测，旧目录保留。无需改动 PyTorch 的加载限制。已解压旧版且仅需修复这一处时，可在项目目录执行下面的命令，保留原来的 MARIO_PORT 设置。

```bash
sed -i 's/pickle_protocol=4)/pickle_protocol=4 if "replay" in obj else 2)/' src/train.py &&
grep -F 'pickle_protocol=4 if "replay" in obj else 2' src/train.py &&
bash gate2b.sh smoke
```

## 5　正式启动与检查

```bash
bash gate2b.sh train
bash gate2b.sh status
```

网页选择「正式训练」。训练在单独的后台会话执行，标准输出写入 `runs/gate2b-train.log`。查看日志用 `tail -f runs/gate2b-train.log`，Ctrl+C 只结束查看。若所在集群要求调度器或会清理登录会话的进程，请按集群规则提交前台命令 `"$(cat runs/gate2b.python)" -u start.py gate2b`。

关闭 SSH 会断开网页转发。重新执行第 1 步进入项目目录，再运行 `bash gate2b.sh status`。网页服务若已停止，可单独运行 `bash gate2b.sh web`。本地 18767 冲突时只改 Mac 命令前面的端口及浏览器 URL。远端 8767 冲突时，先在远端执行 `export MARIO_PORT=8768` 并把 Mac 命令的目标端口也改为 8768。

同名正式实验存在时会拒绝覆盖。程序不提供完整 DQN 回放续训，保留中断记录，必要时另开一个目录。若网页长时间不更新，先看日志，不要重复启动。

## 6　实验口径与验收

- 1-2-v0，4 帧灰度图，7 动作。Double Dueling DQN，3-step，参数噪声施加在价值和优势输出层。σ 初始系数 0.5。每个向量步重新采样探索噪声，四个环境共享一次采样。训练更新时在线网络与目标网络独立采样。预填阶段也由噪声策略选动作，ε=0。评估时用均值参数。
- 200 万决策步，预填 1 万步，每 4 个决策更新一次。完整训练应有 497,500 次更新，400,000 帧的显存回放，batch 64。配置见 [gate2b_dqn.json](../configs/gate2b_dqn.json)。每 20 万步开发评估 15 局，终测 best、last 各 30 局，合计 210 局。均保存录像。
- 可比参照是 200 万步的 PPO A0，两组均使用 +100 训练触旗奖励、−50 死亡额外扣分、除以 50、停滞 200 步截断。终测开局为 40000 至 40009 号种子，每个 3 局。两算法的开发评估频率不同，主比较取末次权重。评估无训练奖励修形和停滞早停。
- 完成后看 `runs/exp_gate2b_dqn_seed0/completion.json`，核对状态、步数、初末哈希、更新数、评估局数和终止原因。用 `python3 scripts/export_results.py runs/exp_gate2b_dqn_seed0 --out runs/report_gate2b` 导出三张表。对照[历史评估表](../results/evaluations.csv)，另列异常、卡墙、动作比例及 跨世界候选。单种子只能作为初步结果。
