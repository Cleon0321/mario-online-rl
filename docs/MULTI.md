# 1-2 八组 DQN 对照与实时监控

## 先选预算

原定 Gate 2B 为 1 组 200 万步。可选的并行命令会一起启动主实验和 7 个探索性对照，**总计 1,600 万决策步、1,680 局独立评估**。默认每张卡跑一组，也支持四张卡各跑两组。模型、经验池、随机数和输出目录独立。全部使用训练种子 0，不加好奇心，不重复已有 PPO 训练。

| 与历史 PPO 配对 | 动作 | 训练触旗加分 | NoisyNet | ε-greedy |
|---|---|---:|---:|---:|
| A0 | 原 7 动作 | +100 | 0 · Gate 2B | 4 |
| A1 | 增加单独的下键 | +100 | 1 | 5 |
| A2 | 原 7 动作 | +500 | 2 | 6 |
| A3 | 增加单独的下键 | +500 | 3 | 7 |

编号按 CUDA 可见顺序取前八张。若调度器分配了 CUDA_VISIBLE_DEVICES，保持原值。若只看到一张卡，先确认是否在自己的终端手动限制过设备或只申请到一张卡。

每组使用 [Gate 2B](GATE2B.md) 的 Double Dueling 3-step DQN、4 个训练环境、400k 显存回放、每 4 步更新一次和同一终测开局。并行运行时每组的评估环境数由 15 调至 5，每轮仍测 15 或 30 局。共 32 个训练和 40 个评估环境，另有训练进程与视频编码开销。ε-greedy 组使用普通输出层，前 1 万步随机预填，ε 按总决策步从 1 线性衰减至第 20 万步的 0.05 后固定。NoisyNet 组自预填起使用参数噪声。评估均为无噪声贪心。两种方案的网络参数和随机数消耗不同，单种子结果只作初筛。

## 1　部署

在 Mac 另开一个终端，保持 SSH 转发窗口开启。将命令中的服务器别名替换为自己的 SSH Host。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18768:127.0.0.1:8768 GPU服务器别名
```

服务器已经有项目时，进入原目录更新。没有 gh 时，可通过 Mac 用 `scp -3 源服务器别名:/源码包绝对路径/mario-8gpu.tar.gz GPU服务器别名:mario-8gpu.tar.gz`，无需服务器之间直接互联。下面的 tar 命令适用于首次部署，或只装过环境、没有修改源码的旧部署。解压只更新包内的项目文件，不含运行目录和 Python 环境。已有自定义代码或正在训练时另开空目录。

```bash
cd "$HOME" && tar -xzf mario-8gpu.tar.gz && cd mario-8gpu
nvidia-smi
nproc
df -h . /dev/shm
bash gate2b.sh multi-plan
```

也可直接用有访问权限的 Git 取仓库。安装环境需 Linux x86_64、g++、Python 3.9 至 3.11 和 venv 或 conda。Python 自带 venv 但缺少 ensurepip 时，新脚本会校验并安装固定版本的 pip 到项目内。依赖从 PyPI 与 PyTorch 软件源获取。已经成功 setup 时再次执行会复用记录的解释器并检查更新后的代码。

```bash
cd ~/mario-8gpu
export MARIO_PORT=8768
bash gate2b.sh setup && bash gate2b.sh smoke
```

短测只用第一张可见 GPU。查看 [短测页](http://127.0.0.1:18768/gate2b.html)。等终端确认短测通过。若旧版本看板已经占用端口，另选空闲端口并同步修改转发的远端端口。

## 2　只分到四张卡时

如果已经由调度器指定四张卡，保留它设置的 CUDA_VISIBLE_DEVICES 和设备顺序，只设置 `export MARIO_JOBS_PER_GPU=2`。手动选择设备时，下面的示例假设 GPU 4–7 可用并已分配给你，显卡编号按 PCI 地址排列。运行预览前设置这些变量，启动训练时留在同一终端。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export MARIO_JOBS_PER_GPU=2
bash gate2b.sh multi-plan
```

确认列出四张卡，每卡两组。A0 至 A3 依次分配给四张卡，每张卡同时运行相同动作与奖励下的 NoisyNet 和 ε-greedy。不会自动使用其他设备。两进程会共享 GPU 的计算和显存带宽，实际速度以看板为准。工作负载不同，不能直接用两组的运行速度判断算法效率。

## 3　正式运行与监控

八组任务和单卡 `bash gate2b.sh train` 共享同一主实验目录，二选一。启动前会逐卡做 CUDA 分配检查。已存在任一同名正式结果或八组任务记录时拒绝覆盖。

```bash
cd ~/mario-8gpu
export MARIO_PORT=8768
bash gate2b.sh multi-train
bash gate2b.sh multi-status
```

打开 [八卡总览](http://127.0.0.1:18768/multi.html)，每 5 秒刷新。进度按总步数汇总，训练速度不含独立评估，预计剩余时间取最慢一组。GiB 是当前进程的 PyTorch 显存分配，整卡占用另看 `nvidia-smi`。展开每项可看 Q、TD、首次训练触旗、超时和路线筛查。点击「曲线与录像」按评估轮次逐局回看。超过 90 秒没有新记录时，先检查进程和日志。

训练在独立后台会话内运行。SSH 隧道关闭时网页会断开。若集群会清理后台任务，按所在集群的作业规则运行。重连后在项目目录运行以下命令恢复网页并查看任务，不要重新发起训练。

```bash
cd ~/mario-8gpu
export MARIO_PORT=8768
bash gate2b.sh web
bash gate2b.sh multi-status
tail -n 5 runs/multi2b.log
tail -n 4 runs/multi2b/*.log
```

每组配置、PID、退出码和日志见 `runs/multi2b/`。一组异常不终止其他组。保留异常记录，本版本不支持还原完整回放池续训。全部完成后，在新输出目录导出结果。

```bash
python3 scripts/export_results.py runs/exp_gate2b_dqn_seed0 runs/exp_g2b_{noise,eps}_a?_seed0 --out runs/report_8gpu
```

确认共 8 组、96 轮评估、1,680 局。每组 497,500 次更新。用末次终测的正常触旗率对比同条件的 PPO 确定性策略，另列最佳权重、训练首次触旗、原生回报、超时、死亡、下键比例和关卡变化。上屋顶、按下和进入金币房都不能确认跳关。需结合录像和目标世界单独核实。
