# 下载训练权重与评估录像

[私有 Release](https://github.com/Cleon0321/mario-online-rl/releases/tag/mario-r6-archive) 对应[训练清单](../project-summary/runs.csv)中的 134 次训练，另含 R5B K 组冻结后在世界 2～8 的独立评估。下载需要仓库读取权限。Git 克隆不会下载分包。

## 只取一个模型或一段录像

在克隆的仓库根目录运行，需 Python 3.8+ 与已登录的 GitHub CLI。默认取末次权重，使用 `--label best` 可取开发集选定的模型。脚本只下载涉及的分包，核对分包及目标文件的 SHA-256，输出文件位置。默认缓存目录为 `dist/archive-downloads/`。

```bash
python3 scripts/fetch_artifact.py model R6 M04
python3 scripts/fetch_artifact.py model R5B K
python3 scripts/fetch_artifact.py video M04/last/argmax-continuous-50000-0.mp4
```

M04 的末次模型是 `weights-r6-04-02.zip` 内的 `M04/round-1488.pt`。第三条命令取出该模型从 1-1 一命连打第一世界的一局。K 的末次模型位于 `weights-r5b-03.zip`，训练时只使用第一世界。

- [模型索引](models.csv) 以批次、运行目录、标签定位检查点。共 134 个 last、134 个 best 和 32 个 R6 matched。不同标签可能指向同一文件。matched 表示按训练关数对齐平均每关预算。
- [全部 PT 文件](weights-index.csv) 列出每个文件的分包、包内路径、字节数和 SHA-256。保留了现存的中途检查点。部分早期训练只剩最佳和末次权重。
- `videos-index.csv.gz` 的列与 PT 清单相同。可按关卡、组别和轮次筛选，向脚本传入唯一的路径后缀。日志统计的 215,925 局评估包含未保存独立录像的局次。210,312 是实际留存的 MP4 文件数，按路径计数。未纳入短测、故障备份或重复导入目录。
- `training-configs.tar.gz` 包含分组配置、R4 共用配置、选模记录及留存的源码快照。早期项目独立使用 `mario-online-rl-course/` 前缀。R6 启动时冻结的源码位于 `mario-online-rl/runs/r6/formal/source/`。

## 批量下载

| 文件 | 内容 | 分包数 | 下载大小 |
|---|---|---:|---:|
| `weights-*.zip` | 1,245 份模型检查点、6 份优化器状态、32 份 R6 恢复状态 | 54 | 7.86 GiB |
| `videos-*.zip` | 210,312 段原始 MP4，解压后 30.54 GiB | 186 | 28.62 GiB |

每个 ZIP 都能单独解压。以下命令在仓库根目录执行，使用空目录下载全部 245 个附件，约 36.49 GiB。下载包和解压结果同时保留时建议预留 80 GiB 以上。发生中断可重跑，已有文件仍需通过校验。如有失败，仅重新下载校验失败的附件。不要解压到正在训练的目录。

```bash
mkdir -p dist/mario-archive
gh release download mario-r6-archive -R Cleon0321/mario-online-rl \
  -D dist/mario-archive --skip-existing
(cd dist/mario-archive && shasum -a 256 -c ../../results/archive/SHA256SUMS.txt)
```

Linux 也可以用 `sha256sum -c`。仓库内的[校验清单](SHA256SUMS.txt)覆盖所有其他附件。只下载 M04 的全部录像可在下载命令末尾加上 `-p 'videos-r6-M04-*.zip'`，此时只核对相应条目。

## 训练与复核

此批模型全部从随机权重训练。历史权重用于冻结评估。R6 的 `resume.pt` 含优化器、调度和随机状态，恢复时会重新开局，无法逐帧还原未完成的模拟器回合。原始配置与权重不能保证跨硬件逐步复现。

| 阶段 | 训练实现及入口 |
|---|---|
| PPO、DQN、动作与奖励 | [训练入口](../../start.py)、[PPO](../../src/train_ppo.py)、[DQN](../../src/train_dqn_v2.py)、[并行对照](../../docs/MULTI.md) |
| R2、R3 跳关与好奇心 | [跳关奖励](../../src/warp.py)、[R3](../../src/r3.py)、[局部 RND](../../src/r3_rnd.py)、[排程](../../docs/warp_r3_15h.json) |
| 课程补实验 | [调度](../../scripts/course_run.py)、[训练](../../src/course_worker.py) |
| R4 第一世界 | [训练](../../src/r4_train.py)、[策略及内在奖励](../../src/r4_ppo.py)、[评估](../../src/r4_eval.py) |
| R5B 落地结算、课程与优势归一化 | [结算](../../src/r5_env.py)、[PPO](../../src/r5b_ppo.py)、[训练](../../src/r5b_train.py)、[K 组外测](../../scripts/eval_k_worlds.py) |
| R6 32 组泛化对照 | [参数](../../docs/R6_32.json)、[课程调度](../../src/r6.py)、[训练](../../src/r6_train.py)、[结果](../r6/README.md) |

新机器可按[部署指南](../../docs/GATE2B.md)安装环境，使用 `python start.py check` 检查。早期调度脚本保留了原机器与目录检查，个人 SSH 部署脚本未收录。R6 原始调度需要 8 张可用 A100、tmux 和充足的磁盘。先运行 `bash r6.sh smoke`，用 `bash r6.sh status smoke` 查看进度。短测完成且确认要启动全部 32 组时，运行 `bash r6.sh start`。

### 在 CPU 加载 M04 末次模型

完成上面的 M04 下载后，在已安装依赖的 Python 环境中运行。只检查权重结构和前向输出，不启动训练。

```python
from pathlib import Path
import csv
import torch
from src.r4 import read
from src.r4_eval import load
from src.r5b_ppo import policy
from src.r6 import SPEC, config

plan = read(SPEC)
cfg = config(plan, next(j for j in plan['jobs'] if j['id'] == 'M04'))
net = policy(cfg['job'], cfg['base'])
with open('results/archive/models.csv', encoding='utf-8') as f:
    row = next(r for r in csv.DictReader(f) if r['run'] == 'runs/r6/formal/M04' and r['label'] == 'last')
load(net, Path('dist/archive-downloads') / row['path'], row['sha256'])
with torch.no_grad():
    logits, value = net(torch.zeros(1, 4, 84, 84, dtype=torch.uint8))
print(logits.shape, value.shape)
```
