# 马里奥纯在线强化学习

使用像素输入，从零训练 PPO 与 DQN。截至 2026 年 12 月 19 日，已核对 **134 次训练、845,094,156 次训练决策、215,925 局评估**。其中主线训练 129 次，早期基线与动作筛选 5 次。

**[实验总览与研究结论](results/project-summary/SUMMARY.md)**　·　[训练明细](results/project-summary/runs.csv)　·　[阶段统计](results/project-summary/summary.csv)　·　[R6 分析与下载](results/r6/README.md)

R6 中，M04 从 1-1 一命连过第一世界，确定性与采样执行均为 30/30。32 个模型在 11 个主测试关的末次确定性终测中合计 0/10,560，另在相似布局的 5-3 和 6-4 共成功 43 局。

**[下载模型与原始录像](results/archive/README.md)**　·　[134 次训练的模型索引](results/archive/models.csv)　·　[GitHub Release](https://github.com/Cleon0321/mario-online-rl/releases/tag/mario-r6-archive)

**部署与监控**　[单卡 Gate 2B](docs/GATE2B.md)　·　[八卡并行对照与总览](docs/MULTI.md)

## 换服务器后从这里开始

```bash
gh auth login --hostname github.com --git-protocol https --web
gh repo clone Cleon0321/mario-online-rl
cd mario-online-rl
python3 scripts/check_archive.py
```

如果服务器的 GitHub CLI 已登录且可读本仓库，跳过第一行。核对存档只用 Python 标准库。实际训练先按[新服务器部署](docs/SERVER.md)准备 Python、CUDA 版 PyTorch 和模拟器依赖。代码不会自动开启长训练。

| 想了解什么 | 入口 |
|---|---|
| 新服务器怎么装、验证、开训练和看进度 | [操作手册](docs/SERVER.md) |
| 已经做了什么、哪些门槛仍有问题 | [实验结果与边界](results/README.md) |
| 还没做什么、优先级和验收条件 | [实验待办与交接](docs/NEXT.md) |
| 课程要求、评分、加分项、最后要交什么 | [课程清单](docs/COURSE.md) |
| 原始任务和评审约束 | [原始评审](docs/REVIEW_ORIGINAL.md) · [方案一设计](docs/PLAN_A_DESIGN.md) |
| 交给另一台机器上的 Codex 继续 | [项目说明](AGENTS.md) |

## 早期七组实验

表中均为末次权重在固定终测集上的正常触旗数。训练种子均为 0。

| 实验 | 关卡 | 算法和配置 | 决策步 | 最高概率动作或贪心 | 采样 |
|---|---|---|---:|---:|---:|
| Gate 1A | 1-1 | PPO，7 动作 | 300 万 | 30/30 | 30/30 |
| Gate 1B | 1-1 | Double Dueling 3-step DQN，2 动作 | 300 万 | 30/30 | — |
| Gate 2A | 1-2 | PPO，7 动作，触旗 +100 | 500 万 | 0/30 | 0/30 |
| A0 | 1-2 | PPO，7 动作，触旗 +100 | 200 万 | 0/30 | 1/30 |
| A1 | 1-2 | PPO，8 动作，触旗 +100 | 200 万 | 0/30 | 25/30 |
| A2 | 1-2 | PPO，7 动作，触旗 +500 | 200 万 | **30/30** | 27/30 |
| A3 | 1-2 | PPO，8 动作，触旗 +500 | 200 万 | 27/30 | **29/30** |

A2 用正常出口通关，A3 学会在中段进入金币房。没有确认跳关。A0 与 Gate 2A 的步数和终测种子不同。每组只有一个训练种子，无法据此断言跨训练稳定或泛化到新关卡。[逐局复核与录像](results/PLAN_A.md)

## 后续对照与跳关实验

八组 DQN 末次贪心正常触旗数按 A0 至 A3 排列，NoisyNet 为 0、0、24、24，ε-greedy 为 27、4、26、11，各组分母均为 30。这批实验的开发与终测没有复现跳关。

R2 跳关专项中，ε-greedy W0 的末次贪心评估有 27/30 局从 1-2 进入 2-1，全部经最近的 2 号管。R3 中 J3 有 25/30 局进入 3-1，E2 有 24/30 局进入 4-1。各目的地分别训练，跨种子稳定性仍有限。后续多关卡和跨世界结果见[项目汇总](results/project-summary/SUMMARY.md)。

- `src/` 包含训练器、像素环境、回放、并行采样、评估和监控。
- `configs/` 保存历史基础配置。A0 至 A3 由 `src/plan_a.py` 生成。
- `results/` 保存历史成绩和代表录像。新运行只写入 Git 忽略的 `runs/`。
- 克隆只获取代码、配置、报告和代表录像。归档中的模型、训练状态和原始录像可从私有 Release 单独下载。仓库不分发模拟器 ROM、回放池、虚拟环境或账号凭据。
