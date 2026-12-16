> 用户提供的原始任务评审，作为历史需求保存。原预算和门禁请结合[变更与剩余实验](NEXT.md)阅读。

# 任务：马里奥 1-1 验证 + 1-2 纯在线强化学习（PPO & Rainbow-Lite DQN）对照实验

## 一、绝对红线（违反任意一条直接判失败）
1. **100% 从零在线学习**：所有模型必须随机初始化。严禁使用任何人类示范、专家轨迹、存档搜索、行为克隆（BC）、DAgger、DQfD、离线 RL 数据集、预训练权重或任何外部 GitHub 开源训练代码直接搬运。
2. **严禁纯规则与 RAM 泄漏**：网络推理输入**只能是像素画面**（`uint8` 灰度叠帧）。`x_pos / y_pos / time / life / flag_get / score` 仅可用于训练奖励计算、终止判断与日志统计，绝对禁止输入策略网络或用于写规则接管动作（如“到某坐标强制起跳/左退”）。
3. **保护既有冻结证据**：禁止修改或覆盖现有 `runs/baseline`、`runs/action_search_*` 目录。新代码请放在独立分支或新文件（如 `src/mario_env_v2.py`、`src/dqn_v2.py`、`src/train_dqn_v2.py`、`src/train_ppo.py`），所有新实验写入 `runs/exp_<tag>_seed<seed>/`，每次运行必须保存 `config.json`、`events.jsonl`、TensorBoard、`best.pt`、`last.pt` 与评估 `.mp4` 录像。
4. **评估口径绝对纯净**：
   - 训练期的自定义奖励（触旗奖励、死亡加重、停滞早停）**只允许加在训练环境**；
   - **评估环境绝对不加停滞早停、不改原生得分**，必须严格报告原生 `raw_return`、`max_x`、`flag_get`、`end_reason`；
   - 所有评估均必须独立报告 `best.pt` 与 `last.pt`，禁止把训练探索期的触旗混充评估通关。

---

## 二、分阶段执行与强制门禁（每完成一个 Gate 必须停下来向我汇报，经我确认后再进下一阶段）

### Gate 0：现有模型诊断 + 底层工程修复（不启动长训练，预计 10–15 分钟）
1. **零训练诊断现有冻结模型**：
   - 对已保存的 `2-0 (250k)`、`5-0 (250k)`、`7-2 (best.pt & last)` 在 `eval_seed=10000` 第 1 局导出逐决策步 CSV：`step, x_pos, action, q_values`。统计 `2-0` 卡在 `x=435/594` 时是否 100% 锁定单一动作、`5-0/7-2` 死于 `x=311` 时是否全选 `right+B`。
   - 对现有 `7-0 / 7-1 / 7-2` 的 `best.pt` 补测一次评估（分别记录 `eval_eps=0.0` 和 `eval_eps=0.02`）。
2. **底层环境与回放池修复（`src/mario_env_v2.py` & `src/dqn_v2.py`）**：
   - **复用模拟器实例**：禁止每局 `MarioEnv()` 新建/销毁，改为回合结束仅调用 `env.reset()`；开启 `torch.backends.cudnn.benchmark = True`。
   - **解除 `stack_size=4` 硬编码**：支持 `stack_size in {1, 4}`，去掉非必要的 2 帧 max-pool（可通过 config 开关控制，默认取第 4 帧）。
   - **单帧循环回放池**：仅存 `frames: uint8[capacity, 84, 84]` 与 `episode_ends` 掩码，按索引拼装叠帧，支持 `capacity=400,000` 且内存 < 3.5 GB；同时支持 `n_step`（如 3 步）回报折算与准确终止截断。
   - **1-1 / 1-2 奖励配置化（仅训练环境启用）**：
     - `reward_scale = 50.0`；
     - `flag_bonus_raw = 100.0`（触旗时额外 `+100 / 50 = +2.0`）；
     - `extra_death_penalty_raw`（1-1 可设 `0.0` 或 `-25.0`，1-2 设 `-50.0`，即额外 `-1.0`）；
     - `stall_steps`（连续无 `max_x` 增长提前截断：1-1 设 `60` 步，**1-2 必须放宽至 `200` 步**；评估环境强制 `stall_steps = None`）。
3. **单元测试 + 吞吐基准**：
   - 验证 `n_step` 折算、单帧回放边界（不跨回合拼帧）、PPO GAE 计算、以及 `initial_hash != final_hash`；
   - 跑 5,000 步吞吐压测：单环境 DQN 应 ≥ 150 decision steps/s；16 并行 PPO 应 ≥ 600 decision steps/s。
   - **Gate 0 汇报后停止，等我确认。**

---

### Gate 1：1-1 烟雾测试（验证两套新算法无 Bug 且可稳定通关）
在进入 1-2 之前，先在 `SuperMarioBros-1-1-v0` 上各跑 1 个种子（Seed 0）验真：
1. **1-1 纯在线 Rainbow-Lite DQN**（`2动作 [['right'], ['right','A']]`，`4帧`，Double + Dueling + 3-step + NoisyNet 或 200k 线性退火 $\varepsilon: 1.0 \to 0.05$，`replay_capacity=300,000`，`batch_size=64`，`train_every=4`，`lr=1e-4` Adam `eps=1.5e-4`，`gamma=0.99`，Polyak `tau=0.005`，`stall_steps=60`，预算 `600,000` 步）。
2. **1-1 纯在线 PPO**（`7动作 SIMPLE_MOVEMENT`，`4帧`，`num_envs=16`，`rollout_steps=512`，`gamma=0.99`，`gae_lambda=0.95`，`clip_coef=0.2`，`ent_coef=0.015`，`vf_coef=0.5`，`lr=2.5e-4` 线性衰减，`update_epochs=4`，`minibatch_size=256`，预算 `1,500,000` 决策步）。
- **门禁标准**：两套算法各自在 1-1 评估（15 局，`eval_eps=0` 或 PPO `argmax`/`sample`）中至少实现稳定通关（`flag_get ≥ 50%`），且 `q_mean ∈ [2, 12]`、`td_loss < 0.2`、PPO `approx_kl ∈ [0.005, 0.03]`。未达标则先排查 bug，**禁止直接硬跑 1-2**。
- **Gate 1 汇报（含曲线关键数字与通关 `.mp4` 路径）后停止，等我确认。**

---

### Gate 2：1-2 纯在线 PPO vs 纯在线 Rainbow-Lite DQN 对照试跑
环境切换为 `SuperMarioBros-1-2-v0`，动作空间统一使用 `SIMPLE_MOVEMENT`（7 动作，保留 `left` 与 `NOOP`），`gamma=0.99`，`reward_scale=50.0`，`flag_bonus_raw=100.0`，`extra_death_penalty_raw=-50.0`，`stall_steps=200`（评估关闭）。
1. **实验 2A：1-2 纯在线 PPO**
   - `num_envs=16`，`rollout_steps=512`，`update_epochs=4`，`minibatch_size=256`，`lr=2.5e-4` 线性衰减至 `2.5e-5`，`ent_coef=0.02`（前 2M）→ `0.01`（后段），先跑 **`5,000,000` 决策步**，每 `500,000` 步做 15 局评估（同步记录 `argmax` 与 `sample` 两种模式、保存录像）。
2. **实验 2B：1-2 纯在线 Rainbow-Lite DQN**
   - Double + Dueling + 3-step + **NoisyNet**（`sigma_init=0.5`，训练期关闭 $\varepsilon$-greedy，每更新重置噪声；评估时 `model.eval()` 关闭噪声），`replay_capacity=400,000`，`batch_size=64`，`train_every=4`，`lr=1e-4`，`tau=0.005`，先跑 **`2,000,000` 决策步**，每 `200,000` 步做 15 局评估并保存录像。
- **每次周期评估必须额外记录**：
  - `action_dist`（尤其是 `left` 和 `NOOP` 的占比）；
  - `end_reason` 分布（`flag_get / death / game_timeout`）；
  - 区分“正常走地下通关”与“爬天花板卡死 Warp Zone 右墙”（录像必须保存并标出）。
- **Gate 2 完成后输出结构化对比报告并停止，等我决定是否续训或叠加 RND/ICM 内在好奇心。**

---

## 三、每次 Gate 汇报的固定格式（缺项重做）
1. 修改/新增文件清单与 git diff 摘要；
2. 单元测试与合规自检结果（是否含示范/规则/RAM 输入）；
3. 实际吞吐（decision steps/s）与耗时；
4. 评估汇总表（`step, best/last, flag_get, mean_raw_return, mean_max_x, death/timeout, left_action_ratio, q_mean/td_loss 或 kl/entropy`）；
5. 评估录像 `.mp4` 绝对路径与 3 句异常诊断结论。


把任务交给 Codex 后，你不需要逐行看代码，只需要按下面 4 个关口 抽查，每次 3～5 分钟就能彻底管住它。
Codex 交 Gate 0 报告后，你盯住 4 件事（也可以直接让它把命令输出贴给你）：
- 查红线（0 示范 / 0 规则）：看它新建的 train_ppo.py 和 dqn_v2.py 里，模型 forward(x) 的输入是不是只有图像张量 x，以及 choose_action 里有没有任何 if x_pos ... 或 if info ... 的判断。
- 查吞吐（防浪费 GPU）：之前 100 万步花了 6 小时（仅 ~50 步/秒）。修完后如果单环境 DQN 还 < 120 步/秒、16 并行 PPO 还 < 500 步/秒，立刻打回让它查瓶颈，不要硬跑。
- 查评估隔离：确认评估函数调用的环境 stall_steps=None、奖励统计用的是未缩放无加成的 raw_reward，且没有任何地方把训练期的 flag_get 写进评估表。
每隔 30 分钟看一眼 progress.json 或 TensorBoard，直接按表判生杀：
算法	关键指标	绿灯（正常，继续跑）	黄灯（留意趋势）	红灯（立刻叫停找原因！）
DQN	q_mean	平稳上升后落在 2 ~ 12	12 ~ 20	> 25 或一路狂飙不收敛（过估计爆炸）
DQN	td_loss	< 0.15	0.15 ~ 0.4	> 0.8（梯度/目标值失稳）
DQN	mean_max_x	随步数整体抬升，偶有波动	连续 3 轮评估停滞	突然断崖跌回 300 且连跌 2 轮（灾难性遗忘）
PPO	approx_kl	0.005 ~ 0.03	0.03 ~ 0.05	> 0.08（步子迈太大，策略随时会崩，要降 lr）
PPO	entropy	缓慢下降，中前期 > 0.5	跌到 0.2 ~ 0.4	还没通关就 < 0.15（策略过早锁死，不再探索，要加大 ent_coef）
1-2 专属	left 动作占比	2% ~ 15%（说明会试探迂回）	0.5% ~ 2%	0%（彻底不敢后退，矮通道必死）
只要 Codex 宣称“效果很好 / 通关了”，你按这 5 步核验，100% 识破假阳性：
1. 必看 .mp4 评估录像（最重要！）：亲自点开它生成的评估视频看 10 秒：
   - 1-1 看它是不是流畅跳过板栗仔、水管、深坑并碰到旗杆（有没有卡管发呆）；
   - 1-2 重点看两处：① 矮通道遇到乌龟时是不是真的学会了退后/控距绕过；② 是不是爬到天花板屋顶去卡死在 Warp Zone 右墙（很多模型在 1-2 会跑出 max_x = 3000+ 但其实卡死在屋顶没通关！）。
2. 核对 flag_get 来源：确认通关数来自 eval_*.json（关闭探索 / 固定权重），不是来自训练日志里的 train_flags。
3. 对比 best.pt 和 last.pt：如果 best.pt 能通 80% 而 last.pt 只有 0%，说明后期仍然过拟合或遗忘，需要降学习率或调大回放池，不能当成“已稳定收敛”。
4. 核对开局起点与步数：抽查评估 JSON 里的 reset_frames（是否仍是随机 0..30 空等）与 decision_steps，确认 Codex 没偷偷把评估改成固定单一起点来刷分。
5. 核对权重确实在更新：检查 initial_hash != final_hash（你原代码已有，新代码必须保留）。
- 遇到指标红灯：
- 怀疑 1-2 走屋顶卡墙或卡死在矮通道：
- 感觉它开始改一堆不相干的东西时：
最后提醒一句节奏：让 Codex 先跑完 Gate 0 和 Gate 1（1-1 通关），你亲眼看到 1-1 通关视频后，既直接把课程作业最要命的 3.2 通关缺口堵上了，又验证了代码完全没 bug，然后再放它去跑 Gate 2 的 1-2 实验，这样算力和时间都 100% 稳赚不赔。
