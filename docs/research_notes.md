# SEER 研究备忘与复现经验

面向新设备快速复现与后续迭代，仅保留关键工程约束、已验证的机制结论和历史避坑经验。详细数据与图表见 `runs/reports/README.md`（submodule）。

## 1. 新设备复现与运行要点

| 事项 | 正确做法 / 经验值 | 原因与历史踩坑 |
| --- | --- | --- |
| 拉取历史实验与报告 | `git submodule update --init runs`（同步最新加 `--remote`） | `runs/` 是独立私有仓 `SijiaCui/microrts-runs`（`ignore = dirty`），clone 主仓默认为空 |
| 绘图与分析依赖 | `uv sync --inexact --extra plot` | `uv sync` 默认不含 `matplotlib`；`--inexact` 避免卸掉其他 extra |
| API Key | 在 shell 中导出 `FLOW_API_KEY`（SiliconFlow） | 仓库无 `.env` 自动加载；可用 `python -m llm_agents.llm Qwen/Qwen3-8B` 预检 |
| 并发与防休眠 | `Qwen/Qwen3-8B` 总并发 **12–15**（3 队列 × `jobs: 4~5`）；macOS 必加 `caffeinate -i` | 12–15 并发实测 0 限流错误；5,030 局中唯一 1 次 API 错误由系统休眠引起 |
| 提交 `runs/` 时机 | 仅在所有 sweep 结束后于 `runs/` 内提交推送，主仓再更新指针 | 运行中提交会捕获半成品对局与追加到一半的 `.jsonl` 池 |
| Prompt 基准稳定性 | 不要修改 `configs/prompts/*.yaml` 与核心模板 | 修改后结果与历史 7,000+ 局基线不可比 |

## 2. 代码与评测的隐藏约束

- **蓝方池不能直接执红打 `llm_vs_llm`**：`seer_v2` 及之后版本启用 `filter_side=True`，对 Bot 训练出的经验全为 `side="blue"`；拿去执红会过滤掉全部学得经验，静默退化成 2 条种子。
- **冻结池切片与跨方法复用**：
  - `args: {freeze_experience: true, experience_file: <path.jsonl>}` 可直接对任意已有池运行消融方法（如 `seer_fb_copy`、`seer_fb_k1`），无需拷贝重命名；
  - 附加 `batch: 7` 可无拷贝冻结评测 B1–B6 快照（不能与顶层 `batches:` 同用）。
- **`benchmark/analysis` 扩展注意**：[`benchmark/analysis/data.py`](../benchmark/analysis/data.py) 硬编码了早期 `SEER_METHODS` 与 `GENERALIZATION`；新增 `seer_v3` / `seer_hybrid` / `ablate_*` 与多随机种子（`*_s2`, `*_s3`）后，重跑 `python -m benchmark.analysis` 前需先更新 `data.py`（多种子应按 `experiment` 区分而非直接按 `method` 合并）与 `style.py`。
- **日志格式约定**：`benchmark.analysis` 依赖 `SeerAgent.run` 打印的 `Experience pool:` 与 `Recalled ...` 行格式（`s3` 必须为整数 `0/1`），新方法需保持兼容。

## 3. 方法演进与核心实证结论

所有数据基于 `Qwen/Qwen3-8B` 对标准 5-Bot 集（`randomBiasedAI`、`lightRushAI`、`naiveMCTSAI`、`workerRushAI`、`coacAI`）。

| 代际 | 改动核心 | 解决了什么 | 暴露的新问题 | 代表成绩（8×8 / 16×16 / melee6） |
| --- | --- | --- | --- | --- |
| `seer` | 3 项均值 `(s1+s2+s3)/3`，`-index` 破平局 | 建立基础跨局召回 | **回音室塌缩**：B10 35% 召回 4 条全同；偏好最慢胜局，8×8 对 `workerRushAI` 35/36 局死于第 304 步 | 0.450 / 0.338 / 0.265 |
| `seer_opp` | 仅召回同对手池（Oracle） | 避免跨对手干扰，锁定确定性对手 | 需要对手名字；零胜对手（`coacAI`）永久冷启动死锁；对随机 `naiveMCTSAI` 无持续提升 | 0.678 / — / — |
| `seer_v2` | 唯一计划去重、池压缩、短 `end_step` 优先、同阵营过滤、空间距离 + `rush` 姿态 | 彻底消除回音室（4/4 唯一召回 100%）；无 Oracle 识别 8×8 速攻（第 100 步 93%） | 无胜负信用分配，8×8 对 `workerRushAI`（0.18）与 melee6（0.27）仍弱 | 0.593 / **0.380** / 0.270 |
| `seer_fb` | 记胜负 `outcome`，加分层 Beta 平滑胜率 `u`（`p0=0.5, m=2`） | 8×8 与 melee6 显著跃升，并首次在无 Oracle 下对 `coacAI` 拿胜场 | **先验偏差 + 赢家诅咒**：`top-1 u` 在 16×16 高估 +0.44、8×8 高估 +0.21；1 胜新计划靠粗签名回退借壳拿 `u=0.86`，导致 16×16 退化（0.305）与 8×8 B10 漂移（冻结仅 0.550） | 0.730, 0.745 / 0.305 / 0.593, 0.502 |
| `seer_eb` | `p0` 校准为池基准胜率，`m=10`，`w4=0.15` | 偏差压至 0.03–0.11，止住 16×16 退化 | `m=10` 后验均值收缩过强，8×8 与 melee6 学得太慢，4 张图均无显著增益 | 0.588 / 0.350 / 0.315 |
| `seer_v3` | 去掉粗签名回退，改用精确计划 EB-LCB（`p0, m=3, max(0, μ−σ)`）+ `s1²·u` 门控 + 开局多样性 + `enemy_advance`（18 维） | 8×8 `u` 偏差压至 **+0.040**，消除后期崩盘（s1 B7–10 全 0.80，B10 冻结 5-Bot **0.790**）；16×16 第 200 步速攻检出 100% | 多种子暴露 **B1 冷启动路径依赖**（8×8 s1/s2/s3 = 0.765/0.675/0.453）；`top_k=4` 菜单仍会因 Rank #2/#3 换位触发 8B 误选（melee6 s3 B8→B9 崩盘） | 0.765, 0.675, 0.453 / 0.355+ / 0.600, 0.545, 0.413 |
| `seer_hybrid` | `seer_v3` + **`top_k=1`** + 置信门控直接执行（非种子 `s1≥0.90, s3=1, n≥2, u≥max(0.25, p0−0.05)`；在线 75% 直接执行，冻结 100%） | 消除菜单干扰与已知状态 LLM 改写退化；**8×8 在线 0.778（`coacAI` 25%，省 53.5% API）**；**冻结 B10 池 0.921（`coacAI` 0.975、未见 `mayari` 0.800，省 70.2% API）** | 跨种子稳定性与 16×16 在线表现验证中 | **0.778**（冻结 **0.921**） / 进行中 / 0.530（B5–10 0.688） |

### 已确立的关键因果结论

1. **8B 模型受困于 `top_k=4` 菜单干扰而非计划不可迁移**：同源 `seer_eb_16x16` 冻结池上，`top_k=4`（0.350）→ `top_k=1`（**0.520**，对 `lightRushAI` 0.11→0.75、`naiveMCTSAI` 0.21→0.60）→ 零 LLM `copy_top1`（**0.660**，对 `lightRushAI`/`workerRushAI` 均 1.00）。
2. **纯检索与 LLM 微调严格互补**：在确定性对手上零 LLM `copy_top1` 占优（16×16 `light`/`workR` 均 1.00；8×8 未见 `mayari` 20/20）；在随机对手与需要微调破局的强敌上 `top_k=1` LLM 占优（16×16 `naiveMCTSAI` 0.60 vs 0.50；8×8 B6 池 `0.785` vs `0.700`，对 `coacAI` 0.15 vs 0.00）。
3. **置信门控自然涌现自适应测试期算力分配**：`frozen_seer_hybrid_8x8` 无对手 Oracle，却自动对 `lightRushAI`/`workerRushAI` 降到 **0 次 LLM 调用/局**（1.00），对 `coacAI` 用 **3.5 次/局**（0.975），对未见 `mayari` 自动拉升到 **10.5 次/局**（0.800）。
4. **单次运行方差极大，不可凭单种子下结论**：8×8 上 `seer_v3` 三种子极差达 0.312（B1 是否碰巧赢下 `workerRushAI` 决定是否陷入弱对手开局局部最优）；melee6 上 `seer_fb` 两粒种子 0.593 vs 0.502。后续方法对比至少跑 **3 粒独立种子**。

### 已证伪 / 避坑清单

- **不要叠加静态 `TIPS` 与 SEER**：静态规则与召回计划指令冲突，照抄率从 55% 跌到 21%，得分显著下滑（`seer_fb_w_tips` 0.585 vs `seer_fb` 0.730）。
- **不要直接给 `seer_fb` 开 `+think`**：思考模式偏向长线宏操，8×8 照抄率仅 23%，对 `workerRushAI` 跌至 10%（虽对 `coacAI` 达 20%，仅适合作为冷启动探索教师，不适合直接替换主策略）。
- **不要保留粗签名 `plan_sigs` 高权重回退，也不要在 melee6 用 `plan_multiset`**：前者引发新计划借壳高估，后者在 6 单位战术图上过于稀疏反而降低区分度。
- **不要继续在 `basesWorkers4x4` 上做算法消融**：`zero_shot` 已达 0.900 理论平局天花板（对 `coacAI` 固定第 104 步全平），无区分度。

## 4. 后续优先方向

1. **消除 B1 冷启动路径依赖**：在 B1/早批给未获胜的对手/姿态增加探索温度或失败反例约束，避免 0 胜对手被弱对手开局永久锁死。
2. **失败对比记忆（Contrastive Failure Memory）**：在 `s1` 高但高频失败的局面附带 1 条极短历史败因约束，突破 16×16 `coacAI` 与难对手的零正样本死锁。
3. **跨模型与多基地验证**：在更强模型（如 DeepSeek / Qwen3-32B）上复测 `seer_hybrid`，验证强模型是否能在 16×16 上从“照抄复用”升级为“改编泛化”。
