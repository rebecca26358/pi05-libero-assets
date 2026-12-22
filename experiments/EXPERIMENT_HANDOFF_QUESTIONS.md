# 实验进展交接：问题与答复

请在另一台机器上直接填写各节“答复”，并给出相对证据路径或固定提交链接。未知项目写“未核验”；无需为回答额外运行训练或评估。本文件只收集信息，不改变已有授权、运行状态或冻结协议。

公开文档中不要填写密码、token、敏感服务器地址或私有对象存储凭据。

## 阅读依据

本次阅读提交：`4df314fcd45ef65b879efc4cc100507432b0ce89`。

- [完整实验报告](2026-12-16-pi05-qat-formal-results.md)
- [简版周报](2026-12-22-pi05-qat-weekly.md)
- [高精度PPO总结](2026-12-16-pi05-libero-ppo/ppo600/experiment_summary.md)
- [高精度PPO500详细记录](2026-12-16-pi05-libero-ppo/ppo500/experiment_500.md)

| 项目 | 当前文档记录，仅作提问背景 |
| --- | --- |
| 高精度基线 | 四张A100，32条首次结束轨迹/全局更新；完成500步，后续停在564，最新完整恢复点550；PPO400用于教师采集 |
| 原始预热 | HP-Warm与QAT-Warm各200次监督更新；验证loss下降，但正式末态成功率分别为63.0%、64.0% |
| 后续候选 | 低LR QAT50：学习率5e-7，正式单槽评估曾成功172/200、末态158/200 |
| 最新在线快照 | 完整报告标注2026-12-22 14:05北京时间：qat-ppo-formal-02已验收14/100次更新、448条轨迹；v0曾成功177/200、末态161/200；v50/v100尚未评估 |
| 精度边界 | 当前A100路径是E4M3FN模拟量化，QDQ后FP32 GEMM；不等于Thor/Blackwell原生FP8加速 |

以上是仓库材料，不是本次远程实时进程检查。周报13:40的8步与完整报告14:05的14步是不同快照，不构成冲突。

**本次回填口径：** 2026-12-22 14:37（北京时间，UTC+8）起只读复核。`F/` 表示正式试次输出根，`H/` 表示历史实验输出根，`S/` 表示 QAT 源码目录。下文这些前缀是交接索引，不是可直接下载的 GitHub 路径；公开原件另行提供链接。未补跑训练、评估或恢复。

## Q1：正式在线PPO现在实际到哪一步？【优先】

请给实际检查时间、run/attempt、已验收全局更新数、四rank optimizer step、scheduler、Engine发布版本及累计轨迹数。若停止，请注明最后有效更新、停止原因、最近可恢复checkpoint及其验收状态。区分“采集中”“更新完成”“已同步”“已保存”“独立恢复通过”。

答复：

- **检查时间与试次：** 2026-12-22 14:37:26，北京时间。`qat-ppo-formal-02` 在运行，没有终态或失败回执。
- **更新与轨迹：** 已验收 **23/100** 次全局更新，对应 **736** 条轨迹。第 24 轮的 32 条轨迹已采完并验收，累计采样验收 768 条；该轮正在执行更新，不计入上述 23 步。
- **优化器与发布：** 四个 rank 各有 23 次 `post_completed` 及 `training_returned`。第 23 次更新后各 rank 的 198 个 AdamW 槽均为 step 23，调度器 `last_epoch=23`；四个 Engine 均已同步并前向见证 `v23`。回执里的 `step=22` 是零起始轮号，不是 Adam 状态落后一拍。
- **最近已保存节点：** 只有 `v0` 有原生 DCP 和已验收的 200 回合独立评估（177/161）。评估子进程验证了 DCP 读回和同版权重落入 Engine；`v23` 已同步但**没有保存检查点**，正式试次没有整套 runner 独立恢复回执。
- **证据：** `F/evaluation/qat-ppo-formal-02/` 下的 `optimizer-after-v22.rank-{0..3}.json`、`rollout-v23.rank-{0..3}.json`、`witness-v23.rank-{0..3}.json`、`witness-change-v23.json`、`admitted-trajectories-v23.json`，及该目录下同名试次子目录的 `actor_optimizer_rank_{0..3}.jsonl`。阶段和资源见 `F/supervision/qat-ppo-formal-02/{stdout.log,resources.jsonl}`。

## Q2：同一低LR QAT50的两次起点评估为什么不同？【优先】

已有正式单槽结果为172/158，本轮在线PPO的v0为177/161，均是在线更新前的分数，差额不能算作PPO收益。请核对权重SHA、代码和适配器、单槽/批量布局、GPU、初态清单和顺序、实际噪声摘要、seed/RNG、动作与去噪设置、成功判定是否相同。无需重跑；尚未定位时写“原因未核验”。

答复：

- **相同项：** 低 LR QAT50 的 `.pt` SHA 见 Q4；历史加载回执的 675 个模型张量摘要与正式 v0 的四个 actor 和 DCP 清单逐项相同。两次评估都是同一物理 A100（GPU 1）、**单槽 B1、无补齐**，不是在线采样的 B8。共同的 `evaluate.py`、`standalone_engine.py`、`standalone_env.py` 和 `fake_fp8.py` 摘要一致；三步去噪、每块执行 5 步 × 7 维、240 步不因成功提前停，成功判定相同。200 个初态键、实际初态 SHA 及顺序一致；逐块重比的 **9,600 个实际初噪摘要全部一致**。
- **实际差异：** 历史臂直接加载监督第 50 步的 `.pt`；正式臂由独立进程从 v0 DCP 读回再落权。两次全局 seed 都是 42、环境 seed 都是 `20261214`、Engine seed 都是 `20261216`；回合专用 CUDA 噪声 seed 为 `20261214 + global_reset_id`。加载顺序不同，未证明进程所有 RNG 状态一致。权重和噪声相同仍有 **110/200** 回合首个动作块摘要不同，共 **9,188/9,600** 块不同。首块差异发生在首次策略动作执行之前。两份正式账本未逐块保存原始画面、完整仿真状态和逐元素动作，**首个分叉的根因未核验**；不能归因给 DCP、渲染或精度路径中的某一个环节。
- **配对解释：** 可按同初态、同实际噪声做描述性配对：曾成功 `172→177`（8 胜、3 负），末态 `158→161`（16 胜、13 负）。两者都是零在线更新，差额不是 PPO 收益；本轮曲线只以本轮 **177/161** 为 v0。历史 `172/158` 保留作独立的预热候选准入结果。
- **证据：** `H/evaluation/eval-qat-low-lr-formal-01/{result.json,sync.json,episodes.jsonl}` 与 `F/evaluation/qat-ppo-formal-02-eval-v000/` 下同名文件；`H/supervision/qat-v0-engine-identity-01/result.json` 的零前向探针补证落权身份，不是历史回合重跑。

## Q3：冻结教师在当前PPO中具体参与哪里？【优先】

报告明确PPO400不是正式学生的续训起点。请确认教师仅用于预先生成监督轨迹，还是也在在线PPO中参与奖励、KL、辅助loss或动作指导。另请列出实际训练参数范围，区分30个FP32量化主权重与198项训练/同步参数，并引用相对高精度PPO500有意改变的配置。

答复：

- **教师角色：** 在正式学生的血缘中，PPO400 只离线提供成功轨迹的动作标签。学生是 `官方 Q0 → 低 LR 监督 QAT50 → 在线 v0`，只加载 QAT50 模型权重，AdamW 和调度器从零初始化。在线每轮由当前 Engine 重新采样，不回放教师轨迹。PPO400 不参与在线奖励、KL、辅助损失或动作指导。另有一次以 PPO400 初始化的监督诊断，不属于正式血缘。
- **实际奖励与 loss：** LIBERO 用成功终止产生的 `1.0 × termination` 与上次该值之差，无步惩罚；首次成功通常给 `+1`，纯超时无此奖励，不是用 `success_end` 当在线奖励。无奖励模型、无 KL 或熵奖励；PPO 按动作块重算 logprob，GAE `γ=.99, λ=.95`，policy ratio clip `[0.8,1.2]`。另对 rollout→actor 的重要性权重上限截为 1，再乘 advantage；这与 PPO ratio clip 不同。内置 value head 使用 Huber（`δ=10`）和 `±0.2` value clip。全局梯度裁剪 1.0，`update_epoch=1`。
- **参数与掩码：** 离线只训练前 15 层 MLP 的 **30 个 FP32 主权重张量**，并做有效动作元素掩码。在线 30 个仍是模拟量化子集，但 AdamW 实有 **198 个可训练张量**，即 190 个 actor 张量（18 层动作专家及其末端归一化、动作投影和时间 MLP）加 8 个 value-head 张量；包括未量化的末 3 层 MLP，视觉、词嵌入及 PaliGemma 主干冻结。实测 198 个键与选择性同步源键集合相同；不是 198 个量化点。在线 loss 的块级掩码保留首次结束所在块、忽略其后填充，和离线 `5×7` 掩码不同。
- **相对 PPO500 的变更：** 切换到 QAT50 起权，actor/rollout 均打开 fake-QDQ，actor 关闭 `torch_compile`，加 15 个 MLP 的专用 FSDP wrapper；训练初态限制到每任务 trial 20–35，改为 100 步与三个独立评估节点，保存原生 DCP 而不导出全量权重。基本 PPO 几何保持四 rank × 8 槽、每轮 32 条轨迹、全局 1536 行、每 rank `96×B4`；在线 actor/value 学习率仍为 `5e-6/1e-4`，`5e-7` 仅用于离线 QAT50。配置和 SHA 见 Q4；参数组/同步键可由 `F/evaluation/qat-ppo-formal-02/{checkpoint-v000-before.rank-0.json,actor-v0.rank-0.json,training-audit-v22.rank-0.json}` 复核。

## Q4：哪些SHA能唯一确定当前实际实现？

请引用不可变清单：QAT适配器、PPO入口、RLinf/PhyAI、配置、QAT50权重、norm、tokenizer、评估manifest。说明fake-quant前向格式、scale粒度、分块/补齐、反向处理、GELU和累积dtype，以及关闭量化后仍保留的FP32适配器与原生高精度路径有何区别。已有清单直接引用，不需重复打包大文件。

答复：

| 工件 | 实际绑定的 SHA256 或 Git 提交 |
| --- | --- |
| `S/fake_fp8.py` | `b6e53819a60485ac4ff93e2535743c89383f21c236858219efdc0930af1b3a85` |
| `S/run_qat_ppo_formal.py` | `c60775854fd026a6c19e670eec050748abad0edbd27d888b9aa2c63a72e73bc9` |
| `S/formal_evaluation.py` | `02602713df47a188f2cf7f37a24ce4918e3b05a4aa6f2af56b3e19389e247738` |
| RLinf / PhyAI | Git `534de60e5086563db5ffd2b1eecc30d0897bb238` / `747da4d2ef28a1d3cd88a58c57f5c26220e610fc`；另有源树和安装回执 |
| `S/experiment.json` / 正式 `effective_config.yaml` | `15ce5d971efcb0959cfd316d7c0b7ec490a88a2a0228fc86d53476146554d467` / `a1d051a5d20436d9812da0aa2e8cd22396d717d822a1da6b88a69350e684568c` |
| 高精度 PPO500 生效配置 | `24a81ca088ecc9ecc8076a01806ac1e2f0548a8d9aaaff61636e3929e81ed43b` |
| `H/supervised/qat-low-lr-01/checkpoint_0050.pt` | `a82788f3a5020796df766ef68a58e4fb79c6c1ab66a06efdb444c9b3cb50a25d` |
| `norm_stats.json` / `paligemma_tokenizer.model` | `dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1` / `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` |
| [冻结评估配对清单](2026-12-16-pi05-libero-ppo/ppo500/results-formal-03/q0_high_precision_500/eval_manifest.json) / 正式 v0 DCP 节点清单 | `6e305d67b31d37bcae80fa01a2e58ddbe0c690018a39547ff082571330d18612` / `4e4fa29cf9ead5eda709ad8756d540874d46fbf81e78fd9053e5346320858b48` |

- **绑定证据：** 正式 `admission.json` 绑定入口和主要源码；四份 `actor-v0.rank-*.json` 与 v0 `result.json` 直接绑定适配器与 norm。tokenizer 经 `H/preflight/assets_verified.json` 及离线资产接线间接追溯，不是运行回执中的直接绑定。权重使用已有启动摘要，没有为本次交接重哈希大文件。
- **数值与补齐：** 前 15 层动作专家的 30 个投影、60 个 QDQ 点：FP32 中计算分离梯度的 `scale=max(amax,1e-12)/448`，权重按整张矩阵、激活按单样本 10 token × 通道定标；截到 `[-448,448]` 转 E4M3FN，再反量化。目标 GEMM 在禁用 autocast 的 FP32 路径执行；GELU 使用 exact，按适配器规则在特定中间点转回输入 dtype。反向为恒等 STE，不量化目标层梯度与 Adam 状态；其余模型并非全 FP32。正式 rollout 固定真实 B8，独立评估 B1；`B5→B8` 的 QDQ 后按容量补齐是单独探针，不能说正式链路用了它。见 `S/fake_fp8.py:87–119,229–270` 和 `S/qat_ppo_once_rollout.py:262–293`。
- **关量化的含义：** 关闭 QDQ 仍保留改写前向的 FP32 投影和 exact GELU。原生高精度基线走原生 dtype 和 GELU 路径（RLinf 相关分支用 tanh 近似），不能把两者视为逐比特同一对照。
- **迁移范围：** 公开分支已有基线配置、源码核验记录及 [新机指南](../NEW_MACHINE_EXPERIMENT_GUIDE.md)，本分支未见本次正式 QAT 驱动和 fake-FP8 适配器的原件。最小代码包需包含正式 admission 列出的源码、运行回执另绑的适配器及依赖、冻结和生效配置；资产包另带预检清单。只交接这些文件的索引，不上传大权重或私有资产。

## Q5：最终教师数据与监督验证口径是什么？

当前报告为训练103条、验证28条末态成功轨迹，4,944与1,344个有效块。请给训练/验证/开发/正式评估的实际划分、互斥检查和清单SHA。完整验证实际使用多少块，噪声和时间如何固定？请与旧Thor的58样本方案分开。请引用masked flow-matching目标、真实执行5步×7维、模型动作归一化/output transform和尾部有效mask的实现。

答复：

- **划分和互斥：** 每任务 trial `0–19` 正式评估、`20–35` 训练、`36–39` 监督验证、`40–43` 开发、`44–49` 保留未用。按真实初态 SHA 核对五组两两无交集；200 条教师候选恰为训练池 160 条 + 验证池 40 条。只取末态成功的整回合：训练 103 条（4,944 块），验证 28 条（1,344 块），不补采；例如任务 2 的验证候选没有末态成功。在线训练有意共用训练初态池，但采样新轨迹。教师 `H/teacher/collection-01/manifest.json` SHA 为 `1ff8cab85f49f55f782e049c4a97bf94bd361257329b6677c72fee65c7032536`，初态 `H/preflight/initial_state_manifest.json` 为 `065b5b6c6864d89f27da222a0385ada69b75aabd1b65ca38758e944c1aba4140`。旧 Thor 的 58 样本不参与本方案。
- **验证口径：** 固定遍历 1,344 块。按块索引 `i` 使用 CPU seed `20261216+i` 生成 FP32 Gaussian noise，并在隔离 CPU RNG 中按相同索引 seed 生成 `t=.001+.999×Beta(1.5,1.0)`。候选复用相同逐块噪声和时间，验证无梯度；对 47,040 个有效元素加权平均 MSE，不按任务成功率平均。见 `S/model_utils.py:42–61`、`S/supervised.py:367–399`。
- **真实动作与损失：** 保存原始观测和模型空间 `[1,10,32]` 动作，单独保存经 output transform（含反归一化）后实际执行的 `[1,5,7]` 动作。用模型空间教师动作 `a` 构造 `x_t=(1−t)a+tε`，学生预测速度 `ε−a`；MSE 只在 `[:, :5, :7]` 的 35 个有效元素计算，未执行的后 5 步和填充维不计。完整教师回合固定 240 步、48 块，不因成功提前结束。`H/teacher-roundtrip/all-200-01/{result.json,checks.jsonl}` 对 9,600 块核过生产输入/输出变换，重解码动作最大绝对差为 0；这是记录变换核验，不是教师重跑。见 `S/collect_teacher.py:55–110`、`S/dataset.py:34–39,80–119`。
- **选点：** 原始 `5e-6` 预热在 `0/50/100/200` 中按完整验证 loss 最小、同分取早，选到 QAT200。低 LR 候选是从同一 Q0、同 seed 重开、只把监督 LR 降到 `5e-7` 的独立对照，预先固定第 50 步，不从 QAT200 续训，也不按验证 loss 重选。低 LR QAT50 的验证 loss 高于原 QAT50，但通过预设闭环门槛：相对直接量化 Q0 的 171/149，候选为 172/158。见 `H/supervised/qat-low-lr-01/{design,training-pair,summary}.json` 与 `H/evaluation/qat-low-lr-formal-independent-01.json`。

## Q6：正式运行的预算、计数和恢复能力如何落账？

请引用当前有效预算和节点计划：总执行预算、实际已耗、失败尝试时间、保存/评估节点、停止条件。单步、两步、十步诊断更新与正式100步曲线应分开累计。请说明v0及后续节点的DCP保存/独立恢复证据，以及用户要求暂停时如何先保存最新状态。区分运行时采样监管与硬限制，不把瞬时余盘当成全程硬保留。

答复：

- **预算与耗时：** 正式试次最多 100 次真实更新、3,200 条轨迹，外层 36 小时（含节点停顿），每个独立评估最多 6 小时。截至 Q1 快照，正式 `02` 已耗约 3 小时 5 分，壁钟剩余约 32 小时 55 分，不是 ETA；v0 评估实耗约 1 小时 28 分。`01` 在 Ray 地址文件写入阶段失败，约 40 秒，零更新；人工另开 `02`，未自动重启。
- **计数不混合：** 已通过的独立诊断 `qat-ppo-once-04`（1 步/32 条，674 秒）、`qat-ppo-two-01`（2 步/64 条，1,021 秒）、`qat-ppo-ten-02`（10 步/320 条，2,604 秒）合计 13 步/416 条，**不计入正式 100 步曲线**。`qat-ppo-ten-01` 在 v0 前向见证失败，约 500 秒，不计入已验收更新。正式已验收数与采样在途数见 Q1。
- **保存、评估和暂停：** `v0/v50/v100` 先发布见证、保存原生 DCP，再由独立进程核验读回并评估同一套 200 回合；v100 不再更新。截至快照只通过 v0，评估核对模型、AdamW、调度器以及四 rank RNG；没有从正式 v0 启动新训练 actor 或验证恢复后下一步更新。现驱动只在三个节点保存，没有“信号到达后自动另存最新状态”的机制。若后续要求保住最新状态再停，现有方案可等下一既定保存节点完成；非节点就地保存及续训需另行批准并实现、验收。直接取消不会生成额外 checkpoint，也不能保证非节点进度可恢复。
- **资源保护：** 每 15 秒采样：逻辑文件量上限 220 GiB、后端可用下限 50 GiB、每 GPU 已用上限 72 GiB、宿主有效内存上限 400 GiB；超限、硬错误或壁钟超时停机，不自动重启。Q1 采样约 176.8 GiB 逻辑量、134.3 GiB 后端可用，未触发门槛。这不是写前限额，无法阻止两次采样间短时越界，也不保证外部写入或宿主硬保留。
- **证据：** 正式及评估 `F/supervision/<attempt>/{resources.jsonl,process.json}`，评估另有 `exit.reserved`；失败与诊断终态见相应历史 `supervision/<attempt>/exit.json`。节点和取消路径见 `S/formal_nodes.py:71–100`、`S/qat_ppo_formal_workers.py:55–105`、`S/run_qat_ppo_formal.py:29–40`；DCP manifest SHA 见 Q4。

## Q7：哪些证据能在另一台机器上独立复核？

高精度归档有原始评估和部分验收JSON；最新QAT/在线PPO的许多证据仍只列原机器路径及SHA。请给最小可获取索引：逐更新/四rank计数、实际同步、逐episode身份及噪声、监管退出和资源、checkpoint清单及独立恢复回执。不能公开的材料可标注；不要重建丢失日志，也不把报告陈述当成重新核验。

答复：

- **已公开原件：** 固定提交 `4df314fcd45ef65b879efc4cc100507432b0ce89` 的 [高精度 PPO500 主工件目录](https://github.com/rebecca26358/pi05-libero-assets/tree/4df314fcd45ef65b879efc4cc100507432b0ce89/experiments/2026-12-16-pi05-libero-ppo/ppo500/results-formal-03/q0_high_precision_500) 含 `updates.jsonl`、四 rank 优化器日志、评估清单和逐回合账本；[PPO400 发布件](https://github.com/rebecca26358/pi05-libero-assets/releases/tag/experiment-20261216-pi05-ppo400-v1) 可按已有清单验收。公开 QAT 报告和周报是摘要，不等同于本轮的原始账本。
- **原机证据最小索引（尚未上传原件）：**

  | 要复核什么 | 最小工件（`F/`、`H/` 见页首） |
  | --- | --- |
  | 更新计数及采样 | `F/evaluation/qat-ppo-formal-02/` 下的 `admitted-trajectories-v*.json`、`intent-update-v*.json`、`training-audit-v*.rank-*.json`、`optimizer-after-v*.rank-*.json` 与四份 `actor_optimizer_rank_*.jsonl` |
  | 实际同步和见证 | 同目录 `actor-v*.rank-*.json`、`rollout-v*.rank-*.json`、`witness-v*.rank-*.json` 及 `witness-change-v*.json` |
  | 评估身份、噪声和结果 | `F/evaluation/qat-ppo-formal-02-eval-v000/{run.json,sync.json,episodes.jsonl,result.json}`，以及 `F/supervision/qat-ppo-formal-02-eval-v000/{process.json,exit.reserved,resources.jsonl}`；v0 的结果 SHA 为 `88019c676d696889a9e99e5bd59b65afe59b59c76ece5e60022da408cd67c0fb`，逐回合账本为 `675b15d1bdecf16201daa818676f83da4ff993cfa1afedec78e6ccbbb79fa5ec` |
  | 保存、状态读回和历史独立恢复 | 正式 `checkpoint-v000-manifest.json` 及保存前后四 rank 回执；历史 `H/evaluation/qat-ppo-v10-restore-01/result.json`（`347d124b39958744dff49f3ab9f78cc7f832790af62f391fe8631a096ef16456`）和 `H/supervision/qat-ppo-v10-restore-01/independent-restore-audit.json`。历史结果只证明新 actor 从 DCP 恢复到 step 10、零新增更新。 |
  | 启动、环境与资源 | 正式 `admission.json`、`effective_config.yaml` 和 `F/supervision/qat-ppo-formal-02/{admission.json,process.json,resources.jsonl}`，配套 `H/preflight/` 下的源码、资产和初态清单 |

- **尚缺或未核验：** 未交付原机证据的公开可下载包，未核验完整 runner、环境和采样状态跨机器续训。清单与小回执可以核对身份；要真正重读 DCP，还需按清单迁移并逐件校验 `.metadata` 和四个分片。带私有配置的原件须经授权后走受控交付；不公布凭据或私有位置，不根据摘要补造旧日志。
- **既定交付：** 同一驻留试次完成 100 次更新、3,200 条轨迹、三个原生 DCP 节点及各 200 回合，报告 `success_once`/`success_end` 和四 rank 终态审计；资源触限或用户要求停止遵循 Q6 的边界，不自动扩至 500 步，不默认公开权重。

## 回填方式

优先回答Q1–Q3，其余可引用现有材料。保留本文件的问题，在答复处填写；也可在同目录新增 `EXPERIMENT_HANDOFF_ANSWERS.md` 并注明依据的提交。每个新发现标注实际核查时间，区分原始证据、报告陈述和推测。
