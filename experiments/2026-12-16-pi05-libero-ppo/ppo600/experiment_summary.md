# RLinf–PhyAI π0.5 在线PPO实验结果总结

记录日期：2026-12-16。当前实验已按用户要求停止，不再自动续训。本总结覆盖已验收的500步主实验、后续550步评估以及formal02在564步的实际停止状态；没有600步结果。

## 1. 核心结论

- 已完成并验收原500次真实PPO更新，训练轨迹16000条；从500步完整恢复后的formal02新增64次真实更新、2048条轨迹，最终持久化累计更新号为564。
- 在同一冻结200回合清单的七次完整评估中，**400步综合表现最好：success_once为88.0%，success_end为71.5%**。once与500步并列最高，end与550步并列最高，并非两项独占第一。
- 相对初始SFT模型，400步once增加4.5个百分点，end增加0.5个百分点；500步once增加4.5个百分点，但end下降3.0个百分点。550步once增加1.0个百分点，end增加0.5个百分点。
- loss整体有限，但成功率不随训练步数单调提高；不能用loss稳定替代能力评估，也未进行多训练seed或显著性检验。
- 最新完整恢复点为550步。551…564的14次更新有真实账本和优化器证据，但没有对应完整检查点，不能从564步完整恢复。

## 2. 实验设置与真实更新口径

| 项目 | 本次实际设置 |
|---|---|
| 模型初始化 | 官方π0.5 LIBERO SFT，`RLinf/RLinf-Pi05-LIBERO-SFT`；0步指尚未进行本次PPO，并非随机初始化或从未训练的模型 |
| RLinf固定提交 | `534de60e5086563db5ffd2b1eecc30d0897bb238` |
| PhyAI固定提交 | `747da4d2ef28a1d3cd88a58c57f5c26220e610fc`，递归子模块固定 |
| 硬件 | 单节点，4张NVIDIA A100-SXM4-80GB |
| 任务 | LIBERO Spatial，10个任务 |
| 在线采样 | 真实`phyai.engine.Engine`，PI05路径；每轮同步当前权重 |
| 训练并行 | 4个环境rank，每rank 8槽；每更新32条首次完成轨迹，包括超时失败 |
| 控制与批次 | 每轮240控制步，48块×5动作；全局1536行，每actor rank 384行 |
| 优化器更新 | micro_batch_size=4，每rank 96次microbatch累积，update_epoch=1；每rank每轮一次真实optimizer.step |
| PPO | GAE，gamma=0.99，lambda=0.95，clip low/high=0.2/0.2 |
| 学习率 | actor 5e-6，value 1e-4；constant scheduler，warmup=0 |
| 采样修正 | recompute_logprobs=true，importance_sampling_fix=true，IS clip=1.0 |
| 精度 | 原生选择性BF16/FP32；关闭AMP autocast与grad scaler，不是全FP32 |
| 种子 | 训练seed=0，actor seed=42，eval_seed=20261214 |

每轮只计每槽首次terminated或truncated；终止后的padding、重复done与初始done不形成额外训练轨迹。四actor rank共同构成一次分布式PPO更新，不能算作四次独立更新。真实更新由optimizer pre/post、Adam step、scheduler及持久化账本共同证明，没有额外PPO优化器冒烟更新。

## 3. 全部完整评估结果

评估使用同一冻结清单：10任务×20初态=200回合，四rank各50回合。每回合完整运行240步，首次成功后不停止；七字段身份与初态哈希固定。后续检查点均先完整保存，再同步对应权重并评估。

- **success_once**：回合中至少成功一次。
- **success_end**：最终时刻仍成功，对应原生success_at_end。
- **曾成功但末态失败**：once成功数减end成功数。

| 累计更新 | success_once | success_end | 曾成功但末态失败 | once相对0步 | end相对0步 |
|---:|---:|---:|---:|---:|---:|
| 0（初始SFT） | 167/200（83.5%） | 142/200（71.0%） | 25 | — | — |
| 100 | 166/200（83.0%） | 140/200（70.0%） | 26 | -0.5个百分点 | -1.0个百分点 |
| 200 | 155/200（77.5%） | 123/200（61.5%） | 32 | -6.0个百分点 | -9.5个百分点 |
| 300 | 165/200（82.5%） | 136/200（68.0%） | 29 | -1.0个百分点 | -3.0个百分点 |
| 400 | **176/200（88.0%）** | **143/200（71.5%）** | 33 | +4.5个百分点 | +0.5个百分点 |
| 500 | **176/200（88.0%）** | 136/200（68.0%） | 40 | +4.5个百分点 | -3.0个百分点 |
| 550 | 169/200（84.5%） | **143/200（71.5%）** | 26 | +1.0个百分点 | +0.5个百分点 |

共完成7次独立评估调用、1400个评估回合；使用同一清单，不能当成1400个互相独立的统计样本。564步未进行评估，不能把550步结果标成564步结果；600步评估未执行。

400→500：once持平，end少7回合、下降3.5个百分点。500→550：once少7回合、下降3.5个百分点，end多7回合、提高3.5个百分点。400→550：once下降3.5个百分点，end持平。因此延长至500/550并没有带来两项指标的共同改善。

## 4. 逐任务结果

每格为once成功数/end成功数，两者分母均20。任务ID沿用实际冻结清单，不根据文字描述重新排列。

| task_id | 0步 | 100步 | 200步 | 300步 | 400步 | 500步 | 550步 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/5 | 20/17 |
| 1 | 20/20 | 19/18 | 12/11 | 17/17 | 15/15 | 19/19 | 20/20 |
| 2 | 19/14 | 16/2 | 19/0 | 20/14 | 19/10 | 20/19 | 16/11 |
| 3 | 17/10 | 20/17 | 18/17 | 19/17 | 19/19 | 19/19 | 18/17 |
| 4 | 18/9 | 17/9 | 15/6 | 13/2 | 16/11 | 17/10 | 17/12 |
| 5 | 18/17 | 4/4 | 8/6 | 15/9 | 17/6 | 18/12 | 20/15 |
| 6 | 13/13 | 20/20 | 20/20 | 20/20 | 20/15 | 20/20 | 18/18 |
| 7 | 20/19 | 20/20 | 20/20 | 20/20 | 20/18 | 20/13 | 19/13 |
| 8 | 19/17 | 19/19 | 20/20 | 19/15 | 20/20 | 20/17 | 19/18 |
| 9 | 3/3 | 11/11 | 3/3 | 2/2 | 10/9 | 3/2 | 2/2 |

主要现象：task0在500步出现“once仍20/20、end降到5/20”，550步end恢复至17/20；task2从500到550的end由19降到11；task9在550步仍仅2/20。不同任务变化方向不同，总体成功率不能代表每个任务均改善。

## 5. 运行阶段、训练轨迹与保存

| 阶段 | 实际完成更新 | 本阶段训练轨迹 | 最终状态 |
|---|---|---:|---|
| 原500步formal03 | 1…500，共500次 | 16000 | 主exit_code=0；真实工件验收通过 |
| 首次续训formal01 | 501…540，共40次 | 1280 | 外部SIGTERM中断；发送者未知；没有新完整检查点 |
| 用户授权重启formal02 | 501…564，共64次 | 2048 | 本次按用户要求停止；550保存与评估已完成 |

formal01失败段40次更新属于单独尝试，不加进formal02完成次数。正式血缘账本为原500＋formal02新64，共564次更新、18048条训练轨迹；不把formal01额外1280条混入此数。

原500轨迹分类：仅terminated 11245、仅truncated 4747、both 8。formal02分类：仅terminated 1522、仅truncated 526、both 0。两段各自分类之和均与账本一致。

保存状态：

- 原100、200、300、400、500步五份完整检查点全部保留；原500工件已验收。
- formal02仅新增550步完整检查点，六文件合计16134628955字节，含四rank DCP、metadata与full_weights。
- DCP包括模型、optimizer、scheduler与四actor rank RNG；full_weights不能替代完整恢复。
- 551…564共14次更新未保存。没有564或600检查点，没有600评估。
- 500→formal02的实际四rankGPU恢复验收通过：675个模型张量、198组Adam状态、参数组、scheduler与对应RNG和源一致，验证前后RNG不变。
- 原生DCP不含环境/采样端私有RNG及模拟器状态，恢复不保证与不停机训练逐比特等价。

## 6. Loss与数值观察

四rank指标已经allreduce，每个完成更新只取一份全局统计样本。总loss按`96×actor/total_loss`展示，约等于policy loss＋value loss；梯度是裁剪前范数，不能因大于clip_grad=1就认定异常。IS clipping与经典PPO clipping不同；更新前KL或经典clip为0不证明更新后没有漂移。

| 指标均值 | 原500步末50（451…500） | formal02末50（515…564） | formal02末10（555…564） |
|---|---:|---:|---:|
| policy loss | -0.170318371 | -0.162130207 | -0.151426223 |
| value loss | 0.027314665 | 0.028445443 | 0.031300522 |
| 96×total loss | -0.143003710 | -0.133684766 | -0.120125704 |
| explained variance | 0.518686894 | 0.517090207 | 0.493392843 |
| grad_norm（裁剪前） | 4.779189892 | 4.534663796 | 4.879752278 |
| IS clip fraction | 0.471145838 | 0.480134552 | 0.480707470 |

所有已完成更新的指标有限。formal02最近50步的后25步相对前25步，value loss均值0.027380800→0.029510085，梯度4.427504034→4.641823559，解释方差0.529776020→0.504404395，IS clip 0.481640627→0.478628477。仅作描述性趋势，不据此自动调参或推断停止原因。

停止后仅使用CPU分析器将累计曲线/CSV刷新至564步；滚动均值在501重新起算，末10/50仅使用formal02，不混入失败formal01。原500步曲线仍保留。

![累计1…564步loss及25步后向滑动均值](results-formal-02/resume500_high_precision_600/loss_assets/loss.png)

图标题中的“no training executed”指分析器不执行训练，不否定输入账本中的真实更新。

## 7. 与PhyAI官方联合训练结果的关系

官方[2026 Oct Update第3节](https://mingti-org.github.io/phyai-blog/blogs/261010-october-update/)及[RLinf集成PR #1587](https://github.com/RLinf/RLinf/pull/1587)公布：

| 官方联合训练指标 | HF后端 | PhyAI后端 | 改善 |
|---|---:|---:|---:|
| 8×H800，π0.5，LIBERO-Spatial，500步训练平均success_once | 86.84% | 87.97% | 约+1.1个百分点 |
| 4×H800，关键路径预测耗时 | 142.57秒 | 68.74秒 | 2.07倍加速 |
| 4×H800，完整RL步平均耗时 | 772.45秒 | 657.79秒 | 耗时降低14.8% |

官方成功率比较采用按global step对齐的拼接HF参考，统计的是训练过程平均success_once，不是本实验冻结200回合的最终评估；未给出success_end或同一初始模型训练前后的配对评估。四卡耗时profile与八卡500步训练也是两个实验。

本实验400步once=88.0%与官方87.97%在数值量级上接近，但硬件、训练并行与统计口径不同，不能因此声称已复现官方训练曲线、获得官方同等能力或证明PhyAI相对HF的加速/准确率增益。本实验没有相同配置的HF对照。RLinf通用π0.5 PPO Spatial 99.6%不是这份PhyAI联合训练结果，不作为本次验收线。

## 8. 用户停止与最终退出

用户明确要求停止后，2026-12-16T07:40:57.709847Z（北京时间15:40:57）核验独立driver PID1564062的命令、PPID及SID，仅向该driver发送SIGTERM，未向logger或其他实验发送信号。

主日志确认收到SIGTERM；本地日志器保留主退出状态：2026-12-16T07:41:10.530489Z结束，exit_code=-6，表示driver最终由SIGABRT终止。不能将其写成正常exit_code=0或600步训练成功；终止后的内部abort原因不作未验证推断。

最终更新账本连续501…564共64行。四rank末Adam step与scheduler均564、本地attempts均64，每rankjournal 194行（初始状态、恢复基线及64组pre/post/returned）。下一轮仅有sampling_weight_step=564的training_collected事件，没有565次优化器pre或完成更新；不计作565次更新。未生成training_completed或600结果，也没有伪造停止事件、补写训练账本。

小时Cron已取消，事件监控自然结束；两名残留同会话Ray代理经过身份核验后停止。07:42:34Z核查自有SID1564058进程数为0，GPU compute PID为空。临时Ray目录`/tmp/p5_q6qgres5`和旧失败目录保留作证据，不删除原检查点或日志。停止前1097个正式资源采样全部通过，最近样本无越线；这是周期快照，不是严格峰值证明。

停止后的源工件stat快照与恢复前指纹完全一致，原500账本SHA256不变。600步成功验收因用户停止而取消，不将停止状态套用为600合同通过。

## 9. 工件索引

以下相对路径以本总结所在目录为基准。

- [原500步完整实验报告、逐更新附录与全部来源](../ppo500/experiment_500.md)
- [原500步成功验收](../ppo500/manifests/formal03_artifact_acceptance_after_fsdp_name_fix.json)
- [原500步更新账本](../ppo500/results-formal-03/q0_high_precision_500/updates.jsonl)
- [原冻结200回合清单](../ppo500/results-formal-03/q0_high_precision_500/eval_manifest.json)
- [原400步完整检查点](../ASSET_MANIFEST.json)
- [原400步评估](../ppo500/results-formal-03/q0_high_precision_500/evaluations/step_400/summary.json)
- [formal02启动及实际恢复证据](results-formal-02/resume500_high_precision_600/startup_evidence.json)
- formal02最终64次更新账本
- formal02事件账本
- 550步完整检查点
- [550步评估汇总](results-formal-02/resume500_high_precision_600/evaluations/step_550/summary.json)
- [550步200回合账本](results-formal-02/resume500_high_precision_600/evaluations/step_550/episodes.jsonl)
- [停止时loss统计](results-formal-02/resume500_high_precision_600/loss_assets/loss_summary.json)
- [停止时累计loss CSV](results-formal-02/resume500_high_precision_600/loss_assets/loss.csv)
- [正式资源采样](results-formal-02/resume500_high_precision_600/resource_samples.jsonl)
- formal02主日志
- [主退出状态](logs/021_continuation.log.status.json)
- [监督索引及用户停止记录](manifests/supervision_formal02.json)
- [源完整恢复指纹](manifests/resume_source.json)

账本身份：

- 原500：`6fe191f6e25a7f56fdec53d484af2b40b65d6c1dbdc254f1743e4567275c6b58`。
- formal02最终64行：`384214cdbc521e6b3dc0cc887e09a3283f1e63ac3f32d7ef469196528f639419`。

## 10. 最终归档结论

本轮实验到此结束。原500步真实PPO训练与验收成立；formal02的550步保存和评估成立，564步更新账本成立，但没有564/600完整检查点或评估。400步是本次已评估检查点中的综合最佳，保留作后续研究参考；这一选择基于单seed固定清单，不是无偏泛化保证。所有结果与失败证据保留，未启动新实验或自动恢复。


## GitHub归档说明

本文件是原实验报告的归档副本；已归档的证据链接改为本分支内相对路径，未归档的原机器路径保留文字而不生成失效链接。原机器上的完整工件不受影响。

本次Release仅包含400步完整检查点（四rank DCP、metadata与full_weights），不包含其他步数检查点。550步完整检查点仍保留在原实验机器；564步没有完整检查点，600步没有执行。

未随本次发布上传的原路径：

- `logs/021_continuation.log`
- `results-formal-02/resume500_high_precision_600/checkpoints/global_step_550/actor/`
- `results-formal-02/resume500_high_precision_600/events.jsonl`
- `results-formal-02/resume500_high_precision_600/updates.jsonl`
