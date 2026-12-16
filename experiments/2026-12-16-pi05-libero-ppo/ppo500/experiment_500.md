# 正式03：500次真实PPO更新完整实验记录

## 1. 范围、目的与结论

本报告仅记录 `results-formal-03/q0_high_precision_500`（下称SOURCE），研究固定Q0初始化的RLinf–PhyAI在LIBERO Spatial上的500次PPO更新、固定清单评估和数值稳定性。依据已批准方案第1、5节，从真实持久化账本、事件、启动证据、检查点及评估回合重建记录。本次只做CPU只读分析、绘图和测试；没有启动训练、恢复、额外PPO更新、额外评估、UI或webserver，也没有修改原脚本、固定源码或原结果。

- SOURCE完成更新 **1…500**，采样权重版本 **0…499**，训练轨迹 **16000**。
- 六次评估为 **0/100/200/300/400/500**，每次200回合，共1200回合；五份检查点全部保留。
- 主作业exit_code=0。原私有验收器修正FSDP包装名称误判后，**344项CPU合同通过**，真实工件状态为 `artifact_contract_passed`。
- 400、500步success_once均176/200=88.0%；success_end从143/200=71.5%降至136/200=68.0%，少7个成功回合。不能宣称两项都退步或差异统计显著。
- 500相对本次SOURCE的Q0：once增加9回合（+4.5个百分点），end减少6回合（−3.0个百分点）。数值稳定不等于能力全面提升。

原始验收：[成功工件报告](manifests/formal03_artifact_acceptance_after_fsdp_name_fix.json)、[修复和验收边界](manifests/formal03_fsdp_name_fix_acceptance.json)。本次派生证据：[完整摘要](report-assets-500/evidence_summary.json)、[逐更新计数检查](report-assets-500/update_contract_checks.json)、[来源资产与六次原始回合检查](report-assets-500/source_assets_verification.json)。所有报告内相对链接均以本文件所在BASE为基准。

## 2. 固定源码、来源与私有环境

### 2.1 固定版本与递归gitlink

| 项目 | 固定身份与本地位置 |
|---|---|
| RLinf | commit `534de60e5086563db5ffd2b1eecc30d0897bb238`，tree `6841cbe3f2de4db046c8b0375e7cb69a1084f999`；src/RLinf-fixed；固定提交API归档，2748个blob已核验 |
| PhyAI | commit `747da4d2ef28a1d3cd88a58c57f5c26220e610fc`；src/PhyAI |
| PhyAI `.claude/skills/ncu-report-skill` | `74a12918e9f64d78036f14da5f8765e435b949a4` |
| PhyAI `third_party/mirage` | `c9d83035d2e79cf85ae6a1e5dcbb507c4f6bbe61` |
| mirage `deps/cutlass` | `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8` |
| mirage `deps/json` | `8c391e04fe4195d8be862c97f38cfe10e2a3472e` |
| mirage `deps/z3` | `f9176fb4b72156bb8ceca7ebe1b817d9e87baf85` |

以上身份来自[正式03预检](manifests/formal03_preflight.json)和[RLinf固定源码验明](manifests/verified_rlinf_source.json)，不是本次重新下载源码或修改gitlink的结果。

### 2.2 Q0、归一化、tokenizer与模拟器来源

来源发布为 `rebecca26358/pi05-libero-assets` 的 `snapshot-20261213-v1`。原始清单：[ASSET_MANIFEST](manifests/ASSET_MANIFEST.json)、[BUNDLE_MANIFEST](manifests/BUNDLE_MANIFEST.json)、[原验证](manifests/verified_assets.json)、[只读复核](manifests/reverified_assets.json)。本次又对现存模型4文件、LIBERO586文件、tokenizer1文件共591文件逐一计算全文件SHA256并核对清单，没有读取模型执行前向。

| 资产 | 固定来源/大小 | SHA256 |
|---|---|---|
| Q0 model.safetensors | 上游 `RLinf/RLinf-Pi05-LIBERO-SFT` revision `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d`；7473091464 bytes；来源清单812个张量 | `4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7` |
| norm_stats.json | 4507 bytes；actor.openpi_data的显式路径 | `dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1` |
| paligemma_tokenizer.model | 4264023 bytes；固定OpenPI原件，私有tokenizer加载路径显式接线 | `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` |
| 模型合并tar | 7473111040 bytes；来源归档，不是活跃模型张量大小 | `bf777a701444c9bd65f1efcd3ffa84d7fa6b94bf5b3052882d88576db289f638` |
| LIBERO来源tar.gz | 上游 `RLinf/LIBERO-assets` revision `3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f`；238897399 bytes；展开586文件422320979 bytes | `5b4469132968ebcd9c4705bc6063f4a09fb7637a0c02337cd15019c484f904cf` |

模型与LIBERO哈希是现存固定清单的本地字节匹配证据；tokenizer没有进行独立Hugging Face字节比较。原验收也不是独立在线/Q0来源鉴证。实际启动模型675个参数张量不能与来源文件812张量直接混同。

私有LIBERO配置在 runtime/libero-config，EGL厂商接线为 [nvidia-egl.json](nvidia-egl.json)。十个任务的BDDL及pruned初始状态路径/哈希见[私有资产接线](manifests/private_asset_wiring.json)，该文件里的早期pending字段不应当作最终失败：后续正式启动、完整回合及验收另有实际证据。

### 2.3 环境和依赖版本

单节点Linux；私有解释器 `runtime/venv/bin/python`，Python3.12.12（GCC10.2.1构建）。正式启动实际使用四张 **NVIDIA A100-SXM4-80GB**，逻辑卡0…3；actor/env/rollout均四rank共置，每个组件一rank一卡。启动证据每个actor world_size=4，CUDA/NCCL allreduce之和4.0。不能把CUDA逻辑卡号解释成宿主机物理编号。

| 核心依赖 | 正式记录版本 |
|---|---|
| Torch / torchvision / torchaudio | 2.11.0+cu128 / 0.26.0+cu128 / 2.11.0+cu128 |
| CUDA Toolkit / cuDNN / NCCL包 | 12.8.1 / 9.19.0.56 / 2.28.9 |
| PhyAI / phyai-ext / phyai-kernel | 0.1.0 / 0.1.0 / 0.1.0，固定源码私有构建 |
| flashinfer-python / Triton | 0.6.17 / 3.6.0 |
| Ray / Transformers / tokenizers | 2.61.0 / 4.53.2 / 0.21.4 |
| NumPy / SciPy / ml-dtypes | 1.26.4 / 1.17.1 / 0.5.4 |
| JAX / jaxlib / orbax-checkpoint | 0.5.3 / 0.5.3 / 0.11.13 |
| MuJoCo / robosuite / rlinf-libero / rlinf-openpi | 3.3.7 / 1.4.1 / 0.1.3 / 0.1.1 |
| matplotlib | 3.11.2；本次CPU绘图使用Agg |

依据[版本与元数据审计](manifests/formal_dependency_metadata_audit_after_native.json)、[约束](runtime_constraints.txt)、[PhyAI私有安装报告](manifests/phyai_private_install_report.json)。元数据审计并非零问题：记录了部分未安装可选依赖，以及rlinf-openpi要求Torch2.7.1、PhyAI要求Transformers5.8.1与本实验版本不一致。实际采样路径通过预检和正式03不等于所有可选功能都通过，不能声称整个依赖元数据完全满足。

启动设置 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、JAX CPU、线程数1；独立HOME/cache/Ray临时目录；私有CUDA与cuDNN先于系统库。具体环境见原launch.sh。本次分析则强制 `CUDA_VISIBLE_DEVICES=''`、`PYTHONDONTWRITEBYTECODE=1`。

### 2.4 实际精度，不是全FP32或AMP全BF16

配置 `actor.model.precision=null`、FSDP mixed_precision的param/reduce/buffer dtype均null；amp_autocast和grad_scaler均关闭。实际模型路径保留选择性BF16/FP32：

| actor启动参数dtype | 张量数 | 元素数 | bytes |
|---|---:|---:|---:|
| torch.bfloat16 | 545 | 3233713264 | 6467426528 |
| torch.float32 | 130 | 122475169 | 489900676 |
| 合计 | 675 | 3356188433 | 6957327204 |

其中可训练参数198张量、432853025元素、1108557956 bytes；FSDP策略为NO_SHARD、use_orig_params=True，无CPU offload、无gradient checkpointing。PhyAI Engine内部模型的实际dtype分布另存于[启动摘要](report-assets-500/evidence_summary.json)，不能用其重排后的张量数量直接替代actor参数数。Bucket权重同步dtype=null，保留原dtype；不是用低精度压缩同步代替正式路径。

## 3. 训练、真实更新与评估协议

完整实际配置：[effective_config.yaml](results-formal-03/q0_high_precision_500/effective_config.yaml)，与[composed_config.yaml](results-formal-03/q0_high_precision_500/composed_config.yaml)分开保留。

### 3.1 几何与32轨迹定义

- 训练四rank×8槽=32；单pipeline stage；每轮48个动作块×5个控制动作=240控制步。
- 每槽只计首次terminated/truncated，长度到首次完成；同槽后续done及240步填充不会形成新轨迹。两标志同一步发生者单独计both；每轮仅terminated+仅truncated+both=32。
- 固定原生chunk-level loss mask排除首次完成后的填充；完整48块仍用于传输，不能把所有done次数或32×240步当轨迹数。
- 48×32=1536全局chunk行；每rank384行，micro_batch_size=4，因而每rank96个microbatch累积后仅执行一次真实optimizer.step。四rank这一次是同一个分布式更新，不是四个独立PPO步，也不是96次优化更新。
- 真实动作遵循actor设置5动作/块、3步去噪。effective_config里rollout.model仍保留10动作/5步等默认字段，不能据此误写运行行为：原PhyAI worker以actor模型配置构建采样路径。
- 采样经真实 `phyai.engine.Engine` 的PI05路径，FlashInfer paged attention FA2、GEGLU及精确GELU配置，fallback=error；CUDA graphs关闭。每轮真实BucketWeightSyncer热同步，Engine版本必须等于sampling_weight_step。
- 环境发出来源rank/slot/step，actor消费后按真实source_rank与环境端逐字段核对长度、首次终止/截断及版本；四个来源rank唯一、每来源八槽。原生least_loaded允许actor rank与来源rank不同。本次500行真实账本出现全部24种来源排列。

### 3.2 PPO与优化器

| 设置 | 实际值 |
|---|---|
| 总预算 / update_epoch / global_batch_size / micro_batch_size | 500 / 1 / 1536 / 4 |
| advantage / normalization / 聚合 | GAE / True / token-mean |
| gamma / gae_lambda | 0.99 / 0.95 |
| PPO clip low/high / value_clip / huber_delta | 0.2 / 0.2 / 0.2 / 10 |
| importance_sampling_fix / clip / recompute_logprobs | True / 1.0 / True |
| kl_beta / entropy_bonus / critic_warmup_steps | 0 / 0 / 0 |
| actor LR / value LR | 5e-6 / 1e-4，账本恒定；scheduler缺省constant、warmup0 |
| AdamW beta1/beta2 / eps / weight_decay / clip_grad | 0.9/0.95 / 1e-8 / 0.01 / 1.0 |
| 训练seed / actor seed / eval_seed | 0 / 42 / 20261214 |
| train_expert_only / LoRA / critic输入detach | True / False / False |

每轮顺序：资源检查→设权重版本→同步→环境与PhyAI采样→消费并持久化来源摘要→精确来源校验→GAE→arm真实更新→原生训练→核对真实pre/post hooks、Adam step与scheduler→fsync更新账本。没有追加optimizer冒烟更新。

### 3.3 固定评估与先保存再评估

Q0先同步、评估200；后续每100个**完成更新**先成功保存完整checkpoint，再同步对应新权重、评估同一200回合。save_interval=-1阻止重复原生周期保存；val_check_interval=100；保留五份；resume_dir和ckpt_path均null。

每次四rank各50回合、十任务各20回合，唯一(task_id,trial_id)共200项。每回合完整240步，不在首次成功时停止；从原final_info取success_once和success_end（最终时刻成功），曾成功但最终失败=once_count−end_count。配置中eval的20并行槽和2400 rollout horizon是原生配置几何，不能替代私有合同的200回合总数和单回合240步。

[eval_manifest.json](results-formal-03/q0_high_precision_500/eval_manifest.json)在本SOURCE的Q0形成并冻结；七字段为task_id、trial_id、seed、simulator_seed、slot、initial_state_sha256、rank。种子包含rank与模拟器seed，初始状态内容摘要固定。六次原始episodes逐一重读后，七字段按(task_id,trial_id)排序均与清单相同，回合数/唯一性/240步/权重版本及总体计数均匹配。评估RNG隔离并恢复，actor optimizer/scheduler状态评估前后必须相等；没有用早期attempt的Q0重定义本次基线。

## 4. 主作业时间、更新证据与检查点

### 4.1 主起止与更新计数

主日志、[主状态](logs/100_formal03_q0_high_precision_500.log.status.json)：

- started：`2026-12-14T12:14:51.363916+00:00`（UTC）；北京时间2026-12-14 20:14:51.363916。
- ended：`2026-12-15T08:58:57.028686+00:00`（UTC）；北京时间2026-12-15 16:58:57.028686。
- 总墙钟约20小时44分5.665秒；这是主作业整体时间，包含初始化、编译、训练、保存、评估与清理，不是纯optimizer耗时。
- exit_code=0，主pid=295998；[监督进程记录](manifests/formal03_process.json)started略早，为12:14:51.332974 UTC，不能与主状态混同。

[updates.jsonl](results-formal-03/q0_high_precision_500/updates.jsonl)恰好500行；events.jsonl共2028事件：weight_sync505、training_collected500、optimizer_returned500、update_completed500、checkpoint_started/completed各5、evaluation_started/completed各6、training_completed1。边界事件没有墙钟字段，不能为每个checkpoint或评估编造精确起止时间；[派生事件摘要](report-assets-500/evidence_summary.json)保留原行号顺序。

总计仅terminated11245、仅truncated4747、both8，三类合计16000。四rank的每行pre_calls/post_calls均为1，**它们是本轮计数，不是累计500**；每rank累计500组真实pre/post配对由独立journal与验收证明。最终每rankcompleted/attempts/training_attempts=500，198组Adam step均500，scheduler_last_epoch=500，optimizer身份一致，无失败状态。

| rank | 独立journal | 完成post配对数 | 第500轮pre/post | Adam step（198组） | scheduler last_epoch |
|---|---|---:|---|---|---:|
| 0 | [rank0](results-formal-03/q0_high_precision_500/actor_optimizer_rank_0.jsonl) | 500 | 1 / 1 | min=max=500 | 500 |
| 1 | [rank1](results-formal-03/q0_high_precision_500/actor_optimizer_rank_1.jsonl) | 500 | 1 / 1 | min=max=500 | 500 |
| 2 | [rank2](results-formal-03/q0_high_precision_500/actor_optimizer_rank_2.jsonl) | 500 | 1 / 1 | min=max=500 | 500 |
| 3 | [rank3](results-formal-03/q0_high_precision_500/actor_optimizer_rank_3.jsonl) | 500 | 1 / 1 | min=max=500 | 500 |

本次又对全部500行四rank计数进行只读交叉核对；没有重放这些hooks。每轮的真实指标和轨迹细目见本报告末尾500行附录；所有诊断原值见CSV/原账本。

### 4.2 五份检查点实际大小

下表为文件逻辑字节之和，含隐藏.metadata；不是磁盘块占用、显存或进程峰值。每份由四个DCP shard、一个.metadata、一个full_weights.pt组成。

| 完成步 | 原生检查点目录 | 总bytes（GiB） | DCP bytes | full_weights.pt bytes |
|---|---|---:|---:|---:|
| 100 | global_step_100 | 16134628948（15.026544） | 9177080914 | 6957548034 |
| 200 | global_step_200 | 16134628948（15.026544） | 9177080914 | 6957548034 |
| 300 | global_step_300 | 16134628948（15.026544） | 9177080914 | 6957548034 |
| 400 | [global_step_400](../ASSET_MANIFEST.json) | 16134628948（15.026544） | 9177080914 | 6957548034 |
| 500 | global_step_500 | 16134628948（15.026544） | 9177080914 | 6957548034 |

DCP是完整模型/optimizer/scheduler/四rank RNG恢复资产；full_weights是模型导出，不能代替完整恢复。五份每个文件的全字节SHA256见[工件索引](report-assets-500/artifact_index.json)与SHA256SUMS。哈希只是字节身份，不是完整DCP张量/Adam数值验收。

## 5. 六次评估结果

### 5.1 总体

| 完成步 | 原始汇总 | success_once | success_end | 曾成功但最终失败 |
|---|---|---|---|---:|
| 0 | [Q0](results-formal-03/q0_high_precision_500/evaluations/step_0/summary.json) | 167/200，83.5% | 142/200，71.0% | 25 |
| 100 | [100](results-formal-03/q0_high_precision_500/evaluations/step_100/summary.json) | 166/200，83.0% | 140/200，70.0% | 26 |
| 200 | [200](results-formal-03/q0_high_precision_500/evaluations/step_200/summary.json) | 155/200，77.5% | 123/200，61.5% | 32 |
| 300 | [300](results-formal-03/q0_high_precision_500/evaluations/step_300/summary.json) | 165/200，82.5% | 136/200，68.0% | 29 |
| 400 | [400](results-formal-03/q0_high_precision_500/evaluations/step_400/summary.json) | 176/200，88.0% | 143/200，71.5% | 33 |
| 500 | [500](results-formal-03/q0_high_precision_500/evaluations/step_500/summary.json) | 176/200，88.0% | 136/200，68.0% | 40 |

### 5.2 逐任务全表

每格为 **once成功数 / end成功数**，两者分母都为20；每个成功回合对应5个百分点。任务标识使用原始LIBERO Spatial task_id，不根据未记录的日志猜任务顺序。每列共200回合；行内差值即该任务曾成功但最终失败数。

| task_id | 0 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| 0 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 5 |
| 1 | 20 / 20 | 19 / 18 | 12 / 11 | 17 / 17 | 15 / 15 | 19 / 19 |
| 2 | 19 / 14 | 16 / 2 | 19 / 0 | 20 / 14 | 19 / 10 | 20 / 19 |
| 3 | 17 / 10 | 20 / 17 | 18 / 17 | 19 / 17 | 19 / 19 | 19 / 19 |
| 4 | 18 / 9 | 17 / 9 | 15 / 6 | 13 / 2 | 16 / 11 | 17 / 10 |
| 5 | 18 / 17 | 4 / 4 | 8 / 6 | 15 / 9 | 17 / 6 | 18 / 12 |
| 6 | 13 / 13 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 15 | 20 / 20 |
| 7 | 20 / 19 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 18 | 20 / 13 |
| 8 | 19 / 17 | 19 / 19 | 20 / 20 | 19 / 15 | 20 / 20 | 20 / 17 |
| 9 | 3 / 3 | 11 / 11 | 3 / 3 | 2 / 2 | 10 / 9 | 3 / 2 |

400→500的end变化存在明显任务异质性：task0为20→5（−15），task2为10→19（+9），task5为6→12（+6），task6为15→20（+5），task7为18→13（−5），task9为9→2（−7）；总体净−7。task0 once仍20/20，显示“曾经成功”与“最终保持成功”不能混同。

这是单一训练seed、单份固定评估清单和每任务20回合的描述性结果；同清单回合有配对结构，不能将六次评估或四rank当独立重复实验。没有进行跨训练seed重复或统计显著性检验，不以最佳checkpoint选择推断无偏能力提升。

## 6. Loss曲线、统计口径与局限

![500步原始loss与25步后向滑动均值](report-assets-500/loss.png)

派生数据：[loss.csv](report-assets-500/loss.csv)、[loss_summary.json](report-assets-500/loss_summary.json)。浅蓝为每个完成更新的一条原始指标；橙色为25步**后向**滑动均值。第1…24步使用实际1…24样本，不做零填充或未来值平滑；CSV保留rolling_samples。横轴为完成更新，不是采样版本。图标题“no training executed”指本次离线分析未执行训练，不否定历史500真实更新。

### 6.1 原始keys与正确缩放

每行training_metrics内四份rank字典已经allreduce；本次严格检查四份数值完全相同，每行只取一个全局更新样本。没有拼成2000样本，没有计算四rank独立置信区间。

- policy：`actor/policy_loss`；value：`critic/value_loss`。
- 主total展示 **96×`actor/total_loss`**；原始`actor/total_loss`仍在CSV/JSON保留。原生train_micro_batch先将loss按global_batch_rows/micro_batch_rows缩放，再记录total；本实验global1536/local384/micro4对应每rank96个microbatch。不是总loss本来比policy小96倍的算法改变。
- 全500步核对：`96×actor/total_loss ≈ actor/policy_loss + critic/value_loss`，最大绝对残差 **3.91155481338501e−08**，平均绝对残差 **8.268281817436218e−09**；本配置entropy_bonus和kl_beta均0。
- `critic/explained_variance`由原生全rank充分统计量求得，不把rank EV再当独立样本。
- `actor/grad_norm`是**裁剪前**范数；clip_grad=1不要求日志grad_norm≤1。原生策略先求norm，缩放梯度后返回原norm。
- IS指标为 `actor/importance_sampling_clip_fraction`；不是经典PPO `actor/clip_fraction`，两者不可互换。LR使用实际`actor/lr`与`critic/lr`，全程记录值约4.999999873689376e−6、9.999999747378752e−5。
- `actor/approx_kl`与经典`actor/clip_fraction`在全部500步均0，属于单epoch真实optimizer更新**之前**的统计位置，不能据此证明更新后无策略漂移。`actor/behav_approx_kl`、recomputed logprob差与rollout/train差保留于CSV，应与该口径一起解读。

代码定位：原生训练与allreduce、原生裁剪策略。本次不改这些代码。

### 6.2 完整、近10与近50步统计

下表为更新等权算术均值；近10=491…500，近50=451…500。原始min/max、中位数、首尾、每10步概览等全在JSON；所有返回统计和CSV派生值均有限。

| 指标 | 全500均值 | 近10均值 | 近50均值 | 第500步原值 |
|---|---:|---:|---:|---:|
| actor/policy_loss | −0.177012600 | −0.177946554 | −0.170318371 | −0.189720124 |
| critic/value_loss | 0.031028910 | 0.027428595 | 0.027314665 | 0.027153904 |
| 96×actor/total_loss | −0.145983694 | −0.150517962 | −0.143003710 | −0.162566230 |
| critic/explained_variance | 0.454339872 | 0.540946132 | 0.518686894 | 0.468766630 |
| actor/grad_norm（裁剪前） | 5.231276768 | 4.747650194 | 4.779189892 | 4.213581562 |
| IS clip fraction | 0.479167539 | 0.468424484 | 0.471145838 | 0.486762166 |

全程value范围0.016114088…0.223779112，grad范围3.094614506…30.677324295，EV范围−0.167806745…0.715066791，IS clip范围0.422960073…0.527126729。初始50步value均值0.045206132、grad7.405695128、EV0.250787343，对比近50步有数值改善；policy有符号且跨分布变化，不把更负或更接近0直接当能力好坏。

按连续100步窗口均值观察中段反复，而非单调下降：

| 更新窗口 | policy | value | EV | 裁剪前grad | IS clip |
|---|---:|---:|---:|---:|---:|
| 1…100 | −0.205540002 | 0.038471291 | 0.330135543 | 6.558953915 | 0.484613717 |
| 101…200 | −0.173680580 | 0.030707010 | 0.443227333 | 5.104515100 | 0.479294710 |
| 201…300 | −0.173147513 | 0.031185255 | 0.477193662 | 5.367691953 | 0.480225701 |
| 301…400 | −0.165605983 | 0.027595616 | 0.512348723 | 4.567671146 | 0.476579865 |
| 401…500 | −0.167088921 | 0.027185376 | 0.508794100 | 4.557551725 | 0.475123702 |

### 6.3 只告警，不自动调参或stop

最新两块451…475→476…500：value均值0.028442530→0.026186801，grad4.900359640→4.658020144，EV0.513279471→0.524094317，IS clip0.472092018→0.470199659。按当前描述性方向规则没有这四项的恶化warning；不等于已证明未来稳定。中段value/grad再升或EV回落应报告趋势，不能仅检查NaN。

接口不会修改训练超参、optimizer、账本，也不会触发训练stop；有限loss不要求单调下降。非有限指标、断号、缺rank或不一致数据在分析侧拒绝生成误导统计；这与趋势warning不同。滑动均值重叠、训练样本分布变化、有效mask量变化和同一模型连续更新使独立样本统计假设不成立；本次不做显著性或因果判断。

## 7. 实际资源采样及边界

读取SOURCE启动资源与正式资源两份resource_samples.jsonl，共 **8589条**，`ok=false` **0条**。记录覆盖北京时间约2026-12-14 20:14:52至2026-12-15 16:58:40。原资源守卫默认每10秒采样，并在阶段边界同步检查；以下都是**记录中的采样最大值/最小余量**，不是连续监控的严格peak，也不是本次绘图消耗。

| 资源 | 原正式03实测采样值 |
|---|---|
| GPU0 / 1 / 2 / 3 最大已用 | 44.072083 / 43.312195 / 43.312500 / 43.031372 GiB |
| GPU0 / 1 / 2 / 3 最小空闲比例 | 44.909897% / 45.859756% / 45.859375% / 46.210785% |
| cgroup最大usage | 187.303738 GiB，39.958131% |
| cgroup最大working set | 184.239071 GiB，39.304335% |
| 输出盘最小available | 75.239933 GiB |
| /dev/shm最小available | 468.489246 GiB |
| cgroup与/dev/shm额度 | 启动记录503316480000 bytes；CPU affinity60 |

完整原值、两份来源路径、采样模式与次数见[资源派生摘要](report-assets-500/evidence_summary.json)及原正式资源账本。cgroup统计可包含同cgroup其他进程与页缓存，working set按inactive_file扣除；GPU指标为设备级NVML用量，不是某单worker的分配器peak。周期采样可能漏掉保存/编译短暂峰值。

原守卫GPU、cgroup至少10%余量；磁盘按剩余检查点+一份临时保存+10GiB日志预留。启动安全预算C=17205512936 bytes（约16.02GiB），初始输出需求113970495856 bytes；C公式为M_D+M_F+O_max+1GiB，不乘四rank模型payload。实际检查点每份15.026544GiB低于C。这个有界文件预算不是内存严格峰值证明；历史资源也不能代替任何将来续训的当前预检。

## 8. 主要故障、修复与验收边界

| 阶段 | 真实结果、原因与私有修复 |
|---|---|
| 080早期正式attempt | 主exit138，PhyAI视觉前缀Torch cuDNN加载系统9.0.0，缺cudnnGetLibConfig而SIGABRT；完成PPO=0、Q0完整回合=0、checkpoint=0。见[080原证据](manifests/formal_080_failure_evidence.json) |
| CUDA布局/090独立前向 | 私有cuda128/lib64→lib布局修复，不改系统或包代码；090四rank各真实Engine.step/rollout_step一次通过，Adam/scheduler均0，不是训练更新或200回合评估。见[布局范围](manifests/cuda_layout_fix_scope.json)、[090验收](manifests/native_forward_090_acceptance.json) |
| 093正式02 | exit1，首轮actor/env长度核对误用同rank，违背原生least_loaded路由；完成更新0、checkpoint0。实际093来源顺序未记录，CPU合成[0,2,1,3]只复现问题，不能冒称实际顺序。见[失败证据](manifests/formal02_failure_evidence.json) |
| 来源身份修复 | 私有发送/接收保留rank/slot/step，按真实source_rank核对；24合法排列CPU通过，保留缺失/混合/过期身份拒绝门槛，不改原生路由。见[来源修复验收](manifests/source_identity_fix_acceptance.json)。正式03在新独占输出重新从Q0开始 |
| 正式03在线作业100 | 完成500真实更新、16000轨迹、六评估、五checkpoint，主exit0；无自动重启。正式启动前CPU338项，随后验收修复后的CPU344项，二者不要混写 |
| 验收101 | [失败日志](logs/101_formal03_artifact_verification.log)exit1：`VerificationError: Missing/too few model metadata keys`；不是训练或checkpoint缺件，原因是startup named_parameters保留FSDP包装段、原生DCP用规范名 |
| 私有验收名称修复102/103 | 仅当启动modules确认真实FSDP父类时去掉精确_fsdp_wrapped_module段，保留普通同名模块、拒绝规范化碰撞和缺key；[102 CPU日志](logs/102_formal03_fsdp_name_cpu_contracts.log)344项通过；[103成功日志](logs/103_formal03_artifact_verification.log)exit0，2026-12-15 09:17:07.371184 UTC完成 |

早期attempt工件被保留且不纳入本SOURCE的统计；尤其不把正式02的Q0 end=75%混入正式03Q0 end=71%。本次没有重新执行这些故障探针或原验收器。

原103验收范围必须原样保留：

1. 五份full_weights所有张量均按有界CPU块检查有限性。
2. 每份DCP模型metadata675张量、198组Adam step标量、scheduler1份、四rank RNG；规范化名称/shape/dtype与启动证据对应。
3. 每份DCP模型值只做确定性张量抽样：img.encoder.layers.7.norm1.bias、layers.12.attn.in_proj_weight、layers.2.attn.in_proj_weight、llm.layers.12.attn.o_proj.1.weight、img.encoder.layers.9.attn.out_proj.bias；最大单样本64MiB。
4. **原验收adam_moments_loaded=false，未读取Adam exp_avg/exp_avg_sq实际payload。** 不能称全量DCP模型值比较、全量Adam数值验证或已证明完整恢复后数值相等。
5. 验收为可信本地工件合同，CUDA未初始化、原输入快照不变；不是独立在线训练来源/Q0来源证明。

本次对全部检查点文件计算SHA256是补充字节身份索引，没有扩大上述数值验收边界。

## 9. 工件索引、哈希与可复核命令

### 9.1 关键工件

| 内容 | 索引 |
|---|---|
| 原主命令/状态、正式启动门槛 | [formal03_process](manifests/formal03_process.json)、[launch_gate](manifests/formal03_launch_gate.json)、[主status](logs/100_formal03_q0_high_precision_500.log.status.json) |
| 实际配置与启动模型/资源证据 | [effective_config](results-formal-03/q0_high_precision_500/effective_config.yaml)、[startup_evidence](results-formal-03/q0_high_precision_500/startup_evidence.json) |
| 500更新、四rank journal、完整事件 | SOURCE目录、[updates](results-formal-03/q0_high_precision_500/updates.jsonl)、events |
| 六次原始评估与冻结身份 | evaluations、[manifest](results-formal-03/q0_high_precision_500/eval_manifest.json) |
| 五份检查点完整文件字节哈希 | [artifact_index.json](report-assets-500/artifact_index.json)、SHA256SUMS |
| 591来源文件当前哈希复核 | [source_assets_verification.json](report-assets-500/source_assets_verification.json) |
| Loss观察接口和CPU测试 | [NEXT/analyze_loss.py](../ppo600/analyze_loss.py)、[NEXT/test_analyze_loss.py](../ppo600/test_analyze_loss.py) |
| 本次测试、图像与交付检查 | [loss_tests.log](report-assets-500/loss_tests.log)、[delivery_validation.json](report-assets-500/delivery_validation.json) |
| 报告、分析代码与派生资产哈希 | [generated_assets.json](report-assets-500/generated_assets.json)，不包含该清单自身以避免递归 |

关键全字节SHA256（其余原工件见artifact_index，派生产物见generated_assets；来源资产SHA已列于2.2）：

| 工件 | SHA256 |
|---|---|
| updates.jsonl | `6fe191f6e25a7f56fdec53d484af2b40b65d6c1dbdc254f1743e4567275c6b58` |
| eval_manifest.json | `6e305d67b31d37bcae80fa01a2e58ddbe0c690018a39547ff082571330d18612` |
| 原103验收JSON | `02ccae13893572873949c97794c839d30c8fadc75fb01982e360efc15e1faa53` |
| 101失败日志 | `21b1c299f9653d5d53cbf036204e1f77cab4afa25aba0425a5b49600de89aa91` |
| 102 CPU344日志 | `8cf89c1eb1b956a90132df36fbc5133fd71dffe3ee103d42d582523453f26759` |
| 103成功日志 | `2e5ff5f0d979f61e1f493d7f29edaa4c37de048689d9cd5655fee21e4a04478e` |
| loss.csv | `a81fb80fb46497478561359b4877f2b5d8d47c5d54fc65009caf082d995c20aa` |
| loss.png | `28ce5bc6ede13eeec3661df204d4586fe8d1ac13be52f43a1335d94a24ebbbde` |
| loss_summary.json | `f20676889a60f072713c048b108e943256cf95b0ac49defd42915751296c8a3c` |

### 9.2 本次实际执行的离线入口

以下命令只分析/测试，不启动训练：

```bash
BASE=/home/qyy569872/rlinf-phyai-repro-20261212/tooling/ppo500-20261214-a1
SOURCE="$BASE/results-formal-03/q0_high_precision_500"
NEXT=/home/qyy569872/rlinf-phyai-repro-20261212/tooling/ppo600-20261215-a1
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  "$BASE/runtime/venv/bin/python" -B "$NEXT/analyze_loss.py" \
  --source-run "$SOURCE" --output-dir "$BASE/report-assets-500"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  "$BASE/runtime/venv/bin/python" -B "$NEXT/test_analyze_loss.py"
```

本次新脚本CPU合同 **9项通过**：严格源1…500、新段501…N连续性，重复/乱序/缺件/半行/错误采样版本拒绝，四rank同值与有限性（含额外诊断和缩放溢出），output不能写输入run，近10/50统计、短窗口计数、续段滚动窗口重置、重复刷新、CSV与真实PNG尺寸/像素、源账本字节不变。已使用Read实际打开生成PNG，八个面板的曲线、图例和轴可读，不是空白文件。

历史训练启动命令由formal03_process记录为私有python `-I -B run_logged.py logs/100_formal03_q0_high_precision_500.log /bin/bash launch.sh`；其参数、环境和原配置均可从链接复核。该命令仅作历史索引，本次没有执行。历史103验收命令及--report位置见[103状态](logs/103_formal03_artifact_verification.log.status.json)，也未重跑或覆盖。

### 9.3 可刷新接口与续段观察边界

公开接口：`refresh_loss_outputs(source_run, continuation_run, output_dir) -> dict`，路径参数接受Path或str，continuation_run可None。先严格读已持久化updates.jsonl：source必须恰好1…500；有新段则从501连续至实际N。每次可更新自身生成的loss.csv、loss.png、loss_summary.json，不修改账本。返回JSON友好字典包含completed_update、update_count、last_10、last_50、warnings、缩放残差、趋势、每10步概览、输入SHA和输出路径；禁止NaN/Inf。

初次实际调用是source-only，completed_update=500，输出就在BASE/report-assets-500；该图和CSV保留为原500步快照。有新段时图标注**500进程重启边界**，后向均值在501重置。末10/50统计仅使用新续训段，仍以累计更新号标记范围：510时末50窗口实际count=10，不混入旧40步；不足50个新更新不计算两段25步趋势。全量曲线和CSV保持拼接1…N。仅观察，不自动调参或停止训练。

续训观察输出固定为NEXT新运行目录的独立`loss_assets/`，不覆盖本报告的source-only快照。接口禁止覆盖源目录、续训根和输入账本，允许独立的`continuation/loss_assets`。补充真实SOURCE与合成10/50步续段的集成合同后，loss CPU测试共14项通过；这些合成测试不计真实训练更新。不能用full_weights替代global_step_500/actor/dcp_checkpoint的完整恢复。原DCP不含env/rollout私有RNG、实例generator与模拟器状态，因此续段也不能声称与不中断600步逐比特等价。

### 9.4 500→600续训准备证据

续训入口为[NEXT/train_600.py](../ppo600/train_600.py)，唯一恢复点为原500步完整DCP；新结果将独立写入`NEXT/results-formal-01/resume500_high_precision_600`，仅新增501…600更新，550/600先完整保存再评估原冻结200回合清单。原学习率、PPO参数、精度与PhyAI采样后端不变。

源CPU完整扫描已验证675个模型张量和198组Adam step/exp_avg/exp_avg_sq的实际payload、参数组、scheduler及四rank RNG，结果见[resume_source.json](../ppo600/manifests/resume_source.json)。这是新补充的源检查，不改变第8节所述原103验收范围；不能把CPU扫描当成四rank GPU原生恢复已通过。启动前另比较源报告SHA256与全部工件stat快照，扫描后源变化会拒绝启动。

四rank一次性环境reset/render探针已通过：训练每rank8槽、评估每rank5槽，共8次原生reset及104个图像槽；真实训练/评估回合及optimizer更新均0。自有Ray、临时目录已清理，四卡计算PID为空，见[环境探针证据](../ppo600/environment-preflight-02/native_environment_reset_render_evidence.json)。真实validate_cfg配置仅有允许差异，见[配置对照](../ppo600/environment-preflight-02/config_differences.json)。

本节截至续训启动前：累计真实更新仍500，尚无550/600结果；实际恢复、在线进度与最终验收将按真实工件追加，不预先声称达到600。

### 9.5 实际恢复通过与在线续训启动

主作业于2026-12-15T10:13:53.298833Z启动，日志为NEXT/logs/020_continuation.log。最新九模块CPU合同共361项通过，另有四进程CPU DCP布局8项合同通过；不能将CPU测试中的合成optimizer状态计为真实PPO更新。

四actor rank原生加载500步DCP后，全部675个实际GPU模型张量和198组Adam状态、参数组、完整scheduler及对应rank RNG与源摘要一致，验证前后RNG不变。四rank均completed=500、restored_baseline=500、local_completed=0、attempts/pre/post=0、全部Adam step=500、scheduler last_epoch=500；未追加优化器冒烟更新。真实CUDA NCCL与实际PhyAI模型路径检查通过，随后四Engine热同步版本均500。证据见[新段startup_evidence.json](../ppo600/results-formal-01/resume500_high_precision_600/startup_evidence.json)和events.jsonl。

本节记录恢复通过时的状态：作业运行、开始新采样，新段updates.jsonl仍0行，尚未确认501次更新，不把采样启动说成PPO更新完成。每小时进度/loss检查及保存/评估事件监控已启用，运行索引见[supervision.json](../ppo600/manifests/supervision.json)。后续只按持久化账本报告真实501…600更新，550/600完整保存后各评估冻结200回合清单；失败停止并留证，不自动重启。

### 9.6 续段在540步中断（未完成600步）

后续实际账本已持久化501…540共40次真实PPO更新、1280条轨迹；每次32条，四rank末completed/Adam/scheduler均540、local attempts均40、最近pre/post各1。最近10步（531…540）value loss均值0.032048779、解释方差0.537041712、裁剪前grad_norm5.148507667、IS clip0.491753477；value loss与梯度较前几个10步窗口上升，但所有指标有限，不据此宣称能力改善或认定退出由loss触发。

检查时发现停止事件记录`stopped`、completed_updates=540、`SystemExit`、error=`15`；[入口失败工件](../ppo600/results-formal-01/resume500_high_precision_600/startup_or_run_failure.json)记录同值。最后资源采样没有越线，全部资源失败样本0。随后只读核查确认原Ray driver日志第8546行记录19:52:53收到SIGTERM；Ray原生`worker.py:1664–1668`在ray.init时覆盖SIGTERM处理器，并执行`sys.exit(signum)`，解释了SystemExit(15)，无需修改固定源码。信号发送者与触发原因仍未知，不能据此归因于OOM或loss异常。原driver日志保留在`/tmp/p5_gu1z5kvf/ray/session_2026-12-15_18-13-55_519008_974376/logs/python-core-driver-01000000ffffffffffffffffffffffffffffffffffffffffffffffff_974376.log`。

主driver及已知环境进程已退出，四卡compute PID为空；但主`020_continuation.log.status.json`尚未写出，自有`/tmp/p5_gu1z5kvf`目录残留，不能声称完整清理或主exit_code已正式验收。新段没有checkpoints/evaluations目录，故没有550/600完整检查点或评估结果；最新可恢复检查点仍为原500步，540只有更新证据，不能直接从540完整恢复。

每小时监控已取消，事件监控任务已不存在。保留全部失败证据与原五份检查点，不自动重启、不删除残留证据；600步目标未达成，新段不能通过最终成功验收。

### 9.7 用户授权后重新恢复（formal02）

用户明确要求“重新恢复训练”后，于2026-12-16T05:00:55.267329Z启动独立formal02作业。唯一完整恢复点仍为SOURCE/global_step_500，重做未保存的40次更新，目标保持本次累计600步，550/600先保存再评估同一冻结200回合；原formal01的40次失败段更新不累加到新作业完成次数或正式训练轨迹总数。旧formal01结果、日志、原五份检查点及残留诊断目录均保留。

新结果目录为`NEXT/results-formal-02/resume500_high_precision_600`，主日志为`NEXT/logs/021_continuation.log`。重启前361项CPU合同全部通过，配置差异只有日志、评估和视频输出路径；四卡compute PID为空，输出可用80378572800字节，大于62353957048字节保存预算，源快照和原私有脚本哈希不变。启动使用独立会话，stdin/stdout不连接终端或工具输出管道；原run_logged保留本地训练日志和主退出状态。CPU日志冒烟已验证独立SID/PGID及正常退出，不执行优化器更新；独立会话不能保证抵抗所有外部SIGTERM，也没有忽略终止信号。

过程索引见[formal02_process.json](../ppo600/manifests/formal02_process.json)，当前资源门槛见[startup_gate_02](../ppo600/manifests/startup_gate_02/summary.json)，新监控见[supervision_formal02.json](../ppo600/manifests/supervision_formal02.json)。每小时监控和事件监控已重建，只读取formal02；原生四rank实际GPU完整恢复必须重新验证，通过前不允许501次更新。本节记录启动时状态，尚不宣称新段恢复验收、更新、550/600保存或评估完成。

formal02随后已通过实际四rank原生GPU恢复验收：各rank全部675模型张量、198组Adam状态、参数组、scheduler及对应RNG与源一致，验证前后RNG不变；基线500、本地attempt/pre/post均0，Adam/scheduler均500。四PhyAI Engine实际热同步版本均500，独立logger仍存活，进入新采样。证据见[formal02启动工件](../ppo600/results-formal-02/resume500_high_precision_600/startup_evidence.json)和formal02事件。记录该恢复节点时新账本0行，尚未确认本次第501更新。

### 9.8 formal02完成550步更新与保存，评估进行中

2026-12-16本次核查时，formal02账本已连续持久化501…550共50次真实PPO更新、1600条轨迹；每轮32条，采样权重版本为完成更新号减1。仅terminated共1190条、仅truncated共410条、both为0，全部training_metrics有限。四actor rank末completed=550、local_completed/attempts/training_attempts=50，最近pre/post各1，198组Adam step均550、scheduler last_epoch均550。旧formal01失败段不计入这些数字；原500加本次新段共17600条正式训练轨迹。

已直接读取`checkpoint_completed@550`并核对保存目录的六个文件，合计16134628955字节：四rank `.distcp`共9176550385字节、`.metadata`为530536字节、`full_weights.pt`为6957548034字节。完整DCP与权重文件均存在且非空，路径见global_step_550/actor。事件顺序已核对为保存开始→保存完成→四PhyAI Engine权重同步550→评估开始；此处是中途保存证据，不替代最终600步工件验收。

同一冻结200回合评估正在进行；最近核查已落盘165条唯一回合，已完成部分的七字段全部匹配原eval_manifest，weight_step均550、horizon_completed均真、episode_length均240。尚无`summary.json`，故不报告550步success_once/success_end，也不把部分回合成功比例当完整结果。评估路径见step_550，完成后由既有作业继续551…600，不重新启动训练。

新段501…550的50步均值：value loss **0.026374585**、解释方差 **0.532326359**、裁剪前grad_norm **4.348300018**、IS clip **0.479171010**。最近541…550十步均值依次为0.025450475、0.517892528、4.368884206、0.482204866。两段25步比较仅使用formal02新段：

| 指标 | 501…525均值 | 526…550均值 | 后段减前段 |
|---|---:|---:|---:|
| value loss | 0.028773442 | 0.023975728 | -0.004797714 |
| grad_norm（裁剪前） | 4.532320890 | 4.164279146 | -0.368041744 |
| explained variance | 0.520576367 | 0.544076350 | +0.023499982 |
| IS clip | 0.478307297 | 0.480034723 | +0.001727426 |

后25步value loss与梯度均值降低、解释方差提高、IS clip略升，只作描述性趋势，不证明成功率改善或统计显著，不据此调参。独立[累计loss图](../ppo600/results-formal-02/resume500_high_precision_600/loss_assets/loss.png)、[CSV](../ppo600/results-formal-02/resume500_high_precision_600/loss_assets/loss.csv)与[统计](../ppo600/results-formal-02/resume500_high_precision_600/loss_assets/loss_summary.json)已刷新至550，图已实际打开核查；原source-only图表保留。累计曲线拼接原1…500与本次501…550，滚动窗口在501重置，不包含旧formal01失败段。

07:05Z资源核查共852个正式采样、失败样本0，最新`ok=true`、violations为空；输出可用63793713152字节，大于剩余600保存预算45148444112字节，四卡空闲显存比例约46.1%…47.0%，cgroup使用比例约35.5%。这些是周期快照，不是严格峰值证明。独立logger PID1564058、driver PID1564062及评估workers存活，无入口失败工件，小时与事件监控持续。本节记录评估进行中的节点，随后完整550评估结果见9.9；尚无600更新、保存、评估或新段最终验收结果。

### 9.9 550步固定200回合评估完成

随后收到评估完成事件，并直接读取[550步summary](../ppo600/results-formal-02/resume500_high_precision_600/evaluations/step_550/summary.json)与[200回合账本](../ppo600/results-formal-02/resume500_high_precision_600/evaluations/step_550/episodes.jsonl)。完整账本恰有200条唯一回合，每rank50、每任务20；七字段全部匹配原冻结清单，weight_step均550，全部回合完成240步。事件顺序为550完整保存→同步550→评估开始→评估完成→再次同步550，既有作业随后继续551…600采样，不新增优化器冒烟、不重启或改变参数。

| 检查点 | success_once | success_end | 曾成功但末态失败 |
|---|---:|---:|---:|
| 400 | 176/200（88.0%） | 143/200（71.5%） | 33 |
| 500 | 176/200（88.0%） | 136/200（68.0%） | 40 |
| 550 | 169/200（84.5%） | 143/200（71.5%） | 26 |

550相对500：once少7回合、下降3.5个百分点；end多7回合、提高3.5个百分点。相对400：once少7回合，end持平。因此550不是两项都改善；末态成功回到400的水平，但曾成功率低于400/500。本比较仅为同一冻结清单的描述性结果，未认定统计显著，也不以loss趋势替代能力评估。

| task_id（每任务20回合） | 500 once/end | 550 once/end | once差 | end差 |
|---|---:|---:|---:|---:|
| 0 | 20/5 | 20/17 | 0 | +12 |
| 1 | 19/19 | 20/20 | +1 | +1 |
| 2 | 20/19 | 16/11 | -4 | -8 |
| 3 | 19/19 | 18/17 | -1 | -2 |
| 4 | 17/10 | 17/12 | 0 | +2 |
| 5 | 18/12 | 20/15 | +2 | +3 |
| 6 | 20/20 | 18/18 | -2 | -2 |
| 7 | 20/13 | 19/13 | -1 | 0 |
| 8 | 20/17 | 19/18 | -1 | +1 |
| 9 | 3/2 | 2/2 | -1 | 0 |

逐任务变化仍不一致：task0末态成功恢复较多，task2下降较多，task9仍仅2/20。核查时新账本仍50行、主退出status未生成，评估完成后已有550再同步事件；不提前宣称551更新完成、600结果或最终验收通过。每小时与事件监控继续运行。

### 9.10 用户要求停止，formal02最终564步归档

用户随后明确要求停止当前实验并写Markdown总结，于2026-12-16T07:40:57.709847Z核验driver PID1564062的命令、PPID和SID后，仅向该driver发送SIGTERM，保留独立logger写出本地主退出状态。主日志确认收到SIGTERM；[主状态](../ppo600/logs/021_continuation.log.status.json)记录07:41:10.530489Z结束、exit_code=-6（SIGABRT）。不能将其记录为正常训练exit0或600步成功，也不臆测终止后的内部abort原因。

最终formal02账本连续501…564共64次真实更新、2048条轨迹：仅terminated1522、仅truncated526、both0。四rank末completed/Adam/scheduler均564、本地attempts/training_attempts均64、最近pre/post各1；每rank journal194行，由初始状态、恢复基线及64组pre/post/returned构成。下一轮仅有sampling_weight_step564的training_collected，没有565次优化器pre或完成更新，不能把它计为第565更新。原500加formal02正式账本累计564次、18048条轨迹，旧formal01失败40次不累加。

最新完整检查点与完整评估均为550；551…564共14次更新未保存，没有564/600完整检查点或评估。原定600目标及600成功工件验收按用户指令取消。全部原五份检查点、550新检查点、旧失败结果、日志和临时诊断目录保留。小时Cron已取消，事件监控自然结束；两名残留同SID Ray代理经身份核验后终止。07:42:34Z核查自有会话进程0、GPU compute PID为空，但临时Ray目录`/tmp/p5_q6qgres5`保留作证据，不声称已删除所有临时文件。

原SOURCE全部工件stat快照与恢复前指纹相同，原500账本SHA256不变。停止前1097个正式资源样本失败0；停止后仅CPU刷新新段loss图表至564，不修改任何训练账本。最后10步555…564均值：policy -0.151426223、value 0.031300522、96×total -0.120125704、EV0.493392843、裁剪前grad4.879752278、IS clip0.480707470，全部有限。9.8的550统计为历史节点，链接曲线现已更新至最终564。

独立精简总结见[experiment_summary.md](../ppo600/experiment_summary.md)，包括0…550全部评估、逐任务结果、400步最佳的描述性结论、PhyAI官方联合训练指标及统计口径差异、最终停止与恢复边界。停止控制索引见[supervision_formal02.json](../ppo600/manifests/supervision_formal02.json)。本轮实验已结束，不自动恢复或启动新实验。

## 附录：全部500次更新逐行记录

下表直接从SOURCE的500行updates.jsonl生成，所有数值每轮只取一份已allreduce的training_metrics。T=仅terminated、X=仅truncated、B=both；每行轨迹数32，累计16000。policy/value/96×total/EV/裁剪前grad/IS均按本报告口径，展示六位小数；未经四舍五入的原数值及其余诊断参见CSV和原账本。此附录不是新训练日志，也不补写原账本。

<details>
<summary>展开全部500行：真实完成更新、采样版本、轨迹类别与主要loss</summary>

| 完成更新 | 采样权重 | 轨迹数 | T | X | B | policy | value | 96×total | EV | grad（裁剪前） | IS clip |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 32 | 23 | 9 | 0 | -0.224270 | 0.040353 | -0.183917 | -0.022501 | 6.805207 | 0.470052 |
| 2 | 1 | 32 | 10 | 22 | 0 | -0.077698 | 0.223779 | 0.146081 | -0.167807 | 30.677324 | 0.503255 |
| 3 | 2 | 32 | 18 | 14 | 0 | -0.136737 | 0.134970 | -0.001767 | -0.046069 | 22.824780 | 0.487847 |
| 4 | 3 | 32 | 21 | 11 | 0 | -0.195332 | 0.052305 | -0.143026 | 0.041962 | 10.074980 | 0.507596 |
| 5 | 4 | 32 | 21 | 11 | 0 | -0.262199 | 0.059820 | -0.202379 | 0.251999 | 11.651525 | 0.508898 |
| 6 | 5 | 32 | 23 | 9 | 0 | -0.350310 | 0.113713 | -0.236597 | 0.084188 | 18.521980 | 0.476997 |
| 7 | 6 | 32 | 21 | 11 | 0 | -0.281050 | 0.086996 | -0.194054 | 0.288572 | 15.881599 | 0.493490 |
| 8 | 7 | 32 | 20 | 12 | 0 | -0.306962 | 0.047000 | -0.259962 | 0.226234 | 7.963629 | 0.493707 |
| 9 | 8 | 32 | 23 | 9 | 0 | -0.200568 | 0.033409 | -0.167160 | 0.183025 | 4.282637 | 0.491753 |
| 10 | 9 | 32 | 22 | 10 | 0 | -0.112539 | 0.053516 | -0.059023 | 0.220796 | 10.533466 | 0.471788 |
| 11 | 10 | 32 | 24 | 8 | 0 | -0.186595 | 0.041730 | -0.144865 | 0.002142 | 7.910924 | 0.489149 |
| 12 | 11 | 32 | 23 | 9 | 0 | -0.179163 | 0.033627 | -0.145536 | 0.296281 | 5.892419 | 0.497613 |
| 13 | 12 | 32 | 18 | 14 | 0 | -0.202663 | 0.035063 | -0.167601 | 0.248683 | 5.204947 | 0.479818 |
| 14 | 13 | 32 | 24 | 8 | 0 | -0.235827 | 0.049915 | -0.185912 | 0.027821 | 6.388900 | 0.467665 |
| 15 | 14 | 32 | 24 | 8 | 0 | -0.227590 | 0.057746 | -0.169843 | 0.181839 | 10.100757 | 0.472656 |
| 16 | 15 | 32 | 20 | 12 | 0 | -0.194010 | 0.042356 | -0.151654 | 0.216935 | 6.816401 | 0.506510 |
| 17 | 16 | 32 | 20 | 12 | 0 | -0.233992 | 0.037711 | -0.196281 | 0.156916 | 4.842103 | 0.501953 |
| 18 | 17 | 32 | 13 | 19 | 0 | -0.163780 | 0.037336 | -0.126444 | 0.139190 | 7.386589 | 0.472873 |
| 19 | 18 | 32 | 20 | 12 | 0 | -0.205564 | 0.036284 | -0.169279 | 0.272386 | 6.162022 | 0.481120 |
| 20 | 19 | 32 | 21 | 11 | 0 | -0.280940 | 0.027275 | -0.253665 | 0.275458 | 4.772129 | 0.523220 |
| 21 | 20 | 32 | 21 | 11 | 0 | -0.166359 | 0.029555 | -0.136804 | 0.423686 | 4.457578 | 0.463542 |
| 22 | 21 | 32 | 22 | 10 | 0 | -0.210492 | 0.031154 | -0.179337 | 0.320516 | 4.545339 | 0.485894 |
| 23 | 22 | 32 | 19 | 13 | 0 | -0.211582 | 0.034775 | -0.176806 | 0.200069 | 4.259998 | 0.473958 |
| 24 | 23 | 32 | 18 | 14 | 0 | -0.305078 | 0.029574 | -0.275504 | 0.364424 | 4.163796 | 0.472439 |
| 25 | 24 | 32 | 28 | 4 | 0 | -0.109571 | 0.034247 | -0.075325 | 0.218897 | 4.623275 | 0.495009 |
| 26 | 25 | 32 | 23 | 9 | 0 | -0.136574 | 0.045105 | -0.091469 | 0.055935 | 7.149588 | 0.509332 |
| 27 | 26 | 32 | 24 | 8 | 0 | -0.186336 | 0.040295 | -0.146041 | 0.201124 | 6.104501 | 0.442491 |
| 28 | 27 | 32 | 25 | 7 | 0 | -0.257151 | 0.028081 | -0.229069 | 0.360263 | 4.561914 | 0.449002 |
| 29 | 28 | 32 | 18 | 14 | 0 | -0.149449 | 0.031103 | -0.118346 | 0.284823 | 4.251115 | 0.511068 |
| 30 | 29 | 32 | 17 | 15 | 0 | -0.189314 | 0.032262 | -0.157052 | 0.251474 | 5.055727 | 0.462891 |
| 31 | 30 | 32 | 26 | 6 | 0 | -0.204374 | 0.047912 | -0.156461 | 0.310873 | 9.226824 | 0.481337 |
| 32 | 31 | 32 | 24 | 8 | 0 | -0.194340 | 0.042192 | -0.152148 | 0.324893 | 7.343533 | 0.489800 |
| 33 | 32 | 32 | 16 | 16 | 0 | -0.173460 | 0.031064 | -0.142396 | 0.261771 | 3.975904 | 0.498915 |
| 34 | 33 | 32 | 23 | 9 | 0 | -0.199411 | 0.030404 | -0.169007 | 0.276590 | 3.589650 | 0.479384 |
| 35 | 34 | 32 | 22 | 10 | 0 | -0.273109 | 0.036448 | -0.236661 | 0.249789 | 6.495137 | 0.475694 |
| 36 | 35 | 32 | 22 | 10 | 0 | -0.227616 | 0.021615 | -0.206001 | 0.388088 | 4.141340 | 0.495660 |
| 37 | 36 | 32 | 19 | 13 | 0 | -0.152886 | 0.038535 | -0.114352 | 0.236983 | 7.273181 | 0.509983 |
| 38 | 37 | 32 | 20 | 12 | 0 | -0.085772 | 0.036030 | -0.049742 | 0.225581 | 5.422886 | 0.503038 |
| 39 | 38 | 32 | 21 | 11 | 0 | -0.285709 | 0.037061 | -0.248648 | 0.370398 | 7.145660 | 0.471137 |
| 40 | 39 | 32 | 20 | 12 | 0 | -0.325888 | 0.045166 | -0.280722 | 0.421378 | 9.468253 | 0.476779 |
| 41 | 40 | 32 | 20 | 12 | 0 | -0.216001 | 0.035173 | -0.180827 | 0.370796 | 5.777568 | 0.504123 |
| 42 | 41 | 32 | 18 | 14 | 0 | -0.288019 | 0.026386 | -0.261633 | 0.446599 | 4.599762 | 0.490234 |
| 43 | 42 | 32 | 20 | 12 | 0 | -0.160559 | 0.037819 | -0.122740 | 0.319682 | 6.887084 | 0.503689 |
| 44 | 43 | 32 | 22 | 10 | 0 | -0.145980 | 0.032691 | -0.113288 | 0.356400 | 5.418109 | 0.478082 |
| 45 | 44 | 32 | 20 | 12 | 0 | -0.300581 | 0.020827 | -0.279754 | 0.556614 | 4.322104 | 0.482639 |
| 46 | 45 | 32 | 19 | 13 | 0 | -0.208808 | 0.028878 | -0.179930 | 0.381508 | 4.553600 | 0.482639 |
| 47 | 46 | 32 | 20 | 12 | 0 | -0.205663 | 0.034311 | -0.171352 | 0.319525 | 5.540152 | 0.486545 |
| 48 | 47 | 32 | 22 | 10 | 0 | -0.216777 | 0.036205 | -0.180572 | 0.279512 | 4.555077 | 0.473090 |
| 49 | 48 | 32 | 26 | 6 | 0 | -0.168550 | 0.036975 | -0.131575 | 0.298581 | 5.715326 | 0.460286 |
| 50 | 49 | 32 | 25 | 7 | 0 | -0.222721 | 0.023559 | -0.199163 | 0.584545 | 4.966456 | 0.513889 |
| 51 | 50 | 32 | 22 | 10 | 0 | -0.164782 | 0.030986 | -0.133796 | 0.243789 | 5.374434 | 0.483290 |
| 52 | 51 | 32 | 27 | 5 | 0 | -0.184890 | 0.021051 | -0.163840 | 0.467850 | 5.077475 | 0.436632 |
| 53 | 52 | 32 | 24 | 8 | 0 | -0.025443 | 0.055924 | 0.030481 | 0.257185 | 10.669793 | 0.475477 |
| 54 | 53 | 32 | 25 | 7 | 0 | -0.225874 | 0.021479 | -0.204394 | 0.462470 | 3.721963 | 0.493707 |
| 55 | 54 | 32 | 18 | 14 | 0 | -0.254488 | 0.027552 | -0.226936 | 0.407736 | 4.333565 | 0.485677 |
| 56 | 55 | 32 | 16 | 16 | 0 | -0.211292 | 0.030698 | -0.180594 | 0.442582 | 5.210557 | 0.475911 |
| 57 | 56 | 32 | 22 | 10 | 0 | -0.181046 | 0.041655 | -0.139391 | 0.285718 | 6.047485 | 0.485677 |
| 58 | 57 | 32 | 20 | 12 | 0 | -0.262123 | 0.046880 | -0.215243 | 0.417535 | 8.582313 | 0.500217 |
| 59 | 58 | 32 | 20 | 12 | 0 | -0.192009 | 0.034949 | -0.157060 | 0.383251 | 5.153262 | 0.482422 |
| 60 | 59 | 32 | 23 | 9 | 0 | -0.187906 | 0.027236 | -0.160670 | 0.332027 | 4.105936 | 0.499783 |
| 61 | 60 | 32 | 21 | 11 | 0 | -0.200902 | 0.029443 | -0.171459 | 0.366334 | 5.846409 | 0.483073 |
| 62 | 61 | 32 | 27 | 5 | 0 | -0.150667 | 0.039751 | -0.110916 | 0.210953 | 7.749575 | 0.523003 |
| 63 | 62 | 32 | 20 | 12 | 0 | -0.210858 | 0.038357 | -0.172501 | 0.454479 | 8.554886 | 0.487630 |
| 64 | 63 | 32 | 18 | 14 | 0 | -0.223104 | 0.026270 | -0.196833 | 0.474602 | 4.976416 | 0.493490 |
| 65 | 64 | 32 | 22 | 10 | 0 | -0.190112 | 0.034278 | -0.155834 | 0.318074 | 4.828249 | 0.477865 |
| 66 | 65 | 32 | 26 | 6 | 0 | -0.172358 | 0.043652 | -0.128706 | 0.305342 | 7.148290 | 0.480252 |
| 67 | 66 | 32 | 23 | 9 | 0 | -0.193246 | 0.047101 | -0.146145 | 0.286103 | 7.831455 | 0.461372 |
| 68 | 67 | 32 | 27 | 5 | 0 | -0.099473 | 0.038047 | -0.061426 | 0.330411 | 6.574993 | 0.431641 |
| 69 | 68 | 32 | 21 | 11 | 0 | -0.224729 | 0.027401 | -0.197328 | 0.408608 | 4.518460 | 0.478733 |
| 70 | 69 | 32 | 13 | 19 | 0 | -0.192636 | 0.034516 | -0.158120 | 0.297587 | 7.883878 | 0.475477 |
| 71 | 70 | 32 | 23 | 9 | 0 | -0.266532 | 0.022506 | -0.244026 | 0.431966 | 4.135600 | 0.500000 |
| 72 | 71 | 32 | 22 | 10 | 0 | -0.202428 | 0.030320 | -0.172108 | 0.416648 | 5.443108 | 0.479167 |
| 73 | 72 | 32 | 22 | 10 | 0 | -0.269948 | 0.026721 | -0.243226 | 0.468641 | 4.331921 | 0.461372 |
| 74 | 73 | 32 | 16 | 16 | 0 | -0.246089 | 0.026745 | -0.219344 | 0.456906 | 5.027391 | 0.490451 |
| 75 | 74 | 32 | 26 | 6 | 0 | -0.189395 | 0.031666 | -0.157729 | 0.512270 | 6.466870 | 0.450304 |
| 76 | 75 | 32 | 22 | 10 | 0 | -0.238902 | 0.028988 | -0.209915 | 0.461894 | 5.853716 | 0.508247 |
| 77 | 76 | 32 | 17 | 15 | 0 | -0.164011 | 0.035742 | -0.128269 | 0.307998 | 6.403609 | 0.477431 |
| 78 | 77 | 32 | 25 | 7 | 0 | -0.066711 | 0.048454 | -0.018257 | 0.167068 | 7.362116 | 0.487847 |
| 79 | 78 | 32 | 19 | 13 | 0 | -0.244032 | 0.026351 | -0.217681 | 0.428421 | 3.536388 | 0.485677 |
| 80 | 79 | 32 | 22 | 10 | 0 | -0.291440 | 0.025147 | -0.266293 | 0.524738 | 5.341228 | 0.488064 |
| 81 | 80 | 32 | 24 | 8 | 0 | -0.258292 | 0.023757 | -0.234535 | 0.609990 | 6.613711 | 0.495877 |
| 82 | 81 | 32 | 27 | 5 | 0 | -0.196222 | 0.025735 | -0.170487 | 0.395430 | 4.390794 | 0.463542 |
| 83 | 82 | 32 | 19 | 13 | 0 | -0.207242 | 0.031211 | -0.176031 | 0.534528 | 7.813021 | 0.489800 |
| 84 | 83 | 32 | 23 | 9 | 0 | -0.202404 | 0.029982 | -0.172423 | 0.483923 | 6.703448 | 0.486979 |
| 85 | 84 | 32 | 26 | 6 | 0 | -0.195332 | 0.038019 | -0.157313 | 0.385109 | 6.315219 | 0.462891 |
| 86 | 85 | 32 | 19 | 13 | 0 | -0.257239 | 0.022242 | -0.234997 | 0.584687 | 3.575806 | 0.490234 |
| 87 | 86 | 32 | 24 | 8 | 0 | -0.164571 | 0.026646 | -0.137924 | 0.569529 | 6.320797 | 0.467014 |
| 88 | 87 | 32 | 24 | 8 | 0 | -0.210143 | 0.031223 | -0.178919 | 0.451799 | 6.069220 | 0.469835 |
| 89 | 88 | 32 | 25 | 7 | 0 | -0.159899 | 0.029234 | -0.130665 | 0.385177 | 5.448253 | 0.474392 |
| 90 | 89 | 32 | 20 | 12 | 0 | -0.231354 | 0.025080 | -0.206273 | 0.376628 | 3.770924 | 0.494358 |
| 91 | 90 | 32 | 20 | 12 | 0 | -0.271578 | 0.026517 | -0.245061 | 0.569939 | 6.239762 | 0.508681 |
| 92 | 91 | 32 | 23 | 9 | 0 | -0.168998 | 0.017845 | -0.151153 | 0.584243 | 4.258690 | 0.474175 |
| 93 | 92 | 32 | 14 | 18 | 0 | -0.256321 | 0.025915 | -0.230407 | 0.538034 | 6.169829 | 0.520182 |
| 94 | 93 | 32 | 23 | 9 | 0 | -0.178893 | 0.031080 | -0.147813 | 0.362971 | 4.047252 | 0.475477 |
| 95 | 94 | 32 | 20 | 12 | 0 | -0.182781 | 0.039343 | -0.143438 | 0.314218 | 5.228629 | 0.490451 |
| 96 | 95 | 32 | 20 | 12 | 0 | -0.176793 | 0.039907 | -0.136887 | 0.415845 | 6.540799 | 0.491102 |
| 97 | 96 | 32 | 22 | 10 | 0 | -0.229675 | 0.043754 | -0.185921 | 0.366668 | 6.821800 | 0.475043 |
| 98 | 97 | 32 | 19 | 13 | 0 | -0.245639 | 0.031542 | -0.214097 | 0.401510 | 3.845481 | 0.473741 |
| 99 | 98 | 32 | 22 | 10 | 0 | -0.241842 | 0.026851 | -0.214991 | 0.447560 | 4.022120 | 0.512804 |
| 100 | 99 | 32 | 26 | 6 | 0 | -0.155441 | 0.021077 | -0.134364 | 0.367212 | 3.323740 | 0.484375 |
| 101 | 100 | 32 | 20 | 12 | 0 | -0.273645 | 0.023168 | -0.250477 | 0.599972 | 6.437681 | 0.477431 |
| 102 | 101 | 32 | 19 | 13 | 0 | -0.132749 | 0.042297 | -0.090452 | 0.389453 | 8.839920 | 0.461155 |
| 103 | 102 | 32 | 24 | 8 | 0 | -0.142081 | 0.024864 | -0.117217 | 0.473378 | 3.814965 | 0.486762 |
| 104 | 103 | 32 | 22 | 10 | 0 | -0.223902 | 0.029750 | -0.194152 | 0.381768 | 4.737476 | 0.462023 |
| 105 | 104 | 32 | 22 | 10 | 0 | -0.232420 | 0.031335 | -0.201085 | 0.483848 | 5.285507 | 0.500434 |
| 106 | 105 | 32 | 22 | 10 | 0 | -0.291464 | 0.031656 | -0.259807 | 0.560953 | 7.415897 | 0.455946 |
| 107 | 106 | 32 | 22 | 10 | 0 | -0.229950 | 0.031109 | -0.198841 | 0.449516 | 4.338980 | 0.452257 |
| 108 | 107 | 32 | 23 | 8 | 1 | -0.188692 | 0.022422 | -0.166271 | 0.422541 | 3.876780 | 0.488715 |
| 109 | 108 | 32 | 23 | 9 | 0 | -0.095531 | 0.048016 | -0.047515 | 0.355108 | 8.600858 | 0.492405 |
| 110 | 109 | 32 | 22 | 10 | 0 | -0.215966 | 0.020350 | -0.195617 | 0.643881 | 5.407064 | 0.492839 |
| 111 | 110 | 32 | 23 | 9 | 0 | -0.103032 | 0.034681 | -0.068351 | 0.331664 | 4.910225 | 0.473741 |
| 112 | 111 | 32 | 25 | 7 | 0 | -0.201689 | 0.027315 | -0.174374 | 0.383758 | 4.126223 | 0.454427 |
| 113 | 112 | 32 | 24 | 8 | 0 | -0.166675 | 0.026102 | -0.140572 | 0.489057 | 4.747181 | 0.483290 |
| 114 | 113 | 32 | 28 | 4 | 0 | -0.180509 | 0.027035 | -0.153474 | 0.394855 | 7.289072 | 0.481120 |
| 115 | 114 | 32 | 20 | 12 | 0 | -0.256739 | 0.025634 | -0.231105 | 0.499929 | 4.335286 | 0.470486 |
| 116 | 115 | 32 | 22 | 10 | 0 | -0.186686 | 0.024132 | -0.162554 | 0.591903 | 4.969478 | 0.482639 |
| 117 | 116 | 32 | 27 | 5 | 0 | -0.176708 | 0.021310 | -0.155398 | 0.460768 | 3.187883 | 0.483724 |
| 118 | 117 | 32 | 25 | 7 | 0 | -0.186042 | 0.026561 | -0.159481 | 0.390468 | 3.487504 | 0.433377 |
| 119 | 118 | 32 | 24 | 8 | 0 | -0.119508 | 0.028983 | -0.090525 | 0.431677 | 3.837353 | 0.479601 |
| 120 | 119 | 32 | 22 | 10 | 0 | -0.192123 | 0.024582 | -0.167541 | 0.512038 | 4.133291 | 0.490668 |
| 121 | 120 | 32 | 20 | 12 | 0 | -0.181733 | 0.035865 | -0.145867 | 0.365415 | 5.317714 | 0.490885 |
| 122 | 121 | 32 | 21 | 11 | 0 | -0.186320 | 0.028159 | -0.158161 | 0.486371 | 3.907527 | 0.503038 |
| 123 | 122 | 32 | 27 | 5 | 0 | -0.113545 | 0.036878 | -0.076667 | 0.155809 | 5.016243 | 0.476997 |
| 124 | 123 | 32 | 26 | 6 | 0 | -0.121626 | 0.031257 | -0.090369 | 0.328105 | 4.383186 | 0.499566 |
| 125 | 124 | 32 | 27 | 5 | 0 | -0.076793 | 0.026748 | -0.050045 | 0.494867 | 4.102079 | 0.468533 |
| 126 | 125 | 32 | 23 | 9 | 0 | -0.212977 | 0.024893 | -0.188084 | 0.498131 | 4.288794 | 0.453559 |
| 127 | 126 | 32 | 26 | 6 | 0 | -0.071566 | 0.033974 | -0.037592 | 0.261279 | 5.265164 | 0.513455 |
| 128 | 127 | 32 | 26 | 6 | 0 | -0.096337 | 0.037769 | -0.058568 | 0.319957 | 5.266981 | 0.477865 |
| 129 | 128 | 32 | 20 | 12 | 0 | -0.265409 | 0.029202 | -0.236207 | 0.480116 | 4.265127 | 0.479167 |
| 130 | 129 | 32 | 23 | 9 | 0 | -0.195570 | 0.035310 | -0.160260 | 0.382848 | 5.566945 | 0.488281 |
| 131 | 130 | 32 | 20 | 12 | 0 | -0.226899 | 0.029712 | -0.197187 | 0.469836 | 5.133047 | 0.483941 |
| 132 | 131 | 32 | 23 | 9 | 0 | -0.169262 | 0.023845 | -0.145417 | 0.568959 | 3.917024 | 0.453559 |
| 133 | 132 | 32 | 21 | 11 | 0 | -0.205674 | 0.025052 | -0.180622 | 0.524274 | 5.438447 | 0.467448 |
| 134 | 133 | 32 | 21 | 11 | 0 | -0.168389 | 0.033171 | -0.135218 | 0.447250 | 6.777680 | 0.463976 |
| 135 | 134 | 32 | 25 | 7 | 0 | -0.146359 | 0.022701 | -0.123658 | 0.535011 | 4.506987 | 0.454644 |
| 136 | 135 | 32 | 24 | 8 | 0 | -0.138229 | 0.033257 | -0.104972 | 0.318391 | 4.330425 | 0.493490 |
| 137 | 136 | 32 | 26 | 6 | 0 | -0.229030 | 0.031157 | -0.197873 | 0.416920 | 5.077727 | 0.445312 |
| 138 | 137 | 32 | 22 | 10 | 0 | -0.212016 | 0.028696 | -0.183320 | 0.493777 | 4.833338 | 0.474609 |
| 139 | 138 | 32 | 24 | 8 | 0 | -0.180849 | 0.029411 | -0.151438 | 0.465312 | 4.144608 | 0.460069 |
| 140 | 139 | 32 | 22 | 10 | 0 | -0.127005 | 0.024547 | -0.102459 | 0.596007 | 4.702752 | 0.458116 |
| 141 | 140 | 32 | 23 | 9 | 0 | -0.182187 | 0.031490 | -0.150697 | 0.456413 | 5.427100 | 0.480469 |
| 142 | 141 | 32 | 20 | 12 | 0 | -0.062998 | 0.037986 | -0.025012 | 0.375550 | 5.887604 | 0.489366 |
| 143 | 142 | 32 | 21 | 11 | 0 | -0.164127 | 0.034666 | -0.129460 | 0.376976 | 4.486827 | 0.490451 |
| 144 | 143 | 32 | 24 | 8 | 0 | -0.253729 | 0.032213 | -0.221516 | 0.519875 | 6.950761 | 0.486979 |
| 145 | 144 | 32 | 22 | 10 | 0 | -0.210177 | 0.029133 | -0.181044 | 0.558851 | 4.965367 | 0.498915 |
| 146 | 145 | 32 | 20 | 12 | 0 | -0.254621 | 0.024398 | -0.230223 | 0.545805 | 3.928396 | 0.502387 |
| 147 | 146 | 32 | 25 | 6 | 1 | -0.128507 | 0.029304 | -0.099204 | 0.339138 | 4.076453 | 0.465929 |
| 148 | 147 | 32 | 23 | 9 | 0 | -0.076558 | 0.037228 | -0.039330 | 0.508267 | 6.438198 | 0.478733 |
| 149 | 148 | 32 | 25 | 7 | 0 | -0.173705 | 0.021594 | -0.152111 | 0.502943 | 3.595902 | 0.483290 |
| 150 | 149 | 32 | 25 | 7 | 0 | -0.082267 | 0.028198 | -0.054069 | 0.414631 | 3.860652 | 0.482422 |
| 151 | 150 | 32 | 22 | 10 | 0 | -0.133892 | 0.031257 | -0.102635 | 0.474843 | 4.986417 | 0.485677 |
| 152 | 151 | 32 | 25 | 7 | 0 | -0.222186 | 0.033383 | -0.188804 | 0.426918 | 5.316758 | 0.459635 |
| 153 | 152 | 32 | 28 | 4 | 0 | -0.101118 | 0.031614 | -0.069504 | 0.441140 | 5.110968 | 0.473741 |
| 154 | 153 | 32 | 24 | 6 | 2 | -0.078282 | 0.027631 | -0.050651 | 0.393799 | 4.500122 | 0.489800 |
| 155 | 154 | 32 | 19 | 13 | 0 | -0.267824 | 0.020806 | -0.247018 | 0.628577 | 6.275563 | 0.486111 |
| 156 | 155 | 32 | 19 | 13 | 0 | -0.135030 | 0.030702 | -0.104328 | 0.566179 | 6.895730 | 0.502170 |
| 157 | 156 | 32 | 26 | 6 | 0 | -0.216470 | 0.018819 | -0.197651 | 0.468441 | 3.278069 | 0.471788 |
| 158 | 157 | 32 | 25 | 7 | 0 | -0.080780 | 0.040065 | -0.040715 | 0.262821 | 5.710130 | 0.493924 |
| 159 | 158 | 32 | 25 | 7 | 0 | -0.191251 | 0.032054 | -0.159197 | 0.369817 | 5.303926 | 0.492839 |
| 160 | 159 | 32 | 19 | 13 | 0 | -0.204069 | 0.031997 | -0.172072 | 0.497241 | 4.674014 | 0.505642 |
| 161 | 160 | 32 | 17 | 15 | 0 | -0.208531 | 0.031024 | -0.177507 | 0.483994 | 4.653105 | 0.484592 |
| 162 | 161 | 32 | 22 | 9 | 1 | -0.107519 | 0.040277 | -0.067242 | 0.292808 | 4.434920 | 0.439887 |
| 163 | 162 | 32 | 22 | 10 | 0 | -0.166600 | 0.029440 | -0.137161 | 0.453513 | 4.232364 | 0.516276 |
| 164 | 163 | 32 | 23 | 8 | 1 | -0.199316 | 0.025880 | -0.173436 | 0.376479 | 3.968554 | 0.493707 |
| 165 | 164 | 32 | 22 | 10 | 0 | -0.214151 | 0.028311 | -0.185840 | 0.429184 | 4.803909 | 0.518229 |
| 166 | 165 | 32 | 18 | 14 | 0 | -0.236338 | 0.028120 | -0.208218 | 0.515961 | 5.885315 | 0.471788 |
| 167 | 166 | 32 | 24 | 8 | 0 | -0.060033 | 0.046094 | -0.013939 | 0.278084 | 6.533301 | 0.475911 |
| 168 | 167 | 32 | 23 | 9 | 0 | -0.177680 | 0.029174 | -0.148506 | 0.502392 | 4.363976 | 0.473307 |
| 169 | 168 | 32 | 22 | 10 | 0 | -0.222114 | 0.035781 | -0.186333 | 0.530906 | 6.746723 | 0.517144 |
| 170 | 169 | 32 | 23 | 9 | 0 | -0.161720 | 0.035360 | -0.126360 | 0.459628 | 5.296592 | 0.465712 |
| 171 | 170 | 32 | 25 | 7 | 0 | -0.234135 | 0.029932 | -0.204203 | 0.577276 | 6.332039 | 0.468316 |
| 172 | 171 | 32 | 21 | 11 | 0 | -0.129638 | 0.028426 | -0.101213 | 0.487101 | 5.078552 | 0.474392 |
| 173 | 172 | 32 | 23 | 9 | 0 | -0.077465 | 0.028700 | -0.048765 | 0.400850 | 4.860325 | 0.467014 |
| 174 | 173 | 32 | 26 | 6 | 0 | -0.137024 | 0.029544 | -0.107480 | 0.367124 | 4.145871 | 0.490017 |
| 175 | 174 | 32 | 16 | 16 | 0 | -0.164767 | 0.031898 | -0.132870 | 0.463574 | 5.578529 | 0.504340 |
| 176 | 175 | 32 | 27 | 5 | 0 | -0.104400 | 0.034145 | -0.070254 | 0.410095 | 5.516386 | 0.451823 |
| 177 | 176 | 32 | 20 | 12 | 0 | -0.161419 | 0.035951 | -0.125469 | 0.302316 | 5.237591 | 0.508681 |
| 178 | 177 | 32 | 22 | 10 | 0 | -0.264492 | 0.033991 | -0.230501 | 0.503470 | 6.265634 | 0.481554 |
| 179 | 178 | 32 | 24 | 8 | 0 | -0.226185 | 0.032922 | -0.193263 | 0.401025 | 5.036074 | 0.447049 |
| 180 | 179 | 32 | 23 | 9 | 0 | -0.141668 | 0.027371 | -0.114298 | 0.446497 | 4.077374 | 0.486328 |
| 181 | 180 | 32 | 21 | 11 | 0 | -0.188420 | 0.031385 | -0.157036 | 0.461395 | 5.899880 | 0.491319 |
| 182 | 181 | 32 | 25 | 7 | 0 | -0.115997 | 0.032690 | -0.083307 | 0.427605 | 6.242301 | 0.501519 |
| 183 | 182 | 32 | 26 | 6 | 0 | -0.171120 | 0.022441 | -0.148679 | 0.487931 | 3.792233 | 0.511068 |
| 184 | 183 | 32 | 21 | 11 | 0 | -0.182146 | 0.023077 | -0.159068 | 0.539412 | 3.465047 | 0.484158 |
| 185 | 184 | 32 | 18 | 14 | 0 | -0.118755 | 0.035259 | -0.083496 | 0.338564 | 5.581838 | 0.489583 |
| 186 | 185 | 32 | 20 | 12 | 0 | -0.236353 | 0.031284 | -0.205069 | 0.487415 | 5.255060 | 0.465712 |
| 187 | 186 | 32 | 25 | 7 | 0 | -0.164516 | 0.046337 | -0.118179 | 0.365039 | 7.693144 | 0.468967 |
| 188 | 187 | 32 | 17 | 15 | 0 | -0.147945 | 0.034786 | -0.113159 | 0.209836 | 4.406835 | 0.479167 |
| 189 | 188 | 32 | 26 | 6 | 0 | -0.230291 | 0.029031 | -0.201260 | 0.526080 | 6.087368 | 0.486762 |
| 190 | 189 | 32 | 22 | 10 | 0 | -0.157120 | 0.026725 | -0.130395 | 0.447076 | 3.557869 | 0.474609 |
| 191 | 190 | 32 | 24 | 8 | 0 | -0.085713 | 0.044787 | -0.040926 | 0.256297 | 6.434184 | 0.449436 |
| 192 | 191 | 32 | 22 | 10 | 0 | -0.143810 | 0.029593 | -0.114217 | 0.475605 | 5.563908 | 0.473307 |
| 193 | 192 | 32 | 22 | 10 | 0 | -0.151479 | 0.027011 | -0.124468 | 0.532966 | 4.404623 | 0.482205 |
| 194 | 193 | 32 | 19 | 13 | 0 | -0.215243 | 0.031626 | -0.183617 | 0.435211 | 4.403706 | 0.464844 |
| 195 | 194 | 32 | 17 | 15 | 0 | -0.209194 | 0.033570 | -0.175623 | 0.320992 | 4.301633 | 0.494358 |
| 196 | 195 | 32 | 22 | 10 | 0 | -0.199807 | 0.044312 | -0.155496 | 0.452305 | 6.764382 | 0.464410 |
| 197 | 196 | 32 | 21 | 11 | 0 | -0.215864 | 0.044288 | -0.171576 | 0.347102 | 6.809108 | 0.451823 |
| 198 | 197 | 32 | 19 | 13 | 0 | -0.217278 | 0.029067 | -0.188210 | 0.474364 | 4.702001 | 0.473307 |
| 199 | 198 | 32 | 20 | 12 | 0 | -0.220558 | 0.027608 | -0.192950 | 0.530429 | 4.779407 | 0.487413 |
| 200 | 199 | 32 | 21 | 11 | 0 | -0.259775 | 0.026041 | -0.233733 | 0.541433 | 5.570473 | 0.469618 |
| 201 | 200 | 32 | 22 | 10 | 0 | -0.227979 | 0.019078 | -0.208901 | 0.537585 | 3.358828 | 0.519965 |
| 202 | 201 | 32 | 19 | 13 | 0 | -0.189586 | 0.035900 | -0.153687 | 0.390790 | 6.499942 | 0.460503 |
| 203 | 202 | 32 | 20 | 12 | 0 | -0.192102 | 0.028880 | -0.163223 | 0.528933 | 4.445583 | 0.501736 |
| 204 | 203 | 32 | 24 | 8 | 0 | -0.205017 | 0.039363 | -0.165653 | 0.387974 | 5.583390 | 0.461372 |
| 205 | 204 | 32 | 23 | 9 | 0 | -0.114186 | 0.040676 | -0.073511 | 0.404993 | 5.169215 | 0.452691 |
| 206 | 205 | 32 | 18 | 14 | 0 | -0.205363 | 0.032495 | -0.172868 | 0.532222 | 6.015476 | 0.493707 |
| 207 | 206 | 32 | 25 | 7 | 0 | -0.182464 | 0.029572 | -0.152892 | 0.405013 | 4.219705 | 0.500868 |
| 208 | 207 | 32 | 15 | 17 | 0 | -0.164716 | 0.028878 | -0.135839 | 0.520607 | 5.420666 | 0.498481 |
| 209 | 208 | 32 | 23 | 9 | 0 | -0.152092 | 0.036625 | -0.115467 | 0.310408 | 5.515569 | 0.456814 |
| 210 | 209 | 32 | 22 | 10 | 0 | -0.123331 | 0.039329 | -0.084002 | 0.408913 | 6.686746 | 0.484375 |
| 211 | 210 | 32 | 26 | 6 | 0 | -0.115628 | 0.033797 | -0.081831 | 0.379765 | 3.924121 | 0.475477 |
| 212 | 211 | 32 | 23 | 9 | 0 | -0.158089 | 0.034784 | -0.123305 | 0.402873 | 5.641125 | 0.503038 |
| 213 | 212 | 32 | 22 | 10 | 0 | -0.231865 | 0.036115 | -0.195750 | 0.460897 | 5.771064 | 0.480035 |
| 214 | 213 | 32 | 25 | 7 | 0 | -0.098710 | 0.034645 | -0.064065 | 0.367938 | 4.634326 | 0.482422 |
| 215 | 214 | 32 | 21 | 11 | 0 | -0.250203 | 0.022767 | -0.227436 | 0.572277 | 4.211268 | 0.471788 |
| 216 | 215 | 32 | 26 | 6 | 0 | -0.118899 | 0.019848 | -0.099051 | 0.601597 | 3.620954 | 0.491536 |
| 217 | 216 | 32 | 24 | 8 | 0 | -0.137721 | 0.028352 | -0.109369 | 0.447376 | 5.068332 | 0.495660 |
| 218 | 217 | 32 | 24 | 8 | 0 | -0.144637 | 0.032626 | -0.112011 | 0.424655 | 6.368354 | 0.458984 |
| 219 | 218 | 32 | 23 | 9 | 0 | -0.126775 | 0.029292 | -0.097482 | 0.417348 | 5.124867 | 0.466363 |
| 220 | 219 | 32 | 21 | 11 | 0 | -0.193344 | 0.021840 | -0.171504 | 0.622772 | 3.927816 | 0.441406 |
| 221 | 220 | 32 | 26 | 6 | 0 | -0.097288 | 0.034885 | -0.062403 | 0.387421 | 5.067317 | 0.452691 |
| 222 | 221 | 32 | 23 | 9 | 0 | -0.101782 | 0.028523 | -0.073260 | 0.474769 | 5.110216 | 0.487413 |
| 223 | 222 | 32 | 20 | 12 | 0 | -0.199745 | 0.026076 | -0.173669 | 0.486603 | 3.880640 | 0.503255 |
| 224 | 223 | 32 | 20 | 12 | 0 | -0.229111 | 0.021108 | -0.208003 | 0.594824 | 3.845847 | 0.468533 |
| 225 | 224 | 32 | 16 | 16 | 0 | -0.198047 | 0.022329 | -0.175718 | 0.664223 | 5.722975 | 0.473307 |
| 226 | 225 | 32 | 24 | 8 | 0 | -0.151943 | 0.029858 | -0.122084 | 0.466381 | 5.034422 | 0.478516 |
| 227 | 226 | 32 | 23 | 9 | 0 | -0.170312 | 0.021918 | -0.148395 | 0.486611 | 3.766375 | 0.471354 |
| 228 | 227 | 32 | 21 | 11 | 0 | -0.264207 | 0.020434 | -0.243773 | 0.603296 | 4.123987 | 0.491319 |
| 229 | 228 | 32 | 22 | 10 | 0 | -0.119728 | 0.031711 | -0.088017 | 0.448904 | 3.928267 | 0.482856 |
| 230 | 229 | 32 | 25 | 7 | 0 | -0.220268 | 0.021620 | -0.198648 | 0.560354 | 4.210701 | 0.477431 |
| 231 | 230 | 32 | 20 | 12 | 0 | -0.181772 | 0.031792 | -0.149981 | 0.423970 | 5.299450 | 0.523003 |
| 232 | 231 | 32 | 23 | 9 | 0 | -0.152074 | 0.028895 | -0.123179 | 0.487975 | 4.135168 | 0.485460 |
| 233 | 232 | 32 | 20 | 12 | 0 | -0.201816 | 0.025977 | -0.175838 | 0.566303 | 4.495883 | 0.489800 |
| 234 | 233 | 32 | 22 | 10 | 0 | -0.258941 | 0.020110 | -0.238830 | 0.715067 | 4.681540 | 0.459635 |
| 235 | 234 | 32 | 27 | 5 | 0 | -0.093019 | 0.023758 | -0.069261 | 0.478171 | 5.523057 | 0.446615 |
| 236 | 235 | 32 | 24 | 8 | 0 | -0.191222 | 0.021548 | -0.169674 | 0.643692 | 3.459028 | 0.471354 |
| 237 | 236 | 32 | 24 | 8 | 0 | -0.140953 | 0.040000 | -0.100953 | 0.455626 | 7.755086 | 0.465495 |
| 238 | 237 | 32 | 25 | 7 | 0 | -0.067152 | 0.021242 | -0.045910 | 0.526051 | 3.726365 | 0.446398 |
| 239 | 238 | 32 | 24 | 8 | 0 | -0.152212 | 0.025579 | -0.126632 | 0.388168 | 3.554295 | 0.513021 |
| 240 | 239 | 32 | 26 | 6 | 0 | -0.112556 | 0.020231 | -0.092325 | 0.489964 | 3.742268 | 0.509983 |
| 241 | 240 | 32 | 19 | 13 | 0 | -0.181048 | 0.027570 | -0.153478 | 0.495763 | 4.627257 | 0.488715 |
| 242 | 241 | 32 | 28 | 4 | 0 | -0.080762 | 0.025136 | -0.055626 | 0.477072 | 5.438363 | 0.459418 |
| 243 | 242 | 32 | 22 | 10 | 0 | -0.218766 | 0.023405 | -0.195361 | 0.564443 | 4.092290 | 0.456163 |
| 244 | 243 | 32 | 21 | 11 | 0 | -0.241601 | 0.026979 | -0.214622 | 0.555853 | 5.491285 | 0.473741 |
| 245 | 244 | 32 | 20 | 12 | 0 | -0.140475 | 0.033318 | -0.107157 | 0.471047 | 6.074716 | 0.500217 |
| 246 | 245 | 32 | 21 | 11 | 0 | -0.160241 | 0.032328 | -0.127913 | 0.400582 | 4.048635 | 0.463542 |
| 247 | 246 | 32 | 17 | 15 | 0 | -0.259974 | 0.027776 | -0.232198 | 0.494602 | 4.734859 | 0.479818 |
| 248 | 247 | 32 | 23 | 9 | 0 | -0.123687 | 0.042139 | -0.081549 | 0.429395 | 6.333188 | 0.482639 |
| 249 | 248 | 32 | 20 | 12 | 0 | -0.198326 | 0.037941 | -0.160385 | 0.510059 | 6.646580 | 0.510417 |
| 250 | 249 | 32 | 24 | 8 | 0 | -0.231900 | 0.028890 | -0.203010 | 0.509797 | 5.402647 | 0.468099 |
| 251 | 250 | 32 | 23 | 9 | 0 | -0.262224 | 0.016114 | -0.246110 | 0.671330 | 3.583457 | 0.483073 |
| 252 | 251 | 32 | 23 | 9 | 0 | -0.110907 | 0.052886 | -0.058021 | 0.502372 | 9.779437 | 0.489149 |
| 253 | 252 | 32 | 24 | 8 | 0 | -0.113605 | 0.043537 | -0.070068 | 0.383677 | 8.269410 | 0.496962 |
| 254 | 253 | 32 | 26 | 6 | 0 | -0.060936 | 0.033078 | -0.027858 | 0.377047 | 4.904278 | 0.493056 |
| 255 | 254 | 32 | 22 | 10 | 0 | -0.081714 | 0.032725 | -0.048989 | 0.490380 | 6.079888 | 0.466580 |
| 256 | 255 | 32 | 21 | 11 | 0 | -0.175879 | 0.034120 | -0.141759 | 0.467576 | 5.128890 | 0.483290 |
| 257 | 256 | 32 | 19 | 13 | 0 | -0.240480 | 0.038681 | -0.201799 | 0.438400 | 6.750849 | 0.515625 |
| 258 | 257 | 32 | 25 | 7 | 0 | -0.212720 | 0.045848 | -0.166872 | 0.508881 | 8.837740 | 0.502604 |
| 259 | 258 | 32 | 24 | 8 | 0 | -0.196643 | 0.035276 | -0.161367 | 0.468231 | 5.940848 | 0.472656 |
| 260 | 259 | 32 | 20 | 12 | 0 | -0.201712 | 0.025347 | -0.176366 | 0.610873 | 5.096651 | 0.482422 |
| 261 | 260 | 32 | 20 | 12 | 0 | -0.220085 | 0.032902 | -0.187183 | 0.553773 | 6.822212 | 0.465929 |
| 262 | 261 | 32 | 25 | 7 | 0 | -0.122738 | 0.028260 | -0.094478 | 0.446278 | 5.565635 | 0.477214 |
| 263 | 262 | 32 | 20 | 12 | 0 | -0.238697 | 0.019919 | -0.218778 | 0.675343 | 4.769442 | 0.470486 |
| 264 | 263 | 32 | 27 | 5 | 0 | -0.075377 | 0.027114 | -0.048263 | 0.530934 | 4.339122 | 0.462674 |
| 265 | 264 | 32 | 19 | 13 | 0 | -0.107876 | 0.034399 | -0.073477 | 0.379894 | 6.328398 | 0.490234 |
| 266 | 265 | 32 | 24 | 8 | 0 | -0.169012 | 0.035305 | -0.133706 | 0.369668 | 4.600914 | 0.447049 |
| 267 | 266 | 32 | 18 | 14 | 0 | -0.238013 | 0.033598 | -0.204414 | 0.482376 | 5.049306 | 0.494358 |
| 268 | 267 | 32 | 22 | 10 | 0 | -0.160639 | 0.040876 | -0.119763 | 0.493887 | 6.076235 | 0.493273 |
| 269 | 268 | 32 | 27 | 5 | 0 | -0.056851 | 0.041831 | -0.015019 | 0.359303 | 4.732974 | 0.442925 |
| 270 | 269 | 32 | 23 | 9 | 0 | -0.134691 | 0.022385 | -0.112306 | 0.627803 | 4.102799 | 0.440538 |
| 271 | 270 | 32 | 23 | 9 | 0 | -0.209811 | 0.023132 | -0.186679 | 0.490213 | 5.085336 | 0.496962 |
| 272 | 271 | 32 | 23 | 9 | 0 | -0.066615 | 0.032645 | -0.033970 | 0.576965 | 5.930298 | 0.481337 |
| 273 | 272 | 32 | 17 | 15 | 0 | -0.214765 | 0.028229 | -0.186536 | 0.536610 | 6.407174 | 0.498481 |
| 274 | 273 | 32 | 19 | 13 | 0 | -0.175669 | 0.031070 | -0.144599 | 0.484026 | 5.587460 | 0.455946 |
| 275 | 274 | 32 | 17 | 15 | 0 | -0.273350 | 0.028873 | -0.244477 | 0.521865 | 5.730852 | 0.514757 |
| 276 | 275 | 32 | 24 | 8 | 0 | -0.161340 | 0.036097 | -0.125243 | 0.406860 | 5.674265 | 0.479167 |
| 277 | 276 | 32 | 22 | 10 | 0 | -0.189592 | 0.038727 | -0.150866 | 0.408942 | 7.015451 | 0.439453 |
| 278 | 277 | 32 | 20 | 12 | 0 | -0.298028 | 0.031358 | -0.266670 | 0.591047 | 6.543889 | 0.488715 |
| 279 | 278 | 32 | 24 | 8 | 0 | -0.223718 | 0.025981 | -0.197737 | 0.593979 | 4.938435 | 0.454427 |
| 280 | 279 | 32 | 17 | 15 | 0 | -0.256914 | 0.026242 | -0.230672 | 0.382747 | 4.958957 | 0.483507 |
| 281 | 280 | 32 | 16 | 16 | 0 | -0.199767 | 0.031301 | -0.168466 | 0.553383 | 7.070653 | 0.485026 |
| 282 | 281 | 32 | 16 | 16 | 0 | -0.153217 | 0.034044 | -0.119172 | 0.606412 | 7.341481 | 0.453993 |
| 283 | 282 | 32 | 23 | 8 | 1 | -0.022083 | 0.044671 | 0.022587 | 0.137638 | 6.588015 | 0.460286 |
| 284 | 283 | 32 | 16 | 16 | 0 | -0.083243 | 0.035274 | -0.047969 | 0.349064 | 5.142275 | 0.472656 |
| 285 | 284 | 32 | 24 | 8 | 0 | -0.200951 | 0.042902 | -0.158049 | 0.434309 | 8.097031 | 0.490668 |
| 286 | 285 | 32 | 20 | 12 | 0 | -0.198392 | 0.049749 | -0.148642 | 0.357795 | 7.490377 | 0.506293 |
| 287 | 286 | 32 | 17 | 15 | 0 | -0.294429 | 0.039508 | -0.254921 | 0.496664 | 7.038927 | 0.482639 |
| 288 | 287 | 32 | 17 | 15 | 0 | -0.161177 | 0.032031 | -0.129146 | 0.476389 | 4.804127 | 0.486979 |
| 289 | 288 | 32 | 23 | 9 | 0 | -0.218284 | 0.034393 | -0.183891 | 0.416432 | 5.210574 | 0.471137 |
| 290 | 289 | 32 | 20 | 12 | 0 | -0.185754 | 0.032034 | -0.153721 | 0.452229 | 5.563419 | 0.508030 |
| 291 | 290 | 32 | 20 | 12 | 0 | -0.132705 | 0.036634 | -0.096071 | 0.367007 | 6.429959 | 0.478950 |
| 292 | 291 | 32 | 16 | 16 | 0 | -0.214962 | 0.028073 | -0.186889 | 0.558464 | 6.478832 | 0.496311 |
| 293 | 292 | 32 | 18 | 14 | 0 | -0.220471 | 0.025842 | -0.194629 | 0.471567 | 4.585505 | 0.487630 |
| 294 | 293 | 32 | 21 | 11 | 0 | -0.196182 | 0.027696 | -0.168486 | 0.472748 | 4.109317 | 0.459635 |
| 295 | 294 | 32 | 26 | 6 | 0 | -0.166696 | 0.036853 | -0.129842 | 0.342146 | 5.289600 | 0.483724 |
| 296 | 295 | 32 | 21 | 11 | 0 | -0.208800 | 0.037163 | -0.171638 | 0.424708 | 5.463850 | 0.488932 |
| 297 | 296 | 32 | 18 | 14 | 0 | -0.217069 | 0.030890 | -0.186180 | 0.445798 | 5.554705 | 0.491536 |
| 298 | 297 | 32 | 20 | 12 | 0 | -0.139235 | 0.034671 | -0.104564 | 0.347249 | 5.269386 | 0.491970 |
| 299 | 298 | 32 | 21 | 11 | 0 | -0.162597 | 0.031363 | -0.131234 | 0.383422 | 5.512264 | 0.505642 |
| 300 | 299 | 32 | 24 | 8 | 0 | -0.214501 | 0.028942 | -0.185559 | 0.412744 | 3.938243 | 0.480252 |
| 301 | 300 | 32 | 25 | 7 | 0 | -0.163339 | 0.016422 | -0.146917 | 0.655286 | 4.396513 | 0.469618 |
| 302 | 301 | 32 | 22 | 10 | 0 | -0.202424 | 0.034729 | -0.167695 | 0.439156 | 5.753475 | 0.487630 |
| 303 | 302 | 32 | 27 | 5 | 0 | -0.156197 | 0.022870 | -0.133327 | 0.413132 | 4.528772 | 0.467448 |
| 304 | 303 | 32 | 19 | 13 | 0 | -0.166144 | 0.033650 | -0.132493 | 0.389895 | 6.172255 | 0.495877 |
| 305 | 304 | 32 | 26 | 6 | 0 | -0.074784 | 0.026120 | -0.048664 | 0.468505 | 3.354728 | 0.460069 |
| 306 | 305 | 32 | 19 | 13 | 0 | -0.260295 | 0.017598 | -0.242697 | 0.693511 | 3.730810 | 0.484375 |
| 307 | 306 | 32 | 22 | 10 | 0 | -0.133305 | 0.028442 | -0.104863 | 0.516110 | 4.060721 | 0.478950 |
| 308 | 307 | 32 | 22 | 10 | 0 | -0.170893 | 0.031767 | -0.139126 | 0.517195 | 4.160437 | 0.490017 |
| 309 | 308 | 32 | 25 | 7 | 0 | -0.162033 | 0.028111 | -0.133922 | 0.474022 | 4.442452 | 0.463759 |
| 310 | 309 | 32 | 24 | 8 | 0 | -0.157999 | 0.029047 | -0.128952 | 0.474556 | 3.656389 | 0.444010 |
| 311 | 310 | 32 | 17 | 15 | 0 | -0.147905 | 0.030996 | -0.116909 | 0.474489 | 5.384871 | 0.476780 |
| 312 | 311 | 32 | 26 | 6 | 0 | -0.224227 | 0.019093 | -0.205134 | 0.562985 | 3.744843 | 0.451606 |
| 313 | 312 | 32 | 25 | 7 | 0 | -0.149318 | 0.022478 | -0.126840 | 0.581253 | 4.257948 | 0.465061 |
| 314 | 313 | 32 | 23 | 9 | 0 | -0.130680 | 0.023838 | -0.106842 | 0.570275 | 4.162709 | 0.477865 |
| 315 | 314 | 32 | 23 | 9 | 0 | -0.085799 | 0.031549 | -0.054250 | 0.420958 | 4.594652 | 0.510200 |
| 316 | 315 | 32 | 25 | 7 | 0 | -0.109987 | 0.027534 | -0.082453 | 0.466097 | 3.699254 | 0.455295 |
| 317 | 316 | 32 | 22 | 10 | 0 | -0.152765 | 0.026758 | -0.126007 | 0.552092 | 4.029469 | 0.470486 |
| 318 | 317 | 32 | 24 | 8 | 0 | -0.056893 | 0.031633 | -0.025261 | 0.514640 | 4.689834 | 0.504991 |
| 319 | 318 | 32 | 27 | 5 | 0 | -0.162228 | 0.025658 | -0.136570 | 0.533856 | 4.204960 | 0.470269 |
| 320 | 319 | 32 | 20 | 12 | 0 | -0.220745 | 0.024097 | -0.196648 | 0.625197 | 4.948747 | 0.471137 |
| 321 | 320 | 32 | 20 | 12 | 0 | -0.215997 | 0.018659 | -0.197337 | 0.605612 | 3.230451 | 0.475477 |
| 322 | 321 | 32 | 22 | 10 | 0 | -0.099291 | 0.035976 | -0.063315 | 0.445900 | 6.128141 | 0.496962 |
| 323 | 322 | 32 | 24 | 8 | 0 | -0.184160 | 0.029759 | -0.154401 | 0.425360 | 3.915600 | 0.472439 |
| 324 | 323 | 32 | 24 | 8 | 0 | -0.145793 | 0.027970 | -0.117822 | 0.448695 | 4.082984 | 0.503906 |
| 325 | 324 | 32 | 21 | 11 | 0 | -0.161296 | 0.028276 | -0.133020 | 0.497386 | 4.110831 | 0.480903 |
| 326 | 325 | 32 | 19 | 13 | 0 | -0.251418 | 0.020229 | -0.231189 | 0.611343 | 3.556575 | 0.475043 |
| 327 | 326 | 32 | 18 | 14 | 0 | -0.211471 | 0.024337 | -0.187134 | 0.619758 | 5.425488 | 0.464410 |
| 328 | 327 | 32 | 20 | 12 | 0 | -0.220300 | 0.022763 | -0.197537 | 0.575837 | 4.182484 | 0.453776 |
| 329 | 328 | 32 | 26 | 6 | 0 | -0.125788 | 0.026478 | -0.099310 | 0.566723 | 4.424840 | 0.488064 |
| 330 | 329 | 32 | 24 | 8 | 0 | -0.146230 | 0.026649 | -0.119581 | 0.574038 | 4.151114 | 0.469835 |
| 331 | 330 | 32 | 26 | 6 | 0 | -0.071309 | 0.033727 | -0.037582 | 0.455778 | 5.102016 | 0.440538 |
| 332 | 331 | 32 | 26 | 6 | 0 | -0.113605 | 0.026277 | -0.087328 | 0.482696 | 3.819385 | 0.479601 |
| 333 | 332 | 32 | 23 | 9 | 0 | -0.197020 | 0.027725 | -0.169295 | 0.601303 | 4.859469 | 0.470052 |
| 334 | 333 | 32 | 23 | 9 | 0 | -0.140205 | 0.030039 | -0.110167 | 0.482044 | 4.020775 | 0.483073 |
| 335 | 334 | 32 | 18 | 14 | 0 | -0.260305 | 0.025776 | -0.234530 | 0.634633 | 5.083899 | 0.494141 |
| 336 | 335 | 32 | 17 | 15 | 0 | -0.237299 | 0.030169 | -0.207130 | 0.390945 | 4.147949 | 0.515408 |
| 337 | 336 | 32 | 25 | 7 | 0 | -0.061889 | 0.027370 | -0.034519 | 0.586656 | 5.361808 | 0.422960 |
| 338 | 337 | 32 | 29 | 3 | 0 | -0.071087 | 0.016145 | -0.054942 | 0.632149 | 3.897765 | 0.473307 |
| 339 | 338 | 32 | 23 | 9 | 0 | -0.196341 | 0.022586 | -0.173756 | 0.658556 | 5.718825 | 0.492188 |
| 340 | 339 | 32 | 24 | 8 | 0 | -0.084279 | 0.057086 | -0.027193 | 0.336107 | 9.170257 | 0.469835 |
| 341 | 340 | 32 | 23 | 9 | 0 | -0.182382 | 0.025395 | -0.156987 | 0.565574 | 5.646680 | 0.488064 |
| 342 | 341 | 32 | 26 | 6 | 0 | -0.190348 | 0.025718 | -0.164630 | 0.436755 | 3.371231 | 0.471354 |
| 343 | 342 | 32 | 23 | 9 | 0 | -0.201387 | 0.025107 | -0.176280 | 0.553788 | 4.443755 | 0.476780 |
| 344 | 343 | 32 | 25 | 7 | 0 | -0.188140 | 0.029090 | -0.159050 | 0.484960 | 5.069362 | 0.462891 |
| 345 | 344 | 32 | 21 | 11 | 0 | -0.154012 | 0.032745 | -0.121267 | 0.429750 | 4.889584 | 0.459201 |
| 346 | 345 | 32 | 23 | 9 | 0 | -0.107772 | 0.037311 | -0.070462 | 0.309256 | 4.540135 | 0.466146 |
| 347 | 346 | 32 | 24 | 8 | 0 | -0.158895 | 0.023754 | -0.135141 | 0.583862 | 4.122833 | 0.474392 |
| 348 | 347 | 32 | 22 | 10 | 0 | -0.180384 | 0.026736 | -0.153649 | 0.526824 | 5.515318 | 0.498481 |
| 349 | 348 | 32 | 23 | 9 | 0 | -0.181329 | 0.021972 | -0.159358 | 0.529271 | 3.252456 | 0.470703 |
| 350 | 349 | 32 | 18 | 14 | 0 | -0.286839 | 0.021169 | -0.265670 | 0.616723 | 4.572168 | 0.459635 |
| 351 | 350 | 32 | 26 | 6 | 0 | -0.188743 | 0.024035 | -0.164709 | 0.585871 | 3.931032 | 0.525825 |
| 352 | 351 | 32 | 20 | 12 | 0 | -0.117060 | 0.034891 | -0.082169 | 0.383099 | 4.927951 | 0.488715 |
| 353 | 352 | 32 | 24 | 8 | 0 | -0.172314 | 0.026794 | -0.145521 | 0.628805 | 5.229125 | 0.452474 |
| 354 | 353 | 32 | 19 | 13 | 0 | -0.282414 | 0.025400 | -0.257015 | 0.581589 | 4.673002 | 0.521484 |
| 355 | 354 | 32 | 25 | 7 | 0 | -0.151360 | 0.034464 | -0.116897 | 0.337446 | 3.995060 | 0.478950 |
| 356 | 355 | 32 | 27 | 5 | 0 | -0.183222 | 0.017218 | -0.166005 | 0.694290 | 3.760795 | 0.475043 |
| 357 | 356 | 32 | 26 | 6 | 0 | -0.054847 | 0.021587 | -0.033260 | 0.553775 | 5.022639 | 0.477431 |
| 358 | 357 | 32 | 23 | 9 | 0 | -0.214927 | 0.029014 | -0.185912 | 0.598539 | 6.593942 | 0.469835 |
| 359 | 358 | 32 | 24 | 8 | 0 | -0.088200 | 0.048347 | -0.039853 | 0.394187 | 7.864809 | 0.471788 |
| 360 | 359 | 32 | 23 | 9 | 0 | -0.115612 | 0.027422 | -0.088190 | 0.536350 | 4.259619 | 0.467014 |
| 361 | 360 | 32 | 25 | 7 | 0 | -0.130408 | 0.033114 | -0.097294 | 0.542084 | 4.881067 | 0.476997 |
| 362 | 361 | 32 | 24 | 8 | 0 | -0.076098 | 0.038310 | -0.037788 | 0.419882 | 4.974463 | 0.482205 |
| 363 | 362 | 32 | 27 | 5 | 0 | -0.097503 | 0.034636 | -0.062867 | 0.534663 | 5.750879 | 0.453776 |
| 364 | 363 | 32 | 20 | 12 | 0 | -0.277226 | 0.025088 | -0.252138 | 0.575271 | 4.070889 | 0.484158 |
| 365 | 364 | 32 | 26 | 6 | 0 | -0.134983 | 0.028451 | -0.106533 | 0.525130 | 4.482610 | 0.468750 |
| 366 | 365 | 32 | 20 | 12 | 0 | -0.086897 | 0.032409 | -0.054488 | 0.482026 | 5.649360 | 0.486979 |
| 367 | 366 | 32 | 30 | 2 | 0 | -0.073965 | 0.021518 | -0.052447 | 0.300100 | 3.952684 | 0.478950 |
| 368 | 367 | 32 | 25 | 7 | 0 | -0.189298 | 0.020263 | -0.169035 | 0.561681 | 4.159988 | 0.446181 |
| 369 | 368 | 32 | 23 | 9 | 0 | -0.077904 | 0.027044 | -0.050859 | 0.502822 | 5.072946 | 0.453342 |
| 370 | 369 | 32 | 26 | 6 | 0 | -0.134352 | 0.024292 | -0.110061 | 0.455775 | 4.329955 | 0.462891 |
| 371 | 370 | 32 | 26 | 6 | 0 | -0.169173 | 0.024487 | -0.144686 | 0.596166 | 3.903085 | 0.469835 |
| 372 | 371 | 32 | 16 | 16 | 0 | -0.251293 | 0.023922 | -0.227371 | 0.493790 | 3.513412 | 0.517361 |
| 373 | 372 | 32 | 20 | 12 | 0 | -0.216067 | 0.028388 | -0.187679 | 0.581932 | 4.172618 | 0.501519 |
| 374 | 373 | 32 | 26 | 6 | 0 | -0.169321 | 0.034215 | -0.135105 | 0.381382 | 5.050810 | 0.426432 |
| 375 | 374 | 32 | 24 | 8 | 0 | -0.128451 | 0.034510 | -0.093941 | 0.439683 | 4.195790 | 0.502604 |
| 376 | 375 | 32 | 22 | 10 | 0 | -0.238303 | 0.020135 | -0.218168 | 0.585936 | 3.623359 | 0.481554 |
| 377 | 376 | 32 | 22 | 10 | 0 | -0.174302 | 0.035602 | -0.138700 | 0.452866 | 5.828190 | 0.451389 |
| 378 | 377 | 32 | 26 | 6 | 0 | -0.159927 | 0.022418 | -0.137509 | 0.569285 | 4.183426 | 0.509115 |
| 379 | 378 | 32 | 23 | 9 | 0 | -0.204179 | 0.017479 | -0.186700 | 0.584747 | 3.686796 | 0.498264 |
| 380 | 379 | 32 | 19 | 13 | 0 | -0.151881 | 0.026511 | -0.125370 | 0.482050 | 3.733399 | 0.475477 |
| 381 | 380 | 32 | 24 | 8 | 0 | -0.249493 | 0.025408 | -0.224084 | 0.561531 | 4.329298 | 0.498481 |
| 382 | 381 | 32 | 20 | 12 | 0 | -0.225242 | 0.025914 | -0.199328 | 0.617687 | 4.503998 | 0.482205 |
| 383 | 382 | 32 | 26 | 6 | 0 | -0.173419 | 0.032987 | -0.140432 | 0.403976 | 4.060524 | 0.459201 |
| 384 | 383 | 32 | 28 | 4 | 0 | -0.145715 | 0.025296 | -0.120419 | 0.403978 | 4.215964 | 0.450304 |
| 385 | 384 | 32 | 24 | 8 | 0 | -0.200399 | 0.019590 | -0.180809 | 0.656001 | 3.809542 | 0.491970 |
| 386 | 385 | 32 | 23 | 9 | 0 | -0.178520 | 0.028242 | -0.150278 | 0.567545 | 5.917689 | 0.466363 |
| 387 | 386 | 32 | 17 | 15 | 0 | -0.191801 | 0.031516 | -0.160285 | 0.475832 | 5.984196 | 0.483507 |
| 388 | 387 | 32 | 22 | 10 | 0 | -0.209577 | 0.020465 | -0.189112 | 0.633569 | 3.338685 | 0.500434 |
| 389 | 388 | 32 | 26 | 6 | 0 | -0.073868 | 0.037547 | -0.036321 | 0.336934 | 3.698907 | 0.493056 |
| 390 | 389 | 32 | 19 | 13 | 0 | -0.321166 | 0.027566 | -0.293600 | 0.570384 | 5.008602 | 0.480903 |
| 391 | 390 | 32 | 20 | 12 | 0 | -0.171239 | 0.031841 | -0.139399 | 0.409908 | 4.104012 | 0.488281 |
| 392 | 391 | 32 | 16 | 16 | 0 | -0.222862 | 0.024116 | -0.198746 | 0.572710 | 4.489810 | 0.471571 |
| 393 | 392 | 32 | 22 | 10 | 0 | -0.219413 | 0.025234 | -0.194179 | 0.576646 | 4.735789 | 0.481337 |
| 394 | 393 | 32 | 21 | 11 | 0 | -0.204233 | 0.028005 | -0.176228 | 0.409009 | 3.341756 | 0.488281 |
| 395 | 394 | 32 | 17 | 15 | 0 | -0.067830 | 0.046071 | -0.021759 | 0.154102 | 6.769256 | 0.475477 |
| 396 | 395 | 32 | 23 | 9 | 0 | -0.173404 | 0.029655 | -0.143749 | 0.320085 | 4.031266 | 0.470703 |
| 397 | 396 | 32 | 22 | 10 | 0 | -0.252594 | 0.024366 | -0.228228 | 0.548827 | 3.965890 | 0.455729 |
| 398 | 397 | 32 | 21 | 11 | 0 | -0.176330 | 0.023898 | -0.152432 | 0.575646 | 4.648020 | 0.481988 |
| 399 | 398 | 32 | 26 | 6 | 0 | -0.089783 | 0.026741 | -0.063043 | 0.484056 | 4.294393 | 0.456814 |
| 400 | 399 | 32 | 20 | 12 | 0 | -0.188943 | 0.023755 | -0.165188 | 0.583732 | 4.257800 | 0.480035 |
| 401 | 400 | 32 | 24 | 8 | 0 | -0.166601 | 0.030496 | -0.136105 | 0.423376 | 4.504730 | 0.459635 |
| 402 | 401 | 32 | 26 | 6 | 0 | -0.229698 | 0.019065 | -0.210633 | 0.524601 | 4.288643 | 0.462891 |
| 403 | 402 | 32 | 23 | 9 | 0 | -0.167908 | 0.024800 | -0.143108 | 0.536211 | 4.182218 | 0.486111 |
| 404 | 403 | 32 | 20 | 12 | 0 | -0.234732 | 0.019025 | -0.215708 | 0.626809 | 4.260442 | 0.474392 |
| 405 | 404 | 32 | 22 | 10 | 0 | -0.195007 | 0.027398 | -0.167609 | 0.538124 | 4.086753 | 0.444444 |
| 406 | 405 | 32 | 20 | 12 | 0 | -0.218007 | 0.019631 | -0.198376 | 0.645763 | 3.394276 | 0.483941 |
| 407 | 406 | 32 | 22 | 10 | 0 | -0.117108 | 0.034631 | -0.082478 | 0.408780 | 4.428739 | 0.471137 |
| 408 | 407 | 32 | 26 | 6 | 0 | -0.199281 | 0.028545 | -0.170736 | 0.439941 | 4.530488 | 0.472439 |
| 409 | 408 | 32 | 23 | 9 | 0 | -0.061816 | 0.041853 | -0.019963 | 0.321274 | 4.117123 | 0.479818 |
| 410 | 409 | 32 | 21 | 11 | 0 | -0.202733 | 0.030365 | -0.172368 | 0.496063 | 3.913967 | 0.460286 |
| 411 | 410 | 32 | 26 | 6 | 0 | -0.049332 | 0.023719 | -0.025612 | 0.611390 | 3.567041 | 0.471137 |
| 412 | 411 | 32 | 27 | 5 | 0 | -0.132412 | 0.018780 | -0.113632 | 0.570865 | 3.382880 | 0.476346 |
| 413 | 412 | 32 | 25 | 7 | 0 | -0.106878 | 0.025284 | -0.081594 | 0.553237 | 4.867912 | 0.497830 |
| 414 | 413 | 32 | 21 | 11 | 0 | -0.200881 | 0.021907 | -0.178973 | 0.653716 | 5.099138 | 0.496745 |
| 415 | 414 | 32 | 25 | 7 | 0 | -0.167565 | 0.031526 | -0.136039 | 0.338006 | 4.272806 | 0.482639 |
| 416 | 415 | 32 | 23 | 9 | 0 | -0.261244 | 0.024343 | -0.236902 | 0.526436 | 4.356237 | 0.498698 |
| 417 | 416 | 32 | 25 | 7 | 0 | -0.174632 | 0.029626 | -0.145006 | 0.501739 | 4.558272 | 0.491319 |
| 418 | 417 | 32 | 23 | 9 | 0 | -0.157573 | 0.034792 | -0.122782 | 0.355546 | 3.939096 | 0.489800 |
| 419 | 418 | 32 | 27 | 5 | 0 | -0.086257 | 0.033506 | -0.052751 | 0.365022 | 4.108274 | 0.458116 |
| 420 | 419 | 32 | 28 | 4 | 0 | -0.065265 | 0.028383 | -0.036882 | 0.403933 | 4.665237 | 0.438151 |
| 421 | 420 | 32 | 28 | 4 | 0 | -0.103753 | 0.021028 | -0.082725 | 0.426815 | 3.193319 | 0.461589 |
| 422 | 421 | 32 | 26 | 6 | 0 | -0.086594 | 0.020737 | -0.065858 | 0.427778 | 4.140829 | 0.486111 |
| 423 | 422 | 32 | 22 | 10 | 0 | -0.220422 | 0.032362 | -0.188060 | 0.514356 | 6.013958 | 0.519965 |
| 424 | 423 | 32 | 24 | 8 | 0 | -0.214896 | 0.017194 | -0.197702 | 0.591042 | 4.112669 | 0.443793 |
| 425 | 424 | 32 | 24 | 8 | 0 | -0.165940 | 0.028143 | -0.137798 | 0.486126 | 4.438909 | 0.448785 |
| 426 | 425 | 32 | 25 | 7 | 0 | -0.228596 | 0.026865 | -0.201732 | 0.546378 | 3.976994 | 0.462023 |
| 427 | 426 | 32 | 25 | 7 | 0 | -0.177361 | 0.022745 | -0.154617 | 0.487020 | 4.283368 | 0.486762 |
| 428 | 427 | 32 | 26 | 6 | 0 | -0.154872 | 0.024012 | -0.130860 | 0.494203 | 3.910904 | 0.477431 |
| 429 | 428 | 32 | 22 | 10 | 0 | -0.042337 | 0.033893 | -0.008444 | 0.556778 | 5.544361 | 0.481554 |
| 430 | 429 | 32 | 22 | 10 | 0 | -0.203000 | 0.022575 | -0.180425 | 0.492395 | 4.092284 | 0.517361 |
| 431 | 430 | 32 | 16 | 16 | 0 | -0.263852 | 0.020677 | -0.243175 | 0.598162 | 4.838646 | 0.510634 |
| 432 | 431 | 32 | 23 | 9 | 0 | -0.148925 | 0.029095 | -0.119830 | 0.520507 | 4.543532 | 0.488064 |
| 433 | 432 | 32 | 20 | 12 | 0 | -0.301289 | 0.028615 | -0.272674 | 0.477767 | 4.344353 | 0.477431 |
| 434 | 433 | 32 | 22 | 10 | 0 | -0.166865 | 0.030386 | -0.136479 | 0.565034 | 4.734128 | 0.490017 |
| 435 | 434 | 32 | 19 | 13 | 0 | -0.224310 | 0.021688 | -0.202622 | 0.637496 | 3.094615 | 0.473958 |
| 436 | 435 | 32 | 19 | 13 | 0 | -0.220106 | 0.024796 | -0.195309 | 0.576878 | 4.840342 | 0.500868 |
| 437 | 436 | 32 | 24 | 8 | 0 | -0.109812 | 0.033462 | -0.076350 | 0.463626 | 5.080105 | 0.466146 |
| 438 | 437 | 32 | 22 | 10 | 0 | -0.092087 | 0.035640 | -0.056447 | 0.495784 | 4.977369 | 0.430339 |
| 439 | 438 | 32 | 25 | 7 | 0 | -0.098094 | 0.032147 | -0.065948 | 0.350895 | 4.803741 | 0.476345 |
| 440 | 439 | 32 | 23 | 9 | 0 | -0.233490 | 0.030133 | -0.203357 | 0.495526 | 4.369944 | 0.470703 |
| 441 | 440 | 32 | 25 | 7 | 0 | -0.102472 | 0.029912 | -0.072561 | 0.545161 | 4.458526 | 0.484809 |
| 442 | 441 | 32 | 23 | 9 | 0 | -0.219549 | 0.026682 | -0.192867 | 0.441547 | 3.439749 | 0.527127 |
| 443 | 442 | 32 | 23 | 9 | 0 | -0.164165 | 0.030049 | -0.134116 | 0.557369 | 5.549280 | 0.485894 |
| 444 | 443 | 32 | 26 | 6 | 0 | -0.131431 | 0.019769 | -0.111662 | 0.590256 | 4.137437 | 0.504557 |
| 445 | 444 | 32 | 24 | 8 | 0 | -0.133188 | 0.029501 | -0.103687 | 0.423992 | 4.740489 | 0.523003 |
| 446 | 445 | 32 | 24 | 8 | 0 | -0.177610 | 0.026570 | -0.151041 | 0.347968 | 3.501866 | 0.474826 |
| 447 | 446 | 32 | 23 | 9 | 0 | -0.188904 | 0.022341 | -0.166563 | 0.529837 | 4.285440 | 0.489366 |
| 448 | 447 | 32 | 27 | 5 | 0 | -0.149518 | 0.025810 | -0.123708 | 0.538682 | 4.229466 | 0.454210 |
| 449 | 448 | 32 | 24 | 8 | 0 | -0.141154 | 0.032867 | -0.108287 | 0.422474 | 4.549728 | 0.464410 |
| 450 | 449 | 32 | 21 | 11 | 0 | -0.133448 | 0.025436 | -0.108012 | 0.502382 | 4.045054 | 0.481120 |
| 451 | 450 | 32 | 25 | 7 | 0 | -0.154557 | 0.025488 | -0.129069 | 0.404946 | 4.203612 | 0.488498 |
| 452 | 451 | 32 | 24 | 8 | 0 | -0.130498 | 0.027635 | -0.102863 | 0.459541 | 4.277795 | 0.497830 |
| 453 | 452 | 32 | 23 | 9 | 0 | -0.124179 | 0.034314 | -0.089865 | 0.400331 | 4.603543 | 0.469618 |
| 454 | 453 | 32 | 24 | 8 | 0 | -0.210163 | 0.024809 | -0.185354 | 0.578902 | 3.756584 | 0.476997 |
| 455 | 454 | 32 | 22 | 10 | 0 | -0.184503 | 0.026545 | -0.157958 | 0.542399 | 3.940361 | 0.471137 |
| 456 | 455 | 32 | 24 | 8 | 0 | -0.149373 | 0.029245 | -0.120128 | 0.486400 | 4.074634 | 0.473524 |
| 457 | 456 | 32 | 24 | 8 | 0 | -0.229483 | 0.026760 | -0.202723 | 0.688475 | 5.474136 | 0.506293 |
| 458 | 457 | 32 | 27 | 5 | 0 | -0.057816 | 0.028562 | -0.029254 | 0.411597 | 4.419514 | 0.485894 |
| 459 | 458 | 32 | 20 | 12 | 0 | -0.230232 | 0.033574 | -0.196659 | 0.552632 | 6.499323 | 0.458984 |
| 460 | 459 | 32 | 26 | 6 | 0 | -0.124399 | 0.016156 | -0.108243 | 0.698362 | 4.023145 | 0.433377 |
| 461 | 460 | 32 | 23 | 9 | 0 | -0.133194 | 0.023393 | -0.109801 | 0.550633 | 4.797180 | 0.496528 |
| 462 | 461 | 32 | 23 | 9 | 0 | -0.198178 | 0.026267 | -0.171911 | 0.460653 | 4.572564 | 0.459635 |
| 463 | 462 | 32 | 21 | 11 | 0 | -0.084910 | 0.036020 | -0.048890 | 0.319908 | 4.319060 | 0.484809 |
| 464 | 463 | 32 | 24 | 8 | 0 | -0.235483 | 0.030891 | -0.204592 | 0.618638 | 5.802524 | 0.461372 |
| 465 | 464 | 32 | 24 | 8 | 0 | -0.193829 | 0.043349 | -0.150480 | 0.464444 | 7.389704 | 0.485460 |
| 466 | 465 | 32 | 27 | 5 | 0 | -0.080514 | 0.040403 | -0.040111 | 0.352558 | 5.968389 | 0.492622 |
| 467 | 466 | 32 | 25 | 7 | 0 | -0.169368 | 0.021147 | -0.148221 | 0.635968 | 4.987052 | 0.473307 |
| 468 | 467 | 32 | 23 | 9 | 0 | -0.174749 | 0.037275 | -0.137474 | 0.511922 | 5.801457 | 0.475477 |
| 469 | 468 | 32 | 22 | 10 | 0 | -0.210608 | 0.030708 | -0.179900 | 0.610342 | 6.076097 | 0.468316 |
| 470 | 469 | 32 | 22 | 10 | 0 | -0.149488 | 0.031501 | -0.117987 | 0.563850 | 5.908904 | 0.461155 |
| 471 | 470 | 32 | 27 | 5 | 0 | -0.125142 | 0.020283 | -0.104859 | 0.517749 | 4.564113 | 0.474609 |
| 472 | 471 | 32 | 22 | 10 | 0 | -0.233288 | 0.020997 | -0.212291 | 0.526588 | 3.666414 | 0.466797 |
| 473 | 472 | 32 | 26 | 5 | 1 | -0.186345 | 0.022903 | -0.163443 | 0.438500 | 4.398587 | 0.435981 |
| 474 | 473 | 32 | 21 | 11 | 0 | -0.263696 | 0.025420 | -0.238276 | 0.560209 | 4.488648 | 0.465929 |
| 475 | 474 | 32 | 24 | 8 | 0 | -0.256470 | 0.027421 | -0.229049 | 0.476437 | 4.495648 | 0.438151 |
| 476 | 475 | 32 | 27 | 5 | 0 | -0.203375 | 0.023151 | -0.180224 | 0.579054 | 4.981376 | 0.444878 |
| 477 | 476 | 32 | 28 | 4 | 0 | -0.071747 | 0.016625 | -0.055122 | 0.516900 | 3.565306 | 0.473741 |
| 478 | 477 | 32 | 26 | 6 | 0 | -0.098055 | 0.030409 | -0.067646 | 0.304151 | 4.596863 | 0.449653 |
| 479 | 478 | 32 | 23 | 9 | 0 | -0.239145 | 0.022667 | -0.216478 | 0.666366 | 5.707662 | 0.489800 |
| 480 | 479 | 32 | 24 | 8 | 0 | -0.109361 | 0.039680 | -0.069681 | 0.385509 | 6.681935 | 0.496094 |
| 481 | 480 | 32 | 27 | 5 | 0 | -0.109655 | 0.017426 | -0.092228 | 0.450042 | 4.290956 | 0.470703 |
| 482 | 481 | 32 | 25 | 7 | 0 | -0.207837 | 0.021864 | -0.185973 | 0.616937 | 4.066131 | 0.483290 |
| 483 | 482 | 32 | 23 | 9 | 0 | -0.208734 | 0.022584 | -0.186150 | 0.641415 | 4.777539 | 0.488498 |
| 484 | 483 | 32 | 24 | 8 | 0 | -0.207834 | 0.026835 | -0.180999 | 0.551641 | 4.587902 | 0.463325 |
| 485 | 484 | 32 | 28 | 4 | 0 | -0.092523 | 0.036671 | -0.055852 | 0.353396 | 5.131343 | 0.461806 |
| 486 | 485 | 32 | 24 | 8 | 0 | -0.188516 | 0.027749 | -0.160767 | 0.552199 | 4.736331 | 0.485460 |
| 487 | 486 | 32 | 24 | 8 | 0 | -0.236086 | 0.019424 | -0.216662 | 0.587882 | 3.535387 | 0.472222 |
| 488 | 487 | 32 | 25 | 7 | 0 | -0.130291 | 0.022945 | -0.107346 | 0.549225 | 3.704892 | 0.472873 |
| 489 | 488 | 32 | 27 | 5 | 0 | -0.176890 | 0.018765 | -0.158125 | 0.524865 | 3.699091 | 0.440538 |
| 490 | 489 | 32 | 25 | 7 | 0 | -0.165940 | 0.033589 | -0.132350 | 0.413314 | 4.911287 | 0.477865 |
| 491 | 490 | 32 | 25 | 7 | 0 | -0.195624 | 0.021040 | -0.174585 | 0.583913 | 3.840052 | 0.475260 |
| 492 | 491 | 32 | 23 | 9 | 0 | -0.220791 | 0.029471 | -0.191320 | 0.494177 | 4.314625 | 0.438802 |
| 493 | 492 | 32 | 24 | 8 | 0 | -0.201408 | 0.023883 | -0.177525 | 0.664688 | 4.925162 | 0.465712 |
| 494 | 493 | 32 | 25 | 7 | 0 | -0.155760 | 0.032429 | -0.123331 | 0.464549 | 5.025026 | 0.456814 |
| 495 | 494 | 32 | 26 | 6 | 0 | -0.208204 | 0.026865 | -0.181339 | 0.655463 | 5.914013 | 0.470269 |
| 496 | 495 | 32 | 22 | 10 | 0 | -0.262395 | 0.025775 | -0.236621 | 0.591651 | 4.146944 | 0.484375 |
| 497 | 496 | 32 | 28 | 4 | 0 | -0.034693 | 0.032739 | -0.001954 | 0.377468 | 5.018495 | 0.475911 |
| 498 | 497 | 32 | 25 | 7 | 0 | -0.170256 | 0.024328 | -0.145928 | 0.493613 | 4.401534 | 0.476997 |
| 499 | 498 | 32 | 23 | 9 | 0 | -0.140613 | 0.030603 | -0.110010 | 0.615174 | 5.677070 | 0.453342 |
| 500 | 499 | 32 | 24 | 8 | 0 | -0.189720 | 0.027154 | -0.162566 | 0.468767 | 4.213582 | 0.486762 |

</details>


## GitHub归档说明

本文件是原实验报告的归档副本；已归档的证据链接改为本分支内相对路径，未归档的原机器路径保留文字而不生成失效链接。原机器上的完整工件不受影响。

本次Release仅包含400步完整检查点（四rank DCP、metadata与full_weights），不包含其他步数检查点。550步完整检查点仍保留在原实验机器；564步没有完整检查点，600步没有执行。

未随本次发布上传的原路径：

- `../ppo600-20261215-a1/logs/020_continuation.log`
- `../ppo600-20261215-a1/logs/021_continuation.log`
- `../ppo600-20261215-a1/results-formal-01/resume500_high_precision_600/events.jsonl`
- `../ppo600-20261215-a1/results-formal-02/resume500_high_precision_600/checkpoints/global_step_550/actor`
- `../ppo600-20261215-a1/results-formal-02/resume500_high_precision_600/evaluations/step_550`
- `../ppo600-20261215-a1/results-formal-02/resume500_high_precision_600/events.jsonl`
- `../ppo600-20261215-a1/results-formal-02/resume500_high_precision_600/updates.jsonl`
- `launch.sh`
- `logs/100_formal03_q0_high_precision_500.log`
- `report-assets-500/SHA256SUMS`
- `results-formal-03/q0_high_precision_500/`
- `results-formal-03/q0_high_precision_500/checkpoints/global_step_100/`
- `results-formal-03/q0_high_precision_500/checkpoints/global_step_200/`
- `results-formal-03/q0_high_precision_500/checkpoints/global_step_300/`
- `results-formal-03/q0_high_precision_500/checkpoints/global_step_500/`
- `results-formal-03/q0_high_precision_500/evaluations/`
- `results-formal-03/q0_high_precision_500/events.jsonl`
- `results-formal-03/q0_high_precision_500/resource_samples.jsonl`
- `runtime/libero-config/`
- `src/PhyAI/`
- `src/RLinf-fixed/`
- `src/RLinf-fixed/rlinf/hybrid_engines/fsdp/strategy/fsdp.py`
- `src/RLinf-fixed/rlinf/workers/actor/embodied_fsdp_actor_worker.py`
- `verified-assets/models/RLinf-Pi05-LIBERO-SFT/model.safetensors`
- `verified-assets/models/RLinf-Pi05-LIBERO-SFT/physical-intelligence/libero/norm_stats.json`
- `verified-assets/openpi/big_vision/paligemma_tokenizer.model`
