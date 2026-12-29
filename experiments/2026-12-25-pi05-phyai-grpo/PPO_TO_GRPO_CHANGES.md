# RLinf × PhyAI：从 PPO 接入 GRPO 的代码改动说明

## 1. 改动目标

在原有的 π₀.₅ PPO 训练链路上，将 RLinf 已支持的 GRPO 与 PhyAI 采样后端组合起来。PhyAI 继续负责 LIBERO 环境中的动作生成，RLinf 负责计算优势、重算动作概率、计算损失和更新参数，最后将更新后的 Actor 权重同步至 PhyAI。

本次修改基于 RLinf commit `a067bc6e570c0a65b7116e1e654ca01ab7994653`。核心功能接入只涉及配置校验和新增训练 YAML，未修改 PhyAI 自身源码、CUDA kernel、动作去噪、RLinf 已有的 GRPO 损失公式和 PPO 算法实现。

## 2. 原 PPO 链路与 GRPO 链路

| 模块 | 原 PPO | 接入后的 GRPO |
| --- | --- | --- |
| 采样后端 | PhyAI π₀.₅ | 沿用 PhyAI π₀.₅ |
| 轨迹组织 | 独立采集训练轨迹 | 同一任务、同一初始状态的一组轨迹（8 条） |
| 行为概率 | PhyAI 返回动作 logprob 与去噪链 | 沿用相同回放契约 |
| 优势估计 | Critic + GAE | RLinf 已有的组内相对优势 |
| Value Head | 原 PhyAI PPO 入口要求开启 | Actor-only GRPO 允许关闭 |
| 训练更新 | RLinf Actor/Critic | RLinf Actor |
| 权重同步 | Actor → PhyAI | 沿用 bucket 同步 |

GRPO 的核心变化在于优势来源。对同组的 8 条轨迹，以回报 \(R_i\) 计算相对优势：

\[
A_i = \frac{R_i - \operatorname{mean}(R)}{\operatorname{std}(R) + \epsilon}
\]

再结合有效位置 mask 计算 Actor 损失。此次沿用 RLinf 已有实现，未重新实现组内优势计算或损失。PhyAI 产生的行为概率与 Actor 对同一去噪链重算的概率可能存在数值偏差，因此继续启用原有的概率重算与重要性采样修正。

## 3. 正式接入补丁（4 个文件）

可应用补丁：[`rlinf-phyai-grpo.patch`](rlinf-phyai-grpo.patch)。

### 3.1 `rlinf/config.py`：放开 GRPO 的 Value Head 限制

原来的 `validate_embodied_cfg` 在 PhyAI 训练路径中一律要求 `actor.model.add_value_head=True`，并要求相应的 value 推理配置。因此，不需要 Critic 的 GRPO 无法通过配置校验。

修改后的判断逻辑如下（为便于说明，省略断言文字）：

```python
add_value_head = model_cfg.get("add_value_head", False)

if adv_type != "grpo" or loss_type != "actor":
    assert add_value_head

if add_value_head:
    assert openpi_cfg.get("value_after_vlm", False)
    assert openpi_cfg.get("value_vlm_mode", "mean_token") == "mean_token"
```

只有 GRPO + actor-only 组合允许不带 Value Head。当模型带有 Value Head 时，原有检查仍然执行。PPO 的原有约束不变。

### 3.2 `examples/embodiment/config/libero_spatial_grpo_openpi_pi05_phyai.yaml`：新增训练入口

继承 RLinf 原有 GRPO 配置，再选择 PhyAI 引擎和 bucket 权重同步：

```yaml
defaults:
  - libero_spatial_grpo_openpi_pi05
  - hybrid_engines/phyai@rollout.phyai
  - weight_syncer/bucket_syncer@weight_syncer
  - _self_

algorithm:
  recompute_logprobs: True
  importance_sampling_fix: True
  importance_sampling_clip: 1.0

rollout:
  rollout_backend: phyai
  collect_final_values: False
  phyai:
    plugin: pi05

actor:
  model:
    openpi:
      action_horizon: 10
    openpi_data:
      norm_stats_path: ${actor.model.model_path}/physical-intelligence/libero/norm_stats.json
```

以上是关键配置摘录，完整内容以补丁为准。GRPO 的 `adv_type`、`loss_type` 和每组 8 条轨迹来自被继承的 GRPO 配方。关闭末态 value 采集，继续使用两路图像、三步去噪、10 步模型动作 horizon 和实际执行的 5 步 × 7 维动作。

### 3.3 `tests/unit_tests/test_models.py`：补充回归测试

- 将 PhyAI 训练回放测试参数化，分别覆盖有 Value Head 和无 Value Head 的情况。
- 断言无 Value Head 时不请求 value，返回的 `prev_values` 为 None，同时仍提供正确的行为 logprob 和 replay 去噪链。
- 新增 GRPO 配置测试，验证组大小、actor-only、概率重算、重要性采样、bucket 同步和关闭末态 value。

### 3.4 `.github/workflows/ci-tests.yml`：纳入 CI

把新建的训练 YAML 加入现有 CI 的文件变更触发范围。该改动不涉及训练逻辑。

## 4. Thor 单步验收的临时代码（与正式接入分离）

下面四个文件通过独立的 [`single-step-audit.patch`](single-step-audit.patch) 提供，属于工程验证，不是 GRPO 算法接入的必要改动。

| 文件 | 修改内容 |
| --- | --- |
| `rlinf/envs/sim/libero/libero_env.py` | 在真实 reset 后，将实际应用的 slot、reset ID、task 和 trial 加入 reset 返回值。 |
| `rlinf/workers/env/env_worker.py` | 从 EnvServer 的返回值核对 8 条轨迹的初态一致性；解决 SyncEnvClient 无法直接读取 reset_state_ids 的问题。 |
| `rlinf/workers/actor/embodied_fsdp_actor_worker.py` | 记录组内回报、mask 后的非零优势、梯度范数、Adam step 和参数变化指纹。 |
| `rlinf/runners/embodied_runner.py` | 在第 1 次更新后显式保存 DCP checkpoint 并立即同步新版本给 PhyAI，确保单步验证覆盖完整闭环。 |

审计补丁只用于单步验收。长程训练应移除单步 Runner 覆盖并单独验收正常的更新、保存和恢复流程。

## 5. 实际验证结果

新 Thor107（MAXN，ARM64）上，从官方 BF16 Q0 执行了一次真实 GRPO 更新。

| 项目 | 实测 |
| --- | --- |
| 同一 LIBERO 初态 | task 8，trial 25，reset ID 425 |
| 轨迹数和组内回报 | 8 条；[0, 1, 1, 1, 1, 1, 1, 0] |
| 有效且优势非零的动作块 | 216 |
| 梯度范数 | 6.7283 |
| 更新次数 | Adam step 0 → 1，抽检的动作输出层参数发生变化 |
| 保存 | step 1 DCP-only checkpoint 已生成 |
| 权重同步 | PhyAI 版本 0 → 1，两次均加载 208 项权重 |
| 资源 | cgroup 采样峰值 44.14 GiB；采样记录中 max/oom/oom_kill 为 0；容器正常退出 |

结论：PhyAI 的真实采样、RLinf 的 GRPO 优势计算和反向更新，以及更新后的 PhyAI 权重同步已在单步实验中跑通。此次 8 条轨迹用于训练，不能把 6/8 写作正式任务成功率或学习效果。尚未验证 step 1 的独立恢复、多步稳定性和长程质量。

## 6. 复现入口

- [完整复现说明](README.md)
- [正式接入补丁](rlinf-phyai-grpo.patch)
- [单步验收补丁](single-step-audit.patch)
- [启动脚本](run_smoke.sh) 与 [结果核验脚本](verify_smoke.py)
- [真实单步记录](reference/)

另一台机器先核验固定源码、官方 Q0 和运行环境，依次应用两份补丁，做无训练配置预检，再在资源准入通过后执行一次单步验证。不要直接以此结果启动长程 GRPO。
