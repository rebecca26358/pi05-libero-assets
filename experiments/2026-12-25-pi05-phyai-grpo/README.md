# π₀.₅：用 PhyAI 采样、在 RLinf 中执行 GRPO

这是一份跨机器交接。目标是用官方 BF16 Q0，在同一个 LIBERO 初态采集一组 8 条轨迹，由 RLinf 完成一次真实 GRPO 更新，保存 DCP checkpoint，并把版本 1 的权重同步给 PhyAI。Thor107 已完成一次；接手后先复现这个闭环，再评估是否进入长程训练。

## 改了哪些代码

固定 RLinf 基线：`a067bc6e570c0a65b7116e1e654ca01ab7994653`。接入补丁为 [`rlinf-phyai-grpo.patch`](rlinf-phyai-grpo.patch)，其 SHA-256 为 `1871d79f00b140363ddb89232f2a23ae99264890a6bf37b6f79dc5aa6e45d60b`。

| RLinf 文件 | 修改及作用 |
| --- | --- |
| `rlinf/config.py` | PhyAI 训练过去一律要求 value head。仅对 `adv_type=grpo` 且 `loss_type=actor` 放开此检查；有 value head 时仍检查 `value_after_vlm` 和 `mean_token`，原 PPO 路径继续受原约束。 |
| `examples/embodiment/config/libero_spatial_grpo_openpi_pi05_phyai.yaml` | 继承原 `libero_spatial_grpo_openpi_pi05`，选 PhyAI π₀.₅ 和 bucket 权重同步。关闭采样末态 value，启用 Actor 重算 logprob 和重要性采样修正，修正权重上限 `1.0`。保持模型动作 horizon 10、环境动作块 5 步 × 7 维、三步去噪、两路相机和官方 LIBERO norm。 |
| `tests/unit_tests/test_models.py` | 验证有、无 value head 都能返回行为 logprob 与去噪链，关闭时不请求或返回 value；验证 GRPO 配置和分组、概率重算、同步设置。 |
| `.github/workflows/ci-tests.yml` | 把新 YAML 加入 CI 变更触发范围。 |

PPO 和 GRPO 都能复用现有 PhyAI 采样、去噪链、概率重算与权重同步。差别在训练端的优势：这套 GRPO 对同一初态下独立采样的 8 条轨迹，用回报减组内均值、除以组内标准差，并应用有效动作 mask；不需要 critic。**没有改 PhyAI 仓库、采样 worker、kernel、GRPO 损失或 PPO 公式。**

[`single-step-audit.patch`](single-step-audit.patch) 是 Thor 复验专用，不属于上游接入补丁：

| 复验覆盖文件 | 临时职责 |
| --- | --- |
| `rlinf/envs/sim/libero/libero_env.py` | 在真实 reset 完成后，把实际使用的 slot、reset ID、task、trial 放入 `reset` 的 `info`。 |
| `rlinf/workers/env/env_worker.py` | 从 EnvServer 的 reset 返回值核对 8 个 slot 的顺序与共同初态，拒绝缺失或不匹配。不要从 `SyncEnvClient` 直接读 `reset_state_ids`：远程代理没有这个属性。 |
| `rlinf/workers/actor/embodied_fsdp_actor_worker.py` | 记录组内回报、mask 后非零优势、梯度范数、Adam 状态 step 和 FSDP 参数指纹；不更改优化器计算。 |
| `rlinf/runners/embodied_runner.py` | 仅对单步诊断：第 1 次更新后先存 DCP，再显式同步到 PhyAI，记录版本。不要带着此覆盖进入长程训练。 |

## 在另一台机器上复现

以下在远程 Linux 主机的项目盘执行。目标机器须已具备可用的 NVIDIA/CUDA、Ray、OpenPI、PhyAI、LIBERO 和 MuJoCo EGL 环境。Thor 实测基线是 ARM64、L4T R38.4、CUDA 13.0、PyTorch `2.9.0a0+50eac811a6.nv25.09`、Ray 2.60.0、MuJoCo 3.3.7、FlashInfer 0.6.17，MAXN 模式。ARM64 项目镜像的本机 image ID 为 `sha256:484dceb914b0a7a31d715f3b60d75369eab43ea71590f80cc3d67ecd029bf3f2`；它不在此 GitHub 仓库内。仅在镜像、平台和依赖都一致时描述为精确运行环境复现；其他环境属于链路复验。不要在 x86_64 上直接尝试 ARM64 镜像。适用平台可尝试固定 RLinf 基线自带的安装入口 `bash requirements/install.sh embodied --model openpi --env libero --engine phyai`；该命令不是对其他机器环境或 wheel 兼容性的验收。CPU 接口测试使用 installer 对应的 PhyAI `0.2.0rc1`，不要将该版本号当作 Thor 镜像中源码安装的运行时标识。

```bash
# 用实际远程项目目录替换；/work 是容器内本次独立输出挂载点。
export PROJECT_ROOT=/absolute/path/on/your/project-disk
cd "$PROJECT_ROOT"
GIT_LFS_SKIP_SMUDGE=1 git clone --branch experiments/rlinf-phyai-ppo \
  https://github.com/rebecca26358/pi05-libero-assets.git asset-repo
export HANDOFF="$PROJECT_ROOT/asset-repo/experiments/2026-12-25-pi05-phyai-grpo"
(cd "$HANDOFF" && sha256sum -c SHA256SUMS)
python3 "$PROJECT_ROOT/asset-repo/fetch_assets.py" --dest "$PROJECT_ROOT/shared-assets"
python3 "$PROJECT_ROOT/asset-repo/fetch_assets.py" --dest "$PROJECT_ROOT/shared-assets" --verify-only

git clone https://github.com/RLinf/RLinf.git "$PROJECT_ROOT/RLinf-grpo"
cd "$PROJECT_ROOT/RLinf-grpo"
git checkout --detach a067bc6e570c0a65b7116e1e654ca01ab7994653
git apply --check "$HANDOFF/rlinf-phyai-grpo.patch"
git apply "$HANDOFF/rlinf-phyai-grpo.patch"
git apply --check "$HANDOFF/single-step-audit.patch"
git apply "$HANDOFF/single-step-audit.patch"
git diff --check
```

依照仓库根目录的 [`NEW_MACHINE_EXPERIMENT_GUIDE.md`](../../NEW_MACHINE_EXPERIMENT_GUIDE.md) 向运行环境提供 LIBERO assets 和 EGL（`LIBERO_ASSETS_PATH` 本身不是所有版本都识别，须配置 LIBERO 实际资产路径或挂到该路径），将 RLinf checkout 和交接目录挂为只读，官方模型目录挂为只读。`/work` 必须绑定全新且仅本次拥有的远程目录。不要挂旧 rollout、Qwarm、step2 或旧 checkpoint。将已验收 tokenizer 复制到本次可写缓存，避免 OpenPI 的缓存权限处理改动共享原件。下面在**容器内**执行，所示 `HANDOFF`、`ASSET_ROOT` 应指向对应挂载。

```bash
cd /src                           # 已应用两份补丁的 RLinf
export HANDOFF=/handoff          # 该交接目录的容器内挂载
export ASSET_ROOT=/shared-assets  # 容器内资产挂载
export MODEL_PATH="$ASSET_ROOT/models/RLinf-Pi05-LIBERO-SFT"
export LIBERO_ASSETS_PATH="$ASSET_ROOT/libero/assets"
export OPENPI_DATA_HOME=/work/openpi-cache
mkdir -p "$OPENPI_DATA_HOME/big_vision"
cp "$ASSET_ROOT/openpi/big_vision/paligemma_tokenizer.model" "$OPENPI_DATA_HOME/big_vision/"
export RAY_TMPDIR=/work/tmp
mkdir -p "$RAY_TMPDIR" /work/evidence
bash "$HANDOFF/run_smoke.sh" --config-only | tee /work/evidence/resolved-config.yaml
```

核对 [`reference/q0-asset-sha256.txt`](reference/q0-asset-sha256.txt) 中的模型、norm 和 tokenizer SHA。运行目录中必须使用官方 Q0。

核对 `phyai`、`grpo`、`loss_type: actor`、`add_value_head: false`、`group_size: 8`、`num_steps: 3`、训练环境数 8、无恢复目录、`runner.max_steps: 1`、`val_check_interval: -1` 和 `actor.global_batch_size: 384`。这里 384 = 8 条 × 240 环境步上限 ÷ 5 步/动作块；终止后由 mask 排除无效位置。有一轮采样、一轮更新，无常驻评估环境。

**GPU 启动前**使用接手机器自己的容器监督器；`run_smoke.sh` 不提供资源准入或 cgroup 监控。本次 Thor 使用单卡，至少 60 秒无外部 GPU 计算进程、启动时主机 MemAvailable ≥58 GiB、50 GiB 容器内存与 swap 上限（两者相同）、`memory.current - inactive_file` 的 49 GiB 保护线、主机 8 GiB 停止线、8 GiB `/dev/shm`、30 分钟墙钟上限。本机 Ray 使用 host network，避免与别人的 Ray 服务冲突。保留 Ray 内存监控；若出现外部抢占、监控缺失、内存事件或保护触发，只停止属于本次 attempt 的容器。不要把瞬时 GPU 0% 当成无计算进程。

准入通过后使用**同一份 resolved 配置对应的脚本与参数**执行一次：

```bash
set -o pipefail -o noclobber
bash "$HANDOFF/run_smoke.sh" --run-once > /work/evidence/stdout.log 2>&1
python3 "$HANDOFF/verify_smoke.py" /work /work/evidence/stdout.log
```

脚本默认只解析配置。`--run-once` 要求没有旧 `/work/training`，并创建独占的启动标记，失败后不要在原目录重拉。若同组全成功或全失败而没有非零优势，记录为无有效更新，不能改奖励或跳过检查写成通过。有更新或计数不明时，不要从 Q0 盲重试。

## 怎么判定通过

1. 核验 PhyAI 确实加载官方 Q0，并收到 Actor 版本 0。实际 reset 记录显示 8 个成员共用一个任务、trial 和 reset ID；不得用配置回填身份。
2. 回报有组内差异、mask 有效且有非零优势。Actor 确认梯度有限且非零、Adam step 到 1、实际参数样本哈希变化。
3. step 1 存在 DCP `.metadata` 和 `.distcp` payload，没有 `full_weights.pt`；PhyAI 日志确认热加载版本 1，不能只看控制器退出码。单步脚本验证文件存在与写出顺序；独立恢复需要另做。
4. 保存自有容器状态、资源采样（含 `memory.events`）、训练日志、审计 JSON、代码和资产 SHA、checkpoint SHA。将成功、失败、资源停止与未知状态分开。不要将清理阶段警告写作算法失败，也不能将实际数值异常当作清理噪声。

## Thor 参考结果

同一 LIBERO Spatial 初态（task 8 / trial 25 / reset 425）的 8 条训练轨迹，奖励为 `[0,1,1,1,1,1,1,0]`，216 个有效动作块的优势非零，梯度范数 `6.728301`，Adam `0→1`，动作输出层偏置确实改变。PhyAI 两次热加载均为 208 项，版本分别为 0、1。保存为 DCP-only。容器采样峰值 44.14 GiB，扣除 inactive file 为 37.73 GiB，采样器观测的 `max/oom/oom_kill` 为 0，正常退出并释放 GPU。原始关键记录见 [`reference/`](reference/)。这些是训练数据和功能证据，不能作为成功率评估或性能对照。本轮没有独立恢复或长程训练；仓库也不包含大模型、checkpoint 本体或内部登录凭据。
