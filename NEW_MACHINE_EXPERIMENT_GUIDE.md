# 新机实验接续指南：Native-FP8 v2 教师轨迹预热

更新日期：2026-12-13。状态依据为本次远程只读核对的 MASTER、构造探针日志、原始预热代码和数据清单。

**当前接续目标：在新机完成 Native-FP8 v2 的入口验收，再从官方 Q0 训练独立 Qwarm。已有 BF16 基线保留，不恢复重复 BF16 训练。** 本文的发布不启动任何 GPU、模拟、PPO 或预热任务；执行时仍以最新用户授权、冻结计划与资源条件为准。

> 本文所有安装、克隆、下载和写日志命令都在**新实验服务器的 SSH 会话内**执行。个人电脑只用于连接服务器，不把模型、数据、文档或中间归档下载到个人电脑。服务器间迁移也不经个人电脑中转。

## 1. 实验要回答什么

研究对象是 π0.5 的动作专家：比较 BF16、模拟低精度 SimF8-A v2 和真正使用 FP8 GEMM 的 Native-FP8 v2。

| 问题 | 需要的证据 | 不能拿来替代的证据 |
| --- | --- | --- |
| 低精度计算是否正确接入？ | 实际后端、目标矩阵调用、前反向、有限值、概率诊断和恢复一致性 | 创建 FP8 dtype 成功，或程序退出 0 |
| 量化损失多少初始任务能力？ | 同一 Q0、同一初态的完整任务评估 | 监督 loss 或不同初态的成功率 |
| 教师预热是否有帮助？ | 固定验证集的 loss，随后另做任务评估 | 训练 loss 下降就宣布成功率恢复 |
| 低精度还能否通过 PPO 学习？ | Direct/Warm 的独立 on-policy 曲线及配对评估 | 只完成监督预热 |
| Native-FP8 是否节省真实资源？ | 同机、同输入、同软件与检查开销下的算子、MLP、去噪及完整流程成本 | 单个 GEMM 加速，或 Thor 与另一块 GPU 的耗时差 |

当前先完成 Native Qwarm 的工程与监督学习链路。SimF8、正式 Direct/Warm、完整资源基准和多种子实验均不因本文而自动启动。

## 2. 已有什么结果，尚缺什么

| 项目 | 当前状态 | 如何使用 |
| --- | --- | --- |
| 高精度 BF16 结果 | 已有历史基线；用户已要求停止重复训练 | 读取并固定现有结果，不重新训练 BF16 |
| A100 的 16 轨迹/更新、500 次 PPO | 用户提供的历史完成口径；本次没有重审其全部产物 | 正式低精度对照前，核对原配置和评估协议 |
| Thor 的 BF16 100 步 Direct | 既有验收结果，属于另一条历史协议 | 不与 500×16 曲线混为同一实验 |
| 后续 Thor 500×16 重复运行 | 项目状态记为实际到 step200 后停止，并保留 checkpoint | 不能写成完成500步；本次不从它续训 |
| 旧 A100 SimF8-A Qwarm | 已做200次监督更新，global batch32、micro batch1 | 仅作历史参考；不是最终 v2，也不是 Native Qwarm |
| 新机 Native-FP8 v2 Qwarm | MASTER 记录 Qwarm/PPO 新增更新均为0；未见完成证据 | 必须从官方 Q0 新建，不能套用旧 SimF8 权重 |

旧 SimF8 预热使用5760个训练动作块；验证只取前32个候选样本，验证随机性未固定。其验证 loss 从约0.005643降到0.004131，约下降26.8%。这只能说明旧监督目标改善，不能证明最终任务能力恢复，也不能作为新 v2 的可比验证结果。

### 新机初始化的最新事实

当前迁移目标 grus 是 x86_64 的 NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition，约96 GB独立显存。它与 ARM64、统一内存的 Thor 是不同平台。

后续日志显示：一份默认在 CUDA 上构造的探针最终完成了 `get_model`，耗时 **7756.74秒，约129.3分钟**；随后 `.cuda()` 约0.006秒。后者发生在模型已经按 CUDA 默认设备构造之后，不能当作完整 CPU→GPU 传输耗时。

这次日志只证明构造与权重载入最终返回，**没有完成 Native 前向、反向、优化器更新或 Qwarm 验收**。退出清理时还有 `THOR_EVIDENCE` 未设置、默认写 `/run/results` 被拒绝的问题。不能把“模型加载日志出现”写成完整入口通过。

## 3. 这个 GitHub 仓库包含哪些东西

仓库：[rebecca26358/pi05-libero-assets](https://github.com/rebecca26358/pi05-libero-assets)。固定 Release：[`snapshot-20261213-v1`](https://github.com/rebecca26358/pi05-libero-assets/releases/tag/snapshot-20261213-v1)。

| 资产 | 固定身份 | 内容 |
| --- | --- | --- |
| 官方 Q0 | `RLinf/RLinf-Pi05-LIBERO-SFT`，revision `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d` | 完整4文件，812个 safetensors 张量，含 norm |
| OpenPI tokenizer | PaliGemma SentencePiece tokenizer | 原始文件；SHA固定 |
| LIBERO 仿真资产 | `RLinf/LIBERO-assets`，revision `3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f` | 完整586文件，含 XML、网格、纹理 |

原始文件 SHA 见 [ASSET_MANIFEST.json](ASSET_MANIFEST.json)；分片顺序与 SHA 见 [BUNDLE_MANIFEST.json](BUNDLE_MANIFEST.json)；上传与还原验证见 [VERIFICATION.md](VERIFICATION.md)。模型名称是 **SFT**，不是 STF。

**本仓库是固定资产镜像，不是完整实验工程。** 源码、v2 插件、教师轨迹、固定训练/验证/评估清单、实验启动器和历史 checkpoint 没有随这三项资产公开发布。只下载这三项，还不能直接启动 Qwarm 或复现实验成绩。

## 4. 在新机放好文件

### 4.1 先确认是大盘

在远程服务器选择项目根目录。grus 当前使用 `/mnt/orion/qyy`；Thor 通常使用 `/mnt/user-ssd/qyy`。下面示例使用 grus 的路径，其他机器按实际挂载修改。

```bash
export PROJECT_ROOT=/mnt/orion/qyy
findmnt -T "$PROJECT_ROOT"
df -h "$PROJECT_ROOT"
```

确认目标位于预期的大盘或共享盘；目录存在不代表大盘已经挂载。挂载不正确时先停止，不把文件写进根盘上的同名空目录。不在公开文档中记录挂载服务器地址、SSH 密码或访问 token。

### 4.2 下载三项资产

需要 Git、Python 3.10+ 和 GitHub CLI。仓库及 Release 可匿名浏览；当前下载脚本使用 `gh`，若 CLI 要求认证，按其提示完成登录。

以下命令只在新目录首次执行；已有仓库先检查身份，不强行覆盖：

```bash
mkdir -p "$PROJECT_ROOT/repos"
git clone https://github.com/rebecca26358/pi05-libero-assets.git \
  "$PROJECT_ROOT/repos/pi05-libero-assets"
cd "$PROJECT_ROOT/repos/pi05-libero-assets"
gh auth status
python3 fetch_assets.py --dest "$PROJECT_ROOT/shared-assets"
python3 fetch_assets.py --dest "$PROJECT_ROOT/shared-assets" --verify-only
```

下载缓存和还原结果合计预留至少18 GiB。恢复脚本会校验分片与原始文件；已有文件不匹配时会拒绝继续，不覆盖原目录。

```bash
export ASSET_ROOT="$PROJECT_ROOT/shared-assets"
export MODEL_PATH="$ASSET_ROOT/models/RLinf-Pi05-LIBERO-SFT"
export OPENPI_DATA_HOME="$ASSET_ROOT/openpi"
export LIBERO_ASSETS_PATH="$ASSET_ROOT/libero/assets"
```

模型配置引用 `$MODEL_PATH`；norm 引用 `$MODEL_PATH/physical-intelligence/libero/norm_stats.json`。OpenPI tokenizer 的缓存规则需与安装版本核对。`LIBERO_ASSETS_PATH` 是给启动配置使用的路径变量，不代表任意 LIBERO 版本都会自动读取它：必须显式配置或只读挂载到实际 assets 位置。

### 4.3 补齐尚未公开的项目资产

以下路径均相对**远程项目根目录**。新机若已挂载同一项目存储，可直接只读引用；否则从有权限的服务器迁入全新目录，再按原清单核验。不要通过个人电脑中转，不整体复制含历史失败与大量 checkpoint 的整个项目。

| 必需项 | 已有位置或要求 | 是否在本 GitHub 仓库中 |
| --- | --- | --- |
| RLinf、PhyAI 固定源码 | `machines/grus-native-qwarm-20261209T153425Z/sources/` | 否 |
| `lowbit_ops.py`、`precision_v2.py`、`formal_contract.py` | 同一目录的 `runtime/` | 否 |
| 教师原始调用与 episode 证据 | `data/qyy/reproductions/native-lowbit-l14-20261109/teacher-r2-20261109T033900Z/` | 否 |
| 四份冻结清单 | 原型目录的 `manifests/`：warmup samples、validation、teacher episodes、evaluation | 否 |
| 启动器、最终配置和预算文件 | 必须适配新机及 SFT 模式，并完成离线验收 | 否；尚不能宣称已交付可执行训练入口 |
| BF16 基线报告与逐episode结果 | 从授权项目存储引用已验收分支 | 否；用于后续对照，不作为 Qwarm 初始化 |

固定源码参考身份是原2943项清单的 tree SHA：

`7c557dd8a29009531d4c0154451751498d733d28037b2e0b01629d9ee6c42cc4`

迁移后按同一文件与符号链接清单核验；运行产生的 `__pycache__` 不代替源码身份。原目录没有 `.git` 时，用固定源码包及完整清单，不编造 Git commit。不要用最新 main 替代历史固定源码。

## 5. 重建独立环境，不直接复制 Thor 环境

Thor 的 ARM64 镜像不能直接作为 x86_64 grus 的运行镜像。模型、tokenizer、仿真数据可以复用，但 PyTorch、CUDA 扩展、FlashInfer 和其他二进制依赖必须匹配新机架构。

当前原型曾观察到的包版本如下，**仅作复建参考，不等于已经验收的训练环境锁文件**：

| 项目 | 原型记录 |
| --- | --- |
| Python | 3.12 |
| PyTorch 宿主虚拟环境 | 2.11.0；前次导入报告为 `2.11.0+cu130` |
| Ray | 2.54.0 |
| JAX / Flax / jaxtyping | 0.5.3 / 0.10.2 / 0.2.36 |
| Transformers / timm | 5.8.1 / 1.0.22 |
| OmegaConf / Hydra | 2.3.0 / 1.3.2 |
| safetensors / sentencepiece | 0.7.0 / 0.2.1 |
| x86 NGC 候选底座 | `nvcr.io/nvidia/pytorch:25.12-py3`；原 CPU 探针的 Torch 与上面宿主虚拟环境不同 |

原型虚拟环境借用了本机其他已有环境的 site-packages，因此不是自包含的可迁移环境。不能把指向其他目录的 `.pth` 文件直接带到新机后就认为安装完成。

新机应选择独立镜像或独立虚拟环境，固定所有安装包来源、版本和 SHA，记录 CUDA、驱动、FlashInfer、OpenPI、RLinf、PhyAI、LIBERO、MuJoCo 的实际来源。候选镜像 ID 与宿主虚拟环境不能混记为同一运行身份。

首先执行只读身份检查：

```bash
uname -m
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

再完成 CPU 导入检查、资产存在性、配置解析和计划生成检查。不要为了发现缺少一个 Python 包，就反复加载完整模型。安装缓存、临时目录、容器数据根和日志也必须指向服务器的大盘。

## 6. 当前必须先修的入口问题

### 6.1 把129分钟初始化拆开定位

已保存的调用栈多次落在 Gemma 的 `_init_weights` / `torch.nn.init.normal_`；后续 CUDA 默认构造探针又多次落在 `load_state_dict`。这说明随机初始化和权重装载都要分段测量，不能把全部7756秒归因于同一阶段。

下一次有资源窗口时，在同一进程记录：导入、模型随机构造、checkpoint 读取、key 转换、逐张量装载、transforms/tokenizer 初始化、dtype 转换和设备迁移的完成时刻。并采集 CPU 使用率、RSS、swap、major page fault、内存压力、NFS 读取和 GPU 观测。

同 SHA 的服务器本机缓存仍慢，不能把 NFS 写成已确认唯一根因。历史还观察到主机内存压力，需用同次时序数据确认其影响。`.cuda()` 在 CUDA 默认构造后很快，不证明总加载已解决。

可在小型 CPU 张量上对比 FP32/BF16 正态初始化和线程配置，先判断是否值得更换构造方式；不要直接在完整模型上盲试。若采用跳过无用随机初始化、meta 构造或 assign 装载，必须离线验证所有官方权重完整覆盖，以及非官方新增参数的初始化和固定随机性。不能留下未初始化张量后只看前向 loss 有限。

官方文件含812项 safetensors 张量。RLinf 会转换 key；历史内部状态675项、PPO训练参数198项、同步视图216项、采样参数603项是不同统计口径，不可互相替代，也不能只凭数量判通过。日志中的8项额外 value-head 张量不是官方文件缺失权重，但必须显式记录其来源；监督预热不应意外训练 critic。

### 6.2 修正 teacher 根目录，防止重复拼路径

清单中的样本路径形如 `/teacher/results/teacher_calls/call-00000.pt`。去掉 `/teacher/` 后，应相对于 **teacher run 根目录**解析：

```text
TEACHER_ROOT = <PROJECT_ROOT>/data/qyy/reproductions/native-lowbit-l14-20261109/teacher-r2-20261109T033900Z
TEACHER_ROOT/success_manifest.json
TEACHER_ROOT/results/teacher_calls/call-00000.pt
```

不能把 `TEACHER_ROOT` 设为 `.../results/teacher_calls` 后，再拼 `results/teacher_calls/...`。模型初始化前逐项检查所选样本文件、lane、episode与split，不等到模型载入后才报路径错误。

### 6.3 旧候选计划不能直接执行

`plans/native-qwarm-grus-v2.json` 是历史候选说明。此次核对发现：

- `train_count=7152` 把训练和验证候选样本合并了；实际 train 为5760、validation 为1392。
- norm SHA 字段仅有8位前缀，必须改为 [资产清单](ASSET_MANIFEST.json) 中的完整64位 SHA。
- 该计划尚不能替代最终 SFT 启动器所消费的完整 schema；镜像、挂载、环境、预算、输出目录和唯一 attempt 都需完整接线。

保留旧文件和失败证据，新建计划版本、新 SHA、新 attempt。清单本身不因过滤 train 而改写：loader 只选择 `split == "train"`，并记录过滤后的计数。

### 6.4 修正写入位置和生产输入

为每个 attempt 明确设置可写的 `THOR_EVIDENCE`，不得落回 `/run/results`。所有输出必须是新目录，历史日志和旧 FATAL 只能读取，不能充当本次停止标记。

输入适配使用生产 `IMAGE_KEYS[num_images]`，当前是 `base_0_rgb`、`left_wrist_0_rgb`；所选 mask 必须有效。第三路 False-mask 占位图不进入请求。保存的 `forward_inputs` 已经预处理，不能再次图像归一化。

固定 B=2 入口诊断的生产 `pixel_values` 应为 `[2,2,3,224,224]`；SFT micro batch1 对应 `[1,2,3,224,224]`。同时核对相机顺序、保存像素、layout、dtype、连续性、token 和右侧 padding。不能截取任意字典的前两项来满足 shape。

若生产入口构造 Ray 环境 worker，冻结的 `evaluation_200.json` 还需只读挂载并通过 `THOR_EVAL_MANIFEST` 传入实际 worker；这只是入口依赖，不表示启动完整评估。

## 7. 冻结新的可执行计划与资源规则

新建唯一 run/attempt；预检与执行消费同一份 JSON，不能各自拼 Docker 命令。至少包含：

- 实际机器、架构、镜像 ID、独立环境与源码身份。
- Q0、norm、tokenizer、v2实现、适配器、全部清单与脚本的完整 SHA。
- 所有只读输入挂载、可写输出、环境变量、容器名和 attempt 路径。
- SFT-only 模式、最大更新数、实际可训练参数名单、学习率、AdamW、scheduler、grad clip、随机性与样本顺序。
- 单段与累计墙钟预算、已消耗量、实际更新数及恢复来源。
- GPU显存、Torch allocator、主机/cgroup内存各自的准入、监控和停止条件。

旧 BF16 的90/200小时或 PPO 预算不自动适用于这次 Qwarm；缺失的 SFT 时间预算与优化器字段不能自行填默认值。已有同一范围的有效授权可继续使用，不需要反复请示；改变数值合同、扩大预算或进入其他组则不能从本文推导授权。

Thor 的70W/mode3与统一内存结论不能直接套到 RTX。新机不擅自改功耗或时钟。若沿用50 GiB cgroup与49 GiB保护线，必须明确它限制的是主机侧内存，并另外冻结独立GPU显存预算。

资源准入检查实际计算 PID、启动时间、主机可用内存和共享策略，不能只看瞬时利用率0。独占窗口连续观察至少60秒；允许共享时严格限于既定白名单及占用上限，不自行扩大，不干预他人任务。

离线负例至少覆盖：缺文件、SHA变化、错误split计数、缺环境/挂载、旧ROOT、旧失败标记、已有attempt、容器同名、预算耗尽、监控缺失。失败不得自动二次创建容器；停止操作只绑定本次创建并核验归属的容器ID。

## 8. 先做新机 Native v2 的零更新验收

此阶段不执行 optimizer.step，不做 PPO、SFT 更新或完整200条评估。验证范围如下：

1. 官方 Q0 的全部源张量及转换映射可核验；额外 critic 参数单列，不忽略缺失官方权重。
2. 实际选择 Native backend、v2 实现 SHA 正确；不能静默切回 SimF8 或 BF16。
3. 两路生产输入完成一次完整三步去噪，输出 shape 正确且有限。
4. 逐个比较30个目标矩阵调用前后的差值，不以初始化累计次数冒充本次覆盖；末三层保持 BF16。
5. 对真实监督样本做一次 masked flow-matching 前向和反向；目标参数梯度为 FP32且有限，确有 Native forward、DGrad与WGrad调用。
6. 在这块 RTX 上补足真实 FP8 Tensor Core kernel / profiler 证据；Thor 旧 `nvjet` trace只作历史参考。只抓有界诊断，不给整段训练打开重型 profiler。
7. 保存实际模型、梯度、数值、路由、资源与零 optimizer 更新证据；控制器退出0不单独代表通过。

v2 数值合同保持不变：

| 项目 | 固定口径 |
| --- | --- |
| 量化范围 | 动作专家前15层，每层 gate/up 与 down 两个矩阵，共30；末3层保护 BF16 |
| 前向 | E4M3；activation按每个样本的10个动作token独立算scale；权重按矩阵算scale |
| 反向 | E5M2上游梯度，使用保存的前向量化操作数，FP32参数梯度累积 |
| gate/up 实际逻辑shape | `M=10,N=8192,K=1024`，Native物理 M padding到16 |
| down 实际逻辑shape | `M=10,N=1024,K=4096`，Native物理 M padding到16 |
| 更新与编码 | FP32 master参数/AdamW状态；无持久量化权重缓存，每次重编码 |
| 数值保护 | 有限值检查、scale、舍入和累积规则保留；不因性能结果改变层范围 |

若使用 Ray→PhyAI 生产采样入口，还要做实际 worker 内 Q0 加载、Actor→PhyAI 同步与真实后端检查。配置先用 `plugin=pi05`，路由 worker注册后再选择 `pi05_routed_lowbit`，实际 Engine身份以 worker证据为准。离线SFT本身不需要为此先跑200条模拟评估。

跨布局概率检查比较 BF16固有差异与低精度新增偏差，并做真实 PhyAI→Actor 同链重算；不要求所有布局逐位相同，也不只凭 ESS高就放行。

LIBERO assets下载成功不等于渲染通过。后续任务评估前，单独做 EGL/MuJoCo RGB与depth、至少10次 reset/render，再做单任务初始化/reset/step，失败不要直接归类为量化问题。

## 9. 教师数据与监督损失

### 9.1 数据数量及隔离

| 清单/集合 | 数量 | 用途 |
| --- | --- | --- |
| `teacher_episodes.json` | 200 episodes，train160、validation40 | 场景划分与来源审计 |
| `warmup_samples_v2.json` 全体 | 7152动作块样本 | 包含下面两种split，不是全部训练样本 |
| train样本 | 5760 | 来自120条成功训练episode，供梯度更新 |
| validation候选样本 | 1392 | 来自29条成功验证episode，不参与梯度更新 |
| `validation_v2.json` | 固定58样本 | 0/100/200验证；不是58条独立轨迹或58个随机种子 |
| `evaluation_200.json` | 200 episodes，10任务各20 | 最终任务评估，场景与教师集合互斥 |

按初始场景/episode划分，不能把同一episode的不同chunk分到训练与验证；检查教师与最终评估的实际初态SHA集合互斥。实际reset身份来自模拟器调用，不可用预期清单补填实际日志缺失的seed或SHA。历史证据缺口保留原scope，不补造。

### 9.2 训练什么：流匹配监督，不是整条轨迹相似度

保存的模型动作块为10×32，但实际执行通常只用前5步、每步7维。先核验 output transform和norm能把模型空间动作对应到保存的实际执行动作，再构造有效步/维mask；不监督未执行的后5步和填充维度。

设教师模型空间动作为 a，噪声为 ε，去噪时间为 t：

$$x_t=(1-t)a+t\epsilon,\qquad u_t=\epsilon-a$$

低精度模型预测流速度，损失只在实际有效动作位置取均值：

$$L=\operatorname{mean}_{\mathrm{valid}}\left(v_\theta(o,x_t,t)-u_t\right)^2.$$

这里没有计算整条轨迹的DTW或余弦相似度，也没有每个micro batch在线调用教师。动作空间中的流速度不是机器人实际运动速度。监督样本使用保存的教师观察与动作，不能改成监督学生自己当前采样的动作。

当前原型只开放30个目标MLP矩阵用于此项梯度探针。最终预热参数名单必须逐项冻结；不能把PPO的198项训练参数名单自动当成SFT名单，或意外更新critic。数据预处理、noise/time分布和是否有augmentation也要固定，不能为降低loss临时改动。

## 10. Native Qwarm 的实际执行与验收

零更新入口通过且计划/预算具备执行条件后，按同一官方Q0新建 Native v2 SFT run：

| 设置 | 要求 |
| --- | --- |
| 起点 | 官方Q0；不加载工程checkpoint、旧SimF8 Qwarm或BF16训练权重 |
| 更新上限 | 最多200次监督optimizer更新；每次实际step均记账 |
| 有效批量 | global batch32、micro batch1，即32个动作块梯度累积后更新一次 |
| 验证节点 | 0、100、200；固定58样本、固定顺序、固定随机性 |
| 验证随机性 | 当前固定验证实现使用 `20261112 + 样本序号`；noise/time也需可复现，验证前后恢复训练RNG |
| 选择Qwarm | 仅按固定验证loss及预先固定的选择规则；保留0/100/200候选记录 |
| 检查点 | DCP-only、streaming audit；常规保存100/200节点，0保留完整初始化身份 |
| 正式PPO | 本阶段不运行 |

200次更新、每次32个micro batch，上限为6400次样本呈现；不是6400条完整轨迹，也不是200次PPO。当前没有已验收的新机正式Qwarm训练命令，不能把历史 `warmup_probe_grus.py` 当成完整trainer：它是诊断原型，包含重复验证和profiler，输出/路径也需按新attempt治理。

每次更新记录监督step、样本身份、有效mask、loss、梯度范数、实际参数变化、optimizer/scheduler、RNG、后端调用增量和资源。train与validation都使用完整名单口径，不能再只取前32个验证样本。

checkpoint需包含模型、FP32 optimizer两矩与step、scheduler、RNG、数据顺序/游标、配置、v2身份和payload SHA。独立新进程恢复并核验；可在100恢复后继续第101次更新，计入200上限，最终200恢复后不自动做201。

**用户要求暂停或可预期中断时，在安全更新边界额外保存最近已完成step，即使未到100的倍数。** 先完成保存与必要校验再释放本任务资源。若已触发硬资源故障，以安全停止为先，明确最后有效checkpoint与已完成但未保存的更新；审计JSON不能反推出丢失的权重和optimizer。

保存阶段不额外导出 `full_weights.pt`，不重复收集完整CPU state dict进行审计。记录anon/file cache、cgroup events和Torch显存，避免把NFS文件缓存峰值误当成纯GPU显存。缺监控记unknown，不能填0。

预热结束后保留SFT optimizer供预热复现/恢复，但后续Warm PPO必须重新创建optimizer，不继承SFT Adam状态。监督loss下降只说明预热目标改善；任务能力是否恢复，需要另行授权的固定任务评估。

## 11. 停止条件与阶段交付

发生NaN/Inf、错误路由、权重/同步身份错误、数据泄漏、mask错误、checkpoint不一致、监控缺失、内存事件或资源越线时停止本attempt，只操作已核验归属的自身进程/容器。

保留失败目录、原始日志、容器身份、最后有效checkpoint、实际更新和耗时。根因不明时不盲目重复启动；允许修复的入口问题也须先保存diff、完成针对性离线测试、冻结新SHA和新attempt。物理执行过但后来废弃的更新与时间仍进累计账本，不用恢复/分支操作清零。

每阶段至少交付：

- 新机身份、源码/镜像/模型/数据/v2/配置SHA及实际消费的launch plan。
- 入口、Native前反向、调用差值、有限值、同步与资源证据。
- 预热0/100/200验证曲线、逐样本值、选择理由、实际更新与累计预算。
- DCP文件/metadata/payload清单、streaming audit与新进程恢复报告。
- `NATIVE_FP8_V2_QWARM_REVIEW.md`，明确完成、失败、停止和未核验项。
- 只保存在服务器的 `MASTER_STATUS.json` 与证据索引更新；不能把计划额度当成已完成更新。

阶段完成后先保存报告并等待下一阶段决策。不能从这里自动启动SimF8、PPO、Qwarm以外的任务或完整评估。

## 12. Qwarm之后如何继续研究

1. 先冻结选中的Qwarm，再按固定评估协议检查任务表现；不根据评估成绩回头挑监督checkpoint。
2. 若继续资源基准，另冻结33个核心case：18 GEMM、9完整MLP、3三步链、3同步。BF16保持生产批量，低精度保持v2逐样本10-token分块，保存编码/padding/布局/检查的真实开销。此项不是本指南自动启动的任务。
3. 正式Direct/Warm前先选定并核对BF16参考协议。A100的500×16、Thor的100步协议和未完成的重复500步曲线不能混比；更新数、逻辑轨迹数、PPO、GAE、mask、学习率、critic、seed与评估集合需要重新对齐冻结。
4. 16条PPO轨迹可以分轮采集，不必16条完全并行；但这是逻辑PPO批量，与SFT的32个动作块、v2的10-token分块是三种不同数量。
5. SimF8与Native各自训练自己的Qwarm、各自生成on-policy rollout，不跨精度复用预热checkpoint。已有有效BF16结果不因低精度实验重新训练。
6. 分别报告 Warm起点改善、相同交互预算下的PPO增量、最终质量差和含教师/Qwarm的总成本；不能把Warm最终更高等同于学习效率更高。

任务评估同时报告success_once、success_at_end、曾成功但最终失败、逐任务与同初态配对变化。固定200条、每任务20条，不漏条、不重复。seed42只能作为一轮探索结果，同任务内episode不是多个独立训练种子。正式结论还需后续多种子关键对照。

## 13. 接手者的第一轮工作清单

按顺序做，不跳过前项：

- [ ] 在远程大盘建立项目目录，下载并校验本仓库三项资产；不写个人电脑。
- [ ] 从授权项目存储补齐固定源码、v2、教师调用和四份manifest；确认训练5760、验证候选1392、固定验证58。
- [ ] 建立独立可重建环境，固定实际镜像/包身份；不借用其他环境的`.pth`。
- [ ] 修正teacher根目录、完整norm SHA、输出位置与SFT启动schema，离线检查全部路径与预算。
- [ ] 定位并处理129分钟模型初始化；证明官方张量完整加载且新增参数可追踪。
- [ ] 在资源准入满足时完成Native v2零更新前反向、三步去噪和实际kernel证据；保存原始日志。
- [ ] 冻结最终SFT参数名单、优化器、随机性与预算，再按已有有效授权执行独立Native Qwarm。
- [ ] 在0/100/200验证、DCP保存和独立恢复；发布本阶段报告后暂停，不自动进入PPO。

## 附录A：v2与数据清单的参考SHA

以下文件还需从授权项目存储取得；列出SHA不代表它们已经上传到本资产仓库。

| 文件 | SHA-256 |
| --- | --- |
| `lowbit_ops.py` | `9fbb1dff6646bcdd8d8baca429f84709125ad7663e75a5b931b993af1eb6ba4f` |
| `precision_v2.py` | `86be99ef1da394d1482533c3aa89378c95873b783e5ebad109eedd2155c8c5ff` |
| `formal_contract.py` | `b1ffd3f0e3ff00e1699e8438996691939ee601d4061948279b790974134dddd7` |
| `warmup_samples_v2.json` | `01757ea1515ae121d500fdb98b2e5617ea702b081f7a5df6610a0d03058f99f4` |
| `validation_v2.json` | `e721f5f34059ed2fef6b15404c9c444bf58cf9417c9432cca57e1c5fc30d7eda` |
| `teacher_episodes.json` | `8eb8a3e66bf32cb7273ac0ba2d02116252d006a0a925984af8e81510aaa9e622` |
| `evaluation_200.json` | `d21ba1889e38c32846957c67c0e90bb6148cc4206c12f63fa6f4316562a31d84` |

原型核对入口：远程项目中的 `MASTER_STATUS.json`，以及 `machines/grus-native-qwarm-20261209T153425Z/` 下的 `runtime/`、`manifests/`、`plans/`、`evidence/`、`logs/model-init-stack.log`、`logs/model-init-cuda-default.log` 和对应stack日志。这些是定位线索，不是已验收的最终训练入口。

## 附录B：方法背景

- [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)：动作生成的流匹配方法背景。
- [π0.5: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)：当前模型背景。
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)：向量场回归的基础方法。
- [π_RL: Online RL Fine-tuning for Flow-based Vision-Language-Action Models](https://arxiv.org/abs/2510.25889)：后续PPO框架背景。

用教师成功轨迹补偿低精度模型、分别生成v2 Qwarm并做Direct/Warm对照，是本项目的实验设计；上述论文不构成对本项目FP8预热效果的既有证明。
