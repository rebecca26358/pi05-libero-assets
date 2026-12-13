# π0.5 / LIBERO 固定资产快照

供不同机器引用同一份官方 Q0 权重、OpenPI tokenizer 和 LIBERO 仿真资产。大型文件保存在本仓库的 GitHub Release，下载脚本会逐文件检查大小与 SHA-256。

| 资产 | 固定来源 | 内容 |
| --- | --- | --- |
| 官方模型 | `RLinf/RLinf-Pi05-LIBERO-SFT`，revision `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d` | 完整 4 文件快照：812 张量的 `model.safetensors`、norm、上游 README、`.gitattributes` |
| OpenPI tokenizer | `gs://big_vision/paligemma_tokenizer.model` | 原始 SentencePiece 文件，4,264,023 字节 |
| LIBERO 仿真资产 | `RLinf/LIBERO-assets`，revision `3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f` | 完整 586 文件快照，含 XML、网格和纹理 |

模型名称末尾为 **SFT**。这里保存的是官方初始化 Q0，不是本项目的 PPO checkpoint 或 Qwarm，也不包含 teacher 轨迹。

## 在新机继续实验

请先阅读 [新机实验接续指南](NEW_MACHINE_EXPERIMENT_GUIDE.md)：包含研究目的、已有结果、缺失工程资产、初始化阻塞、Native v2入口验收、教师预热与checkpoint要求。资产下载完成不代表训练入口已经验收。

## 在其他机器下载

需要 Python 3.10+ 和 GitHub CLI (`gh`)。本仓库公开，可匿名访问仓库与 Release。下面的下载示例使用 GitHub CLI，按其提示登录后执行：

```bash
gh auth login
gh repo clone rebecca26358/pi05-libero-assets
cd pi05-libero-assets
python3 fetch_assets.py --dest /mnt/user-ssd/qyy/shared-assets
```

`--dest` 可换成目标机器的大盘目录。为下载缓存和解压结果预留至少 18 GiB。中断后运行同一命令会复用已完成并通过 SHA 校验的分片；已有目标文件若不匹配，脚本会报错，保留原目录。

只需要一项时：

```bash
python3 fetch_assets.py --dest /mnt/user-ssd/qyy/shared-assets --only model
python3 fetch_assets.py --dest /mnt/user-ssd/qyy/shared-assets --only tokenizer libero
```

安装后的固定布局：

```text
shared-assets/
  models/RLinf-Pi05-LIBERO-SFT/
    model.safetensors
    physical-intelligence/libero/norm_stats.json
    README.md
    .gitattributes
  openpi/big_vision/paligemma_tokenizer.model
  libero/assets/...
```

## 在实验配置中引用

```bash
export ASSET_ROOT=/mnt/user-ssd/qyy/shared-assets
export MODEL_PATH="$ASSET_ROOT/models/RLinf-Pi05-LIBERO-SFT"
export OPENPI_DATA_HOME="$ASSET_ROOT/openpi"
export LIBERO_ASSETS_PATH="$ASSET_ROOT/libero/assets"
```

模型配置的 `model_path` 指向 `$MODEL_PATH`；norm 路径为 `$MODEL_PATH/physical-intelligence/libero/norm_stats.json`。OpenPI 的匿名 GCS tokenizer 下载通常对应 `OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`，使用前需按安装的 OpenPI 版本确认缓存规则。

`LIBERO_ASSETS_PATH` 供你的启动配置使用，并非所有 LIBERO 版本都会自动读取它。把 LIBERO 的 `assets` 配置显式指向该目录，或将该目录只读挂载到容器的 LIBERO assets 位置。这里仅提供数据资产，不安装 MuJoCo、LIBERO 或 GPU 环境。

再次校验：

```bash
python3 fetch_assets.py --dest /mnt/user-ssd/qyy/shared-assets --verify-only
```

## 文件身份

- 模型 SHA-256：`4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7`
- norm SHA-256：`dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1`
- tokenizer SHA-256：`8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`

`ASSET_MANIFEST.json` 列出所有原始文件的大小与 SHA。`BUNDLE_MANIFEST.json` 固定 Release 分片顺序及分片 SHA，`SHA256SUMS` 可用于独立校验下载文件。模型 tar 按 1 GiB 分片，单个 Release 文件小于 2 GiB；脚本流式解包，无须生成额外的完整 tar 文件。

## 上游来源与使用条款

- [RLinf 模型](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT/tree/45ccfcc4e28634f1576ebf78cab0fbe2fd82432d)：模型卡标注 Apache-2.0，原模型卡保存在 `upstream/` 和模型快照中。
- [OpenPI](https://github.com/Physical-Intelligence/openpi) 与 [tokenizer 原始下载地址](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)。
- [RLinf/LIBERO-assets](https://huggingface.co/datasets/RLinf/LIBERO-assets/tree/3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f)：此 revision 没有提供统一的 dataset card license 字段；资源仍适用其各自上游条款。本仓库不为第三方资产重新授权。

快照不包含本机绝对路径、SSH 凭据、GitHub token 或 Hugging Face 下载缓存。
