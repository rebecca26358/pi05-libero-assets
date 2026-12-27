#!/usr/bin/env bash
# Run inside a pre-admitted, monitored NVIDIA environment; see README.md.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the official Q0 directory}"
: "${OPENPI_DATA_HOME:?Set a private writable OpenPI cache with the tokenizer}"
[[ -s "$MODEL_PATH/model.safetensors" ]]
[[ -s "$MODEL_PATH/physical-intelligence/libero/norm_stats.json" ]]
[[ -s "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model" && -w "$OPENPI_DATA_HOME/big_vision" ]]
export EMBODIED_PATH="$PWD/examples/embodiment"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export RAY_USAGE_STATS_ENABLED=0 RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=6442450944
mode=${1:---config-only}
args=(--config-path="$EMBODIED_PATH/config" --config-name=libero_spatial_grpo_openpi_pi05_phyai
  hydra.run.dir=/work hydra.output_subdir=null runner.logger.log_path=/work/training
  runner.max_steps=1 runner.val_check_interval=-1 runner.save_interval=1
  env.train.total_num_envs=8 env.train.rollout_epoch=1 env.train.video_cfg.save_video=false
  actor.global_batch_size=384 actor.micro_batch_size=4 "actor.model.model_path=$MODEL_PATH"
  actor.model.openpi.torch_compile=false rollout.phyai.use_cuda_graph=false
  +actor.fsdp_config.save_full_model_weights=false +algorithm.max_recompute_logprob_gap=3.0)
case "$mode" in
  --config-only) exec python -u "$EMBODIED_PATH/train_embodied_agent.py" "${args[@]}" --cfg job --resolve ;;
  --run-once)
    [[ $# == 1 && -d /work && -w /work && ! -e /work/training ]]
    mkdir -p /work/evidence
    mkdir /work/evidence/launch-once
    exec python -u "$EMBODIED_PATH/train_embodied_agent.py" "${args[@]}"
    ;;
  *) echo 'Expected --config-only or --run-once' >&2; exit 2 ;;
esac
