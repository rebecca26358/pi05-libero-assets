# Copyright 2026 The RLinf Authors.
"""Private Q500-to-Q600 PPO entry point. Importing this module starts no services.

Ray 2.61.0 API was checked in the official PyPI cp312 Linux x86_64 wheel.
Cluster.add_node constructs a Node and GCS accessor, not a Ray driver.
Its address-file writes/resets use RAY_TMPDIR/ray, so both must be private.
Only GuardRunner owns sampling, synchronization, evaluation and updates.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPENDENCY_ROOT = Path("/home/qyy569872/rlinf-phyai-repro-20261212/tooling/ppo500-20261214-a1")
SOURCE_RUN = DEPENDENCY_ROOT / "results-formal-03/q0_high_precision_500"
RESUME_DIR = SOURCE_RUN / "checkpoints/global_step_500"
FIXED = DEPENDENCY_ROOT / "src/RLinf-fixed"
EMBODIED = FIXED / "examples/embodiment"
CONFIG_NAME = "libero_spatial_ppo_openpi_pi05_phyai"
CHECKPOINT_STEPS = (550, 600)
GiB = 1024**3
RAY_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/ff/f6/"
    "58e467b39295d41cbac6742c505b36e804bd69c20f072ea8150ab1b4fe68/"
    "ray-2.61.0-cp312-cp312-manylinux2014_x86_64.whl"
)
# Fail closed if the installed implementation differs from the reviewed API.
RAY_SOURCE_HASHES = {
    "cluster_utils.py": "6e0d984d5617c734f84286e012012101e12c7c1fe06d0c997472f3aa1432e2dc",
    "_common/utils.py": "6d9e545840c3e8441032ad86d1d8e3078112adec80e9fc43cf8d68853bc0327a",
    "_private/services.py": "b1495d316a96409f27d0fcde92e680189baa3e9bf386e2b69091ae7df9c0c66c",
    "_private/parameter.py": "a72d147b3b0b010df56eafed4f3a21c1095828f573eddc4591a8235343deb8e0",
    "_private/node.py": "f3678cc2bb25ffd6c8dd2631fbf81c85284401169fa7cec65b8fa1e42397ff72",
}


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_text(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def _compose_config():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    _require(os.environ.get("EMBODIED_PATH") == str(EMBODIED), "Expected fixed EMBODIED_PATH")
    with initialize_config_dir(version_base="1.1", config_dir=str(EMBODIED / "config")):
        base = compose(config_name=CONFIG_NAME)
    with open_dict(base):
        base.merge_with(OmegaConf.load(ROOT / "ppo600_overrides.yaml"))
    return base


def _check_config(cfg):
    from omegaconf import OmegaConf

    expected = {
        "runner.max_steps": 600, "runner.max_epochs": 600,
        "runner.resume_dir": str(RESUME_DIR), "runner.ckpt_path": None,
        "runner.only_eval": False, "runner.weight_sync_interval": 1,
        "runner.val_check_interval": 50, "runner.save_interval": -1,
        "runner.use_training_pipeline": False, "runner.overlap_env_bootstrap": False,
        "algorithm.update_epoch": 1, "algorithm.recompute_logprobs": True,
        "algorithm.loss_type": "actor_critic", "actor.training_backend": "fsdp",
        "actor.global_batch_size": 1536, "actor.micro_batch_size": 4,
        "actor.fsdp_config.sharding_strategy": "no_shard",
        "actor.optim.critic_warmup_steps": 0, "actor.optim.total_training_steps": 600,
        "actor.optim.lr": 5.0e-6, "actor.optim.value_lr": 1.0e-4,
        "actor.fsdp_config.grad_scaler.enabled": False,
        "actor.fsdp_config.amp_autocast.enabled": False,
        "actor.enable_offload": False, "rollout.enable_offload": False,
        "rollout.rollout_backend": "phyai", "rollout.pipeline_stage_num": 1,
        "rollout.phyai.use_cuda_graph": False, "rollout.phyai.runtime.use_cuda_graph": False,
        "env.train.total_num_envs": 32, "env.eval.total_num_envs": 20,
        "env.train.auto_reset": False, "env.train.ignore_terminations": False,
        "env.train.rollout_epoch": 1, "env.eval.rollout_epoch": 1,
        "env.train.max_episode_steps": 240, "env.eval.max_episode_steps": 240,
        "env.train.max_steps_per_rollout_epoch": 240,
        "env.eval.max_steps_per_rollout_epoch": 2400,
        "actor.model.model_path": str(DEPENDENCY_ROOT / "verified-assets/models/RLinf-Pi05-LIBERO-SFT"),
        "cluster.num_nodes": 1, "cluster.component_placement.actor": "all",
        "cluster.component_placement.rollout": "all", "cluster.component_placement.env": "all",
        "reward.use_reward_model": False, "critic.use_critic_model": False,
    }
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        _require(type(actual) is type(value) and actual == value,
                 f"Expected {key}={value!r}, got {actual!r}")
    retention = cfg.runner.get("max_ckpt_to_keep")
    _require(retention is None or type(retention) is int and retention >= 2,
             "Expected retention of both continuation checkpoints")


def _check_config_identity(cfg):
    from omegaconf import OmegaConf

    original = OmegaConf.to_container(OmegaConf.load(SOURCE_RUN / "effective_config.yaml"), resolve=True)
    current = OmegaConf.to_container(cfg, resolve=True)
    allowed = {
        "runner.logger.log_path", "runner.logger.experiment_name", "runner.max_epochs",
        "runner.max_steps", "runner.val_check_interval", "runner.resume_dir",
        "runner.max_ckpt_to_keep", "runner.per_worker_log_path",
        "actor.optim.total_training_steps", "env.eval.guard_evaluation_dir",
        "env.train.video_cfg.video_base_dir", "env.eval.video_cfg.video_base_dir",
    }

    def flatten(value, prefix=""):
        result = {}
        if isinstance(value, dict):
            for key, item in value.items():
                result.update(flatten(item, f"{prefix}.{key}" if prefix else key))
        else:
            result[prefix] = value
        return result

    before, after = flatten(original), flatten(current)
    differences = {key: {"source": before.get(key), "continuation": after.get(key)}
                   for key in before.keys() | after.keys()
                   if key not in before or key not in after or before[key] != after[key]}
    _require(set(differences) <= allowed,
             "Unexpected continuation configuration changes: " + repr(differences))
    return differences


def _check_resume_source():
    report_path = DEPENDENCY_ROOT / "manifests/formal03_artifact_acceptance_after_fsdp_name_fix.json"
    report = json.loads(report_path.read_text())
    _require(report["status"] == "artifact_contract_passed" and report["completed_updates"] == 500
             and Path(report["run_directory"]).resolve() == SOURCE_RUN.resolve(),
             "Expected the accepted formal03 500-step source")
    fingerprint_path = ROOT / "manifests/resume_source.json"
    fingerprint = json.loads(fingerprint_path.read_text())
    _require(Path(fingerprint["source_run"]).resolve() == SOURCE_RUN.resolve(),
             "Resume fingerprint refers to another run")
    for path in (RESUME_DIR / "actor/dcp_checkpoint/.metadata",
                 RESUME_DIR / "actor/model_state_dict/full_weights.pt"):
        _require(path.is_file() and path.stat().st_size > 0, "Incomplete 500-step resume source")
    from verify_run import snapshot

    _require(fingerprint.get("status") == "source_contract_passed"
             and type(fingerprint.get("completed")) is int and fingerprint["completed"] == 500,
             "Expected a completed CPU source scan at 500")
    _require(fingerprint.get("source_report", {}).get("sha256")
             == hashlib.sha256(report_path.read_bytes()).hexdigest(),
             "Source acceptance report changed since the CPU scan")
    current = {name: list(values) for name, values in snapshot(SOURCE_RUN).items()}
    _require(current == fingerprint.get("source_snapshot"),
             "Source artifacts changed since the CPU scan")
    return {"source_run": str(SOURCE_RUN), "resume_dir": str(RESUME_DIR),
            "acceptance_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "resume_fingerprint_sha256": hashlib.sha256(fingerprint_path.read_bytes()).hexdigest()}


def _require_idle_gpus(sample):
    devices = sample["gpu"]["devices"]
    _require(len(devices) == 4 and {row["index"] for row in devices} == set(range(4)),
             "Expected physical GPU evidence 0..3")
    occupied = {row["index"]: row["compute_pids"] for row in devices if row["compute_pids"]}
    _require(not occupied, f"Refusing startup with existing GPU compute processes: {occupied}")


def _ranks(rows, component):
    _require(len(rows) == 4 and all(type(row["rank"]) is int for row in rows)
             and {row["rank"] for row in rows} == set(range(4)),
             f"Expected four unique {component} ranks 0..3")
    return sorted(rows, key=lambda row: row["rank"])


def _model_budget(model):
    tensors = model["tensors"]
    _require(bool(tensors), "Expected actual registered model tensors")
    names = set()
    canonical = []
    memory = trainable = 0
    for row in tensors:
        kind, name = row["kind"], row["name"]
        _require(kind in ("parameter", "buffer") and (kind, name) not in names,
                 "Expected unique actual parameters/buffers")
        names.add((kind, name))
        dtype = row["dtype"]
        sizes = {"torch.bfloat16": 2, "torch.float32": 4}
        if kind == "buffer":
            sizes.update({"torch.bool": 1, "torch.uint8": 1, "torch.int8": 1,
                          "torch.int16": 2, "torch.int32": 4, "torch.int64": 8})
        _require(dtype in sizes,
                 f"Expected BF16/FP32 parameters or integer/bool buffers, no FP8: {name}={dtype}")
        _require(re.fullmatch(r"cuda:\d+", row["device"]) is not None,
                 f"Expected actual CUDA tensor: {name}={row['device']}")
        shape = row["shape"]
        _require(all(type(dim) is int and dim >= 0 for dim in shape), "Invalid tensor shape")
        numel = math.prod(shape)
        size = sizes[dtype]
        _require(type(row["numel"]) is int and row["numel"] == numel
                 and type(row["nbytes"]) is int and row["nbytes"] == numel * size
                 and type(row["element_size"]) is int and row["element_size"] == size
                 and type(row["requires_grad"]) is bool, "Inconsistent actual tensor metadata")
        memory += row["nbytes"]
        if kind == "parameter" and row["requires_grad"]:
            trainable += numel
        canonical.append({key: value for key, value in row.items() if key != "device"})
    _require(not any("fp8" in cls.lower() or "float8" in cls.lower()
                     for cls in model["modules"].values()), "FP8 model module is forbidden")
    _require(memory > 0, "Expected nonempty actual model storage")
    return memory, trainable, sorted(canonical, key=lambda row: (row["kind"], row["name"]))


def _checkpoint_budget(evidence):
    """Check a bounded serialization allowance, not a strict memory peak bound.

    Charge 64 KiB per ZIP/DCP entry, module metadata record and file, plus
    measured key/tensor metadata and reserved scheduler/four-rank RNG caps.
    This relies on the reviewed native serializer and <=64 KiB fs allocation;
    unknown state or a layout outside these limits is not admitted.
    """
    MiB = 1024**2
    unit = 64 * 1024
    probe = evidence["serialization_probe"]
    _require(set(probe) == {"zip_empty_tensor_bytes", "dcp_entry_pickle_max_bytes", "zip64_growth_bytes"}
             and all(type(value) is int and value > 0 for value in probe.values())
             and probe["zip64_growth_bytes"] >= 1024 and sum(probe.values()) <= unit // 2,
             "Checkpoint native ZIP/DCP metadata probe exceeds per-entry allowance")
    _require(type(evidence["version"]) is int and evidence["version"] == 1
             and evidence["ema"] is False and evidence["amsgrad"] is False
             and evidence["optimizer_type"] == "torch.optim.adamw.AdamW",
             "Expected supported AdamW checkpoint evidence without EMA/AMSGrad")
    for key in ("scheduler_pickle_bytes", "rng_pickle_bytes", "optimizer_metadata_pickle_bytes"):
        _require(type(evidence[key]) is int and 0 < evidence[key] <= MiB,
                 f"Checkpoint {key} exceeds 1 MiB metadata allowance")

    def tensor_bytes(row):
        sizes = {"torch.bool": 1, "torch.uint8": 1, "torch.int8": 1,
                 "torch.int16": 2, "torch.int32": 4, "torch.int64": 8,
                 "torch.bfloat16": 2, "torch.float32": 4, "torch.float64": 8}
        shape = row["shape"]
        _require(type(shape) is list and len(shape) <= 32
                 and all(type(dim) is int and dim >= 0 for dim in shape)
                 and row["dtype"] in sizes, "Unsupported checkpoint shape/dtype")
        size = sizes[row["dtype"]]
        payload = math.prod(shape) * size
        _require(type(row["numel"]) is int and row["numel"] == math.prod(shape)
                 and type(row["element_size"]) is int and row["element_size"] == size
                 and type(row["nbytes"]) is int and row["nbytes"] == payload
                 and type(row["storage_bytes"]) is int and row["storage_bytes"] >= payload
                 and type(row["contiguous"]) is bool
                 and len(row["stride"]) == len(shape)
                 and all(type(stride) is int and stride >= 0 for stride in row["stride"]),
                 "Inconsistent checkpoint tensor metadata")
        _require(len(json.dumps(row).encode("utf-8")) <= unit // 2,
                 "Checkpoint per-tensor metadata exceeds entry allowance")
        return payload

    aliases = evidence["aliases"]
    _require(bool(aliases) and len(aliases) <= 8192, "Checkpoint alias count exceeds limit")
    by_name = {}
    model_bytes = 0
    trainable = {}
    keys = []
    for row in aliases:
        name = row["name"]
        _require(type(name) is str and name not in by_name
                 and row["kind"] in ("parameter", "buffer")
                 and type(row["requires_grad"]) is bool, "Invalid checkpoint alias keys")
        model_bytes += tensor_bytes(row)
        if row["kind"] == "parameter":
            _require(row["dtype"] in ("torch.bfloat16", "torch.float32"),
                     "Unsupported checkpoint parameter dtype")
        else:
            _require(row["dtype"] != "torch.float64", "Unsupported checkpoint buffer dtype")
        canonical = row["alias_of"]
        _require(canonical == name or canonical in by_name, "Unknown checkpoint alias target")
        if canonical != name:
            _require({key: value for key, value in row.items() if key != "name"}
                     == {key: value for key, value in by_name[canonical].items() if key != "name"},
                     "Checkpoint alias metadata mismatch")
        by_name[name] = row
        if row["kind"] == "parameter" and row["requires_grad"]:
            trainable[canonical] = trainable.get(canonical, 0) + 1
        keys.extend((f"fsdp_checkpoint.model.{name}", f"full_weights.{name}"))
    _require(bool(trainable), "Expected checkpoint trainable parameters")
    optimizer_bytes = 0
    states = evidence["optimizer_states"]
    _require(len(states) == len(trainable)
             and {row["name"] for row in states} == set(trainable),
             "Checkpoint optimizer state does not match unique trainable parameters")
    optimizer_entries = 0
    for row in states:
        name = row["name"]
        count = row["alias_count"]
        _require(type(count) is int and count == trainable[name]
                 and set(row["tensors"]) == {"step", "exp_avg", "exp_avg_sq"},
                 "Expected initialized AdamW state metadata for each trainable alias")
        for key, tensor in row["tensors"].items():
            payload = tensor_bytes(tensor)
            if key == "step":
                _require(tensor["shape"] == [] and tensor["dtype"] in ("torch.float32", "torch.float64"),
                         "Invalid checkpoint AdamW step metadata")
            else:
                _require(tensor["shape"] == by_name[name]["shape"]
                         and tensor["dtype"] == by_name[name]["dtype"],
                         "Checkpoint AdamW moment shape/dtype mismatch")
            optimizer_bytes += count * max(payload, tensor["storage_bytes"])
            for alias in aliases:
                if alias["alias_of"] == name and alias["kind"] == "parameter":
                    keys.append(f"fsdp_checkpoint.optimizers.state.{alias['name']}.{key}")
            optimizer_entries += count
    parameters = [name for group in evidence["optimizer_groups"] for name in group["params"]]
    _require(len(parameters) == len(trainable) and set(parameters) == set(trainable)
             and all(group["metadata"].get("amsgrad") is False
                     for group in evidence["optimizer_groups"]),
             "Checkpoint optimizer parameter groups mismatch")
    keys.extend(f"fsdp_checkpoint.optimizers.param_groups.params.{name}" for name in parameters)
    metadata_keys = evidence["scheduler_keys"] + evidence["optimizer_metadata_keys"]
    _require(len(metadata_keys) <= 8192 and all(type(key) is str for key in metadata_keys),
             "Checkpoint metadata entry count exceeds limit")
    keys.extend(metadata_keys)
    modules = evidence["modules"]
    _require(bool(modules) and len(modules) <= 8192
             and len({row["name"] for row in modules}) == len(modules),
             "Checkpoint module count exceeds limit")
    _require(all(type(row["version"]) is int and 0 <= row["version"] < 2**63
                 for row in modules), "Unsupported checkpoint module version metadata")
    keys.extend(f"{prefix}.{row['name']}" for row in modules for prefix in ("dcp_module", "full_module"))
    key_bytes = sum(len(key.encode("utf-8")) for key in keys)
    _require(key_bytes <= MiB, "Checkpoint aggregate key UTF8 exceeds 1 MiB")
    tensor_entries = 2 * len(aliases) + optimizer_entries
    _require(tensor_entries <= 8192, "Checkpoint serialized tensor entries exceed 8192")
    tensor_metadata_bytes = len(json.dumps([aliases, states, modules], sort_keys=True).encode("utf-8"))
    _require(tensor_metadata_bytes <= MiB, "Checkpoint tensor/module metadata exceeds 1 MiB")
    # 16 files covers four DCP rank files, metadata, full weights and directories.
    units = tensor_entries + len(metadata_keys) + len(parameters) + 2 * len(modules) + 16
    overhead = (unit * units + 2 * key_bytes + 2 * tensor_metadata_bytes
                + evidence["optimizer_metadata_pickle_bytes"] + 5 * MiB)
    _require(overhead <= GiB, "Checkpoint serialization overhead exceeds 1 GiB margin")
    return {
        "model_alias_payload_bytes_M_D": model_bytes,
        "full_weights_clone_payload_bytes_M_F": model_bytes,
        "optimizer_bytes_O_max": optimizer_bytes,
        "optimizer_bytes_basis": evidence["optimizer_bytes_basis"],
        "serialized_tensor_entries": tensor_entries, "aggregate_key_utf8_bytes": key_bytes,
        "tensor_module_metadata_bytes": tensor_metadata_bytes, "serialization_units": units,
        "serialization_allowance_required_bytes": overhead,
        "serialization_allowance_formula": "64KiB*(tensor_entries+metadata_entries+parameter_keys+2*modules+16) + 2*key_UTF8 + 2*tensor_module_JSON + optimizer_group_pickle + 1MiB scheduler + 4*1MiB RNG",
        "serialization_margin_bytes": GiB, "serialization_probe": probe,
        "checkpoint_bytes_C": 2 * model_bytes + optimizer_bytes + GiB,
        "formula": "C_safe = M_D + M_F + O_max + 1 GiB (no four-rank payload multiplier)",
        "assumptions": "Reviewed native DCP MetadataIndex deduplication and rank0 full export; successful compact clones/CPU copies; admitted model/AdamW/scheduler metadata layout remains within caps through Q600; measured ZIP/DCP envelope plus filesystem allocation fits 64KiB per entry. Bounded file allowance, not a strict memory peak proof.",
    }


def _validate_runtime(actors, environments, rollouts):
    actors = _ranks(actors, "actor")
    environments = _ranks(environments, "environment")
    rollouts = _ranks(rollouts, "rollout")
    budgets = []
    for row in actors:
        _require(type(row["world_size"]) is int and row["world_size"] == 4
                 and type(row["cuda_allreduce_sum"]) in (int, float)
                 and row["cuda_allreduce_sum"] == 4
                 and re.fullmatch(r"cuda:\d+", row["allreduce_device"]) is not None,
                 "Expected actual four-rank CUDA SUM=4")
        _require("cuda:nccl" in row["backend_config"].lower().replace(" ", "").split(","),
                 "Expected cuda:nccl in actual backend configuration")
        budgets.append(_model_budget(row["model"]))
    _require(all(budget == budgets[0] for budget in budgets),
             "Actual actor tensor layout/dtype/trainability differs between ranks")
    memory, trainable, _ = budgets[0]
    _require(trainable > 0, "Expected actual trainable actor parameters")
    checkpoint_budgets = []
    checkpoint_layouts = []
    for row, model_budget in zip(actors, budgets):
        evidence = row.get("checkpoint_evidence")
        _require(type(evidence) is dict, "Expected actual read-only checkpoint evidence")
        checkpoint_budgets.append(_checkpoint_budget(evidence))
        registered = sorted(
            [{key: alias[key] for key in ("kind", "name", "dtype", "shape", "numel",
                                          "requires_grad", "element_size", "nbytes")}
             for alias in evidence["aliases"] if alias["name"] == alias["alias_of"]],
            key=lambda item: (item["kind"], item["name"]),
        )
        _require(registered == model_budget[2],
                 "Checkpoint aliases disagree with actual unique model tensors")
        _require(all(any(module["name"] == name and module["type"] == cls
                         for module in evidence["modules"])
                     for name, cls in row["model"]["modules"].items()),
                 "Checkpoint modules disagree with actual model modules")
        # RNG contents are never returned. Pickle size can vary with RNG values
        # and tensor storage IDs; check each rank's cap, not byte equality.
        checkpoint_layouts.append({key: value for key, value in evidence.items()
                                   if key != "rng_pickle_bytes"})
    _require(all(layout == checkpoint_layouts[0] for layout in checkpoint_layouts),
             "Actual checkpoint budget evidence differs between ranks")
    _require(all(budget == checkpoint_budgets[0] for budget in checkpoint_budgets),
             "Actual checkpoint budgets differ between ranks")
    allocation = os.statvfs(ROOT).f_frsize
    _require(type(allocation) is int and 0 < allocation
             and allocation + sum(checkpoint_budgets[0]["serialization_probe"].values()) <= 64 * 1024,
             "Checkpoint filesystem allocation plus metadata exceeds 64 KiB assumption")
    for row in environments:
        _require(row["worker_class"] == "train_env_guard.GuardTrainingEnvWorker"
                 and row["train_env_classes"] == ["train_env_guard.GuardTrainLiberoEnv"]
                 and row["eval_env_classes"] == ["eval_guard.GuardLiberoEnv"],
                 "Expected native-wrapper train8/eval5 guards in the same worker group")
        for key, expected in (("train_env_guard", ROOT / "train_env_guard.py"),
                              ("eval_guard", ROOT / "eval_guard.py"),
                              ("env_worker", FIXED / "rlinf/workers/env/env_worker.py"),
                              ("libero_env", FIXED / "rlinf/envs/sim/libero/libero_env.py")):
            _require(Path(row["module_paths"][key]).resolve() == expected.resolve(),
                     f"Unexpected environment source: {key}")
        _require(len(row["visible_gpu_mapping"]) == 1
                 and row["cuda_visible_devices"] == str(row["rank"]),
                 "Expected one isolated physical GPU per environment rank")
    rollout_models = []
    for row in rollouts:
        _require(type(row["version"]) is int and row["version"] == 0
                 and type(row["engine_version"]) is int and row["engine_version"] == 0
                 and row["weight_step"] is None and row["synced_step"] is None
                 and type(row["sync_count"]) is int and row["sync_count"] == 0
                 and row["sync_failure"] is None and row["last_sync"] is None
                 and row["predict_calls"] == {"train": 0, "eval": 0},
                 "Expected actual unsampled Q0 before GuardRunner's native first sync")
        runtime = row["runtime"]
        _require(runtime.get("kernel_fallback") == "error",
                 "Expected actual PhyAI kernel_fallback=error")
        _require(runtime["engine_type"] == "phyai.engine.Engine"
                 and runtime["runtime_use_cuda_graph"] is False
                 and runtime["capture_rollout"] is False
                 and runtime["runner_use_cuda_graph"] == {
                     "vision_runner": False, "llm_runner": False, "expert_runner": False,
                 } and runtime["expert_capture_rollout"] is False,
                 "Expected actual PhyAI graph capture disabled")
        _require(bool(runtime["models"]), "Expected actual PhyAI model tensors")
        rollout_models.append({name: _model_budget(model)
                               for name, model in runtime["models"].items()})
    _require(all(models == rollout_models[0] for models in rollout_models),
             "Actual PhyAI tensor layout/dtype/trainability differs between ranks")
    return {
        **checkpoint_budgets[0], "model_tensor_bytes_M": memory,
        "trainable_parameter_numel_T": trainable,
        "legacy_M_T_basis": "M: deduplicated registered parameter/buffer payload; T: unique trainable parameter numel. Neither determines alias or optimizer storage bytes.",
        "filesystem_allocation_bytes": allocation,
        "rng_pickle_bytes_per_rank": [row["checkpoint_evidence"]["rng_pickle_bytes"] for row in actors],
        "scheduler_pickle_bytes": actors[0]["checkpoint_evidence"]["scheduler_pickle_bytes"],
    }


def _load_ray():
    _require("ray" not in sys.modules, "Ray must not be imported before private environment setup")
    _require(importlib.metadata.version("ray") == "2.61.0", "Expected reviewed Ray 2.61.0")
    import ray
    from ray.cluster_utils import Cluster as PrivateCluster
    from ray._private.services import canonicalize_bootstrap_address

    _require(not ray.is_initialized(), "Refusing an already initialized Ray driver")
    for relative, expected in RAY_SOURCE_HASHES.items():
        path = Path(ray.__file__).parent / relative
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                 f"Installed Ray source differs from reviewed 2.61.0 API: {path}")
    _require(canonicalize_bootstrap_address("127.0.0.1:1") == "127.0.0.1:1",
             "Ray must preserve loopback routing; refusing nonprivate address resolution")
    return ray, PrivateCluster


def _cleanup(actions, failure):
    errors = []
    for label, action in actions:
        try:
            action()
        except BaseException as error:
            if failure is not None:
                failure.add_note(f"Cleanup failed ({label}): {type(error).__name__}: {error}")
            else:
                errors.append((label, error))
    if errors:
        first = errors[0][1]
        for label, error in errors[1:]:
            first.add_note(f"Cleanup failed ({label}): {type(error).__name__}: {error}")
        raise first


def _signal_exit(signum, _frame):
    raise SystemExit(128 + signum)


def _stop_runner_logging(runner):
    # Do not repeat native _finish_run's queue.join after an interrupted finish.
    if runner.log_thread.is_alive():
        runner.log_queue.put(None)
        runner.log_thread.join(timeout=1.0)
        _require(not runner.log_thread.is_alive(), "Owned runner logging thread did not stop")


def main():
    if sys.argv[1:]:
        raise SystemExit("This fixed experiment does not accept command-line overrides")
    original_path = sys.path[:]
    keys = ("EMBODIED_PATH", "PYTHONPATH", "RAY_TMPDIR", "RAY_ADDRESS", "RAY_AUTH_MODE",
            "RAY_AUTH_TOKEN", "RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER", "RAY_REDIS_ADDRESS",
            "RAY_GCS_SERVER_PORT", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
            "RLINF_NODE_RANK", "RLINF_CATCH_FAILURE")
    original_env = {key: os.environ.get(key) for key in keys}
    original_signals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    guards = []
    ray = private = runner = cluster = temporary = output = None
    failure = None
    ran = False

    def restore_environment():
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        sys.path[:] = original_path
        for sig, handler in original_signals.items():
            signal.signal(sig, handler)

    try:
        paths = [str(ROOT), str(FIXED), str(EMBODIED)]
        sys.path[:0] = paths
        os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])
        os.environ["EMBODIED_PATH"] = str(EMBODIED)
        cfg = _compose_config()
        _check_config(cfg)
        resume_source = _check_resume_source()
        log_root = Path(cfg.runner.logger.log_path)
        _require(log_root.is_absolute() and log_root.parent.resolve() == ROOT.resolve(),
                 "Expected an exclusive log root directly inside this private attempt")
        experiment = cfg.runner.logger.experiment_name
        _require(isinstance(experiment, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", experiment)
                 and experiment not in (".", ".."), "Expected a single safe experiment name")
        # Reserving the parent also makes validate_cfg's sibling worker_logs exclusive.
        log_root.mkdir(exist_ok=False)
        output = log_root / experiment
        output.mkdir(exist_ok=False)
        startup = output / "startup_resources"
        startup.mkdir(exist_ok=False)
        from resource_guard import ResourceGuard
        initial = ResourceGuard(startup, checkpoint_steps=(), checkpoint_bytes=GiB)
        guards.append(initial)
        sample = initial.check()
        _require_idle_gpus(sample)
        affinity = sorted(os.sched_getaffinity(0))
        _require(bool(affinity), "Expected nonempty CPU affinity")
        temporary = tempfile.mkdtemp(prefix="p5_", dir="/tmp")
        ray_temp = Path(temporary) / "ray"
        ray_temp.mkdir()
        os.environ.update({"RAY_TMPDIR": temporary, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "RLINF_NODE_RANK": "0",
                           "RLINF_CATCH_FAILURE": "0", "RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER": "0"})
        for key in ("RAY_ADDRESS", "RAY_REDIS_ADDRESS", "RAY_GCS_SERVER_PORT"):
            os.environ.pop(key, None)
        from omegaconf import OmegaConf
        _write_text(output / "composed_config.yaml", OmegaConf.to_yaml(cfg, resolve=True))
        head_args = dict(node_ip_address="127.0.0.1", num_gpus=4, num_cpus=len(affinity),
                         temp_dir=str(ray_temp), include_dashboard=False, dashboard_host="127.0.0.1",
                         dashboard_port=0, dashboard_agent_listen_port=0, gcs_server_port=0,
                         no_monitor=True, object_store_memory=GiB)
        _write_json(output / "startup_preflight.json", {
            "pid": os.getpid(), "output": str(output), "initial_resources": sample,
            "cpu_affinity": affinity, "head_args": head_args, "ray_tmpdir": temporary,
            "embodied_path": str(EMBODIED), "ray_source_url": RAY_WHEEL_URL,
            "ray_source_sha256": RAY_SOURCE_HASHES,
            "overrides_sha256": hashlib.sha256((ROOT / "ppo600_overrides.yaml").read_bytes()).hexdigest(),
        })
        os.environ["RAY_AUTH_TOKEN"] = os.urandom(32).hex()
        ray, PrivateCluster = _load_ray()
        private = PrivateCluster(connect=False, initialize_head=False, enable_token_auth=True)
        initial.check()
        _require_idle_gpus(initial.check())
        private.add_node(**head_args)
        _require(not ray.is_initialized(), "Private head must not initialize the driver")
        address = private.address
        _require(isinstance(address, str) and re.fullmatch(r"127\.0\.0\.1:[1-9]\d*", address),
                 f"Expected exact private loopback GCS address, got {address!r}")
        os.environ["RAY_ADDRESS"] = address
        signal.signal(signal.SIGTERM, _signal_exit)
        _write_json(output / "startup_ray.json", {"address": address, "driver_initialized": False})
        import torch.multiprocessing as mp
        from rlinf.config import validate_cfg
        from rlinf.scheduler import Cluster
        from rlinf.utils.placement import HybridComponentPlacement
        from worker_guard import GuardActor, GuardRollout
        from train_env_guard import GuardTrainingEnvWorker
        from guard_runner import GuardRunner

        mp.set_start_method("spawn", force=True)
        cfg = validate_cfg(cfg)
        signal.signal(signal.SIGUSR1, _signal_exit)
        cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
        _require(ray.get_runtime_context().gcs_address == address,
                 "RLinf driver did not connect to this job's private head")
        _check_config(cfg)
        config_differences = _check_config_identity(cfg)
        _write_json(output / "resume_source_identity.json", resume_source)
        _write_json(output / "config_differences.json", config_differences)
        _write_text(output / "effective_config.yaml", OmegaConf.to_yaml(cfg, resolve=True))
        placement = HybridComponentPlacement(cfg, cluster)
        for component in ("actor", "rollout", "env"):
            _require(placement.get_world_size(component) == 4, f"Expected four {component} workers")
        actor = GuardActor.create_group(cfg).launch(
            cluster, name=cfg.actor.group_name, placement_strategy=placement.get_strategy("actor"))
        rollout = GuardRollout.create_group(cfg).launch(
            cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
        env = GuardTrainingEnvWorker.create_group(cfg).launch(
            cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
        runner = GuardRunner(cfg, actor, rollout, env)
        initial.check()
        runner.init_workers()
        initial.check()
        # The group call submits all four collective participants before any wait.
        actor_handle = actor.get_runtime_evidence()
        env_handle = env.get_runtime_evidence()
        rollout_handle = rollout.get_guard_state()
        actors, environments, rollouts = actor_handle.wait(), env_handle.wait(), rollout_handle.wait()
        actor_states = actor.get_guard_state().wait()
        GuardRunner._require_states(actor_states, 500)
        _require(all(row["restored_baseline"] == 500 and row["local_completed"] == 0
                     and row["attempts"] == row["training_attempts"] == 0
                     and row["restore_evidence"]["resume_fingerprint_sha256"]
                     == resume_source["resume_fingerprint_sha256"] for row in actor_states),
                 "Expected four verified restored actors, with no new optimizer attempts")
        budget = _validate_runtime(actors, environments, rollouts)
        initial.close()
        guards.remove(initial)
        formal = ResourceGuard(output, checkpoint_steps=CHECKPOINT_STEPS,
                               checkpoint_bytes=budget["checkpoint_bytes_C"])
        guards.append(formal)
        admitted = formal.check()
        _write_json(output / "startup_evidence.json", {
            "ray_address": address, "actor": actors, "env": environments, "rollout": rollouts,
            "actor_restored_optimizer_states": actor_states,
            "resume_source": resume_source,
            "config_differences": config_differences,
            "checkpoint_budget": budget, "formal_resources": admitted,
            "retained_checkpoint_steps": list(CHECKPOINT_STEPS),
            "resource_accounting": (
                "Two new retained checkpoints plus one temporary checkpoint and 10 GiB logs. "
                "During save, ResourceGuard conservatively counts persisted bytes in disk usage "
                "and still reserves that checkpoint until checkpoint_completed; no guard changes."
            ),
            "protocol": "Restore full Q500; 100 new updates to cumulative Q600; at550/600 full save then eval200; original eval manifest reused",
        })
        runner.resource_guard = formal
        runner.run()
        ran = True
    except BaseException as error:
        failure = error
        if output is not None:
            try:
                _write_json(output / "startup_or_run_failure.json", {
                    "error_type": type(error).__name__, "error": str(error),
                    "exit_code": error.code if isinstance(error, SystemExit) else None,
                })
            except BaseException as logging_error:
                error.add_note(f"Could not persist entry failure: {logging_error}")
        raise
    finally:
        actions = []
        if runner is not None:
            for name in ("ledger", "events"):
                actions.append((f"runner {name}", getattr(runner, name).close))
            if not ran:
                actions.append(("runner metric logger", runner.metric_logger.finish))
                actions.append(("runner logging", lambda: _stop_runner_logging(runner)))
        actions.extend(("ResourceGuard", guard.close) for guard in reversed(guards))
        # validate_cfg may have initialized the singleton before raising.
        if ray is not None:
            if cluster is None and "rlinf.scheduler" in sys.modules:
                cluster_cls = sys.modules["rlinf.scheduler"].Cluster
                cluster = getattr(cluster_cls, "_instance", None)
            collector = getattr(cluster, "_distributed_log_collector", None)
            if collector is not None:
                actions.append(("RLinf log collector", collector.stop))
            actions.append(("owned Ray driver", ray.shutdown))
        if private is not None:
            actions.append(("owned Ray head", private.shutdown))
        if temporary is not None:
            # Never delete active Ray sockets if head teardown failed.
            actions.append(("owned temporary directory", lambda: shutil.rmtree(temporary)
                            if private is None or private.head_node is None else None))
        actions.append(("entry environment", restore_environment))
        _cleanup(actions, failure)


if __name__ == "__main__":
    main()
