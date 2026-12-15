#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

export GRPO_TRAINER_MODULE=agentic_rl.beacon_training.trainer
export BASE_MODEL="${BASE_MODEL:-models/Qwen3-1.7B}"
export GRPO_RUN_DIR="${GRPO_RUN_DIR:-data/preftrace/beacon/$(basename -- "$BASE_MODEL")}"

exec bash scripts/rl/run_grpo_lora40.sh \
    "reward.custom_reward_function.path=$PWD/agentic_rl/beacon_training/reward.py" \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$PWD/agentic_rl/beacon_training/tool_loop.yaml" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=triton \
    "$@"
