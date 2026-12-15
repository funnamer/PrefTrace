#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

ulimit -n 65535

PROJECT_DIR="$(pwd)"
export PYTHONPATH="$PROJECT_DIR/..:$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

: "${MODEL_PATH:?Set MODEL_PATH to the base or SFT model directory}"
: "${TRAIN_FILE:=$PROJECT_DIR/preprocessed_data/train.parquet}"
: "${VAL_FILE:=$PROJECT_DIR/preprocessed_data/val.parquet}"
: "${OUTPUT_DIR:=$PROJECT_DIR/checkpoints}"
: "${NUM_GPUS:=8}"
: "${RL_EPOCHS:=3}"
: "${RL_STEPS:=null}"

function now() {
    date '+%Y-%m-%d-%H-%M'
}

model_name="$(basename -- "${BASE_MODEL:-$MODEL_PATH}")"
EXPERIMENT_NAME="${model_name}-sft-lora_prm_orm_n8_$(now)"

if [[ -z "${GRPO_NATIVE_TOOLS:-}" && -f "$MODEL_PATH/config.json" ]]; then
    model_type="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_type"])' "$MODEL_PATH/config.json")"
    if [[ "$model_type" == qwen3_5 ]]; then
        GRPO_NATIVE_TOOLS=1
    fi
fi
default_verl_python=python3
rollout_backend=sglang
memory_fraction=0.85
remove_padding=True
max_prompt_length="${GRPO_MAX_PROMPT_LENGTH:-8192}"
max_response_length="${GRPO_MAX_RESPONSE_LENGTH:-32768}"
reward_options=(
    custom_reward_function.path="$PROJECT_DIR/verl_reward.py"
    custom_reward_function.name=compute_score
    reward_model.reward_manager=shopping_companion
)
native_options=()
if [[ "${GRPO_NATIVE_TOOLS:-0}" == 1 ]]; then
    EXPERIMENT_NAME="${model_name}-single-product-native_$(now)"
    default_verl_python="$PROJECT_DIR/../.cache/grpo-qwen35-env/bin/python"
    rollout_backend=vllm
    memory_fraction=0.45
    remove_padding=False
    reward_options=(
        reward.custom_reward_function.path="$PROJECT_DIR/verl_reward.py"
        reward.custom_reward_function.name=compute_score
        reward.reward_manager.source=importlib
        reward.reward_manager.module.path="$PROJECT_DIR/verl_reward.py"
        reward.reward_manager.name=ShoppingCompanionRewardLoop
    )
    native_options=(
        actor_rollout_ref.actor.strategy=fsdp2
        actor_rollout_ref.ref.strategy=fsdp2
        actor_rollout_ref.actor.use_torch_compile=False
        actor_rollout_ref.ref.use_torch_compile=False
        'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'
        actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
        actor_rollout_ref.rollout.max_model_len="$((max_prompt_length + max_response_length))"
        +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=agentic_rl.vllm_worker.vLLMColocateWorkerExtension
        +actor_rollout_ref.rollout.agent.agent_loop_manager_class=agentic_rl.verl_agent_loop.ShoppingCompanionAgentLoopManager
    )
    lora_rank="${GRPO_LORA_RANK:-0}"
    if (( lora_rank > 0 )); then
        EXPERIMENT_NAME="${model_name}-single-product-lora-r${lora_rank}_$(now)"
        native_options+=(
            actor_rollout_ref.model.lora_rank="$lora_rank"
            actor_rollout_ref.model.lora_alpha="${GRPO_LORA_ALPHA:-$lora_rank}"
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj]'
            '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:bf16,reduce_dtype:fp32,buffer_dtype:fp32}'
            actor_rollout_ref.rollout.dtype=bfloat16
        )
    fi
fi

trainer_module=verl.trainer.main_ppo
checkpoint_options=(trainer.save_freq=10)
if [[ -n "${GRPO_CHECKPOINT_STEPS:-}" ]]; then
    if [[ "${GRPO_NATIVE_TOOLS:-0}" != 1 || ! "$GRPO_CHECKPOINT_STEPS" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
        printf 'GRPO_CHECKPOINT_STEPS requires the native veRL runtime and a comma-separated list of positive steps.\n' >&2
        exit 2
    fi
    trainer_module=agentic_rl.scheduled_grpo
    checkpoint_options=(trainer.save_freq=1 "+trainer.checkpoint_steps=[$GRPO_CHECKPOINT_STEPS]")
fi

"${VERL_PYTHON:-$default_verl_python}" -m "${GRPO_TRAINER_MODULE:-$trainer_module}" \
    --config-path="$PROJECT_DIR" \
    --config-name='agentic_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    data.train_batch_size="${GRPO_BATCH_SIZE:-8}" \
    data.max_prompt_length="$max_prompt_length" \
    data.max_response_length="$max_response_length" \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking="${GRPO_ENABLE_THINKING:-False}" \
    data.custom_cls.path=pkg://agentic_rl.dataset \
    data.custom_cls.name=ShoppingCompanionDataset \
    "${reward_options[@]}" \
    "${native_options[@]}" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding="$remove_padding" \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="$rollout_backend" \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GRPO_GPU_MEMORY_FRACTION:-$memory_fraction}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_k=20 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=20 \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$PROJECT_DIR/shopping_tool_loop.yaml" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=PrefTrace \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes=1 \
    "${checkpoint_options[@]}" \
    trainer.test_freq=10 \
    trainer.val_before_train=True \
    trainer.default_local_dir="$OUTPUT_DIR/$EXPERIMENT_NAME" \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$PROJECT_DIR/agentic_tools.yaml" \
    trainer.total_epochs="$RL_EPOCHS" \
    trainer.total_training_steps="$RL_STEPS" "$@"
