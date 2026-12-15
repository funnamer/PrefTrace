#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

official="${REFERENCE_DIR:-data/repro_official_single_product_one_stage}"
train_split=data/deepseek_sft100x4_rl298_20261203_190917/rl/train.parquet
export BASE_MODEL="${BASE_MODEL:-models/Qwen3-1.7B}"
model_name="$(basename -- "$BASE_MODEL")"
job="$(realpath -m "${GRPO_RUN_DIR:-data/preftrace/grpo/$model_name}")"

mkdir -p "$job/logs"
run_logs="$(mktemp -d "$job/logs/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
exec 7>&1 8>&2
exec > >(tee -a "$job/train.log" "$run_logs/train.log" >&7) 2>&1
log_pid=$!
service_pids=()
finish_run() {
    local rc=$? log_rc=0
    trap - EXIT
    if (( ${#service_pids[@]} )); then
        kill "${service_pids[@]}" 2>/dev/null || true
        wait "${service_pids[@]}" 2>/dev/null || true
    fi
    printf '%s GRPO exited with code %d\n' "$(date -Is)" "$rc"
    exec >&7 2>&8
    wait "$log_pid" || log_rc=$?
    if (( rc == 0 && log_rc != 0 )); then rc="$log_rc"; fi
    printf '%d\n' "$rc" > "$run_logs/exit_code"
    exit "$rc"
}
trap finish_run EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s GRPO attempt logs: %s\n' "$(date -Is)" "$run_logs"

service_python="$PWD/.venv/bin/python"

config_dir="${XDG_CONFIG_HOME:-$HOME/.config}"
deepseek_env="$config_dir/preftrace/deepseek.env"
if [[ ! -r "$deepseek_env" ]]; then
    deepseek_env="$config_dir/shopping-companion/deepseek.env"
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" && -r "$deepseek_env" ]]; then
    source "$deepseek_env"
fi
export OPENAI_API_KEY="${DEEPSEEK_API_KEY:-${OPENAI_API_KEY:-}}"
: "${OPENAI_API_KEY:?Set DEEPSEEK_API_KEY for alternative-product scoring.}"
export OPENAI_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
export REWARD_MODEL="${REWARD_MODEL:-deepseek-flash}"
export SHOPPING_MODEL="$REWARD_MODEL"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-11-openjdk-amd64}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PRODUCT_INDEX_DIR="$(realpath -e "${PRODUCT_INDEX_DIR:-data/product_indexes}")"
export TRAIN_FILE="$(realpath -e "${TRAIN_FILE:-$train_split}")"
validation_args=(
    --train-pool "${TRAIN_POOL_FILE:-$official/train.parquet}"
    --train "$TRAIN_FILE"
    --test-questions "${TEST_QUESTION_FILE:-$official/shopping_companion_s_cleaned_test.jsonl}"
)
if [[ -n "${VAL_FILE:-}" ]]; then
    validation_args+=(--validation-file "$VAL_FILE")
else
    validation_args+=(--output "$job/val_from_train.parquet" --size "${VALIDATION_SIZE:-20}")
fi
export GRPO_REWARD_PROFILE=grounded_single_product
export GRPO_EVIDENCE_FILE="$job/evidence.json"
export GRPO_JUDGE_CACHE_DIR="$job/judge_cache"
export GRPO_NATIVE_TOOLS=1 GRPO_ENABLE_THINKING=False
export GRPO_LORA_RANK="${GRPO_LORA_RANK:-32}"
export GRPO_BATCH_SIZE="${GRPO_BATCH_SIZE:-2}"
export GRPO_MAX_PROMPT_LENGTH="${GRPO_MAX_PROMPT_LENGTH:-2048}"
export GRPO_MAX_RESPONSE_LENGTH="${GRPO_MAX_RESPONSE_LENGTH:-24576}"
export RL_EPOCHS="${RL_EPOCHS:-1}" RL_STEPS="${RL_STEPS:-null}"
export VERL_PYTHON="${VERL_PYTHON:-$PWD/.cache/grpo-qwen35-env/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -r -a device_ids <<< "$CUDA_VISIBLE_DEVICES"
export NUM_GPUS="${NUM_GPUS:-${#device_ids[@]}}"
sft_adapter="${SFT_ADAPTER:-data/preftrace/sft/checkpoints/sft_action_only_terminal/$model_name/adapter}"
export MODEL_PATH="$job/merged_sft"
export OUTPUT_DIR="$job/checkpoints"

mkdir -p "$job" "$job/cuda_link"
exec 9>"$job/run.lock"
flock -n 9
VAL_FILE="$("$service_python" src/experiment_data.py validation "${validation_args[@]}")"
export VAL_FILE
libcuda="$(ldconfig -p | awk '/libcuda\.so\.1 / && !found { print $NF; found = 1 }')"
if [[ -n "$libcuda" ]]; then
    ln -sfn "$libcuda" "$job/cuda_link/libcuda.so"
    export LIBRARY_PATH="$job/cuda_link${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

if [[ ! -f "$MODEL_PATH/.export_complete" ]]; then
    base="$(realpath -e "$BASE_MODEL")"
    if [[ ! -s "$sft_adapter/adapter_model.safetensors" ]]; then
        printf 'Action-only SFT adapter not found: %s. Run scripts/sft/run_sft.sh or set SFT_ADAPTER.\n' "$sft_adapter" >&2
        exit 1
    fi
    sft_adapter="$(realpath -e "$sft_adapter")"
    factory="${LLAMAFACTORY_CLI:-$PWD/.cache/sft-qwen35-env/bin/llamafactory-cli}"
    test -s "$sft_adapter/adapter_model.safetensors"
    test -x "$factory"
    merge_dir="$(mktemp -d "$job/merge.XXXXXX")"
    CUDA_VISIBLE_DEVICES="" "$factory" export \
        --model_name_or_path "$base" --adapter_name_or_path "$sft_adapter" \
        --template qwen3 --enable_thinking false --finetuning_type lora \
        --export_dir "$merge_dir" --export_device cpu --export_size 4
    test -s "$merge_dir/config.json"
    touch "$merge_dir/.export_complete"
    mv -T "$merge_dir" "$MODEL_PATH"
fi
printf '%s GRPO model: %s (safetensors)\n' "$(date -Is)" "$MODEL_PATH"
CUDA_VISIBLE_DEVICES="" "$service_python" agentic_rl/prepare_grounded_reward.py \
    --references "$official/shopping_companion_s_cleaned.jsonl" \
    --train "$TRAIN_FILE" --val "$VAL_FILE" --output "$GRPO_EVIDENCE_FILE"

read -r product_port memory_port < <("$service_python" - <<'PY'
import socket
with socket.socket() as product, socket.socket() as memory:
    for listener in (product, memory):
        listener.bind(("127.0.0.1", 0))
    print(product.getsockname()[1], memory.getsockname()[1])
PY
)
export PRODUCT_BASE_URL="http://127.0.0.1:$product_port"
export MEM_BASE_URL="http://127.0.0.1:$memory_port"

CUDA_VISIBLE_DEVICES="" OPENAI_API_KEY=offline-lucene "$service_python" src/serve_product.py \
    --index_dir "$PRODUCT_INDEX_DIR" --host 127.0.0.1 --port "$product_port" --worker_threads 8 \
    >"$run_logs/product.log" 2>&1 &
service_pids+=("$!")
CUDA_VISIBLE_DEVICES="" OPENAI_API_KEY=offline-lucene "$service_python" src/serve_mem.py \
    --index_dir "$official/mem_indexes" --sentence_model_name models/all-MiniLM-L6-v2 \
    --host 127.0.0.1 --port "$memory_port" >"$run_logs/memory.log" 2>&1 &
service_pids+=("$!")

wait_for_service() {
    local url="$1" pid="$2" log="$3"
    for (( attempt=0; attempt<120; attempt++ )); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        if curl -fsS --max-time 2 "$url/" >/dev/null 2>&1; then return; fi
        sleep 1
    done
    printf 'Service unavailable. See %s\n' "$log" >&2
    return 1
}
wait_for_service "$PRODUCT_BASE_URL" "${service_pids[0]}" "$run_logs/product.log"
wait_for_service "$MEM_BASE_URL" "${service_pids[1]}" "$run_logs/memory.log"

bash agentic_rl/run_grpo.sh \
    actor_rollout_ref.actor.ppo_mini_batch_size="$GRPO_BATCH_SIZE" \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    "$@" \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=8
