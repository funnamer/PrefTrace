#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

export OPENAI_API_KEY="${OPENAI_API_KEY:-${DEEPSEEK_API_KEY:-}}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY or DEEPSEEK_API_KEY before launching training.}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.deepseek.com}"
export SHOPPING_MODEL="${SHOPPING_MODEL:-deepseek-flash}"
export REWARD_MODEL="${REWARD_MODEL:-$SHOPPING_MODEL}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-11-openjdk-amd64}"
use_sft="${USE_SFT:-1}"
case "$use_sft" in
    0)
        default_run_dir=data/repro_official_single_product_one_stage
        ;;
    1)
        default_run_dir=data/repro_flash_single_product_one_stage
        ;;
    *) printf 'USE_SFT must be 0 or 1.\n' >&2; exit 1 ;;
esac
run_dir="$(realpath -e "${RUN_DIR:-$default_run_dir}")"
export PRODUCT_INDEX_DIR="$(realpath -e "${PRODUCT_INDEX_DIR:-data/product_indexes}")"
export MEM_INDEX_DIR="$run_dir/mem_indexes"
export REFERENCE_FILE="$run_dir/shopping_companion_s_cleaned.jsonl"
export SENTENCE_MODEL_NAME="$PWD/models/all-MiniLM-L6-v2"
export SFT_FILE="$run_dir/sft.json"
export BASE_MODEL="$(realpath -e "${BASE_MODEL:-models/Qwen3-4B-Thinking-2507}")"
export SFT_OUTPUT_DIR="$(realpath -m "${SFT_OUTPUT_DIR:-$run_dir/checkpoints/sft_action_only_terminal/$(basename -- "$BASE_MODEL")}")"
model_type="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_type"])' "$BASE_MODEL/config.json")"
if [[ "$model_type" == qwen3_5 ]]; then
    export GRPO_NATIVE_TOOLS=1
    default_verl_python="$PWD/.cache/grpo-qwen35-env/bin/python"
    if [[ "$use_sft" == 0 ]]; then
        export GRPO_LORA_RANK="${GRPO_LORA_RANK:-32}"
    fi
else
    export GRPO_NATIVE_TOOLS=0
    default_verl_python="$PWD/.cache/grpo-env/bin/python"
fi
export VERL_PYTHON="${VERL_PYTHON:-$default_verl_python}"
service_python="$PWD/.venv/bin/python"
test_questions="$run_dir/shopping_companion_s_cleaned_test.jsonl"
if [[ "$run_dir" -ef data/repro_official_single_product_one_stage ]]; then
    TRAIN_FILE="${TRAIN_FILE:-data/deepseek_sft100x4_rl298_20261203_190917/rl/train.parquet}"
    validation_args=(--train "$TRAIN_FILE" --size "${VALIDATION_SIZE:-20}")
    if [[ -n "${VAL_FILE:-}" ]]; then
        validation_args+=(--validation-file "$VAL_FILE")
    else
        validation_args+=(--output "$run_dir/checkpoints/validation/val_from_train.parquet")
    fi
    default_batch=8
else
    # Custom and smoke reproductions derive validation from their own training pool.
    split_dir="$run_dir/checkpoints/validation"
    TRAIN_FILE="$split_dir/train_without_val.parquet"
    validation_args=(--remaining-train "$TRAIN_FILE" --output "$split_dir/val_from_train.parquet"
                     --size "${VALIDATION_SIZE:-1}")
    default_batch=4
fi
VAL_FILE="$("$service_python" src/experiment_data.py validation --train-pool "$run_dir/train.parquet" \
    --test-questions "$test_questions" "${validation_args[@]}")"
export TRAIN_FILE VAL_FILE
export GRPO_BATCH_SIZE="${GRPO_BATCH_SIZE:-$default_batch}"
if [[ "$use_sft" == 1 ]]; then
    export MODEL_PATH="$SFT_OUTPUT_DIR/merged"
else
    export MODEL_PATH="$BASE_MODEL"
fi
export OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$run_dir/checkpoints/grpo/$(basename -- "$BASE_MODEL")}")"
product_port="${PRODUCT_PORT:-15631}"
memory_port="${MEM_PORT:-15632}"
reward_port="${REWARD_PORT:-15633}"
export PRODUCT_BASE_URL="http://127.0.0.1:$product_port"
export MEM_BASE_URL="http://127.0.0.1:$memory_port"
export REWARD_BASE_URL="http://127.0.0.1:$reward_port"

test -s "$TRAIN_FILE"
test -s "$VAL_FILE"
test -s "$REFERENCE_FILE"
test -d "$MEM_INDEX_DIR"
if [[ "$GRPO_NATIVE_TOOLS" == 1 ]]; then
    CUDA_VISIBLE_DEVICES="" "$VERL_PYTHON" -c 'import verl, vllm; from verl.experimental.agent_loop.tool_parser import ToolParser; assert "qwen3_coder" in ToolParser._registry'
else
    CUDA_VISIBLE_DEVICES="" "$VERL_PYTHON" -c 'import flash_attn, sglang, verl'
fi
CUDA_VISIBLE_DEVICES="" "$VERL_PYTHON" - "$BASE_MODEL" <<'PY'
import sys

from transformers import AutoConfig

try:
    AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)
except ValueError as error:
    raise SystemExit(f"The GRPO environment cannot load {sys.argv[1]}. Check Transformers and the rollout backend. {error}")
PY
if [[ -z "${RL_STEPS:-}" ]]; then
    RL_STEPS="$("$service_python" - "$TRAIN_FILE" "$GRPO_BATCH_SIZE" <<'PY'
import sys

import pyarrow.parquet as pq

rows = pq.ParquetFile(sys.argv[1]).metadata.num_rows
batch_size = int(sys.argv[2])
batches = rows // batch_size
if not batches:
    raise SystemExit(f"The training Parquet needs at least {batch_size} rows for this GRPO batch size.")
print(batches * 26 // 10)
PY
)"
    export RL_STEPS
fi

if [[ "$use_sft" == 1 && ! -f "$MODEL_PATH/.export_complete" ]]; then
    bash scripts/sft/run_sft.sh
fi

service_pids=()
cleanup() {
    if (( ${#service_pids[@]} )); then
        kill "${service_pids[@]}" 2>/dev/null || true
        wait "${service_pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

start_service() {
    local endpoint="$1" log="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="" "$service_python" "$@" > "$log" 2>&1 &
    local pid="$!"
    service_pids+=("$pid")
    for ((attempt=0; attempt<180; attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        if curl -fsS --max-time 2 "$endpoint" >/dev/null 2>&1; then return 0; fi
        sleep 1
    done
    printf 'Service failed to start. See %s\n' "$log" >&2
    return 1
}

"$service_python" - "$product_port" "$memory_port" "$reward_port" <<'PY'
import socket
import sys
from contextlib import ExitStack

with ExitStack() as sockets:
    for port in map(int, sys.argv[1:]):
        sockets.enter_context(socket.socket()).bind(("127.0.0.1", port))
PY

start_service "$PRODUCT_BASE_URL/" "$run_dir/grpo_product.log" \
    src/serve_product.py --index_dir "$PRODUCT_INDEX_DIR" --host 127.0.0.1 --port "$product_port" --worker_threads 8
start_service "$MEM_BASE_URL/" "$run_dir/grpo_memory.log" \
    src/serve_mem.py --index_dir "$MEM_INDEX_DIR" --sentence_model_name "$SENTENCE_MODEL_NAME" --host 127.0.0.1 --port "$memory_port"
start_service "$REWARD_BASE_URL/health" "$run_dir/grpo_reward.log" \
    -m uvicorn agentic_rl.serve_reward:app --host 127.0.0.1 --port "$reward_port"

bash agentic_rl/run_grpo.sh "$@"
