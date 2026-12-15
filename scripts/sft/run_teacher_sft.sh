#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

split="${1:-teacher500}"
attempt="${2:-1}"
if [[ "$split" != teacher500 && "$split" != teacher100 && "$split" != pilot && "$split" != remaining ]] || [[ ! "$attempt" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: bash scripts/sft/run_teacher_sft.sh [teacher500|teacher100|pilot|remaining] [attempt-number]\n' >&2
    exit 2
fi

reference_dir="${REFERENCE_DIR:-data/repro_official_single_product_one_stage}"
test_questions="${TEST_QUESTION_FILE:-$reference_dir/shopping_companion_s_cleaned_test.jsonl}"
python="$PWD/.venv/bin/python"
if [[ "$split" == teacher500 ]]; then
    teacher_questions="${TEACHER_QUESTION_FILE:-data/preftrace/teacher500.jsonl}"
    if [[ ! -s "$teacher_questions" ]]; then
        printf 'Supply the 500 training questions via TEACHER_QUESTION_FILE. Missing: %s\n' "$teacher_questions" >&2
        exit 1
    fi
    "$python" src/experiment_data.py check-teacher --questions "$teacher_questions" --test-questions "$test_questions"
fi

if [[ -n "${DEEPSEEK_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
    export OPENAI_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
else
    : "${OPENAI_BASE_URL:?Set DEEPSEEK_API_KEY or an explicit OPENAI_BASE_URL for the DeepSeek-compatible service.}"
    : "${OPENAI_API_KEY:?Set the credential for the configured DeepSeek-compatible service.}"
fi

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-11-openjdk-amd64}"
export HF_HUB_OFFLINE=1
teacher_dir="${TEACHER_DIR:-data/repro_official_deepseek_sft}"
rounds=1
tokenizer_model="${TEACHER_TOKENIZER_MODEL:-${BASE_MODEL:-models/Qwen3-1.7B}}"
if [[ "$split" == teacher500 ]]; then
    export TEACHER_THINKING="${TEACHER_THINKING:-disabled}"
    teacher_dir="${TEACHER_DIR:-data/preftrace/teacher}"
    TEACHER_QUESTION_FILE="$teacher_questions"
    rounds=4
elif [[ "$split" == teacher100 ]]; then
    export TEACHER_THINKING="${TEACHER_THINKING:-disabled}"
    teacher_dir="${TEACHER_DIR:-data/deepseek_sft100x4_thinking_${TEACHER_THINKING}}"
    TEACHER_QUESTION_FILE="${TEACHER_QUESTION_FILE:-data/deepseek_sft100x4_rl298_20261203_190917/teacher100.jsonl}"
    rounds=4
fi
question_file="${TEACHER_QUESTION_FILE:-$teacher_dir/$split.jsonl}"
memory_index="${MEMORY_INDEX_DIR:-$reference_dir/mem_indexes}"
product_index="${PRODUCT_INDEX_DIR:-data/product_indexes}"
sentence_model="${SENTENCE_MODEL_NAME:-models/all-MiniLM-L6-v2}"
raw="$teacher_dir/${split}_attempt${attempt}.jsonl"
output="$teacher_dir/${split}_checked${attempt}"
if [[ "$split" == teacher500 ]]; then
    output="${TEACHER_OUTPUT_DIR:-data/preftrace/sft}"
elif [[ "$split" == teacher100 ]]; then
    output="$teacher_dir/${split}_attempt${attempt}_sft_24576"
fi
test -s "$question_file"
test -d "$product_index"
test -d "$memory_index"
mkdir -p -- "$teacher_dir"
exec 9>"$teacher_dir/${split}_attempt${attempt}.lock"
if ! flock -n 9; then
    printf 'This teacher attempt is already running.\n' >&2
    exit 1
fi
if (( rounds == 4 )); then
    mkdir -p -- "$(dirname -- "$output")"
    exec 8>"$output.lock"
    if ! flock -n 8; then
        printf 'Another process is writing the dataset at %s.\n' "$output" >&2
        exit 1
    fi
fi
if [[ -d "$output/tokenized" || ( "$rounds" == 1 && -e "$output" ) ]]; then
    printf 'The checked dataset already exists at %s. Select a different output directory or attempt.\n' "$output" >&2
    exit 1
fi

product_port="${PRODUCT_PORT:-15631}"
memory_port="${MEM_PORT:-15632}"
export PRODUCT_SEARCH_BASE_URL="http://127.0.0.1:$product_port"
export PRODUCT_VIEW_BASE_URL="$PRODUCT_SEARCH_BASE_URL"
export MEM_SEARCH_BASE_URL="http://127.0.0.1:$memory_port"
export MEM_VIEW_BASE_URL="$MEM_SEARCH_BASE_URL"
export MEM_SUMMARIZE_BY_DATE_BASE_URL="$MEM_SEARCH_BASE_URL"

service_pids=()
worker_pids=()
cleanup() {
    if (( ${#worker_pids[@]} )); then
        kill "${worker_pids[@]}" 2>/dev/null || true
        wait "${worker_pids[@]}" 2>/dev/null || true
    fi
    if (( ${#service_pids[@]} )); then
        kill "${service_pids[@]}" 2>/dev/null || true
        wait "${service_pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

start_service() {
    local endpoint="$1" log="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="" "$python" "$@" > "$log" 2>&1 &
    local pid="$!"
    service_pids+=("$pid")
    for ((retry=0; retry<180; retry++)); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        if curl -fsS --max-time 2 "$endpoint" >/dev/null 2>&1; then return; fi
        sleep 1
    done
    printf 'Service failed to start. See %s.\n' "$log" >&2
    exit 1
}

"$python" - "$product_port" "$memory_port" <<'PY'
from contextlib import ExitStack
import socket
import sys

with ExitStack() as sockets:
    for port in sys.argv[1:]:
        sockets.enter_context(socket.socket()).bind(("127.0.0.1", int(port)))
PY

start_service "$PRODUCT_SEARCH_BASE_URL/" "$teacher_dir/product_service.log" \
    src/serve_product.py --index_dir "$product_index" --host 127.0.0.1 --port "$product_port" --worker_threads 8
start_service "$MEM_SEARCH_BASE_URL/" "$teacher_dir/memory_service.log" \
    src/serve_mem.py --index_dir "$memory_index" --sentence_model_name "$sentence_model" --host 127.0.0.1 --port "$memory_port"
rollout_files=("$raw")
if (( rounds == 4 )); then
    rollout_files=()
    for ((round=1; round<=rounds; round++)); do
        rollout_files+=("${raw%.jsonl}_round${round}.jsonl")
    done
fi
for rollout in "${rollout_files[@]}"; do
    "$python" src/one_stage_agent.py --teacher --hyp_file "$rollout" --ref_file "$question_file" \
        --model "${SHOPPING_MODEL:-deepseek-flash}" --threads "${TEACHER_THREADS:-4}" &
    worker_pids+=("$!")
done
worker_failed=0
for pid in "${worker_pids[@]}"; do
    wait "$pid" || worker_failed=1
done
worker_pids=()
if (( worker_failed )); then
    exit 1
fi

if (( rounds == 4 )); then
    "$python" - "${split#teacher}" "$question_file" "${rollout_files[@]}" <<'PY'
import json
import sys

size = int(sys.argv[1])
with open(sys.argv[2]) as questions:
    question_ids = [json.loads(line)["question_id"] for line in questions if line.strip()]
expected = set(question_ids)
if len(question_ids) != size or len(expected) != size:
    sys.exit(f"Expected {size} distinct teacher questions.")
for path in sys.argv[3:]:
    with open(path) as rollouts:
        seen = [trace[0]["extra_info"]["question_id"] for trace in map(json.loads, rollouts)
                if trace and not trace[-1].get("completion_failed")]
    if set(seen) != expected or len(seen) != len(expected):
        sys.exit(f"{path}: {len(set(seen) & expected)}/{size} questions with traces. Rerun this attempt to resume.")
    print(f"{path}: {size}/{size} questions with traces.")
PY
    "$python" src/export_teacher_comparison.py --questions "$question_file" --rollouts "${rollout_files[@]}" \
        --output "$output" --product-index "$product_index" \
        --model "${BASE_MODEL:-models/Qwen3-1.7B}" \
        --judge-prompt "${TEACHER_JUDGE_PROMPT:-data/deepseek_sft100x4_rl298_20261203_190917/alternative_deepseek_judge/judge_prompt.txt}"
    exit
fi
evidence_args=()
if [[ -n "${TEACHER_EVIDENCE_FILE:-}" ]]; then
    evidence_args=(--preference-evidence "$TEACHER_EVIDENCE_FILE")
fi
"$python" src/teacher_sft.py export --question-file "$question_file" "${evidence_args[@]}" \
    --rollout "${rollout_files[@]}" --output-dir "$output" --product-index "$product_index" \
    --model "$tokenizer_model" --cutoff "${TEACHER_CUTOFF:-32768}"
