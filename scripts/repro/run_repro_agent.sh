#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root="$PWD"
export PATH="$root/.venv/bin:$PATH"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.deepseek.com}"
export SHOPPING_MODEL="${SHOPPING_MODEL:-deepseek-flash}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-11-openjdk-amd64}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before starting the reproduction.}"

run_dir="$(realpath -m "${RUN_DIR:-data/repro_flash_single_product_one_stage}")"
product_index="$(realpath -m "${PRODUCT_INDEX_DIR:-data/product_indexes}")"
history_count="${NUM_HISTORIES:-10}"
test_size="${TEST_HISTORIES:-2}"
preference_count="${NUM_PREFERENCES:-40}"
mkdir -p "$run_dir"
work_dir="$(mktemp -d)"
service_pids=()
cleanup() {
    if (( ${#service_pids[@]} )); then
        kill "${service_pids[@]}" 2>/dev/null || true
        wait "${service_pids[@]}" 2>/dev/null || true
    fi
    rm -rf -- "$work_dir"
}
trap cleanup EXIT

if ! compgen -G "$product_index/segments_*" >/dev/null; then
    if [[ -e "$product_index" ]]; then
        printf 'No Lucene index found in existing directory %s. Set PRODUCT_INDEX_DIR to a new path.\n' "$product_index" >&2
        exit 1
    fi
    mkdir -p "$(dirname -- "$product_index")" "$work_dir/catalog"
    ln -s "$root/data/products.jsonl" "$work_dir/catalog/products.jsonl"
    index_build_dir="$(mktemp -d "${product_index}.building.XXXXXX")"
    python -m pyserini.index.lucene --collection JsonCollection --input "$work_dir/catalog" \
        --index "$index_build_dir" --generator DefaultLuceneDocumentGenerator --threads 8 \
        --storeRaw --storePositions --storeDocvectors
    compgen -G "$index_build_dir/segments_*" >/dev/null
    mv -nT -- "$index_build_dir" "$product_index"
    test ! -e "$index_build_dir"
fi

reference="$run_dir/shopping_companion_s_cleaned.jsonl"
preferences="$run_dir/preferences"
if [[ ! -s "$reference" ]]; then
    mkdir -p "$preferences"
    python - "$history_count" "$test_size" "$work_dir/history.json" <<'PY'
import json
import sys
from pathlib import Path

count, test = map(int, sys.argv[1:3])
with Path("data/longmemeval_s_cleaned.json").open() as source:
    histories = json.load(source)
if not 0 < test < count <= len(histories):
    raise SystemExit("Set 0 < TEST_HISTORIES < NUM_HISTORIES <= the LongMemEval row count.")
with Path(sys.argv[3]).open("w") as output:
    json.dump(histories[:count], output)
PY
    python src/dialogue_gen.py --index_dir "$product_index" --products_file data/products.jsonl \
        --preferences_dir "$preferences" --number_of_loops "$preference_count" --max_workers 4
    python src/question_gen.py --preferences_dir "$preferences" --longmemeval_file "$work_dir/history.json" \
        --output_file "$reference" --max_workers 4
fi

train_ref="${reference%.jsonl}_train.jsonl"
test_ref="${reference%.jsonl}_test.jsonl"
if [[ ! -s "$train_ref" || ! -s "$test_ref" ]]; then
    python src/split_train_test.py --ref_file "$reference" --test_size "$test_size" \
        --valid_question_types single_product
fi
test -s "$train_ref"
test -s "$test_ref"

memory_index="$run_dir/mem_indexes"
embedding_model="$root/models/all-MiniLM-L6-v2"
mkdir -p "$memory_index"
python src/build_mem_indexes.py --conversation_file "$reference" --index_dir "$memory_index" \
    --sentence_model_name "$embedding_model"

product_port="${PRODUCT_PORT:-15631}"
memory_port="${MEM_PORT:-15632}"
python - "$product_port" "$memory_port" <<'PY'
import socket
import sys

for port in map(int, sys.argv[1:]):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
PY
export PRODUCT_SEARCH_BASE_URL="http://127.0.0.1:$product_port"
export PRODUCT_VIEW_BASE_URL="$PRODUCT_SEARCH_BASE_URL"
export MEM_SEARCH_BASE_URL="http://127.0.0.1:$memory_port"
export MEM_VIEW_BASE_URL="$MEM_SEARCH_BASE_URL"
export MEM_SUMMARIZE_BY_DATE_BASE_URL="$MEM_SEARCH_BASE_URL"

python src/serve_product.py --index_dir "$product_index" --host 127.0.0.1 --port "$product_port" \
    --worker_threads 8 > "$run_dir/product.log" 2>&1 &
service_pids+=("$!")
python src/serve_mem.py --index_dir "$memory_index" --sentence_model_name "$embedding_model" \
    --host 127.0.0.1 --port "$memory_port" > "$run_dir/memory.log" 2>&1 &
service_pids+=("$!")

wait_for_service() {
    local endpoint="$1" pid="$2" log="$3"
    for ((attempt=0; attempt<90; attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        if curl -fsS --max-time 2 "$endpoint/" >/dev/null 2>&1; then return 0; fi
        sleep 1
    done
    printf 'Service failed to start. See %s\n' "$log" >&2
    return 1
}
wait_for_service "$PRODUCT_SEARCH_BASE_URL" "${service_pids[0]}" "$run_dir/product.log"
wait_for_service "$MEM_SEARCH_BASE_URL" "${service_pids[1]}" "$run_dir/memory.log"

BUSINESS_TEST=0 REF_FILE="$train_ref" ROLLOUT_DIR="$run_dir/train" PRODUCT_INDEX_DIR="$product_index" bash scripts/eval/run_agent.sh
BUSINESS_TEST=0 REF_FILE="$test_ref" ROLLOUT_DIR="$run_dir/test" PRODUCT_INDEX_DIR="$product_index" bash scripts/eval/run_agent.sh
ROLLOUT_DIR="$run_dir/train" SFT_FILE="$run_dir/sft.json" bash scripts/sft/run_build_sft.sh
python agentic_rl/data_preprocess.py --input_jsonl "$train_ref" --output_dir "$run_dir" --split_name train
python agentic_rl/data_preprocess.py --input_jsonl "$test_ref" --output_dir "$run_dir" --split_name test
test -s "$run_dir/train.parquet"
test -s "$run_dir/test.parquet"
printf 'Reproduction data saved to %s\n' "$run_dir"
