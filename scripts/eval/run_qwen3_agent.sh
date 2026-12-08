#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python="${AGENT_PYTHON:-$PWD/.venv/bin/python}"
model="${SHOPPING_MODEL:-qwen3-4b-instruct-2507}"
rollout_dir="${ROLLOUT_DIR:-data/preftrace/business}"
ref_file="${REF_FILE:-data/repro_official_single_product_one_stage/shopping_companion_s_cleaned_test.jsonl}"
index_dir="${PRODUCT_INDEX_DIR:-data/product_indexes}"
hyp_file="$rollout_dir/rollout_one_stage_${model//\//_}_native.jsonl"

"$python" src/experiment_data.py check-test --questions "$ref_file"
mkdir -p "$rollout_dir"
"$python" src/one_stage_agent.py --native --hyp_file "$hyp_file" --ref_file "$ref_file" \
    --model "$model" --threads "${ROLLOUT_THREADS:-5}" \
    --base_url "${AGENT_BASE_URL:-http://127.0.0.1:8000/v1}" --api_key "${AGENT_API_KEY:-None}"
"$python" doc/score_business_holdout.py --hyp-file "$hyp_file" --ref-file "$ref_file" --index-dir "$index_dir"
