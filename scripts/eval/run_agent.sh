#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python="${AGENT_PYTHON:-$PWD/.venv/bin/python}"

export SHOPPING_MODEL="${SHOPPING_MODEL:-deepseek-flash}"
index_dir="${PRODUCT_INDEX_DIR:-data/product_indexes}"
threads="${ROLLOUT_THREADS:-5}"
ref_file="${REF_FILE:-data/repro_official_single_product_one_stage/shopping_companion_s_cleaned_test.jsonl}"
rollout_dir="${ROLLOUT_DIR:-data/preftrace/business}"

if [[ ! -s "$ref_file" ]]; then
    printf 'Reference data is missing or empty: %s\n' "$ref_file" >&2
    exit 1
fi

if [[ "${BUSINESS_TEST:-1}" == 1 ]]; then
    "$python" src/experiment_data.py check-test --questions "$ref_file"
fi

mkdir -p logs "$rollout_dir"
output_name="rollout_one_stage_${SHOPPING_MODEL//\//_}_native"
hyp_file="$rollout_dir/$output_name.jsonl"
printf 'Running single-stage agent with %s\n' "$SHOPPING_MODEL"
if ! "$python" src/one_stage_agent.py --native --hyp_file "$hyp_file" --ref_file "$ref_file" \
    --model "$SHOPPING_MODEL" --threads "$threads" > "logs/$output_name" 2>&1 || [[ ! -s "$hyp_file" ]]; then
    printf 'Rollout failed or produced no output: %s\n' "$hyp_file" >&2
    exit 1
fi

printf 'Evaluating %s\n' "$hyp_file"
if [[ "${BUSINESS_TEST:-1}" == 1 ]]; then
    "$python" doc/score_business_holdout.py --hyp-file "$hyp_file" --ref-file "$ref_file" \
        --index-dir "$index_dir"
else
    "$python" src/evaluate.py --hyp_file "$hyp_file" --ref_file "$ref_file" \
        --index_dir "$index_dir" --max_workers 100 --debug True
fi
