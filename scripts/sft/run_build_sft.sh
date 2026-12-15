#!/bin/bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1

rollout_dir="${ROLLOUT_DIR:-data}"
model="${SHOPPING_MODEL:-deepseek-flash}"
default_rs_files="$rollout_dir/reject_sample_one_stage_${model//\//_}_native_train.jsonl"
rs_files="${RS_FILES:-$default_rs_files}"
sft_file="${SFT_FILE:-data/sft_data.json}"

exec python src/build_sft.py --rs_files "$rs_files" --sft_file "$sft_file" "$@"
