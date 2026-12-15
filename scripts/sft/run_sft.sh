#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

model="$(realpath -e "${BASE_MODEL:-models/Qwen3-1.7B}")"
if [[ -z "${SFT_TOKENIZED_DIR:-}" && -z "${SFT_FILE:-}" ]]; then
    SFT_TOKENIZED_DIR=data/preftrace/sft/tokenized
fi
if [[ -n "${SFT_TOKENIZED_DIR:-}" ]]; then
    if [[ ! -s "$SFT_TOKENIZED_DIR/dataset_dict.json" ]]; then
        printf 'Action-only teacher dataset not found: %s. Run scripts/sft/run_teacher_sft.sh or set SFT_TOKENIZED_DIR.\n' "$SFT_TOKENIZED_DIR" >&2
        exit 1
    fi
    tokenized_dir="$(realpath -e "$SFT_TOKENIZED_DIR")"
    test -s "$tokenized_dir/dataset_dict.json"
    data_dir="$(dirname -- "$tokenized_dir")"
    if [[ ! -f "$data_dir/summary.json" ]]; then
        printf 'Missing SFT prompt metadata. Re-export teacher traces with the current prompt.\n' >&2
        exit 1
    fi
    python3 - "$data_dir/summary.json" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from prompt.agent import one_stage_prompt

summary = json.loads(Path(sys.argv[1]).read_text())
if summary.get("training_prompt") != one_stage_prompt:
    sys.exit("SFT prompt changed or unknown. Re-export the recorded teacher traces before training.")
project_export = "accepted_trajectories" in summary or "demonstration_source" in summary
if project_export and (
    summary.get("terminal_action") != "recommend_product"
    or set(summary.get("loss_fields", ())) != {"tool_calls", "assistant_eot"}
):
    sys.exit("Export an action-only tokenized dataset with recommend_product actions.")
PY
else
    data_file="$(realpath -e "${SFT_FILE:-data/repro_flash_single_product_one_stage/sft.json}")"
    test -s "$data_file"
    data_dir="$(dirname -- "$data_file")"
fi
output_dir="$(realpath -m "${SFT_OUTPUT_DIR:-$data_dir/checkpoints/sft_action_only_terminal/$(basename -- "$model")}")"
model_type="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_type"])' "$model/config.json")"
case "$model_type" in
    qwen3_5)
        template=qwen3_5
        default_factory="$PWD/.cache/sft-qwen35-env/bin/llamafactory-cli"
        ;;
    qwen3)
        template=qwen3
        default_factory="$PWD/.cache/sft-env311/bin/llamafactory-cli"
        ;;
    *)
        printf 'Unsupported SFT model type: %s\n' "$model_type" >&2
        exit 1
        ;;
esac
factory="${LLAMAFACTORY_CLI:-$default_factory}"

if [[ -n "${tokenized_dir:-}" ]]; then
    # The training argument parser requires a dataset name. The loader uses
    # the pretokenized dataset directly when its on-disk split is present.
    data_args=(--tokenized_path "$tokenized_dir")
else
    mkdir -p "$output_dir/dataset"
    if python3 - "$data_file" "$output_dir/dataset/training.json" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from prompt.agent import one_stage_prompt, teacher_prompt

source, destination = map(Path, sys.argv[1:])
with source.open() as data:
    examples = [json.loads(line) for line in data if line.strip()] if source.suffix == ".jsonl" else json.load(data)
if not examples or not {"messages", "tools", "system"} <= examples[0].keys():
    sys.exit(3)
tools = {tool["function"]["name"] for tool in json.loads(examples[0]["tools"])}
if "recommend_product" not in tools or not all(
    row.get("messages") and row["messages"][-1]["role"] == "function" for row in examples
):
    sys.exit(3)
rewrite = any(row.get("system") != one_stage_prompt for row in examples)
for row in examples:
    if row.get("system") not in (teacher_prompt, one_stage_prompt):
        print("Unknown shopping prompt in SFT data.", file=sys.stderr)
        sys.exit(2)
    row["system"] = one_stage_prompt
if destination.resolve() != source.resolve():
    destination.write_text(json.dumps(examples, ensure_ascii=False))
elif rewrite:
    sys.exit("Use a separate output directory to preserve the original SFT data.")
PY
    then
        data_file="$output_dir/dataset/training.json"
    else
        [[ $? == 3 ]] || exit 2
        rollout_model="${SHOPPING_MODEL:-deepseek-flash}"
        rollout_source="${RS_FILES:-$data_dir/train/reject_sample_one_stage_${rollout_model//\//_}_native_train.jsonl}"
        data_file="$output_dir/dataset/action_only.json"
        "${SFT_DATA_PYTHON:-$PWD/.venv/bin/python}" src/build_sft.py \
            --rs_files "$rollout_source" --sft_file "$data_file" --cutoff_len "${SFT_CUTOFF_LEN:-16384}"
    fi
    python3 - "$data_file" "$output_dir/dataset/dataset_info.json" <<'PY'
import json
import os
import sys
from pathlib import Path

data_file, registry = map(Path, sys.argv[1:])
dataset = {
    "shopping_companion": {
        "file_name": os.path.relpath(data_file, registry.parent),
        "formatting": "sharegpt",
        "columns": {
            "system": "system",
            "messages": "messages",
            "tools": "tools",
        },
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
            "function_tag": "function",
            "observation_tag": "observation",
        },
    }
}
registry.write_text(json.dumps(dataset, indent=2) + "\n")
PY
    data_args=(--dataset_dir "$output_dir/dataset" --mask_history true)
fi

if [[ ! -s "$output_dir/adapter/train_results.json" || ! -s "$output_dir/adapter/adapter_model.safetensors" ]]; then
    "$factory" train \
        --model_name_or_path "$model" --stage sft --do_train true \
        --dataset shopping_companion "${data_args[@]}" --template "$template" --enable_thinking false \
        --finetuning_type lora --lora_rank 64 --lora_target q_proj,k_proj,v_proj,o_proj \
        --cutoff_len "${SFT_CUTOFF_LEN:-16384}" --bf16 true \
        --per_device_train_batch_size "${SFT_BATCH_SIZE:-1}" \
        --gradient_accumulation_steps "${SFT_ACCUMULATION_STEPS:-4}" \
        --learning_rate 5e-5 --lr_scheduler_type cosine --num_train_epochs 3 \
        --logging_steps 1 --save_strategy epoch --report_to none \
        --output_dir "$output_dir/adapter" "$@"
fi

test -s "$output_dir/adapter/adapter_config.json"
"$factory" export \
    --model_name_or_path "$model" --adapter_name_or_path "$output_dir/adapter" \
    --template "$template" --finetuning_type lora --export_dir "$output_dir/merged" \
    --export_device cpu --export_size 4
test -s "$output_dir/merged/config.json"
touch "$output_dir/merged/.export_complete"
