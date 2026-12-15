import argparse
import json
import os
import hashlib
from typing import List, Dict, Any
import random
import pandas as pd


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt.agent import one_stage_prompt


def build_example(example: Dict[str, Any], idx: int, split: str) -> Dict[str, Any]:
    question_type = example["question_type"]
    if question_type != "single_product":
        raise ValueError(f"Expected a Single Product question, got {question_type!r}.")

    question_id = example["question_id"]
    session_ids = example["haystack_session_ids"]
    conversation_id = hashlib.md5(",".join(session_ids).encode()).hexdigest()
    question = f"Current Date: {example['question_date']}\n{example['question']}"
    answer = example["answer"]
    memory_args = {"question_id": question_id, "conversation_id": conversation_id}
    product_args = {"question_id": question_id}
    tools_kwargs = {
        "mem_semantic_search": {"create_kwargs": memory_args},
        "mem_keyword_search": {"create_kwargs": memory_args},
        "mem_view": {"create_kwargs": memory_args},
        "mem_summarize_by_date": {"create_kwargs": memory_args},
        "product_search": {"create_kwargs": product_args},
        "product_view": {"create_kwargs": product_args},
    }
    return {
        "data_source": "shopping_companion",
        "agent_name": "tool_agent",
        "prompt": [
            {"role": "system", "content": one_stage_prompt},
            {"role": "user", "content": question},
        ],
        "ability": "one_stage",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False),
        },
        "extra_info": {
            "split": split,
            "index": idx,
            "ability": "one_stage",
            "question_id": question_id,
            "question_type": question_type,
            "question": question,
            "conversation_id": conversation_id,
            "need_tools_kwargs": True,
            "tools_kwargs": tools_kwargs,
        },
    }


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load data from JSONL file."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_dataset(examples: List[Dict[str, Any]], output_dir: str, split_name: str):
    """Save as JSON and Parquet"""
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{split_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    print(f"Saved {split_name} JSON: {json_path}")

   
    try:
        df = pd.DataFrame(examples)
        parquet_path = os.path.join(output_dir, f"{split_name}.parquet")
        df.to_parquet(parquet_path, engine='pyarrow', index=False)
        print(f"Saved {split_name} Parquet: {parquet_path}")
    except Exception as e:
        print(f"Error saving Parquet: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Prepare single-stage Single Product GRPO prompts.")
    parser.add_argument("--input_jsonl", required=True, help="Path to input JSONL file.")
    parser.add_argument("--output_dir", default="./preprocessed_data", help="Output directory for processed data.")
    parser.add_argument("--split_name", required=True, help="Split name (e.g., 'train', 'test').")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducible shuffle.")
    parser.add_argument("--hdfs_dir", default=None, help="Optional HDFS directory to copy results to.")

    args = parser.parse_args()

    # Load raw data from JSONL
    raw_data = load_jsonl(args.input_jsonl)
    print(f"Loaded {len(raw_data)} examples from {args.input_jsonl}")

    all_examples = [build_example(ex, idx, args.split_name) for idx, ex in enumerate(raw_data)]
    print(f"Prepared {len(all_examples)} single-stage prompts.")

    # Shuffle all_examples
    random.seed(args.random_seed)
    random.shuffle(all_examples)
    print(f"Shuffled {len(all_examples)} examples with random seed: {args.random_seed}")


    # Save locally
    print("\nSaving dataset...")
    save_dataset(all_examples, args.output_dir, args.split_name)

    # Optional: upload to HDFS
    if args.hdfs_dir:
        try:
            from verl.utils.hdfs_io import copy, makedirs
            print(f"\nUploading to HDFS: {args.hdfs_dir}")
            makedirs(args.hdfs_dir)
            copy(src=args.output_dir, dst=args.hdfs_dir)
            print(f"Copied results to HDFS: {args.hdfs_dir}")
        except ImportError:
            print("Warning: HDFS utilities not available. Skipping HDFS upload.")

    print("\nPreprocessing completed!")


if __name__ == "__main__":
    main()
