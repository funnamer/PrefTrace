"""Build the compact evidence index used by the single-product GRPO reward."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from build_native_sft import read_jsonl
from teacher_sft import evidence_indices, preference_turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def question_ids(path):
        rows = pq.read_table(path, columns=["extra_info"])["extra_info"].to_pylist()
        ids = {row["question_id"] for row in rows}
        if len(ids) != len(rows):
            raise ValueError(f"Duplicate question IDs in {path}")
        return ids

    train = question_ids(args.train)
    val = question_ids(args.val)
    if train & val:
        raise ValueError("Training and validation questions overlap.")
    ids = train | val
    index = {}
    for row in read_jsonl(args.references):
        question_id = row["question_id"]
        if question_id not in ids:
            continue
        if question_id in index:
            raise ValueError(f"Duplicate reference {question_id}")
        turns, support = preference_turns(row, None)
        support_indices = set().union(*support.values())
        index[question_id] = {
            "question": row["question"],
            "gold_indices": sorted(evidence_indices(row)),
            "support": [sorted(indices) for indices in support.values()],
            "user_notes": {str(i): turns[i]["content"].rstrip() for i in support_indices},
        }
    if missing := ids - index.keys():
        raise ValueError(f"Missing reference evidence for {len(missing)} questions.")
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(index, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Prepared reward evidence for {len(train)} train and {len(val)} validation questions.")


if __name__ == "__main__":
    main()
