"""Score native rollouts against the 100-question PrefTrace business test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_rl.grounded_reward import _catalog, _judge, _tool_schemas
from experiment_data import TEST_QUESTIONS, TEST_SIZE, questions_by_id
from util.shopping_rules import RECOMMEND_PRODUCT
from util.trajectory import (
    accepted_terminal_call, invalid_tool_turns, recommendation_result_answer, single_product_id,
)


def load_rollouts(path, expected_ids):
    rollouts = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, list):
                trace = row
                if not trace or trace[-1].get("completion_failed"):
                    continue
                question_id = trace[0]["extra_info"]["question_id"]
            else:
                question_id, trace = row["question_id"], row["trace"]
                if trace and trace[-1].get("completion_failed"):
                    continue
            if question_id not in expected_ids or question_id in rollouts:
                raise ValueError(f"{path}: unexpected or duplicate rollout for {question_id}.")
            rollouts[question_id] = trace
    missing = expected_ids - rollouts.keys()
    if missing:
        raise ValueError(f"{path}: missing completed rollouts for {len(missing)} of {len(expected_ids)} test questions.")
    return rollouts


def score_rollout(question_id, reference, trace, tools, cache_dir):
    blocked = invalid_tool_turns(trace, tools)
    terminal = accepted_terminal_call(trace[-1]) if trace and not blocked else None
    product_id = terminal["arguments"]["product_id"] if terminal and terminal["name"] == RECOMMEND_PRODUCT else None
    if product_id is not None:
        recorded_answer = recommendation_result_answer(trace[-1].get("terminal_tool_response"))
        if single_product_id(recorded_answer) != product_id:
            raise ValueError(f"{question_id}: tool response disagrees with the accepted recommendation.")
    answer = reference["answer"]
    passed = product_id is not None and product_id == str(answer["product_id"])
    if product_id is not None and not passed:
        product = _catalog(product_id)
        if product is not None:
            features = answer["wanted_features"]
            decision, _ = _judge(question_id, product_id, reference["question"], features, product, cache_dir=cache_dir)
            passed = decision["relevant"] and len(decision["matched"]) == len(features)
    return {
        "question_id": question_id,
        "passed": passed,
        "steps": len(trace),
        "blocked_steps": blocked,
        "product_id": product_id,
    }


def summarize(rows):
    """Report pass rate and mean steps across all questions, plus mean steps on passes."""
    passed = [row["steps"] for row in rows if row["passed"]]
    return {
        "questions": len(rows),
        "passed": len(passed),
        "pass_rate": len(passed) / len(rows),
        "mean_steps": mean(row["steps"] for row in rows),
        "mean_steps_passed": mean(passed) if passed else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-file", type=Path, default=TEST_QUESTIONS)
    parser.add_argument("--hyp-file", type=Path, required=True)
    parser.add_argument("--index-dir", default="data/product_indexes")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    references = questions_by_id(args.ref_file, TEST_SIZE)
    rollouts = load_rollouts(args.hyp_file, references.keys())
    tools = _tool_schemas()
    os.environ["PRODUCT_INDEX_DIR"] = args.index_dir
    if key := os.getenv("DEEPSEEK_API_KEY"):
        os.environ["OPENAI_API_KEY"] = key
        os.environ["OPENAI_BASE_URL"] = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    cache_dir = Path(os.getenv("GRPO_JUDGE_CACHE_DIR", "data/preftrace/business_judge_cache")).resolve()

    def evaluate(question_id):
        return score_rollout(question_id, references[question_id], rollouts[question_id], tools, cache_dir)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(evaluate, references))
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
