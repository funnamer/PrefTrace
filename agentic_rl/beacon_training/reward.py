"""Score preference retrieval and product search with candidate verification.

BEACON uses observed tool results for two phases: memory and product.
The product phase credits search and candidate verification turns together.
"""

import asyncio
import json
import os
from pathlib import Path

from agentic_rl import grounded_reward
from agentic_rl.beacon_training.advantages import phase_rewards
from util.shopping_rules import MEMORY_TOOLS
from util.tool_results import decode_tool_result


def _product_match(question_id, product_id, question, features, product):
    cache_dir = Path(os.environ["GRPO_JUDGE_CACHE_DIR"]) / "beacon"
    decision, _ = grounded_reward._judge(question_id, product_id, question, features, product, cache_dir=cache_dir)
    if not decision["relevant"]:
        return 0.0
    return len(decision["matched"]) / len(features) if features else 1.0


def _view_match(question_id, reference_id, question, features, result):
    product_id = str(result["product_id"])
    if product_id == reference_id and not result.get("truncated"):
        return 1.0
    product = grounded_reward._catalog(product_id)
    if product is None:
        raise LookupError(f"Missing catalog product {product_id}")
    visible = {
        **product, "attributes": result["attributes"], "options": result.get("options", []),
    }
    return _product_match(question_id, product_id, question, features, visible)


async def _beacon_rewards(question_id, reference, evidence, observations):
    gamma = float(os.getenv("GRPO_BEACON_GAMMA", "0.95"))
    support = [set(indices) for indices in evidence["support"] if indices]
    notes = evidence["user_notes"]
    seen = set()
    searched = set()
    memory_turns, memory_progress, product_turns, views = [], [], [], []
    product_started = missing_view = False
    for turn, tool, content in observations:
        result = decode_tool_result(content) or {}
        if tool in MEMORY_TOOLS and not product_started and support:
            if "error" in result or not any(isinstance(result.get(key), list) for key in ("memories", "sessions")):
                continue
            if result.get("errors") and not result.get("sessions"):
                continue
            returned = list(result.get("memories", []))
            for session in result.get("sessions", []):
                returned.extend(session.get("turns", []))
            if result.get("truncated") and not returned:
                continue
            memory_turns.append(turn)
            seen.update(
                note["index"] for note in returned
                if note["role"] == "user" and note["content"].rstrip() == notes.get(str(note["index"]))
            )
            memory_progress.append((turn, sum(bool(seen & indices) for indices in support) / len(support)))
        elif tool == "product_search" and isinstance(result.get("products"), list):
            if result.get("truncated") and not result["products"]:
                continue
            product_started = True
            product_turns.append(turn)
            searched.update(str(product["product_id"]) for product in result["products"])
        elif tool == "product_view" and product_started:
            if "attributes" not in result:
                missing_view |= bool(searched)
            elif str(result.get("product_id")) in searched:
                product_turns.append(turn)
                views.append((turn, result))

    memory = phase_rewards(memory_turns, memory_progress, gamma)
    if not product_turns:
        return memory, []
    if not views:
        product = [] if missing_view else phase_rewards(product_turns, [(product_turns[-1], 0.0)], gamma)
        return memory, product
    reference_id = str(reference["product_id"])
    features = reference["wanted_features"]
    for index, (_, result) in enumerate(views):
        if str(result["product_id"]) == reference_id and not result.get("truncated"):
            # No later view can beat an observed full match.
            views = views[:index + 1]
            break
    # Score identical observations once. A later, more complete view can improve the match.
    unique_views = {json.dumps(result, sort_keys=True): result for _, result in views}
    scores = await asyncio.gather(*(
        asyncio.to_thread(_view_match, question_id, reference_id, evidence["question"], features, result)
        for result in unique_views.values()
    ), return_exceptions=True)
    by_observation = dict(zip(unique_views, scores, strict=True))
    product_progress = []
    for turn, result in views:
        value = by_observation[json.dumps(result, sort_keys=True)]
        if isinstance(value, Exception):
            # An unscored earlier view could change both the maximum and its first occurrence.
            return memory, []
        product_progress.append((turn, value))
        if value == 1.0:
            break
    attempted_views = views[:len(product_progress)]
    incomplete_view = any(result.get("truncated") for _, result in attempted_views)
    if (missing_view or incomplete_view) and max(value for _, value in product_progress) == 0.0:
        return memory, []
    return memory, phase_rewards(product_turns, product_progress, gamma)


async def compute_score(data_source, solution_str, ground_truth, extra_info):
    scores = await grounded_reward.compute_score(data_source, solution_str, ground_truth, extra_info)
    question_id = extra_info["question_id"]
    memory, product = await _beacon_rewards(
        question_id,
        json.loads(ground_truth),
        grounded_reward._references()[question_id],
        extra_info["beacon_observations"],
    )
    return {**scores, "beacon_phases": {"memory": memory, "product": product}}
