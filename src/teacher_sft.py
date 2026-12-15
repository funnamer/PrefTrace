"""Prepare DeepSeek teacher questions and export verified Qwen3 trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from build_native_sft import (
    read_jsonl,
    tokenize_trajectory,
    training_rows_without_overlap,
    matches_preferences,
)
from one_stage_agent import training_tools
from mem.retriever import keyword_tokens
from prompt.agent import one_stage_prompt, teacher_prompt
from util.shopping_rules import RECOMMEND_PRODUCT, ProductEvidence
from util.tool_results import decode_tool_result
from util.trajectory import accepted_terminal_call, migrate_recorded_tool_call, recommendation_result_answer


MEMORY_INDEX = re.compile(r"\bIndex: (\d+)\]")
MEMORY_USER = re.compile(r"^\[(?:Date: [^\n]*?, )?Index: (\d+)\] user: ", re.MULTILINE)


def prepare(args):
    train = list(read_jsonl(args.reference_dir / "shopping_companion_s_cleaned_train.jsonl"))
    evaluation = list(read_jsonl(args.reference_dir / "shopping_companion_s_cleaned_test.jsonl"))
    eligible = training_rows_without_overlap(train, evaluation)
    if not 0 < args.pilot_size < len(eligible):
        raise ValueError("Pilot size must be smaller than the eligible training split.")
    random.Random(42).shuffle(eligible)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("pilot", eligible[:args.pilot_size]), ("remaining", eligible[args.pilot_size:])):
        with (args.output_dir / f"{name}.jsonl").open("w") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "source_training_questions": len(train),
        "excluded_evaluation_overlap": len(train) - len(eligible),
        "pilot_questions": args.pilot_size,
        "remaining_questions": len(eligible) - args.pilot_size,
    }
    (args.output_dir / "question_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def evidence_indices(row):
    result = {}
    index = 0
    for session_id, session in zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True):
        if session_id in row["answer_session_ids"]:
            result.update({i: session_id for i in range(index, index + len(session))})
        index += len(session)
    return result


def preference_turns(row, evidence_overrides):
    """Map each required preference to user turns that can support it."""
    turns = [
        message for session in row["haystack_sessions"] for message in session
    ]
    relevant = {index for index in evidence_indices(row) if turns[index]["role"] in ("user", "customer")}
    features = row["answer"]["wanted_features"]
    if evidence_overrides is not None:
        if set(evidence_overrides) != set(features) or any(
            not indices or any(type(index) is not int or index not in relevant for index in indices)
            for indices in evidence_overrides.values()
        ):
            raise ValueError(f"Invalid preference evidence for {row['question_id']}.")
        return turns, {feature: set(indices) for feature, indices in evidence_overrides.items()}
    # Legacy rows have session labels only. Match user text at the original value's specificity.
    supported = {}
    for feature in features:
        key, value = feature.split(": ", 1)
        phrase = key if value.casefold() == "yes" else feature if value.casefold() == "no" else value
        phrase = " ".join(keyword_tokens(phrase))
        supported[feature] = {
            index for index in relevant if phrase
            and f" {phrase} " in " " + " ".join(keyword_tokens(turns[index]["content"])) + " "
            and not re.search(r"\b(?:does not matter|don.t care|not important)\b",
                              turns[index]["content"], re.IGNORECASE)
        }
    return turns, supported


def visible_user_turns(observation, turns, eligible):
    result = decode_tool_result(observation)
    if result is not None:
        notes = result.get("memories", [])
        for session in result.get("sessions", []):
            notes = [*notes, *session.get("turns", [])]
            if "content" in session:
                yield from visible_user_turns(session["content"], turns, eligible)
        for note in notes:
            index = note["index"]
            if index in eligible and note["role"] == "user" and note["content"].rstrip() == turns[index]["content"].rstrip():
                yield index
        if "content" in result:
            yield from visible_user_turns(result["content"], turns, eligible)
        return
    for match in MEMORY_USER.finditer(observation):
        index = int(match[1])
        if index in eligible:
            content = turns[index]["content"].rstrip()
            after_label = observation[match.end():]
            if content and (after_label == content or after_label.startswith(content + "\n")):
                yield index


def accepted_messages(trace, row, lookup_product, validators, evidence_overrides=None):
    final = trace[-1]
    terminal = accepted_terminal_call(final)
    if terminal is None or terminal["name"] != RECOMMEND_PRODUCT:
        return None, "missing_accepted_recommendation_tool"
    recommendation = terminal["arguments"]
    if not validators[RECOMMEND_PRODUCT].is_valid(recommendation):
        return None, "invalid_tool_arguments"
    target = recommendation["product_id"]

    question = {"role": "user", "content": f'Current Date: {row["question_date"]}\n{row["question"]}'}
    system = {"role": "system", "content": one_stage_prompt}
    messages = final["prompt"]
    if messages[:2] != [{"role": "system", "content": teacher_prompt}, question]:
        return None, "unexpected_prompt"

    reference = row["answer"]
    expected_features = [tuple(feature.split(": ", 1)) for feature in reference["wanted_features"]]
    evidence = evidence_indices(row)
    turns, support = preference_turns(row, evidence_overrides)
    evidence_turns = set().union(*support.values())
    pending = {}
    seen_ids = set()
    retrieved_indices = set()
    visible_preferences = set()
    searched_memory = False
    product_evidence = ProductEvidence()
    formatted = [system, question]
    for message in messages[2:]:
        if message["role"] == "assistant":
            if pending or not message.get("tool_calls"):
                return None, "missing_tool_response"
            if len(message["tool_calls"]) != 1:
                return None, "multiple_tool_calls_in_turn"
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                name = function["name"]
                if name == "product_search" and (
                    not searched_memory or not any(indices & visible_preferences for indices in support.values())
                ):
                    return None, "product_search_before_memory_evidence"
                try:
                    arguments = json.loads(function["arguments"])
                except (TypeError, ValueError):
                    return None, "invalid_tool_arguments"
                name, arguments = migrate_recorded_tool_call(name, arguments)
                call_id = call["id"]
                if name not in validators or not validators[name].is_valid(arguments) or call_id in seen_ids:
                    return None, "invalid_tool_arguments"
                seen_ids.add(call_id)
                pending[call_id] = (name, arguments)
                calls.append({"type": "function", "function": {"name": name, "arguments": arguments}})
            formatted.append({
                "role": "assistant",
                "content": "",
                "tool_calls": calls,
            })
        elif message["role"] == "tool":
            call = pending.pop(message.get("tool_call_id"), None)
            if call is None:
                return None, "unexpected_tool_response"
            name, arguments = call
            observation = message["content"]
            if name in {"mem_semantic_search", "mem_keyword_search"}:
                result = decode_tool_result(observation)
                if result is None:
                    retrieved_indices.update(map(int, MEMORY_INDEX.findall(observation)))
                else:
                    retrieved_indices.update(note["index"] for note in result.get("memories", []))
                    retrieved_indices.update(result.get("indices", []))
                searched_memory = True
                visible_preferences.update(visible_user_turns(observation, turns, evidence_turns))
            elif name == "mem_view":
                requested_index = arguments["index"]
                if requested_index in retrieved_indices and requested_index in evidence:
                    session = evidence[requested_index]
                    visible_preferences.update(
                        index for index in visible_user_turns(observation, turns, evidence_turns)
                        if evidence[index] == session
                    )
            product_evidence.observe(name, observation)
            formatted.append({"role": "tool", "content": observation})
        else:
            return None, "unexpected_message_role"

    if pending or target not in product_evidence.viewed:
        return None, "missing_grounded_tool_path"
    accepted, output = product_evidence.recommend_product(**recommendation)
    if not accepted or recommendation_result_answer(final.get("terminal_tool_response") or "") != recommendation_result_answer(output):
        return None, "invalid_recommendation"
    if not support or any(not indices & visible_preferences for indices in support.values()):
        return None, "missing_required_preference_evidence"

    # Start with the benchmark reference for the pilot. Alternatives require
    # verifying product type as well as catalog attributes.
    if target != reference["product_id"]:
        return None, "alternative_product_requires_review"
    product = lookup_product(target)
    if not product or not expected_features or not matches_preferences(product, expected_features):
        return None, "catalog_preference_mismatch"

    formatted.append({
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": RECOMMEND_PRODUCT, "arguments": recommendation}}],
    })
    return formatted, None


def export(args):
    import os
    from datasets import Dataset, DatasetDict
    from jsonschema import Draft7Validator
    from transformers import AutoTokenizer

    # Pyserini imports an optional API client even for local Lucene lookups.
    os.environ.setdefault("OPENAI_API_KEY", "offline-lucene")
    import serve_product
    from pyserini.search.lucene import LuceneSearcher

    question_files = [args.question_file] if args.question_file else [
        args.question_dir / f"{split}.jsonl" for split in ("pilot", "remaining")
    ]
    refs = {row["question_id"]: row for file in question_files for row in read_jsonl(file)}
    evidence = json.loads(args.preference_evidence.read_text()) if args.preference_evidence else {}
    if args.preference_evidence and set(evidence) != set(refs):
        raise ValueError("Preference evidence must cover exactly the exported questions.")
    tools = training_tools()
    validators = {
        tool["function"]["name"]: Draft7Validator(tool["function"]["parameters"]) for tool in tools
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    serve_product.searcher = LuceneSearcher(str(args.product_index))
    examples = []
    trajectories = []
    seen = set()
    accepted_ids = set()
    outcomes = {}
    raw_attempts = Counter()
    tool_calls = Counter()
    trajectories_with_repeated_search = 0
    for path in args.rollout:
        for trace in read_jsonl(path):
            if not trace:
                raw_attempts["empty_trace"] += 1
                continue
            if trace[-1].get("completion_failed"):
                raw_attempts["completion_failed"] += 1
                continue
            question_id = trace[0]["extra_info"]["question_id"]
            if question_id not in refs:
                raise ValueError(f"Rollout contains a question outside the approved training set: {question_id}")
            seen.add(question_id)
            if question_id in accepted_ids:
                raw_attempts["already_accepted"] += 1
                continue
            messages, reason = accepted_messages(
                trace, refs[question_id], serve_product._fetch_product_details, validators, evidence.get(question_id)
            )
            example = None if reason else tokenize_trajectory(messages, tokenizer, tools, args.cutoff)
            if example is None:
                outcome = reason or "context_too_long"
            else:
                outcome = "accepted"
                accepted_ids.add(question_id)
                examples.append(example)
                trajectories.append({"question_id": question_id, "messages": messages})
                tools_used = Counter(
                    call["function"]["name"] for message in messages for call in message.get("tool_calls", [])
                )
                tool_calls.update(tools_used)
                memory_searches = tools_used["mem_semantic_search"] + tools_used["mem_keyword_search"]
                if tools_used["product_search"] > 1 or memory_searches > 1:
                    trajectories_with_repeated_search += 1
            outcomes[question_id] = outcome
            raw_attempts[outcome] += 1

    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "training_prompt": one_stage_prompt,
        "loss_fields": ["tool_calls", "assistant_eot"],
        "terminal_action": RECOMMEND_PRODUCT,
        "questions_with_trace": len(seen),
        "accepted_trajectories": len(examples),
        "question_outcomes": dict(Counter(outcomes.values())),
        "attempt_outcomes": dict(raw_attempts),
        "accepted_tool_calls": dict(tool_calls),
        "trajectories_with_repeated_search": trajectories_with_repeated_search,
        "max_context_tokens": max((len(example["input_ids"]) for example in examples), default=0),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "question_outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    if examples:
        with (args.output_dir / "trajectories.jsonl").open("w") as output:
            for trajectory in trajectories:
                output.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
        DatasetDict(train=Dataset.from_list(examples)).save_to_disk(str(args.output_dir / "tokenized"))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--reference-dir", type=Path, required=True)
    preparation.add_argument("--output-dir", type=Path, required=True)
    preparation.add_argument("--pilot-size", type=int, default=40)
    preparation.set_defaults(command=prepare)
    exporter = commands.add_parser("export")
    source = exporter.add_mutually_exclusive_group(required=True)
    source.add_argument("--question-dir", type=Path)
    source.add_argument("--question-file", type=Path)
    exporter.add_argument("--preference-evidence", type=Path)
    exporter.add_argument("--rollout", type=Path, action="append", required=True)
    exporter.add_argument("--output-dir", type=Path, required=True)
    exporter.add_argument("--product-index", type=Path, default=Path("data/product_indexes"))
    exporter.add_argument("--model", default="models/Qwen3-1.7B")
    exporter.add_argument("--cutoff", type=int, default=16384)
    exporter.set_defaults(command=export)
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
