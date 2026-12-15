"""Filter teacher trajectories and export action-only SFT labels."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict
from jsonschema import Draft7Validator
from openai import OpenAI
from transformers import AutoTokenizer

from build_native_sft import read_jsonl
from one_stage_agent import training_tools
from prompt.agent import one_stage_prompt, training_prompt_messages
from teacher_sft import accepted_messages, evidence_indices, visible_user_turns
from util.trajectory import accepted_terminal_call, invalid_tool_turns, migrate_recorded_tool_call


CUTOFF = 24576
MEMORY_TOOLS = {"mem_semantic_search", "mem_keyword_search", "mem_view", "mem_summarize_by_date"}


def evidence_before_search(trace, reference):
    indices = evidence_indices(reference)
    user_turns = [message for session in reference["haystack_sessions"] for message in session]
    observations = {
        message["tool_call_id"]: message["content"]
        for message in trace[-1]["prompt"] if message["role"] == "tool"
    }
    evidence = []
    memory_calls = 0
    for step in trace:
        calls = step["assistant_message"].get("tool_calls", [])
        if any(call["function"]["name"] == "product_search" for call in calls):
            return step["extra_info"]["cur_steps"], memory_calls, evidence
        for call in calls:
            name = call["function"]["name"]
            if name not in MEMORY_TOOLS:
                continue
            memory_calls += 1
            for index in visible_user_turns(observations.get(call["id"], ""), user_turns, indices):
                evidence.append({"step": step["extra_info"]["cur_steps"], "tool": name,
                                 "memory_index": index, "session_id": indices[index]})
    return None, memory_calls, []


def encode(trace, tokenizer, tools, validators):
    """Render native calls with empty assistant text and supervise only those calls and turn ends."""
    final = trace[-1]
    messages = []
    for message in [*training_prompt_messages(final["prompt"]), final["assistant_message"]]:
        if message["role"] != "assistant":
            messages.append({key: message[key] for key in ("role", "content")})
            continue
        call, = message["tool_calls"]
        function = call["function"]
        name, arguments = migrate_recorded_tool_call(function["name"], json.loads(function["arguments"]))
        validators[name].validate(arguments)
        messages.append({
            "role": "assistant", "content": "", "reasoning_content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
        })

    def render(prefix):
        return tokenizer.apply_chat_template(
            prefix, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )

    text = render(messages)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    length = len(encoded.input_ids)
    if length > CUTOFF:
        return None, length

    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = render(messages[:index]) + "<|im_start|>assistant\n"
        if not text.startswith(prefix):
            raise ValueError("Assistant turn does not follow its rendered prompt.")
        start = len(prefix)
        empty_think = "<think>\n\n</think>\n\n"
        if text.startswith(empty_think, start):
            start += len(empty_think)
        end = text.index("<|im_end|>", start) + len("<|im_end|>")
        if not text[start:end].lstrip().startswith("<tool_call>"):
            raise ValueError("Assistant turn is missing its rendered tool call.")
        spans.append((start, end))

    starts = [start for start, _ in spans]
    labels = []
    for token, (_, end) in zip(encoded.input_ids, encoded.offset_mapping, strict=True):
        span = bisect_right(starts, end - 1) - 1
        labels.append(token if span >= 0 and end <= spans[span][1] else -100)
    if labels.count(tokenizer.eos_token_id) != len(spans):
        raise ValueError("Each assistant turn must supervise exactly one end-of-turn token.")
    return {"input_ids": encoded.input_ids, "attention_mask": encoded.attention_mask, "labels": labels}, length


def judge_alternatives(groups, references, lookup_product, prompt, log):
    results = {}
    if log.is_file():
        results.update({(row["question_id"], row["product_id"]): row for row in read_jsonl(log)})
    pending = [key for key in groups if key not in results]
    if not pending:
        return results

    key = os.getenv("DEEPSEEK_API_KEY") or os.environ["OPENAI_API_KEY"]
    base_url = os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com"
    client = OpenAI(api_key=key, base_url=base_url, timeout=60, max_retries=4)
    template, separator, rubric = prompt.partition("\nFor SFT product acceptance")
    if not separator:
        raise ValueError("The archived product judge rubric is missing.")
    jobs = {}
    for qid, pid in pending:
        product = lookup_product(pid)
        jobs[qid, pid] = {field: product.get(field) for field in ("product_name", "category", "attributes", "options")}

    def evaluate(key):
        qid, pid = key
        wanted = references[qid]["answer"]["wanted_features"]
        product = jobs[key]
        request = template.format(user_query=references[qid]["question"],
                                  wanted_features="\n".join(f"- {feature}" for feature in wanted),
                                  recommended_product=json.dumps(product, ensure_ascii=False)) + separator + rubric
        for _ in range(3):
            response = client.chat.completions.create(
                model="deepseek-flash", messages=[{"role": "user", "content": request}],
                response_format={"type": "json_object"}, max_tokens=2560, reasoning_effort="low",
            )
            choice = response.choices[0]
            try:
                result = json.loads(choice.message.content)
                verdict, intent, features, option = (
                    result["verdict"], result["intent_match"], result["features"], result["selected_option_index"]
                )
                valid = (
                    choice.finish_reason == "stop" and verdict in {"yes", "no"} and type(intent) is bool
                    and isinstance(result["reason"], str)
                    and (option is None or type(option) is int and 1 <= option <= len(product["options"] or []))
                    and Counter(value["feature"] for value in features) == Counter(wanted)
                    and all(value["status"] in {"match", "missing", "unclear"} and value["evidence"].strip()
                            for value in features)
                    and (verdict == "yes") == (intent and all(value["status"] == "match" for value in features))
                )
            except (TypeError, KeyError, ValueError, AttributeError):
                valid = False
            if valid:
                return key, result | {"question_id": qid, "product_id": pid, "attempts": groups[key]}
        return key, {
            "question_id": qid, "product_id": pid, "attempts": groups[key], "verdict": "error",
            "reason": "Judge response did not meet the archived verdict schema after three attempts.",
        }

    with log.open("a", encoding="utf-8", buffering=1) as stream, ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(evaluate, key) for key in pending]
        for future in as_completed(futures):
            key, result = future.result()
            results[key] = result
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-prompt", type=Path, required=True)
    parser.add_argument("--product-index", default="data/product_indexes")
    parser.add_argument("--model", default="models/Qwen3-1.7B")
    args = parser.parse_args()
    if (args.output / "tokenized").exists():
        raise SystemExit(f"Dataset already exists in {args.output}.")

    # Pyserini initializes an optional OpenAI client, even for local lookups.
    os.environ.setdefault("OPENAI_API_KEY", "offline-lucene")
    import serve_product
    from pyserini.search.lucene import LuceneSearcher

    serve_product.searcher = LuceneSearcher(args.product_index)

    def catalog(product_id):
        doc = serve_product.searcher.doc(product_id)
        if doc is None:
            raise ValueError(f"Missing catalog product {product_id}.")
        return json.loads(doc.raw())["product"]

    references = {row["question_id"]: row for row in read_jsonl(args.questions)}
    tools = training_tools()
    validators = {tool["function"]["name"]: Draft7Validator(tool["function"]["parameters"]) for tool in tools}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    candidates = defaultdict(list)
    terminal_rollouts = []
    for attempt, path in enumerate(args.rollouts, 1):
        seen = set()
        for line, trace in enumerate(read_jsonl(path), 1):
            if not trace or trace[-1].get("completion_failed"):
                continue
            qid = trace[0]["extra_info"]["question_id"]
            if qid in seen:
                raise ValueError(f"Duplicate question {qid} in {path}.")
            seen.add(qid)
            reference = references[qid]
            if invalid_tool_turns(trace, tools):
                continue
            terminal = accepted_terminal_call(trace[-1])
            if not terminal or terminal["name"] != "recommend_product":
                continue
            product_id = terminal["arguments"]["product_id"]
            first_search, memory_calls, evidence = evidence_before_search(trace, reference)
            if not evidence:
                continue
            _, rejection = accepted_messages(trace, reference, serve_product._fetch_product_details, validators)
            if rejection == "alternative_product_requires_review":
                candidates[qid, product_id].append(attempt)
            elif rejection:
                continue
            terminal_rollouts.append((attempt, line, qid, product_id, trace, first_search, memory_calls, evidence))
        if seen != references.keys():
            raise ValueError(f"{path}: only {len(seen)}/{len(references)} questions are ready for export.")

    groups = candidates
    print(f"Reviewing {len(groups)} alternative question/product pairs.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    judgments = judge_alternatives(groups, references, catalog, args.judge_prompt.read_text(),
                                  args.output / "product_judgments.jsonl")
    judge_counts = Counter(judgments[key]["verdict"] for key in groups)
    print(f"Alternative product verdicts: {dict(judge_counts)}", flush=True)

    accepted = []
    excluded = []
    audits = []
    for attempt, line, qid, product_id, trace, first_search, memory_calls, evidence in terminal_rollouts:
        reference = references[qid]
        if product_id == str(reference["answer"]["product_id"]):
            verdict = "reference_match"
        elif (qid, product_id) in groups and attempt in groups[qid, product_id] and judgments[qid, product_id]["verdict"] == "yes":
            verdict = "deepseek_yes"
        else:
            continue
        meta = {"question_id": qid, "attempt": f"attempt_{attempt}", "source_line": str(line),
                "product_id": product_id, "product_verdict": verdict}
        audits.append(meta | {"step_count": len(trace), "first_product_search_step": first_search,
                              "memory_calls_before_product_search": memory_calls,
                              "memory_evidence_verdict": "pass", "matching_evidence": json.dumps(evidence, ensure_ascii=False),
                              "answer_session_ids": json.dumps(reference["answer_session_ids"], ensure_ascii=False)})
        example, length = encode(trace, tokenizer, tools, validators)
        if example is None:
            excluded.append(meta | {"tokens": length})
        else:
            accepted.append((example, meta | {"tokens": length}))

    random.Random(42).shuffle(accepted)
    rows = [row for _, row in accepted]
    examples = [sample for sample, _ in accepted]
    with (args.output / "memory_evidence.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        if audits:
            writer = csv.DictWriter(stream, fieldnames=list(audits[0]))
            writer.writeheader()
            writer.writerows(audits)
    summary = {
        "training_prompt": one_stage_prompt,
        "teacher_questions": len(references), "rollouts_per_question": len(args.rollouts),
        "sampled_trajectories": len(references) * len(args.rollouts),
        "accepted_trajectories": len(rows), "questions": len({row["question_id"] for row in rows}),
        "terminal_action": "recommend_product", "cutoff": CUTOFF, "max_tokens": max((row["tokens"] for row in rows), default=0),
        "loss_fields": ["tool_calls", "assistant_eot"], "thinking": False, "model": args.model, "seed": 42,
        "excluded_for_length": len(excluded),
        "supervised_tokens": sum(sum(label != -100 for label in example["labels"]) for example in examples),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "source_manifest.json").write_text(json.dumps({"train": rows, "excluded_for_length": excluded}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not examples:
        raise SystemExit("No teacher trajectories passed action-only SFT filtering.")
    with TemporaryDirectory(dir=args.output) as workspace:
        destination = Path(workspace) / "tokenized"
        DatasetDict(train=Dataset.from_list(examples)).save_to_disk(str(destination))
        destination.rename(args.output / "tokenized")


if __name__ == "__main__":
    main()
