"""Build verified, scripted Qwen3 SFT demonstrations from the train split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
import os
from pathlib import Path
import re

from datasets import Dataset, DatasetDict
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoTokenizer
import yaml

from mem.retriever import Retriever, keyword_tokens
from prompt.agent import one_stage_prompt
from util.shopping_rules import MIN_PRODUCT_VIEWS, RECOMMEND_PRODUCT
from util.tool_results import (
    PRODUCT_SEARCH_LIMIT, encode_tool_result, memory_search_result, memory_view_result,
    product_search_result, product_view_result,
)


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def evidence_keys(row):
    for session_id, session in zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True):
        transcript = tuple(
            (
                {"customer": "user", "seller": "assistant"}.get(turn["role"], turn["role"]),
                " ".join(turn["content"].split()).casefold(),
            )
            for turn in session
        )
        yield session_id, transcript


def training_rows_without_overlap(train_rows, evaluation_rows):
    if not train_rows or not evaluation_rows:
        raise ValueError("Expected nonempty training and evaluation reference sets.")
    evaluation_ids = {row["question_id"] for row in evaluation_rows}
    evaluation_products = {row["answer"]["product_id"] for row in evaluation_rows}
    evaluation_sessions, evaluation_transcripts = map(set, zip(*(
        key for row in evaluation_rows for key in evidence_keys(row)
    )))
    eligible = []
    for row in train_rows:
        if row["question_id"] in evaluation_ids or row["answer"]["product_id"] in evaluation_products:
            continue
        if any(
            session_id in evaluation_sessions or transcript in evaluation_transcripts
            for session_id, transcript in evidence_keys(row)
        ):
            continue
        eligible.append(row)
    return eligible


def call_tool(messages, name, arguments, observation):
    messages.extend([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
        },
        {"role": "tool", "content": encode_tool_result(observation)},
    ])


def retrieve_evidence(row, model, index_dir, messages, first_keyword):
    conversation_id = md5(",".join(row["haystack_session_ids"]).encode()).hexdigest()
    retriever = Retriever(sentence_model=model)
    retriever.load_index(str(index_dir), conversation_id)
    query = row["question"]
    evidence_ids = set(row["answer_session_ids"])
    order = ("mem_semantic_search", "mem_keyword_search")
    if first_keyword:
        order = order[::-1]
    for tool in order:
        if tool == "mem_semantic_search":
            indices, result = retriever.search(query, 10, structured=True)
        else:
            indices, result = retriever.search_keywords(query, 10, structured=True)
        call_tool(messages, tool, {"query": query}, memory_search_result(indices, result))
        for index in indices:
            if retriever.notes[index].session_id in evidence_ids:
                session_indices, session = retriever.view_session(index)
                call_tool(
                    messages, "mem_view", {"index": index},
                    memory_view_result([(index, session_indices, retriever.structured_notes(session_indices))]),
                )
                user_turns = [
                    retriever.notes[i].content for i in session_indices if retriever.notes[i].role == "user"
                ]
                return session, user_turns
    return "", []


def normalized(text):
    return " ".join(keyword_tokens(text))


def mentions(text, phrase):
    return f" {normalized(phrase)} " in f" {text} "


def visible_preference(feature, value, session, user_turns):
    if mentions(session, feature):
        return True
    key, _ = feature.split(": ", 1)
    phrase = key if normalized(value) in {"yes", "no"} else value
    if normalized(value) == "no":
        return False
    return any(mentions(turn, phrase) for turn in user_turns)


def attribute_pairs(mapping):
    return {
        (normalized(key), normalized(value))
        for key, values in (mapping or {}).items() for value in values
    }


def matches_preferences(product, features):
    required = {(normalized(key), normalized(value)) for key, value in features}
    base = attribute_pairs(product["attributes"])
    return any(required <= base | attribute_pairs(option) for option in [None, *(product["options"] or [])])


def search_queries(question, features):
    values = [key.replace("_", " ") if normalized(value) == "yes" else value
              for key, value in features if normalized(value) != "no"]
    queries = [" ".join([question, *values])]
    if len(values) > 1:
        queries.extend(f"{question} {value}" for value in values[:2])
    return dict.fromkeys([*queries, question])


def build_trajectory(row, model, product_service, index_dir, first_keyword):
    messages = [
        {"role": "system", "content": one_stage_prompt},
        {"role": "user", "content": f'Current Date: {row["question_date"]}\n{row["question"]}'},
    ]
    session, user_turns = retrieve_evidence(row, model, index_dir, messages, first_keyword)
    if not session:
        return None, "memory_search_miss"

    wanted = row["answer"]["wanted_features"]
    features = [tuple(feature.split(": ", 1)) for feature in wanted]
    evidence = normalized(session)
    user_turns = [normalized(text) for text in user_turns]
    if not features or not all(
        visible_preference(feature, value, evidence, user_turns)
        for feature, (_, value) in zip(wanted, features, strict=True)
    ):
        return None, "preference_not_explicit"

    target_id = row["answer"]["product_id"]
    for query in search_queries(row["question"], features):
        results = product_service._product_search(query, k=PRODUCT_SEARCH_LIMIT)
        call_tool(messages, "product_search", {"query": query}, product_search_result(results))
        shortlist = results[:5]
        ids = [item["product_id"] for item in shortlist]
        if target_id not in ids:
            continue
        details = product_service._product_view(ids)
        products = {product["product_id"]: product for product in details}
        target = products.get(target_id)
        if target is None or not matches_preferences(target, features):
            return None, "catalog_preference_mismatch"
        alternatives = [item for item in shortlist if item["product_id"] != target_id and item["product_id"] in products]
        if len(alternatives) < MIN_PRODUCT_VIEWS - 1:
            continue
        for product_id in ids:
            observation = product_view_result(product_id, products.get(product_id))
            call_tool(messages, "product_view", {"product_id": product_id}, observation)
        # Leave ambiguous selections out of the scripted supervision.
        if any(
            matches_preferences(products[item], features)
            for item in ids[:ids.index(target_id)] if item in products
        ):
            return None, "ambiguous_catalog_match"
        selected = next(item for item in shortlist if item["product_id"] == target_id)
        alternative = next(
            (item for item in alternatives if not matches_preferences(products[item["product_id"]], features)),
            alternatives[0],
        )
        comparison = (
            f'Compared with {alternative["product_name"]} (product {alternative["product_id"]}) '
            f'at ${alternative["price"]}, {selected["product_name"]} costs ${selected["price"]}'
        )
        if not matches_preferences(products[alternative["product_id"]], features):
            comparison += " and is the one whose catalog details confirm all the requested preferences"
        feature_text = ", ".join(f'{key.replace("_", " ")}: {value}' for key, value in features)
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": RECOMMEND_PRODUCT,
                    "arguments": {
                        "product_id": target_id,
                        "reason": f'{comparison}. I recommend {selected["product_name"]}. '
                                  f'The catalog confirms {feature_text}.',
                    },
                },
            }],
        })
        return messages, None
    return None, "no_verified_reference_in_shortlist"


def tokenize_trajectory(messages, tokenizer, tools, cutoff):
    def render(prefix, generate=False):
        return tokenizer.apply_chat_template(
            prefix, tools=tools, tokenize=False, add_generation_prompt=generate, enable_thinking=False,
        )

    rendered = render(messages)
    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = render(messages[:index], generate=True)
        completed = render(messages[:index + 1])
        if not completed.startswith(prompt) or not rendered.startswith(completed):
            raise ValueError("Qwen3 assistant output is not a continuation of its rollout prompt.")
        spans.append((len(prompt), len(completed.rstrip("\n"))))

    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded.input_ids) > cutoff:
        return None
    labels = [
        token if any(end > left and end <= right for left, right in spans) else -100
        for token, (_, end) in zip(encoded.input_ids, encoded.offset_mapping, strict=True)
    ]
    if labels.count(tokenizer.eos_token_id) != len(spans):
        raise ValueError("Each assistant turn must supervise exactly one end-of-turn token.")
    return {"input_ids": encoded.input_ids, "attention_mask": encoded.attention_mask, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--product-index", type=Path, default=Path("data/product_indexes"))
    parser.add_argument("--sentence-model", default="models/all-MiniLM-L6-v2")
    parser.add_argument("--model", default="models/Qwen3-1.7B")
    parser.add_argument("--tool-config", type=Path, default=Path("agentic_rl/agentic_tools.yaml"))
    parser.add_argument("--cutoff", type=int, default=16384)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.cutoff < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--cutoff and --limit must be positive")

    # Pyserini initializes its optional OpenAI client when imported. Lucene
    # search below uses only the local index and never calls that client.
    os.environ.setdefault("OPENAI_API_KEY", "offline-lucene")
    import serve_product
    from pyserini.search.lucene import LuceneSearcher

    train_rows = list(read_jsonl(args.reference_dir / "shopping_companion_s_cleaned_train.jsonl"))
    evaluation_rows = list(read_jsonl(args.reference_dir / "shopping_companion_s_cleaned_test.jsonl"))
    train_count = len(train_rows)
    train_rows = training_rows_without_overlap(train_rows, evaluation_rows)
    del evaluation_rows

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    sentence_model = SentenceTransformer(args.sentence_model, device="cpu", local_files_only=True)
    tool_config = yaml.safe_load(args.tool_config.read_text())
    tools = [tool["tool_schema"] for tool in tool_config["tools"]]
    serve_product.searcher = LuceneSearcher(str(args.product_index))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    rejected = Counter()
    tokens = []
    rows = train_rows[:args.limit]
    with ThreadPoolExecutor(max_workers=4) as workers, (args.output_dir / "trajectories.jsonl").open("w") as output:
        serve_product.thread_pool = workers
        for index, row in enumerate(tqdm(rows, desc="Building verified SFT trajectories")):
            messages, reason = build_trajectory(
                row, sentence_model, serve_product, args.reference_dir / "mem_indexes", first_keyword=index % 3 == 1,
            )
            if messages is None:
                rejected[reason] += 1
                continue
            example = tokenize_trajectory(messages, tokenizer, tools, args.cutoff)
            if example is None:
                rejected["context_too_long"] += 1
                continue
            counts.update(
                call["function"]["name"]
                for message in messages for call in message.get("tool_calls", [])
            )
            tokens.append(example)
            output.write(json.dumps({"question_id": row["question_id"], "messages": messages}, ensure_ascii=False) + "\n")

    if not tokens:
        raise SystemExit(f"No complete verified trajectories. Rejected: {dict(rejected)}")
    DatasetDict(train=Dataset.from_list(tokens)).save_to_disk(str(args.output_dir / "tokenized"))
    summary = {
        "training_prompt": one_stage_prompt,
        "loss_fields": ["tool_calls", "assistant_eot"],
        "terminal_action": RECOMMEND_PRODUCT,
        "source": str(args.reference_dir),
        "model": args.model,
        "source_training_questions": train_count,
        "excluded_evaluation_overlap": train_count - len(train_rows),
        "attempted_questions": len(rows),
        "completed_trajectories": len(tokens),
        "assistant_turns": dict(counts),
        "rejected": dict(rejected),
        "max_context_tokens": max(len(example["input_ids"]) for example in tokens),
        "demonstration_source": "scripted, with real local tool observations",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
