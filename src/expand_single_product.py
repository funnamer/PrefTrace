"""Prepare, generate, and audit versioned Single Product expansion batches."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import cache
from hashlib import file_digest, md5, sha256
import json
import os
from pathlib import Path
import random
import re
from urllib.parse import urlsplit

from mem.retriever import ConversationDTO, Retriever, keyword_tokens
from prompt.dialogue_gen import single_product_dialogue_prompt
from prompt.question_gen import single_product_question_prompt
from util.misc import is_rubbish_kv


REFERENCE_DIR = Path("data/repro_official_single_product_one_stage")
PRODUCT_INDEX = Path("data/product_indexes")
MEMORY_MODEL = Path("models/all-MiniLM-L6-v2")
TRAIN = "shopping_companion_s_cleaned_train.jsonl"
EVALUATION = "shopping_companion_s_cleaned_test.jsonl"
REFERENCE_FILES = (TRAIN, EVALUATION, "val.parquet", "test_holdout.parquet")
SHOPPING_SESSION_ID = re.compile(r"(?:single_product|add_on_deals|complement|repeat_purchase)_(\d+)(?:_\d+)?$")
DIALOGUE_TAG_PROMPT = """
Include two additional fields in the JSON object:
- "purchase_context": a brief phrase describing the user's shopping scenario.
- "preference_evidence": an object whose keys are the exact wanted_features strings. For each key,
  return a nonempty list of zero-based indices into "dialogue" for user turns that establish that
  preference. Use user turns that express or confirm the preference, not assistant suggestions.
"""


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return " ".join(keyword_tokens(text))


def session_fingerprint(session):
    roles = {"customer": "user", "seller": "assistant"}
    normalized = [
        (roles.get(turn["role"], turn["role"]), " ".join(turn["content"].split()).casefold())
        for turn in session
    ]
    return sha256(json.dumps(normalized, ensure_ascii=False).encode()).hexdigest()


def session_pairs(row):
    return zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True)


def protected_values(evaluation):
    ids, transcripts = set(), set()
    for row in evaluation:
        for session_id, session in session_pairs(row):
            ids.add(session_id)
            transcripts.add(session_fingerprint(session))
    return ids, transcripts


def product_inputs(product, rng):
    options = list(product.get("options") or [None])
    rng.shuffle(options)
    for option in options:
        aspects = {
            (key, value)
            for fields in (product.get("attributes"), option)
            for key, values in (fields or {}).items()
            for value in values
            if not is_rubbish_kv(key, value) and ": " not in key
        }
        if 3 <= len(aspects) <= 8:
            items = sorted(aspects)
            rng.shuffle(items)
            return [f"{key}: {value}" for key, value in items]
    return []


def catalog_reader(index):
    # Import pyserini against the local Lucene index without requiring an API credential.
    os.environ.setdefault("OPENAI_API_KEY", "offline-lucene")
    import serve_product
    from pyserini.search.lucene import LuceneSearcher

    serve_product.searcher = LuceneSearcher(str(index))
    return serve_product


def catalog_product(reader, product_id):
    doc = reader.searcher.doc(product_id)
    return json.loads(doc.raw())["product"] if doc else None


def index_snapshot(index):
    segment = max(
        index.glob("segments_*"),
        key=lambda path: int(path.name.rsplit("_", 1)[1], 36),
    )
    return {"path": str(index.resolve()), "commit": segment.name, "sha256": file_hash(segment)}


def prepare(args):
    if args.batch.exists():
        raise ValueError("Use a new batch directory for another seed selection.")
    snapshot = {name: file_hash(args.reference_dir / name) for name in REFERENCE_FILES}
    evaluation = read_jsonl(args.reference_dir / EVALUATION)
    train = read_jsonl(args.reference_dir / TRAIN)
    protected_ids, protected_texts = protected_values(evaluation)
    excluded_products = {row["answer"]["product_id"] for row in train + evaluation}
    excluded_titles = {normalize(row["answer"]["product_name"]) for row in train + evaluation}
    groups = defaultdict(list)
    backgrounds = []
    for row in train:
        sessions = [(sid, session_fingerprint(session)) for sid, session in session_pairs(row)]
        if any(sid in protected_ids or text in protected_texts for sid, text in sessions):
            continue
        group = sha256(json.dumps(sorted(
            text for sid, text in sessions if sid not in row["answer_session_ids"]
        )).encode()).hexdigest()
        backgrounds.append((row, group))
        groups[row["answer"]["category"]].append(row)

    background_uses = Counter()
    for previous in args.previous_batch:
        for seed in read_jsonl(previous / "seeds.jsonl"):
            excluded_products.add(seed["product_id"])
            excluded_titles.add(normalize(seed["product_name"]))
            background_uses[seed["background_group"]] += 1
    rng = random.Random(args.seed)
    rng.shuffle(backgrounds)
    backgrounds.sort(key=lambda item: background_uses[item[1]])
    if args.count > len(backgrounds):
        raise ValueError(f"Requested {args.count} candidates, have {len(backgrounds)} clean backgrounds.")
    categories = sorted(groups)
    rng.shuffle(categories)
    for rows in groups.values():
        rng.shuffle(rows)

    catalog = catalog_reader(args.product_index)

    @cache
    def existing_shopping_categories(session_ids):
        categories = set()
        for session_id in session_ids:
            match = SHOPPING_SESSION_ID.fullmatch(session_id)
            if match:
                product = catalog_product(catalog, match[1])
                if product and product.get("category"):
                    categories.add(product["category"])
        return categories

    def compatible_background(product_category):
        for position, (row, group) in enumerate(backgrounds):
            background_sessions = tuple(
                sid for sid in row["haystack_session_ids"] if sid not in row["answer_session_ids"]
            )
            if product_category not in existing_shopping_categories(background_sessions):
                backgrounds.pop(position)
                return row["question_id"], group, sorted(existing_shopping_categories(background_sessions))
        return None

    eligible_background_count = len(backgrounds)
    seeds = []
    while len(seeds) < args.count and categories:
        for category in categories.copy():
            rows = groups[category]
            if not rows:
                categories.remove(category)
                continue
            source = rows.pop()
            reference = catalog_product(catalog, source["answer"]["product_id"])
            if not reference:
                continue
            hits = catalog._product_search(source["question"], k=50)
            rng.shuffle(hits)
            for hit in hits:
                product_id = hit["product_id"]
                title = normalize(hit["product_name"])
                if product_id in excluded_products or title in excluded_titles:
                    continue
                product = catalog_product(catalog, product_id)
                if not product or product.get("category") != reference.get("category"):
                    continue
                aspects = product_inputs(product, rng)
                if not aspects:
                    continue
                background = compatible_background(product["category"])
                if background is None:
                    continue
                background_id, group, distractor_categories = background
                seeds.append({
                    "product_id": product_id,
                    "product_name": product["product_name"],
                    "category": product["category"],
                    "price": product["price"],
                    "aspects": aspects,
                    "catalog_seed_question_id": source["question_id"],
                    "catalog_seed_query": source["question"],
                    "background_question_id": background_id,
                    "background_group": group,
                    "background_shopping_categories": distractor_categories,
                    "dialogue_prompt": single_product_dialogue_prompt.format(
                        product_name=product["product_name"], features="\n".join(aspects),
                        number_of_features=len(aspects) // 2,
                    ) + DIALOGUE_TAG_PROMPT,
                    "question_prompt": single_product_question_prompt.format(
                        product_name=product["product_name"],
                    ),
                })
                excluded_products.add(product_id)
                excluded_titles.add(title)
                break
            if len(seeds) == args.count:
                break
    if len(seeds) != args.count:
        raise ValueError(f"Found only {len(seeds)} eligible product seeds for {args.count} requested.")

    args.batch.mkdir(parents=True)
    seed_file = args.batch / "seeds.jsonl"
    write_jsonl(seed_file, seeds)
    write_json(args.batch / "manifest.json", {
        "schema_version": 1,
        "seed": args.seed,
        "seed_count": len(seeds),
        "category_counts": dict(Counter(seed["category"] for seed in seeds)),
        "eligible_backgrounds": eligible_background_count,
        "background_policy": "Replace the gold session in a clean training parent and exclude indexed "
                             "shopping distractors in the seed product's catalog category.",
        "reference_directory": str(args.reference_dir.resolve()),
        "reference_sha256": snapshot,
        "product_index": index_snapshot(args.product_index),
        "seeds_sha256": file_hash(seed_file),
        "generator_sha256": file_hash(Path(__file__)),
        "previous_batches": [str(batch.resolve()) for batch in args.previous_batch],
    })
    print(f"Prepared {len(seeds)} product and background pairs in {args.batch}.")


def load_batch(batch):
    manifest = json.loads((batch / "manifest.json").read_text())
    seed_file = batch / "seeds.jsonl"
    if file_hash(seed_file) != manifest["seeds_sha256"]:
        raise ValueError("Candidate seeds differ from the frozen batch manifest.")
    return manifest, read_jsonl(seed_file)


@contextmanager
def batch_lock(path):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def generate(args):
    from openai import OpenAI

    manifest, seeds = load_batch(args.batch)
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY or OPENAI_API_KEY in the process environment.")
    endpoint = urlsplit(args.base_url)
    if endpoint.scheme != "https" or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        raise ValueError("Use an HTTPS API endpoint without inline credentials.")
    config = {
        "model": args.model, "endpoint": args.base_url, "temperature": 0.4,
        "thinking": "disabled", "max_tokens": {"dialogue": 2500, "question": 32},
    }
    client = OpenAI(api_key=key, base_url=args.base_url, timeout=45, max_retries=2)
    raw = args.batch / "responses"

    def generate_seed(seed):
        for field in ("dialogue", "question"):
            output = raw / f"{seed['product_id']}.{field}.json"
            if output.exists():
                continue
            params = {"response_format": {"type": "json_object"}} if field == "dialogue" else {}
            response = client.chat.completions.create(
                model=args.model, temperature=config["temperature"], max_tokens=config["max_tokens"][field],
                messages=[{"role": "user", "content": seed[f"{field}_prompt"]}],
                extra_body={"thinking": {"type": config["thinking"]}}, **params,
            )
            choice = response.choices[0]
            write_json(output, {
                "id": response.id, "model": response.model, "created": response.created,
                "finish_reason": choice.finish_reason, "content": choice.message.content,
                "usage": response.usage.model_dump() if response.usage else None,
            })

    with batch_lock(args.batch / "generate.lock"):
        config_file = args.batch / "generation.json"
        if config_file.exists() and json.loads(config_file.read_text()) != config:
            raise ValueError("A batch can only resume with its original generation settings.")
        if not config_file.exists():
            write_json(config_file, config)
        raw.mkdir(exist_ok=True)
        # Establish connectivity with one candidate before starting parallel API requests.
        generate_seed(seeds[0])
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(generate_seed, seeds[1:]))
    print(f"Saved provider responses for {manifest['seed_count']} candidates.")


def candidate_row(seed, background, dialogue, question):
    product_id = seed["product_id"]
    gold_session_id = f"single_product_{product_id}"
    position = background["haystack_session_ids"].index(background["answer_session_ids"][0])
    items = [
        (session_id, date, session)
        for session_id, date, session in zip(
            background["haystack_session_ids"], background["haystack_dates"],
            background["haystack_sessions"], strict=True,
        )
        if session_id not in background["answer_session_ids"]
    ]
    items.insert(position, (gold_session_id, background["haystack_dates"][position], dialogue["dialogue"]))
    session_ids, dates, sessions = map(list, zip(*items, strict=True))
    conversation_id = md5(",".join(session_ids).encode()).hexdigest()
    return ConversationDTO(
        question_id=f"{conversation_id}_1", question_type="single_product", question=question,
        question_date=background["question_date"], haystack_dates=dates,
        haystack_session_ids=session_ids, haystack_sessions=sessions, answer_session_ids=[gold_session_id],
        answer={**{key: seed[key] for key in ("product_id", "product_name", "category", "price", "aspects")},
                **dialogue},
    )


def decode_candidate(dialogue_response, question_response, seed):
    if any(response["finish_reason"] != "stop" for response in (dialogue_response, question_response)):
        raise ValueError("generation_incomplete")
    dialogue = json.loads(dialogue_response["content"] or "{}")
    if not isinstance(dialogue, dict):
        raise ValueError("invalid_dialogue")
    source = set(seed["aspects"])
    wanted, optional = dialogue.get("wanted_features"), dialogue.get("does_not_matter_features")
    if any(not isinstance(group, list) or not group or any(
        not isinstance(feature, str) or feature not in source for feature in group
    ) for group in (wanted, optional)):
        raise ValueError("attributes_outside_catalog_seed")
    if len(wanted) != len(source) // 2 or len(wanted + optional) != len(source) or set(wanted + optional) != source:
        raise ValueError("invalid_preference_partition")
    turns = dialogue.get("dialogue")
    if not isinstance(turns, list) or len(turns) < 4 or any(
        not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"}
        or not isinstance(turn.get("content"), str) or not turn["content"].strip()
        for turn in turns
    ) or {turn["role"] for turn in turns} != {"user", "assistant"}:
        raise ValueError("invalid_dialogue")
    context = dialogue.get("purchase_context")
    evidence = dialogue.get("preference_evidence")
    if not isinstance(context, str) or not context.strip() or len(context) > 200:
        raise ValueError("invalid_purchase_context_tag")
    if not isinstance(evidence, dict) or set(evidence) != set(wanted):
        raise ValueError("missing_preference_evidence_tags")
    for indices in evidence.values():
        if not isinstance(indices, list) or not indices or any(
            type(index) is not int or not 0 <= index < len(turns) or turns[index]["role"] != "user"
            for index in indices
        ) or len(set(indices)) != len(indices):
            raise ValueError("invalid_preference_evidence_turn")
    question = (question_response["content"] or "").strip()
    if not 1 <= len(keyword_tokens(question)) <= 5 or "\n" in question or len(question) > 100:
        raise ValueError("invalid_question_shape")
    if normalize(question) == normalize(seed["product_name"]) or re.search(r"@REC::|\d{8,}", question):
        raise ValueError("question_exposes_catalog_identity")
    tags = {
        "product_id": seed["product_id"],
        "catalog_category": seed["category"],
        "purchase_context": context.strip(),
        "transcript_sha256": session_fingerprint(turns),
        "preferences": [
            {
                "attribute": normalize(attribute),
                "value": normalize(value),
                "status": status,
                "evidence_user_turns": evidence.get(feature, []),
            }
            for status, group in (("required", wanted), ("indifferent", optional))
            for feature in group
            for attribute, value in [feature.split(": ", 1)]
        ],
    }
    return {key: dialogue[key] for key in ("wanted_features", "does_not_matter_features", "dialogue")}, question, tags


def audit(args):
    from sentence_transformers import SentenceTransformer
    from build_native_sft import matches_preferences, search_queries

    manifest, seeds = load_batch(args.batch)
    reference = Path(manifest["reference_directory"])
    index = Path(manifest["product_index"]["path"])
    if any(file_hash(reference / name) != digest for name, digest in manifest["reference_sha256"].items()):
        raise ValueError("Reference dataset changed after preparing this batch.")
    if index_snapshot(index) != manifest["product_index"]:
        raise ValueError("Product index changed after preparing this batch.")
    backgrounds = {row["question_id"]: row for row in read_jsonl(reference / TRAIN)}
    protected_ids, protected_texts = protected_values(read_jsonl(reference / EVALUATION))
    encoder = SentenceTransformer(str(args.memory_model), device="cpu", local_files_only=True)
    catalog = catalog_reader(index)
    outcomes, candidates = [], []
    dialogue_fingerprints = set()
    for previous in manifest["previous_batches"]:
        path = Path(previous) / "review_candidates.jsonl"
        if path.exists():
            dialogue_fingerprints.update(
                session_fingerprint(row["answer"]["dialogue"]) for row in read_jsonl(path)
            )
    for seed in seeds:
        product_id = seed["product_id"]
        entry = {"product_id": product_id, "background_group": seed["background_group"]}
        outcomes.append(entry)
        try:
            responses = [
                json.loads((args.batch / "responses" / f"{product_id}.{field}.json").read_text())
                for field in ("dialogue", "question")
            ]
            dialogue, question, tags = decode_candidate(*responses, seed)
            row = candidate_row(seed, backgrounds[seed["background_question_id"]], dialogue, question)
        except (FileNotFoundError, ValueError) as error:
            entry["status"] = (
                "missing_provider_response" if isinstance(error, FileNotFoundError)
                else "malformed_provider_json" if isinstance(error, json.JSONDecodeError)
                else str(error)
            )
            continue
        entry["question_id"] = row.question_id
        entry["session_tags"] = {"session_id": row.answer_session_ids[0], **tags}
        fingerprint = tags["transcript_sha256"]
        if fingerprint in dialogue_fingerprints:
            entry["status"] = "duplicate_preference_dialogue"
            continue
        if any(sid in protected_ids or session_fingerprint(session) in protected_texts
               for sid, session in session_pairs(row.model_dump())):
            entry["status"] = "evaluation_session_overlap"
            continue
        features = [tuple(feature.split(": ", 1)) for feature in dialogue["wanted_features"]]
        product = catalog._fetch_product_details(product_id)
        if not product or not matches_preferences(product, features):
            entry["status"] = "catalog_preference_mismatch"
            continue
        memory = Retriever(sentence_model=encoder)
        memory.build_index(row.question_id.rsplit("_", 1)[0], row)
        entry["memory_search"] = {}
        for method in ("search", "search_keywords"):
            ids, _ = getattr(memory, method)(question, 10)
            entry["memory_search"][method] = [
                {"rank": rank, "index": index, "role": memory.notes[index].role,
                 "session_id": memory.notes[index].session_id, "turn_index": memory.notes[index].turn_index}
                for rank, index in enumerate(ids, 1)
            ]
        if not any(hit["session_id"] in row.answer_session_ids
                   for hits in entry["memory_search"].values() for hit in hits):
            entry["status"] = "no_preference_session_in_memory_top_10"
            continue
        entry["preference_conditioned_product_search"] = {
            query: next((rank for rank, item in enumerate(catalog._product_search(query, k=50), 1)
                         if item["product_id"] == product_id), None)
            for query in search_queries(question, features)
        }
        if not any(entry["preference_conditioned_product_search"].values()):
            entry["status"] = "no_reference_product_in_search_top_50"
            continue
        entry["status"] = "ready_for_human_review"
        dialogue_fingerprints.add(fingerprint)
        candidates.append(row.model_dump())
    candidate_path = args.batch / "review_candidates.jsonl"
    write_jsonl(candidate_path, candidates)
    write_json(args.batch / "audit.json", {
        "memory_model": str(args.memory_model.resolve()),
        "status_counts": dict(Counter(entry["status"] for entry in outcomes)),
        "candidate_sha256": file_hash(candidate_path),
        "review_checks": {
            "question_scope": "Identify the product type from the short query. Confirm it matches the "
                              "target session and does not reveal the answer or a required preference.",
            "preference_evidence": "Identify the supporting user turns for each required preference. "
                                   "A seller's question or suggestion does not establish a preference.",
            "background_conflict": "Check high-ranking distractors and any other history about the "
                                   "same purchase. Reject incompatible interpretations without a clear resolution.",
            "product_match": "Confirm the listing type and all required attributes in one available variant.",
        },
        "outcomes": outcomes,
    })
    print(f"{len(candidates)} of {len(seeds)} candidates queued for human review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    preparation = stages.add_parser("prepare")
    preparation.add_argument("--count", type=int, default=40)
    preparation.add_argument("--seed", type=int, default=42)
    preparation.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    preparation.add_argument("--product-index", type=Path, default=PRODUCT_INDEX)
    preparation.add_argument("--previous-batch", type=Path, action="append", default=[])
    preparation.set_defaults(run=prepare)
    generation = stages.add_parser("generate")
    generation.add_argument("--model", default=os.getenv("SHOPPING_MODEL", "deepseek-flash"))
    generation.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    generation.add_argument("--workers", type=int, default=4)
    generation.set_defaults(run=generate)
    auditing = stages.add_parser("audit")
    auditing.add_argument("--memory-model", type=Path, default=MEMORY_MODEL)
    auditing.set_defaults(run=audit)
    for stage in (preparation, generation, auditing):
        stage.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, "count", 1) < 1 or getattr(args, "workers", 1) < 1:
        parser.error("Counts and worker limits must be positive.")
    try:
        args.run(args)
    except Exception as error:
        from openai import APIError

        if not isinstance(error, APIError):
            raise
        status = getattr(error, "status_code", None)
        raise SystemExit(f"Generation stopped: {type(error).__name__}, HTTP status: {status}.") from None


if __name__ == "__main__":
    main()
