"""Combine external memory histories with Shopping Companion single-product sessions."""
import argparse
from datetime import date, timedelta
from hashlib import md5, sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import filler_sampling
from experiment_data import TEST_QUESTIONS, TEST_SIZE, TEACHER_SIZE, questions_by_id


def records(path):
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            rows = json.load(stream)
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected an array of records")
            yield from rows
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def messages(session):
    turns = []
    for turn in session:
        role = {"customer": "user", "seller": "assistant"}.get(turn["role"], turn["role"])
        content = turn["content"].strip()
        if role not in ("user", "assistant") or not content:
            raise ValueError("Expected nonempty user/assistant messages")
        turns.append({"role": role, "content": content})
    if not any(t["role"] == "user" for t in turns):
        raise ValueError("Session lacks a user message")
    return turns


def fingerprint(session):
    normalized = [(t["role"], " ".join(t["content"].casefold().split())) for t in session]
    return sha256(json.dumps(normalized).encode()).hexdigest()


def histories(path, blocked):
    seen = set()
    for index, row in enumerate(records(path)):
        sessions = row.get("haystack_sessions", row.get("sessions"))
        if not sessions:
            raise ValueError(f"History {index}: missing sessions")
        ids = row.get("haystack_session_ids", list(range(len(sessions))))
        excluded = set(row.get("answer_session_ids", []))
        if not excluded.issubset(ids) or len(set(ids)) != len(ids):
            raise ValueError(f"History {index}: inconsistent session IDs")
        background = {}
        for sid, session in zip(ids, sessions, strict=True):
            if sid in excluded:
                continue
            turns = messages(session)
            key = fingerprint(turns)
            if key not in blocked:
                background[key] = (sid, turns)
        signature = tuple(background)
        if background and signature not in seen:
            seen.add(signature)
            yield index, row.get("question_id", row.get("id", index)), background


def candidates(path, products, blocked):
    for index, row in enumerate(records(path)):
        if row.get("question_type", "single_product") != "single_product":
            continue
        answer = row.get("answer", row)
        pid = str(answer["product_id"]).strip()
        if not pid or pid in products:
            continue
        dialogue = messages(answer["dialogue"])
        key = fingerprint(dialogue)
        if key in blocked:
            continue
        features = answer.get("wanted_features")
        if not isinstance(features, list) or not features or not all(
            isinstance(f, str) and f.strip() for f in features
        ):
            raise ValueError(f"Invalid wanted_features for product {pid}")
        question = (row.get("question") or answer.get("category") or "").strip()
        if not question:
            raise ValueError(f"Missing question/category for product {pid}")
        products.add(pid)
        blocked.add(key)
        clean = {k: v for k, v in answer.items() if k not in ("prompt", "question")}
        yield index, question, dict(clean, dialogue=dialogue)


def filler_pool(path, blocked, test_ids, audit):
    pool = {}
    seen = set()
    audit.update(total=0, excluded=0, duplicates=0)
    for row in records(path):
        audit["total"] += 1
        sid = row["session_id"]
        if not isinstance(sid, str) or not sid:
            raise ValueError("Invalid filler session ID")
        turns = messages(row["session"])
        key = fingerprint(turns)
        if sid in test_ids or key in blocked:
            audit["excluded"] += 1
        elif sid in seen or key in pool:
            audit["duplicates"] += 1
        else:
            pool[key] = (sid, turns)
        seen.add(sid)
    return pool


def build(args):
    test = questions_by_id(args.test_questions, TEST_SIZE)
    products = {str(row["answer"]["product_id"]) for row in test.values()}
    blocked = set()
    test_ids = set()
    for row in test.values():
        for sid, session in zip(row["haystack_session_ids"], row["haystack_sessions"], strict=True):
            test_ids.add(sid)
            blocked.add(fingerprint(messages(session)))
    rng = random.Random(args.seed)
    # 先固定答案池，防止其他题的答案会话混入背景。
    answers = list(candidates(args.answers, products, blocked))
    rng.shuffle(answers)
    if len(answers) < TEACHER_SIZE:
        raise ValueError(f"Only {len(answers)}/{TEACHER_SIZE} distinct eligible answers")
    sources = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest.exists():
        raise FileExistsError("Choose a new output path for this batch")
    answers = answers[:TEACHER_SIZE]
    audit = {}
    if getattr(args, "fillers", None):
        pool = filler_pool(args.fillers, blocked, test_ids, audit)
        backgrounds = filler_sampling.sample(pool, answers, rng, args, audit)
    else:
        backgrounds = histories(args.histories, blocked)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        batch = Path(tmp) / "questions.jsonl"
        with batch.open("w", encoding="utf-8") as out:
            for history, candidate in zip(backgrounds, answers):
                index, source_id, background = history
                answer_index, question, answer = candidate
                position = rng.randrange(len(background) + 1)
                ids = ["bg_" + key for key in background]
                sessions = [turns for _, turns in background.values()]
                gold = f"single_product_{answer['product_id']}"
                ids.insert(position, gold)
                sessions.insert(position, answer["dialogue"])
                # 与 build_mem_indexes.py 和 agent_loop.py 的索引键保持一致。
                qid = md5(",".join(ids).encode()).hexdigest() + "_1"
                if audit:
                    audit["reviews"][index]["question_id"] = qid
                if qid in test:
                    raise ValueError(f"Test question overlap: {qid}")
                # 仅保留原有相对顺序，不推断外部数据集的真实日期。
                start = date(2024, 1, 1)
                dates = [(start + timedelta(days=i)).strftime("%Y/%m/%d (%a)")
                         for i in range(len(ids) + 1)]
                row = dict(question_id=qid, question_type="single_product", question=question,
                           question_date=dates[-1], haystack_dates=dates[:-1],
                           haystack_session_ids=ids, haystack_sessions=sessions,
                           answer_session_ids=[gold], answer=answer)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                sources.append(dict(question_id=qid, history_index=index, history_id=source_id,
                                    answer_index=answer_index, product_id=answer["product_id"],
                                    answer_position=position, background_ids=[v[0] for v in background.values()]))
        if len(sources) != TEACHER_SIZE:
            raise ValueError(f"Only {len(sources)}/{TEACHER_SIZE} distinct eligible histories")
        questions_by_id(batch, TEACHER_SIZE)
        meta = dict(seed=args.seed, synthetic_dates=True, sources=sources)
        if audit:
            meta["sampling"] = audit
        for name in ("fillers" if audit else "histories", "answers", "test_questions"):
            path = getattr(args, name)
            with path.open("rb") as stream:
                digest = sha256()
                for chunk in iter(lambda: stream.read(1048576), b""):
                    digest.update(chunk)
            meta[name] = dict(path=str(path), sha256=digest.hexdigest())
        info = Path(tmp) / "manifest.json"
        info.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        info.replace(manifest)
        batch.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--histories", type=Path)
    inputs.add_argument("--fillers", type=Path, help="LongMemEval data_5_filler_sess.json")
    parser.add_argument("--max-reuse", type=int, default=5)
    parser.add_argument("--max-overlap", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--judge-model", help="OpenAI-compatible conflict judge for --fillers")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--test-questions", type=Path, default=TEST_QUESTIONS)
    parser.add_argument("--output", type=Path, default=Path("data/preftrace/teacher500.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.fillers and not args.judge_model:
        parser.error("--fillers requires --judge-model")
    build(args)
    print(f"Wrote {TEACHER_SIZE} teacher questions to {args.output}")
