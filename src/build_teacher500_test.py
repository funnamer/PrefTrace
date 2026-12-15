import json
from argparse import Namespace
from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from collections import Counter

import filler_sampling

from build_teacher500 import build, records


def session(text):
    return [{"role": "user", "content": text}]


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class TeacherBatchTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = Namespace(histories=root / "memory.json", answers=root / "answers.jsonl",
                              test_questions=root / "test.jsonl", output=root / "teacher.jsonl", seed=42)
        write(self.args.test_questions, (
            dict(question_id=str(i), question_type="single_product", answer={"product_id": i},
                 haystack_session_ids=["gold"], haystack_sessions=[session(f"held out {i}")],
                 answer_session_ids=["gold"]) for i in range(100)))
        self.args.histories.write_text(json.dumps([
            dict(haystack_sessions=[session(f"background {i}"), session("old answer")],
                 haystack_session_ids=["bg", "old"], answer_session_ids=["old"])
            for i in range(500)]))
        write(self.args.answers, (
            dict(product_id=str(i), category="shoes", wanted_features=["color: black"],
                 dialogue=session("held out 1" if i == 100 else f"black shoes {i}"))
            for i in range(601)))

    def test_batch(self):
        build(self.args)
        rows = list(records(self.args.output))
        self.assertEqual(len(rows), 500)
        self.assertEqual({int(r["answer"]["product_id"]) for r in rows}, set(range(101, 601)))
        for i, row in enumerate(rows):
            ids = row["haystack_session_ids"]
            self.assertEqual(row["question_id"], md5(",".join(ids).encode()).hexdigest() + "_1")
            pos = ids.index(row["answer_session_ids"][0])
            self.assertEqual(row["haystack_sessions"][pos], row["answer"]["dialogue"])
            self.assertEqual(row["haystack_sessions"][1-pos], session(f"background {i}"))
        with self.assertRaises(FileExistsError):
            build(self.args)
        self.args.output = self.args.output.with_name("second.jsonl")
        build(self.args)
        self.assertEqual(rows, list(records(self.args.output)))

    def test_duplicate_histories(self):
        self.args.histories.write_text(json.dumps([{"sessions": [session("same")]}] * 500))
        with self.assertRaisesRegex(ValueError, "1/500"):
            build(self.args)
        self.assertFalse(self.args.output.exists())

    def prepare_pool(self, n):
        self.args.fillers = self.args.histories.with_name("fillers.json")
        self.args.max_reuse = 5
        self.args.max_overlap = 0.2
        self.args.top_k = 5
        self.args.judge_model = "mock"
        pool = [dict(session_id=f"sharegpt_{i}", session=session(f"travel {i}")) for i in range(n)]
        pool.extend([dict(session_id="duplicate", session=session("TRAVEL   0")),
                     dict(session_id="test_by_content", session=session("held out 0")),
                     dict(session_id="gold", session=session("different wording"))])
        self.args.fillers.write_text(json.dumps(pool))

    def test_resampling(self):
        self.prepare_pool(6000)
        build(self.args)
        batch = list(records(self.args.output))
        meta = json.loads(self.args.output.with_suffix(".manifest.json").read_text())
        audit = meta["sampling"]
        self.assertEqual((audit["excluded"], audit["duplicates"]), (2, 1))
        self.assertEqual(len(batch), 500)
        self.assertEqual([r["question_id"] for r in audit["reviews"]], [r["question_id"] for r in batch])
        for review in audit["reviews"]:
            self.assertEqual(review["rounds"][-1]["reason"], "accepted")
            self.assertEqual(review["rounds"][-1]["judged"], [])
        previous, uses = [], Counter()
        for row in batch:
            ids = set(row["haystack_session_ids"]) - set(row["answer_session_ids"])
            self.assertTrue(34 <= len(ids) <= 56)
            self.assertEqual(len(ids) + 1, len(row["haystack_sessions"]))
            self.assertTrue(all(len(ids & old) <= 0.2 * min(len(ids), len(old)) for old in previous))
            previous.append(ids)
            uses.update(ids)
        self.assertEqual(max(uses.values()), audit["peak_reuse"])
        self.assertLessEqual(audit["peak_reuse"], 5)

    def test_insufficient_capacity(self):
        self.prepare_pool(100)
        with self.assertRaisesRegex(ValueError, "Insufficient filler capacity"):
            build(self.args)
        self.assertFalse(self.args.output.exists())

    def test_bm25_shortlist(self):
        background = {
            "travel": ("a", session("A train to Paris")),
            "partial": ("b", session("I bought shoes")),
            "match": ("c", session("Nike running shoes")),
        }
        answer = {"category": "running shoes", "wanted_features": ["Brand: Nike"]}
        self.assertEqual(filler_sampling.shortlist(background, "shoes", answer, 1), ["match"])
        self.assertEqual(filler_sampling.shortlist(background, "shoes", answer, 5), ["match", "partial"])

    @patch("filler_sampling.client")
    def test_judge_order_and_context(self, client):
        response = client.return_value.chat.completions.create.return_value
        response.choices[0].message.content = '{"conflicts":[true,false]}'
        turns = [session("I only wear size 41 running shoes"), session("My son wears size 41 running shoes")]
        answer = {"category": "running shoes", "wanted_features": ["Size: 43"]}
        flags = filler_sampling.conflicts("mock", "shoes", answer, turns)
        self.assertEqual(flags, [True, False])
        request = client.return_value.chat.completions.create.call_args.kwargs
        payload = json.loads(request["messages"][1]["content"])
        self.assertEqual(payload["required"], ["Size: 43"])
        self.assertEqual(payload["sessions"], turns)

    @patch("filler_sampling.conflicts", return_value=[True] * 5)
    def test_conflicting_pool_exhausted(self, judge):
        import random
        self.prepare_pool(100)
        pool = {i: (str(i), session(f"shoes {i}")) for i in range(54)}
        answers = [(0, "shoes", {"product_id": "1", "wanted_features": ["black"]})]
        with self.assertRaisesRegex(ValueError, "Insufficient non-conflicting"):
            next(filler_sampling.sample(pool, answers, random.Random(42), self.args, {}))

    @patch("filler_sampling.conflicts")
    def test_conflict_replacement(self, judge):
        import random
        self.prepare_pool(100)
        pool = {i: (str(i), session(f"shoes {i}")) for i in range(100)}
        judge.side_effect = [[True, False, False, False, False], [False]]
        audit = {}
        answers = [(0, "shoes", {"product_id": "1", "wanted_features": ["black"]})]
        _, _, selected = next(filler_sampling.sample(pool, answers, random.Random(42), self.args, audit))
        rejected = [int(k) for k, flag in audit["reviews"][0]["checked"].items() if flag]
        self.assertEqual(len(rejected), 1)
        self.assertNotIn(rejected[0], selected)
        self.assertEqual(len(selected), 54)
        self.assertEqual(judge.call_count, 2)
        first, second = audit["reviews"][0]["rounds"]
        self.assertEqual(first["reason"], "conflict")
        self.assertEqual(first["removed"], [str(rejected[0])])
        self.assertEqual(second["reason"], "accepted")
        self.assertEqual(len(second["added"]), 1)
        self.assertEqual(set(second["judged"]), set(second["hits"]) - set(first["judged"]))
        replay = (set(first["added"]) - set(first["removed"])) | set(second["added"])
        self.assertEqual(replay, {str(k) for k in selected})

    @patch("filler_sampling.client")
    def test_invalid_judge_response(self, client):
        response = client.return_value.chat.completions.create.return_value
        response.choices[0].message.content = '{"conflicts":["false"]}'
        with self.assertRaisesRegex(ValueError, "Invalid conflict"):
            filler_sampling.conflicts("mock", "shoes", {"wanted_features": ["black"]}, [session("x")])

    def test_no_answers(self):
        self.args.answers.write_text("")
        with self.assertRaisesRegex(ValueError, "0/500"):
            build(self.args)
        self.assertFalse(self.args.output.exists())


if __name__ == "__main__":
    unittest.main()
