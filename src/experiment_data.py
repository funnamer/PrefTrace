"""Validate PrefTrace question sets and prepare a train-derived validation split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


REFERENCE_DIR = Path("data/repro_official_single_product_one_stage")
TEST_QUESTIONS = REFERENCE_DIR / "shopping_companion_s_cleaned_test.jsonl"
TEST_SIZE = 100
TEACHER_SIZE = 500
RL_TRAIN_SIZE = 298


def questions_by_id(path, expected_size):
    questions = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = row["question_id"]
            if not isinstance(question_id, str) or not question_id or question_id in questions:
                raise ValueError(f"{path}: missing or duplicate question ID {question_id!r}.")
            if row.get("question_type") != "single_product" or not row.get("answer"):
                raise ValueError(f"{path}: {question_id} must be a labeled single-product question.")
            questions[question_id] = row
    if not questions:
        raise ValueError(f"{path}: no questions found.")
    if expected_size is not None and len(questions) != expected_size:
        raise ValueError(f"{path}: expected {expected_size} questions, found {len(questions)}.")
    return questions


def ensure_disjoint(left, right, message):
    overlap = left & right
    if overlap:
        raise ValueError(f"{message}: {len(overlap)} overlapping question IDs.")


def write_parquet(table, output, inputs):
    import pyarrow.parquet as pq

    if output.resolve() in {source.resolve() for source in inputs if source is not None}:
        raise ValueError(f"Output would overwrite an input: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".parquet", delete=False) as stream:
        temp = Path(stream.name)
    try:
        pq.write_table(table, temp)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def prepare_validation(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    test_ids = questions_by_id(args.test_questions, None if args.remaining_train else TEST_SIZE).keys()
    pool = pq.read_table(args.train_pool)
    pool_info = pool["extra_info"].to_pylist()
    positions = {row["question_id"]: index for index, row in enumerate(pool_info)}
    train_ids = set()
    if args.train:
        train_info = pq.read_table(args.train, columns=["extra_info"])["extra_info"].to_pylist()
        train_ids = {row["question_id"] for row in train_info}
        if len(train_ids) != len(train_info):
            raise ValueError("GRPO training must have unique question IDs.")
        if len(train_ids) != args.train_size or not train_ids <= positions.keys():
            raise ValueError(f"GRPO training must use {args.train_size} distinct questions from the training pool.")
        ensure_disjoint(train_ids, test_ids, "GRPO train and test overlap")
    if len(positions) != len(pool_info):
        raise ValueError("The training pool must have unique question IDs.")

    if args.validation_file:
        val_info = pq.read_table(args.validation_file, columns=["extra_info"])["extra_info"].to_pylist()
        val_ids = {row["question_id"] for row in val_info}
        if not val_ids or len(val_ids) != len(val_info) or not val_ids <= positions.keys():
            raise ValueError("The validation file must contain distinct questions from the training pool.")
        ensure_disjoint(val_ids, train_ids, "Validation and GRPO train overlap")
        ensure_disjoint(val_ids, test_ids, "Validation and test overlap")
        print(args.validation_file.resolve())
        return

    candidates = positions.keys() - train_ids - test_ids
    if not 0 < args.size <= len(candidates):
        raise ValueError(f"Cannot draw {args.size} validation questions from {len(candidates)} available training questions.")
    selected = sorted(candidates, key=lambda qid: (sha256(f"{args.seed}:{qid}".encode()).digest(), qid))
    validation = pool.take([positions[qid] for qid in selected[:args.size]])
    metadata = validation["extra_info"].to_pylist()
    for row in metadata:
        row["split"] = "val"
    column = validation.schema.get_field_index("extra_info")
    validation = validation.set_column(column, validation.schema.field(column),
                                       pa.array(metadata, type=validation.schema.field(column).type))

    inputs = (args.train_pool, args.train, args.test_questions)
    if args.remaining_train:
        remaining = candidates - set(selected[:args.size])
        if not remaining:
            raise ValueError("At least one training question must remain after validation is drawn.")
        if args.remaining_train.resolve() == args.output.resolve():
            raise ValueError("Training and validation require different output paths.")
        write_parquet(pool.take(sorted(positions[qid] for qid in remaining)), args.remaining_train, (*inputs, args.output))
    write_parquet(validation, args.output, (*inputs, args.remaining_train))
    print(args.output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    teacher = commands.add_parser("check-teacher")
    teacher.add_argument("--questions", type=Path, required=True)
    teacher.add_argument("--test-questions", type=Path, default=TEST_QUESTIONS)
    test = commands.add_parser("check-test")
    test.add_argument("--questions", type=Path, required=True)
    validation = commands.add_parser("validation")
    validation.add_argument("--train-pool", type=Path, required=True)
    source = validation.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=Path)
    source.add_argument("--remaining-train", type=Path)
    validation.add_argument("--train-size", type=int, default=RL_TRAIN_SIZE)
    validation.add_argument("--test-questions", type=Path, default=TEST_QUESTIONS)
    validation_paths = validation.add_mutually_exclusive_group(required=True)
    validation_paths.add_argument("--output", type=Path)
    validation_paths.add_argument("--validation-file", type=Path)
    validation.add_argument("--size", type=int, default=20)
    validation.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.command == "validation":
            if args.remaining_train and args.validation_file:
                parser.error("--remaining-train requires --output")
            prepare_validation(args)
        elif args.command == "check-test":
            questions_by_id(args.questions, TEST_SIZE)
        else:
            teacher_ids = questions_by_id(args.questions, TEACHER_SIZE).keys()
            test_ids = questions_by_id(args.test_questions, TEST_SIZE).keys()
            ensure_disjoint(teacher_ids, test_ids, "Teacher and test overlap")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
