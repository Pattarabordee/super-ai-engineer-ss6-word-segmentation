#!/usr/bin/env python
"""Validate a Thai word-segmentation Kaggle submission.

The challenge CSV omits whitespace rows, but its Id column must still reference
1-based positions in ``ws_test.txt``. This script is a standalone pre-submit
gate so the final CSV can be checked without retraining or predicting.
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

DEFAULT_SUBMISSION = Path("submissions/submission_best_dictionary.csv")
DEFAULT_TEST_TEXT = Path("ws_test.txt")
DEFAULT_SAMPLE_SUBMISSION = Path("ws_sample_submission.csv")
DEFAULT_LABEL_LIST = Path("ws_list.txt")
EXPECTED_ROWS = 35182
EXPECTED_LAST_ID = 37248


def non_ws_positions(text: str) -> List[int]:
    return [index for index, char in enumerate(text, start=1) if not char.isspace()]


def read_labels(path: Path) -> set[str]:
    payload = ast.literal_eval(path.read_text(encoding="utf-8").strip())
    labels = set(payload)
    if not labels:
        raise RuntimeError(f"No labels found in {path}")
    return labels


def read_csv_rows(path: Path) -> Tuple[List[str], List[dict]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def chunk_labels_by_whitespace(text: str, ids: Sequence[int], labels: Sequence[str]) -> Iterable[List[str]]:
    id_to_label = dict(zip(ids, labels))
    chunk: List[str] = []
    for index, char in enumerate(text, start=1):
        if char.isspace():
            if chunk:
                yield chunk
                chunk = []
            continue
        chunk.append(id_to_label[index])
    if chunk:
        yield chunk


def invalid_transition_count(chunks: Iterable[Sequence[str]]) -> int:
    invalid = 0
    for chunk in chunks:
        if not chunk:
            continue
        if chunk[0] != "B_WORD":
            invalid += 1
        previous = None
        for label in chunk:
            if label == "I_WORD" and previous not in {"B_WORD", "I_WORD"}:
                invalid += 1
            if label == "E_WORD" and previous not in {"B_WORD", "I_WORD"}:
                invalid += 1
            if label == "B_WORD" and previous == "I_WORD":
                invalid += 1
            previous = label
        if chunk[-1] == "I_WORD":
            invalid += 1
    return invalid


def validate(args: argparse.Namespace) -> dict:
    allowed_labels = read_labels(args.labels)
    text = args.test_text.read_text(encoding="utf-8")
    expected_ids = non_ws_positions(text)
    sample_header, sample_rows = read_csv_rows(args.sample_submission)
    header, rows = read_csv_rows(args.submission)

    if header != ["Id", "Predicted"]:
        raise RuntimeError(f"Invalid header {header}; expected ['Id', 'Predicted']")
    if sample_header != ["Id", "Predicted"]:
        raise RuntimeError(f"Invalid sample header {sample_header}; expected ['Id', 'Predicted']")
    if len(expected_ids) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} non-whitespace positions, found {len(expected_ids)}")
    if expected_ids[-1] != EXPECTED_LAST_ID:
        raise RuntimeError(f"Expected final non-whitespace Id {EXPECTED_LAST_ID}, found {expected_ids[-1]}")

    sample_ids = [int(row["Id"]) for row in sample_rows]
    submission_ids = [int(row["Id"]) for row in rows]
    predictions = [row["Predicted"] for row in rows]

    if sample_ids != expected_ids:
        raise RuntimeError("Sample submission Ids do not match non-whitespace positions in ws_test.txt")
    if submission_ids != expected_ids:
        raise RuntimeError("Submission Ids do not match non-whitespace positions in ws_test.txt")
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} submission rows, found {len(rows)}")
    if len(set(submission_ids)) != len(submission_ids):
        raise RuntimeError("Submission contains duplicate Id values")

    blank_count = sum(1 for label in predictions if not label)
    invalid_labels = sorted(set(predictions) - allowed_labels)
    if blank_count:
        raise RuntimeError(f"Submission contains {blank_count} blank predictions")
    if invalid_labels:
        raise RuntimeError(f"Submission contains labels outside {sorted(allowed_labels)}: {invalid_labels}")

    transition_errors = invalid_transition_count(
        chunk_labels_by_whitespace(text, submission_ids, predictions)
    )
    if transition_errors:
        raise RuntimeError(f"Submission contains {transition_errors} invalid label transitions")

    return {
        "rows": len(rows),
        "last_id": submission_ids[-1],
        "labels": dict(Counter(predictions)),
        "chunks": sum(1 for _ in chunk_labels_by_whitespace(text, submission_ids, predictions)),
        "transition_errors": transition_errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a word segmentation submission CSV")
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE_SUBMISSION)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABEL_LIST)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = validate(args)
    print(
        "valid_submission "
        f"rows={result['rows']} "
        f"last_id={result['last_id']} "
        f"chunks={result['chunks']} "
        f"transition_errors={result['transition_errors']} "
        f"labels={result['labels']}"
    )


if __name__ == "__main__":
    main()
