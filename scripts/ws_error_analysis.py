#!/usr/bin/env python
"""Analyze validation errors for the word-segmentation pipeline."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Sequence

DEFAULT_MODEL = Path("models/ws/dictionary_tuned_db12_len80.joblib")
DEFAULT_INPUT_DIR = Path("data/lst20")
DEFAULT_OUTPUT = Path("models/ws/error_analysis_validation.csv")


def load_pipeline():
    spec = importlib.util.spec_from_file_location("ws_pipeline", "scripts/ws_pipeline.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load scripts/ws_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def char_kind(ch: str) -> str:
    cat = unicodedata.category(ch)
    if "\u0e00" <= ch <= "\u0e7f":
        if cat.startswith("M"):
            return "thai_mark"
        return "thai"
    if ch.isdigit():
        return "digit"
    if ch.isalpha():
        return "alpha"
    if cat.startswith("P"):
        return "punct"
    if cat.startswith("S"):
        return "symbol"
    return cat[:1]


def error_context(chars: Sequence[str], index: int, radius: int = 8) -> str:
    start = max(0, index - radius)
    end = min(len(chars), index + radius + 1)
    return "".join(chars[start:end])


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze validation prediction errors")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=50000)
    parser.add_argument("--max-examples", type=int, default=200)
    args = parser.parse_args()

    ws = load_pipeline()
    bundle = ws.load_pickle(args.model)
    confusion = Counter()
    by_kind = defaultdict(lambda: Counter(total=0, errors=0))
    by_true = defaultdict(lambda: Counter(total=0, errors=0))
    examples: List[dict] = []
    total = 0
    errors = 0

    for row in ws.read_jsonl(args.input_dir / f"{args.split}.jsonl"):
        chars, gold = ws.chars_labels_from_tokens(row["tokens"])
        pred = ws.predict_labels(bundle, chars, args.batch_size)
        for index, (char, y_true, y_pred) in enumerate(zip(chars, gold, pred)):
            total += 1
            kind = char_kind(char)
            by_kind[kind]["total"] += 1
            by_true[y_true]["total"] += 1
            confusion[(y_true, y_pred)] += 1
            if y_true == y_pred:
                continue
            errors += 1
            by_kind[kind]["errors"] += 1
            by_true[y_true]["errors"] += 1
            if len(examples) < args.max_examples:
                examples.append(
                    {
                        "fname": row["fname"],
                        "index": index,
                        "char": char,
                        "kind": kind,
                        "true": y_true,
                        "pred": y_pred,
                        "context": error_context(chars, index),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["fname", "index", "char", "kind", "true", "pred", "context"],
        )
        writer.writeheader()
        writer.writerows(examples)

    summary = {
        "split": args.split,
        "model": str(args.model),
        "total": total,
        "errors": errors,
        "accuracy": (total - errors) / total if total else 0.0,
        "by_true": {
            key: {
                "total": value["total"],
                "errors": value["errors"],
                "error_rate": value["errors"] / value["total"] if value["total"] else 0.0,
            }
            for key, value in sorted(by_true.items())
        },
        "by_kind": {
            key: {
                "total": value["total"],
                "errors": value["errors"],
                "error_rate": value["errors"] / value["total"] if value["total"] else 0.0,
            }
            for key, value in sorted(by_kind.items())
        },
        "confusion": {f"{true}->{pred}": count for (true, pred), count in sorted(confusion.items())},
        "examples_path": str(args.output),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "error_analysis "
        f"split={args.split} "
        f"total={total} "
        f"errors={errors} "
        f"accuracy={summary['accuracy']:.6f} "
        f"summary={summary_path} "
        f"examples={args.output}"
    )


if __name__ == "__main__":
    main()
