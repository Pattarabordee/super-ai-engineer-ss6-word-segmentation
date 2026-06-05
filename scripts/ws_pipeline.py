#!/usr/bin/env python
"""CPU-first Thai word segmentation pipeline for the SS6 hackathon.

Subcommands:
  prepare  Convert LST20 tokens into character-label JSONL.
  train    Train dictionary or SGD-based models and evaluate locally.
  predict  Create a Kaggle submission for ws_test.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score

LABELS = ["B_WORD", "I_WORD", "E_WORD"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = {i: label for label, i in LABEL_TO_ID.items()}
FIELDS = ["id", "fname", "tokens", "pos_tags", "ner_tags", "clause_tags"]
DEFAULT_INPUT_DIR = Path("data/lst20")
DEFAULT_PROCESSED_DIR = Path("data/processed/ws")
DEFAULT_MODEL_DIR = Path("models/ws")
DEFAULT_SUBMISSION = Path("submissions/submission_best_dictionary.csv")
DEFAULT_TEST_TEXT = Path("ws_test.txt")
DEFAULT_SAMPLE_SUBMISSION = Path("ws_sample_submission.csv")
EXPECTED_TEST_NON_WS = 35182


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def save_pickle(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def clean_token(token: str) -> str:
    return "".join(ch for ch in token if not ch.isspace())


def labels_for_len(n: int) -> List[str]:
    if n <= 0:
        return []
    if n == 1:
        return ["B_WORD"]
    if n == 2:
        return ["B_WORD", "E_WORD"]
    return ["B_WORD"] + ["I_WORD"] * (n - 2) + ["E_WORD"]


def chars_labels_from_tokens(tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
    chars: List[str] = []
    labels: List[str] = []
    for token in tokens:
        token_chars = list(clean_token(token))
        chars.extend(token_chars)
        labels.extend(labels_for_len(len(token_chars)))
    return chars, labels


def word_lengths_to_labels(lengths: Sequence[int]) -> List[str]:
    labels: List[str] = []
    for length in lengths:
        labels.extend(labels_for_len(length))
    return labels


def non_ws_positions(text: str) -> List[int]:
    return [i + 1 for i, ch in enumerate(text) if not ch.isspace()]


def non_ws_text(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def read_submission_ids(sample_path: Path) -> List[int]:
    with sample_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(row["Id"]) for row in rows]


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


def build_dictionary(input_dir: Path, splits: Sequence[str], max_word_len: int) -> Counter:
    counts: Counter = Counter()
    for split in splits:
        for row in read_jsonl(input_dir / f"{split}.jsonl"):
            for token in row["tokens"]:
                word = clean_token(token)
                if word and len(word) <= max_word_len:
                    counts[word] += 1
    return counts


def build_label_counts(input_dir: Path, splits: Sequence[str]) -> Counter:
    counts: Counter = Counter()
    for split in splits:
        for row in read_jsonl(input_dir / f"{split}.jsonl"):
            for token in row["tokens"]:
                counts.update(labels_for_len(len(clean_token(token))))
    return counts


def dictionary_scores(counts: Counter, dict_bonus: float, word_len_bonus: float) -> Dict[str, float]:
    return {
        word: math.log(freq + 1.0) + dict_bonus + word_len_bonus * len(word)
        for word, freq in counts.items()
    }


def build_score_trie(scores: Dict[str, float]) -> dict:
    root: dict = {}
    for word, score in scores.items():
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node["_score"] = score
    return root


def segment_dictionary(
    text: str,
    score_trie: dict,
    max_word_len: int,
    unk_penalty: float,
    fallback_run_bonus: float,
) -> List[int]:
    n = len(text)
    dp = [-1e18] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        if dp[i] <= -1e17:
            continue
        current_kind = char_kind(text[i])
        if current_kind != "thai_mark" or i == 0:
            fallback_score = dp[i] + unk_penalty
            if fallback_score > dp[i + 1]:
                dp[i + 1] = fallback_score
                back[i + 1] = 1
        if current_kind in {"alpha", "digit"}:
            j = i + 1
            while j < n and char_kind(text[j]) == current_kind:
                j += 1
            for end in range(i + 2, j + 1):
                length = end - i
                run_score = dp[i] + unk_penalty + fallback_run_bonus * length
                if run_score > dp[end]:
                    dp[end] = run_score
                    back[end] = length
        if current_kind == "thai":
            j = i + 1
            while j < n and char_kind(text[j]) == "thai_mark":
                j += 1
            for end in range(i + 2, j + 1):
                length = end - i
                run_score = dp[i] + unk_penalty
                if run_score > dp[end]:
                    dp[end] = run_score
                    back[end] = length
        upper = min(n, i + max_word_len)
        if current_kind == "thai_mark":
            continue
        node = score_trie
        for j in range(i, upper):
            node = node.get(text[j])
            if node is None:
                break
            score = node.get("_score")
            if score is None:
                continue
            candidate = dp[i] + score
            end = j + 1
            if candidate > dp[end]:
                dp[end] = candidate
                back[end] = end - i
    lengths: List[int] = []
    i = n
    while i > 0:
        length = back[i] or 1
        lengths.append(length)
        i -= length
    lengths.reverse()
    return lengths


def labels_from_dictionary(
    chars: Sequence[str],
    score_trie: dict,
    max_word_len: int,
    unk_penalty: float,
    fallback_run_bonus: float,
) -> List[str]:
    lengths = segment_dictionary(
        "".join(chars),
        score_trie,
        max_word_len,
        unk_penalty,
        fallback_run_bonus,
    )
    labels = word_lengths_to_labels(lengths)
    if len(labels) != len(chars):
        raise RuntimeError(f"Dictionary decoder length mismatch: {len(labels)} != {len(chars)}")
    return labels


def max_match_lengths(chars: Sequence[str], index: int, word_set: set, max_word_len: int) -> Tuple[int, int]:
    n = len(chars)
    max_start = 0
    max_end = 0
    upper = min(max_word_len, n - index)
    for length in range(1, upper + 1):
        if "".join(chars[index : index + length]) in word_set:
            max_start = length
    upper = min(max_word_len, index + 1)
    for length in range(1, upper + 1):
        if "".join(chars[index - length + 1 : index + 1]) in word_set:
            max_end = length
    return max_start, max_end


def char_features(chars: Sequence[str], index: int, word_set: set, max_word_len: int) -> Dict[str, float]:
    n = len(chars)
    ch = chars[index]
    prev1 = chars[index - 1] if index >= 1 else "<BOS>"
    prev2 = chars[index - 2] if index >= 2 else "<BOS2>"
    next1 = chars[index + 1] if index + 1 < n else "<EOS>"
    next2 = chars[index + 2] if index + 2 < n else "<EOS2>"
    max_start, max_end = max_match_lengths(chars, index, word_set, max_word_len)
    feats = {
        f"c0={ch}": 1.0,
        f"p1={prev1}": 1.0,
        f"p2={prev2}": 1.0,
        f"n1={next1}": 1.0,
        f"n2={next2}": 1.0,
        f"p1c0={prev1}{ch}": 1.0,
        f"c0n1={ch}{next1}": 1.0,
        f"kind0={char_kind(ch)}": 1.0,
        f"kindp1={char_kind(prev1) if not prev1.startswith('<') else prev1}": 1.0,
        f"kindn1={char_kind(next1) if not next1.startswith('<') else next1}": 1.0,
        f"start_len={min(max_start, 10)}": 1.0,
        f"end_len={min(max_end, 10)}": 1.0,
        "bos": 1.0 if index == 0 else 0.0,
        "eos": 1.0 if index == n - 1 else 0.0,
    }
    if max_start > 0:
        feats["dict_can_start"] = 1.0
    if max_end > 0:
        feats["dict_can_end"] = 1.0
    if ch in "-–—_/.,:;()[]{}\"'":
        feats["is_separatorish"] = 1.0
    return feats


def iter_feature_batches(
    input_dir: Path,
    splits: Sequence[str],
    word_set: set,
    max_word_len: int,
    batch_size: int,
    max_chars: int,
) -> Iterator[Tuple[List[dict], List[int]]]:
    features: List[dict] = []
    labels: List[int] = []
    seen = 0
    for split in splits:
        for row in read_jsonl(input_dir / f"{split}.jsonl"):
            chars, row_labels = chars_labels_from_tokens(row["tokens"])
            for i, label in enumerate(row_labels):
                features.append(char_features(chars, i, word_set, max_word_len))
                labels.append(LABEL_TO_ID[label])
                seen += 1
                if len(features) >= batch_size:
                    yield features, labels
                    features, labels = [], []
                if max_chars and seen >= max_chars:
                    if features:
                        yield features, labels
                    return
    if features:
        yield features, labels


def classifier_probabilities(bundle: dict, chars: Sequence[str], batch_size: int) -> np.ndarray:
    hasher: FeatureHasher = bundle["hasher"]
    clf: SGDClassifier = bundle["classifier"]
    word_set = set(bundle["dictionary_counts"].keys())
    max_word_len = bundle["max_word_len"]
    probs: List[np.ndarray] = []
    for start in range(0, len(chars), batch_size):
        feats = [char_features(chars, i, word_set, max_word_len) for i in range(start, min(len(chars), start + batch_size))]
        matrix = hasher.transform(feats)
        batch_probs = clf.predict_proba(matrix)
        aligned = np.zeros((len(feats), len(LABELS)), dtype=np.float64)
        for col, class_id in enumerate(clf.classes_):
            aligned[:, int(class_id)] = batch_probs[:, col]
        probs.append(aligned)
    return np.vstack(probs) if probs else np.zeros((0, len(LABELS)), dtype=np.float64)


def labels_from_classifier(bundle: dict, chars: Sequence[str], batch_size: int) -> List[str]:
    probs = classifier_probabilities(bundle, chars, batch_size)
    ids = probs.argmax(axis=1)
    return [ID_TO_LABEL[int(i)] for i in ids]


def labels_from_hybrid(bundle: dict, chars: Sequence[str], batch_size: int) -> List[str]:
    text = "".join(chars)
    n = len(chars)
    counts = Counter(bundle["dictionary_counts"])
    score_trie = bundle.get("_score_trie")
    if score_trie is None:
        scores = dictionary_scores(counts, bundle["dict_bonus"], bundle["word_len_bonus"])
        score_trie = build_score_trie(scores)
        bundle["_score_trie"] = score_trie
    max_word_len = bundle["max_word_len"]
    unk_penalty = bundle["unk_penalty"]
    clf_weight = bundle["classifier_weight"]
    probs = np.clip(classifier_probabilities(bundle, chars, batch_size), 1e-9, 1.0)
    logp = np.log(probs)
    dp = [-1e18] * (n + 1)
    back = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        if dp[i] <= -1e17:
            continue
        one_score = dp[i] + unk_penalty + clf_weight * logp[i, LABEL_TO_ID["B_WORD"]]
        if one_score > dp[i + 1]:
            dp[i + 1] = one_score
            back[i + 1] = 1
        upper = min(n, i + max_word_len)
        for j in range(i + 1, upper + 1):
            word = text[i:j]
            node = score_trie
            for ch in word:
                node = node.get(ch) if node is not None else None
            dict_score = node.get("_score") if node is not None else None
            if dict_score is None:
                continue
            label_ids = [LABEL_TO_ID[label] for label in labels_for_len(j - i)]
            clf_score = float(sum(logp[pos, label_ids[pos - i]] for pos in range(i, j)))
            candidate = dp[i] + dict_score + clf_weight * clf_score
            if candidate > dp[j]:
                dp[j] = candidate
                back[j] = j - i
    lengths: List[int] = []
    i = n
    while i > 0:
        length = back[i] or 1
        lengths.append(length)
        i -= length
    lengths.reverse()
    labels = word_lengths_to_labels(lengths)
    if len(labels) != n:
        raise RuntimeError(f"Hybrid decoder length mismatch: {len(labels)} != {n}")
    return labels


def evaluate_model(bundle: dict, input_dir: Path, split: str, batch_size: int) -> dict:
    y_true: List[str] = []
    y_pred: List[str] = []
    for row in read_jsonl(input_dir / f"{split}.jsonl"):
        chars, labels = chars_labels_from_tokens(row["tokens"])
        pred = predict_labels(bundle, chars, batch_size)
        y_true.extend(labels)
        y_pred.extend(pred)
    macro = f1_score(y_true, y_pred, labels=LABELS, average="macro")
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {"split": split, "macro_f1": macro, "classification_report": report, "n_chars": len(y_true)}


def predict_labels(bundle: dict, chars: Sequence[str], batch_size: int) -> List[str]:
    stage = bundle["stage"]
    if stage == "dictionary":
        counts = Counter(bundle["dictionary_counts"])
        score_trie = bundle.get("_score_trie")
        if score_trie is None:
            scores = dictionary_scores(counts, bundle["dict_bonus"], bundle["word_len_bonus"])
            score_trie = build_score_trie(scores)
            bundle["_score_trie"] = score_trie
        return labels_from_dictionary(
            chars,
            score_trie,
            bundle["max_word_len"],
            bundle["unk_penalty"],
            bundle.get("fallback_run_bonus", 0.0),
        )
    if stage == "sgd":
        return labels_from_classifier(bundle, chars, batch_size)
    if stage == "hybrid":
        return labels_from_hybrid(bundle, chars, batch_size)
    raise ValueError(f"Unknown stage: {stage}")


def predict_text_labels(bundle: dict, text: str, batch_size: int) -> Tuple[List[int], List[str]]:
    """Predict labels for non-whitespace characters without crossing whitespace.

    Kaggle omits whitespace rows from the submission, but the original 1-based
    Ids still refer to positions in ``ws_test.txt``. Treating whitespace as a
    hard boundary prevents the decoder from forming words across visible spaces.
    """
    ids: List[int] = []
    labels: List[str] = []
    chunk_ids: List[int] = []
    chunk_chars: List[str] = []

    def flush_chunk() -> None:
        if not chunk_chars:
            return
        chunk_labels = predict_labels(bundle, chunk_chars, batch_size)
        if len(chunk_labels) != len(chunk_ids):
            raise RuntimeError(
                f"Prediction chunk length mismatch: {len(chunk_labels)} != {len(chunk_ids)}"
            )
        ids.extend(chunk_ids)
        labels.extend(chunk_labels)
        chunk_ids.clear()
        chunk_chars.clear()

    for position, ch in enumerate(text, start=1):
        if ch.isspace():
            flush_chunk()
            continue
        chunk_ids.append(position)
        chunk_chars.append(ch)
    flush_chunk()
    return ids, labels


def validate_submission(path: Path, test_text_path: Path, sample_path: Path) -> dict:
    text = test_text_path.read_text(encoding="utf-8")
    expected_ids = non_ws_positions(text)
    sample_ids = read_submission_ids(sample_path)
    if sample_ids != expected_ids:
        raise RuntimeError("Sample submission Ids do not match non-whitespace positions from ws_test.txt")
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [int(row["Id"]) for row in rows]
    preds = [row["Predicted"] for row in rows]
    invalid = sorted(set(preds) - set(LABELS))
    if ids != expected_ids:
        raise RuntimeError("Submission Ids do not match non-whitespace positions from ws_test.txt")
    if len(rows) != EXPECTED_TEST_NON_WS:
        raise RuntimeError(f"Expected {EXPECTED_TEST_NON_WS} rows, found {len(rows)}")
    if any(not pred for pred in preds):
        raise RuntimeError("Submission contains blank predictions")
    if invalid:
        raise RuntimeError(f"Submission contains invalid labels: {invalid}")
    return {"rows": len(rows), "last_id": ids[-1], "labels": dict(Counter(preds))}


def cmd_prepare(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"splits": {}, "label_rule": "1=B, 2=B/E, >=3=B/I*/E, whitespace skipped"}
    for split in args.splits:
        in_path = args.input_dir / f"{split}.jsonl"
        out_path = args.output_dir / f"{split}.char.jsonl"
        rows = 0
        chars_total = 0
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for row in read_jsonl(in_path):
                chars, labels = chars_labels_from_tokens(row["tokens"])
                record = {"id": row["id"], "fname": row["fname"], "chars": chars, "labels": labels}
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                rows += 1
                chars_total += len(chars)
        metadata["splits"][split] = {"rows": rows, "chars": chars_total, "path": str(out_path)}
        print(f"prepared split={split} rows={rows} chars={chars_total} path={out_path}")
    write_json(args.output_dir / "metadata.json", metadata)


def cmd_train(args: argparse.Namespace) -> None:
    train_splits = tuple(args.train_splits.split(","))
    counts = build_dictionary(args.input_dir, train_splits, args.max_word_len)
    bundle = {
        "stage": args.stage,
        "dictionary_counts": dict(counts),
        "max_word_len": args.max_word_len,
        "dict_bonus": args.dict_bonus,
        "word_len_bonus": args.word_len_bonus,
        "unk_penalty": args.unk_penalty,
        "fallback_run_bonus": args.fallback_run_bonus,
        "classifier_weight": args.classifier_weight,
        "labels": LABELS,
    }
    print(f"dictionary_words={len(counts)} train_splits={train_splits}")
    if args.stage in {"sgd", "hybrid"}:
        word_set = set(counts.keys())
        label_counts = build_label_counts(args.input_dir, train_splits)
        total_labels = sum(label_counts.values())
        class_weight = {
            LABEL_TO_ID[label]: total_labels / (len(LABELS) * label_counts[label])
            for label in LABELS
            if label_counts[label] > 0
        }
        hasher = FeatureHasher(n_features=args.n_features, input_type="dict", alternate_sign=False)
        clf = SGDClassifier(
            loss="log_loss",
            alpha=args.alpha,
            class_weight=class_weight,
            random_state=args.seed,
            learning_rate="optimal",
        )
        total = 0
        first = True
        for feats, labels in iter_feature_batches(
            args.input_dir,
            train_splits,
            word_set,
            args.max_word_len,
            args.batch_size,
            args.max_train_chars,
        ):
            matrix = hasher.transform(feats)
            y = np.asarray(labels, dtype=np.int64)
            if first:
                clf.partial_fit(matrix, y, classes=np.asarray([0, 1, 2], dtype=np.int64))
                first = False
            else:
                clf.partial_fit(matrix, y)
            total += len(labels)
            if total % args.progress_every < args.batch_size:
                print(f"trained_chars={total}")
        bundle["hasher"] = hasher
        bundle["classifier"] = clf
        bundle["trained_chars"] = total
        print(f"trained_chars={total}")
    if args.stage == "sgd":
        bundle["stage"] = "sgd"
    elif args.stage == "hybrid":
        bundle["stage"] = "hybrid"
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    save_pickle(args.model_out, bundle)
    print(f"saved_model={args.model_out}")
    if args.eval_split and args.eval_split.lower() not in {"none", "null", "false", "off"}:
        metrics = evaluate_model(bundle, args.input_dir, args.eval_split, args.batch_size)
        metrics_path = args.model_out.with_suffix(".metrics.json")
        write_json(metrics_path, metrics)
        print(f"eval_split={args.eval_split} macro_f1={metrics['macro_f1']:.6f} chars={metrics['n_chars']}")
        print(f"saved_metrics={metrics_path}")


def cmd_predict(args: argparse.Namespace) -> None:
    bundle = load_pickle(args.model)
    text = args.test_text.read_text(encoding="utf-8")
    ids, labels = predict_text_labels(bundle, text, args.batch_size)
    if len(labels) != EXPECTED_TEST_NON_WS:
        raise RuntimeError(f"Expected {EXPECTED_TEST_NON_WS} non-whitespace chars, found {len(labels)}")
    if len(labels) != len(ids):
        raise RuntimeError(f"Prediction length mismatch: {len(labels)} != {len(ids)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Id", "Predicted"])
        writer.writeheader()
        for row_id, label in zip(ids, labels):
            writer.writerow({"Id": row_id, "Predicted": label})
    result = validate_submission(args.output, args.test_text, args.sample_submission)
    print(f"wrote_submission={args.output} rows={result['rows']} last_id={result['last_id']} labels={result['labels']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Thai word segmentation hackathon pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Convert LST20 JSONL tokens to char-label JSONL")
    prepare.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    prepare.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    prepare.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    prepare.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="Train dictionary, sgd, or hybrid model")
    train.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    train.add_argument("--stage", choices=["dictionary", "sgd", "hybrid"], default="dictionary")
    train.add_argument("--train-splits", default="train")
    train.add_argument("--eval-split", default="validation")
    train.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_DIR / "dictionary.joblib")
    train.add_argument("--max-word-len", type=int, default=80)
    train.add_argument("--dict-bonus", type=float, default=-12.0)
    train.add_argument("--word-len-bonus", type=float, default=0.25)
    train.add_argument("--unk-penalty", type=float, default=-8.0)
    train.add_argument("--fallback-run-bonus", type=float, default=0.5)
    train.add_argument("--classifier-weight", type=float, default=1.0)
    train.add_argument("--batch-size", type=int, default=50000)
    train.add_argument("--n-features", type=int, default=2**20)
    train.add_argument("--alpha", type=float, default=1e-6)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-train-chars", type=int, default=0, help="0 means all training chars")
    train.add_argument("--progress-every", type=int, default=1000000)
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="Create and validate submission CSV")
    predict.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR / "dictionary_best_final.joblib")
    predict.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    predict.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE_SUBMISSION)
    predict.add_argument("--output", type=Path, default=DEFAULT_SUBMISSION)
    predict.add_argument("--batch-size", type=int, default=50000)
    predict.set_defaults(func=cmd_predict)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
