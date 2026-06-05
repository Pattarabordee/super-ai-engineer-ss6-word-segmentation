#!/usr/bin/env python
"""V3 character model variants for Thai word segmentation.

The current best leaderboard direction is the adaptive dictionary submission.
This script adds a model axis without changing that baseline:

1. Train a hashed character-level logistic model on LST20 labels.
2. Decode with legal B/I/E transitions.
3. For final submissions, use a guarded Viterbi decoder that stays close to the
   best adaptive dictionary labels unless the classifier evidence is strong.

All inputs are local workspace files. No third-party APIs or private data are
used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import pickle
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / "scripts" / "ws_pipeline.py"

spec = importlib.util.spec_from_file_location("ws_pipeline", PIPELINE_PATH)
ws = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ws)

LABELS = ws.LABELS
LABEL_TO_ID = ws.LABEL_TO_ID
ID_TO_LABEL = ws.ID_TO_LABEL
CLASSES = np.asarray([0, 1, 2], dtype=np.int64)

DEFAULT_INPUT_DIR = ROOT / "data" / "lst20"
DEFAULT_MODEL_DIR = ROOT / "models" / "ws"
DEFAULT_OUTPUT_DIR = ROOT / "submissions" / "variants"
DEFAULT_ZIP_DIR = ROOT / "artifacts" / "variants"
DEFAULT_EXPERIMENT_DIR = ROOT / "experiments"
DEFAULT_TEST_TEXT = ROOT / "ws_test.txt"
DEFAULT_SAMPLE = ROOT / "ws_sample_submission.csv"
DEFAULT_BASELINE = ROOT / "submissions" / "submission_best.csv"
DEFAULT_PEAK = ROOT / "submissions" / "variants" / "v_adapt_peak_k350_w12.csv"
DEFAULT_LEDGER = ROOT / "experiments" / "leaderboard_ledger.csv"

LEDGER_FIELDS = [
    "variant",
    "kind",
    "hypothesis",
    "config_json",
    "diff_vs_baseline",
    "label_counts_json",
    "submission_path",
    "zip_path",
    "sha256",
    "public_score",
    "private_score",
    "decision",
    "notes",
]

GUARD_BONUSES = [20.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 3.0]
TRANSITIONS = {
    LABEL_TO_ID["B_WORD"]: (LABEL_TO_ID["B_WORD"], LABEL_TO_ID["E_WORD"], LABEL_TO_ID["I_WORD"]),
    LABEL_TO_ID["I_WORD"]: (LABEL_TO_ID["I_WORD"], LABEL_TO_ID["E_WORD"]),
    LABEL_TO_ID["E_WORD"]: (LABEL_TO_ID["B_WORD"],),
}
VALID_ENDS = (LABEL_TO_ID["B_WORD"], LABEL_TO_ID["E_WORD"])


def guard_bonuses(args: argparse.Namespace) -> list[float]:
    return [float(part.strip()) for part in args.guard_bonuses.split(",") if part.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_workspace(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def save_pickle(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def read_submission(path: Path) -> tuple[list[int], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(row["Id"]) for row in rows], [row["Predicted"] for row in rows]


def write_submission(path: Path, ids: Sequence[int], labels: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Id", "Predicted"])
        writer.writeheader()
        for row_id, label in zip(ids, labels):
            writer.writerow({"Id": row_id, "Predicted": label})


def zip_submission(csv_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=csv_path.name)


def read_ledger(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["variant"]: row for row in csv.DictReader(f)}


def write_ledger(path: Path, rows_by_variant: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        for variant in sorted(rows_by_variant):
            row = rows_by_variant[variant]
            writer.writerow({field: row.get(field, "") for field in LEDGER_FIELDS})


def build_count_trie(counts: Counter, max_word_len: int) -> dict:
    root: dict = {}
    for word, freq in counts.items():
        if not word or len(word) > max_word_len:
            continue
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node["_freq"] = float(freq)
    return root


def bucket(value: float, cuts: Sequence[float]) -> int:
    for index, cut in enumerate(cuts):
        if value <= cut:
            return index
    return len(cuts)


def match_arrays(chars: Sequence[str], trie: dict, max_word_len: int) -> dict[str, list[float]]:
    n = len(chars)
    start_len = [0] * n
    end_len = [0] * n
    start_score = [0.0] * n
    end_score = [0.0] * n
    for i in range(n):
        node = trie
        upper = min(n, i + max_word_len)
        for j in range(i, upper):
            node = node.get(chars[j])
            if node is None:
                break
            freq = node.get("_freq")
            if freq is None:
                continue
            length = j - i + 1
            score = math.log1p(freq)
            if length > start_len[i]:
                start_len[i] = length
            if score > start_score[i]:
                start_score[i] = score
            if length > end_len[j]:
                end_len[j] = length
            if score > end_score[j]:
                end_score[j] = score
    return {
        "start_len": start_len,
        "end_len": end_len,
        "start_score": start_score,
        "end_score": end_score,
    }


def kind_at(chars: Sequence[str], index: int) -> str:
    if index < 0:
        return f"BOS{-index}"
    if index >= len(chars):
        return f"EOS{index - len(chars) + 1}"
    return ws.char_kind(chars[index])


def char_at(chars: Sequence[str], index: int) -> str:
    if index < 0:
        return f"<BOS{-index}>"
    if index >= len(chars):
        return f"<EOS{index - len(chars) + 1}>"
    return chars[index]


def sequence_features(chars: Sequence[str], trie: dict, max_word_len: int) -> list[dict[str, float]]:
    n = len(chars)
    matches = match_arrays(chars, trie, max_word_len)
    features: list[dict[str, float]] = []
    score_cuts = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]

    for i, ch in enumerate(chars):
        feats: dict[str, float] = {
            "bias": 1.0,
            f"seq_len_bin={bucket(n, [5, 10, 20, 40, 80, 160])}": 1.0,
            f"pos_head={min(i, 5)}": 1.0,
            f"pos_tail={min(n - i - 1, 5)}": 1.0,
            f"start_len={min(matches['start_len'][i], 12)}": 1.0,
            f"end_len={min(matches['end_len'][i], 12)}": 1.0,
            f"start_score={bucket(matches['start_score'][i], score_cuts)}": 1.0,
            f"end_score={bucket(matches['end_score'][i], score_cuts)}": 1.0,
            f"prev_end_len={min(matches['end_len'][i - 1], 12) if i else 0}": 1.0,
            f"next_start_len={min(matches['start_len'][i + 1], 12) if i + 1 < n else 0}": 1.0,
        }
        for offset in range(-3, 4):
            feats[f"c{offset}={char_at(chars, i + offset)}"] = 1.0
            feats[f"k{offset}={kind_at(chars, i + offset)}"] = 1.0
        for offset in range(-2, 3):
            feats[f"bg{offset}={char_at(chars, i + offset)}{char_at(chars, i + offset + 1)}"] = 1.0
            feats[f"kbg{offset}={kind_at(chars, i + offset)}>{kind_at(chars, i + offset + 1)}"] = 1.0
        for offset in range(-1, 2):
            feats[
                f"tg{offset}={char_at(chars, i + offset)}"
                f"{char_at(chars, i + offset + 1)}{char_at(chars, i + offset + 2)}"
            ] = 1.0
        kind = ws.char_kind(ch)
        feats[f"kind0_start={kind}:{min(matches['start_len'][i], 8)}"] = 1.0
        feats[f"kind0_end={kind}:{min(matches['end_len'][i], 8)}"] = 1.0
        if i > 0 and kind == kind_at(chars, i - 1):
            feats["same_kind_prev"] = 1.0
        if i + 1 < n and kind == kind_at(chars, i + 1):
            feats["same_kind_next"] = 1.0
        if kind == "thai_mark":
            feats[f"mark_prev={kind_at(chars, i - 1)}"] = 1.0
            feats[f"mark_next={kind_at(chars, i + 1)}"] = 1.0
        if ch in "-_/.,:;()[]{}\"'":
            feats["separatorish"] = 1.0
        features.append(feats)
    return features


def sequence_features(chars: Sequence[str], trie: dict, max_word_len: int) -> list[dict[str, float]]:
    """Fast character-window features.

    The first V3 attempt used rich dictionary-match features, but that was too
    slow for the CPU-first loop. This override keeps the model axis lightweight:
    the classifier learns local boundary evidence, while the guarded decoder
    keeps the strong adaptive dictionary submission as the anchor.
    """
    n = len(chars)
    if max_word_len > 0 and trie:
        matches = match_arrays(chars, trie, max_word_len)
    else:
        matches = {
            "start_len": [0] * n,
            "end_len": [0] * n,
            "start_score": [0.0] * n,
            "end_score": [0.0] * n,
        }
    score_cuts = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    left_chars = ["<BOS3>", "<BOS2>", "<BOS1>"]
    right_chars = ["<EOS1>", "<EOS2>", "<EOS3>"]
    left_kinds = ["BOS3", "BOS2", "BOS1"]
    right_kinds = ["EOS1", "EOS2", "EOS3"]
    core_chars = list(chars)
    core_kinds = [ws.char_kind(ch) for ch in core_chars]
    ext_chars = left_chars + core_chars + right_chars
    ext_kinds = left_kinds + core_kinds + right_kinds
    features: list[dict[str, float]] = []

    for i, ch in enumerate(core_chars):
        base = i + 3
        kind = core_kinds[i]
        feats: dict[str, float] = {
            "bias": 1.0,
            f"seq_len_bin={bucket(n, [5, 10, 20, 40, 80, 160])}": 1.0,
            f"pos_head={min(i, 5)}": 1.0,
            f"pos_tail={min(n - i - 1, 5)}": 1.0,
            f"start_len={min(matches['start_len'][i], 8)}": 1.0,
            f"end_len={min(matches['end_len'][i], 8)}": 1.0,
            f"start_score={bucket(matches['start_score'][i], score_cuts)}": 1.0,
            f"end_score={bucket(matches['end_score'][i], score_cuts)}": 1.0,
        }
        for offset in range(-3, 4):
            feats[f"c{offset}={ext_chars[base + offset]}"] = 1.0
            feats[f"k{offset}={ext_kinds[base + offset]}"] = 1.0
        for offset in range(-2, 3):
            feats[f"bg{offset}={ext_chars[base + offset]}{ext_chars[base + offset + 1]}"] = 1.0
            feats[f"kbg{offset}={ext_kinds[base + offset]}>{ext_kinds[base + offset + 1]}"] = 1.0
        feats[f"kind0_start={kind}:{min(matches['start_len'][i], 6)}"] = 1.0
        feats[f"kind0_end={kind}:{min(matches['end_len'][i], 6)}"] = 1.0
        if i > 0 and kind == core_kinds[i - 1]:
            feats["same_kind_prev"] = 1.0
        if i + 1 < n and kind == core_kinds[i + 1]:
            feats["same_kind_next"] = 1.0
        if kind == "thai_mark":
            feats[f"mark_prev={ext_kinds[base - 1]}"] = 1.0
            feats[f"mark_next={ext_kinds[base + 1]}"] = 1.0
        if ch in "-_/.,:;()[]{}\"'":
            feats["separatorish"] = 1.0
        features.append(feats)
    return features


def iter_training_batches(
    input_dir: Path,
    splits: Sequence[str],
    trie: dict,
    max_word_len: int,
    batch_size: int,
    max_chars: int,
) -> Iterator[tuple[list[dict[str, float]], list[int]]]:
    feats: list[dict[str, float]] = []
    labels: list[int] = []
    seen = 0
    for split in splits:
        for row in ws.read_jsonl(input_dir / f"{split}.jsonl"):
            chars, row_labels = ws.chars_labels_from_tokens(row["tokens"])
            row_feats = sequence_features(chars, trie, max_word_len)
            for feat, label in zip(row_feats, row_labels):
                feats.append(feat)
                labels.append(LABEL_TO_ID[label])
                seen += 1
                if len(feats) >= batch_size:
                    yield feats, labels
                    feats, labels = [], []
                if max_chars and seen >= max_chars:
                    if feats:
                        yield feats, labels
                    return
    if feats:
        yield feats, labels


def train_char_model(args: argparse.Namespace, splits: Sequence[str], model_path: Path, max_chars: int) -> dict:
    started = time.time()
    if args.feature_word_len > 0:
        counts = ws.build_dictionary(args.input_dir, splits, args.max_word_len)
        trie = build_count_trie(counts, args.feature_word_len)
    else:
        counts = Counter()
        trie = {}
    class_weight = None
    if args.use_class_weight:
        label_counts = ws.build_label_counts(args.input_dir, splits)
        total_labels = sum(label_counts.values())
        class_weight = {
            LABEL_TO_ID[label]: total_labels / (len(LABELS) * label_counts[label])
            for label in LABELS
            if label_counts[label] > 0
        }
    hasher = FeatureHasher(
        n_features=args.n_features,
        input_type="dict",
        alternate_sign=False,
    )
    clf = SGDClassifier(
        loss="log_loss",
        alpha=args.alpha,
        class_weight=class_weight,
        random_state=args.seed,
        learning_rate="optimal",
        average=True,
    )

    first = True
    trained = 0
    for epoch in range(args.epochs):
        epoch_seen = 0
        for feats, labels in iter_training_batches(
            args.input_dir,
            splits,
            trie,
            args.feature_word_len,
            args.batch_size,
            max_chars,
        ):
            matrix = hasher.transform(feats)
            y = np.asarray(labels, dtype=np.int64)
            if first:
                clf.partial_fit(matrix, y, classes=CLASSES)
                first = False
            else:
                clf.partial_fit(matrix, y)
            trained += len(labels)
            epoch_seen += len(labels)
            if trained % args.progress_every < len(labels):
                print(f"trained_chars={trained} epoch={epoch + 1}", flush=True)
        print(f"finished_epoch={epoch + 1} epoch_chars={epoch_seen}", flush=True)

    bundle = {
        "stage": "v3_char_guarded",
        "classifier": clf,
        "hasher": hasher,
        "dictionary_counts": dict(counts),
        "feature_trie": trie,
        "max_word_len": args.max_word_len,
        "feature_word_len": args.feature_word_len,
        "labels": LABELS,
        "trained_splits": list(splits),
        "trained_updates": trained,
        "epochs": args.epochs,
        "alpha": args.alpha,
        "n_features": args.n_features,
        "class_weight": class_weight or {},
        "seconds": round(time.time() - started, 3),
    }
    save_pickle(model_path, bundle)
    print(f"saved_model={model_path} trained_updates={trained} seconds={bundle['seconds']}", flush=True)
    return bundle


def probabilities(bundle: dict, chars: Sequence[str], batch_size: int) -> np.ndarray:
    trie = bundle.get("feature_trie")
    if trie is None:
        trie = build_count_trie(Counter(bundle["dictionary_counts"]), bundle["feature_word_len"])
    feats = sequence_features(chars, trie, bundle["feature_word_len"])
    chunks: list[np.ndarray] = []
    for start in range(0, len(feats), batch_size):
        matrix = bundle["hasher"].transform(feats[start : start + batch_size])
        raw = bundle["classifier"].predict_proba(matrix)
        aligned = np.zeros((matrix.shape[0], len(LABELS)), dtype=np.float64)
        for col, class_id in enumerate(bundle["classifier"].classes_):
            aligned[:, int(class_id)] = raw[:, col]
        chunks.append(aligned)
    return np.vstack(chunks) if chunks else np.zeros((0, len(LABELS)), dtype=np.float64)


def guarded_viterbi(
    probs: np.ndarray,
    baseline_labels: Sequence[str] | None,
    classifier_weight: float,
    agree_bonus: float,
) -> list[str]:
    n = probs.shape[0]
    if n == 0:
        return []
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    dp = np.full((n, len(LABELS)), -1e18, dtype=np.float64)
    back = np.full((n, len(LABELS)), -1, dtype=np.int64)

    base_ids = None
    if baseline_labels is not None:
        base_ids = [LABEL_TO_ID[label] for label in baseline_labels]

    for label_id in range(len(LABELS)):
        if label_id != LABEL_TO_ID["B_WORD"]:
            continue
        bonus = agree_bonus if base_ids is not None and base_ids[0] == label_id else 0.0
        dp[0, label_id] = classifier_weight * logp[0, label_id] + bonus

    for i in range(1, n):
        for prev_id, next_ids in TRANSITIONS.items():
            prev_score = dp[i - 1, prev_id]
            if prev_score <= -1e17:
                continue
            for label_id in next_ids:
                bonus = agree_bonus if base_ids is not None and base_ids[i] == label_id else 0.0
                score = prev_score + classifier_weight * logp[i, label_id] + bonus
                if score > dp[i, label_id]:
                    dp[i, label_id] = score
                    back[i, label_id] = prev_id

    end_id = max(VALID_ENDS, key=lambda label_id: dp[n - 1, label_id])
    ids = [end_id]
    for i in range(n - 1, 0, -1):
        ids.append(int(back[i, ids[-1]]))
    ids.reverse()
    return [ID_TO_LABEL[int(label_id)] for label_id in ids]


def dictionary_bundle(counts: Counter, args: argparse.Namespace) -> dict:
    return {
        "stage": "dictionary",
        "dictionary_counts": dict(counts),
        "max_word_len": args.max_word_len,
        "dict_bonus": args.dict_bonus,
        "word_len_bonus": args.word_len_bonus,
        "unk_penalty": args.unk_penalty,
        "fallback_run_bonus": args.fallback_run_bonus,
        "labels": LABELS,
    }


def evaluate_holdout(bundle: dict, args: argparse.Namespace, eval_split: str) -> dict:
    counts = Counter(bundle["dictionary_counts"])
    base_bundle = dictionary_bundle(counts, args)
    variants = {"v3_direct": {"agree_bonus": 0.0}}
    for bonus in guard_bonuses(args):
        variants[f"v3_guard_ab{str(bonus).replace('.', '_')}"] = {"agree_bonus": bonus}

    y_true: list[str] = []
    y_base: list[str] = []
    y_pred: dict[str, list[str]] = {name: [] for name in variants}
    seen = 0

    for row in ws.read_jsonl(args.input_dir / f"{eval_split}.jsonl"):
        chars, labels = ws.chars_labels_from_tokens(row["tokens"])
        base_labels = ws.predict_labels(base_bundle, chars, args.batch_size)
        probs = probabilities(bundle, chars, args.batch_size)
        y_true.extend(labels)
        y_base.extend(base_labels)
        for name, config in variants.items():
            baseline = None if name == "v3_direct" else base_labels
            pred = guarded_viterbi(
                probs,
                baseline,
                args.classifier_weight,
                config["agree_bonus"],
            )
            y_pred[name].extend(pred)
        seen += len(labels)
        if args.max_eval_chars and seen >= args.max_eval_chars:
            break

    scores = {
        "dictionary_default": {
            "macro_f1": f1_score(y_true, y_base, labels=LABELS, average="macro"),
            "diff_vs_truth": sum(a != b for a, b in zip(y_true, y_base)),
            "label_counts": dict(Counter(y_base)),
        }
    }
    for name, pred in y_pred.items():
        scores[name] = {
            "macro_f1": f1_score(y_true, pred, labels=LABELS, average="macro"),
            "diff_vs_dictionary": sum(a != b for a, b in zip(y_base, pred)),
            "diff_vs_truth": sum(a != b for a, b in zip(y_true, pred)),
            "label_counts": dict(Counter(pred)),
            "classification_report": classification_report(
                y_true,
                pred,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }
    return {
        "eval_split": eval_split,
        "n_chars": len(y_true),
        "classifier_weight": args.classifier_weight,
        "scores": scores,
    }


def iter_text_chunks(
    text: str,
    baseline_by_id: dict[int, str] | None = None,
) -> Iterator[tuple[list[int], list[str], list[str] | None]]:
    ids: list[int] = []
    chars: list[str] = []
    base: list[str] = []

    def emit():
        if not chars:
            return None
        return ids.copy(), chars.copy(), base.copy() if baseline_by_id is not None else None

    for position, ch in enumerate(text, start=1):
        if ch.isspace():
            chunk = emit()
            if chunk is not None:
                yield chunk
            ids.clear()
            chars.clear()
            base.clear()
            continue
        ids.append(position)
        chars.append(ch)
        if baseline_by_id is not None:
            base.append(baseline_by_id[position])
    chunk = emit()
    if chunk is not None:
        yield chunk


def predict_guarded_submission(
    bundle: dict,
    args: argparse.Namespace,
    agree_bonus: float,
    output_csv: Path,
) -> tuple[list[int], list[str]]:
    peak_ids, peak_labels = read_submission(args.peak_submission)
    baseline_by_id = dict(zip(peak_ids, peak_labels))
    text = args.test_text.read_text(encoding="utf-8")
    out_ids: list[int] = []
    out_labels: list[str] = []
    for ids, chars, base_labels in iter_text_chunks(text, baseline_by_id):
        probs = probabilities(bundle, chars, args.batch_size)
        labels = guarded_viterbi(
            probs,
            base_labels,
            args.classifier_weight,
            agree_bonus,
        )
        out_ids.extend(ids)
        out_labels.extend(labels)
    write_submission(output_csv, out_ids, out_labels)
    ws.validate_submission(output_csv, args.test_text, args.sample_submission)
    return out_ids, out_labels


def upsert_ledger_row(
    rows_by_variant: dict[str, dict],
    name: str,
    config: dict,
    csv_path: Path,
    zip_path: Path,
    labels: Sequence[str],
    diff_vs_baseline: int,
    diff_vs_peak: int,
) -> None:
    rows_by_variant[name] = {
        "variant": name,
        "kind": "v3_char_guarded",
        "hypothesis": "Character classifier proposes high-confidence corrections to the adaptive dictionary peak.",
        "config_json": json.dumps(config, sort_keys=True),
        "diff_vs_baseline": str(diff_vs_baseline),
        "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
        "submission_path": rel_workspace(csv_path),
        "zip_path": rel_workspace(zip_path),
        "sha256": sha256(csv_path),
        "public_score": "",
        "private_score": "",
        "decision": "pending_submit_v3_model_axis",
        "notes": f"Diff vs adaptive peak: {diff_vs_peak}. Submit only after checking v3 holdout metrics.",
    }


def write_submit_order(path: Path, generated: list[dict], holdout_metrics: dict | None) -> None:
    lines = [
        "# V3 char guarded submit order",
        "",
        "Current best known private score: `v_adapt_peak_k350_w12 = 0.96099`.",
        "",
    ]
    if holdout_metrics:
        lines.extend(["Holdout macro F1:", ""])
        scores = holdout_metrics["scores"]
        for name, payload in sorted(scores.items()):
            lines.append(f"- `{name}`: `{payload['macro_f1']:.6f}`")
        lines.append("")

    lines.extend(
        [
            "Recommended order:",
            "",
            "| Order | Variant | ZIP | Diff vs peak | Diff vs baseline |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for index, item in enumerate(sorted(generated, key=lambda row: row["diff_vs_peak"]), start=1):
        lines.append(
            f"| {index} | `{item['name']}` | `{item['zip']}` | "
            f"{item['diff_vs_peak']} | {item['diff_vs_baseline']} |"
        )
    lines.extend(
        [
            "",
            "Stop rule:",
            "",
            "- Submit the smallest-diff guarded variants first.",
            "- If the first two variants do not beat `0.96099`, stop this v3 guarded axis.",
            "- If one improves by `>=0.001`, sweep only nearby agree-bonus values.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_holdout(args: argparse.Namespace) -> dict:
    splits = tuple(part.strip() for part in args.holdout_train_splits.split(",") if part.strip())
    bundle = train_char_model(args, splits, args.holdout_model, args.max_holdout_train_chars)
    metrics = evaluate_holdout(bundle, args, args.eval_split)
    write_json(args.holdout_metrics, metrics)
    print(f"saved_holdout_metrics={args.holdout_metrics}")
    for name, score in sorted(metrics["scores"].items()):
        print(f"holdout {name} macro_f1={score['macro_f1']:.6f}")
    return metrics


def cmd_final(args: argparse.Namespace, holdout_metrics: dict | None = None) -> None:
    splits = tuple(part.strip() for part in args.final_train_splits.split(",") if part.strip())
    bundle = train_char_model(args, splits, args.final_model, args.max_final_train_chars)

    base_ids, base_labels = read_submission(args.baseline_submission)
    peak_ids, peak_labels = read_submission(args.peak_submission)
    if base_ids != peak_ids:
        raise RuntimeError("Baseline and adaptive peak Ids differ")

    rows_by_variant = read_ledger(args.ledger)
    generated: list[dict] = []
    for agree_bonus in guard_bonuses(args):
        suffix = str(agree_bonus).replace(".", "_")
        name = f"{args.output_prefix}_ab{suffix}"
        out_csv = args.output_dir / f"{name}.csv"
        out_zip = args.zip_dir / f"{name}.zip"
        ids, labels = predict_guarded_submission(bundle, args, agree_bonus, out_csv)
        if ids != peak_ids:
            raise RuntimeError(f"{name}: output Ids differ from adaptive peak")
        zip_submission(out_csv, out_zip)
        diff_vs_baseline = sum(a != b for a, b in zip(base_labels, labels))
        diff_vs_peak = sum(a != b for a, b in zip(peak_labels, labels))
        config = {
            "agree_bonus": agree_bonus,
            "classifier_weight": args.classifier_weight,
            "decoder": "guarded_viterbi",
            "base_submission": rel_workspace(args.peak_submission),
            "model": rel_workspace(args.final_model),
        }
        upsert_ledger_row(
            rows_by_variant,
            name,
            config,
            out_csv,
            out_zip,
            labels,
            diff_vs_baseline,
            diff_vs_peak,
        )
        generated.append(
            {
                "name": name,
                "zip": rel_workspace(out_zip),
                "diff_vs_baseline": diff_vs_baseline,
                "diff_vs_peak": diff_vs_peak,
            }
        )
        print(f"generated {name} diff_vs_peak={diff_vs_peak} diff_vs_baseline={diff_vs_baseline}")

    write_ledger(args.ledger, rows_by_variant)
    write_submit_order(args.submit_order, generated, holdout_metrics)
    print(f"wrote_ledger={args.ledger}")
    print(f"wrote_submit_order={args.submit_order}")


def cmd_predict_final(args: argparse.Namespace, holdout_metrics: dict | None = None) -> None:
    bundle = load_pickle(args.final_model)
    base_ids, base_labels = read_submission(args.baseline_submission)
    peak_ids, peak_labels = read_submission(args.peak_submission)
    if base_ids != peak_ids:
        raise RuntimeError("Baseline and adaptive peak Ids differ")

    rows_by_variant = read_ledger(args.ledger)
    generated: list[dict] = []
    for agree_bonus in guard_bonuses(args):
        suffix = str(agree_bonus).replace(".", "_")
        name = f"{args.output_prefix}_ab{suffix}"
        out_csv = args.output_dir / f"{name}.csv"
        out_zip = args.zip_dir / f"{name}.zip"
        ids, labels = predict_guarded_submission(bundle, args, agree_bonus, out_csv)
        if ids != peak_ids:
            raise RuntimeError(f"{name}: output Ids differ from adaptive peak")
        zip_submission(out_csv, out_zip)
        diff_vs_baseline = sum(a != b for a, b in zip(base_labels, labels))
        diff_vs_peak = sum(a != b for a, b in zip(peak_labels, labels))
        config = {
            "agree_bonus": agree_bonus,
            "classifier_weight": args.classifier_weight,
            "decoder": "guarded_viterbi",
            "base_submission": rel_workspace(args.peak_submission),
            "model": rel_workspace(args.final_model),
        }
        upsert_ledger_row(
            rows_by_variant,
            name,
            config,
            out_csv,
            out_zip,
            labels,
            diff_vs_baseline,
            diff_vs_peak,
        )
        generated.append(
            {
                "name": name,
                "zip": rel_workspace(out_zip),
                "diff_vs_baseline": diff_vs_baseline,
                "diff_vs_peak": diff_vs_peak,
            }
        )
        print(f"generated {name} diff_vs_peak={diff_vs_peak} diff_vs_baseline={diff_vs_baseline}")

    write_ledger(args.ledger, rows_by_variant)
    write_submit_order(args.submit_order, generated, holdout_metrics)
    print(f"wrote_ledger={args.ledger}")
    print(f"wrote_submit_order={args.submit_order}")


def cmd_run_all(args: argparse.Namespace) -> None:
    metrics = cmd_holdout(args)
    cmd_final(args, metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train V3 char model and generate guarded submissions")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--zip-dir", type=Path, default=DEFAULT_ZIP_DIR)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--baseline-submission", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--peak-submission", type=Path, default=DEFAULT_PEAK)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--submit-order", type=Path, default=DEFAULT_EXPERIMENT_DIR / "v3_char_submit_order.md")
    parser.add_argument("--holdout-model", type=Path, default=DEFAULT_MODEL_DIR / "v3_char_holdout.joblib")
    parser.add_argument("--final-model", type=Path, default=DEFAULT_MODEL_DIR / "v3_char_final.joblib")
    parser.add_argument("--holdout-metrics", type=Path, default=DEFAULT_MODEL_DIR / "v3_char_holdout.metrics.json")
    parser.add_argument("--holdout-train-splits", default="train")
    parser.add_argument("--final-train-splits", default="train,validation,test")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=75000)
    parser.add_argument("--n-features", type=int, default=2**21)
    parser.add_argument("--alpha", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-word-len", type=int, default=80)
    parser.add_argument("--feature-word-len", type=int, default=30)
    parser.add_argument("--dict-bonus", type=float, default=-12.0)
    parser.add_argument("--word-len-bonus", type=float, default=0.25)
    parser.add_argument("--unk-penalty", type=float, default=-8.0)
    parser.add_argument("--fallback-run-bonus", type=float, default=0.5)
    parser.add_argument("--classifier-weight", type=float, default=1.0)
    parser.add_argument("--guard-bonuses", default="20,15,12,10,8,6,4,3")
    parser.add_argument("--output-prefix", default="v3_guard")
    parser.add_argument("--use-class-weight", action="store_true")
    parser.add_argument("--max-holdout-train-chars", type=int, default=0)
    parser.add_argument("--max-final-train-chars", type=int, default=0)
    parser.add_argument("--max-eval-chars", type=int, default=150000)
    parser.add_argument("--progress-every", type=int, default=1000000)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("holdout")
    sub.add_parser("final")
    sub.add_parser("predict-final")
    sub.add_parser("run-all")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "holdout":
        cmd_holdout(args)
    elif args.command == "final":
        cmd_final(args)
    elif args.command == "predict-final":
        cmd_predict_final(args)
    elif args.command == "run-all":
        cmd_run_all(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
