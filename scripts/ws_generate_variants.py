
#!/usr/bin/env python
"""Generate controlled submission variants for Thai word segmentation.

This script is intentionally local-only. It imports ``scripts/ws_pipeline.py`` and
uses only LST20-derived model artifacts plus the provided test files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import pickle
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / "scripts" / "ws_pipeline.py"
DEFAULT_MODEL = ROOT / "models" / "ws" / "dictionary_best_final.joblib"
DEFAULT_BASELINE = ROOT / "submissions" / "submission_best.csv"
DEFAULT_TEST_TEXT = ROOT / "ws_test.txt"
DEFAULT_SAMPLE = ROOT / "ws_sample_submission.csv"
VARIANT_DIR = ROOT / "submissions" / "variants"
ARTIFACT_DIR = ROOT / "artifacts" / "variants"
LEDGER = ROOT / "experiments" / "leaderboard_ledger.csv"
BASELINE_PRIVATE = "0.95677"
LABELS = ["B_WORD", "I_WORD", "E_WORD"]

spec = importlib.util.spec_from_file_location("ws_pipeline", PIPELINE_PATH)
ws = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ws)

ROUND1_VARIANTS = [
    {
        "name": "v_split_m10",
        "hypothesis": "Hidden labels need more word boundaries than baseline.",
        "params": {"dict_bonus": -10.0},
        "mode": "space_boundary",
    },
    {
        "name": "v_split_m9",
        "hypothesis": "Stronger more-split test.",
        "params": {"dict_bonus": -9.0},
        "mode": "space_boundary",
    },
    {
        "name": "v_merge_m15",
        "hypothesis": "Hidden labels need fewer word boundaries than baseline.",
        "params": {"dict_bonus": -15.0},
        "mode": "space_boundary",
    },
    {
        "name": "v_merge_m18",
        "hypothesis": "Stronger more-merge test.",
        "params": {"dict_bonus": -18.0},
        "mode": "space_boundary",
    },
    {
        "name": "v_no_ws_boundary",
        "hypothesis": "Whitespace hard boundaries may hurt hidden labels.",
        "params": {},
        "mode": "no_ws_boundary",
    },
    {
        "name": "v_no_fallback_run",
        "hypothesis": "Alpha/digit fallback-run rule may overfit local holdouts.",
        "params": {"fallback_run_bonus": 0.0},
        "mode": "space_boundary",
    },
]

ADAPTIVE_VARIANTS = [
    {"name": "v_adapt_conservative", "top_k": 25, "weight": 1.5},
    {"name": "v_adapt_medium", "top_k": 75, "weight": 3.0},
    {"name": "v_adapt_strong", "top_k": 150, "weight": 6.0},
]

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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def load_submission_labels(path: Path) -> Tuple[List[int], List[str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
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


def predict_variant(bundle: dict, text: str, mode: str, batch_size: int) -> Tuple[List[int], List[str]]:
    if mode == "space_boundary":
        return ws.predict_text_labels(bundle, text, batch_size)
    if mode == "no_ws_boundary":
        ids = ws.non_ws_positions(text)
        chars = list(ws.non_ws_text(text))
        labels = ws.predict_labels(bundle, chars, batch_size)
        return ids, labels
    raise ValueError(f"Unknown variant mode: {mode}")


def validate(path: Path, test_text: Path, sample: Path) -> dict:
    return ws.validate_submission(path, test_text, sample)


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
        for key in sorted(rows_by_variant):
            row = rows_by_variant[key]
            writer.writerow({field: row.get(field, "") for field in LEDGER_FIELDS})


def ensure_baseline_row(rows_by_variant: dict[str, dict], baseline: Path) -> None:
    _, labels = load_submission_labels(baseline)
    rows_by_variant.setdefault(
        "submission_best",
        {
            "variant": "submission_best",
            "kind": "baseline",
            "hypothesis": "Current submitted baseline.",
            "config_json": json.dumps({"source": str(baseline.relative_to(ROOT))}, sort_keys=True),
            "diff_vs_baseline": "0",
            "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
            "submission_path": str(baseline.relative_to(ROOT)).replace("\\", "/"),
            "zip_path": "artifacts/ws_submission_best.zip",
            "sha256": sha256(baseline),
            "public_score": "",
            "private_score": BASELINE_PRIVATE,
            "decision": "baseline_private_score_known",
            "notes": "Private score supplied by user.",
        },
    )


def generate_round1(args: argparse.Namespace) -> None:
    bundle = load_bundle(args.model)
    text = args.test_text.read_text(encoding="utf-8")
    baseline_ids, baseline_labels = load_submission_labels(args.baseline)
    rows_by_variant = read_ledger(args.ledger)
    ensure_baseline_row(rows_by_variant, args.baseline)

    for variant in ROUND1_VARIANTS:
        local_bundle = dict(bundle)
        local_bundle.update(variant["params"])
        local_bundle.pop("_score_trie", None)
        ids, labels = predict_variant(local_bundle, text, variant["mode"], args.batch_size)
        if ids != baseline_ids:
            raise RuntimeError(f"{variant['name']}: Ids differ from baseline")
        out_csv = args.output_dir / f"{variant['name']}.csv"
        write_submission(out_csv, ids, labels)
        validate(out_csv, args.test_text, args.sample_submission)
        out_zip = args.zip_dir / f"{variant['name']}.zip"
        zip_submission(out_csv, out_zip)
        diff = sum(a != b for a, b in zip(baseline_labels, labels))
        config = {"mode": variant["mode"], **variant["params"]}
        rows_by_variant[variant["name"]] = {
            "variant": variant["name"],
            "kind": "round1_controlled_variant",
            "hypothesis": variant["hypothesis"],
            "config_json": json.dumps(config, sort_keys=True),
            "diff_vs_baseline": str(diff),
            "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
            "submission_path": str(out_csv.relative_to(ROOT)).replace("\\", "/"),
            "zip_path": str(out_zip.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(out_csv),
            "public_score": "",
            "private_score": "",
            "decision": "pending_submit",
            "notes": "Submit only as part of controlled calibration.",
        }
        print(f"generated {variant['name']} diff={diff} csv={out_csv} zip={out_zip}")

    write_ledger(args.ledger, rows_by_variant)
    print(f"wrote ledger {args.ledger}")


def char_ngrams(text: str, n: int = 5) -> Counter:
    compact = ws.non_ws_text(text)
    return Counter(compact[i : i + n] for i in range(max(0, len(compact) - n + 1)))


def cosine_counter(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def clean_doc_tokens(input_dir: Path, splits: Iterable[str]) -> dict[str, list[str]]:
    docs: dict[str, list[str]] = defaultdict(list)
    for split in splits:
        for row in ws.read_jsonl(input_dir / f"{split}.jsonl"):
            docs[f"{split}:{row['fname']}"].extend(ws.clean_token(token) for token in row["tokens"])
    return docs


def build_adapted_bundle(base_bundle: dict, input_dir: Path, top_k: int, weight: float, test_text: str) -> dict:
    docs = clean_doc_tokens(input_dir, ["train", "validation", "test"])
    test_vec = char_ngrams(test_text)
    ranked = []
    for doc_id, tokens in docs.items():
        doc_text = "".join(tokens)
        ranked.append((cosine_counter(test_vec, char_ngrams(doc_text)), doc_id, tokens))
    ranked.sort(reverse=True, key=lambda item: item[0])

    counts = Counter(base_bundle["dictionary_counts"])
    for _score, _doc_id, tokens in ranked[:top_k]:
        for token in tokens:
            if token:
                counts[token] += weight
    bundle = dict(base_bundle)
    bundle["dictionary_counts"] = dict(counts)
    bundle.pop("_score_trie", None)
    bundle["adaptation"] = {"top_k": top_k, "weight": weight, "ngram": 5}
    return bundle


def generate_adaptive(args: argparse.Namespace) -> None:
    base_bundle = load_bundle(args.model)
    text = args.test_text.read_text(encoding="utf-8")
    baseline_ids, baseline_labels = load_submission_labels(args.baseline)
    rows_by_variant = read_ledger(args.ledger)
    ensure_baseline_row(rows_by_variant, args.baseline)

    for variant in ADAPTIVE_VARIANTS:
        bundle = build_adapted_bundle(base_bundle, args.input_dir, variant["top_k"], variant["weight"], text)
        ids, labels = ws.predict_text_labels(bundle, text, args.batch_size)
        if ids != baseline_ids:
            raise RuntimeError(f"{variant['name']}: Ids differ from baseline")
        out_csv = args.output_dir / f"{variant['name']}.csv"
        write_submission(out_csv, ids, labels)
        validate(out_csv, args.test_text, args.sample_submission)
        out_zip = args.zip_dir / f"{variant['name']}.zip"
        zip_submission(out_csv, out_zip)
        diff = sum(a != b for a, b in zip(baseline_labels, labels))
        rows_by_variant[variant["name"]] = {
            "variant": variant["name"],
            "kind": "adaptive_dictionary_variant",
            "hypothesis": "Upweight LST20 documents most similar to ws_test.txt.",
            "config_json": json.dumps(variant, sort_keys=True),
            "diff_vs_baseline": str(diff),
            "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
            "submission_path": str(out_csv.relative_to(ROOT)).replace("\\", "/"),
            "zip_path": str(out_zip.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(out_csv),
            "public_score": "",
            "private_score": "",
            "decision": "fallback_pending_submit",
            "notes": "Use only if Round 1 variants do not improve baseline.",
        }
        print(f"generated {variant['name']} diff={diff} csv={out_csv} zip={out_zip}")

    write_ledger(args.ledger, rows_by_variant)
    print(f"wrote ledger {args.ledger}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate controlled leaderboard calibration variants")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=VARIANT_DIR)
    parser.add_argument("--zip-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--batch-size", type=int, default=50000)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("round1", help="Generate first controlled leaderboard variants")
    adaptive = sub.add_parser("adaptive", help="Generate LST20-only adaptive dictionary fallback variants")
    adaptive.add_argument("--input-dir", type=Path, default=ROOT / "data" / "lst20")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "round1":
        generate_round1(args)
    elif args.command == "adaptive":
        generate_adaptive(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
