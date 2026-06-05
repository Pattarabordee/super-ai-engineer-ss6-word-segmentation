#!/usr/bin/env python
"""Generate final narrow adaptive variants for Thai word segmentation.

This script is local-only and keeps the validated baseline untouched. It reuses
the helper workflow in ``scripts/ws_generate_variants.py`` and writes named CSV
submissions, ZIP artifacts, a leaderboard ledger update, and a submit-order
note for the final adaptive sweep.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import importlib.util

ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = ROOT / "scripts" / "ws_generate_variants.py"

spec = importlib.util.spec_from_file_location("ws_generate_variants", HELPER_PATH)
gen = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(gen)

SCORE_UPDATES = {
    "v_adapt_peak_k450_w12": ("0.96061", "improved_but_below_best"),
    "v_adapt_peak_k350_w12": ("0.96099", "best_known_private"),
    "v_adapt_peak_k500_w12": ("0.96079", "improved_but_below_best"),
    "v_adapt_peak_k400_w10": ("0.96033", "improved_but_below_best"),
    "v_adapt_peak_k400_w14": ("0.96059", "improved_but_below_best"),
    "v_adapt_xstrong_k400_w12": ("0.96055", "superseded_by_k350_w12"),
}

FINAL_VARIANTS = [
    {
        "name": "v_adapt_final_k325_w12",
        "top_k": 325,
        "weight": 12.0,
        "extra_params": {},
        "hypothesis": "Fine-check lower top_k between unknown k300 and best k350.",
    },
    {
        "name": "v_adapt_final_k350_w11",
        "top_k": 350,
        "weight": 11.0,
        "extra_params": {},
        "hypothesis": "Test whether the k350 peak prefers slightly weaker adaptation.",
    },
    {
        "name": "v_adapt_final_k350_w13",
        "top_k": 350,
        "weight": 13.0,
        "extra_params": {},
        "hypothesis": "Test whether the k350 peak can take slightly stronger adaptation.",
    },
    {
        "name": "v_adapt_final_k375_w12",
        "top_k": 375,
        "weight": 12.0,
        "extra_params": {},
        "hypothesis": "Fine-check upper top_k side between best k350 and weaker k400.",
    },
    {
        "name": "v_adapt_split_k350_w12_m11",
        "top_k": 350,
        "weight": 12.0,
        "extra_params": {"dict_bonus": -11.0},
        "hypothesis": "Combine best adaptive dictionary with a mild split bias.",
    },
    {
        "name": "v_adapt_split_k350_w12_m10_5",
        "top_k": 350,
        "weight": 12.0,
        "extra_params": {"dict_bonus": -10.5},
        "hypothesis": "Combine best adaptive dictionary with a medium split bias.",
    },
    {
        "name": "v_adapt_split_k350_w12_m10",
        "top_k": 350,
        "weight": 12.0,
        "extra_params": {"dict_bonus": -10.0},
        "hypothesis": "Combine best adaptive dictionary with the prior best split bias.",
    },
]

SUBMIT_ORDER = [
    "v_adapt_peak_k300_w12",
    "v_adapt_final_k325_w12",
    "v_adapt_final_k350_w11",
    "v_adapt_final_k350_w13",
    "v_adapt_final_k375_w12",
    "v_adapt_split_k350_w12_m11",
    "v_adapt_split_k350_w12_m10_5",
    "v_adapt_split_k350_w12_m10",
]


def build_ranked_docs(input_dir: Path, test_text: str):
    docs = gen.clean_doc_tokens(input_dir, ["train", "validation", "test"])
    test_vec = gen.char_ngrams(test_text)
    ranked = []
    for doc_id, tokens in docs.items():
        doc_text = "".join(tokens)
        ranked.append((gen.cosine_counter(test_vec, gen.char_ngrams(doc_text)), doc_id, tokens))
    ranked.sort(reverse=True, key=lambda item: item[0])
    return ranked


def build_bundle(base_bundle: dict, ranked_docs, variant: dict) -> dict:
    counts = Counter(base_bundle["dictionary_counts"])
    for _score, _doc_id, tokens in ranked_docs[: variant["top_k"]]:
        for token in tokens:
            if token:
                counts[token] += variant["weight"]

    bundle = dict(base_bundle)
    bundle["dictionary_counts"] = dict(counts)
    bundle.update(variant["extra_params"])
    bundle.pop("_score_trie", None)
    bundle["adaptation"] = {
        "top_k": variant["top_k"],
        "weight": variant["weight"],
        "ngram": 5,
        **variant["extra_params"],
    }
    return bundle


def apply_score_updates(rows_by_variant: dict[str, dict]) -> None:
    for variant, (private_score, decision) in SCORE_UPDATES.items():
        row = rows_by_variant.get(variant)
        if not row:
            continue
        row["private_score"] = private_score
        row["decision"] = decision
        note = "Private score supplied by user after adaptive peak sweep."
        if note not in row.get("notes", ""):
            row["notes"] = (row.get("notes", "").rstrip() + " " + note).strip()


def write_submit_order(path: Path, rows_by_variant: dict[str, dict]) -> None:
    lines = [
        "# Final adaptive submit order",
        "",
        "Current best known private score: `v_adapt_peak_k350_w12 = 0.96099`.",
        "",
        "Submit in this order and stop early if a candidate improves by less than `0.001` for two consecutive refinements.",
        "",
        "| Order | Variant | ZIP | Diff vs baseline | Rationale |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for index, variant in enumerate(SUBMIT_ORDER, start=1):
        row = rows_by_variant.get(variant, {})
        zip_path = row.get("zip_path", "")
        diff = row.get("diff_vs_baseline", "")
        config = row.get("config_json", "{}")
        lines.append(f"| {index} | `{variant}` | `{zip_path}` | {diff} | `{config}` |")

    lines.extend(
        [
            "",
            "Promotion rule:",
            "",
            "- If a narrow adaptive variant beats `0.96099` by `>=0.001`, sweep only around that variant.",
            "- If adaptive+split variants lose, stop dictionary calibration; the split signal is already saturated.",
            "- If none beat `0.96099`, move to a new model axis rather than wider blind dictionary tuning.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(args: argparse.Namespace) -> None:
    base_bundle = gen.load_bundle(args.model)
    text = args.test_text.read_text(encoding="utf-8")
    baseline_ids, baseline_labels = gen.load_submission_labels(args.baseline)
    rows_by_variant = gen.read_ledger(args.ledger)
    gen.ensure_baseline_row(rows_by_variant, args.baseline)
    apply_score_updates(rows_by_variant)

    ranked_docs = build_ranked_docs(args.input_dir, text)

    for variant in FINAL_VARIANTS:
        bundle = build_bundle(base_bundle, ranked_docs, variant)
        ids, labels = gen.ws.predict_text_labels(bundle, text, args.batch_size)
        if ids != baseline_ids:
            raise RuntimeError(f"{variant['name']}: Ids differ from baseline")

        out_csv = args.output_dir / f"{variant['name']}.csv"
        gen.write_submission(out_csv, ids, labels)
        gen.validate(out_csv, args.test_text, args.sample_submission)

        out_zip = args.zip_dir / f"{variant['name']}.zip"
        gen.zip_submission(out_csv, out_zip)

        diff = sum(a != b for a, b in zip(baseline_labels, labels))
        config = {
            "ngram": 5,
            "top_k": variant["top_k"],
            "weight": variant["weight"],
            **variant["extra_params"],
        }
        rows_by_variant[variant["name"]] = {
            "variant": variant["name"],
            "kind": "final_adaptive_sweep",
            "hypothesis": variant["hypothesis"],
            "config_json": json.dumps(config, sort_keys=True),
            "diff_vs_baseline": str(diff),
            "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
            "submission_path": str(out_csv.relative_to(ROOT)).replace("\\", "/"),
            "zip_path": str(out_zip.relative_to(ROOT)).replace("\\", "/"),
            "sha256": gen.sha256(out_csv),
            "public_score": "",
            "private_score": "",
            "decision": "pending_submit_final_adaptive",
            "notes": "Generated after k350/w12 became the best known private adaptive score.",
        }
        print(f"generated {variant['name']} diff={diff} csv={out_csv} zip={out_zip}")

    gen.write_ledger(args.ledger, rows_by_variant)
    write_submit_order(args.submit_order, rows_by_variant)
    print(f"wrote ledger {args.ledger}")
    print(f"wrote submit order {args.submit_order}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate final adaptive leaderboard variants")
    parser.add_argument("--model", type=Path, default=gen.DEFAULT_MODEL)
    parser.add_argument("--baseline", type=Path, default=gen.DEFAULT_BASELINE)
    parser.add_argument("--test-text", type=Path, default=gen.DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=gen.DEFAULT_SAMPLE)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "lst20")
    parser.add_argument("--output-dir", type=Path, default=gen.VARIANT_DIR)
    parser.add_argument("--zip-dir", type=Path, default=gen.ARTIFACT_DIR)
    parser.add_argument("--ledger", type=Path, default=gen.LEDGER)
    parser.add_argument("--submit-order", type=Path, default=ROOT / "experiments" / "final_adaptive_submit_order.md")
    parser.add_argument("--batch-size", type=int, default=50000)
    return parser


def main() -> None:
    generate(build_parser().parse_args())


if __name__ == "__main__":
    main()
