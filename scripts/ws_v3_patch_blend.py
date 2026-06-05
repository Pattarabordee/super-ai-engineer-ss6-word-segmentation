#!/usr/bin/env python
"""Create low-diff patch blends from a V3 guarded candidate.

The guarded Viterbi decoder has a sharp cliff: some agree-bonus values make no
changes, while slightly lower values change about 1k positions. This script
turns that cliff into controlled submissions by applying only the highest-scored
contiguous change groups from a candidate such as ``v3_guard_ab20_7``.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3_PATH = ROOT / "scripts" / "ws_v3_char_model.py"

spec = importlib.util.spec_from_file_location("ws_v3_char_model", V3_PATH)
v3 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(v3)

DEFAULT_MODEL = ROOT / "models" / "ws" / "v3_char_final_fast800k.joblib"
DEFAULT_PEAK = ROOT / "submissions" / "variants" / "v_adapt_peak_k350_w12.csv"
DEFAULT_CANDIDATE = ROOT / "submissions" / "variants" / "v3_guard_ab20_7.csv"
DEFAULT_BASELINE = ROOT / "submissions" / "submission_best.csv"
DEFAULT_TEST_TEXT = ROOT / "ws_test.txt"
DEFAULT_SAMPLE = ROOT / "ws_sample_submission.csv"
DEFAULT_OUTPUT_DIR = ROOT / "submissions" / "variants"
DEFAULT_ZIP_DIR = ROOT / "artifacts" / "variants"
DEFAULT_LEDGER = ROOT / "experiments" / "leaderboard_ledger.csv"
DEFAULT_SUBMIT_ORDER = ROOT / "experiments" / "v3_patch_submit_order.md"


def label_map(ids: list[int], labels: list[str]) -> dict[int, str]:
    return dict(zip(ids, labels))


def read_submission(path: Path) -> tuple[list[int], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(row["Id"]) for row in rows], [row["Predicted"] for row in rows]


def iter_chunks(text: str, peak_by_id: dict[int, str], candidate_by_id: dict[int, str]):
    ids: list[int] = []
    chars: list[str] = []
    peak_labels: list[str] = []
    candidate_labels: list[str] = []

    def emit():
        if not ids:
            return None
        return ids.copy(), chars.copy(), peak_labels.copy(), candidate_labels.copy()

    for position, ch in enumerate(text, start=1):
        if ch.isspace():
            chunk = emit()
            if chunk is not None:
                yield chunk
            ids.clear()
            chars.clear()
            peak_labels.clear()
            candidate_labels.clear()
            continue
        ids.append(position)
        chars.append(ch)
        peak_labels.append(peak_by_id[position])
        candidate_labels.append(candidate_by_id[position])
    chunk = emit()
    if chunk is not None:
        yield chunk


def collect_groups(bundle: dict, args: argparse.Namespace) -> list[dict]:
    peak_ids, peak_labels = read_submission(args.peak_submission)
    candidate_ids, candidate_labels = read_submission(args.candidate_submission)
    if peak_ids != candidate_ids:
        raise RuntimeError("Peak and candidate Ids differ")

    text = args.test_text.read_text(encoding="utf-8")
    peak_by_id = label_map(peak_ids, peak_labels)
    candidate_by_id = label_map(candidate_ids, candidate_labels)
    groups: list[dict] = []

    for ids, chars, peak_chunk, cand_chunk in iter_chunks(text, peak_by_id, candidate_by_id):
        probs = v3.probabilities(bundle, chars, args.batch_size)
        logp = np.log(np.clip(probs, 1e-9, 1.0))
        current = None
        for index, (row_id, peak_label, cand_label) in enumerate(zip(ids, peak_chunk, cand_chunk)):
            if peak_label == cand_label:
                if current is not None:
                    groups.append(current)
                    current = None
                continue
            delta = float(
                logp[index, v3.LABEL_TO_ID[cand_label]]
                - logp[index, v3.LABEL_TO_ID[peak_label]]
            )
            item = (row_id, cand_label, delta)
            if current is None:
                current = {"items": [item], "score": delta}
            else:
                current["items"].append(item)
                current["score"] += delta
        if current is not None:
            groups.append(current)

    for group in groups:
        length = len(group["items"])
        group["length"] = length
        group["priority"] = group["score"] / math.sqrt(length)
    groups.sort(key=lambda group: group["priority"], reverse=True)
    return groups


def make_patch_labels(
    ids: list[int],
    peak_labels: list[str],
    groups: list[dict],
    target_diff: int,
) -> tuple[list[str], int, int]:
    labels = list(peak_labels)
    id_to_index = {row_id: index for index, row_id in enumerate(ids)}
    applied_groups = 0
    applied_diffs = 0
    for group in groups:
        length = int(group["length"])
        if applied_diffs + length > target_diff:
            continue
        for row_id, cand_label, _delta in group["items"]:
            labels[id_to_index[row_id]] = cand_label
        applied_groups += 1
        applied_diffs += length
        if applied_diffs >= target_diff:
            break
    return labels, applied_groups, applied_diffs


def upsert_ledger(
    rows_by_variant: dict[str, dict],
    name: str,
    config: dict,
    csv_path: Path,
    zip_path: Path,
    labels: list[str],
    diff_vs_baseline: int,
    diff_vs_peak: int,
) -> None:
    rows_by_variant[name] = {
        "variant": name,
        "kind": "v3_patch_blend",
        "hypothesis": "Apply only the highest-confidence V3 model change groups to the adaptive peak.",
        "config_json": json.dumps(config, sort_keys=True),
        "diff_vs_baseline": str(diff_vs_baseline),
        "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
        "submission_path": v3.rel_workspace(csv_path),
        "zip_path": v3.rel_workspace(zip_path),
        "sha256": v3.sha256(csv_path),
        "public_score": "",
        "private_score": "",
        "decision": "pending_submit_v3_patch_blend",
        "notes": f"Diff vs adaptive peak: {diff_vs_peak}. Low-diff patch blend from V3 guarded candidate.",
    }


def write_submit_order(path: Path, generated: list[dict]) -> None:
    lines = [
        "# V3 patch blend submit order",
        "",
        "Current best known private score: `v_adapt_peak_k350_w12 = 0.96099`.",
        "",
        "Submit smallest-diff variants first. Stop if the first two do not improve the adaptive peak.",
        "",
        "| Order | Variant | ZIP | Diff vs peak | Applied groups |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for index, item in enumerate(sorted(generated, key=lambda row: row["diff_vs_peak"]), start=1):
        lines.append(
            f"| {index} | `{item['name']}` | `{item['zip']}` | "
            f"{item['diff_vs_peak']} | {item['groups']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(args: argparse.Namespace) -> None:
    bundle = v3.load_pickle(args.model)
    peak_ids, peak_labels = read_submission(args.peak_submission)
    base_ids, base_labels = read_submission(args.baseline_submission)
    if peak_ids != base_ids:
        raise RuntimeError("Peak and baseline Ids differ")

    groups = collect_groups(bundle, args)
    rows_by_variant = v3.read_ledger(args.ledger)
    generated: list[dict] = []

    for target in args.targets:
        name = f"{args.prefix}_top{target}"
        labels, applied_groups, applied_diffs = make_patch_labels(peak_ids, peak_labels, groups, target)
        out_csv = args.output_dir / f"{name}.csv"
        out_zip = args.zip_dir / f"{name}.zip"
        v3.write_submission(out_csv, peak_ids, labels)
        v3.ws.validate_submission(out_csv, args.test_text, args.sample_submission)
        v3.zip_submission(out_csv, out_zip)
        diff_vs_baseline = sum(a != b for a, b in zip(base_labels, labels))
        diff_vs_peak = sum(a != b for a, b in zip(peak_labels, labels))
        config = {
            "candidate": v3.rel_workspace(args.candidate_submission),
            "model": v3.rel_workspace(args.model),
            "target_diff": target,
            "applied_diff": applied_diffs,
            "applied_groups": applied_groups,
        }
        upsert_ledger(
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
                "zip": v3.rel_workspace(out_zip),
                "diff_vs_peak": diff_vs_peak,
                "groups": applied_groups,
            }
        )
        print(
            f"generated {name} diff_vs_peak={diff_vs_peak} "
            f"groups={applied_groups} zip={out_zip}"
        )

    v3.write_ledger(args.ledger, rows_by_variant)
    write_submit_order(args.submit_order, generated)
    print(f"wrote_ledger={args.ledger}")
    print(f"wrote_submit_order={args.submit_order}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate low-diff V3 patch blends")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--peak-submission", type=Path, default=DEFAULT_PEAK)
    parser.add_argument("--candidate-submission", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--baseline-submission", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--zip-dir", type=Path, default=DEFAULT_ZIP_DIR)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--submit-order", type=Path, default=DEFAULT_SUBMIT_ORDER)
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--targets", type=int, nargs="+", default=[50, 100, 200, 400, 700])
    parser.add_argument("--prefix", default="v3_patch")
    return parser


def main() -> None:
    generate(build_parser().parse_args())


if __name__ == "__main__":
    main()
