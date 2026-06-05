#!/usr/bin/env python
"""Controlled Optuna tuning for V3 patch blends.

This is not generic AutoML. It uses Optuna only to propose small, interpretable
reranking variants around the current best V3 patch submission.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import optuna

ROOT = Path(__file__).resolve().parents[1]
PATCH_PATH = ROOT / "scripts" / "ws_v3_patch_blend.py"

spec = importlib.util.spec_from_file_location("ws_v3_patch_blend", PATCH_PATH)
patch = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(patch)

v3 = patch.v3

DEFAULT_MODEL = ROOT / "models" / "ws" / "v3_char_final_fast800k.joblib"
DEFAULT_PEAK = ROOT / "submissions" / "variants" / "v_adapt_peak_k350_w12.csv"
DEFAULT_CANDIDATE = ROOT / "submissions" / "variants" / "v3_guard_ab20_7.csv"
DEFAULT_CURRENT_BEST = ROOT / "submissions" / "variants" / "v3_patch_top330.csv"
DEFAULT_BASELINE = ROOT / "submissions" / "submission_best.csv"
DEFAULT_TEST_TEXT = ROOT / "ws_test.txt"
DEFAULT_SAMPLE = ROOT / "ws_sample_submission.csv"
DEFAULT_OUTPUT_DIR = ROOT / "submissions" / "variants"
DEFAULT_ZIP_DIR = ROOT / "artifacts" / "variants"
DEFAULT_EXPERIMENT_DIR = ROOT / "experiments"
DEFAULT_LEDGER = ROOT / "experiments" / "leaderboard_ledger.csv"


def read_submission(path: Path) -> tuple[list[int], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(row["Id"]) for row in rows], [row["Predicted"] for row in rows]


def hamming(left: list[str], right: list[str]) -> int:
    return sum(a != b for a, b in zip(left, right))


def priority(group: dict, length_power: float, length_penalty: float) -> float:
    length = max(int(group["length"]), 1)
    return float(group["score"]) / (length**length_power) - length_penalty * length


def build_labels(
    ids: list[int],
    peak_labels: list[str],
    groups: list[dict],
    config: dict[str, Any],
    id_to_index: dict[int, int] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    if id_to_index is None:
        id_to_index = {row_id: index for index, row_id in enumerate(ids)}
    labels = list(peak_labels)
    ranked = sorted(
        groups,
        key=lambda group: priority(group, config["length_power"], config["length_penalty"]),
        reverse=True,
    )
    applied_groups = 0
    applied_diff = 0
    total_score = 0.0
    total_priority = 0.0
    max_len = int(config["max_group_len"])
    target = int(config["patch_target"])

    for group in ranked:
        length = int(group["length"])
        group_score = float(group["score"])
        group_priority = priority(group, config["length_power"], config["length_penalty"])
        if length > max_len:
            continue
        if group_score < config["min_group_score"]:
            continue
        if group_priority < config["min_group_priority"]:
            continue
        if applied_diff + length > target:
            continue
        for row_id, cand_label, _delta in group["items"]:
            labels[id_to_index[row_id]] = cand_label
        applied_groups += 1
        applied_diff += length
        total_score += group_score
        total_priority += group_priority
        if applied_diff >= target:
            break

    stats = {
        "applied_groups": applied_groups,
        "applied_diff": applied_diff,
        "total_score": total_score,
        "total_priority": total_priority,
    }
    return labels, stats


def suggest_config(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "patch_target": trial.suggest_int("patch_target", 320, 340),
        "length_power": trial.suggest_float("length_power", 0.0, 1.4),
        "length_penalty": trial.suggest_float("length_penalty", 0.0, 0.08),
        "min_group_score": trial.suggest_float("min_group_score", -8.0, 8.0),
        "min_group_priority": trial.suggest_float("min_group_priority", -6.0, 6.0),
        "max_group_len": trial.suggest_categorical("max_group_len", [1, 2, 3, 5, 8, 13, 21, 999]),
    }


def score_candidate(
    labels: list[str],
    stats: dict[str, Any],
    config: dict[str, Any],
    current_best_labels: list[str],
) -> tuple[float, dict[str, Any]]:
    diff_vs_current = hamming(labels, current_best_labels)
    applied = int(stats["applied_diff"])
    target = int(config["patch_target"])
    total_priority = float(stats["total_priority"])
    total_score = float(stats["total_score"])

    if applied < target * 0.9:
        return -1_000_000.0 + applied, {"diff_vs_current": diff_vs_current}

    objective = 0.0
    objective += total_score / math.sqrt(max(applied, 1))
    objective += total_priority / max(int(stats["applied_groups"]), 1)
    objective -= abs(applied - target) * 0.25
    objective -= abs(applied - 330) * 0.035

    if diff_vs_current < 3:
        objective -= 200.0
    elif diff_vs_current <= 40:
        objective += 20.0 - abs(diff_vs_current - 18) * 0.15
    elif diff_vs_current <= 90:
        objective += 4.0 - (diff_vs_current - 40) * 0.08
    else:
        objective -= (diff_vs_current - 90) * 0.2

    extra = {
        "diff_vs_current": diff_vs_current,
        "applied_diff": applied,
        "applied_groups": int(stats["applied_groups"]),
        "total_score": total_score,
        "total_priority": total_priority,
    }
    return objective, extra


def write_trials(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "trial",
        "objective",
        "patch_target",
        "length_power",
        "length_penalty",
        "min_group_score",
        "min_group_priority",
        "max_group_len",
        "applied_diff",
        "applied_groups",
        "diff_vs_current",
        "total_score",
        "total_priority",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in fields})


def upsert_ledger(
    rows_by_variant: dict[str, dict],
    name: str,
    config: dict[str, Any],
    csv_path: Path,
    zip_path: Path,
    labels: list[str],
    diff_vs_original_baseline: int,
    diff_vs_peak: int,
    diff_vs_current: int,
) -> None:
    rows_by_variant[name] = {
        "variant": name,
        "kind": "optuna_v3_patch_rerank",
        "hypothesis": "Optuna reranks V3 patch groups near the current top330 private-score peak.",
        "config_json": json.dumps(config, sort_keys=True),
        "diff_vs_baseline": str(diff_vs_original_baseline),
        "label_counts_json": json.dumps(dict(Counter(labels)), sort_keys=True),
        "submission_path": v3.rel_workspace(csv_path),
        "zip_path": v3.rel_workspace(zip_path),
        "sha256": v3.sha256(csv_path),
        "public_score": "",
        "private_score": "",
        "decision": "pending_submit_optuna_patch",
        "notes": (
            f"Diff vs adaptive peak: {diff_vs_peak}. "
            f"Diff vs current best v3_patch_top330: {diff_vs_current}."
        ),
    }


def write_submit_order(path: Path, generated: list[dict[str, Any]]) -> None:
    lines = [
        "# Optuna V3 patch submit order",
        "",
        "Current best known private score: `v3_patch_top330 = 0.96721`.",
        "",
        "Submit in listed order. Stop if the first two do not beat `0.96721` by at least `0.0002`.",
        "",
        "| Order | Variant | ZIP | Objective | Diff vs top330 | Diff vs peak | Config |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for index, item in enumerate(generated, start=1):
        config = json.dumps(item["config"], sort_keys=True)
        lines.append(
            f"| {index} | `{item['name']}` | `{item['zip']}` | "
            f"{item['objective']:.4f} | {item['diff_vs_current']} | "
            f"{item['diff_vs_peak']} | `{config}` |"
        )
    lines.extend(
        [
            "",
            "Model hyperparameter defaults for the next axis:",
            "",
            "- Train additional V3 models only if Optuna rerank does not improve.",
            "- Suggested controlled configs: seeds `7/99/202`, alpha `1e-6/3e-6/8e-6`, max train chars `800k/1.5M`, class weight off first.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(args: argparse.Namespace) -> None:
    bundle = v3.load_pickle(args.model)
    peak_ids, peak_labels = read_submission(args.peak_submission)
    current_ids, current_labels = read_submission(args.current_best_submission)
    base_ids, base_labels = read_submission(args.baseline_submission)
    if peak_ids != current_ids or peak_ids != base_ids:
        raise RuntimeError("Submission Ids differ between peak/current/baseline")

    group_args = argparse.Namespace(
        peak_submission=args.peak_submission,
        candidate_submission=args.candidate_submission,
        test_text=args.test_text,
        batch_size=args.batch_size,
    )
    print("collecting_v3_patch_groups=started", flush=True)
    groups = patch.collect_groups(bundle, group_args)
    print(f"collecting_v3_patch_groups=done groups={len(groups)}", flush=True)
    id_to_index = {row_id: index for index, row_id in enumerate(peak_ids)}
    records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        config = suggest_config(trial)
        labels, stats = build_labels(peak_ids, peak_labels, groups, config, id_to_index)
        value, extra = score_candidate(labels, stats, config, current_labels)
        record = {
            "trial": trial.number,
            "objective": value,
            **config,
            **extra,
        }
        records.append(record)
        for key, val in extra.items():
            trial.set_user_attr(key, val)
        return value

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    write_trials(args.trials_out, sorted(records, key=lambda row: row["objective"], reverse=True))

    generated: list[dict[str, Any]] = []
    rows_by_variant = v3.read_ledger(args.ledger)
    seen_signatures: set[str] = set()
    sorted_trials = sorted(study.trials, key=lambda trial: trial.value or -1e18, reverse=True)

    for trial in sorted_trials:
        if len(generated) >= args.n_outputs:
            break
        config = {key: trial.params[key] for key in trial.params}
        labels, stats = build_labels(peak_ids, peak_labels, groups, config, id_to_index)
        diff_vs_current = hamming(labels, current_labels)
        if diff_vs_current < args.min_diff_current or diff_vs_current > args.max_diff_current:
            continue
        signature = v3.hashlib.sha256("".join(labels).encode("utf-8")).hexdigest()
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        name = f"{args.prefix}_{len(generated) + 1:02d}"
        out_csv = args.output_dir / f"{name}.csv"
        out_zip = args.zip_dir / f"{name}.zip"
        v3.write_submission(out_csv, peak_ids, labels)
        v3.ws.validate_submission(out_csv, args.test_text, args.sample_submission)
        v3.zip_submission(out_csv, out_zip)
        diff_vs_peak = hamming(labels, peak_labels)
        diff_vs_original_baseline = hamming(labels, base_labels)
        full_config = {
            **config,
            **stats,
            "objective": float(trial.value or 0.0),
            "current_best": v3.rel_workspace(args.current_best_submission),
            "model": v3.rel_workspace(args.model),
        }
        upsert_ledger(
            rows_by_variant,
            name,
            full_config,
            out_csv,
            out_zip,
            labels,
            diff_vs_original_baseline,
            diff_vs_peak,
            diff_vs_current,
        )
        generated.append(
            {
                "name": name,
                "zip": v3.rel_workspace(out_zip),
                "objective": float(trial.value or 0.0),
                "diff_vs_current": diff_vs_current,
                "diff_vs_peak": diff_vs_peak,
                "config": full_config,
            }
        )
        print(
            f"generated {name} objective={float(trial.value or 0.0):.4f} "
            f"diff_vs_top330={diff_vs_current} diff_vs_peak={diff_vs_peak} zip={out_zip}"
        )

    v3.write_ledger(args.ledger, rows_by_variant)
    write_submit_order(args.submit_order, generated)
    print(f"wrote_trials={args.trials_out}")
    print(f"wrote_ledger={args.ledger}")
    print(f"wrote_submit_order={args.submit_order}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Controlled Optuna rerank tuning for V3 patch blends")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--peak-submission", type=Path, default=DEFAULT_PEAK)
    parser.add_argument("--candidate-submission", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--current-best-submission", type=Path, default=DEFAULT_CURRENT_BEST)
    parser.add_argument("--baseline-submission", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--zip-dir", type=Path, default=DEFAULT_ZIP_DIR)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--trials-out", type=Path, default=DEFAULT_EXPERIMENT_DIR / "optuna_patch_trials.csv")
    parser.add_argument("--submit-order", type=Path, default=DEFAULT_EXPERIMENT_DIR / "optuna_patch_submit_order.md")
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--n-outputs", type=int, default=5)
    parser.add_argument("--min-diff-current", type=int, default=3)
    parser.add_argument("--max-diff-current", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prefix", default="v3_optuna_patch")
    return parser


def main() -> None:
    generate(build_parser().parse_args())


if __name__ == "__main__":
    main()
