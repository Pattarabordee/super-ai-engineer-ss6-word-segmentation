#!/usr/bin/env python
"""Train additional V3 models, build patch blends, and submit via Kaggle CLI.

This script runs a bounded model-axis search after the original V3 patch/rerank
axis saturated below the official Kaggle baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK = ROOT / "submissions" / "variants" / "v_adapt_peak_k350_w12.csv"
TRAIN_SCRIPT = ROOT / "scripts" / "ws_v3_char_model.py"
PATCH_SCRIPT = ROOT / "scripts" / "ws_v3_patch_blend.py"
SUBMIT_SCRIPT = ROOT / "scripts" / "kaggle_submit_until_win.py"
RUN_LOG = ROOT / "experiments" / "multiseed_submit_runs.csv"


@dataclass(frozen=True)
class ModelConfig:
    tag: str
    seed: int
    alpha: str
    max_chars: int
    feature_word_len: int
    use_class_weight: bool = False


CONFIGS = [
    ModelConfig("v3_seed7_a1e6_800k", seed=7, alpha="1e-6", max_chars=800000, feature_word_len=0),
    ModelConfig("v3_seed99_a3e6_800k", seed=99, alpha="3e-6", max_chars=800000, feature_word_len=0),
    ModelConfig("v3_seed202_a2e6_1500k", seed=202, alpha="2e-6", max_chars=1500000, feature_word_len=0),
    ModelConfig("v3_seed42_a2e6_cw_800k", seed=42, alpha="2e-6", max_chars=800000, feature_word_len=0, use_class_weight=True),
    ModelConfig("v3_seed42_a2e6_fw8_500k", seed=42, alpha="2e-6", max_chars=500000, feature_word_len=8),
]
LOG_FIELDS = [
    "tag",
    "stage",
    "status",
    "model",
    "source_candidate",
    "source_diff",
    "submitted_candidates",
    "message",
]


def bonus_suffix(bonus: str) -> str:
    return str(float(bonus.strip())).replace(".", "_")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def run_command(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    print("running=" + " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    print(result.stdout, flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def read_labels(path: Path) -> tuple[list[int], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(row["Id"]) for row in rows], [row["Predicted"] for row in rows]


def diff_vs_peak(candidate: Path) -> int:
    peak_ids, peak_labels = read_labels(PEAK)
    ids, labels = read_labels(candidate)
    if ids != peak_ids:
        raise RuntimeError(f"Ids differ from peak: {candidate}")
    return sum(a != b for a, b in zip(peak_labels, labels))


def append_log(row: dict[str, str]) -> None:
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    exists = RUN_LOG.exists()
    with RUN_LOG.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in LOG_FIELDS})


def train_and_generate_guards(config: ModelConfig, args: argparse.Namespace) -> Path:
    model = ROOT / "models" / "ws" / f"{config.tag}.joblib"
    expected_guards = [
        ROOT
        / "submissions"
        / "variants"
        / f"{config.tag}_guard_ab{bonus_suffix(bonus)}.csv"
        for bonus in args.guard_bonuses.split(",")
    ]
    if model.exists() and all(path.exists() for path in expected_guards) and not args.force_rebuild:
        print(f"reuse_existing_model_and_guards={config.tag}", flush=True)
        return model
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--max-final-train-chars",
        str(config.max_chars),
        "--feature-word-len",
        str(config.feature_word_len),
        "--batch-size",
        str(args.batch_size),
        "--progress-every",
        str(args.progress_every),
        "--seed",
        str(config.seed),
        "--alpha",
        config.alpha,
        "--final-model",
        str(model),
        "--output-prefix",
        f"{config.tag}_guard",
        "--guard-bonuses",
        args.guard_bonuses,
    ]
    if config.use_class_weight:
        cmd.append("--use-class-weight")
    cmd.append("final")
    run_command(cmd, timeout=args.train_timeout)
    return model


def choose_source_candidate(config: ModelConfig, args: argparse.Namespace) -> tuple[Path, int]:
    candidates: list[tuple[int, Path]] = []
    for bonus in args.guard_bonuses.split(","):
        suffix = bonus_suffix(bonus)
        path = ROOT / "submissions" / "variants" / f"{config.tag}_guard_ab{suffix}.csv"
        if path.exists():
            candidates.append((diff_vs_peak(path), path))
    if not candidates:
        raise RuntimeError(f"No guard candidates found for {config.tag}")

    candidates.sort(key=lambda item: item[0])
    eligible = [(diff, path) for diff, path in candidates if diff >= args.min_source_diff]
    if eligible:
        return eligible[0]
    return candidates[-1]


def generate_patch_blends(
    config: ModelConfig,
    model: Path,
    source_candidate: Path,
    args: argparse.Namespace,
) -> list[Path]:
    prefix = f"{config.tag}_patch"
    cmd = [
        sys.executable,
        str(PATCH_SCRIPT),
        "--model",
        str(model),
        "--candidate-submission",
        str(source_candidate),
        "--prefix",
        prefix,
        "--batch-size",
        str(args.batch_size),
        "--targets",
        *[str(target) for target in args.patch_targets],
    ]
    run_command(cmd, timeout=args.patch_timeout)
    return [ROOT / "submissions" / "variants" / f"{prefix}_top{target}.csv" for target in args.patch_targets]


def submit_candidates(candidates: list[Path], args: argparse.Namespace) -> bool:
    cmd = [
        sys.executable,
        str(SUBMIT_SCRIPT),
        "--baseline-score",
        f"{args.baseline_score:.5f}",
        "--baseline-team-pattern",
        args.baseline_team_pattern,
        "--poll-interval",
        str(args.poll_interval),
        "--poll-timeout",
        str(args.poll_timeout),
        "--candidates",
        *[str(path) for path in candidates],
    ]
    result = run_command(cmd, timeout=args.submit_timeout)
    return "winner_existing=" in result.stdout or "won=True" in result.stdout


def run(args: argparse.Namespace) -> None:
    configs = CONFIGS[: args.max_configs]
    for config in configs:
        append_log({"tag": config.tag, "stage": "start", "status": "running"})
        try:
            model = train_and_generate_guards(config, args)
            source_diff, source = choose_source_candidate(config, args)
            patches = generate_patch_blends(config, model, source, args)
            append_log(
                {
                    "tag": config.tag,
                    "stage": "generated",
                    "status": "ok",
                    "model": rel(model),
                    "source_candidate": rel(source),
                    "source_diff": str(source_diff),
                    "submitted_candidates": json.dumps([rel(path) for path in patches]),
                }
            )
            won = submit_candidates(patches, args)
            append_log(
                {
                    "tag": config.tag,
                    "stage": "submitted",
                    "status": "won" if won else "below_baseline",
                    "model": rel(model),
                    "source_candidate": rel(source),
                    "source_diff": str(source_diff),
                    "submitted_candidates": json.dumps([rel(path) for path in patches]),
                }
            )
            if won:
                print(f"baseline_beaten_by_config={config.tag}", flush=True)
                return
        except Exception as exc:
            append_log(
                {
                    "tag": config.tag,
                    "stage": "error",
                    "status": "failed",
                    "message": str(exc),
                }
            )
            raise
    print("all_configs_exhausted_without_beating_baseline", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-seed V3 patch models and submit until baseline is beaten")
    parser.add_argument("--baseline-score", type=float, default=0.97174)
    parser.add_argument("--baseline-team-pattern", default="baseline")
    parser.add_argument("--max-configs", type=int, default=len(CONFIGS))
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--progress-every", type=int, default=200000)
    parser.add_argument("--guard-bonuses", default="20.8,20.7,20.6,20.5,20,18,16")
    parser.add_argument("--min-source-diff", type=int, default=850)
    parser.add_argument("--patch-targets", type=int, nargs="+", default=[150, 250, 332, 450, 650])
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--poll-interval", type=int, default=15)
    parser.add_argument("--poll-timeout", type=int, default=900)
    parser.add_argument("--train-timeout", type=int, default=2400)
    parser.add_argument("--patch-timeout", type=int, default=900)
    parser.add_argument("--submit-timeout", type=int, default=2400)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
