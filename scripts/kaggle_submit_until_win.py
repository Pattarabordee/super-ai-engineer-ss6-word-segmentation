#!/usr/bin/env python
"""Submit Kaggle CSV candidates until one beats the current best score.

The script is intentionally conservative:

- validates every CSV locally before any submit;
- records the current Kaggle submissions before submitting;
- skips already-scored filenames unless ``--resubmit-existing`` is used;
- submits one candidate at a time and polls until a score appears;
- stops as soon as the chosen visible/private score beats the baseline.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / "scripts" / "ws_pipeline.py"

spec = importlib.util.spec_from_file_location("ws_pipeline", PIPELINE_PATH)
ws = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ws)

DEFAULT_COMPETITION = "super-ai-engineer-ss-6-word-segmentation"
DEFAULT_BASELINE_SCORE = 0.97174
DEFAULT_TEST_TEXT = ROOT / "ws_test.txt"
DEFAULT_SAMPLE = ROOT / "ws_sample_submission.csv"
DEFAULT_LEDGER = ROOT / "experiments" / "leaderboard_ledger.csv"
DEFAULT_LOG = ROOT / "experiments" / "kaggle_cli_submit_log.csv"
DEFAULT_CANDIDATES = [
    ROOT / "submissions" / "variants" / "v3_optuna_patch_01.csv",
    ROOT / "submissions" / "variants" / "v3_optuna_patch_02.csv",
    ROOT / "submissions" / "variants" / "v3_optuna_patch_03.csv",
    ROOT / "submissions" / "variants" / "v3_optuna_patch_04.csv",
    ROOT / "submissions" / "variants" / "v3_optuna_patch_05.csv",
    ROOT / "submissions" / "variants" / "v3_patch_top329.csv",
    ROOT / "submissions" / "variants" / "v3_patch_top331.csv",
    ROOT / "submissions" / "variants" / "v3_patch_top332.csv",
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
LOG_FIELDS = [
    "timestamp_utc",
    "candidate",
    "action",
    "status",
    "public_score",
    "private_score",
    "visible_score",
    "score_kind",
    "message",
]
SCORE_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
COMPLETE_STATUSES = {"complete", "completed", "finished", "done"}
PENDING_STATUSES = {"pending", "running", "submitted", "queued"}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def rel_workspace(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def run_command(cmd: list[str], timeout: int, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def kaggle_json_path() -> Path:
    return Path.home() / ".kaggle" / "kaggle.json"


def ensure_kaggle_command(install_if_missing: bool, dry_run: bool) -> list[str]:
    kaggle = shutil.which("kaggle")
    if kaggle:
        return [kaggle]

    if dry_run:
        raise RuntimeError("kaggle command not found. Dry run will not install packages.")

    if not install_if_missing:
        raise RuntimeError("kaggle command not found and --no-install was used.")

    run_command([sys.executable, "-m", "pip", "install", "kaggle"], timeout=300)
    kaggle = shutil.which("kaggle")
    if kaggle:
        return [kaggle]
    scripts_dir = Path(sys.executable).resolve().parent / "Scripts"
    for candidate in [scripts_dir / "kaggle.exe", scripts_dir / "kaggle", scripts_dir / "kaggle.bat"]:
        if candidate.exists():
            return [str(candidate)]

    return [sys.executable, "-m", "kaggle"]


def validate_credentials() -> None:
    path = kaggle_json_path()
    if not path.exists():
        raise RuntimeError(
            f"Kaggle credential not found: {path}. "
            "Place kaggle.json there before running real submissions."
        )


def detect_leaderboard_baseline(
    kaggle_cmd: list[str],
    competition: str,
    pattern: str,
    timeout: int,
) -> float | None:
    cmd = kaggle_cmd + [
        "competitions",
        "leaderboard",
        "-c",
        competition,
        "--show",
        "--csv",
        "--page-size",
        "200",
    ]
    result = run_command(cmd, timeout=timeout, check=True)
    lines = result.stdout.splitlines()
    header_index = next((i for i, line in enumerate(lines) if line.startswith("teamId,")), None)
    if header_index is None:
        return None
    rows = list(csv.DictReader(lines[header_index:]))
    lowered = pattern.lower()
    for row in rows:
        team_name = str(row.get("teamName", "")).lower()
        if lowered in team_name:
            score = parse_float(row.get("score"))
            if score is not None:
                return score
    return None


def validate_candidates(candidates: list[Path], test_text: Path, sample_submission: Path) -> None:
    missing = [path for path in candidates if not path.exists()]
    if missing:
        formatted = "\n".join(str(path) for path in missing)
        raise RuntimeError(f"Missing candidate CSV files:\n{formatted}")
    for path in candidates:
        ws.validate_submission(path, test_text, sample_submission)


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def normalized_key_map(row: dict[str, Any]) -> dict[str, str]:
    return {key.lower().replace("_", "").replace(" ", ""): key for key in row}


def parse_csv_submissions(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        keys = normalized_key_map(row)
        filename_key = keys.get("filename") or keys.get("file")
        if not filename_key:
            continue
        public_key = keys.get("publicscore") or keys.get("public")
        private_key = keys.get("privatescore") or keys.get("private")
        score_key = keys.get("score")
        status_key = keys.get("status")
        date_key = keys.get("date")
        rows.append(
            {
                "filename": str(row.get(filename_key, "")).strip(),
                "status": str(row.get(status_key, "")).strip() if status_key else "",
                "date": str(row.get(date_key, "")).strip() if date_key else "",
                "public_score": parse_float(row.get(public_key)) if public_key else None,
                "private_score": parse_float(row.get(private_key)) if private_key else None,
                "score": parse_float(row.get(score_key)) if score_key else None,
                "raw": row,
            }
        )
    return rows


def parse_table_submissions(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("filename") or set(stripped) <= {"-", " "}:
            continue
        tokens = stripped.split()
        if not tokens or "." not in tokens[0]:
            continue
        status = ""
        for token in tokens:
            lowered = token.lower()
            if lowered in COMPLETE_STATUSES | PENDING_STATUSES | {"error", "failed"}:
                status = token
                break
        numbers = [parse_float(token) for token in tokens if SCORE_RE.match(token)]
        numbers = [number for number in numbers if number is not None]
        public_score = numbers[-2] if len(numbers) >= 2 else None
        private_score = numbers[-1] if len(numbers) >= 2 else None
        visible_score = numbers[-1] if len(numbers) == 1 else None
        rows.append(
            {
                "filename": tokens[0],
                "status": status,
                "date": "",
                "public_score": public_score,
                "private_score": private_score,
                "score": visible_score,
                "raw": stripped,
            }
        )
    return rows


def list_submissions(kaggle_cmd: list[str], competition: str, timeout: int) -> list[dict[str, Any]]:
    csv_cmd = kaggle_cmd + ["competitions", "submissions", "-c", competition, "--csv"]
    csv_result = run_command(csv_cmd, timeout=timeout, check=False)
    if csv_result.returncode == 0:
        rows = parse_csv_submissions(csv_result.stdout)
        if rows:
            return rows

    table_cmd = kaggle_cmd + ["competitions", "submissions", "-c", competition]
    table_result = run_command(table_cmd, timeout=timeout, check=True)
    return parse_table_submissions(table_result.stdout)


def score_for_stop(row: dict[str, Any]) -> tuple[float | None, str]:
    private_score = parse_float(row.get("private_score"))
    public_score = parse_float(row.get("public_score"))
    score = parse_float(row.get("score"))
    if private_score is not None:
        return private_score, "private_score"
    if score is not None:
        return score, "score"
    if public_score is not None:
        return public_score, "public_score"
    return None, ""


def latest_submission_for_filename(submissions: list[dict[str, Any]], filename: str) -> dict[str, Any] | None:
    for row in submissions:
        if row.get("filename") == filename:
            return row
    return None


def append_log(log_path: Path, row: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in LOG_FIELDS})


def read_ledger(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return LEDGER_FIELDS, []
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        return list(rows[0].keys()) if rows else LEDGER_FIELDS, rows


def write_ledger(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def update_ledger(
    ledger_path: Path,
    candidate: Path,
    submission: dict[str, Any],
    visible_score: float | None,
    score_kind: str,
    decision: str,
) -> None:
    fieldnames, rows = read_ledger(ledger_path)
    variant = candidate.stem
    row = next((item for item in rows if item.get("variant") == variant), None)
    if row is None:
        row = {field: "" for field in fieldnames}
        row["variant"] = variant
        row["kind"] = "kaggle_cli_candidate"
        row["submission_path"] = rel_workspace(candidate)
        rows.append(row)

    public_score = submission.get("public_score")
    private_score = submission.get("private_score")
    if public_score is not None:
        row["public_score"] = f"{float(public_score):.5f}"
    if private_score is not None:
        row["private_score"] = f"{float(private_score):.5f}"
    row["decision"] = decision
    note = (
        f"Kaggle CLI submit at {utc_now()}; status={submission.get('status', '')}; "
        f"visible_score={visible_score if visible_score is not None else ''}; score_kind={score_kind}."
    )
    if note not in row.get("notes", ""):
        row["notes"] = (row.get("notes", "").rstrip() + " " + note).strip()
    write_ledger(ledger_path, fieldnames, rows)


def submit_candidate(
    kaggle_cmd: list[str],
    competition: str,
    candidate: Path,
    message: str,
    timeout: int,
) -> None:
    cmd = kaggle_cmd + [
        "competitions",
        "submit",
        "-c",
        competition,
        "-f",
        str(candidate),
        "-m",
        message,
    ]
    run_command(cmd, timeout=timeout, check=True)


def poll_until_scored(
    kaggle_cmd: list[str],
    competition: str,
    filename: str,
    poll_interval: int,
    poll_timeout: int,
) -> dict[str, Any]:
    deadline = time.time() + poll_timeout
    last_row: dict[str, Any] | None = None
    while time.time() <= deadline:
        submissions = list_submissions(kaggle_cmd, competition, timeout=120)
        row = latest_submission_for_filename(submissions, filename)
        if row is not None:
            last_row = row
            visible_score, _score_kind = score_for_stop(row)
            status = str(row.get("status", "")).lower()
            if visible_score is not None and (not status or status in COMPLETE_STATUSES):
                return row
            if visible_score is not None and status not in PENDING_STATUSES:
                return row
        time.sleep(poll_interval)
    raise TimeoutError(f"Timed out waiting for Kaggle score for {filename}. Last row: {last_row}")


def format_score(value: float | None) -> str:
    number = parse_float(value)
    return "" if number is None else f"{number:.5f}"


def run(args: argparse.Namespace) -> None:
    candidates = [path.resolve() for path in args.candidates]
    validate_candidates(candidates, args.test_text, args.sample_submission)
    print(f"validated_candidates={len(candidates)}")

    if args.dry_run:
        for candidate in candidates:
            print(f"dry_run_candidate={rel_workspace(candidate)}")
        return

    if args.require_kaggle_json:
        validate_credentials()
    kaggle_cmd = ensure_kaggle_command(not args.no_install, args.dry_run)
    version_result = run_command(kaggle_cmd + ["--version"], timeout=60, check=True)
    print(version_result.stdout.strip() or version_result.stderr.strip())

    baseline_score = args.baseline_score
    if not args.no_baseline_from_leaderboard:
        detected = detect_leaderboard_baseline(
            kaggle_cmd,
            args.competition,
            args.baseline_team_pattern,
            timeout=120,
        )
        if detected is not None:
            baseline_score = detected
            print(f"baseline_from_leaderboard pattern={args.baseline_team_pattern} score={baseline_score:.5f}")
        else:
            print(f"baseline_from_leaderboard_not_found fallback_score={baseline_score:.5f}")

    before = list_submissions(kaggle_cmd, args.competition, timeout=120)
    print(f"current_kaggle_submissions={len(before)}")

    for candidate in candidates:
        filename = candidate.name
        existing = latest_submission_for_filename(before, filename)
        if existing and not args.resubmit_existing:
            visible_score, score_kind = score_for_stop(existing)
            append_log(
                args.log,
                {
                    "timestamp_utc": utc_now(),
                    "candidate": rel_workspace(candidate),
                    "action": "existing_score",
                    "status": existing.get("status", ""),
                    "public_score": format_score(existing.get("public_score")),
                    "private_score": format_score(existing.get("private_score")),
                    "visible_score": format_score(visible_score),
                    "score_kind": score_kind,
                    "message": "Skipped because filename already has a score. Use --resubmit-existing to override.",
                },
            )
            if visible_score is not None and visible_score > baseline_score:
                update_ledger(
                    args.ledger,
                    candidate,
                    existing,
                    visible_score,
                    score_kind,
                    "kaggle_cli_win_existing",
                )
                print(f"winner_existing={filename} {score_kind}={visible_score:.5f}")
                return
            print(f"skip_existing={filename} {score_kind}={visible_score}")
            continue

        message = f"{args.message_prefix} {candidate.stem} {utc_now()}"
        print(f"submitting={rel_workspace(candidate)}")
        submit_candidate(kaggle_cmd, args.competition, candidate, message, timeout=300)
        scored = poll_until_scored(
            kaggle_cmd,
            args.competition,
            filename,
            poll_interval=args.poll_interval,
            poll_timeout=args.poll_timeout,
        )
        visible_score, score_kind = score_for_stop(scored)
        append_log(
            args.log,
            {
                "timestamp_utc": utc_now(),
                "candidate": rel_workspace(candidate),
                "action": "submitted_score",
                "status": scored.get("status", ""),
                "public_score": format_score(scored.get("public_score")),
                "private_score": format_score(scored.get("private_score")),
                "visible_score": format_score(visible_score),
                "score_kind": score_kind,
                "message": message,
            },
        )
        won = visible_score is not None and visible_score > baseline_score
        update_ledger(
            args.ledger,
            candidate,
            scored,
            visible_score,
            score_kind,
            "kaggle_cli_win" if won else "kaggle_cli_submitted_below_target_baseline",
        )
        print(f"scored={filename} {score_kind}={visible_score} won={won}")
        if won:
            return

        before = list_submissions(kaggle_cmd, args.competition, timeout=120)

    print("no_candidate_beat_baseline")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit Kaggle candidates until one beats a baseline score")
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--baseline-score", type=float, default=DEFAULT_BASELINE_SCORE)
    parser.add_argument("--baseline-team-pattern", default="baseline")
    parser.add_argument("--test-text", type=Path, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--candidates", type=Path, nargs="+", default=DEFAULT_CANDIDATES)
    parser.add_argument("--poll-interval", type=int, default=20)
    parser.add_argument("--poll-timeout", type=int, default=900)
    parser.add_argument("--message-prefix", default="controlled-auto-submit")
    parser.add_argument("--require-kaggle-json", action="store_true")
    parser.add_argument("--no-baseline-from-leaderboard", action="store_true")
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--resubmit-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
