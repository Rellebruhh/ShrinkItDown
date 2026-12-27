#!/usr/bin/env python3
"""Validate development pilot artifacts and build reproducible public reports under reports/dev/."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

COHORT_RUNS = (
    "demo-host-f16",
    "demo-host-q8",
    "demo-host-q4",
    "demo-host-q4cal",
)
REFERENCE_RUN = "demo-host-f16"
INITIAL_CHECK_RUN = "check-host-f16"
INITIAL_CHECK_DEST = "initial-check-host-f16"
TRAIN_RUN = "train-setup-01"
TRAIN_FILES = (
    "config.json",
    "learning.csv",
    "validation.csv",
    "tune-dev.jsonl",
    "pretrain-dev.txt",
    "predictions.jsonl",
)

MATCHING_FIELDS = (
    "sample",
    "revision",
    "cases_sha256",
    "runner_sha256",
    "server_sha256",
    "machine",
    "os",
    "repeats",
    "timeout_s",
    "settings",
    "system_prompt",
    "examples",
)

MODEL_LOCAL_FILES = {
    "demo-host-f16": ".local/models/f16.gguf",
    "demo-host-q8": ".local/models/q8.gguf",
    "demo-host-q4": ".local/models/q4.gguf",
    "demo-host-q4cal": ".local/models/q4cal.gguf",
    "check-host-f16": ".local/models/f16.gguf",
}
SERVER_LOCAL_FILE = ".local/tools/x64/llama-server"
RUNNER_LOCAL_FILE = "reports/pilot-5shot.py"

FORBIDDEN_SUFFIXES = (".gguf", ".safetensors", ".sid", ".ckpt", ".pt", ".log", ".bin", ".tar.gz")
PRIVATE_PATTERNS = (
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"/Users/[^/\s\"']+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"),
    re.compile(r"\b(?:device_serial|serial_number|adb_serial|hostname|username)\b", re.IGNORECASE),
    re.compile(r"\buno-f16-", re.IGNORECASE),
    re.compile(r"\barduino\b", re.IGNORECASE),
    *(re.compile(re.escape(term), re.IGNORECASE) for term in os.getenv("SID_PRIVATE_TERMS", "").split(",") if term),
)
ABS_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|mnt|media)/[^\s\"']+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def normalize_command(command: list[str]) -> list[str]:
    """Replace run-specific --model and --port values so shared server flags can be compared."""
    normalized: list[str] = []
    skip_next = False
    for index, token in enumerate(command):
        if skip_next:
            skip_next = False
            continue
        if token in ("--model", "--port"):
            normalized.extend((token, f"<{token[2:]}>"))
            if index + 1 < len(command):
                skip_next = True
            continue
        normalized.append(token)
    return normalized


def sanitize_value(value: Any, repo_root: Path) -> tuple[Any, list[str]]:
    """Strip absolute repo prefixes or private path strings from manifest metadata."""
    notes: list[str] = []
    repo_prefix = str(repo_root.resolve()) + "/"
    if isinstance(value, str):
        updated = value
        if repo_prefix in updated:
            updated = updated.replace(repo_prefix, "")
            notes.append("stripped_repo_root_prefix")
        if ABS_PATH_RE.search(updated):
            updated = ABS_PATH_RE.sub("<redacted-path>", updated)
            notes.append("redacted_abs_path")
        return updated, notes
    if isinstance(value, list):
        items = []
        for item in value:
            clean_item, item_notes = sanitize_value(item, repo_root)
            items.append(clean_item)
            notes.extend(item_notes)
        return items, notes
    if isinstance(value, dict):
        result = {}
        for key, val in value.items():
            clean_val, val_notes = sanitize_value(val, repo_root)
            result[key] = clean_val
            notes.extend(val_notes)
        return result, notes
    return value, notes


def verify_run_manifest(
    run_id: str,
    run_dir: Path,
    cases_hash: str,
    repo_root: Path,
    check_local: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = run_dir / "manifest.json"
    raw_path = run_dir / "raw.jsonl"
    if not manifest_path.is_file() or not raw_path.is_file():
        raise ValueError(f"{run_id}: missing manifest.json or raw.jsonl in {run_dir}")

    manifest = load_json(manifest_path)
    if manifest.get("run_id") != run_id:
        raise ValueError(f"{run_id}: manifest run_id mismatch ({manifest.get('run_id')!r})")
    if manifest.get("state") != "completed":
        raise ValueError(f"{run_id}: expected completed state, got {manifest.get('state')!r}")
    if manifest.get("sample") != "dev":
        raise ValueError(f"{run_id}: expected sample 'dev', got {manifest.get('sample')!r}")
    warmup = manifest.get("warmup")
    if not isinstance(warmup, dict) or warmup.get("status") not in ("ok", "truncated"):
        raise ValueError(f"{run_id}: unexpected warmup status {warmup!r}")
    if manifest.get("cases_sha256") != cases_hash:
        raise ValueError(
            f"{run_id}: cases_sha256 mismatch ({manifest.get('cases_sha256')} != {cases_hash})"
        )

    actual_raw_hash = sha256_file(raw_path)
    if manifest.get("raw_sha256") != actual_raw_hash:
        raise ValueError(
            f"{run_id}: raw_sha256 mismatch ({manifest.get('raw_sha256')} != {actual_raw_hash})"
        )

    model_bytes = manifest.get("model_bytes")
    peak_rss = manifest.get("peak_rss_kib")
    if not isinstance(model_bytes, int) or model_bytes < 0:
        raise ValueError(f"{run_id}: invalid model_bytes {model_bytes!r}")
    if not isinstance(peak_rss, int) or peak_rss <= 0:
        raise ValueError(f"{run_id}: invalid peak_rss_kib {peak_rss!r}")

    checks: dict[str, str] = {
        "cases_sha256": "verified",
        "raw_sha256": "verified",
    }

    if check_local:
        model_rel = MODEL_LOCAL_FILES.get(run_id)
        if model_rel:
            model_path = repo_root / model_rel
            if model_path.is_file():
                actual_model_hash = sha256_file(model_path)
                actual_model_bytes = model_path.stat().st_size
                if actual_model_hash != manifest.get("model_sha256"):
                    raise ValueError(
                        f"{run_id}: local model_sha256 mismatch "
                        f"({actual_model_hash} != {manifest.get('model_sha256')})"
                    )
                if actual_model_bytes != model_bytes:
                    raise ValueError(
                        f"{run_id}: local model_bytes mismatch ({actual_model_bytes} != {model_bytes})"
                    )
                checks["model_sha256_and_bytes"] = "verified_against_local"
            else:
                checks["model_sha256_and_bytes"] = "skipped_local_missing"

        server_path = repo_root / SERVER_LOCAL_FILE
        if server_path.is_file():
            actual_server_hash = sha256_file(server_path)
            if actual_server_hash != manifest.get("server_sha256"):
                raise ValueError(
                    f"{run_id}: local server_sha256 mismatch "
                    f"({actual_server_hash} != {manifest.get('server_sha256')})"
                )
            checks["server_sha256"] = "verified_against_local"
        else:
            checks["server_sha256"] = "skipped_local_missing"

    else:
        checks["model_sha256_and_bytes"] = "skipped_from_public"
        checks["server_sha256"] = "skipped_from_public"

    # Verify the exact historical script even when the current pilot has changed.
    runner = repo_root / RUNNER_LOCAL_FILE if run_id in COHORT_RUNS else run_dir / "runner.py"
    if sha256_file(runner) != manifest.get("runner_sha256"):
        raise ValueError(f"{run_id}: archived runner hash mismatch")
    checks["runner_sha256"] = "verified_against_preserved_runner"

    return manifest, checks


def verify_cohort_alignment(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ref = manifests[REFERENCE_RUN]
    ref_cmd = normalize_command(ref["command"])
    for run_id in COHORT_RUNS:
        current = manifests[run_id]
        if current["warmup"].get("status") != "ok":
            raise ValueError(f"{run_id}: warmup status must be 'ok' for cohort run")
        for field in MATCHING_FIELDS:
            if current.get(field) != ref.get(field):
                raise ValueError(
                    f"cohort mismatch on {field!r}: {run_id}={current.get(field)!r} "
                    f"vs {REFERENCE_RUN}={ref.get(field)!r}"
                )
        if normalize_command(current["command"]) != ref_cmd:
            raise ValueError(f"cohort mismatch on normalized command flags for {run_id}")
    return {
        "runs": list(COHORT_RUNS),
        "reference": REFERENCE_RUN,
        "matched_fields": list(MATCHING_FIELDS) + ["command_flags_ignoring_model_and_port"],
        "shared": {
            "sample": ref["sample"],
            "revision": ref["revision"],
            "cases_sha256": ref["cases_sha256"],
            "runner_sha256": ref["runner_sha256"],
            "server_sha256": ref["server_sha256"],
            "machine": ref["machine"],
            "os": ref["os"],
            "repeats": ref["repeats"],
            "timeout_s": ref["timeout_s"],
            "settings": ref["settings"],
            "command_flags": ref_cmd,
        },
    }


def summarize_initial_check(
    cohort_ref: dict[str, Any],
    check_manifest: dict[str, Any],
) -> dict[str, Any]:
    same_fields = []
    diff_fields = []
    for field in MATCHING_FIELDS:
        if check_manifest.get(field) == cohort_ref.get(field):
            same_fields.append(field)
        else:
            diff_fields.append(field)
    return {
        "run_id": INITIAL_CHECK_RUN,
        "included_in_cohort": False,
        "reason": "Incompatible prompt, missing 5-shot examples, and different runner script; preserved separately.",
        "same_fields_as_cohort": same_fields,
        "different_fields_vs_cohort": diff_fields,
        "warmup_status": check_manifest["warmup"]["status"],
        "model_sha256": check_manifest["model_sha256"],
        "model_bytes": check_manifest["model_bytes"],
        "peak_rss_kib": check_manifest["peak_rss_kib"],
        "cases_sha256": check_manifest["cases_sha256"],
        "runner_sha256": check_manifest["runner_sha256"],
        "server_sha256": check_manifest["server_sha256"],
        "raw_sha256": check_manifest["raw_sha256"],
    }


def validate_and_summarize_training(train_dir: Path) -> dict[str, Any]:
    for filename in TRAIN_FILES:
        if not (train_dir / filename).is_file():
            raise ValueError(f"{TRAIN_RUN}: missing required file {train_dir / filename}")

    config = load_json(train_dir / "config.json")
    with (train_dir / "learning.csv").open(encoding="utf-8", newline="") as stream:
        learning_rows = list(csv.DictReader(stream))
    if not learning_rows:
        raise ValueError(f"{TRAIN_RUN}: learning.csv is empty")

    phases: dict[str, list[dict[str, str]]] = {}
    for row in learning_rows:
        phases.setdefault(row["phase"], []).append(row)

    curve_summary: dict[str, dict[str, Any]] = {}
    for phase, rows in phases.items():
        first_row, last_row = rows[0], rows[-1]
        best_dev = min(rows, key=lambda r: float(r["dev_loss"]))
        curve_summary[phase] = {
            "steps_recorded": len(rows),
            "first_step": int(first_row["step"]),
            "last_step": int(last_row["step"]),
            "first_train_loss": float(first_row["train_loss"]),
            "last_train_loss": float(last_row["train_loss"]),
            "first_dev_loss": float(first_row["dev_loss"]),
            "last_dev_loss": float(last_row["dev_loss"]),
            "min_dev_loss": float(best_dev["dev_loss"]),
            "min_dev_step": int(best_dev["step"]),
        }

    with (train_dir / "validation.csv").open(encoding="utf-8", newline="") as stream:
        validation_rows = list(csv.DictReader(stream))

    tune_dev = [json.loads(line) for line in (train_dir / "tune-dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = [json.loads(line) for line in (train_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    exact_matches_by_phase: dict[str, int] = {}
    valid_json_by_phase: dict[str, int] = {}
    counts_by_phase: dict[str, int] = {}
    for row in predictions:
        phase = row["phase"]
        counts_by_phase[phase] = counts_by_phase.get(phase, 0) + 1
        exact_matches_by_phase.setdefault(phase, 0)
        valid_json_by_phase.setdefault(phase, 0)
        try:
            parsed = json.loads(row["raw"])
        except ValueError:
            continue
        if isinstance(parsed, dict):
            valid_json_by_phase[phase] += 1
            if parsed == row["expected"]:
                exact_matches_by_phase[phase] += 1

    return {
        "run_id": TRAIN_RUN,
        "weights_excluded": True,
        "config": config,
        "tune_dev_cases": len(tune_dev),
        "learning_curves": curve_summary,
        "validation_rows": validation_rows,
        "predictions": {
            phase: {
                "cases": counts_by_phase[phase],
                "valid_json_objects": valid_json_by_phase[phase],
                "exact_expected_matches": exact_matches_by_phase[phase],
            }
            for phase in sorted(counts_by_phase)
        },
    }


def run_tool(repo_root: Path, command: list[str]) -> None:
    proc = subprocess.run(command, cwd=repo_root, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(command)}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def scan_public_tree(out_dir: Path, *, source_user: str = "") -> None:
    # Only new exports originate from this account. A reader's login may be an
    # ordinary word in the archive (e.g. GitHub Actions uses "runner").
    current_user = source_user
    extra_user_re = (
        re.compile(rf"\b{re.escape(current_user)}\b", re.IGNORECASE)
        if len(current_user) >= 4
        else None
    )
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        lower = rel.lower()
        if any(lower.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
            raise ValueError(f"forbidden artifact in public report tree: {rel}")
        text = path.read_text(encoding="utf-8")
        for pattern in PRIVATE_PATTERNS:
            match = pattern.search(text)
            if match:
                raise ValueError(f"private/device string {match.group(0)!r} found in {rel}")
        if extra_user_re:
            match = extra_user_re.search(text)
            if match:
                raise ValueError(f"current username {match.group(0)!r} found in {rel}")


def compute_checksums(out_dir: Path) -> list[str]:
    lines = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    return lines


def verify_checksums(out_dir: Path) -> int:
    checksums_path = out_dir / "SHA256SUMS"
    if not checksums_path.is_file():
        raise ValueError(f"missing {checksums_path}")
    recorded: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        recorded[rel] = digest
    actual_lines = compute_checksums(out_dir)
    actual: dict[str, str] = {}
    for line in actual_lines:
        digest, rel = line.split("  ", 1)
        actual[rel] = digest
    if recorded != actual:
        missing = sorted(set(recorded) - set(actual))
        extra = sorted(set(actual) - set(recorded))
        changed = sorted(k for k in set(recorded) & set(actual) if recorded[k] != actual[k])
        raise ValueError(
            f"SHA256SUMS mismatch: missing={missing} extra={extra} changed={changed}"
        )
    return len(actual)


def copy_clean_manifest(src: Path, dst: Path, repo_root: Path) -> list[str]:
    data = load_json(src)
    clean_data, notes = sanitize_value(data, repo_root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Preserve original key order from pilot.py for readability.
    dst.write_text(json.dumps(clean_data, indent=2) + "\n", encoding="utf-8")
    return sorted(set(notes))


def rel_arg(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_public_report(args: argparse.Namespace) -> None:
    repo_root = args.repo_root.resolve()
    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else repo_root / args.runs_dir
    out_dir = args.out if args.out.is_absolute() else repo_root / args.out
    cases_path = args.cases if args.cases.is_absolute() else repo_root / args.cases

    if not cases_path.is_file():
        raise ValueError(f"missing cases file: {cases_path}")
    cases_hash = sha256_file(cases_path)

    public_runs_dir = out_dir / "runs"
    public_check_dir = out_dir / INITIAL_CHECK_DEST
    public_train_dir = out_dir / TRAIN_RUN

    sanitization_notes: dict[str, list[str]] = {}
    if args.from_public or args.verify:
        cohort_sources = {run_id: public_runs_dir / run_id for run_id in COHORT_RUNS}
        check_source = public_check_dir
        train_source = public_train_dir
        check_local = False
    else:
        cohort_sources = {run_id: runs_dir / run_id for run_id in COHORT_RUNS}
        check_source = runs_dir / INITIAL_CHECK_RUN
        train_source = runs_dir / TRAIN_RUN
        check_local = True

    manifests: dict[str, dict[str, Any]] = {}
    cohort_checks: dict[str, dict[str, str]] = {}
    for run_id in COHORT_RUNS:
        manifest, checks = verify_run_manifest(
            run_id, cohort_sources[run_id], cases_hash, repo_root, check_local=check_local
        )
        manifests[run_id] = manifest
        cohort_checks[run_id] = checks

    alignment = verify_cohort_alignment(manifests)

    check_manifest, check_checks = verify_run_manifest(
        INITIAL_CHECK_RUN, check_source, cases_hash, repo_root, check_local=check_local
    )
    initial_summary = summarize_initial_check(manifests[REFERENCE_RUN], check_manifest)
    training_summary = validate_and_summarize_training(train_source)

    if args.verify:
        scan_public_tree(out_dir)
        file_count = verify_checksums(out_dir)
        print(
            f"Verified {out_dir}: cohort={len(COHORT_RUNS)} runs aligned, "
            f"initial check separated, training pilot validated, {file_count} checksums OK."
        )
        return

    if not args.from_public:
        for run_id in COHORT_RUNS:
            dest = public_runs_dir / run_id
            dest.mkdir(parents=True, exist_ok=True)
            notes = copy_clean_manifest(
                cohort_sources[run_id] / "manifest.json", dest / "manifest.json", repo_root
            )
            if notes:
                sanitization_notes[f"runs/{run_id}/manifest.json"] = notes
            shutil.copyfile(cohort_sources[run_id] / "raw.jsonl", dest / "raw.jsonl")

        public_check_dir.mkdir(parents=True, exist_ok=True)
        notes = copy_clean_manifest(
            check_source / "manifest.json", public_check_dir / "manifest.json", repo_root
        )
        if notes:
            sanitization_notes[f"{INITIAL_CHECK_DEST}/manifest.json"] = notes
        shutil.copyfile(check_source / "raw.jsonl", public_check_dir / "raw.jsonl")
        if (check_source / "runner.py").is_file():
            shutil.copyfile(check_source / "runner.py", public_check_dir / "runner.py")

        public_train_dir.mkdir(parents=True, exist_ok=True)
        for filename in TRAIN_FILES:
            shutil.copyfile(train_source / filename, public_train_dir / filename)

    cases_arg = rel_arg(cases_path, repo_root)
    eval_out = out_dir / "evaluation"
    eval_cmd = [
        sys.executable,
        "evaluation/report.py",
        "--cases",
        cases_arg,
        "--reference",
        REFERENCE_RUN,
        "--out",
        rel_arg(eval_out, repo_root),
        "--workload",
        args.workload,
        "--threshold",
        str(args.threshold),
        "--sample",
        "dev",
    ]
    for run_id in COHORT_RUNS:
        m = manifests[run_id]
        raw_arg = rel_arg(public_runs_dir / run_id / "raw.jsonl", repo_root)
        eval_cmd.extend(("--run", run_id, args.device, str(m["model_bytes"]), str(m["peak_rss_kib"]), raw_arg))
    run_tool(repo_root, eval_cmd)

    check_eval_cmd = [
        sys.executable,
        "evaluation/report.py",
        "--cases",
        cases_arg,
        "--reference",
        INITIAL_CHECK_RUN,
        "--run",
        INITIAL_CHECK_RUN,
        args.device,
        str(check_manifest["model_bytes"]),
        str(check_manifest["peak_rss_kib"]),
        rel_arg(public_check_dir / "raw.jsonl", repo_root),
        "--out",
        rel_arg(public_check_dir, repo_root),
        "--workload",
        "room-tool-initial-check-incompatible-prompt",
        "--threshold",
        str(args.threshold),
        "--sample",
        "dev",
    ]
    run_tool(repo_root, check_eval_cmd)

    learning_cmd = [
        sys.executable,
        "evaluation/learning.py",
        "--run-id",
        TRAIN_RUN,
        "--input",
        rel_arg(public_train_dir / "learning.csv", repo_root),
        "--out",
        rel_arg(public_train_dir / "learning.svg", repo_root),
    ]
    run_tool(repo_root, learning_cmd)

    eval_report = load_json(eval_out / "report.json")
    check_report = load_json(public_check_dir / "report.json")

    summary = {
        "schema_version": 1,
        "scope": "development_laptop_smoke_test_only",
        "deployment_evidence": False,
        "final_claims_allowed": False,
        "pareto_claims_allowed": False,
        "device_label": args.device,
        "workload": args.workload,
        "sample": "dev",
        "cases_path": cases_arg,
        "cases_sha256": cases_hash,
        "cohort_alignment": alignment,
        "cohort_digests": {
            run_id: {
                "model_sha256": manifests[run_id]["model_sha256"],
                "raw_sha256": manifests[run_id]["raw_sha256"],
                "cases_sha256": manifests[run_id]["cases_sha256"],
                "runner_sha256": manifests[run_id]["runner_sha256"],
                "server_sha256": manifests[run_id]["server_sha256"],
            }
            for run_id in COHORT_RUNS
        },
        "cohort_outcomes": [
            {
                "id": run["id"],
                "model_bytes": run["model_bytes"],
                "peak_rss_kib": run["peak_rss_kib"],
                "overall_successes": run["successes"],
                "cases": run["cases"],
                "supported_correct": run["supported"]["correct_calls"],
                "supported_n": run["supported"]["n"],
                "supported_accuracy_pct": run["supported"]["accuracy_pct"],
                "correct_abstentions": run["unsupported"]["correct_abstentions"],
                "wrong_calls_on_unsupported": run["unsupported"]["wrong_calls"],
                "unsupported_n": run["unsupported"]["n"],
                "median_latency_ms": run["timing"]["latency_ms"]["median"],
                "p95_latency_ms": run["timing"]["latency_ms"]["p95"],
                "accuracy_gate": run["accuracy_gate"],
                "pareto": run["pareto"],
                "paired_vs_reference": run["paired_vs_reference"],
            }
            for run in eval_report["runs"]
        ],
        "initial_check_preserved_separately": {
            **initial_summary,
            "outcomes": {
                "overall_successes": check_report["runs"][0]["successes"],
                "cases": check_report["runs"][0]["cases"],
                "supported_correct": check_report["runs"][0]["supported"]["correct_calls"],
                "supported_n": check_report["runs"][0]["supported"]["n"],
                "outcome_counts": check_report["runs"][0]["outcome_counts"],
                "trial_status_counts": check_report["runs"][0]["trial_status_counts"],
            },
        },
        "training_pilot": training_summary,
        "excluded_artifacts": [
            "*.sid model weights (train-setup-01)",
            "*.gguf model weights (.local/models/)",
            "server.log files",
            "interrupted hardware pilot directory (incomplete, contains device serial and remote paths)",
        ],
        "sanitization_notes": sanitization_notes,
        "regeneration": {
            "from_local_runs": "python3 tools/summarize.py",
            "from_public_bundle": "python3 tools/summarize.py --from-public",
            "verify_only": "python3 tools/summarize.py --verify",
        },
    }
    write_json(out_dir / "summary.json", summary)

    scan_public_tree(out_dir, source_user="" if args.from_public else os.getenv("USER", ""))
    checksum_lines = compute_checksums(out_dir)
    (out_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    local_verified = sum(
        1
        for checks in (*cohort_checks.values(), check_checks)
        for status in checks.values()
        if status.startswith("verified_against_")
    )
    print(
        f"Built {out_dir}: {len(COHORT_RUNS)} cohort runs, separate {INITIAL_CHECK_DEST}, "
        f"{TRAIN_RUN} curves, {local_verified} local binary/model checks, {len(checksum_lines)} checksums."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("reports/dev"))
    parser.add_argument("--cases", type=Path, default=Path("evaluation/data/dev.jsonl"))
    parser.add_argument("--device", default="laptop-x86_64-dev")
    parser.add_argument("--workload", default="room-tool-single-step-5shot-t0-n40-c512-t2")
    parser.add_argument("--threshold", default="80")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-public",
        action="store_true",
        help="Regenerate derived reports, SVGs, summary.json, and SHA256SUMS from existing reports/dev/ inputs.",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Validate hashes, matching fields, privacy scan, and SHA256SUMS without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    try:
        build_public_report(parse_args(argv))
    except (OSError, ValueError, KeyError, RuntimeError, csv.Error) as error:
        print(f"summarize: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
