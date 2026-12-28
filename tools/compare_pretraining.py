#!/usr/bin/env python3
"""Deterministic offline audit and report generator for paired synthetic-v2 runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.metrics import classify, strict_json, tool_call  # noqa: E402
from evaluation.svg import add, axes, canvas, limits, number, write_svg  # noqa: E402

ARMS = ("scratch", "pretrain")
PLANNED_SEEDS = (7, 13, 29)
RUN_DIR_RE = re.compile(r"^(scratch|pretrain)-s(0|[1-9][0-9]*)$")
ARM_PREFIX_RE = re.compile(r"^(scratch|pretrain)($|[^A-Za-z0-9]|-)")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_FILES = (
    "config.json",
    "learning.csv",
    "predictions.jsonl",
    "validation.csv",
    "tune-dev.jsonl",
    "pretrain-dev.txt",
)
REQUIRED_CONFIG_KEYS = (
    "format",
    "corpus",
    "seed",
    "width",
    "layers",
    "heads",
    "context",
    "vocabulary",
    "parameters",
    "optimizer",
    "gradient_clip_norm",
    "pretrain_steps",
    "tune_steps",
    "pretrain_learning_rate",
    "tune_learning_rate",
    "log_interval",
)
REQUIRED_SPLIT_KEYS = ("pretrain", "pretrain_dev", "tune", "tune_dev")
REQUIRED_V2_CONFIG_KEYS = (
    "corpus_sha256",
    "splits",
    "tune_reset_optimizer",
    "tune_sampler_seed",
)
PAIR_MATCH_CONFIG_KEYS = (
    "format",
    "corpus",
    "seed",
    "width",
    "layers",
    "heads",
    "context",
    "vocabulary",
    "parameters",
    "optimizer",
    "gradient_clip_norm",
    "pretrain_learning_rate",
    "tune_steps",
    "tune_learning_rate",
    "log_interval",
)
OPTIONAL_PAIR_MATCH_KEYS = REQUIRED_V2_CONFIG_KEYS
POOL_MATCH_CONFIG_KEYS = (
    "format",
    "corpus",
    "width",
    "layers",
    "heads",
    "context",
    "vocabulary",
    "parameters",
    "optimizer",
    "gradient_clip_norm",
    "pretrain_learning_rate",
    "tune_steps",
    "tune_learning_rate",
    "log_interval",
)
OPTIONAL_POOL_MATCH_KEYS = ("corpus_sha256", "splits", "tune_reset_optimizer")
PREDICTION_PHASES = ("initial", "pretrain", "tune")
OUTCOME_KEYS = (
    "correct_call",
    "correct_abstention",
    "invalid_json",
    "invalid_schema",
    "unexpected_abstention",
    "wrong_call_on_unsupported",
    "wrong_tool",
    "wrong_arguments",
)
ERROR_DETAIL_KEYS = (
    "empty_output",
    "malformed_json",
    "invalid_json",
    "invalid_schema",
    "invalid_output",
    "wrong_call_on_unsupported",
    "wrong_tool",
    "wrong_arguments",
    "unexpected_abstention",
)
ARM_COLORS = {"scratch": "#6b7c8c", "pretrain": "#105a93"}
OUTPUT_FILES = (
    "summary.json",
    "report.md",
    "outcomes.svg",
    "dev-loss.svg",
    "learning-curves.svg",
)


def is_int(value: Any) -> bool:
    return type(value) is int


def is_finite_pos_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def is_nonempty_str(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def is_sha256_hex(value: Any) -> bool:
    return type(value) is str and bool(SHA256_RE.fullmatch(value))


def json_exact_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_nonneg_float(raw: Any, location: str, field: str) -> float:
    if raw is None or not isinstance(raw, str) or raw.strip() == "":
        raise ValueError(f"{location}: missing numeric field {field!r}")
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{location}: {field!r} must be finite and nonnegative")
    return value


def parse_nonneg_int(raw: Any, location: str, field: str) -> int:
    if raw is None or not isinstance(raw, str) or not re.fullmatch(r"0|[1-9][0-9]*", raw.strip()):
        raise ValueError(f"{location}: {field!r} must be a canonical nonnegative integer")
    return int(raw.strip())


def read_strict_jsonl(path: Path, rel: str) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), 1):
        location = f"{rel}:{line_no}"
        try:
            obj = strict_json(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{location}: invalid JSON: {exc}") from exc
        if type(obj) is not dict:
            raise ValueError(f"{location}: expected a JSON object")
        rows.append((location, obj))
    return rows


def validate_v2_config_fields(config: dict[str, Any], rel: str) -> None:
    missing = [key for key in REQUIRED_V2_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"{rel}: format 2 missing required fields {', '.join(missing)}")
    if not is_sha256_hex(config["corpus_sha256"]):
        raise ValueError(f"{rel}: 'corpus_sha256' must be a 64-character lowercase hex SHA-256")
    splits = config["splits"]
    if type(splits) is not dict or not splits:
        raise ValueError(f"{rel}: 'splits' must be a nonempty JSON object")
    missing_splits = [key for key in REQUIRED_SPLIT_KEYS if key not in splits]
    if missing_splits:
        raise ValueError(f"{rel}: splits missing required keys {', '.join(missing_splits)}")
    for key in REQUIRED_SPLIT_KEYS:
        entry = splits[key]
        if type(entry) is not dict:
            raise ValueError(f"{rel}: splits.{key} must be a JSON object")
        if not is_int(entry.get("count")) or entry["count"] <= 0:
            raise ValueError(f"{rel}: splits.{key}.count must be a positive integer")
        if not is_sha256_hex(entry.get("sha256")):
            raise ValueError(
                f"{rel}: splits.{key}.sha256 must be a 64-character lowercase hex SHA-256"
            )
    if config["tune_reset_optimizer"] is not True:
        raise ValueError(f"{rel}: format 2 requires 'tune_reset_optimizer' to be true")
    if not is_int(config["tune_sampler_seed"]) or config["tune_sampler_seed"] < 0:
        raise ValueError(f"{rel}: 'tune_sampler_seed' must be a nonnegative integer")


def load_config(path: Path, rel: str, expected_arm: str, expected_seed: int) -> dict[str, Any]:
    try:
        config = strict_json(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{rel}: invalid JSON: {exc}") from exc
    if type(config) is not dict:
        raise ValueError(f"{rel}: expected a JSON object")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"{rel}: missing required fields {', '.join(missing)}")

    for key in ("format", "width", "layers", "heads", "context", "vocabulary", "parameters", "tune_steps", "log_interval"):
        if not is_int(config[key]) or config[key] <= 0:
            raise ValueError(f"{rel}: {key!r} must be a positive integer")
    for key in ("seed", "pretrain_steps"):
        if not is_int(config[key]) or config[key] < 0:
            raise ValueError(f"{rel}: {key!r} must be a nonnegative integer")
    for key in ("corpus", "optimizer"):
        if not is_nonempty_str(config[key]):
            raise ValueError(f"{rel}: {key!r} must be a nonempty string")
    for key in ("gradient_clip_norm", "pretrain_learning_rate", "tune_learning_rate"):
        if not is_finite_pos_number(config[key]):
            raise ValueError(f"{rel}: {key!r} must be a finite positive number")

    if config["format"] == 2:
        validate_v2_config_fields(config, rel)

    if config["seed"] != expected_seed:
        raise ValueError(f"{rel}: seed {config['seed']} does not match folder seed {expected_seed}")
    if expected_arm == "scratch" and config["pretrain_steps"] != 0:
        raise ValueError(f"{rel}: scratch arm must have pretrain_steps == 0, got {config['pretrain_steps']}")
    if expected_arm == "pretrain" and config["pretrain_steps"] <= 0:
        raise ValueError(f"{rel}: pretrain arm must have pretrain_steps > 0, got {config['pretrain_steps']}")
    return config


def load_tune_dev(path: Path, rel: str) -> tuple[bytes, str, list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    raw = path.read_bytes()
    rows = read_strict_jsonl(path, rel)
    if not rows:
        raise ValueError(f"{rel}: empty tune-dev set")
    ordered: list[tuple[str, dict[str, Any]]] = []
    by_request: dict[str, dict[str, Any]] = {}
    for location, obj in rows:
        if obj.keys() != {"request", "expected"}:
            raise ValueError(f"{location}: expected keys 'request' and 'expected'")
        request = obj["request"]
        expected = obj["expected"]
        if not is_nonempty_str(request):
            raise ValueError(f"{location}: 'request' must be a nonempty string")
        if not tool_call(expected):
            raise ValueError(f"{location}: invalid 'expected' tool call")
        if request in by_request:
            raise ValueError(f"{location}: duplicate request {request!r}")
        ordered.append((request, expected))
        by_request[request] = expected
    return raw, sha256_bytes(raw), ordered, by_request


def load_pretrain_dev(path: Path, rel: str) -> tuple[bytes, str, int]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{rel}: empty pretrain-dev set")
    return raw, sha256_bytes(raw), len(lines)


def verify_config_splits(
    config: dict[str, Any],
    rel: str,
    pretrain_dev_sha: str,
    pretrain_dev_count: int,
    tune_dev_sha: str,
    tune_dev_count: int,
) -> None:
    splits = config.get("splits")
    if splits is None:
        return
    if type(splits) is not dict:
        raise ValueError(f"{rel}: 'splits' must be a JSON object")
    for key, expected_sha, expected_count in (
        ("pretrain_dev", pretrain_dev_sha, pretrain_dev_count),
        ("tune_dev", tune_dev_sha, tune_dev_count),
    ):
        entry = splits.get(key)
        if type(entry) is not dict:
            raise ValueError(f"{rel}: splits.{key} must be a JSON object")
        if entry.get("sha256") != expected_sha:
            raise ValueError(f"{rel}: splits.{key}.sha256 does not match actual file")
        if entry.get("count") != expected_count:
            raise ValueError(
                f"{rel}: splits.{key}.count={entry.get('count')} does not match actual count {expected_count}"
            )


def load_learning(path: Path, rel: str, config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    curves: dict[str, list[dict[str, Any]]] = {"pretrain": [], "tune": []}
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["phase", "step", "train_loss", "dev_loss"]:
            raise ValueError(f"{rel}: expected CSV header phase,step,train_loss,dev_loss")
        for row in reader:
            location = f"{rel}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{location}: unexpected extra CSV column")
            phase = (row.get("phase") or "").strip()
            if phase not in curves:
                raise ValueError(f"{location}: unexpected phase {phase!r}")
            step = parse_nonneg_int(row.get("step"), location, "step")
            if (phase, step) in seen:
                raise ValueError(f"{location}: duplicate step {step} for phase {phase!r}")
            seen.add((phase, step))
            train_loss = parse_nonneg_float(row.get("train_loss"), location, "train_loss")
            dev_loss = parse_nonneg_float(row.get("dev_loss"), location, "dev_loss")
            limit = config["pretrain_steps"] if phase == "pretrain" else config["tune_steps"]
            if step > limit:
                raise ValueError(f"{location}: step {step} exceeds {phase}_steps={limit}")
            curves[phase].append({"step": step, "train_loss": train_loss, "dev_loss": dev_loss})

    for phase in ("pretrain", "tune"):
        curves[phase].sort(key=lambda item: item["step"])

    if not curves["tune"]:
        raise ValueError(f"{rel}: missing tune rows")
    if curves["tune"][-1]["step"] != config["tune_steps"]:
        raise ValueError(
            f"{rel}: final tune step {curves['tune'][-1]['step']} != tune_steps {config['tune_steps']}"
        )
    if config["pretrain_steps"] > 0:
        if not curves["pretrain"] or curves["pretrain"][-1]["step"] != config["pretrain_steps"]:
            last = curves["pretrain"][-1]["step"] if curves["pretrain"] else None
            raise ValueError(
                f"{rel}: final pretrain step {last} != pretrain_steps {config['pretrain_steps']}"
            )
    elif curves["pretrain"] and any(row["step"] != 0 for row in curves["pretrain"]):
        raise ValueError(f"{rel}: scratch run must not have nonzero pretrain steps")
    return curves


def load_validation(
    path: Path,
    rel: str,
    config: dict[str, Any],
    learning: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["phase", "pretrain_dev_loss", "tune_dev_loss"]:
            raise ValueError(f"{rel}: expected CSV header phase,pretrain_dev_loss,tune_dev_loss")
        for row in reader:
            location = f"{rel}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{location}: unexpected extra CSV column")
            phase = (row.get("phase") or "").strip()
            if phase not in PREDICTION_PHASES:
                raise ValueError(f"{location}: unexpected phase {phase!r}")
            if phase in rows:
                raise ValueError(f"{location}: duplicate phase {phase!r}")
            rows[phase] = {
                "pretrain_dev_loss": parse_nonneg_float(
                    row.get("pretrain_dev_loss"), location, "pretrain_dev_loss"
                ),
                "tune_dev_loss": parse_nonneg_float(
                    row.get("tune_dev_loss"), location, "tune_dev_loss"
                ),
            }
    missing = [phase for phase in PREDICTION_PHASES if phase not in rows]
    if missing:
        raise ValueError(f"{rel}: missing validation phases {', '.join(missing)}")

    if config["pretrain_steps"] == 0:
        for key in ("pretrain_dev_loss", "tune_dev_loss"):
            if not math.isclose(rows["initial"][key], rows["pretrain"][key], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"{rel}: scratch run initial.{key}={rows['initial'][key]} "
                    f"!= pretrain.{key}={rows['pretrain'][key]}"
                )

    final_curve_loss = learning["tune"][-1]["dev_loss"]
    final_val_loss = rows["tune"]["tune_dev_loss"]
    if not math.isclose(final_curve_loss, final_val_loss, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"{rel}: validation tune.tune_dev_loss={final_val_loss} disagrees with "
            f"learning.csv final tune dev_loss={final_curve_loss}"
        )
    return rows


def load_predictions(
    path: Path,
    rel: str,
    tune_dev: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_phase: dict[str, dict[str, dict[str, Any]]] = {phase: {} for phase in PREDICTION_PHASES}
    for location, obj in read_strict_jsonl(path, rel):
        if obj.keys() != {"phase", "request", "expected", "raw"}:
            raise ValueError(f"{location}: expected keys 'phase', 'request', 'expected', 'raw'")
        phase = obj["phase"]
        request = obj["request"]
        expected = obj["expected"]
        raw = obj["raw"]
        if phase not in by_phase:
            raise ValueError(f"{location}: invalid phase {phase!r}")
        if not is_nonempty_str(request):
            raise ValueError(f"{location}: 'request' must be a nonempty string")
        if type(raw) is not str:
            raise ValueError(f"{location}: 'raw' must be a string")
        if not tool_call(expected):
            raise ValueError(f"{location}: invalid 'expected' tool call")
        if request in by_phase[phase]:
            raise ValueError(f"{location}: duplicate {phase!r} prediction for request {request!r}")
        if request not in tune_dev:
            raise ValueError(f"{location}: unexpected {phase!r} prediction for unknown request {request!r}")
        if expected != tune_dev[request]:
            raise ValueError(f"{location}: mismatched expected call for request {request!r}")
        by_phase[phase][request] = obj

    tune_preds = by_phase["tune"]
    missing = [request for request in tune_dev if request not in tune_preds]
    if missing:
        raise ValueError(f"{rel}: missing final tune predictions for {len(missing)} request(s): {missing[0]!r}")
    return tune_preds


def summarize_arm(
    run_name: str,
    arm: str,
    seed: int,
    config: dict[str, Any],
    tune_dev_ordered: list[tuple[str, dict[str, Any]]],
    tune_preds: dict[str, dict[str, Any]],
    validation: dict[str, dict[str, float]],
    learning: dict[str, list[dict[str, Any]]],
    tune_dev_sha: str,
    pretrain_dev_sha: str,
) -> dict[str, Any]:
    outcomes: dict[str, str] = {}
    counts: Counter[str] = Counter()
    supported_n = 0
    unsupported_n = 0
    empty_output = 0
    malformed_json = 0
    for request, expected in tune_dev_ordered:
        raw = tune_preds[request]["raw"]
        outcome = classify({"status": "ok", "response": raw}, expected)
        outcomes[request] = outcome
        counts[outcome] += 1
        if outcome == "invalid_json":
            if raw.strip() == "":
                empty_output += 1
            else:
                malformed_json += 1
        if expected["tool"] == "none":
            unsupported_n += 1
        else:
            supported_n += 1

    total_n = len(tune_dev_ordered)
    invalid_json = counts["invalid_json"]
    invalid_schema = counts["invalid_schema"]
    invalid_output = invalid_json + invalid_schema
    correct_calls = counts["correct_call"]
    correct_abstentions = counts["correct_abstention"]
    best_tune_row = min(learning["tune"], key=lambda row: (row["dev_loss"], row["step"]))

    return {
        "run_dir": run_name,
        "arm": arm,
        "seed": seed,
        "format": config["format"],
        "corpus": config["corpus"],
        "pretrain_steps": config["pretrain_steps"],
        "tune_steps": config["tune_steps"],
        "parameters": config["parameters"],
        "supported": {
            "n": supported_n,
            "correct_calls": correct_calls,
            "accuracy_pct": (100.0 * correct_calls / supported_n) if supported_n else None,
        },
        "unsupported": {
            "n": unsupported_n,
            "correct_abstentions": correct_abstentions,
            "accuracy_pct": (100.0 * correct_abstentions / unsupported_n) if unsupported_n else None,
            "wrong_calls": counts["wrong_call_on_unsupported"],
        },
        "empty_output": empty_output,
        "malformed_json": malformed_json,
        "invalid_json": invalid_json,
        "invalid_schema": invalid_schema,
        "invalid_output": invalid_output,
        "invalid_output_pct": 100.0 * invalid_output / total_n,
        "wrong_call_on_unsupported": counts["wrong_call_on_unsupported"],
        "wrong_tool": counts["wrong_tool"],
        "wrong_arguments": counts["wrong_arguments"],
        "unexpected_abstention": counts["unexpected_abstention"],
        "all_cases": {
            "n": total_n,
            "successes": correct_calls + correct_abstentions,
            "accuracy_pct": 100.0 * (correct_calls + correct_abstentions) / total_n,
        },
        "outcome_counts": {key: counts[key] for key in OUTCOME_KEYS},
        "dev_loss": {
            "initial": validation["initial"],
            "pretrain": validation["pretrain"],
            "tune": validation["tune"],
            "final_tune_dev_loss": validation["tune"]["tune_dev_loss"],
            "final_pretrain_dev_loss": validation["tune"]["pretrain_dev_loss"],
            "best_tune_dev_loss": best_tune_row["dev_loss"],
            "best_tune_step": best_tune_row["step"],
        },
        "heldout_sha256": {
            "tune_dev": tune_dev_sha,
            "pretrain_dev": pretrain_dev_sha,
        },
        "files": {name: f"{run_name}/{name}" for name in REQUIRED_FILES},
        "_outcomes": outcomes,
        "_tune_curve": learning["tune"],
    }


def descriptive_stats(values: list[float | int], *, include_mean: bool = True) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2.0
    return {
        "n": n,
        "min": ordered[0],
        "max": ordered[-1],
        "mean": (math.fsum(ordered) / n) if include_mean else None,
        "median": mid,
    }


def discover_pairs(root: Path) -> list[tuple[int, dict[str, Path]]]:
    if not root.is_dir():
        raise ValueError(f"root directory does not exist: {root.name}")
    by_seed: dict[int, dict[str, Path]] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        match = RUN_DIR_RE.fullmatch(entry.name)
        if not match:
            if ARM_PREFIX_RE.match(entry.name):
                raise ValueError(
                    f"malformed run subfolder name {entry.name!r}; expected scratch-s<seed> or pretrain-s<seed>"
                )
            continue
        arm, seed_text = match.groups()
        seed = int(seed_text)
        slot = by_seed.setdefault(seed, {})
        if arm in slot:
            raise ValueError(f"duplicate subfolder for arm {arm!r}, seed {seed}")
        slot[arm] = entry

    if not by_seed:
        raise ValueError("no paired run subfolders found (expected scratch-s<seed> and pretrain-s<seed>)")

    pairs: list[tuple[int, dict[str, Path]]] = []
    for seed in sorted(by_seed):
        slot = by_seed[seed]
        missing = [arm for arm in ARMS if arm not in slot]
        if missing:
            raise ValueError(f"seed {seed}: missing arm subfolder(s) {', '.join(missing)}")
        pairs.append((seed, slot))
    return pairs


def load_run_arm(run_dir: Path, arm: str, seed: int) -> dict[str, Any]:
    run_name = run_dir.name
    for name in REQUIRED_FILES:
        if not (run_dir / name).is_file():
            raise ValueError(f"{run_name}: missing required file {name}")

    config = load_config(run_dir / "config.json", f"{run_name}/config.json", arm, seed)
    tune_raw, tune_sha, tune_ordered, tune_by_req = load_tune_dev(
        run_dir / "tune-dev.jsonl", f"{run_name}/tune-dev.jsonl"
    )
    pre_raw, pre_sha, pre_count = load_pretrain_dev(
        run_dir / "pretrain-dev.txt", f"{run_name}/pretrain-dev.txt"
    )
    verify_config_splits(config, f"{run_name}/config.json", pre_sha, pre_count, tune_sha, len(tune_ordered))
    learning = load_learning(run_dir / "learning.csv", f"{run_name}/learning.csv", config)
    validation = load_validation(run_dir / "validation.csv", f"{run_name}/validation.csv", config, learning)
    tune_preds = load_predictions(run_dir / "predictions.jsonl", f"{run_name}/predictions.jsonl", tune_by_req)

    return {
        "arm": arm,
        "seed": seed,
        "run_name": run_name,
        "config": config,
        "tune_raw": tune_raw,
        "tune_sha": tune_sha,
        "tune_ordered": tune_ordered,
        "pre_raw": pre_raw,
        "pre_sha": pre_sha,
        "learning": learning,
        "validation": validation,
        "tune_preds": tune_preds,
    }


def validate_pair(seed: int, scratch: dict[str, Any], pretrain: dict[str, Any]) -> None:
    sc, pr = scratch["config"], pretrain["config"]
    for key in PAIR_MATCH_CONFIG_KEYS:
        if sc[key] != pr[key]:
            raise ValueError(
                f"seed {seed}: mismatch in config.{key}: scratch={sc[key]!r} vs pretrain={pr[key]!r}"
            )
    for key in OPTIONAL_PAIR_MATCH_KEYS:
        if (key in sc) != (key in pr) or not json_exact_equal(sc.get(key), pr.get(key)):
            raise ValueError(
                f"seed {seed}: mismatch in config.{key}: scratch={sc.get(key)!r} vs pretrain={pr.get(key)!r}"
            )
    if scratch["tune_sha"] != pretrain["tune_sha"] or scratch["tune_raw"] != pretrain["tune_raw"]:
        raise ValueError(f"seed {seed}: tune-dev.jsonl differs between scratch and pretrain")
    if scratch["pre_sha"] != pretrain["pre_sha"] or scratch["pre_raw"] != pretrain["pre_raw"]:
        raise ValueError(f"seed {seed}: pretrain-dev.txt differs between scratch and pretrain")

    s_init = scratch["validation"]["initial"]
    p_init = pretrain["validation"]["initial"]
    for key in ("pretrain_dev_loss", "tune_dev_loss"):
        if not math.isclose(s_init[key], p_init[key], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"seed {seed}: initial validation {key} differs within pair: "
                f"scratch={s_init[key]} vs pretrain={p_init[key]}"
            )


def validate_across_pairs(loaded_pairs: list[tuple[int, dict[str, dict[str, Any]]]]) -> None:
    ref_seed, ref_arms = loaded_pairs[0]
    ref_sc = ref_arms["scratch"]["config"]
    ref_pr = ref_arms["pretrain"]["config"]
    for seed, arms in loaded_pairs[1:]:
        sc = arms["scratch"]["config"]
        pr = arms["pretrain"]["config"]
        for key in POOL_MATCH_CONFIG_KEYS:
            if sc[key] != ref_sc[key]:
                raise ValueError(
                    f"cannot pool across seeds: config.{key} differs between "
                    f"seed {ref_seed} ({ref_sc[key]!r}) and seed {seed} ({sc[key]!r})"
                )
        for key in OPTIONAL_POOL_MATCH_KEYS:
            if (key in sc) != (key in ref_sc) or not json_exact_equal(sc.get(key), ref_sc.get(key)):
                raise ValueError(
                    f"cannot pool across seeds: config.{key} differs between "
                    f"seed {ref_seed} ({ref_sc.get(key)!r}) and seed {seed} ({sc.get(key)!r})"
                )
        if pr["pretrain_steps"] != ref_pr["pretrain_steps"]:
            raise ValueError(
                f"cannot pool across seeds: treatment pretrain_steps differs between "
                f"seed {ref_seed} ({ref_pr['pretrain_steps']!r}) and seed {seed} ({pr['pretrain_steps']!r})"
            )


def count_transitions(
    tune_ordered: list[tuple[str, dict[str, Any]]],
    scratch_outcomes: dict[str, str],
    pretrain_outcomes: dict[str, str],
    *,
    supported: bool,
) -> dict[str, int]:
    target = "correct_call" if supported else "correct_abstention"
    both_correct = gained = lost = both_wrong = 0
    for request, expected in tune_ordered:
        is_supported = expected["tool"] != "none"
        if is_supported != supported:
            continue
        s_ok = scratch_outcomes[request] == target
        p_ok = pretrain_outcomes[request] == target
        if s_ok and p_ok:
            both_correct += 1
        elif p_ok and not s_ok:
            gained += 1
        elif s_ok and not p_ok:
            lost += 1
        else:
            both_wrong += 1
    return {
        "both_correct": both_correct,
        "gained": gained,
        "lost": lost,
        "both_wrong": both_wrong,
    }


def opt_delta(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return after - before


def analyze_root(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    discovered = discover_pairs(root)
    loaded_pairs: list[tuple[int, dict[str, dict[str, Any]]]] = []
    for seed, dirs in discovered:
        loaded = {arm: load_run_arm(dirs[arm], arm, seed) for arm in ARMS}
        validate_pair(seed, loaded["scratch"], loaded["pretrain"])
        loaded_pairs.append((seed, loaded))

    validate_across_pairs(loaded_pairs)

    pairs_out: list[dict[str, Any]] = []
    curve_bundles: list[dict[str, Any]] = []
    heldout_sigs: set[tuple[str, str]] = set()

    for seed, loaded in loaded_pairs:
        heldout_sigs.add((loaded["scratch"]["tune_sha"], loaded["scratch"]["pre_sha"]))
        arm_summaries = {
            arm: summarize_arm(
                loaded[arm]["run_name"],
                arm,
                seed,
                loaded[arm]["config"],
                loaded[arm]["tune_ordered"],
                loaded[arm]["tune_preds"],
                loaded[arm]["validation"],
                loaded[arm]["learning"],
                loaded[arm]["tune_sha"],
                loaded[arm]["pre_sha"],
            )
            for arm in ARMS
        }
        s, p = arm_summaries["scratch"], arm_summaries["pretrain"]
        paired_delta = {
            "supported_correct_calls": p["supported"]["correct_calls"] - s["supported"]["correct_calls"],
            "supported_accuracy_pp": opt_delta(p["supported"]["accuracy_pct"], s["supported"]["accuracy_pct"]),
            "unsupported_correct_abstentions": (
                p["unsupported"]["correct_abstentions"] - s["unsupported"]["correct_abstentions"]
            ),
            "unsupported_accuracy_pp": opt_delta(
                p["unsupported"]["accuracy_pct"], s["unsupported"]["accuracy_pct"]
            ),
            "empty_output": p["empty_output"] - s["empty_output"],
            "malformed_json": p["malformed_json"] - s["malformed_json"],
            "invalid_json": p["invalid_json"] - s["invalid_json"],
            "invalid_schema": p["invalid_schema"] - s["invalid_schema"],
            "invalid_output": p["invalid_output"] - s["invalid_output"],
            "invalid_output_pp": p["invalid_output_pct"] - s["invalid_output_pct"],
            "wrong_call_on_unsupported": p["wrong_call_on_unsupported"] - s["wrong_call_on_unsupported"],
            "wrong_tool": p["wrong_tool"] - s["wrong_tool"],
            "wrong_arguments": p["wrong_arguments"] - s["wrong_arguments"],
            "unexpected_abstention": p["unexpected_abstention"] - s["unexpected_abstention"],
            "final_tune_dev_loss": p["dev_loss"]["final_tune_dev_loss"] - s["dev_loss"]["final_tune_dev_loss"],
            "final_pretrain_dev_loss": (
                p["dev_loss"]["final_pretrain_dev_loss"] - s["dev_loss"]["final_pretrain_dev_loss"]
            ),
        }
        transitions = {
            "supported": count_transitions(
                loaded["scratch"]["tune_ordered"], s["_outcomes"], p["_outcomes"], supported=True
            ),
            "unsupported": count_transitions(
                loaded["scratch"]["tune_ordered"], s["_outcomes"], p["_outcomes"], supported=False
            ),
        }
        curve_bundles.append(
            {
                "seed": seed,
                "scratch": s["_tune_curve"],
                "pretrain": p["_tune_curve"],
            }
        )
        for item in (s, p):
            item.pop("_outcomes", None)
            item.pop("_tune_curve", None)

        sc = loaded["scratch"]["config"]
        pairs_out.append(
            {
                "seed": seed,
                "architecture": {
                    "width": sc["width"],
                    "layers": sc["layers"],
                    "heads": sc["heads"],
                    "context": sc["context"],
                    "vocabulary": sc["vocabulary"],
                    "parameters": sc["parameters"],
                },
                "corpus": sc["corpus"],
                "format": sc["format"],
                "tune_steps": sc["tune_steps"],
                "pretrain_steps_treatment": loaded["pretrain"]["config"]["pretrain_steps"],
                "arms": {"scratch": s, "pretrain": p},
                "delta_pretrain_minus_scratch": paired_delta,
                "case_transitions": transitions,
            }
        )

    seeds = [pair["seed"] for pair in pairs_out]
    matches_planned = seeds == list(PLANNED_SEEDS)

    arm_aggregates: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        rows = [pair["arms"][arm] for pair in pairs_out]
        arm_aggregates[arm] = {
            "n_seeds": len(rows),
            "supported_correct_calls": descriptive_stats([r["supported"]["correct_calls"] for r in rows]),
            "supported_accuracy_pct": descriptive_stats(
                [r["supported"]["accuracy_pct"] for r in rows if r["supported"]["accuracy_pct"] is not None]
            ),
            "unsupported_correct_abstentions": descriptive_stats(
                [r["unsupported"]["correct_abstentions"] for r in rows]
            ),
            "unsupported_accuracy_pct": descriptive_stats(
                [r["unsupported"]["accuracy_pct"] for r in rows if r["unsupported"]["accuracy_pct"] is not None]
            ),
            "empty_output": descriptive_stats([r["empty_output"] for r in rows]),
            "malformed_json": descriptive_stats([r["malformed_json"] for r in rows]),
            "invalid_json": descriptive_stats([r["invalid_json"] for r in rows]),
            "invalid_schema": descriptive_stats([r["invalid_schema"] for r in rows]),
            "invalid_output": descriptive_stats([r["invalid_output"] for r in rows]),
            "wrong_call_on_unsupported": descriptive_stats([r["wrong_call_on_unsupported"] for r in rows]),
            "wrong_tool": descriptive_stats([r["wrong_tool"] for r in rows]),
            "wrong_arguments": descriptive_stats([r["wrong_arguments"] for r in rows]),
            "unexpected_abstention": descriptive_stats([r["unexpected_abstention"] for r in rows]),
            "final_tune_dev_loss": descriptive_stats([r["dev_loss"]["final_tune_dev_loss"] for r in rows]),
            "final_pretrain_dev_loss": descriptive_stats(
                [r["dev_loss"]["final_pretrain_dev_loss"] for r in rows]
            ),
        }

    delta_aggregates: dict[str, Any] = {}
    for key in (
        "supported_correct_calls",
        "supported_accuracy_pp",
        "unsupported_correct_abstentions",
        "unsupported_accuracy_pp",
        "empty_output",
        "malformed_json",
        "invalid_json",
        "invalid_schema",
        "invalid_output",
        "wrong_call_on_unsupported",
        "wrong_tool",
        "wrong_arguments",
        "unexpected_abstention",
        "final_tune_dev_loss",
        "final_pretrain_dev_loss",
    ):
        vals = [pair["delta_pretrain_minus_scratch"][key] for pair in pairs_out]
        vals = [v for v in vals if v is not None]
        stats = descriptive_stats(vals, include_mean=matches_planned)
        if stats is not None:
            stats["positive_seeds"] = sum(1 for v in vals if v > 0)
            stats["zero_seeds"] = sum(1 for v in vals if v == 0)
            stats["negative_seeds"] = sum(1 for v in vals if v < 0)
        delta_aggregates[key] = stats

    summary = {
        "schema_version": 2,
        "planned_seeds": list(PLANNED_SEEDS),
        "observed_seeds": seeds,
        "missing_planned_seeds": [s for s in PLANNED_SEEDS if s not in seeds],
        "extra_seeds": [s for s in seeds if s not in PLANNED_SEEDS],
        "matches_planned_seeds": matches_planned,
        "pair_count": len(pairs_out),
        "all_pairs_share_heldout": len(heldout_sigs) == 1,
        "mean_difference_included": matches_planned,
        "mean_difference_reason": (
            None
            if matches_planned
            else "withheld per docs/pretraining-pilot.md until all three planned pairs (7, 13, 29) are present"
        ),
        "methodology": {
            "design": "paired_by_seed_synthetic_dev_audit",
            "independent_samples": False,
            "note": (
                "Repeated random seeds on the same synthetic corpus and held-out dev sets "
                "are optimization repeats, not independent samples from a population. "
                "This report presents descriptive paired differences only; it makes no "
                "statistical significance, causal, or formal generalization claims."
            ),
        },
        "artifacts": {
            "summary_json": "summary.json",
            "report_md": "report.md",
            "outcomes_svg": "outcomes.svg",
            "dev_loss_svg": "dev-loss.svg",
            "learning_curves_svg": "learning-curves.svg",
        },
        "pairs": pairs_out,
        "descriptive_across_seeds": {
            "arms": arm_aggregates,
            "delta_pretrain_minus_scratch": delta_aggregates,
        },
    }
    return summary, curve_bundles


def render_outcomes_svg(path: Path, summary: dict[str, Any]) -> None:
    pairs = summary["pairs"]
    panels = (
        ("Supported correct calls (%)", lambda r: r["supported"]["accuracy_pct"],
         lambda r: f"{r['supported']['correct_calls']}/{r['supported']['n']}"),
        ("Correct abstentions (%)", lambda r: r["unsupported"]["accuracy_pct"],
         lambda r: f"{r['unsupported']['correct_abstentions']}/{r['unsupported']['n']}"),
        ("Invalid JSON/schema (%)", lambda r: r["invalid_output_pct"],
         lambda r: f"{r['invalid_output']}/{r['all_cases']['n']}"),
    )
    panel_w = max(250, 96 * len(pairs) + 60)
    panel_gap = 36
    left_pad = 64
    top_pad = 104
    plot_h = 200
    width = left_pad + len(panels) * panel_w + (len(panels) - 1) * panel_gap + 32
    height = top_pad + plot_h + 78

    root = canvas("Paired synthetic dev outcomes by seed (scratch vs pretrain)", width, height)
    add(
        root, "text",
        "Repeated seeds are not independent samples; descriptive dev counts only.",
        x=32, y=56, font_size=12, fill="#46566a",
    )
    for idx, arm in enumerate(ARMS):
        lx = 32 + idx * 180
        add(root, "rect", x=lx, y=70, width=12, height=12, fill=ARM_COLORS[arm])
        label = "scratch (pretrain=0)" if arm == "scratch" else "pretrain (treatment)"
        add(root, "text", label, x=lx + 18, y=81, font_size=12, fill="#172536")

    for p_idx, (title, pct_fn, frac_fn) in enumerate(panels):
        px = left_pad + p_idx * (panel_w + panel_gap)
        add(root, "text", title, x=px + panel_w / 2, y=top_pad - 10, text_anchor="middle",
            font_size=13, font_weight="bold", fill="#172536")
        for tick in (0, 25, 50, 75, 100):
            ty = round(top_pad + plot_h * (1 - tick / 100), 3)
            add(root, "line", x1=px, x2=px + panel_w, y1=ty, y2=ty, stroke="#e3e9ef")
            if p_idx == 0:
                add(root, "text", str(tick), x=px - 8, y=ty + 4, text_anchor="end", font_size=11, fill="#46566a")
        add(root, "rect", x=px, y=top_pad, width=panel_w, height=plot_h, fill="none", stroke="#607487")

        group_w = panel_w / len(pairs)
        bar_w = min(28.0, (group_w - 22) / 2.0)
        for s_idx, pair in enumerate(pairs):
            gx = px + s_idx * group_w + group_w / 2.0
            add(root, "text", f"s{pair['seed']}", x=round(gx, 3), y=top_pad + plot_h + 18,
                text_anchor="middle", font_size=12, fill="#172536")
            for a_idx, arm in enumerate(ARMS):
                row = pair["arms"][arm]
                pct = pct_fn(row)
                frac = frac_fn(row)
                bx = round(gx + (a_idx - 1) * bar_w + (2 if a_idx == 1 else -2), 3)
                if pct is None:
                    add(root, "text", "n/a", x=round(bx + bar_w / 2, 3), y=top_pad + plot_h - 6,
                        text_anchor="middle", font_size=10, fill="#607487")
                else:
                    bh = round(plot_h * (pct / 100.0), 3)
                    by = round(top_pad + plot_h - bh, 3)
                    rect = add(root, "rect", x=bx, y=by, width=round(bar_w, 3), height=bh, fill=ARM_COLORS[arm])
                    add(rect, "title", f"s{pair['seed']} {arm}: {frac} ({pct:.1f}%)")
                    add(root, "text", frac, x=round(bx + bar_w / 2, 3), y=round(max(top_pad + 12, by - 4), 3),
                        text_anchor="middle", font_size=10, fill="#172536")

    write_svg(root, path)


def render_dev_loss_svg(path: Path, summary: dict[str, Any]) -> None:
    pairs = summary["pairs"]
    panels = (
        ("Final tune-dev loss (lower is better)", "final_tune_dev_loss"),
        ("Final pretrain-dev loss (lower is better)", "final_pretrain_dev_loss"),
    )
    panel_w = max(290, 110 * len(pairs) + 60)
    panel_gap = 64
    left_pad = 72
    top_pad = 108
    plot_h = 210
    width = left_pad + 2 * panel_w + panel_gap + 32
    height = top_pad + plot_h + 78

    root = canvas("Final held-out dev loss by seed (scratch vs pretrain)", width, height)
    add(
        root, "text",
        "Measured on final tuned checkpoint; repeated seeds are not independent samples.",
        x=32, y=56, font_size=12, fill="#46566a",
    )
    for idx, arm in enumerate(ARMS):
        lx = 32 + idx * 180
        add(root, "rect", x=lx, y=70, width=12, height=12, fill=ARM_COLORS[arm])
        label = "scratch (pretrain=0)" if arm == "scratch" else "pretrain (treatment)"
        add(root, "text", label, x=lx + 18, y=81, font_size=12, fill="#172536")

    for p_idx, (title, loss_key) in enumerate(panels):
        px = left_pad + p_idx * (panel_w + panel_gap)
        values = [pair["arms"][arm]["dev_loss"][loss_key] for pair in pairs for arm in ARMS]
        y_min, y_max = 0.0, max(max(values) * 1.15, 1e-6)
        add(root, "text", title, x=px + panel_w / 2, y=top_pad - 10, text_anchor="middle",
            font_size=13, font_weight="bold", fill="#172536")
        for i in range(6):
            yv = y_min + (y_max - y_min) * i / 5
            ty = round(top_pad + plot_h * (1 - i / 5), 3)
            add(root, "line", x1=px, x2=px + panel_w, y1=ty, y2=ty, stroke="#e3e9ef")
            add(root, "text", number(yv), x=px - 8, y=ty + 4, text_anchor="end", font_size=11, fill="#46566a")
        add(root, "rect", x=px, y=top_pad, width=panel_w, height=plot_h, fill="none", stroke="#607487")

        group_w = panel_w / len(pairs)
        bar_w = min(32.0, (group_w - 28) / 2.0)
        for s_idx, pair in enumerate(pairs):
            gx = px + s_idx * group_w + group_w / 2.0
            add(root, "text", f"s{pair['seed']}", x=round(gx, 3), y=top_pad + plot_h + 18,
                text_anchor="middle", font_size=12, fill="#172536")
            for a_idx, arm in enumerate(ARMS):
                val = pair["arms"][arm]["dev_loss"][loss_key]
                bx = round(gx + (a_idx - 1) * bar_w + (2 if a_idx == 1 else -2), 3)
                bh = round(plot_h * (val / y_max), 3)
                by = round(top_pad + plot_h - bh, 3)
                rect = add(root, "rect", x=bx, y=by, width=round(bar_w, 3), height=bh, fill=ARM_COLORS[arm])
                add(rect, "title", f"s{pair['seed']} {arm}: {val:.4f}")
                add(root, "text", f"{val:.2f}", x=round(bx + bar_w / 2, 3),
                    y=round(max(top_pad + 12, by - 4), 3), text_anchor="middle", font_size=10, fill="#172536")

    write_svg(root, path)


def render_learning_curves_svg(path: Path, curve_bundles: list[dict[str, Any]]) -> None:
    panel_w = 580
    panel_h = 190
    row_gap = 82
    top_start = 114
    width = 740
    height = top_start + len(curve_bundles) * panel_h + max(0, len(curve_bundles) - 1) * row_gap + 68

    root = canvas("Tuning-phase tune-dev loss curves by seed", width, height)
    add(
        root, "text",
        "Held-out tune-dev loss versus tuning step; repeated seeds are not independent samples.",
        x=32, y=56, font_size=12, fill="#46566a",
    )
    for idx, arm in enumerate(ARMS):
        lx = 32 + idx * 180
        add(root, "line", x1=lx, x2=lx + 20, y1=76, y2=76, stroke=ARM_COLORS[arm], stroke_width=2.5)
        label = "scratch (pretrain=0)" if arm == "scratch" else "pretrain (treatment)"
        add(root, "text", label, x=lx + 26, y=80, font_size=12, fill="#172536")

    for index, bundle in enumerate(curve_bundles):
        top = top_start + index * (panel_h + row_gap)
        steps = [row["step"] for arm in ARMS for row in bundle[arm]]
        losses = [row["dev_loss"] for arm in ARMS for row in bundle[arm]]
        add(root, "text", f"Seed {bundle['seed']}", x=96, y=top - 12, font_size=14,
            font_weight="bold", fill="#172536")
        x_pos, y_pos = axes(
            root, (96, top, panel_w, panel_h), limits(steps), limits(losses), "Tuning step", "Dev loss",
        )
        for arm in ARMS:
            pts = [(x_pos(row["step"]), y_pos(row["dev_loss"])) for row in bundle[arm]]
            add(
                root, "polyline", points=" ".join(f"{x},{y}" for x, y in pts),
                fill="none", stroke=ARM_COLORS[arm], stroke_width=2,
            )
            for (x, y), row in zip(pts, bundle[arm]):
                dot = add(root, "circle", cx=x, cy=y, r=2.5, fill=ARM_COLORS[arm])
                add(dot, "title", f"s{bundle['seed']} {arm} step {row['step']}: {row['dev_loss']:.4f}")

    write_svg(root, path)


def fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def fmt_num(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_signed(value: float | int | None, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return f"{value:+d}{suffix}"
    return f"{value:+.{digits}f}{suffix}"


def render_report_md(summary: dict[str, Any]) -> str:
    seeds = summary["observed_seeds"]
    lines = [
        "# Paired Pretraining Ablation Audit (synthetic dev)",
        "",
        "> **Scope & Limitations:** Repeated random seeds "
        f"({', '.join(str(s) for s in seeds)}) on the same synthetic corpus and held-out dev sets "
        "are optimization repeats, **not independent samples**. This report records descriptive "
        "paired differences only, with no statistical significance tests, confidence intervals, "
        "causal claims, or formal generalization claims.",
        "",
        "## Audit Status",
        "",
        f"- Paired seeds observed: `{seeds}` ({summary['pair_count']} pair(s))",
        f"- Planned seeds: `{summary['planned_seeds']}` "
        f"(matches planned set: `{summary['matches_planned_seeds']}`)",
    ]
    if summary["missing_planned_seeds"]:
        lines.append(f"- Missing planned seeds: `{summary['missing_planned_seeds']}`")
    if summary["extra_seeds"]:
        lines.append(f"- Extra seeds outside planned set: `{summary['extra_seeds']}`")
    lines.extend([
        f"- Identical held-out sets across all pairs: `{summary['all_pairs_share_heldout']}`",
        f"- Mean difference included: `{summary['mean_difference_included']}`",
        "- Strict JSON/schema scoring: `evaluation/metrics.py` (`classify`)",
        "",
        "## Visual Comparisons",
        "",
        "- Outcomes by seed: [outcomes.svg](outcomes.svg)",
        "- Final dev loss by seed: [dev-loss.svg](dev-loss.svg)",
        "- Tuning-phase dev loss curves: [learning-curves.svg](learning-curves.svg)",
        "- Machine-readable summary: [summary.json](summary.json)",
        "",
        "## Per-Arm Per-Seed Results",
        "",
        "| Seed | Arm | Pretrain steps | Tune steps | Supported calls | Correct abstentions | Invalid JSON | Invalid schema | Final tune dev loss | Final pretrain dev loss |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair in summary["pairs"]:
        for arm in ARMS:
            row = pair["arms"][arm]
            sup = f"{row['supported']['correct_calls']}/{row['supported']['n']} ({fmt_pct(row['supported']['accuracy_pct'])})"
            uns = f"{row['unsupported']['correct_abstentions']}/{row['unsupported']['n']} ({fmt_pct(row['unsupported']['accuracy_pct'])})"
            lines.append(
                f"| {pair['seed']} | [{arm}]({row['run_dir']}/config.json) | "
                f"{row['pretrain_steps']} | {row['tune_steps']} | {sup} | {uns} | "
                f"{row['invalid_json']} | {row['invalid_schema']} | "
                f"{fmt_num(row['dev_loss']['final_tune_dev_loss'])} | "
                f"{fmt_num(row['dev_loss']['final_pretrain_dev_loss'])} |"
            )

    lines.extend([
        "",
        "## Error & Abstention Breakdown (per arm, per seed)",
        "",
        "`invalid_json` = `empty_output` + `malformed_json`.",
        "",
        "| Seed | Arm | Empty output | Malformed JSON | Invalid JSON | Invalid schema | Wrong call on unsupported | Wrong tool | Wrong arguments | Unexpected abstention |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair in summary["pairs"]:
        for arm in ARMS:
            row = pair["arms"][arm]
            lines.append(
                f"| {pair['seed']} | {arm} | {row['empty_output']} | {row['malformed_json']} | "
                f"{row['invalid_json']} | {row['invalid_schema']} | "
                f"{row['wrong_call_on_unsupported']} | {row['wrong_tool']} | "
                f"{row['wrong_arguments']} | {row['unexpected_abstention']} |"
            )

    lines.extend([
        "",
        "## Paired Differences by Seed (`pretrain - scratch`)",
        "",
        "| Seed | Δ Supported calls | Δ Supported (pp) | Δ Abstentions | Δ Abstentions (pp) | Δ Empty | Δ Malformed JSON | Δ Invalid JSON | Δ Invalid schema | Δ Wrong call (unsup.) | Δ Wrong tool | Δ Wrong args | Δ Unexp. abst. | Δ Tune dev loss | Δ Pretrain dev loss | Supported (+/−/both/none) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for pair in summary["pairs"]:
        d = pair["delta_pretrain_minus_scratch"]
        t = pair["case_transitions"]["supported"]
        lines.append(
            f"| {pair['seed']} | {fmt_signed(d['supported_correct_calls'])} | "
            f"{fmt_signed(d['supported_accuracy_pp'], 1)} | "
            f"{fmt_signed(d['unsupported_correct_abstentions'])} | "
            f"{fmt_signed(d['unsupported_accuracy_pp'], 1)} | "
            f"{fmt_signed(d['empty_output'])} | {fmt_signed(d['malformed_json'])} | "
            f"{fmt_signed(d['invalid_json'])} | {fmt_signed(d['invalid_schema'])} | "
            f"{fmt_signed(d['wrong_call_on_unsupported'])} | {fmt_signed(d['wrong_tool'])} | "
            f"{fmt_signed(d['wrong_arguments'])} | {fmt_signed(d['unexpected_abstention'])} | "
            f"{fmt_signed(d['final_tune_dev_loss'])} | "
            f"{fmt_signed(d['final_pretrain_dev_loss'])} | "
            f"+{t['gained']}/-{t['lost']}/{t['both_correct']}/{t['both_wrong']} |"
        )

    mean_note = (
        "Mean difference is included because all three planned pairs (`[7, 13, 29]`) are present."
        if summary["mean_difference_included"]
        else f"Mean difference is **withheld**: {summary['mean_difference_reason']}."
    )
    lines.extend([
        "",
        "## Descriptive Summary Across Repeated Seeds",
        "",
        f"Reported as min / median / max across repeated seeds (not population inference). {mean_note}",
        "",
        "| Metric (`pretrain - scratch`) | n seeds | Min | Mean | Median | Max | + / 0 / − seeds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    delta_labels = (
        ("supported_correct_calls", "Δ Supported correct calls"),
        ("supported_accuracy_pp", "Δ Supported accuracy (pp)"),
        ("unsupported_correct_abstentions", "Δ Correct abstentions"),
        ("unsupported_accuracy_pp", "Δ Abstention accuracy (pp)"),
        ("empty_output", "Δ Empty output"),
        ("malformed_json", "Δ Malformed JSON"),
        ("invalid_json", "Δ Invalid JSON"),
        ("invalid_schema", "Δ Invalid schema"),
        ("wrong_call_on_unsupported", "Δ Wrong call on unsupported"),
        ("wrong_tool", "Δ Wrong tool"),
        ("wrong_arguments", "Δ Wrong arguments"),
        ("unexpected_abstention", "Δ Unexpected abstention"),
        ("final_tune_dev_loss", "Δ Final tune dev loss"),
        ("final_pretrain_dev_loss", "Δ Final pretrain dev loss"),
    )
    int_keys = {
        "supported_correct_calls",
        "unsupported_correct_abstentions",
        "empty_output",
        "malformed_json",
        "invalid_json",
        "invalid_schema",
        "wrong_call_on_unsupported",
        "wrong_tool",
        "wrong_arguments",
        "unexpected_abstention",
    }
    delta_agg = summary["descriptive_across_seeds"]["delta_pretrain_minus_scratch"]
    for key, label in delta_labels:
        s = delta_agg[key]
        if s is None:
            lines.append(f"| {label} | 0 | n/a | n/a | n/a | n/a | n/a |")
        else:
            digits = 0 if key in int_keys else (1 if key.endswith("_pp") else 4)
            mean_digits = 2 if key in int_keys else digits
            mean_text = "withheld" if s["mean"] is None else f"{s['mean']:+.{mean_digits}f}"
            lines.append(
                f"| {label} | {s['n']} | {s['min']:+.{digits}f} | {mean_text} | "
                f"{s['median']:+.{digits}f} | {s['max']:+.{digits}f} | "
                f"{s['positive_seeds']} / {s['zero_seeds']} / {s['negative_seeds']} |"
            )

    lines.extend([
        "",
        "## Run Inputs (relative paths)",
        "",
    ])
    for pair in summary["pairs"]:
        for arm in ARMS:
            row = pair["arms"][arm]
            links = ", ".join(f"[{name}]({rel})" for name, rel in row["files"].items())
            lines.append(f"- `{row['run_dir']}`: {links}")
    lines.append("")
    return "\n".join(lines)


def write_reports(root: Path) -> dict[str, Any]:
    summary, curve_bundles = analyze_root(root)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (root / "report.md").write_text(render_report_md(summary), encoding="utf-8", newline="\n")
    render_outcomes_svg(root / "outcomes.svg", summary)
    render_dev_loss_svg(root / "dev-loss.svg", summary)
    render_learning_curves_svg(root / "learning-curves.svg", curve_bundles)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing paired scratch-s<seed> and pretrain-s<seed> subfolders.",
    )
    args = parser.parse_args(argv)
    try:
        write_reports(args.root)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"compare_pretraining: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
