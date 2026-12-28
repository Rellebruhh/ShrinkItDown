"""Unit tests for tools/compare_pretraining.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "compare_pretraining.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import compare_pretraining as cp  # noqa: E402
from tools.report_privacy import scan_public_tree  # noqa: E402


TUNE_DEV_CASES = [
    {"request": "Read temperature in room 1.", "expected": {"tool": "temperature", "room": 1}},
    {"request": "Turn on room 2 light.", "expected": {"tool": "light", "room": 2, "on": True}},
    {"request": "Tell humidity in room 3.", "expected": {"tool": "humidity", "room": 3}},
    {"request": "Play music in room 1.", "expected": {"tool": "none"}},
    {"request": "Order coffee.", "expected": {"tool": "none"}},
]
PRETRAIN_DEV_LINES = [
    "Cold air drifts past the gauge.",
    "A warm lamp lights the quiet hall.",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_run(
    root: Path,
    arm: str,
    seed: int,
    *,
    format_version: int = 2,
    pretrain_steps: int | None = None,
    tune_steps: int = 20,
    width: int = 16,
    layers: int = 2,
    parameters: int = 1024,
    optimizer: str = "adam",
    tune_learning_rate: float = 0.0015,
    raw_by_request: dict[str, str] | None = None,
    tune_dev_cases: list[dict] | None = None,
    pretrain_dev_lines: list[str] | None = None,
    tune_loss_final: float = 2.0,
    pretrain_loss_final: float = 3.0,
    initial_loss_pretrain: float = 4.5,
    initial_loss_tune: float = 5.0,
    extra_config: dict | None = None,
    omit_config_keys: tuple[str, ...] = (),
) -> Path:
    run_dir = root / f"{arm}-s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if pretrain_steps is None:
        pretrain_steps = 0 if arm == "scratch" else 10
    cases = TUNE_DEV_CASES if tune_dev_cases is None else tune_dev_cases
    plines = PRETRAIN_DEV_LINES if pretrain_dev_lines is None else pretrain_dev_lines

    tune_dev_text = "".join(json.dumps(c) + "\n" for c in cases)
    pretrain_dev_text = "".join(line + "\n" for line in plines)
    (run_dir / "tune-dev.jsonl").write_text(tune_dev_text, encoding="utf-8", newline="\n")
    (run_dir / "pretrain-dev.txt").write_text(pretrain_dev_text, encoding="utf-8", newline="\n")

    config: dict = {
        "format": format_version,
        "corpus": "builtin-synthetic-v2" if format_version == 2 else "builtin-synthetic-v1",
        "seed": seed,
        "width": width,
        "layers": layers,
        "heads": 2,
        "context": 64,
        "vocabulary": 97,
        "parameters": parameters,
        "optimizer": optimizer,
        "gradient_clip_norm": 1,
        "pretrain_steps": pretrain_steps,
        "tune_steps": tune_steps,
        "pretrain_learning_rate": 0.002,
        "tune_learning_rate": tune_learning_rate,
        "log_interval": 10,
    }
    if format_version == 2:
        config.update(
            {
                "corpus_sha256": "0" * 64,
                "splits": {
                    "pretrain": {"count": 10, "sha256": "1" * 64},
                    "pretrain_dev": {
                        "count": len(plines),
                        "sha256": _sha256_bytes(pretrain_dev_text.encode("utf-8")),
                    },
                    "tune": {"count": 10, "sha256": "2" * 64},
                    "tune_dev": {
                        "count": len(cases),
                        "sha256": _sha256_bytes(tune_dev_text.encode("utf-8")),
                    },
                },
                "tune_reset_optimizer": True,
                "tune_sampler_seed": seed ^ 0x5A5A5A5A,
            }
        )
    if extra_config:
        config.update(extra_config)
    for key in omit_config_keys:
        config.pop(key, None)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    learning_rows = ["phase,step,train_loss,dev_loss"]
    learning_rows.append(f"pretrain,0,{initial_loss_pretrain:.6f},{initial_loss_pretrain:.6f}")
    if pretrain_steps > 0:
        learning_rows.append(f"pretrain,{pretrain_steps},{pretrain_loss_final:.6f},{pretrain_loss_final:.6f}")
    learning_rows.append(f"tune,0,{initial_loss_tune:.6f},{initial_loss_tune:.6f}")
    mid_step = max(1, tune_steps // 2)
    if mid_step < tune_steps:
        mid_loss = (initial_loss_tune + tune_loss_final) / 2.0
        learning_rows.append(f"tune,{mid_step},{mid_loss:.6f},{mid_loss:.6f}")
    learning_rows.append(f"tune,{tune_steps},{tune_loss_final - 0.5:.6f},{tune_loss_final:.6f}")
    (run_dir / "learning.csv").write_text("\n".join(learning_rows) + "\n", encoding="utf-8")

    pre_p_loss = initial_loss_pretrain if pretrain_steps == 0 else pretrain_loss_final
    pre_t_loss = initial_loss_tune if pretrain_steps == 0 else initial_loss_tune + 0.5
    val_rows = [
        "phase,pretrain_dev_loss,tune_dev_loss",
        f"initial,{initial_loss_pretrain:.6f},{initial_loss_tune:.6f}",
        f"pretrain,{pre_p_loss:.6f},{pre_t_loss:.6f}",
        f"tune,{pretrain_loss_final + 0.4:.6f},{tune_loss_final:.6f}",
    ]
    (run_dir / "validation.csv").write_text("\n".join(val_rows) + "\n", encoding="utf-8")

    default_raws = {c["request"]: json.dumps(c["expected"]) for c in cases}
    if raw_by_request:
        default_raws.update(raw_by_request)
    pred_lines = []
    for phase in ("initial", "pretrain", "tune"):
        for c in cases:
            raw = default_raws[c["request"]] if phase == "tune" else "garbage"
            pred_lines.append(
                json.dumps(
                    {
                        "phase": phase,
                        "request": c["request"],
                        "expected": c["expected"],
                        "raw": raw,
                    }
                )
            )
    (run_dir / "predictions.jsonl").write_text("\n".join(pred_lines) + "\n", encoding="utf-8")
    return run_dir


class ComparePretrainingTests(unittest.TestCase):
    def _build_full_fixture(self, root: Path) -> None:
        # Seed 7: pretrain gains 1 supported call, 1 abstention, drops malformed JSON & schema.
        _write_run(
            root,
            "scratch",
            7,
            tune_loss_final=3.2,
            pretrain_loss_final=4.0,
            raw_by_request={
                "Read temperature in room 1.": '{"tool":"temperature","room":1}',
                "Turn on room 2 light.": '{"tool":"light","room":2,"on":true,"extra":1}',  # invalid_schema
                "Tell humidity in room 3.": '{"tool":"humidity","room":1,"room":3}',  # duplicate key -> malformed_json
                "Play music in room 1.": '{"tool":"temperature","room":1}',  # wrong_call_on_unsupported
                "Order coffee.": "",  # empty_output
            },
        )
        _write_run(
            root,
            "pretrain",
            7,
            tune_loss_final=2.1,
            pretrain_loss_final=3.1,
            raw_by_request={
                "Read temperature in room 1.": '{"tool":"temperature","room":1}',
                "Turn on room 2 light.": '{"tool":"light","room":2,"on":true}',  # correct_call
                "Tell humidity in room 3.": '{"tool":"humidity","room":2}',  # wrong_arguments
                "Play music in room 1.": '{"tool":"none"}',  # correct_abstention
                "Order coffee.": '{"tool":"none"}',
            },
        )
        # Seed 13: pretrain loses 1 supported call, gains 1, ties abstentions.
        _write_run(
            root,
            "scratch",
            13,
            tune_loss_final=2.5,
            pretrain_loss_final=3.8,
            raw_by_request={
                "Read temperature in room 1.": '{"tool":"temperature","room":1}',
                "Turn on room 2 light.": '{"tool":"light","room":2,"on":true}',
                "Tell humidity in room 3.": '{"tool":"none"}',  # unexpected_abstention
                "Play music in room 1.": '{"tool":"none"}',
                "Order coffee.": "not json",  # malformed_json
            },
        )
        _write_run(
            root,
            "pretrain",
            13,
            tune_loss_final=2.7,
            pretrain_loss_final=3.0,
            raw_by_request={
                "Read temperature in room 1.": '{"tool":"humidity","room":1}',  # wrong_tool
                "Turn on room 2 light.": '{"tool":"light","room":2,"on":true}',
                "Tell humidity in room 3.": '{"tool":"humidity","room":3}',  # gained
                "Play music in room 1.": '{"tool":"none"}',
                "Order coffee.": '{"tool":"light","room":1,"on":1}',  # invalid_schema (bool required)
            },
        )
        # Seed 29: both get everything right; pretrain lower dev loss.
        _write_run(root, "scratch", 29, tune_loss_final=2.0, pretrain_loss_final=3.5)
        _write_run(root, "pretrain", 29, tune_loss_final=1.5, pretrain_loss_final=2.8)

    def test_cli_generates_deterministic_privacy_clean_reports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_full_fixture(root)

            proc1 = subprocess.run(
                [sys.executable, str(SCRIPT), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, proc1.stderr)
            first_bytes = {name: (root / name).read_bytes() for name in cp.OUTPUT_FILES}

            proc2 = subprocess.run(
                [sys.executable, str(SCRIPT), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            second_bytes = {name: (root / name).read_bytes() for name in cp.OUTPUT_FILES}
            self.assertEqual(first_bytes, second_bytes)

            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["observed_seeds"], [7, 13, 29])
            self.assertTrue(summary["matches_planned_seeds"])
            self.assertTrue(summary["mean_difference_included"])
            self.assertIsNone(summary["mean_difference_reason"])
            self.assertTrue(summary["all_pairs_share_heldout"])
            self.assertFalse(summary["methodology"]["independent_samples"])

            # Verify seed 7 strict classification, empty vs malformed split, error fields, and deltas.
            p7 = summary["pairs"][0]
            self.assertEqual(p7["seed"], 7)
            s7 = p7["arms"]["scratch"]
            t7 = p7["arms"]["pretrain"]
            self.assertEqual(s7["supported"]["correct_calls"], 1)
            self.assertEqual(s7["unsupported"]["correct_abstentions"], 0)
            self.assertEqual(s7["empty_output"], 1)
            self.assertEqual(s7["malformed_json"], 1)
            self.assertEqual(s7["invalid_json"], 2)  # empty_output + malformed_json
            self.assertEqual(s7["invalid_schema"], 1)  # extra key rejected
            self.assertEqual(s7["wrong_call_on_unsupported"], 1)
            self.assertEqual(t7["supported"]["correct_calls"], 2)
            self.assertEqual(t7["unsupported"]["correct_abstentions"], 2)
            self.assertEqual(t7["empty_output"], 0)
            self.assertEqual(t7["malformed_json"], 0)
            self.assertEqual(t7["invalid_json"], 0)
            self.assertEqual(t7["invalid_schema"], 0)
            self.assertEqual(t7["wrong_arguments"], 1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["supported_correct_calls"], 1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["unsupported_correct_abstentions"], 2)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["empty_output"], -1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["malformed_json"], -1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["invalid_json"], -2)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["invalid_schema"], -1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["wrong_call_on_unsupported"], -1)
            self.assertEqual(p7["delta_pretrain_minus_scratch"]["wrong_arguments"], 1)
            self.assertAlmostEqual(p7["delta_pretrain_minus_scratch"]["final_tune_dev_loss"], -1.1, places=6)
            self.assertEqual(
                p7["case_transitions"]["supported"],
                {"both_correct": 1, "gained": 1, "lost": 0, "both_wrong": 1},
            )

            # Verify seed 13 unexpected_abstention, wrong_tool, malformed_json, invalid_schema.
            p13 = summary["pairs"][1]
            self.assertEqual(p13["arms"]["scratch"]["empty_output"], 0)
            self.assertEqual(p13["arms"]["scratch"]["malformed_json"], 1)
            self.assertEqual(p13["arms"]["scratch"]["invalid_json"], 1)
            self.assertEqual(p13["arms"]["scratch"]["unexpected_abstention"], 1)
            self.assertEqual(p13["arms"]["pretrain"]["wrong_tool"], 1)
            self.assertEqual(p13["arms"]["pretrain"]["invalid_schema"], 1)
            self.assertEqual(
                p13["case_transitions"]["supported"],
                {"both_correct": 1, "gained": 1, "lost": 1, "both_wrong": 0},
            )

            # Complete planned set MUST include numeric mean difference in JSON and Markdown.
            delta_agg = summary["descriptive_across_seeds"]["delta_pretrain_minus_scratch"]
            self.assertAlmostEqual(delta_agg["supported_correct_calls"]["mean"], 1 / 3, places=6)
            self.assertAlmostEqual(delta_agg["supported_accuracy_pp"]["mean"], 100 / 9, places=6)

            report = (root / "report.md").read_text(encoding="utf-8")
            self.assertIn("not independent samples", report.lower())
            self.assertIn("no statistical significance", report.lower())
            self.assertIn("Mean difference is included", report)
            for heading in (
                "Empty output",
                "Malformed JSON",
                "Invalid JSON",
                "Invalid schema",
                "Wrong call on unsupported",
                "Wrong tool",
                "Wrong arguments",
                "Unexpected abstention",
            ):
                self.assertIn(heading, report)
            self.assertIn("+11.1", report)
            self.assertNotIn("withheld", report.lower())

            for name in cp.OUTPUT_FILES:
                text = (root / name).read_text(encoding="utf-8")
                self.assertNotIn(str(root), text)
            scan_public_tree(root)

            for svg_name in ("outcomes.svg", "dev-loss.svg", "learning-curves.svg"):
                svg_root = ET.fromstring((root / svg_name).read_text(encoding="utf-8"))
                self.assertTrue(svg_root.tag.endswith("svg"))
                combined = " ".join(svg_root.itertext())
                self.assertIn("7", combined)
                self.assertIn("13", combined)
                self.assertIn("29", combined)

    def test_incomplete_and_extra_seed_sets_withhold_mean_difference(self):
        for label, seeds in (("one_pair", (7,)), ("two_pairs", (7, 13)), ("extra_seed", (7, 13, 29, 31))):
            with self.subTest(case=label), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for seed in seeds:
                    _write_run(root, "scratch", seed, format_version=1 if label == "one_pair" else 2)
                    _write_run(root, "pretrain", seed, format_version=1 if label == "one_pair" else 2)
                summary = cp.write_reports(root)
                self.assertEqual(summary["observed_seeds"], list(seeds))
                self.assertFalse(summary["matches_planned_seeds"])
                self.assertFalse(summary["mean_difference_included"])
                self.assertIsNotNone(summary["mean_difference_reason"])
                for stats in summary["descriptive_across_seeds"]["delta_pretrain_minus_scratch"].values():
                    self.assertIsNone(stats["mean"])
                report = (root / "report.md").read_text(encoding="utf-8")
                self.assertIn("withheld", report.lower())
                self.assertIn("| Δ Supported correct calls |", report)
                self.assertIn("| withheld |", report)

    def test_validation_rejects_bad_inputs(self):
        cases = (
            ("missing_file", lambda r: (r / "pretrain-s7" / "pretrain-dev.txt").unlink()),
            ("unpaired_arm", lambda r: _write_run(r, "scratch", 13)),
            ("malformed_dir", lambda r: (r / "scratch-s07").mkdir()),
            ("folder_seed_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", seed=13)),
            ("arch_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", width=32)),
            ("tune_steps_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", tune_steps=30)),
            ("zero_tune_steps", lambda r: _mutate_json(r / "scratch-s7" / "config.json", tune_steps=0)),
            ("scratch_nonzero_pretrain", lambda r: _mutate_json(r / "scratch-s7" / "config.json", pretrain_steps=5)),
            ("treatment_zero_pretrain", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", pretrain_steps=0)),
            ("pair_pretrain_lr_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", pretrain_learning_rate=0.005)),
            (
                "tune_dev_mismatch",
                lambda r: (r / "pretrain-s7" / "tune-dev.jsonl").write_text(
                    json.dumps({"request": "Different.", "expected": {"tool": "none"}}) + "\n",
                    encoding="utf-8",
                ),
            ),
            (
                "pretrain_dev_mismatch",
                lambda r: (r / "pretrain-s7" / "pretrain-dev.txt").write_text("Other text.\n", encoding="utf-8"),
            ),
            (
                "config_split_hash_mismatch",
                lambda r: _mutate_split_sha(r / "pretrain-s7" / "config.json", "tune_dev", "f" * 64),
            ),
            # Format 2 mandatory field checks
            ("v2_missing_corpus_sha", lambda r: _pop_json_key(r / "scratch-s7" / "config.json", "corpus_sha256")),
            ("v2_empty_corpus_sha", lambda r: _mutate_json(r / "scratch-s7" / "config.json", corpus_sha256="")),
            ("v2_bad_corpus_sha", lambda r: _mutate_json(r / "scratch-s7" / "config.json", corpus_sha256="XYZ")),
            ("v2_missing_splits", lambda r: _pop_json_key(r / "scratch-s7" / "config.json", "splits")),
            ("v2_empty_splits", lambda r: _mutate_json(r / "scratch-s7" / "config.json", splits={})),
            ("v2_incomplete_splits", lambda r: _pop_split_key(r / "scratch-s7" / "config.json", "pretrain")),
            ("v2_missing_reset_flag", lambda r: _pop_json_key(r / "scratch-s7" / "config.json", "tune_reset_optimizer")),
            ("v2_false_reset_flag", lambda r: _mutate_json(r / "scratch-s7" / "config.json", tune_reset_optimizer=False)),
            ("v2_int_reset_flag", lambda r: _mutate_json(r / "scratch-s7" / "config.json", tune_reset_optimizer=1)),
            ("v2_missing_sampler_seed", lambda r: _pop_json_key(r / "scratch-s7" / "config.json", "tune_sampler_seed")),
            ("v2_bool_sampler_seed", lambda r: _mutate_json(r / "scratch-s7" / "config.json", tune_sampler_seed=True)),
            ("v2_neg_sampler_seed", lambda r: _mutate_json(r / "scratch-s7" / "config.json", tune_sampler_seed=-1)),
            ("v2_pair_sampler_seed_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", tune_sampler_seed=123)),
            ("v2_pair_corpus_sha_mismatch", lambda r: _mutate_json(r / "pretrain-s7" / "config.json", corpus_sha256="a" * 64)),
            # Initial validation loss match within pair
            (
                "pair_initial_pretrain_loss_mismatch",
                lambda r: (
                    _replace_in_file(r / "pretrain-s7" / "validation.csv", "initial,4.500000,5.000000", "initial,4.600000,5.000000")
                ),
            ),
            (
                "pair_initial_tune_loss_mismatch",
                lambda r: (
                    _replace_in_file(r / "pretrain-s7" / "validation.csv", "initial,4.500000,5.000000", "initial,4.500000,5.100000")
                ),
            ),
            # Prediction & CSV integrity
            ("missing_final_tune_prediction", lambda r: _drop_last_line(r / "pretrain-s7" / "predictions.jsonl")),
            ("duplicate_final_tune_prediction", lambda r: _duplicate_last_line(r / "pretrain-s7" / "predictions.jsonl")),
            (
                "unexpected_final_tune_prediction",
                lambda r: _append_line(
                    r / "pretrain-s7" / "predictions.jsonl",
                    json.dumps(
                        {"phase": "tune", "request": "Unknown.", "expected": {"tool": "none"}, "raw": '{"tool":"none"}'}
                    ),
                ),
            ),
            (
                "mismatched_expected_in_prediction",
                lambda r: _replace_in_file(
                    r / "pretrain-s7" / "predictions.jsonl",
                    '"request": "Order coffee.", "expected": {"tool": "none"}',
                    '"request": "Order coffee.", "expected": {"tool": "temperature", "room": 1}',
                ),
            ),
            ("duplicate_tune_dev_request", lambda r: _duplicate_last_line(r / "scratch-s7" / "tune-dev.jsonl")),
            (
                "learning_validation_disagreement",
                lambda r: _replace_in_file(
                    r / "pretrain-s7" / "validation.csv", "tune,3.400000,2.000000", "tune,3.400000,9.000000"
                ),
            ),
            (
                "scratch_initial_pretrain_mismatch",
                lambda r: _replace_in_file(
                    r / "scratch-s7" / "validation.csv", "pretrain,4.500000,5.000000", "pretrain,4.000000,5.000000"
                ),
            ),
            ("nan_in_config", lambda r: _replace_in_file(r / "scratch-s7" / "config.json", "0.0015", "NaN")),
            (
                "duplicate_json_key_in_config",
                lambda r: _replace_in_file(
                    r / "scratch-s7" / "config.json", '"width": 16,', '"width": 16,\n  "width": 16,'
                ),
            ),
        )
        for label, mutate in cases:
            with self.subTest(case=label), TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_run(root, "scratch", 7)
                _write_run(root, "pretrain", 7)
                mutate(root)
                with self.assertRaises(ValueError, msg=f"expected rejection for {label}"):
                    cp.write_reports(root)

    def test_refuses_pooling_incompatible_configs_across_seeds(self):
        cases = (
            ("different_width", {"width": 32}),
            ("different_layers", {"layers": 4}),
            ("different_parameters", {"parameters": 2048}),
            ("different_tune_steps", {"tune_steps": 30}),
            ("different_pretrain_steps", {"pretrain_steps": 20}),
            ("different_corpus", {"extra_config": {"corpus": "other-synthetic-v2"}}),
            ("different_corpus_sha", {"extra_config": {"corpus_sha256": "a" * 64}}),
            ("different_optimizer", {"optimizer": "sgd"}),
            ("different_tune_lr", {"tune_learning_rate": 0.003}),
            ("different_format", {"format_version": 1}),
        )
        for label, overrides in cases:
            with self.subTest(case=label), TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_run(root, "scratch", 7)
                _write_run(root, "pretrain", 7)
                sc_overrides = dict(overrides)
                pr_overrides = dict(overrides)
                if "pretrain_steps" in sc_overrides:
                    sc_overrides["pretrain_steps"] = 0
                _write_run(root, "scratch", 13, **sc_overrides)
                _write_run(root, "pretrain", 13, **pr_overrides)
                with self.assertRaisesRegex(ValueError, "cannot pool across seeds", msg=label):
                    cp.write_reports(root)


def _mutate_json(path: Path, **updates) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj.update(updates)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _pop_json_key(path: Path, key: str) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj.pop(key, None)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _pop_split_key(path: Path, split_key: str) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["splits"].pop(split_key, None)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _mutate_split_sha(path: Path, split_key: str, digest: str) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["splits"][split_key]["sha256"] = digest
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _drop_last_line(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")


def _duplicate_last_line(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines + [lines[-1]]) + "\n", encoding="utf-8")


def _append_line(path: Path, line: str) -> None:
    text = path.read_text(encoding="utf-8")
    path.write_text(text + line + "\n", encoding="utf-8")


def _replace_in_file(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise AssertionError(f"{old!r} not found in {path.name}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
