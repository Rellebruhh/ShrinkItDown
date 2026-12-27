import json
import os
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from metrics import (
    Case,
    accuracy_gate,
    classify,
    compare,
    load_cases,
    load_trials,
    paired_loss_interval,
    summarize,
)
from report import add_frontiers


HERE = Path(__file__).resolve().parent


def trial(identifier, response, status="ok", latency=10, tokens=3):
    return {
        "id": identifier, "response": response, "latency_ms": latency,
        "tokens": tokens, "status": status,
    }


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class ScoringTest(unittest.TestCase):
    def test_strict_json_and_schema(self):
        expected = {"tool": "light", "room": 1, "on": True}
        examples = [
            ('\n { "on": true, "room": 1, "tool": "light" } \t', "correct_call"),
            ('{"tool":"light","room":true,"on":true}', "invalid_schema"),
            ('{"tool":"light","room":1.0,"on":true}', "invalid_schema"),
            ('{"tool":"light","room":1,"on":1}', "invalid_schema"),
            ('{"tool":"light","room":4,"on":true}', "invalid_schema"),
            ('{"tool":"light","room":1,"on":true,"time":3}', "invalid_schema"),
            ('{"tool":"light","room":1,"on":true,"on":true}', "invalid_json"),
            ('{"tool":"light","room":NaN,"on":true}', "invalid_json"),
            ('{"tool":"light","room":1,"on":true}{}', "invalid_json"),
            ('```json\n{"tool":"light","room":1,"on":true}\n```', "invalid_json"),
            ('{"tool":"light","room":2,"on":true}', "wrong_arguments"),
            ('{"tool":"temperature","room":1}', "wrong_tool"),
            ('{"tool":"none"}', "unexpected_abstention"),
        ]
        for response, outcome in examples:
            with self.subTest(response=response):
                self.assertEqual(classify(trial("a", response), expected), outcome)

    def test_unsupported_and_non_ok(self):
        expected = {"tool": "none"}
        self.assertEqual(classify(trial("a", '{"tool":"none"}'), expected), "correct_abstention")
        self.assertEqual(
            classify(trial("a", '{"tool":"humidity","room":1}'), expected),
            "wrong_call_on_unsupported",
        )
        for status in ("timeout", "error", "truncated"):
            self.assertEqual(classify(trial("a", '{"tool":"none"}', status), expected), status)

    def test_rejects_missing_unbalanced_and_invalid_rows(self):
        cases = load_cases(HERE / "data/dev.jsonl")
        balanced = [
            trial(identifier, json.dumps(case.expected)) for identifier, case in cases.items()
        ]
        with TemporaryDirectory(dir="/tmp") as directory:
            path = Path(directory) / "raw.jsonl"
            for rows, message in (
                (balanced[:-1], "missing cases"),
                (balanced + balanced[:1], "balanced"),
                (balanced + [trial("zzz", "{}")], "unknown case"),
                (balanced + [trial("d01", "{}", status="unknown")], "status"),
                (balanced + [dict(balanced[0], tokens=True)], "tokens"),
                (balanced + [dict(balanced[0], ttft_ms=11)], "ttft_ms"),
                (balanced + [dict(balanced[0], token_nll=1)], "nll_tokens"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    load_trials(jsonl(path, rows), cases)


class StatisticsTest(unittest.TestCase):
    def test_exact_zero_discordance_and_large_sample(self):
        method, lower, upper = paired_loss_interval(0, 0, [1] * 16)
        self.assertEqual(method, "bonferroni_clopper_pearson")
        self.assertAlmostEqual(upper, 100 * (1 - 0.0125 ** (1 / 16)))
        self.assertAlmostEqual(lower, -upper)
        self.assertLess(paired_loss_interval(0, 0, [1] * 100)[2], 5)
        self.assertGreater(paired_loss_interval(30, 0, [1] * 100)[1], 5)

    def test_group_interval_uses_group_sizes(self):
        self.assertEqual(paired_loss_interval(0, 0, [100]), ("grouped_hoeffding", -100, 100))
        self.assertLess(paired_loss_interval(0, 0, [2] * 50)[2], 100)
        with self.assertRaises(ValueError):
            paired_loss_interval(0, 0, [])

    def test_accuracy_gate_requires_both_observed_score_and_retention_evidence(self):
        ref = {
            "successes": 95, "cases": 100,
            "supported": {"n": 100, "correct_calls": 95},
        }
        target = Fraction(80)
        passes = {
            "successes": 90, "cases": 100,
            "supported": {"n": 100, "correct_calls": 90},
        }
        below = {
            "successes": 99, "cases": 200,
            "supported": {"n": 100, "correct_calls": 89},
        }
        supported = {"retention_evidence": "supported"}
        uncertain = {"retention_evidence": "inconclusive"}
        self.assertEqual(accuracy_gate(ref, passes, target, supported, True), "qualified")
        self.assertEqual(accuracy_gate(ref, passes, target, uncertain, True), "inconclusive")
        self.assertEqual(
            accuracy_gate(ref, below, target, supported, True), "below_observed_requirement"
        )
        self.assertEqual(
            accuracy_gate(ref, passes, target, supported, False), "reference_on_other_device"
        )
        self.assertEqual(
            accuracy_gate(ref, passes, target, None, False), "reference_on_other_device"
        )
        # Failing baseline (150/200 = 75% < 80%) must not let a passing candidate (160/200 = 80%) qualify.
        failing_ref = {
            "successes": 150, "cases": 200,
            "supported": {"n": 200, "correct_calls": 150},
        }
        passing_cand = {
            "successes": 160, "cases": 200,
            "supported": {"n": 200, "correct_calls": 160},
        }
        self.assertEqual(accuracy_gate(failing_ref, failing_ref, target, None, True), "below_milestone")
        self.assertEqual(
            accuracy_gate(failing_ref, passing_cand, target, supported, True),
            "reference_below_milestone",
        )
        self.assertEqual(
            accuracy_gate(failing_ref, passing_cand, target, supported, False),
            "reference_on_other_device",
        )

    def test_accuracy_gate_ignores_abstentions_and_handles_no_supported_cases(self):
        ref = {
            "successes": 90, "cases": 100,
            "supported": {"n": 80, "correct_calls": 70},
        }
        self.assertEqual(accuracy_gate(ref, ref, Fraction(90), None, True), "below_milestone")
        # High overall accuracy from abstentions cannot let a failing supported score pass.
        ref_full = {
            "successes": 220, "cases": 220,
            "supported": {"n": 20, "correct_calls": 20},
        }
        cand_hidden = {
            "successes": 218, "cases": 220,
            "supported": {"n": 20, "correct_calls": 18},
        }
        self.assertEqual(
            accuracy_gate(ref_full, cand_hidden, Fraction(80), {"retention_evidence": "supported"}, True),
            "below_observed_requirement",
        )
        no_supported = {
            "successes": 50, "cases": 50,
            "supported": {"n": 0, "correct_calls": 0},
        }
        self.assertEqual(
            accuracy_gate(no_supported, no_supported, Fraction(80), None, True),
            "no_supported_cases",
        )
        self.assertEqual(
            accuracy_gate(no_supported, no_supported, Fraction(80), {"retention_evidence": "no_supported_cases"}, True),
            "no_supported_cases",
        )

    def test_compare_uses_supported_cases_only_and_excludes_unsupported_groups(self):
        cases = {
            f"s{i:02d}": Case(f"s{i:02d}", f"sg{i:02d}", {"tool": "temperature", "room": 1})
            for i in range(20)
        }
        # Include an unsupported case sharing a group with s00 and 199 in unsupported-only groups.
        cases["u000"] = Case("u000", "sg00", {"tool": "none"})
        for i in range(1, 200):
            cases[f"u{i:03d}"] = Case(f"u{i:03d}", f"ug{i:03d}", {"tool": "none"})

        ref_trials = {i: [trial(i, json.dumps(c.expected))] for i, c in cases.items()}
        cand_trials = {i: [trial(i, json.dumps(c.expected))] for i, c in cases.items()}
        cand_trials["s00"] = [trial("s00", '{"tool":"humidity","room":1}')]

        ref_summary = summarize(cases, ref_trials)
        cand_summary = summarize(cases, cand_trials)
        self.assertEqual(cand_summary["successes"], 219)
        self.assertEqual(cand_summary["supported"]["correct_calls"], 19)
        self.assertEqual(cand_summary["supported"]["accuracy_pct"], 95.0)
        self.assertEqual(cand_summary["unsupported"]["correct_abstentions"], 200)

        pairing = compare(cases, ref_summary, cand_summary, ref_trials, cand_trials)
        self.assertEqual(pairing["scope"], "supported")
        self.assertEqual(pairing["supported_cases"], 20)
        self.assertEqual(pairing["loss_pp"], 5.0)
        self.assertEqual(pairing["became_failures"], 1)
        self.assertEqual(pairing["became_successes"], 0)
        self.assertEqual(pairing["both_correct"], 19)
        self.assertEqual(pairing["candidate_tokens_on_joint_successes"], 57)
        self.assertEqual(pairing["independent_units_assumed"], 20)
        self.assertEqual(pairing["interval_method"], "bonferroni_clopper_pearson")
        self.assertGreater(pairing["loss_interval_95_pp"][1], 5)
        self.assertEqual(pairing["retention_evidence"], "inconclusive")

        # An unsupported wrong call stays in unsupported diagnostics without affecting paired loss.
        bad_unsupported_trials = {i: [trial(i, json.dumps(c.expected))] for i, c in cases.items()}
        bad_unsupported_trials["u000"] = [trial("u000", '{"tool":"light","room":1,"on":true}')]
        bad_unsupported_summary = summarize(cases, bad_unsupported_trials)
        self.assertEqual(bad_unsupported_summary["successes"], 219)
        self.assertEqual(bad_unsupported_summary["unsupported"]["wrong_calls"], 1)
        self.assertEqual(bad_unsupported_summary["supported"]["correct_calls"], 20)
        pairing_u = compare(cases, ref_summary, bad_unsupported_summary, ref_trials, bad_unsupported_trials)
        self.assertEqual(pairing_u["loss_pp"], 0.0)
        self.assertEqual(pairing_u["became_failures"], 0)
        self.assertEqual(pairing_u["both_correct"], 20)

    def test_pareto_filters_and_preserves_tradeoffs(self):
        def run(identifier, device, size, ram, latency, gate="qualified", workload="tools"):
            return {
                "id": identifier, "device": device, "workload": workload,
                "model_bytes": size, "peak_rss_kib": ram,
                "timing": {"latency_ms": {"median": latency}}, "accuracy_gate": gate,
            }

        runs = [
            run("a", "uno", 100, 200, 10),
            run("b", "uno", 200, 200, 10),
            run("c", "uno", 50, 200, 20),
            run("d", "uno", 1, 1, 1, "inconclusive"),
            run("e", "laptop", 1, 1, 1),
            run("f", "uno", 100, 200, 10),
            run("g", "uno", 1, None, 1),
            run("h", "uno", 1, 1, 1, workload="other"),
        ]
        add_frontiers(runs)
        self.assertEqual(runs[1]["dominated_by"], ["a", "f"])
        self.assertEqual(
            [entry["pareto"] for entry in runs],
            ["frontier", "dominated", "frontier", "ineligible", "frontier", "frontier",
             "missing_peak_rss", "frontier"],
        )


class CLITest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, script, *args, succeeds=True):
        result = subprocess.run(
            [sys.executable, str(HERE / script), *map(str, args)],
            cwd=self.root, capture_output=True, text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertEqual(result.returncode, 2, result.stderr)
        return result

    def test_report_repeats_pairing_and_reproducibility(self):
        # Synthetic CLI fixture only. Its results are not project measurements.
        cases_path = HERE / "data/dev.jsonl"
        cases = load_cases(cases_path)
        correct = [trial(i, json.dumps(c.expected)) for i, c in cases.items()]
        reference = jsonl(self.root / "reference.jsonl", correct + correct)
        candidate = correct.copy()
        candidate[0] = trial("d01", '{"tool":"none"}', latency=40)
        candidate[12] = trial("d13", '{"tool":"light","room":1,"on":true}')
        candidate[1] = dict(candidate[1], token_nll=2.0, nll_tokens=2, ttft_ms=5, peak_rss_kib=30)
        raw = jsonl(self.root / "candidate.jsonl", candidate + correct)
        common = [
            "--cases", cases_path, "--reference", "ref", "--sample", "fixture",
            "--run", "ref", "uno", 2_000_000, 25, reference,
            "--run", "tiny&fast", "uno", 1_000_000, 20, raw,
        ]
        out = self.root / "report"
        self.cli("report.py", *common, "--out", out)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["sample"], "fixture")
        run = report["runs"][1]
        self.assertEqual(run["successes"], 14)
        self.assertEqual(run["cases"], 16)
        self.assertEqual(run["supported"]["n"], 12)
        self.assertEqual(run["supported"]["correct_calls"], 11)
        self.assertAlmostEqual(run["supported"]["accuracy_pct"], 100 * 11 / 12)
        self.assertEqual(run["peak_rss_kib"], 30)
        self.assertEqual(run["unsupported"]["wrong_calls"], 1)
        self.assertEqual(run["timing"]["latency_ms"]["n"], 32)
        self.assertEqual(run["timing"]["post_first_token_per_second"]["median"], 400)
        self.assertEqual(run["paired_vs_reference"]["scope"], "supported")
        self.assertEqual(run["paired_vs_reference"]["supported_cases"], 12)
        self.assertEqual(run["paired_vs_reference"]["independent_units_assumed"], 12)
        self.assertEqual(run["paired_vs_reference"]["became_failures"], 1)
        self.assertEqual(run["paired_vs_reference"]["both_correct"], 11)
        self.assertEqual(run["paired_vs_reference"]["candidate_tokens_on_joint_successes"], 33)
        self.assertEqual(run["prediction"]["mean_nll_per_token"], 1.0)
        self.assertEqual(run["accuracy_gate"], "below_observed_requirement")
        for name in ("accuracy-vs-size.svg", "pareto.svg"):
            xml = ET.parse(out / name)
            self.assertTrue(any(e.get("data-run-id") == "tiny&fast" for e in xml.iter()))
        second = self.root / "second"
        self.cli("report.py", *common, "--out", second)
        for path in out.iterdir():
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())

    def test_reference_only_and_dev_guard(self):
        cases = HERE / "data/dev.jsonl"
        rows = [trial(i, "{}", status="error") for i in load_cases(cases)]
        raw = jsonl(self.root / "raw.jsonl", rows)
        out = self.root / "single"
        args = ("--cases", cases, "--reference", "ref", "--run", "ref", "laptop", 0, 0, raw,
                "--out", out)
        self.cli("report.py", *args)
        report = json.loads((out / "report.json").read_text())
        run = report["runs"][0]
        self.assertEqual(report["sample"], "dev")
        self.assertIsNone(run["paired_vs_reference"])
        self.assertIsNone(run["first_trial_tokens_per_success"])
        self.assertEqual(run["pareto"], "ineligible")
        self.assertIn("development cases", self.cli("report.py", *args, "--sample", "test",
                                                   succeeds=False).stderr)

    def test_unsupported_only_report_cannot_qualify(self):
        cases_rows = [
            {"id": f"u{i}", "group": f"ug{i}", "expected": {"tool": "none"}} for i in range(5)
        ]
        cases_path = jsonl(self.root / "unsupported.jsonl", cases_rows)
        ok_rows = [trial(row["id"], '{"tool":"none"}') for row in cases_rows]
        ref_path = jsonl(self.root / "ref.jsonl", ok_rows)
        cand_path = jsonl(self.root / "cand.jsonl", ok_rows)
        out = self.root / "unsupported-report"
        self.cli(
            "report.py", "--cases", cases_path, "--reference", "ref", "--sample", "fixture",
            "--run", "ref", "uno", 200, 100, ref_path,
            "--run", "cand", "uno", 100, 50, cand_path,
            "--out", out,
        )
        report = json.loads((out / "report.json").read_text())
        for run in report["runs"]:
            self.assertEqual(run["successes"], 5)
            self.assertEqual(run["cases"], 5)
            self.assertEqual(run["accuracy_pct"], 100.0)
            self.assertEqual(run["supported"], {"n": 0, "correct_calls": 0, "accuracy_pct": None})
            self.assertEqual(run["unsupported"], {"n": 5, "correct_abstentions": 5, "wrong_calls": 0})
            self.assertEqual(run["accuracy_gate"], "no_supported_cases")
            self.assertEqual(run["pareto"], "ineligible")
        pairing = report["runs"][1]["paired_vs_reference"]
        self.assertEqual(pairing["scope"], "supported")
        self.assertEqual(pairing["supported_cases"], 0)
        self.assertIsNone(pairing["loss_pp"])
        self.assertIsNone(pairing["loss_interval_95_pp"])
        self.assertIsNone(pairing["interval_method"])
        self.assertEqual(pairing["retention_evidence"], "no_supported_cases")
        md = (out / "report.md").read_text()
        self.assertIn("0/0 (—)", md)
        self.assertIn("No runs qualified for the Pareto frontier.", md)
        accuracy_svg = (out / "accuracy-vs-size.svg").read_text()
        self.assertIn("No measurements available.", accuracy_svg)
        pareto_xml = ET.parse(out / "pareto.svg")
        self.assertTrue(any(e.get("data-run-id") == "cand" for e in pareto_xml.iter()))

    def test_bad_call_hidden_by_many_correct_abstentions_does_not_qualify(self):
        cases_rows = [
            {"id": f"s{i:02d}", "group": f"sg{i:02d}", "expected": {"tool": "temperature", "room": 1}}
            for i in range(20)
        ] + [
            {"id": f"u{i:03d}", "group": f"ug{i:03d}", "expected": {"tool": "none"}}
            for i in range(200)
        ]
        cases_path = jsonl(self.root / "mixed.jsonl", cases_rows)
        ref_rows = [trial(row["id"], json.dumps(row["expected"])) for row in cases_rows]
        cand_a_rows = list(ref_rows)
        cand_a_rows[0] = trial("s00", '{"tool":"humidity","room":1}', latency=5)
        cand_b_rows = list(cand_a_rows)
        cand_b_rows[1] = trial("s01", '{"tool":"none"}', latency=5)
        out = self.root / "hidden-bad-call"
        self.cli(
            "report.py", "--cases", cases_path, "--reference", "ref", "--sample", "fixture",
            "--run", "ref", "uno", 2000, 200, jsonl(self.root / "ref.jsonl", ref_rows),
            "--run", "cand-a", "uno", 1000, 100, jsonl(self.root / "cand-a.jsonl", cand_a_rows),
            "--run", "cand-b", "uno", 900, 90, jsonl(self.root / "cand-b.jsonl", cand_b_rows),
            "--out", out,
        )
        report = json.loads((out / "report.json").read_text())
        ref, cand_a, cand_b = report["runs"]
        self.assertEqual(ref["accuracy_gate"], "qualified_reference")
        self.assertEqual(ref["pareto"], "frontier")

        # Overall score is 219/220 (99.55%), but supported loss is 1/20 (5.00%) with wide CI.
        self.assertEqual(cand_a["successes"], 219)
        self.assertEqual(cand_a["supported"], {"n": 20, "correct_calls": 19, "accuracy_pct": 95.0})
        self.assertEqual(cand_a["unsupported"]["correct_abstentions"], 200)
        self.assertEqual(cand_a["paired_vs_reference"]["loss_pp"], 5.0)
        self.assertEqual(cand_a["paired_vs_reference"]["independent_units_assumed"], 20)
        self.assertEqual(cand_a["paired_vs_reference"]["retention_evidence"], "inconclusive")
        self.assertEqual(cand_a["accuracy_gate"], "inconclusive")
        self.assertEqual(cand_a["pareto"], "ineligible")

        # Overall score is 218/220 (99.09%), but supported score is 18/20 (90.00% < 95%).
        self.assertEqual(cand_b["successes"], 218)
        self.assertEqual(cand_b["supported"], {"n": 20, "correct_calls": 18, "accuracy_pct": 90.0})
        self.assertEqual(cand_b["accuracy_gate"], "below_observed_requirement")
        self.assertEqual(cand_b["pareto"], "ineligible")

        md = (out / "report.md").read_text()
        self.assertIn("Only the reference qualified.", md)
        self.assertIn("Overall (diagnostic)", md)
        self.assertIn("19/20 (95.00%)", md)
        self.assertIn("18/20 (90.00%)", md)
        self.assertIn("Supported accuracy versus size", md)
        # Verify SVG plots supported accuracy (90% and 95%), not overall (~99%).
        svg_xml = ET.parse(out / "accuracy-vs-size.svg")
        ns = {"svg": "http://www.w3.org/2000/svg"}
        titles = [el.text for el in svg_xml.findall(".//svg:text", ns)]
        self.assertIn("First-trial supported accuracy (%)", titles)
        y_by_id = {}
        for group in svg_xml.findall(".//svg:g[@data-run-id]", ns):
            circle = group.find("svg:circle", ns)
            y_by_id[group.attrib["data-run-id"]] = float(circle.attrib["cy"])
        # Smaller cy is higher on the plot; verify positions match 100%, 95%, and 90% on [0, 100].
        plot_rect = next(
            rect for rect in svg_xml.findall(".//svg:rect", ns) if rect.attrib.get("fill") == "none"
        )
        top = float(plot_rect.attrib["y"])
        height = float(plot_rect.attrib["height"])
        self.assertAlmostEqual(y_by_id["ref"], top, delta=0.1)
        self.assertAlmostEqual(y_by_id["cand-a"], top + height * 0.05, delta=0.1)
        self.assertAlmostEqual(y_by_id["cand-b"], top + height * 0.10, delta=0.1)

    def test_baseline_below_milestone_withholds_retention_evidence(self):
        # 200 supported cases: reference gets 150/200 (75% < 80%), candidate gets 160/200 (80%).
        cases_rows = [
            {"id": f"s{i:03d}", "group": f"sg{i:03d}", "expected": {"tool": "temperature", "room": 1}}
            for i in range(200)
        ]
        cases_path = jsonl(self.root / "supported200.jsonl", cases_rows)
        ref_rows = [
            trial(row["id"], json.dumps(row["expected"]) if i < 150 else '{"tool":"humidity","room":1}')
            for i, row in enumerate(cases_rows)
        ]
        cand_rows = [
            trial(row["id"], json.dumps(row["expected"]) if i < 160 else '{"tool":"humidity","room":1}')
            for i, row in enumerate(cases_rows)
        ]
        out = self.root / "failing-baseline"
        self.cli(
            "report.py", "--cases", cases_path, "--reference", "ref", "--sample", "fixture",
            "--threshold", "80",
            "--run", "ref", "uno", 2000, 200, jsonl(self.root / "ref.jsonl", ref_rows),
            "--run", "cand", "uno", 1000, 100, jsonl(self.root / "cand.jsonl", cand_rows),
            "--out", out,
        )
        report = json.loads((out / "report.json").read_text())
        ref, cand = report["runs"]
        self.assertEqual(ref["accuracy_gate"], "below_milestone")
        self.assertEqual(ref["pareto"], "ineligible")
        self.assertEqual(cand["supported"]["correct_calls"], 160)
        self.assertEqual(cand["supported"]["accuracy_pct"], 80.0)
        self.assertEqual(cand["paired_vs_reference"]["became_failures"], 0)
        self.assertEqual(cand["paired_vs_reference"]["became_successes"], 10)
        self.assertEqual(cand["paired_vs_reference"]["retention_evidence"], "reference_below_milestone")
        self.assertEqual(cand["accuracy_gate"], "reference_below_milestone")
        self.assertEqual(cand["pareto"], "ineligible")
        md = (out / "report.md").read_text()
        self.assertIn("reference_below_milestone", md)
        self.assertIn("Retention evidence is withheld", md)
        self.assertIn("No runs qualified for the Pareto frontier.", md)

    def test_cross_device_run_is_not_rendered_as_paired_evidence(self):
        cases_rows = [
            {"id": f"s{i:03d}", "group": f"sg{i:03d}", "expected": {"tool": "temperature", "room": 1}}
            for i in range(20)
        ]
        cases_path = jsonl(self.root / "supported20.jsonl", cases_rows)
        ok_rows = [trial(row["id"], json.dumps(row["expected"])) for row in cases_rows]
        ref_path = jsonl(self.root / "ref.jsonl", ok_rows)
        other_path = jsonl(self.root / "other.jsonl", ok_rows)
        out = self.root / "cross-device"
        self.cli(
            "report.py", "--cases", cases_path, "--reference", "ref", "--sample", "fixture",
            "--run", "ref", "uno", 2000, 200, ref_path,
            "--run", "other-host", "laptop", 1000, 100, other_path,
            "--out", out,
        )
        report = json.loads((out / "report.json").read_text())
        ref, other = report["runs"]
        self.assertEqual(ref["accuracy_gate"], "qualified_reference")
        self.assertEqual(ref["pareto"], "frontier")
        self.assertIsNone(other["paired_vs_reference"])
        self.assertEqual(other["accuracy_gate"], "reference_on_other_device")
        self.assertEqual(other["pareto"], "ineligible")
        md = (out / "report.md").read_text()
        self.assertNotIn("| Supported loss vs reference (pp) |", md)
        self.assertNotIn("| other-host | 0.00 |", md)
        self.assertIn("Cross-device runs are excluded from paired comparison and retention evidence", md)
        self.assertIn("other-host (laptop)", md)
        self.assertIn("Only the reference qualified.", md)

    def test_learning_curve_handles_phases_and_missing_values(self):
        csv_path = self.root / "curves.csv"
        csv_path.write_text(
            "phase,step,train_loss,dev_loss\npretrain,0,4.0,4.2\n"
            "pretrain,10,3.0,\npretrain,15,,3.3\ntune,0,3.0,3.4\n",
            encoding="utf-8",
        )
        out = self.root / "plots/learning.svg"
        self.cli("learning.py", "--run-id", "tune<&>", "--input", csv_path, "--out", out)
        tree = ET.parse(out)
        self.assertEqual(tree.getroot().get("data-run-id"), "tune<&>")
        labels = [node.text for node in tree.findall(".//{http://www.w3.org/2000/svg}text")]
        self.assertIn("pretrain", labels)
        self.assertIn("tune", labels)


if __name__ == "__main__":
    unittest.main()
