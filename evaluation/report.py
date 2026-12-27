#!/usr/bin/env python3
"""Build deterministic room-tool evaluation reports from saved JSONL trials."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from metrics import accuracy_gate, compare, load_cases, load_trials, summarize
from svg import scatter


SAMPLE_LABELS = {
    "dev": "Development sample",
    "test": "Final test sample (declared by caller)",
    "fixture": "Synthetic fixture",
}
QUALIFIED = {"qualified", "qualified_reference"}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def costs(run):
    return run["peak_rss_kib"], run["model_bytes"], run["timing"]["latency_ms"]["median"]


def dominates(left, right):
    pairs = list(zip(costs(left), costs(right)))
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)


def add_frontiers(runs):
    for run in runs:
        run["dominated_by"] = []
        if run["accuracy_gate"] not in QUALIFIED:
            run["pareto"] = "ineligible"
            continue
        if run["peak_rss_kib"] is None:
            run["pareto"] = "missing_peak_rss"
            continue
        run["dominated_by"] = [
            other["id"]
            for other in runs
            if other["accuracy_gate"] in QUALIFIED
            and other["peak_rss_kib"] is not None
            and (other["device"], other["workload"]) == (run["device"], run["workload"])
            and dominates(other, run)
        ]
        run["pareto"] = "dominated" if run["dominated_by"] else "frontier"


def latency_reversals(runs):
    reversals = []
    for index, run in enumerate(runs):
        for other in runs[index + 1 :]:
            if (run["device"], run["workload"]) != (other["device"], other["workload"]):
                continue
            a = run["timing"]["repeat_median_latency_ms"]
            b = other["timing"]["repeat_median_latency_ms"]
            if len(a) != len(b):
                continue
            differences = [left - right for left, right in zip(a, b)]
            if min(differences) < 0 < max(differences):
                reversals.append([run["id"], other["id"]])
    return reversals


def build_report(args):
    cases_path = Path(args.cases)
    case_digest = file_hash(cases_path)
    dev_path = Path(__file__).with_name("data") / "dev.jsonl"
    if args.sample == "test" and case_digest == file_hash(dev_path):
        raise ValueError("the bundled development cases cannot be designated a final test")

    cases = load_cases(cases_path)
    runs, trial_sets = {}, {}
    for identifier, device, raw_bytes, raw_peak, raw_path in args.run:
        if any(not label.strip() or not label.isprintable() for label in (identifier, device)):
            raise ValueError("run ID and device must be nonempty printable labels")
        if identifier in runs:
            raise ValueError(f"duplicate run ID {identifier!r}")
        model_bytes, peak = int(raw_bytes), int(raw_peak)
        if model_bytes < 0 or peak < 0:
            raise ValueError(f"{identifier}: model bytes and peak KiB must be nonnegative integers")
        path = Path(raw_path)
        trials = load_trials(path, cases)
        metrics = summarize(cases, trials)
        # The run peak and trial peaks may cover different windows. Use the largest
        # supplied observation and preserve both sources for audit.
        metrics.update(
            id=identifier,
            device=device,
            workload=args.workload,
            model_bytes=model_bytes,
            declared_peak_rss_kib=peak,
            peak_rss_kib=max(peak, metrics["observed_peak_rss_kib"] or 0) or None,
            raw_path=str(path),
            raw_sha256=file_hash(path),
        )
        runs[identifier], trial_sets[identifier] = metrics, trials

    reference = runs.get(args.reference)
    if reference is None:
        raise ValueError(f"unknown reference run {args.reference!r}")
    ref_supported = reference["supported"]
    ref_below_milestone = (
        ref_supported["n"] > 0
        and Fraction(100 * ref_supported["correct_calls"], ref_supported["n"]) < args.threshold
    )
    for identifier, run in runs.items():
        same_device = reference["device"] == run["device"]
        pairing = None
        if run is not reference and same_device:
            pairing = compare(cases, reference, run, trial_sets[args.reference], trial_sets[identifier])
            if ref_below_milestone and pairing["retention_evidence"] != "no_supported_cases":
                pairing["retention_evidence"] = "reference_below_milestone"
        run["paired_vs_reference"] = pairing
        run["accuracy_gate"] = accuracy_gate(reference, run, args.threshold, pairing, same_device)
    ranked = list(runs.values())
    add_frontiers(ranked)
    return {
        "sample": args.sample,
        "sample_label": SAMPLE_LABELS[args.sample],
        "cases_path": str(cases_path),
        "cases_sha256": case_digest,
        "workload": args.workload,
        "milestone_pct": float(args.threshold),
        "retention_limit_pp": 5,
        "reference": args.reference,
        "repeat_latency_order_reversals": latency_reversals(ranked),
        "runs": ranked,
    }


def escape(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;")


def format_report(report):
    lines = [
        f"# {report['sample_label']} room-tool report",
        "",
        f"Workload **{escape(report['workload'])}** · Reference **{escape(report['reference'])}**",
        "",
        f"The milestone is {report['milestone_pct']:g}% and the retention limit is "
        f"{report['retention_limit_pp']} percentage points on supported requests. "
        "Overall totals, abstentions, and unsupported wrong calls are diagnostics; "
        "unsupported abstention failures are a mandatory disclosure and a bar to real actuation "
        "(no separate quantitative threshold is applied).",
        "",
        "| Run | Device | Overall (diagnostic) | Supported calls | Correct abstentions | Wrong calls on unsupported | Gate | Pareto |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in report["runs"]:
        supported, unsupported = run["supported"], run["unsupported"]
        supported_cell = (
            f"{supported['correct_calls']}/{supported['n']} ({supported['accuracy_pct']:.2f}%)"
            if supported["n"]
            else "0/0 (—)"
        )
        lines.append(
            f"| {escape(run['id'])} | {escape(run['device'])} | "
            f"{run['successes']}/{run['cases']} ({run['accuracy_pct']:.2f}%) | "
            f"{supported_cell} | "
            f"{unsupported['correct_abstentions']}/{unsupported['n']} | "
            f"{unsupported['wrong_calls']}/{unsupported['n']} | "
            f"{run['accuracy_gate']} | {run['pareto']} |"
        )
    ref_run = next((run for run in report["runs"] if run["id"] == report["reference"]), None)
    ref_device = ref_run["device"] if ref_run is not None else None
    ref_below_milestone = ref_run is not None and ref_run["accuracy_gate"] == "below_milestone"
    paired_runs = [
        run for run in report["runs"]
        if run["paired_vs_reference"] is not None and run["device"] == ref_device
    ]
    cross_device_runs = [
        run for run in report["runs"]
        if run["id"] != report["reference"] and run["device"] != ref_device
    ]
    if paired_runs:
        lines.extend(
            (
                "",
                "| Run | Supported loss vs reference (pp) | Paired 95% interval (pp) | Became failures | Became successes | Retention evidence |",
                "| --- | --- | --- | --- | --- | --- |",
            )
        )
        for run in paired_runs:
            pairing = run["paired_vs_reference"]
            loss_cell = f"{pairing['loss_pp']:.2f}" if pairing["loss_pp"] is not None else "—"
            if pairing["loss_interval_95_pp"] is not None:
                lower, upper = pairing["loss_interval_95_pp"]
                interval_cell = f"[{lower:.2f}, {upper:.2f}]"
            else:
                interval_cell = "—"
            lines.append(
                f"| {escape(run['id'])} | {loss_cell} | "
                f"{interval_cell} | {pairing['became_failures']} | "
                f"{pairing['became_successes']} | {pairing['retention_evidence']} |"
            )
        if ref_below_milestone:
            lines.extend(
                (
                    "",
                    f"Retention evidence is withheld because reference **{escape(report['reference'])}** "
                    f"is below the {report['milestone_pct']:g}% milestone on supported requests; "
                    "observed paired differences and intervals above are descriptive only.",
                )
            )
    if cross_device_runs:
        labels = ", ".join(
            f"{escape(run['id'])} ({escape(run['device'])})" for run in cross_device_runs
        )
        lines.extend(
            (
                "",
                f"Cross-device runs are excluded from paired comparison and retention evidence: {labels}.",
            )
        )
    lines.extend(
        (
            "",
            "| Run | Model bytes | Peak RSS (KiB) | Median latency (ms) | P95 latency (ms) | Repeats per case |",
            "| --- | --- | --- | --- | --- | --- |",
        )
    )
    for run in report["runs"]:
        latency = run["timing"]["latency_ms"]
        peak = run["peak_rss_kib"] if run["peak_rss_kib"] is not None else "—"
        lines.append(
            f"| {escape(run['id'])} | {run['model_bytes']} | {peak} | "
            f"{latency['median']:.2f} | {latency['p95']:.2f} | {run['repeat_count']} |"
        )
    if not any(run["pareto"] == "frontier" for run in report["runs"]):
        lines.extend(("", "No runs qualified for the Pareto frontier."))
    elif not any(run["accuracy_gate"] == "qualified" for run in report["runs"]):
        lines.extend(("", "Only the reference qualified."))
    lines.extend(
        (
            "",
            "See [report.json](report.json) for case outcomes, interval methods, token efficiency, "
            "time to first token, prediction quality coverage, and repeat timing.",
            "",
            "[Supported accuracy versus size](accuracy-vs-size.svg) · [Peak RSS versus latency](pareto.svg)",
            "",
        )
    )
    return "\n".join(lines)


def write_report(report, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(format_report(report), encoding="utf-8")

    subtitle = f"{report['sample_label']} · {report['workload']}"
    accuracy, pareto = [], []
    for run in report["runs"]:
        color = {
            "frontier": "#10654c",
            "dominated": "#42678e",
            "ineligible": "#ac5216",
            "missing_peak_rss": "#ac5216",
        }[run["pareto"]]
        point = {"id": run["id"], "color": color}
        label = f"{run['id']} [{run['device']}]"
        supported_accuracy = run["supported"]["accuracy_pct"]
        if supported_accuracy is not None:
            accuracy.append(
                dict(point, x=run["model_bytes"] / 2**20, y=supported_accuracy,
                     label=f"{label} · {run['accuracy_gate']}")
            )
        if run["peak_rss_kib"] is not None:
            pareto.append(
                dict(point, x=run["timing"]["latency_ms"]["median"], y=run["peak_rss_kib"],
                     label=f"{label} · {run['model_bytes']:,} B · {run['pareto']}")
            )
    scatter(
        out / "accuracy-vs-size.svg", "Supported accuracy versus model size", subtitle, accuracy,
        "Model size (MiB)", "First-trial supported accuracy (%)", percent=True,
    )
    scatter(
        out / "pareto.svg", "Peak RAM versus latency", subtitle, pareto,
        "Median request latency (ms)", "Peak RSS (KiB)",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--reference", required=True, metavar="RUN_ID")
    parser.add_argument(
        "--run", action="append", required=True, nargs=5,
        metavar=("RUN_ID", "DEVICE", "MODEL_BYTES", "PEAK_KIB", "RAW_JSONL"),
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workload", default="room-tool-single-step")
    parser.add_argument("--threshold", default="80")
    parser.add_argument("--sample", choices=SAMPLE_LABELS, default="dev")
    args = parser.parse_args(argv)
    try:
        args.threshold = Fraction(args.threshold)
        if not 0 <= args.threshold <= 100:
            raise ValueError("threshold must be within [0, 100]")
        if not args.workload.strip() or not args.workload.isprintable():
            raise ValueError("workload must be a nonempty printable label")
        write_report(build_report(args), args.out)
    except (OSError, ValueError, ZeroDivisionError, OverflowError) as error:
        parser.exit(2, f"report: {error}\n")


if __name__ == "__main__":
    main()
