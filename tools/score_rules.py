#!/usr/bin/env python3
"""Score sid-baseline on evaluation/data/dev.jsonl using metrics.classify."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evaluation" / "data" / "dev.jsonl"
BINARY = ROOT / "build" / "baseline" / "sid-baseline"
DEFAULT_OUT = ROOT / "build" / "rules-dev"
CATEGORIES = ("temperature", "humidity", "light", "none")
SOURCE_FILES = (
    "tools/score_rules.py",
    "evaluation/metrics.py",
    "baseline/main.cpp",
    "baseline/parser.cpp",
    "baseline/parser.hpp",
    "build/baseline/sid-baseline",
)
INPUT_FILES = ("evaluation/data/dev.jsonl",)

sys.path.insert(0, str(ROOT / "evaluation"))
from metrics import classify, jsonl, load_cases, successful  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")


def bar_svg(path: Path, by_category: dict) -> None:
    width, height = 480, 260
    left, top, plot_w, plot_h = 56, 48, 392, 160
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        role="img",
    )
    title = ET.SubElement(root, "title")
    title.text = "Rule baseline success by category"
    bg = ET.SubElement(root, "rect", width=str(width), height=str(height), fill="#ffffff")
    heading = ET.SubElement(root, "text", x="24", y="28", fill="#172536")
    heading.set("font-family", "sans-serif")
    heading.set("font-size", "16")
    heading.set("font-weight", "bold")
    heading.text = "Rule baseline success by category (dev)"
    axis = ET.SubElement(root, "rect", x=str(left), y=str(top), width=str(plot_w), height=str(plot_h))
    axis.set("fill", "none")
    axis.set("stroke", "#607487")
    n = len(CATEGORIES)
    gap = 24
    bar_w = (plot_w - gap * (n + 1)) // n
    for index, name in enumerate(CATEGORIES):
        row = by_category[name]
        rate = row["successes"] / row["n"] if row["n"] else 0.0
        bar_h = int(round(plot_h * rate))
        x = left + gap + index * (bar_w + gap)
        y = top + plot_h - bar_h
        ET.SubElement(root, "rect", x=str(x), y=str(y), width=str(bar_w), height=str(bar_h), fill="#2f6fed")
        label = ET.SubElement(root, "text", x=str(x + bar_w // 2), y=str(top + plot_h + 18))
        label.set("font-family", "sans-serif")
        label.set("font-size", "12")
        label.set("text-anchor", "middle")
        label.text = name
        value = ET.SubElement(root, "text", x=str(x + bar_w // 2), y=str(max(top + 14, y - 6)))
        value.set("font-family", "sans-serif")
        value.set("font-size", "11")
        value.set("text-anchor", "middle")
        value.text = f"{row['successes']}/{row['n']}"
    ET.indent(root, space="  ")
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def readme(summary: dict) -> str:
    supported = summary["supported"]
    unsupported = summary["unsupported"]
    return f"""# Rule baseline on development cases

Development-only scoring of the existing `sid-baseline` parser on [`evaluation/data/dev.jsonl`](../../evaluation/data/dev.jsonl). Outcomes use [`evaluation/metrics.py`](../../evaluation/metrics.py) `classify`. This report records accuracy and abstention only.

## Regeneration

Build the baseline if needed, then from the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target sid-baseline --parallel 1
python3 tools/score_rules.py
```

The wrapper invokes `build/baseline/sid-baseline` on each case prompt and writes this directory.

## Results

| Split | Successes | Rate |
| --- | ---: | ---: |
| Overall | {summary["successes"]}/{summary["cases"]} | {summary["accuracy_pct"]:.2f}% |
| Supported calls | {supported["correct_calls"]}/{supported["n"]} | {supported["accuracy_pct"]:.2f}% |
| Correct abstentions | {unsupported["correct_abstentions"]}/{unsupported["n"]} | {unsupported["abstention_pct"]:.2f}% |

Wrong calls on unsupported requests: {unsupported["wrong_calls"]}/{unsupported["n"]}.

Per-case outcomes are in [`outcomes.jsonl`](outcomes.jsonl). Raw parser lines are in [`raw.jsonl`](raw.jsonl). Source and input SHA-256 digests are in [`digests.json`](digests.json). Category bars: [`category.svg`](category.svg).

## Limitations

- Bundled 16-case development file only; not a held-out test sample.
- Conservative lexical rules: some supported paraphrases abstain (`unexpected_abstention`).
- No latency, token, RSS, or device measurements are recorded.
- `evaluation/report.py` is not used, because its trial loader requires timing and token fields this run does not invent.
- Parser, trainer, and evaluation code are unchanged.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    if not BINARY.is_file():
        print(f"missing {rel(BINARY)}; build sid-baseline first", file=sys.stderr)
        return 1
    cases = load_cases(CASES)
    prompts = []
    for location, obj in jsonl(CASES):
        prompt = obj.get("prompt")
        if type(prompt) is not str or "\n" in prompt or "\r" in prompt:
            raise ValueError(f"{location}: prompt must be a single-line string")
        prompts.append(prompt)
    if len(prompts) != len(cases):
        raise ValueError("prompt count does not match loaded cases")

    proc = subprocess.run(
        [str(BINARY)],
        input="\n".join(prompts) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    lines = proc.stdout.splitlines()
    identifiers = list(cases)
    raw_rows = []
    outcome_rows = []
    by_category = {name: {"n": 0, "successes": 0} for name in CATEGORIES}
    counts = Counter()
    for index, identifier in enumerate(identifiers):
        case = cases[identifier]
        if proc.returncode != 0 or index >= len(lines):
            trial = {"status": "error", "response": ""}
        else:
            trial = {"status": "ok", "response": lines[index]}
        outcome = classify(trial, case.expected)
        counts[outcome] += 1
        category = case.expected["tool"]
        by_category[category]["n"] += 1
        by_category[category]["successes"] += int(successful(outcome))
        raw_rows.append({"id": identifier, "response": trial["response"], "status": trial["status"]})
        outcome_rows.append(
            {
                "id": identifier,
                "group": case.group,
                "expected": case.expected,
                "response": trial["response"],
                "status": trial["status"],
                "outcome": outcome,
            }
        )
    if proc.returncode == 0 and len(lines) != len(identifiers):
        raise ValueError("sid-baseline line count does not match case count")

    successes = counts["correct_call"] + counts["correct_abstention"]
    n_supported = sum(case.expected["tool"] != "none" for case in cases.values())
    n_unsupported = len(cases) - n_supported
    summary = {
        "cases": len(cases),
        "successes": successes,
        "accuracy_pct": 100 * successes / len(cases),
        "supported": {
            "n": n_supported,
            "correct_calls": counts["correct_call"],
            "accuracy_pct": 100 * counts["correct_call"] / n_supported if n_supported else None,
        },
        "unsupported": {
            "n": n_unsupported,
            "correct_abstentions": counts["correct_abstention"],
            "wrong_calls": counts["wrong_call_on_unsupported"],
            "abstention_pct": 100 * counts["correct_abstention"] / n_unsupported if n_unsupported else None,
        },
        "outcome_counts": dict(sorted(counts.items())),
        "by_category": by_category,
        "binary_exit": proc.returncode,
    }
    digests = {
        "sources": {name: sha256_file(ROOT / name) for name in SOURCE_FILES},
        "inputs": {name: sha256_file(ROOT / name) for name in INPUT_FILES},
        "command": ["build/baseline/sid-baseline"],
        "cases": "evaluation/data/dev.jsonl",
        "classifier": "evaluation.metrics.classify",
    }

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "raw.jsonl", raw_rows)
    write_jsonl(out / "outcomes.jsonl", outcome_rows)
    write_json(out / "summary.json", summary)
    write_json(out / "digests.json", digests)
    bar_svg(out / "category.svg", by_category)
    (out / "README.md").write_text(readme(summary), encoding="utf-8")
    print(f"wrote {out}: {successes}/{len(cases)} successes")
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
