"""Check exported synthetic requests against the project screening and calibration sets."""

import itertools
import json
from pathlib import Path
import re
import sys


def normalize(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def check(directory):
    data = Path(__file__).resolve().parents[1] / "evaluation/data"
    groups = {
        "screening": [json.loads(row)["prompt"] for row in (data / "dev.jsonl").read_text().splitlines()],
        "calibration": [row.removeprefix("Request: ") for row in
                        (data / "calibration.txt").read_text().splitlines() if row.startswith("Request: ")],
    }
    for part in ["train", "dev"]:
        groups["tool-" + part] = [json.loads(row)["request"] for row in
                                  (directory / f"tune-{part}.jsonl").read_text().splitlines()]
        groups["prose-" + part] = (directory / f"pretrain-{part}.txt").read_text().splitlines()
    normalized = {key: set(map(normalize, rows)) for key, rows in groups.items()}
    for key, rows in groups.items():
        if not rows or len(rows) != len(normalized[key]) or "" in normalized[key]:
            raise ValueError(f"{key} has duplicate, empty or missing examples")
    for a, b in itertools.combinations(normalized, 2):
        overlap = normalized[a] & normalized[b]
        if overlap:
            raise ValueError(f"{a} / {b}: {len(overlap)} matching normalized examples")
    print("No normalized exact overlap:", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    check(Path(sys.argv[1]))
