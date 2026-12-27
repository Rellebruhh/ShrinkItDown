#!/usr/bin/env python3
"""Render train and development losses from a saved phase/step CSV."""

import argparse
import csv
import math
from pathlib import Path

from svg import add, axes, canvas, limits, write_svg


COLORS = {"train_loss": "#105a93", "dev_loss": "#af4b1b"}


def read_curves(path):
    phases = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["phase", "step", "train_loss", "dev_loss"]:
            raise ValueError("expected CSV header phase,step,train_loss,dev_loss")
        for row in reader:
            try:
                phase = row["phase"].strip()
                step = int(row["step"])
                if not phase or not phase.isprintable() or step < 0 or None in row:
                    raise ValueError("expected a printable phase, nonnegative step, and four columns")
                losses = {
                    name: None if row[name].strip() == "" else float(row[name]) for name in COLORS
                }
                measured = [value for value in losses.values() if value is not None]
                if not measured or any(not math.isfinite(value) or value < 0 for value in measured):
                    raise ValueError("expected at least one finite, nonnegative loss")
                samples = phases.setdefault(phase, {})
                if step in samples:
                    raise ValueError(f"duplicate step {step} for phase {phase!r}")
                samples[step] = losses
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if not phases:
        raise ValueError(f"{path}: no loss measurements")
    return phases


def render_learning(path, run_id, phases):
    title = f"Training and development loss · {run_id}"
    width = max(790, len(title) * 13 + 64)
    root = canvas(title, width, 84 + 310 * len(phases))
    root.set("data-run-id", run_id)
    for x, (label, color) in zip((33, 160), COLORS.items()):
        add(root, "line", x1=x, x2=x + 20, y1=58, y2=58, stroke=color, stroke_width=2)
        add(root, "text", label.replace("_", " ").capitalize(), x=x + 26, y=63, font_size=13)

    for index, (phase, samples) in enumerate(phases.items()):
        top = 120 + 310 * index
        losses = [
            value for sample in samples.values() for value in sample.values() if value is not None
        ]
        add(root, "text", phase, x=104, y=top - 16, font_size=16, font_weight="bold")
        x_pos, y_pos = axes(
            root, (105, top, 615, 211), limits(samples), limits(losses), "Step", "Loss",
        )
        for name, color in COLORS.items():
            points = [
                (x_pos(step), y_pos(sample[name]))
                for step, sample in sorted(samples.items())
                if sample[name] is not None
            ]
            if points:
                add(
                    root, "polyline", points=" ".join(f"{x},{y}" for x, y in points),
                    fill="none", stroke=color, stroke_width=2,
                )
                for x, y in points:
                    add(root, "circle", cx=x, cy=y, r=3, fill=color)

    path.parent.mkdir(parents=True, exist_ok=True)
    write_svg(root, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if not args.run_id.strip() or not args.run_id.isprintable():
            raise ValueError("run ID must be a nonempty printable label")
        render_learning(args.out, args.run_id, read_curves(args.input))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"learning: {error}\n")


if __name__ == "__main__":
    main()
