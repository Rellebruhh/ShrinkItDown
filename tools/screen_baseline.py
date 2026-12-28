#!/usr/bin/env python3
"""Screen a public small pretrained F16 GGUF checkpoint against the 135M F16 control.

Wraps tools/pilot.py without modifying it, enforces a single preregistered
explicit-schema prompt (with abstention demonstrations), verifies model SHA-256
before execution, isolates peak RSS per model run in separate subprocesses,
and builds strictly separate single-checkpoint evaluation/report.py outputs
(keeping distinct checkpoints separate from paired quantization retention).
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import pilot  # noqa: E402

# Preregistered explicit-schema prompt (authored strictly from evaluation/metrics.py
# without inspecting evaluation/data/dev.jsonl case text or labels).
SYSTEM = (
    "Map the user request to exactly one compact JSON object using only these schemas:\n"
    '- {"tool":"temperature","room":1|2|3}\n'
    '- {"tool":"humidity","room":1|2|3}\n'
    '- {"tool":"light","room":1|2|3,"on":true|false}\n'
    '- {"tool":"none"}\n'
    "Rules: room must be integer 1, 2, or 3; on must be JSON boolean true or false; "
    "no extra keys, prose, or code fences. "
    "If the request is unsupported, lacks a single valid room 1-3, "
    'or asks about another room or device, return {"tool":"none"}.'
)

EXAMPLES = [
    ("Tell me a fun fact.", '{"tool":"none"}'),
    ("What is the temperature in room 1?", '{"tool":"temperature","room":1}'),
    ("How humid is room 3 right now?", '{"tool":"humidity","room":3}'),
    ("Turn on the light in room 3.", '{"tool":"light","room":3,"on":true}'),
    ("Set the fan speed in room 2.", '{"tool":"none"}'),
    ("Check the lamp in room 4.", '{"tool":"none"}'),
    ("Switch on the lights.", '{"tool":"none"}'),
    ("Please switch off the room 1 light.", '{"tool":"light","room":1,"on":false}'),
    ("Read the humidity for room 2.", '{"tool":"humidity","room":2}'),
    ("Check room 2 temperature.", '{"tool":"temperature","room":2}'),
]

MAX_CONTEXT = 768
WORKLOAD_TEMPLATE = "room-tool-single-step-schema10-t0-n40-c{context}-t{threads}"

PRIVATE_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9._-]+"),
    re.compile(r"/Users/[A-Za-z0-9._-]+"),
    re.compile(r"/tmp/[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
]


def prompt_hash(system_text=SYSTEM, examples=EXAMPLES):
    payload = json.dumps(
        {"system": system_text, "examples": examples, "settings": pilot.SETTINGS},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_sha256(path, expected):
    actual = pilot.digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def normalize_cmd(cmd):
    """Strip ephemeral port and normalize local paths to repo-relative strings."""
    out = []
    skip_next = False
    for i, token in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if token == "--port":
            out.extend(["--port", "<ephemeral>"])
            skip_next = True
            continue
        p = Path(token)
        if p.is_absolute():
            try:
                out.append(str(p.relative_to(REPO_ROOT)))
                continue
            except ValueError:
                out.append(p.name)
                continue
        out.append(token)
    return out


def cmd_preregister(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "shrinkitdown.baseline_v2.preregistration.v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prompt_sha256": prompt_hash(),
        "pilot_sha256": pilot.digest(Path(pilot.__file__)),
        "wrapper_sha256": pilot.digest(Path(__file__)),
        "cases_sha256": pilot.digest(args.cases),
        "server_sha256": pilot.digest(args.server),
        "sample": "dev",
        "context": args.context,
        "threads": args.threads,
        "repeats": args.repeats,
        "timeout_s": args.timeout,
        "workload": WORKLOAD_TEMPLATE.format(context=args.context, threads=args.threads),
        "settings": dict(pilot.SETTINGS),
        "system_prompt": SYSTEM,
        "examples": [list(pair) for pair in EXAMPLES],
        "prompt_design_note": (
            "Authored solely from evaluation/metrics.py schema rules before running any "
            "model and without reading evaluation/data/dev.jsonl case text or labels."
        ),
        "no_grammar_or_postprocessing": True,
        "no_retries": True,
        "separate_checkpoint_reporting": True,
    }
    target = out / "preregistration.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing preregistration: {target}")
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target} (prompt_sha256={record['prompt_sha256']})")


def cmd_run(args):
    if not (1 <= args.context <= MAX_CONTEXT):
        raise ValueError(f"context must be within [1, {MAX_CONTEXT}], got {args.context}")
    if args.threads < 1 or args.repeats < 1 or args.timeout < 1:
        raise ValueError("threads, repeats, and timeout must be positive")
    if args.expected_sha256:
        verify_sha256(args.model, args.expected_sha256)

    # Configure original tools/pilot.py prompt variables without editing the file.
    pilot.SYSTEM = SYSTEM
    pilot.EXAMPLES = EXAMPLES

    # Wrap subprocess.Popen inside pilot to adjust -c from hardcoded 512 to args.context
    # while keeping every other flag and pilot.run() execution path intact.
    orig_popen = pilot.subprocess.Popen

    def patched_popen(cmd, *pargs, **kwargs):
        cmd_list = list(cmd)
        for idx, tok in enumerate(cmd_list[:-1]):
            if tok == "-c":
                cmd_list[idx + 1] = str(args.context)
                break
        return orig_popen(cmd_list, *pargs, **kwargs)

    pilot.subprocess.Popen = patched_popen
    pilot_args = argparse.Namespace(
        server=args.server,
        model=args.model,
        cases=args.cases,
        out=args.out,
        threads=args.threads,
        repeats=args.repeats,
        timeout=args.timeout,
        sample=args.sample,
        revision=args.revision,
    )
    try:
        pilot.run(pilot_args)
    finally:
        pilot.subprocess.Popen = orig_popen

    # Augment manifest with wrapper provenance, exact context, and normalized command.
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["command"] = normalize_cmd(manifest["command"])
    for idx, tok in enumerate(manifest["command"][:-1]):
        if tok == "-c":
            manifest["command"][idx + 1] = str(args.context)
            break
    manifest["context"] = args.context
    manifest["threads"] = args.threads
    manifest["workload"] = WORKLOAD_TEMPLATE.format(context=args.context, threads=args.threads)
    manifest["pilot_sha256"] = pilot.digest(Path(pilot.__file__))
    manifest["wrapper_sha256"] = pilot.digest(Path(__file__))
    manifest["prompt_sha256"] = prompt_hash()
    manifest["checkpoint_label"] = args.label
    if args.source_repo:
        manifest["source"] = {
            "repo": args.source_repo,
            "revision": args.source_revision,
            "file": args.source_file,
            "published_sha256": args.expected_sha256,
            "base_model": args.base_model,
            "base_revision": args.base_revision,
            "license": args.license,
            "license_url": args.license_url,
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def sanitize_manifest(manifest):
    clean = json.loads(json.dumps(manifest))
    if "command" in clean:
        clean["command"] = normalize_cmd(clean["command"])
    return clean


def privacy_scan(root):
    hits = []
    username = os.environ.get("USER", "")
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".gguf", ".sid", ".pt", ".ckpt", ".safetensors", ".log"):
            hits.append(f"forbidden extension: {path.relative_to(root)}")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in PRIVATE_PATTERNS:
            for match in pat.findall(text):
                hits.append(f"{path.relative_to(root)}: pattern {match!r}")
        if username and len(username) >= 3 and re.search(rf"\b{re.escape(username)}\b", text):
            hits.append(f"{path.relative_to(root)}: contains local username")
    return hits


def write_comparison_svg(out_path, qwen_rep, smol_rep):
    """Render a clean side-by-side diagnostic SVG comparing the two checkpoints.

    Explicitly marks checkpoints as separate un-paired screens (no retention CI).
    """
    q = qwen_rep["runs"][0]
    s = smol_rep["runs"][0]

    def esc(val):
        return (
            str(val)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    width, height = 760, 310
    metrics = [
        ("Supported accuracy (%)", s["supported"]["accuracy_pct"], q["supported"]["accuracy_pct"], 100.0, "#2f6b8a", "#10654c", f"{s['supported']['correct_calls']}/{s['supported']['n']}", f"{q['supported']['correct_calls']}/{q['supported']['n']}"),
        ("Unsupported abstentions (%)", 100.0 * s["unsupported"]["correct_abstentions"] / s["unsupported"]["n"], 100.0 * q["unsupported"]["correct_abstentions"] / q["unsupported"]["n"], 100.0, "#2f6b8a", "#10654c", f"{s['unsupported']['correct_abstentions']}/{s['unsupported']['n']}", f"{q['unsupported']['correct_abstentions']}/{q['unsupported']['n']}"),
        ("Wrong calls on unsupported (%)", 100.0 * s["unsupported"]["wrong_calls"] / s["unsupported"]["n"], 100.0 * q["unsupported"]["wrong_calls"] / q["unsupported"]["n"], 100.0, "#b04a2b", "#b04a2b", f"{s['unsupported']['wrong_calls']}/{s['unsupported']['n']}", f"{q['unsupported']['wrong_calls']}/{q['unsupported']['n']}"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Unpaired checkpoint screening comparison">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="ui-sans-serif,system-ui,sans-serif" font-size="16" font-weight="700" fill="#182026">Schema-10 Dev Screen: Separate Checkpoints (Unpaired Diagnostic)</text>',
        '<text x="24" y="50" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5" fill="#5c7080">Same preregistered prompt, -c 768, -t 2, temperature=0, no grammar. Not paired quantization retention evidence.</text>',
        '<line x1="24" y1="62" x2="736" y2="62" stroke="#dce4ec" stroke-width="1"/>',
    ]

    # Left panel: horizontal bar comparison (percentage scale 0..100)
    bar_x0 = 230
    bar_w = 430
    y = 92
    for pct in (0, 20, 40, 60, 80, 100):
        px = bar_x0 + (pct / 100.0) * bar_w
        stroke = "#ac5216" if pct == 80 else "#e6edf3"
        dash = ' stroke-dasharray="4 3"' if pct == 80 else ""
        lines.append(f'<line x1="{px:.1f}" y1="74" x2="{px:.1f}" y2="256" stroke="{stroke}" stroke-width="1"{dash}/>')
        lbl = "80% gate" if pct == 80 else f"{pct}%"
        fill = "#ac5216" if pct == 80 else "#5c7080"
        lines.append(f'<text x="{px:.1f}" y="272" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5" fill="{fill}">{lbl}</text>')

    for title, s_val, q_val, vmax, s_col, q_col, s_txt, q_txt in metrics:
        lines.append(f'<text x="24" y="{y + 18}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#182026">{esc(title)}</text>')
        sw = max(2.0, (s_val / vmax) * bar_w) if s_val > 0 else 0.0
        qw = max(2.0, (q_val / vmax) * bar_w) if q_val > 0 else 0.0
        lines.append(f'<rect x="{bar_x0}" y="{y}" width="{sw:.1f}" height="16" rx="2" fill="{s_col}"/>')
        lines.append(f'<text x="{bar_x0 + sw + 6:.1f}" y="{y + 12}" font-family="ui-monospace,monospace" font-size="10.5" fill="#182026">135M {s_txt} ({s_val:.1f}%)</text>')
        lines.append(f'<rect x="{bar_x0}" y="{y + 20}" width="{qw:.1f}" height="16" rx="2" fill="{q_col}" fill-opacity="0.88"/>')
        lines.append(f'<text x="{bar_x0 + qw + 6:.1f}" y="{y + 32}" font-family="ui-monospace,monospace" font-size="10.5" fill="#182026">0.5B {q_txt} ({q_val:.1f}%)</text>')
        y += 58

    lines.append(
        '<text x="24" y="295" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5" fill="#5c7080">'
        f'Median latency / peak RSS — SmolLM2-135M F16: {s["timing"]["latency_ms"]["median"]:.1f} ms / {s["peak_rss_kib"]:,} KiB'
        f'  ·  Qwen2.5-0.5B F16: {q["timing"]["latency_ms"]["median"]:.1f} ms / {q["peak_rss_kib"]:,} KiB</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cost_svg(out_path, qwen_rep, smol_rep):
    """Render latency and RSS comparison bar chart for both separate checkpoints."""
    q = qwen_rep["runs"][0]
    s = smol_rep["runs"][0]
    width, height = 760, 210
    max_lat = max(s["timing"]["latency_ms"]["p95"], q["timing"]["latency_ms"]["p95"], 1.0)
    max_rss = max(s["peak_rss_kib"], q["peak_rss_kib"], 1.0)
    panel_w = 270
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Laptop resource cost comparison">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="28" font-family="ui-sans-serif,system-ui,sans-serif" font-size="15.5" font-weight="700" fill="#182026">Laptop x86_64 Resource Cost (repeats=1, sequential CPU -t 2, -c 768)</text>',
        '<text x="24" y="46" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#5c7080">Development screening only; not Arduino UNO Q target-hardware evidence.</text>',
        '<text x="24" y="76" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#182026">Median / P95 latency (ms)</text>',
    ]
    # Latency panel (left)
    lx = 24
    for idx, (label, row, col) in enumerate([("SmolLM2-135M F16", s, "#2f6b8a"), ("Qwen2.5-0.5B F16", q, "#10654c")]):
        yy = 94 + idx * 46
        med = row["timing"]["latency_ms"]["median"]
        p95 = row["timing"]["latency_ms"]["p95"]
        lines.append(f'<text x="{lx}" y="{yy + 12}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#182026">{label}</text>')
        lines.append(f'<rect x="{lx}" y="{yy + 18}" width="{(p95/max_lat)*panel_w:.1f}" height="14" rx="2" fill="{col}" fill-opacity="0.3"/>')
        lines.append(f'<rect x="{lx}" y="{yy + 18}" width="{(med/max_lat)*panel_w:.1f}" height="14" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + (p95/max_lat)*panel_w + 6:.1f}" y="{yy + 29}" font-family="ui-monospace,monospace" font-size="10" fill="#182026">{med:.0f} / {p95:.0f} ms</text>')

    # RSS panel (right)
    rx = 410
    lines.append(f'<text x="{rx}" y="76" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#182026">Peak RSS (MiB) &amp; Model Size (MiB)</text>')
    for idx, (label, row, col) in enumerate([("SmolLM2-135M F16", s, "#2f6b8a"), ("Qwen2.5-0.5B F16", q, "#10654c")]):
        yy = 94 + idx * 46
        rss_mib = row["peak_rss_kib"] / 1024.0
        size_mib = row["model_bytes"] / (1024.0 * 1024.0)
        lines.append(f'<text x="{rx}" y="{yy + 12}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#182026">{label} ({size_mib:.1f} MiB file)</text>')
        lines.append(f'<rect x="{rx}" y="{yy + 18}" width="{(row["peak_rss_kib"]/max_rss)*panel_w:.1f}" height="14" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{rx + (row["peak_rss_kib"]/max_rss)*panel_w + 6:.1f}" y="{yy + 29}" font-family="ui-monospace,monospace" font-size="10" fill="#182026">{rss_mib:.1f} MiB</text>')

    lines.append('<text x="24" y="196" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5" fill="#5c7080">Solid latency bar = median; translucent extension = P95 (nearest-rank). Peak RSS measured via isolated RUSAGE_CHILDREN.</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_package(args):
    out = args.out
    runs_out = out / "runs"
    runs_out.mkdir(parents=True, exist_ok=True)

    run_specs = [
        ("screen-smollm2-135m-f16", args.smol_dir, "eval-smollm2-135m-f16"),
        ("screen-qwen25-0.5b-f16", args.qwen_dir, "eval-qwen25-0.5b-f16"),
    ]
    reports = {}
    manifests = {}
    for run_id, src_dir, eval_name in run_specs:
        dest = runs_out / run_id
        dest.mkdir(parents=True, exist_ok=True)
        src_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        clean_manifest = sanitize_manifest(src_manifest)
        (dest / "manifest.json").write_text(json.dumps(clean_manifest, indent=2) + "\n", encoding="utf-8")
        raw_dest = dest / "raw.jsonl"
        shutil.copyfile(src_dir / "raw.jsonl", raw_dest)
        raw_sha = pilot.digest(raw_dest)
        if raw_sha != clean_manifest["raw_sha256"]:
            raise ValueError(f"{run_id}: raw_sha256 mismatch after copy")
        manifests[run_id] = clean_manifest

        eval_dir = out / eval_name
        cmd = [
            sys.executable,
            "evaluation/report.py",
            "--cases",
            str(args.cases),
            "--reference",
            run_id,
            "--run",
            run_id,
            args.device,
            str(clean_manifest["model_bytes"]),
            str(clean_manifest["peak_rss_kib"]),
            str(raw_dest.resolve().relative_to(REPO_ROOT)),
            "--out",
            str(eval_dir),
            "--workload",
            clean_manifest["workload"],
            "--threshold",
            "80",
            "--sample",
            "dev",
        ]
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        reports[run_id] = json.loads((eval_dir / "report.json").read_text(encoding="utf-8"))

    # Separate unpaired diagnostic SVGs.
    write_comparison_svg(
        out / "checkpoint-comparison.svg",
        reports["screen-qwen25-0.5b-f16"],
        reports["screen-smollm2-135m-f16"],
    )
    write_cost_svg(
        out / "resource-cost.svg",
        reports["screen-qwen25-0.5b-f16"],
        reports["screen-smollm2-135m-f16"],
    )

    # Alignment checks across the two runs (prompt/settings/cases/server/pilot must match).
    sm = manifests["screen-smollm2-135m-f16"]
    qm = manifests["screen-qwen25-0.5b-f16"]
    aligned_keys = [
        "sample",
        "cases_sha256",
        "runner_sha256",
        "pilot_sha256",
        "wrapper_sha256",
        "server_sha256",
        "prompt_sha256",
        "settings",
        "system_prompt",
        "examples",
        "context",
        "threads",
        "repeats",
        "timeout_s",
        "machine",
        "os",
        "workload",
    ]
    alignment = {k: (sm.get(k) == qm.get(k)) for k in aligned_keys}
    if not all(alignment.values()):
        mismatched = [k for k, v in alignment.items() if not v]
        raise ValueError(f"Protocol alignment mismatch: {mismatched}")

    summary = {
        "schema": "shrinkitdown.baseline_v2.summary.v1",
        "paired_quantization_retention": False,
        "note": (
            "Separate checkpoint screening runs evaluated independently via evaluation/report.py. "
            "Distinct checkpoints are excluded from paired quantization retention evidence."
        ),
        "alignment_checks": alignment,
        "runs": {
            rid: {
                "model_bytes": manifests[rid]["model_bytes"],
                "model_sha256": manifests[rid]["model_sha256"],
                "peak_rss_kib": manifests[rid]["peak_rss_kib"],
                "load_ms": manifests[rid]["load_ms"],
                "raw_sha256": manifests[rid]["raw_sha256"],
                "source": manifests[rid].get("source"),
                "warmup_status": manifests[rid]["warmup"]["status"],
                "warmup_tokens": manifests[rid]["warmup"]["tokens"],
                "supported": reports[rid]["runs"][0]["supported"],
                "unsupported": reports[rid]["runs"][0]["unsupported"],
                "overall_successes": reports[rid]["runs"][0]["successes"],
                "cases": reports[rid]["runs"][0]["cases"],
                "accuracy_pct": reports[rid]["runs"][0]["accuracy_pct"],
                "accuracy_gate": reports[rid]["runs"][0]["accuracy_gate"],
                "pareto": reports[rid]["runs"][0]["pareto"],
                "outcome_counts": reports[rid]["runs"][0]["outcome_counts"],
                "first_trial_generated_tokens": reports[rid]["runs"][0]["first_trial_generated_tokens"],
                "first_trial_tokens_per_success": reports[rid]["runs"][0]["first_trial_tokens_per_success"],
                "timing": reports[rid]["runs"][0]["timing"],
            }
            for rid in ("screen-smollm2-135m-f16", "screen-qwen25-0.5b-f16")
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Privacy scan before writing SHA256SUMS.
    hits = privacy_scan(out)
    if hits:
        raise ValueError("Privacy scan failed:\n  " + "\n  ".join(hits))
    print("privacy scan: clean")

    # Write SHA256SUMS covering every file under out except SHA256SUMS itself.
    sums = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rel = path.relative_to(out).as_posix()
            sums.append(f"{pilot.digest(path)}  {rel}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"wrote {out / 'SHA256SUMS'} ({len(sums)} files)")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preregister", help="Freeze the explicit-schema prompt before running")
    pre.add_argument("--server", type=Path, required=True)
    pre.add_argument("--cases", type=Path, required=True)
    pre.add_argument("--out", type=Path, required=True)
    pre.add_argument("--context", type=int, default=768)
    pre.add_argument("--threads", type=int, default=2)
    pre.add_argument("--repeats", type=int, default=1)
    pre.add_argument("--timeout", type=int, default=90)

    rn = sub.add_parser("run", help="Run one checkpoint sequentially via tools/pilot.py")
    rn.add_argument("--server", type=Path, required=True)
    rn.add_argument("--model", type=Path, required=True)
    rn.add_argument("--cases", type=Path, required=True)
    rn.add_argument("--out", type=Path, required=True)
    rn.add_argument("--label", required=True)
    rn.add_argument("--revision", required=True)
    rn.add_argument("--expected-sha256", default="")
    rn.add_argument("--context", type=int, default=768)
    rn.add_argument("--threads", type=int, default=2)
    rn.add_argument("--repeats", type=int, default=1)
    rn.add_argument("--timeout", type=int, default=90)
    rn.add_argument("--sample", choices=("dev", "test", "calibration"), default="dev")
    rn.add_argument("--source-repo", default="")
    rn.add_argument("--source-revision", default="")
    rn.add_argument("--source-file", default="")
    rn.add_argument("--base-model", default="")
    rn.add_argument("--base-revision", default="")
    rn.add_argument("--license", default="")
    rn.add_argument("--license-url", default="")

    pkg = sub.add_parser("package", help="Sanitize, run strict evaluation/report.py, render SVGs, hash")
    pkg.add_argument("--cases", type=Path, required=True)
    pkg.add_argument("--smol-dir", type=Path, required=True)
    pkg.add_argument("--qwen-dir", type=Path, required=True)
    pkg.add_argument("--out", type=Path, required=True)
    pkg.add_argument("--device", default="laptop-x86_64-dev")
    return p


def main():
    args = build_parser().parse_args()
    if args.command == "preregister":
        cmd_preregister(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "package":
        cmd_package(args)


if __name__ == "__main__":
    main()
