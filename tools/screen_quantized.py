#!/usr/bin/env python3
"""Run and package the paired SmolLM2-135M schema-10 quantization cohort (dev).

Reuses unmodified tools/screen_baseline.py (and through it tools/pilot.py)
with the frozen prompt and settings recorded in
reports/baseline-v2/preregistration.json. Each GGUF runs sequentially in its
own isolated Python subprocess so RUSAGE_CHILDREN peak RSS is isolated per
variant. Scoring uses unmodified evaluation/report.py with F16 as the
same-device reference inside this four-run cohort.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import pilot, screen_baseline  # noqa: E402

PREREG_PATH = REPO_ROOT / "reports/baseline-v2/preregistration.json"
CALIBRATION_TXT = REPO_ROOT / "evaluation/data/calibration.txt"
QUANTIZE_SH = REPO_ROOT / "tools/quantize.sh"
IMATRIX_PATH = (REPO_ROOT / ".local/models/q4cal.gguf").resolve().with_name("importance.gguf")

EXPECTED_CALIBRATION_SHA256 = "d90b876b8d648f3705d8cd2fcb1859bcde85f493032c2231822206efe2a8985b"
EXPECTED_IMATRIX_SHA256 = "504328b2e29a1678c6644bd04410426392a4edb61c0d1c71aeeb6870d5ec6e5f"

VARIANTS = [
    {
        "key": "f16",
        "run_id": "quantized-v2-f16",
        "display": "F16",
        "label": "SmolLM2-135M-Instruct F16 (cohort reference)",
        "model": ".local/models/f16.gguf",
        "sha256": "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57",
        "quant_method": "F16 (unquantized local baseline)",
        "imatrix": False,
        "color": "#1f4e5f",
    },
    {
        "key": "q8",
        "run_id": "quantized-v2-q8",
        "display": "Q8_0",
        "label": "SmolLM2-135M-Instruct Q8_0 (pure)",
        "model": ".local/models/q8.gguf",
        "sha256": "b40f949f344303671dabddbc1b8907acf8d14f2dcb94c4d645b3eefdc33dcc21",
        "quant_method": "llama-quantize --pure Q8_0 (2 threads) from f16.gguf",
        "imatrix": False,
        "color": "#2f6b8a",
    },
    {
        "key": "q4",
        "run_id": "quantized-v2-q4",
        "display": "Q4_0",
        "label": "SmolLM2-135M-Instruct Q4_0 (pure)",
        "model": ".local/models/q4.gguf",
        "sha256": "2439c879e822c9326d9702d8d620e7397b6dd10b3ea2dc8f1a555a0ff1fd9e58",
        "quant_method": "llama-quantize --pure Q4_0 (2 threads) from f16.gguf",
        "imatrix": False,
        "color": "#b07d2b",
    },
    {
        "key": "q4cal",
        "run_id": "quantized-v2-q4cal",
        "display": "Q4_0+cal",
        "label": "SmolLM2-135M-Instruct Q4_0 (pure, imatrix calibrated)",
        "model": ".local/models/q4cal.gguf",
        "sha256": "2007fb087a64d88db999346b31572905920ebacdf02b8c0fb7c11e87863771fc",
        "quant_method": "llama-quantize --pure --imatrix importance.gguf Q4_0 (2 threads) from f16.gguf",
        "imatrix": True,
        "color": "#10654c",
    },
]

def timing_metadata(training_detected):
    observation = ("A trainer process was present at cohort start." if training_detected else
                   "Concurrent training was not confirmed at cohort start.")
    return {
        "timing_comparability": ("non_comparative_concurrent_training" if training_detected
                                 else "non_comparative_single_trial"),
        "timing_disclosure": observation + " One trial per case cannot establish comparative performance.",
    }


EXTRA_PRIVATE_PATTERNS = [
    re.compile(r"/run/user/\d+"),
    re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"),
]


def load_prereg(path=PREREG_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_prereg_alignment(prereg, server, cases):
    checks = {
        "prompt_sha256": screen_baseline.prompt_hash() == prereg["prompt_sha256"],
        "system_prompt": screen_baseline.SYSTEM == prereg["system_prompt"],
        "examples": [list(p) for p in screen_baseline.EXAMPLES] == prereg["examples"],
        "settings": dict(pilot.SETTINGS) == prereg["settings"],
        "pilot_sha256": pilot.digest(Path(pilot.__file__)) == prereg["pilot_sha256"],
        "wrapper_sha256": pilot.digest(Path(screen_baseline.__file__)) == prereg["wrapper_sha256"],
        "cases_sha256": pilot.digest(cases) == prereg["cases_sha256"],
        "server_sha256": pilot.digest(server) == prereg["server_sha256"],
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Frozen preregistration mismatch: {failed}")
    return checks


def read_loadavg():
    try:
        parts = Path("/proc/loadavg").read_text(encoding="utf-8").split()
        return {"1m": float(parts[0]), "5m": float(parts[1]), "15m": float(parts[2])}
    except OSError:
        return None


def detect_concurrent_training():
    try:
        out = subprocess.check_output(["pgrep", "-x", "sid-train"], text=True, stderr=subprocess.DEVNULL)
        return len([line for line in out.splitlines() if line.strip()]) > 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def cmd_run(args):
    prereg = load_prereg(args.prereg)
    verify_prereg_alignment(prereg, args.server, args.cases)

    if args.context != prereg["context"] or args.threads != prereg["threads"] or args.repeats != prereg["repeats"]:
        raise ValueError(
            "Run settings must match preregistration: "
            f"context={prereg['context']}, threads={prereg['threads']}, repeats={prereg['repeats']}"
        )

    # Verify all four pinned GGUFs before starting any inference process.
    for v in VARIANTS:
        model_path = REPO_ROOT / v["model"]
        screen_baseline.verify_sha256(model_path, v["sha256"])

    env_before = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "loadavg": read_loadavg(),
        "concurrent_sid_train_detected": detect_concurrent_training(),
        "cpu_count": os.cpu_count(),
    }

    for v in VARIANTS:
        out_dir = args.runs_root / v["run_id"]
        if out_dir.exists():
            raise FileExistsError(f"Refusing to reuse existing run directory: {out_dir}")
        cmd = [
            sys.executable,
            str(Path(screen_baseline.__file__).relative_to(REPO_ROOT)),
            "run",
            "--server",
            str(args.server.resolve().relative_to(REPO_ROOT)),
            "--model",
            v["model"],
            "--cases",
            str(args.cases.resolve().relative_to(REPO_ROOT)),
            "--out",
            str(out_dir.resolve().relative_to(REPO_ROOT)),
            "--label",
            v["label"],
            "--revision",
            args.revision,
            "--expected-sha256",
            v["sha256"],
            "--context",
            str(args.context),
            "--threads",
            str(args.threads),
            "--repeats",
            str(args.repeats),
            "--timeout",
            str(args.timeout),
            "--sample",
            "dev",
        ]
        print(f"=== Running {v['run_id']} ({v['display']}) ===", flush=True)
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)

        # Record quantization metadata and environment snapshot inside this run's manifest.
        manifest_path = out_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["variant"] = v["key"]
        manifest["quant_method"] = v["quant_method"]
        manifest["imatrix_calibrated"] = v["imatrix"]
        manifest["model_path_rel"] = v["model"]
        manifest.update(timing_metadata(env_before["concurrent_sid_train_detected"]))
        manifest["quantized_wrapper_sha256"] = pilot.digest(Path(__file__))
        manifest["concurrent_sid_train_at_cohort_start"] = env_before["concurrent_sid_train_detected"]
        manifest["cohort_loadavg_before"] = env_before["loadavg"]
        manifest["cpu_count"] = env_before["cpu_count"]
        manifest["preregistration_prompt_sha256"] = prereg["prompt_sha256"]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    env_after = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "loadavg": read_loadavg(),
        "concurrent_sid_train_detected": detect_concurrent_training(),
    }
    print(f"completed cohort runs: {[v['run_id'] for v in VARIANTS]}")
    print(f"env_before={env_before}")
    print(f"env_after={env_after}")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_f16_to_baseline(f16_raw_path, baseline_raw_path):
    cur = {row["id"]: row for row in load_jsonl(f16_raw_path)}
    base = {row["id"]: row for row in load_jsonl(baseline_raw_path)}
    ids = sorted(set(cur) | set(base))
    diffs = []
    exact_text = 0
    exact_tokens = 0
    exact_status = 0
    exact_prompt_n = 0
    for cid in ids:
        a = cur.get(cid)
        b = base.get(cid)
        if a is None or b is None:
            diffs.append({"id": cid, "issue": "missing_case"})
            continue
        r_eq = a.get("response") == b.get("response")
        t_eq = a.get("tokens") == b.get("tokens")
        s_eq = a.get("status") == b.get("status")
        p_eq = a.get("timings", {}).get("prompt_n") == b.get("timings", {}).get("prompt_n")
        exact_text += int(r_eq)
        exact_tokens += int(t_eq)
        exact_status += int(s_eq)
        exact_prompt_n += int(p_eq)
        if not (r_eq and t_eq and s_eq and p_eq):
            diffs.append(
                {
                    "id": cid,
                    "baseline_response": b.get("response"),
                    "current_response": a.get("response"),
                    "baseline_tokens": b.get("tokens"),
                    "current_tokens": a.get("tokens"),
                    "baseline_status": b.get("status"),
                    "current_status": a.get("status"),
                    "baseline_prompt_n": b.get("timings", {}).get("prompt_n"),
                    "current_prompt_n": a.get("timings", {}).get("prompt_n"),
                }
            )
    return {
        "n_cases": len(ids),
        "exact_response_matches": exact_text,
        "exact_token_count_matches": exact_tokens,
        "exact_status_matches": exact_status,
        "exact_prompt_n_matches": exact_prompt_n,
        "all_exact_match": len(diffs) == 0,
        "diffs": diffs,
    }


def esc(val):
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_accuracy_abstention_svg(out_path, runs_by_id):
    width, height = 820, 355
    x0, w = 135, 480
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="SmolLM2-135M quantization accuracy and abstention">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="28" font-family="ui-sans-serif,system-ui,sans-serif" font-size="16" font-weight="700" fill="#182026">SmolLM2-135M Schema-10 Dev Cohort: Accuracy &amp; Abstention</text>',
        '<text x="24" y="48" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#5c7080">Same-device laptop dev (n=12 supported, n=4 unsupported, repeats=1, -c 768, -t 2, temp=0, no grammar).</text>',
        f'<line x1="24" y1="59" x2="{width - 24}" y2="59" stroke="#dce4ec" stroke-width="1"/>',
    ]

    # Grid lines 0..100%
    for pct in (0, 20, 40, 60, 80, 100):
        px = x0 + (pct / 100.0) * w
        is_gate = pct == 80
        dash = ' stroke-dasharray="4 3"' if is_gate else ""
        lines.append(
            f'<line x1="{px:.1f}" y1="74" x2="{px:.1f}" y2="292" '
            f'stroke="{"#ac5216" if is_gate else "#e6edf3"}" stroke-width="1"'
            f'{dash}/>'
        )
        lines.append(
            f'<text x="{px:.1f}" y="308" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="10.5" fill="{"#ac5216" if is_gate else "#5c7080"}">{"80% gate" if is_gate else f"{pct}%"}</text>'
        )

    y = 84
    for v in VARIANTS:
        r = runs_by_id[v["run_id"]]
        sup = r["supported"]
        uns = r["unsupported"]
        sup_pct = sup["accuracy_pct"]
        abs_pct = 100.0 * uns["correct_abstentions"] / uns["n"]
        wrong_pct = 100.0 * uns["wrong_calls"] / uns["n"]
        lines.append(f'<text x="24" y="{y + 21}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12.5" font-weight="700" fill="#182026">{esc(v["display"])}</text>')
        status = "Reference" if v["key"] == "f16" else ("Eligible" if r["accuracy_gate"] == "qualified" else "Ineligible")
        lines.append(f'<text x="24" y="{y + 35}" font-family="ui-monospace,monospace" font-size="9.5" fill="#5c7080">{status}</text>')

        rows = [
            (sup_pct, v["color"], f"Supported {sup['correct_calls']}/{sup['n']} ({sup_pct:.1f}%)"),
            (abs_pct, "#3b82a6", f"Abstain {uns['correct_abstentions']}/{uns['n']} ({abs_pct:.0f}%)"),
            (wrong_pct, "#b04a2b", f"Wrong call {uns['wrong_calls']}/{uns['n']} ({wrong_pct:.0f}%)"),
        ]
        for idx, (val, col, txt) in enumerate(rows):
            ry = y + idx * 14
            bw = max(2.0, (val / 100.0) * w) if val > 0 else 0.0
            if bw > 0:
                lines.append(f'<rect x="{x0}" y="{ry}" width="{bw:.1f}" height="10" rx="2" fill="{col}" fill-opacity="{1.0 if idx == 0 else 0.82}"/>')
            tx = x0 + bw + 6
            lines.append(f'<text x="{tx:.1f}" y="{ry + 9}" font-family="ui-monospace,monospace" font-size="9.5" fill="#182026">{esc(txt)}</text>')
        y += 54

    # Legend + disclosure
    lines.append(
        '<text x="24" y="329" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.2" fill="#5c7080">'
        'Bars: top = supported accuracy (80% milestone dashed), middle = correct abstentions on unsupported, bottom = wrong calls on unsupported.'
        '</text>'
    )
    lines.append(
        '<text x="24" y="344" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.2" fill="#8f3f1b">'
        'Safety disclosure: any wrong call on unsupported requests is a bar to real actuation. Single-trial timings omitted.'
        '</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_retention_and_tokens_svg(out_path, runs_by_id):
    width, height = 830, 290
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Paired supported loss and token cost">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="28" font-family="ui-sans-serif,system-ui,sans-serif" font-size="16" font-weight="700" fill="#182026">Paired Supported Loss vs F16 &amp; Token Cost</text>',
        '<text x="24" y="47" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#5c7080">Same-device paired intervals on supported requests (n=12; positive loss = worse than F16). Right: generated tokens (trial 1).</text>',
        f'<line x1="24" y1="58" x2="{width - 24}" y2="58" stroke="#dce4ec" stroke-width="1"/>',
    ]

    # Left panel: paired loss (pp) with 95% CI
    lines.append('<text x="24" y="80" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#182026">Supported loss vs F16 (pp, 95% paired CI)</text>')
    paired_vars = [v for v in VARIANTS if v["key"] != "f16"]
    lo_min, hi_max = -15.0, 15.0
    for v in paired_vars:
        p = runs_by_id[v["run_id"]]["paired_vs_reference"]
        if p and p["loss_interval_95_pp"]:
            lo_min = min(lo_min, p["loss_interval_95_pp"][0])
            hi_max = max(hi_max, p["loss_interval_95_pp"][1])
    span = max(hi_max - lo_min, 10.0)
    lo_min -= 5.0
    hi_max += 5.0
    span = hi_max - lo_min

    lx0, lw = 100, 260

    def map_x(val):
        return lx0 + ((val - lo_min) / span) * lw

    # Zero and +5pp lines
    for tick in range(int(lo_min // 10) * 10, int(hi_max) + 1, 10):
        if lo_min <= tick <= hi_max:
            px = map_x(tick)
            lines.append(f'<line x1="{px:.1f}" y1="92" x2="{px:.1f}" y2="230" stroke="#e6edf3" stroke-width="1"/>')
            lines.append(f'<text x="{px:.1f}" y="246" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif" font-size="9.5" fill="#5c7080">{tick}</text>')
    px0 = map_x(0.0)
    px5 = map_x(5.0)
    lines.append(f'<line x1="{px0:.1f}" y1="92" x2="{px0:.1f}" y2="230" stroke="#5c7080" stroke-width="1"/>')
    lines.append(f'<line x1="{px5:.1f}" y1="92" x2="{px5:.1f}" y2="230" stroke="#ac5216" stroke-width="1.2" stroke-dasharray="4 3"/>')
    lines.append(f'<text x="{px5:.1f}" y="89" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif" font-size="8.8" fill="#ac5216">+5 pp limit</text>')

    for idx, v in enumerate(paired_vars):
        p = runs_by_id[v["run_id"]]["paired_vs_reference"]
        yy = 122 + idx * 42
        lines.append(f'<text x="24" y="{yy + 4}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5" font-weight="600" fill="#182026">{esc(v["display"])}</text>')
        if p and p["loss_interval_95_pp"] is not None:
            lo, hi = p["loss_interval_95_pp"]
            pt = p["loss_pp"]
            xlo, xhi, xpt = map_x(lo), map_x(hi), map_x(pt)
            lines.append(f'<line x1="{xlo:.1f}" y1="{yy}" x2="{xhi:.1f}" y2="{yy}" stroke="{v["color"]}" stroke-width="2.5"/>')
            lines.append(f'<line x1="{xlo:.1f}" y1="{yy - 5}" x2="{xlo:.1f}" y2="{yy + 5}" stroke="{v["color"]}" stroke-width="2"/>')
            lines.append(f'<line x1="{xhi:.1f}" y1="{yy - 5}" x2="{xhi:.1f}" y2="{yy + 5}" stroke="{v["color"]}" stroke-width="2"/>')
            lines.append(f'<circle cx="{xpt:.1f}" cy="{yy}" r="4.5" fill="{v["color"]}"/>')
            lines.append(f'<text x="{lx0}" y="{yy + 18}" font-family="ui-monospace,monospace" font-size="9.2" fill="#5c7080">{pt:+.2f} pp [{lo:.2f}, {hi:.2f}] · {esc(p["retention_evidence"])}</text>')

    # Right panel: generated tokens (total & per success)
    rx0, rw = 480, 200
    lines.append('<text x="415" y="80" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#182026">First-trial generated tokens</text>')
    max_tok = max(runs_by_id[v["run_id"]]["first_trial_generated_tokens"] for v in VARIANTS)
    max_tok = max(max_tok, 1)
    for idx, v in enumerate(VARIANTS):
        r = runs_by_id[v["run_id"]]
        yy = 104 + idx * 34
        toks = r["first_trial_generated_tokens"]
        tps = r["first_trial_tokens_per_success"]
        bw = (toks / max_tok) * rw
        tps_lbl = f"{tps:.2f}/ok" if tps is not None else "n/a"
        lines.append(f'<text x="415" y="{yy + 13}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" font-weight="600" fill="#182026">{esc(v["display"])}</text>')
        lines.append(f'<rect x="{rx0}" y="{yy + 2}" width="{bw:.1f}" height="15" rx="2" fill="{v["color"]}"/>')
        lines.append(f'<text x="{rx0 + bw + 6:.1f}" y="{yy + 13}" font-family="ui-monospace,monospace" font-size="9.5" fill="#182026">{toks} ({tps_lbl})</text>')

    lines.append(
        '<text x="24" y="274" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.2" fill="#5c7080">'
        'Small dev sample (n=12 supported) yields wide paired CIs; inconclusive intervals must not be read as equivalence or retention proof.'
        '</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_memory_footprint_svg(out_path, runs_by_id):
    width, height = 840, 235
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Model file size and peak RSS">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="28" font-family="ui-sans-serif,system-ui,sans-serif" font-size="16" font-weight="700" fill="#182026">SmolLM2-135M Memory Footprint (Isolated Process per GGUF)</text>',
        '<text x="24" y="47" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11" fill="#5c7080">Laptop x86_64 dev, -c 768, -t 2. Peak RSS measured via RUSAGE_CHILDREN in a separate subprocess per model.</text>',
        f'<line x1="24" y1="58" x2="{width - 24}" y2="58" stroke="#dce4ec" stroke-width="1"/>',
    ]
    max_mib = max(
        max(runs_by_id[v["run_id"]]["model_bytes"] / 2**20, (runs_by_id[v["run_id"]]["peak_rss_kib"] or 0) / 1024.0)
        for v in VARIANTS
    )
    x0, w = 115, 480
    y = 78
    for v in VARIANTS:
        r = runs_by_id[v["run_id"]]
        size_mib = r["model_bytes"] / 2**20
        rss_mib = (r["peak_rss_kib"] or 0) / 1024.0
        sw = (size_mib / max_mib) * w
        rw = (rss_mib / max_mib) * w
        lines.append(f'<text x="24" y="{y + 17}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5" font-weight="700" fill="#182026">{esc(v["display"])}</text>')
        lines.append(f'<rect x="{x0}" y="{y}" width="{sw:.1f}" height="12" rx="2" fill="{v["color"]}" fill-opacity="0.5"/>')
        lines.append(f'<text x="{x0 + sw + 6:.1f}" y="{y + 10}" font-family="ui-monospace,monospace" font-size="9.5" fill="#182026">{size_mib:.1f} MiB file ({r["model_bytes"]:,} B)</text>')
        lines.append(f'<rect x="{x0}" y="{y + 14}" width="{rw:.1f}" height="12" rx="2" fill="{v["color"]}"/>')
        lines.append(f'<text x="{x0 + rw + 6:.1f}" y="{y + 24}" font-family="ui-monospace,monospace" font-size="9.5" fill="#182026">{rss_mib:.1f} MiB RSS ({r["peak_rss_kib"]:,} KiB)</text>')
        y += 35

    lines.append(
        '<text x="24" y="222" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.2" fill="#5c7080">'
        'Light bar = GGUF file size; solid bar = isolated peak RSS. Development laptop memory only; not Arduino UNO Q target evidence.'
        '</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def privacy_scan(root):
    hits = list(screen_baseline.privacy_scan(root))
    hostname = socket.gethostname()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in EXTRA_PRIVATE_PATTERNS:
            for match in pat.findall(text):
                if match != "127.0.0.1":
                    hits.append(f"{path.relative_to(root)}: pattern {match!r}")
        if hostname and len(hostname) >= 4 and hostname.lower() not in ("localhost", "ubuntu", "linux"):
            if re.search(rf"\b{re.escape(hostname)}\b", text, re.IGNORECASE):
                hits.append(f"{path.relative_to(root)}: contains hostname")
    return hits


def compare_saved_reference(root, current_raw, current_manifest):
    directory = root / "runs/screen-smollm2-135m-f16"
    if not directory.exists():
        return {"available": False}
    raw = directory / "raw.jsonl"
    baseline = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if pilot.digest(raw) != baseline["raw_sha256"]:
        raise ValueError("Prior F16 raw output hash mismatch")
    comparison = compare_f16_to_baseline(current_raw, raw)
    for field in ("raw_sha256", "model_sha256"):
        comparison["baseline_" + field] = baseline[field]
        comparison["current_" + field] = current_manifest[field]
    comparison["model_sha256_match"] = baseline["model_sha256"] == current_manifest["model_sha256"]
    return comparison


def cmd_package(args):
    prereg = load_prereg(args.prereg)
    out = args.out.resolve()
    if not out.is_relative_to(REPO_ROOT) or not args.cases.resolve().is_relative_to(REPO_ROOT):
        raise ValueError("Keep package output and cases inside the repository to record relative paths")
    runs_out = out / "runs"
    runs_out.mkdir(parents=True, exist_ok=True)

    manifests = {}
    raw_dests = {}
    for v in VARIANTS:
        rid = v["run_id"]
        src_dir = args.runs_root / rid
        dest = runs_out / rid
        dest.mkdir(parents=True, exist_ok=True)
        src_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        if (src_manifest["run_id"] != rid or src_manifest["model_sha256"] != v["sha256"]
                or src_manifest["state"] != "completed" or src_manifest["cases_sha256"] != pilot.digest(args.cases)):
            raise ValueError(f"{rid}: invalid run, model or case provenance")
        clean_manifest = screen_baseline.sanitize_manifest(src_manifest)
        (dest / "manifest.json").write_text(json.dumps(clean_manifest, indent=2) + "\n", encoding="utf-8")
        raw_dest = dest / "raw.jsonl"
        shutil.copyfile(src_dir / "raw.jsonl", raw_dest)
        raw_sha = pilot.digest(raw_dest)
        if raw_sha != clean_manifest["raw_sha256"]:
            raise ValueError(f"{rid}: raw_sha256 mismatch after copy")
        manifests[rid] = clean_manifest
        raw_dests[rid] = raw_dest

    # Protocol alignment across all four runs AND against preregistration.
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
    ref_m = manifests[VARIANTS[0]["run_id"]]
    alignment = {
        k: all(manifests[v["run_id"]].get(k) == ref_m.get(k) for v in VARIANTS)
        for k in aligned_keys
    }
    prereg_checks = {
        k: ref_m.get(k) == prereg.get(k)
        for k in (
            "sample",
            "cases_sha256",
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
            "workload",
        )
    }
    if not all(alignment.values()):
        raise ValueError(f"Cohort alignment mismatch: {[k for k, ok in alignment.items() if not ok]}")
    if not all(prereg_checks.values()):
        raise ValueError(f"Preregistration mismatch: {[k for k, ok in prereg_checks.items() if not ok]}")

    # Verify strict scoring via unmodified evaluation/report.py with F16 reference same-device.
    eval_dir = out / "evaluation"
    cmd = [
        sys.executable,
        "evaluation/report.py",
        "--cases",
        str(args.cases.resolve().relative_to(REPO_ROOT)),
        "--reference",
        VARIANTS[0]["run_id"],
        "--out",
        str(eval_dir.resolve().relative_to(REPO_ROOT)),
        "--workload",
        ref_m["workload"],
        "--threshold",
        "80",
        "--sample",
        "dev",
    ]
    for v in VARIANTS:
        rid = v["run_id"]
        m = manifests[rid]
        cmd.extend(
            [
                "--run",
                rid,
                args.device,
                str(m["model_bytes"]),
                str(m["peak_rss_kib"]),
                str(raw_dests[rid].resolve().relative_to(REPO_ROOT)),
            ]
        )
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    report = json.loads((eval_dir / "report.json").read_text(encoding="utf-8"))
    runs_by_id = {r["id"]: r for r in report["runs"]}

    # The separate checkpoint screen is optional. The paired F16 run above is required.
    f16_vs_baseline = compare_saved_reference(
        args.prereg.parent, raw_dests[VARIANTS[0]["run_id"]], ref_m
    )

    # Collect per-variant failure details (raw response, tokens, outcome, status).
    failures_by_run = {}
    prompt_n_ranges = {}
    for v in VARIANTS:
        rid = v["run_id"]
        rows = {row["id"]: row for row in load_jsonl(raw_dests[rid])}
        pns = [row["timings"]["prompt_n"] for row in rows.values() if "timings" in row and "prompt_n" in row["timings"]]
        prompt_n_ranges[rid] = [min(pns), max(pns)] if pns else None
        outcomes = runs_by_id[rid]["case_outcomes"]
        failures = []
        for cid in sorted(outcomes):
            oc = outcomes[cid]
            if oc not in ("correct_call", "correct_abstention"):
                row = rows[cid]
                failures.append(
                    {
                        "id": cid,
                        "outcome": oc,
                        "status": row.get("status"),
                        "tokens": row.get("tokens"),
                        "response": row.get("response"),
                    }
                )
        failures_by_run[rid] = failures

    # Render offline SVGs focused on accuracy/abstention, paired retention/tokens, and memory footprint.
    write_accuracy_abstention_svg(out / "accuracy-abstention.svg", runs_by_id)
    write_retention_and_tokens_svg(out / "retention-and-tokens.svg", runs_by_id)
    write_memory_footprint_svg(out / "memory-footprint.svg", runs_by_id)

    # Verify calibration / imatrix provenance digests read-only.
    cal_sha = pilot.digest(CALIBRATION_TXT) if CALIBRATION_TXT.exists() else None
    imatrix_sha = pilot.digest(IMATRIX_PATH) if IMATRIX_PATH.exists() else None

    summary = {
        "schema": "shrinkitdown.quantized_v2.summary.v1",
        "device": args.device,
        "sample": "dev",
        "paired_quantization_retention_cohort": True,
        "reference": VARIANTS[0]["run_id"],
        "workload": ref_m["workload"],
        **timing_metadata(ref_m.get("concurrent_sid_train_at_cohort_start")),
        "preregistration_path": args.prereg.name,
        "preregistration_prompt_sha256": prereg["prompt_sha256"],
        "preregistration_checks": prereg_checks,
        "cohort_alignment_checks": alignment,
        "provenance": {
            "quantize_script_sha256": pilot.digest(QUANTIZE_SH),
            "calibration_txt_sha256": cal_sha,
            "calibration_txt_matches_variants_manifest": cal_sha == EXPECTED_CALIBRATION_SHA256,
            "imatrix_sha256": imatrix_sha,
            "imatrix_matches_variants_manifest": imatrix_sha == EXPECTED_IMATRIX_SHA256,
            "pilot_sha256": ref_m["pilot_sha256"],
            "wrapper_sha256": ref_m["wrapper_sha256"],
            "quantized_wrapper_sha256": ref_m.get("quantized_wrapper_sha256"),
            "packaging_script_sha256": pilot.digest(Path(__file__)),
            "server_sha256": ref_m["server_sha256"],
            "cases_sha256": ref_m["cases_sha256"],
            "revision": ref_m["revision"],
        },
        "f16_vs_baseline_v2": f16_vs_baseline,
        "runs": {
            v["run_id"]: {
                "variant": v["key"],
                "display": v["display"],
                "quant_method": v["quant_method"],
                "imatrix_calibrated": v["imatrix"],
                "model_bytes": manifests[v["run_id"]]["model_bytes"],
                "model_sha256": manifests[v["run_id"]]["model_sha256"],
                "peak_rss_kib": runs_by_id[v["run_id"]]["peak_rss_kib"],
                "declared_peak_rss_kib": runs_by_id[v["run_id"]]["declared_peak_rss_kib"],
                "raw_sha256": manifests[v["run_id"]]["raw_sha256"],
                "prompt_n_range": prompt_n_ranges[v["run_id"]],
                "warmup_status": manifests[v["run_id"]]["warmup"]["status"],
                "warmup_tokens": manifests[v["run_id"]]["warmup"]["tokens"],
                "trial_status_counts": runs_by_id[v["run_id"]]["trial_status_counts"],
                "supported": runs_by_id[v["run_id"]]["supported"],
                "unsupported": runs_by_id[v["run_id"]]["unsupported"],
                "overall_successes": runs_by_id[v["run_id"]]["successes"],
                "cases": runs_by_id[v["run_id"]]["cases"],
                "accuracy_pct": runs_by_id[v["run_id"]]["accuracy_pct"],
                "accuracy_gate": runs_by_id[v["run_id"]]["accuracy_gate"],
                "pareto": runs_by_id[v["run_id"]]["pareto"],
                "paired_vs_reference": runs_by_id[v["run_id"]]["paired_vs_reference"],
                "outcome_counts": runs_by_id[v["run_id"]]["outcome_counts"],
                "first_trial_generated_tokens": runs_by_id[v["run_id"]]["first_trial_generated_tokens"],
                "first_trial_tokens_per_success": runs_by_id[v["run_id"]]["first_trial_tokens_per_success"],
                "failures": failures_by_run[v["run_id"]],
                "load_ms_non_comparative": manifests[v["run_id"]]["load_ms"],
                "timing_non_comparative": runs_by_id[v["run_id"]]["timing"],
            }
            for v in VARIANTS
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Privacy scan before writing SHA256SUMS.
    hits = privacy_scan(out)
    if hits:
        raise ValueError("Privacy scan failed:\n  " + "\n  ".join(hits))
    print("privacy scan: clean")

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

    rn = sub.add_parser("run", help="Run all four SmolLM2-135M GGUFs sequentially in isolated processes")
    rn.add_argument("--server", type=Path, default=REPO_ROOT / ".local/tools/x64/llama-server")
    rn.add_argument("--cases", type=Path, default=REPO_ROOT / "evaluation/data/dev.jsonl")
    rn.add_argument("--prereg", type=Path, default=PREREG_PATH)
    rn.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    rn.add_argument("--revision", required=True)
    rn.add_argument("--context", type=int, default=768)
    rn.add_argument("--threads", type=int, default=2)
    rn.add_argument("--repeats", type=int, default=1)
    rn.add_argument("--timeout", type=int, default=90)

    pkg = sub.add_parser("package", help="Verify, sanitize, score with evaluation/report.py, render SVGs, hash")
    pkg.add_argument("--cases", type=Path, default=REPO_ROOT / "evaluation/data/dev.jsonl")
    pkg.add_argument("--prereg", type=Path, default=PREREG_PATH)
    pkg.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    pkg.add_argument("--out", type=Path, default=REPO_ROOT / "reports/quantized-v2")
    pkg.add_argument("--device", default="laptop-x86_64-dev")
    return p


def main():
    args = build_parser().parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "package":
        cmd_package(args)


if __name__ == "__main__":
    main()
