#!/usr/bin/env python3
"""Run the SmolLM2 development screen locally on Linux. The C++ runtime stays on this device."""
import argparse
import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import time

SYSTEM = """Convert the request to a tool call. Reply only in JSON. Rooms 1, 2 and 3 are valid. If no room or unsupported, return {"tool":"none"}."""
EXAMPLES = [
    ("Please tell me a joke.", '{"tool":"none"}'),
    ("Get humidity from room 3.", '{"tool":"humidity","room":3}'),
    ("Turn the light on in room 2.", '{"tool":"light","room":2,"on":true}'),
    ("Show the temperature of room 1.", '{"tool":"temperature","room":1}'),
    ("Switch off the lamp in room 3.", '{"tool":"light","room":3,"on":false}'),
]
SETTINGS = dict(n_predict=40, temperature=0, seed=7, stream=True, cache_prompt=False)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def memory():
    fields = ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")
    return {row.split()[0][:-1]: int(row.split()[1]) for row in
            Path("/proc/meminfo").read_text().splitlines() if row.startswith(fields)}


def prompt(question):
    demo = "".join(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
                   for q, a in EXAMPLES)
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n{demo}"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")


def complete(port, case, timeout):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = json.dumps(dict(SETTINGS, prompt=prompt(case["prompt"])))
    record = dict(id=case["id"], response="", tokens=0, status="error")
    start = time.monotonic()
    try:
        client.request("POST", "/completion", payload, {"Content-Type": "application/json"})
        reply = client.getresponse()
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status}: {reply.read(512)!r}")
        for line in reply:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                raise TimeoutError("generation deadline")
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if "error" in chunk:
                raise ValueError(chunk["error"])
            text = chunk.get("content", "")
            if text:
                record.setdefault("ttft_ms", round(elapsed * 1000, 3))
                record["response"] += text
            record["tokens"] = chunk.get("tokens_predicted", record["tokens"])
            if chunk.get("stop"):
                record["status"] = ("truncated" if chunk.get("stop_type") == "limit"
                                    or chunk.get("truncated") else "ok")
                record["timings"] = chunk.get("timings", {})
                record["tokens"] = record["timings"].get("predicted_n", record["tokens"])
                break
        else:
            record["reason"] = "stream ended without a stop event"
    except (OSError, ValueError, http.client.HTTPException) as error:
        record["status"] = "timeout" if isinstance(error, TimeoutError) else "error"
        record["reason"] = str(error)
    finally:
        record["latency_ms"] = round((time.monotonic() - start) * 1000, 3)
        client.close()
    if not record["tokens"]:
        record.pop("ttft_ms", None)
    return record


def wait_ready(proc, port):
    until = time.monotonic() + 90
    while proc.poll() is None and time.monotonic() < until:
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            client.request("GET", "/health")
            if client.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            client.close()
        time.sleep(0.15)
    raise RuntimeError("C++ worker unavailable. See server.log")


def run(args):
    cases = [json.loads(line) for line in args.cases.read_text().splitlines()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("empty or duplicate cases")
    if min(args.threads, args.repeats, args.timeout) < 1:
        raise ValueError("expected positive limits")
    args.out.mkdir(parents=True)  # Never reuse a run ID.
    metadata = dict(run_id=args.out.name, sample=args.sample, revision=args.revision,
                    model_sha256=digest(args.model), model_bytes=args.model.stat().st_size,
                    cases_sha256=digest(args.cases), runner_sha256=digest(__file__),
                    server_sha256=digest(args.server), machine=platform.machine(),
                    os=platform.release(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    memory_before_kib=memory(), repeats=args.repeats, timeout_s=args.timeout,
                    settings=SETTINGS, system_prompt=SYSTEM, examples=EXAMPLES, state="started")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(args.server), "--model", str(args.model), "--host", "127.0.0.1",
           "--port", str(port), "--no-ui", "-ngl", "0", "-c", "512", "-np", "1",
           "-t", str(args.threads), "-b", "128", "-ub", "128", "--cache-ram", "0",
           "--no-cache-idle-slots", "--fit", "off"]
    metadata["command"] = cmd
    def save():
        (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save()
    with (args.out / "server.log").open("w") as log, (args.out / "raw.jsonl").open("w") as raw:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env={**os.environ, "OMP_NUM_THREADS": str(args.threads)})
        try:
            wait_ready(proc, port)
            metadata["load_ms"] = round((time.monotonic() - start) * 1000, 3)
            warm = complete(port, dict(id="warmup", prompt="Get the temperature for room 1."), args.timeout)
            metadata["warmup"] = warm
            if warm["status"] in ("error", "timeout"):
                raise RuntimeError(f"failed warm-up: {warm}")
            for rep in range(args.repeats):
                for case in cases:
                    if proc.poll() is not None:
                        raise RuntimeError("model exited unexpectedly")
                    row = complete(port, case, args.timeout)
                    row["trial"] = rep + 1
                    print(json.dumps(row, allow_nan=False), file=raw, flush=True)
                    print(args.out.name, row["id"], row["status"], row["latency_ms"], flush=True)
            metadata["state"] = "completed"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            metadata["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            metadata["memory_after_kib"] = memory()
            raw.close()
            metadata["raw_sha256"] = digest(raw.name)
            save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "cases", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--sample", choices=("dev", "test", "calibration"), default="dev")
    p.add_argument("--revision", required=True)
    run(p.parse_args())
