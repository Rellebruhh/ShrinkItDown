# Arduino UNO Q Hardware Development Pilot

> **Scope note:** This workflow and any `runs/uno-*` artifacts produced with `evaluation/data/dev.jsonl` are **development hardware smoke/screening diagnostics only**, not final evaluation evidence. Keep `evaluation/data/dev.jsonl` and `evaluation/data/calibration.txt` strictly separated from any frozen final test sample.

## Verified Hardware & Runtime Baseline

| Property | Observed Value |
| :--- | :--- |
| Device identity (`/proc/device-tree/model`) | `Arduino UnoQ` |
| ADB binary | `$HOME/Android/Sdk/platform-tools/adb` (device serial redacted; recorded locally in git-ignored `runs/*/board.json`) |
| Architecture & CPU | `aarch64`, 4x Qualcomm Kryo-V2 (`300`–`2016 MHz`) |
| Kernel & Python | Linux `7.2.11-arduino1+`, `Python 3.13.5` |
| Board memory (`/proc/meminfo` / `free -m`) | `1738 MiB` RAM total (`~1147 MiB` available idle), `869 MiB` swap |
| Board storage (`/home/arduino`) | `3.6 GiB` total, `~966 MiB` (`1,012,727,808` bytes) available idle |
| Installed runtime | `/home/arduino/shrinkitdown/runtime-b13729/llama-server` (`1.2.0-dev`, build `13729`, commit `a7309679f`) |
| Host archive `.local/cache/arm64.tar.gz` SHA-256 | `9529997e39e36e0be8deb77e5bcb1c932148e1c433cbb5008878c7ed8258e5c8` |
| Verified `llama-server` SHA-256 (host & board) | `ed50d147dff3a9a943cf98252ee99d24a570c8997b6181e719ff847b305e022c` |

## Safety & Isolation Rules (`tools/board.sh`)

`tools/board.sh` orchestrates on-device runs over ADB without modifying `tools/pilot.py`, system configuration, or pre-existing user files:

1. **Identity & hash verification:** Verifies `/proc/device-tree/model` equals `Arduino UnoQ`, `uname -m` equals `aarch64`, and (in pilot mode) the on-board `llama-server` matches the pinned `.local/cache/arm64.tar.gz` binary SHA-256 before executing anything.
2. **Dedicated board directory & strict validation:** Stages all pilot files exclusively under `/home/arduino/shrinkitdown/board-pilot/` (`bin/`, `data/`, `models/`, `runs/`). Formats are restricted to `f16`, `q8`, `q4`, and `q4cal`. Path segments, run IDs, suffixes, and numeric flags are strictly validated; `--remote-dir` cannot target or live under `/home/arduino/shrinkitdown/runtime-b13729`, and no `sudo` is used. Default runtime probes require positive remote `PRESENT`/`ABSENT` confirmation so ADB errors never trigger a reinstall. If `--reinstall-runtime` is requested (or the default runtime is confirmed absent), the verified `arm64.tar.gz` archive is staged to a unique per-invocation `runtime-b13729.tar.gz.partial-<suffix>-<pid>` (cleaning only that file on checksum/push failure), extracted into a unique staging dir, and moved into `/home/arduino/shrinkitdown/board-pilot/runtime-b13729`.
3. **Unchanged runner & data:** Pushes `tools/pilot.py` and the selected DEV cases file to the board via `.partial` temporary files and verifies their SHA-256 digests on-device prior to execution.
4. **Symlink resolution & single-model staging:** Quantized variants under `.local/models/*.gguf` (`q4cal.gguf`, `q4.gguf`, `q8.gguf`) are symlinks into `.local/models/builds/variants-*/`. `tools/board.sh` resolves each symlink with `readlink -f` on the host, checks that `/home/arduino` has at least `model_bytes + 256 MiB` free (`--min-free-mib`), stages **one** `.gguf` at a time, verifies its SHA-256 on the board, runs `pilot.py` (`--threads 2 --repeats 1`), pulls the run directory into a temp dir under `runs/`, verifies every pulled regular file's SHA-256 against the board (rejecting duplicates, symlinks, and unexpected entries), checks that no orphan `pilot.py`/`llama-server` process is running, removes the explicit staged `.gguf` and `.partial` files, and positively confirms both are absent on-device (ADB errors never count as removal).
5. **Failure & disconnect preservation:** Non-zero `pilot.py` exits and mid-run ADB/USB disconnects never discard artifacts. Local `console.log` and `board.json` provenance (passed to Python via environment variables with safe quoting) are always written under `runs/uno-<format>-<suffix>/`. Pulls that fail SHA-256 verification are quarantined under `runs/quarantine/<run_id>-unverified-<timestamp>/` without polluting canonical `runs/uno-*` directories. Staged models remain untouched whenever a pull fails, a SHA-256 check fails, a possible running orphan `pilot.py`/`llama-server` is detected (or the `/proc` check fails), `--no-cleanup` is set, or targeted `--recover-id` is used. Recovery fails closed before pulling or deleting if an orphan process is detected or the check fails, works even without `.local/cache/arm64.tar.gz`, `tools/pilot.py`, or `CASES_PATH`, only inspects `uno-*` directories (skipping unrelated user files), never overwrites existing `board.json` or `console.log`, and on canonical content conflicts preserves prior valid evidence (saving divergent verified remote copies as `recovered-<filename>`, refusing to mark conflicts verified, and refusing staged-model cleanup).

## Usage

The runner defaults to `--sample dev`. Reserve `--sample test --cases PATH` for a fresh, frozen file. It rejects smoke subsets and byte-identical copies of the development file. Always audit overlap separately.

Run from the repository root after `tools/prepare.sh` and `tools/quantize.sh`:

```sh
# Full 16-case DEV hardware pilot across f16, q4cal, q4, and q8 (2 threads, 1 repeat)
./tools/board.sh

# Fixed first-4 DEV case hardware smoke across all variants (d01..d04) when time- or power-constrained
./tools/board.sh --smoke

# Run specific format(s) with an explicit run-ID suffix (commas or spaces accepted)
./tools/board.sh --formats "q4cal, q4, q8" --smoke --suffix smoke01

# Recover ONLY captured results for the interrupted pilot run (leaves staged models untouched)
./tools/board.sh --recover-id dev20261227T0907Z

# Recover all uncollected uno-* runs, verify SHA-256, and remove only known staged models
./tools/board.sh --recover

# Recover without deleting staged models on the board
./tools/board.sh --recover --no-cleanup

# Reinstall clean runtime inside /home/arduino/shrinkitdown/board-pilot/runtime-b13729 without touching existing files
./tools/board.sh --reinstall-runtime --smoke
```

Each local run directory `runs/uno-<format>-<suffix>/` (git-ignored) contains:
- `manifest.json`, `raw.jsonl`, `server.log` (and `exit_code.txt` if shell completed) — produced directly on-board by unchanged `tools/pilot.py` when pulled.
- `console.log` — streamed per-case status/latency output from the ADB session.
- `board.json` — host/board provenance (`git_head`, `git_dirty`, `revision`, `board_script_sha256`, `runner_sha256`, `cases_source_sha256`, `cases_effective_sha256`, `server_sha256`, `model_sha256`, `model_bytes`, disk headroom before/during/after, timings, `pull_verified_sha256`, and recovery metadata).

## Staged Artifact Digests (`ea7c3e3526f553d59f94b682b2dc676064241573-dirty`)

- `git HEAD`: `ea7c3e3526f553d59f94b682b2dc676064241573` (`git_dirty: true`)
- Original `tools/pilot.py` ([archived copy](../reports/pilot-5shot.py)) SHA-256: `989078bbabf6324f4c05917874b9aa2c00f6e21b30dfb725f698b6be3b15e015`
- `evaluation/data/dev.jsonl` SHA-256: `7ff9fa70bf08f873fcfe43a14b1a454753bfd4c69819b1fe16ffde8cb08ca729` (16 cases; first-4 smoke subset `d01`–`d04` covers `temperature`, `humidity`, `light on`, `light off`, while `d13`–`d16` hold `none` abstentions)
- Resolved host models:
  - `f16`: `.local/models/f16.gguf` (`270,885,952` bytes, SHA-256 `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57`)
  - `q4cal`: `.local/models/builds/variants-M4wqls99/q4cal.gguf` (`77,576,192` bytes, SHA-256 `2007fb087a64d88db999346b31572905920ebacdf02b8c0fb7c11e87863771fc`)
  - `q4`: `.local/models/builds/variants-M4wqls99/q4.gguf` (`77,576,000` bytes, SHA-256 `2439c879e822c9326d9702d8d620e7397b6dd10b3ea2dc8f1a555a0ff1fd9e58`)
  - `q8`: `.local/models/builds/variants-M4wqls99/q8.gguf` (`144,815,936` bytes, SHA-256 `b40f949f344303671dabddbc1b8907acf8d14f2dcb94c4d645b3eefdc33dcc21`)

## Initial Hardware Pilot Observations & Recovery (`uno-f16-dev20261227T0907Z`)

During the live `Arduino UnoQ` pilot run preserved locally in `runs/uno-f16-dev20261227T0907Z/`:

1. **Current local status (checked 2026-12-27):**
   - `$HOME/Android/Sdk/platform-tools/adb devices -l` returned no attached devices (board disconnected; no network search attempted).
   - `runs/uno-f16-dev20261227T0907Z/` locally contains only `board.json` and `console.log` — `manifest.json`, `raw.jsonl`, `server.log`, and `exit_code.txt` have not yet been pulled from the board.
2. **Staging & free-space telemetry:**
   - Free disk on `/home/arduino` before staging: `1,012,727,808` bytes (`~965.8 MiB`).
   - Pushing `f16.gguf` (`270,885,952` bytes) over USB ADB achieved `37.1 MB/s` (`6.971 s`), and push + on-board SHA-256 verification completed in `7,644 ms`, leaving `741,834,752` bytes (`~707.5 MiB`) free during execution.
3. **On-board `f16` inference timings (`-t 2`, `-c 512`, `n_predict=40`, `cache_prompt=false`):**
   - `llama-server` startup, `/health` readiness, and warm-up request succeeded on-device.
   - `d01` completed with `status=ok`, `latency_ms=9417.91`.
   - `d02` completed with `status=ok`, `latency_ms=12198.353`.
   - The two timings cannot establish sustained speed, task accuracy or a cause for disconnection. No predictions were recovered on the host. The local interruption record was reconstructed from the console log. The four-case smoke subset omits all unsupported requests.
4. **USB disconnection during F16 inference.** The host lost the ADB device before completing the run. No other format ran on the board in this session. The staged F16 model and partial run may still be present. Inspect the recovered manifest and raw data before using them.

## Reconnect & Retry Steps

Reconnect the UNO Q over USB. Start with targeted recovery to avoid removing any staged files.

```sh
# 1. Confirm the UNO Q is online over ADB (no network scan)
"$HOME/Android/Sdk/platform-tools/adb" devices -l

# 2. Recover and SHA-256-verify ONLY the interrupted run (keeps staged f16.gguf intact)
./tools/board.sh --recover-id dev20261227T0907Z

# 3. After confirming runs/uno-f16-dev20261227T0907Z/ contents, remove the leftover staged model
./tools/board.sh --recover

# 4. Retry with a fresh suffix (start with --smoke to limit sustained load)
./tools/board.sh --smoke --suffix retry01
```
