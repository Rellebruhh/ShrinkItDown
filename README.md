# ShrinkItDown

Local, offline tool calling with quantized small language models on a **2 GB Arduino UNO Q** Linux processor (`aarch64`, Debian 13, `1,738 MiB` reported by Linux) — built strictly with **existing hardware and free compute only ($0 budget)**.

> **Status: Development screening only — no target-hardware evidence.** All measurements below come from small `x86_64` Linux laptop runs (`repeats=1`). No Arduino UNO Q evaluation evidence, final accuracy, retention, or Pareto claims are established.

## Research Priorities & Tracks

Outcomes are evaluated separately and ranked **accuracy first**, then **model size**, **peak memory (RSS)**, **throughput / latency**, and **token cost**:

- **Primary target:** Single-step simulated room-tool calls (`temperature`, `humidity`, `light`, plus `{"tool":"none"}` abstentions), aiming for **≥ 80%** supported accuracy and **≤ 5 percentage points (pp)** loss versus the uncompressed reference (paired 95% CI upper bound ≤ 5 pp).
- **Track 1 — Existing quantized model:** Derive `Q8_0`, uncalibrated `Q4_0`, and `imatrix`-calibrated `Q4_0` from one pinned `F16` checkpoint (`SmolLM2-135M-Instruct` screened first) with strict JSON scoring and disjoint calibration data.
- **Track 2 — Original C++ pretrain + tune:** Standalone C++17 causal decoder-only Transformer (`training/sid-train`) pretrained and tuned from scratch on a laptop with resumable binary checkpoints and exact backpropagation.

## Offline Quickstart

Requires CMake ≥ 3.20, C and C++17 compilers, and Python ≥ 3.10 (standard library only). Lean `4.19.0` is optional.

```sh
# Build C++17 formal + training targets and run C++, Python, and CLI test suites
cmake -S . -B /tmp/sid-build -DCMAKE_BUILD_TYPE=Release   # add -DSID_TEST_LEAN=ON for Lean proof
cmake --build /tmp/sid-build --parallel 1
ctest --test-dir /tmp/sid-build --output-on-failure

# Verify published development reports, hashes, cohort alignment, and privacy scan
python3 tools/summarize.py --verify
(cd reports/dev && sha256sum -c SHA256SUMS)
(cd reports/training-pilot && sha256sum -c SHA256SUMS)
```

To train the starter 34K-parameter synthetic smoke test locally (no network or weights required):

```sh
/tmp/sid-build/training/sid-train pilot /tmp/sid-pilot 60 180 32 7
```

## Development Results & Failing Baselines (Laptop Only)

### Track 1: Quantized Screening Cohort (`demo-host-*`, `n=12` supported, `n=4` unsupported)

| Run | Bytes | Peak RSS (KiB) | Supported | Loss vs F16 (95% CI) | Median / P95 (ms) | Tokens / success | Gate / Pareto |
| --- | ---: | ---: | --- | --- | --- | ---: | --- |
| `demo-host-f16` | 270,885,952 | 323,408 | 6/12 (50.00%) | — | 567.62 / 631.98 | 39.0 | `below_milestone` / `ineligible` |
| `demo-host-q8` | 144,815,936 | 199,528 | 6/12 (50.00%) | 0.00 pp `[-30.59, 30.59]` | 414.81 / 477.01 | 39.0 | `reference_below_milestone` / `ineligible` |
| `demo-host-q4` | 77,576,000 | 207,352 | 2/12 (16.67%) | 33.33 pp `[-22.50, 68.71]` | 307.42 / 371.73 | 113.5 | `reference_below_milestone` / `ineligible` |
| `demo-host-q4cal` | 77,576,192 | 207,528 | 5/12 (41.67%) | 8.33 pp `[-30.49, 42.68]` | 393.86 / 493.86 | 43.6 | `reference_below_milestone` / `ineligible` |

- **No run qualified — no Pareto frontier exists.** `demo-host-f16` and `demo-host-q8` matched on all 16 cases (`6/6` `light` passed; every `temperature`/`humidity` call failed `invalid_schema` with extra keys). All four runs scored **0/4 abstentions** (`1/4` wrong call on unsupported).
- **The reference missed the target.** The calibrated 4-bit model succeeded on three more cases than standard 4-bit. Twelve supported cases are too few to establish whether this difference generalizes. Single-repeat `q4cal` latency (`393.86 ms`) exceeded `q4` (`307.42 ms`).
- **Excluded earlier prompt failure (`check-host-f16`):** Without chat-formatted 5-shot examples, the same `f16` model scored **0/12 supported** (`12/16` truncated at 40 tokens, `4/16` invalid JSON).

![Supported accuracy versus model size on the laptop development cohort](reports/dev/evaluation/accuracy-vs-size.svg)

### Track 2: Synthetic C++ Training Pilots (`builtin-synthetic-v1`, Not Task Correctness)

- `train-setup-01` (34,176 params, 60/180 steps): `0/7` exact, `1/7` valid JSON; tune dev loss fell to `1.6826` (`train 0.3985`), while pretrain dev loss rose `2.8213 → 5.0719`.
- `scale-pilot-825k-s7` (825,856 params, 200/400 steps, `38.05 s`, `48,116 KiB` peak RSS): `0/7` exact, `1/7` valid JSON; severe overfitting (`tune train 0.0760` vs `dev 4.1219`, `pretrain dev 3.7113 → 8.0202`).

## Running the model pilots

On a Linux x86-64 host, run `./tools/prepare.sh` to download the pinned model and runtimes, then `./tools/quantize.sh` to build three variants. Check the 4-bit layouts with `python3 tools/check_formats.py .local/models/q4.gguf .local/models/q4cal.gguf`. Review [board prerequisites and recovery](docs/board.md) before starting a board run.

For an optional native Arm build, copy this source tree onto the board and use the offline CMake commands above with one build job. Set `-DBUILD_TESTING=OFF` for a smaller build without Python tests. The board pilot uses the pinned Arm runtime separately. Native training on the board remains untested.

## Next Steps

1. Screen stronger small tool-calling checkpoints on `dev` to clear the ≥ 80% baseline capability gate (and compare with the [rule-based control](baseline/README.md)).
2. Expand the disjoint `imatrix` calibration corpus beyond 33 lines (and address missing `token_embd.weight` importance data).
3. Reconnect the UNO Q over USB, recover the interrupted run following the board recovery guide, and collect repeatable hardware smoke runs.
4. Build a larger, diverse synthetic corpus for Track 2 before testing generalization, then freeze the protocol and a fresh final test split (plus a separate BFCL v3 sample).

## Documentation & Reports

- **Research & protocol:** [Literature review](research/README.md) · [Evaluation protocol (draft)](docs/protocol.md) · [Manuscript template](docs/manuscript.md)
- **Pipelines & verification:** [Board recovery guide](docs/board.md) · [Quantization provenance](docs/quantization.md) · [Formal rounding proof](formal/README.md) · [C++ trainer](training/README.md) · [Evaluator](evaluation/README.md)
- **Public reports:** [Development reports index](reports/README.md) · [Quantized cohort report](reports/dev/evaluation/report.md) · [825K training pilot report](reports/training-pilot/README.md)

## AI Assistance

AI coding and research assistants helped with planning, implementation, tests, literature screening, and documentation. Generated code, references, measurements, and claims require human review before final publication.
