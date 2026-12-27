# ShrinkItDown Development Reports

> **DEVELOPMENT-ONLY LAPTOP SMOKE TEST — NOT DEPLOYMENT EVIDENCE**
>
> Everything under [`dev/`](dev/) comes from small **x86_64 Linux laptop** screening runs (`laptop-x86_64-dev`) on the bundled 16-case development file [`evaluation/data/dev.jsonl`](../evaluation/data/dev.jsonl) and a synthetic 34,176-parameter training smoke test.
> - **Not deployment / target-hardware evidence** (does not measure Arduino UNO Q latency, memory, power, or thermal behavior).
> - **No final accuracy, retention, or Pareto claims** are permitted from these runs (`repeats=1`, `n=12` supported cases, `n=4` unsupported cases, and **0 runs qualified** for the 80% milestone).
> - Recorded revision string `ea7c3e3526f553d59f94b682b2dc676064241573-dev` is preserved verbatim from the run manifests; no data or revisions were fabricated or modified.

## Regeneration and Verification

Run from the repository root (Python 3.10+ standard library only):

```sh
# Rebuild reports/dev/ from local runs/ (also checks .local/ binaries and weights if present)
python3 tools/summarize.py

# Regenerate derived reports, SVGs, summary.json, and SHA256SUMS using only published inputs
python3 tools/summarize.py --from-public

# Verify hashes, cohort alignment, privacy scan, excluded artifacts, and SHA256SUMS (read-only)
python3 tools/summarize.py --verify

# Standard checksum verification
(cd reports/dev && sha256sum -c SHA256SUMS)
```

Both `python3 tools/summarize.py` and `python3 tools/summarize.py --from-public` produce byte-for-byte identical outputs under `reports/dev/` (matching `SHA256SUMS`).

## Quantized Laptop Smoke Cohort (`demo-host-*`)

The [archived five-shot runner](pilot-5shot.py) preserves the exact script used for this cohort. Use [the current runner](../tools/pilot.py) for new experiments and specify the split with `--sample` (defaults to `dev`).

All four runs in [`dev/evaluation/report.md`](dev/evaluation/report.md) were verified to share identical `sample`, `revision`, `cases_sha256` (`7ff9fa70...`), `runner_sha256` (`989078bb...`), `server_sha256` (`a4f3df7e...`), `machine` (`x86_64`), `os` (`7.0.0-56-generic`), `repeats` (`1`), `timeout_s` (`90`), `settings` (`n_predict=40`, `temperature=0`, `seed=7`, `stream=true`, `cache_prompt=false`), `system_prompt`, 5-shot `examples`, and normalized `llama-server` flags (`-ngl 0 -c 512 -np 1 -t 2 -b 128 -ub 128 --cache-ram 0 --no-cache-idle-slots --fit off`). All `raw_sha256` digests match the preserved `raw.jsonl` files byte-for-byte.

### Summary Table (from [`evaluation/report.py`](../evaluation/report.py))

Workload: `room-tool-single-step-5shot-t0-n40-c512-t2` · Device: `laptop-x86_64-dev` · Reference: `demo-host-f16` · Milestone: `80%` supported · Retention limit: `5 pp`.

| Run | Model bytes | Peak RSS (KiB) | Overall (diagnostic) | Supported calls | Correct abstentions | Wrong calls on unsupported | Loss vs F16 (pp) | Paired 95% CI (pp) | Median / P95 latency (ms) | Gate | Pareto |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| `demo-host-f16` | 270,885,952 | 323,408 | 6/16 (37.50%) | 6/12 (50.00%) | 0/4 | 1/4 | — | — | 567.62 / 631.98 | `below_milestone` | `ineligible` |
| `demo-host-q8` | 144,815,936 | 199,528 | 6/16 (37.50%) | 6/12 (50.00%) | 0/4 | 1/4 | 0.00 | [-30.59, 30.59] | 414.81 / 477.01 | `reference_below_milestone` | `ineligible` |
| `demo-host-q4` | 77,576,000 | 207,352 | 2/16 (12.50%) | 2/12 (16.67%) | 0/4 | 1/4 | 33.33 | [-22.50, 68.71] | 307.42 / 371.73 | `reference_below_milestone` | `ineligible` |
| `demo-host-q4cal` | 77,576,192 | 207,528 | 5/16 (31.25%) | 5/12 (41.67%) | 0/4 | 1/4 | 8.33 | [-30.49, 42.68] | 393.86 / 493.86 | `reference_below_milestone` | `ineligible` |

### Highlights and Negative Findings (Development Only)

1. **No run qualified — no Pareto frontier exists.** Even the unquantized `demo-host-f16` reference scored only **6/12 (50.00%)** on supported requests, 30 points below the 80% milestone. All four runs are marked `ineligible` on both charts.
2. **Exact `f16` vs `q8` parity with widespread schema drift.** `demo-host-f16` and `demo-host-q8` produced identical responses across all 16 cases: every `light` call passed (`6/6`: `d03`, `d04`, `d07`, `d08`, `d11`, `d12`), while every `temperature` and `humidity` call failed `invalid_schema` due to extra keys (e.g., `"on": true`, `"reading": 0`, `"humidity": 100`, `"read": true`).
3. **Zero abstentions across all four runs (`0/4`).** None of `d13`–`d16` emitted `{"tool":"none"}`. On `d15` (`"Turn on the light."`, missing room), all four runs emitted a schema-valid `{"tool":"light","room":3,"on":true}` (`wrong_call_on_unsupported`).
4. **Standard `Q4_0` scored (`2/12`, 16.67%).** `demo-host-q4` regressed on 4 previously passing `light` cases (`d04`, `d07`, `d08`, `d12`), emitting `"tool":"temperature"` instead of `"tool":"light"`, leaving `13/16` cases as `invalid_schema`.
5. **Calibrated `Q4_0` recovered 3 of 4 lost cases (`5/12`, 41.67%), but evidence is inconclusive.** On this tiny 12-case supported dev set, paired 95% intervals (`bonferroni_clopper_pearson`) span 61–91 percentage points across all candidates (`q8`: `[-30.59, 30.59]`, `q4`: `[-22.50, 68.71]`, `q4cal`: `[-30.49, 42.68]`). Retention cannot be confirmed or ruled out.
6. **Single-repeat laptop latency anomaly (`q4cal` slower than `q4`).** In this `repeats=1` pass, `demo-host-q4cal` measured `393.86 ms` median latency (`493.86 ms` P95) vs `307.42 ms` (`371.73 ms` P95) for `demo-host-q4`, despite near-identical sizes (`+192` bytes of imatrix metadata). Treat timings as rough laptop smoke-test numbers only, not repeatable speed comparisons.
7. **Token overhead diagnostic:** First-trial generated tokens per success were `39.0` (`f16`, `q8`), `43.6` (`q4cal`), and `113.5` (`q4`). All 16 trials per run completed with status `ok` (0 timeouts/errors/truncations).

### Charts

- [Supported accuracy versus model size (`accuracy-vs-size.svg`)](dev/evaluation/accuracy-vs-size.svg)
- [Peak RAM versus latency (`pareto.svg`)](dev/evaluation/pareto.svg)

All four points are colored orange (`#ac5216`, `ineligible`) because none reached the 80% milestone. Points are spaced cleanly with legible axes and legend labels; all SVGs were generated directly by unmodified [`evaluation/report.py`](../evaluation/report.py) and [`evaluation/learning.py`](../evaluation/learning.py).

## Preserved Separately: Initial `check-host-f16` (Incompatible Prompt)

[`dev/initial-check-host-f16/`](dev/initial-check-host-f16/) preserves an earlier F16 smoke check that is **intentionally excluded** from the `demo-host-*` comparison because three aligned fields differed:

- `runner_sha256` (`86304c1b...` vs `989078bb...`; preserved as [`dev/initial-check-host-f16/runner.py`](dev/initial-check-host-f16/runner.py))
- `system_prompt` (inline plain-text examples instead of chat-formatted turns)
- `examples` (absent)

Result on the same `dev.jsonl` and `f16` model (`warmup` also truncated at 40 tokens): **0/16 overall, 0/12 supported** — `12/16` `truncated` (prose plus fenced Markdown JSON hitting the 40-token cap) and `4/16` `invalid_json` prose replies (`533` tokens generated, median latency `646.54 ms`, P95 `718.04 ms`). See [`dev/initial-check-host-f16/report.md`](dev/initial-check-host-f16/report.md).

## Training Setup Smoke Test (`train-setup-01`)

[`dev/train-setup-01/`](dev/train-setup-01/) preserves the small metadata, validation CSV, prediction JSONL, learning CSV, and SVG curve from a **synthetic character-level transformer smoke test** (`builtin-synthetic-v1`, 2 layers, width 32, 4 heads, context 96, vocab 97, `34,176` parameters, Adam, seed 7). **No `.sid` weights are included.**

### Negative Findings and Observations

| Phase | Pretrain dev loss | Tune dev loss | Valid JSON objects (`n=7`) | Exact expected matches (`n=7`) |
| --- | ---: | ---: | ---: | ---: |
| `initial` | 4.9060 | 4.5234 | 0/7 | 0/7 |
| `pretrain` (60 steps) | 2.8213 | 4.8337 | 0/7 | 0/7 |
| `tune` (180 steps) | 5.0719 | 1.6826 | 1/7 | 0/7 |

- **Overfitting during tuning:** Tune train loss fell from `4.7888` to `0.3985`, while tune dev loss plateaued around step 100 (`1.6602`) and ended at `1.6826` (a `1.284` train–dev gap).
- **Forgetting of pretraining text:** Tuning drove `pretrain_dev_loss` from `2.8213` up to `5.0719` (worse than random initialization `4.9060`).
- **No working tool calls (`0/7` exact matches):** After 180 tuning steps, 6/7 generations were malformed JSON-like strings and the sole valid JSON object (`{"tool":"none"}` on `"Read the temperature in room 2."`) was an unexpected abstention.

See [Training and development loss (`learning.svg`)](dev/train-setup-01/learning.svg).

## Contents and Exclusions

**Included under [`dev/`](dev/) (`212 KiB` total):**
- `summary.json` — machine-readable validation checks, cohort alignment metadata, digests, and summaries.
- `SHA256SUMS` — SHA-256 digests for every file under `dev/` (27 entries).
- `evaluation/` — `report.json`, `report.md`, `accuracy-vs-size.svg`, `pareto.svg`.
- `runs/demo-host-{f16,q8,q4,q4cal}/` — cleaned `manifest.json` and unmodified `raw.jsonl`.
- `initial-check-host-f16/` — cleaned `manifest.json`, unmodified `raw.jsonl`, preserved `runner.py`, and separate single-run `evaluation/report.py` outputs.
- `train-setup-01/` — `config.json`, `learning.csv`, `learning.svg`, `validation.csv`, `tune-dev.jsonl`, `pretrain-dev.txt`, `predictions.jsonl`.

**Excluded intentionally:**
- Model weights (`*.gguf`, `*.sid`, `*.pt`, `*.ckpt`, `*.safetensors`).
- Server/console logs (`*.log`).
- Private paths and device identifiers. The scanner checks common paths and metadata keys. To check local identifiers, supply a comma-separated blocklist through `SID_PRIVATE_TERMS` and review all public files manually.
- The incomplete/interrupted target-hardware run directory (contains device serial and remote user paths).
