# ShrinkItDown evaluation protocol (draft preregistration)

**Status:** Draft — not yet frozen for final test evaluation. Several parameters remain **pending pilot evidence** and are marked explicitly below. Freeze this protocol before opening fresh final test cases.

## Primary goal

Evaluate which small language models can perform useful local tool calling on constrained hardware (target: 2 GB Arduino UNO Q Linux processor, 64-bit Arm Debian 13, four CPU cores, ~1,738 MiB reported RAM).

- **Primary objective:** On single-step embedded simulated room-tool tasks, limit the task-success drop after quantization to **at most 5 percentage points (pp)** relative to the same model's uncompressed reference weights.
- **Outcome separation:** Report task accuracy, token efficiency, prediction quality, and inference speed/device costs separately so faster responses cannot mask accuracy loss.
- **Two parallel tracks:**
  1. Existing pretrained model compressed to lower precision and evaluated on the UNO Q.
  2. Small decoder-only Transformer (roughly 0.5–2M parameters, sized after a host pilot) built, pretrained, and fine-tuned in C/C++ on a host laptop. Deploying it to the board is a stretch goal.
- **Separate general benchmark:** Evaluate general tool calling separately (fixed sample of BFCL v3 tasks). General scores do not affect the embedded retention decision.
- **Budget:** Firm $0 spending limit. Use existing hardware and genuinely free compute only; no paid upgrades, billable overages, or hardware purchases.

## Accuracy thresholds and decision rule

All three milestones apply strictly to **single-step supported** embedded requests (`expected.tool != "none"`). Overall totals (including correct abstentions on unsupported requests) are reported separately as diagnostics so refusals cannot inflate scores or hide failed device calls. Multistep conditional decisions and autonomous planning/recovery are scored separately.

| Milestone | Absolute target | Example minimum if reference scores 93% |
| --- | ---: | ---: |
| First prototype | 80% | 88% |
| Research milestone | 90% | 90% |
| Later refinement | 95% | Reference below milestone |

- **Baseline threshold requirement:** The reference model itself must reach the milestone target on supported requests (`qualified_reference`; otherwise `below_milestone`). If the reference falls below the milestone on supported requests, same-device candidates receive `accuracy_gate` and `retention_evidence` equal to `reference_below_milestone`—retention evidence is withheld (any observed paired difference and interval remain descriptive only)—and neither the reference nor its candidates are eligible for the Pareto frontier.
- **Same-device requirement:** Paired comparison and retention evidence apply only between runs on the same device and workload. Cross-device comparisons are recorded with `paired_vs_reference: null`, `accuracy_gate: reference_on_other_device`, and `pareto: ineligible`, and are excluded from the paired comparison table.
- **Combined point requirement:** On a qualifying same-device reference, a candidate must reach **both** the milestone target and `(reference supported success rate − 5 pp)`. The higher requirement sets the minimum score.
- **Uncertainty rule:** Define `loss = reference supported rate − candidate supported rate` (in pp) and compute a paired 95% confidence interval on supported requests:
  - Upper endpoint **≤ 5 pp** → supports the retention target (qualifies if the milestone target and baseline threshold are also met).
  - Entire interval **> 5 pp** → missed the retention target.
  - Interval **spans 5 pp** → inconclusive.
- If a sample contains zero supported requests, `supported.accuracy_pct`, `loss_pp`, `loss_interval_95_pp`, and `interval_method` are `null`, `retention_evidence` and `accuracy_gate` are `no_supported_cases`, and `pareto` is `ineligible`.
- **Unsupported abstention failures:** Failures on unsupported requests (`expected.tool == "none"`, including `wrong_call_on_unsupported` and non-`ok` responses) are reported separately as a **mandatory disclosure** and represent a **bar to real actuation**. No new quantitative threshold or gate is applied to abstention failures without explicit approval.
- Report negative, failed, and inconclusive outcomes explicitly.

## Controlled comparison: calibration vs Q4

All quantized artifacts must be derived from **one pinned F16 weight file** (never re-quantize an already quantized model). Record SHA-256 checksums, tensor-level precision checks, and file sizes for every artifact and input file.

| Variant | Role | Construction |
| --- | --- | --- |
| F16 | Reference | Pinned base weights |
| Q8_0 | Secondary precision reference | Standard `llama-quantize --pure` from F16 |
| Standard Q4_0 | Uncalibrated 4-bit control | Standard `llama-quantize --pure` from F16 |
| Calibrated Q4_0 | Primary compressed candidate | `llama-quantize --pure --imatrix` from F16 using `evaluation/data/calibration.txt` |
| Rule-based controller | Non-LLM baseline | Fixed rules scored on the same requests |

- **Primary comparison (preregistered):** Calibrated `Q4_0` vs `F16` reference on identical requests, prompts, tool definitions, decoding settings, context limit, warm-up, and timeout on the same device.
- **Calibration isolation check:** Standard `Q4_0` vs calibrated `Q4_0` using the exact same quantization format (`Q4_0`). Meeting the 5 pp retention limit alone does **not** establish that calibration helped; a direct same-precision comparison is required.
- Keep interchangeable task modules out of this first comparison so accuracy changes cannot be confounded with architecture changes.

## Development, calibration, and final splits

| Split | Path / mode | Allowed use |
| --- | --- | --- |
| Development | `evaluation/data/dev.jsonl` (`--sample dev`) | Screening, debugging, format verification, diagnostics only |
| Calibration | `evaluation/data/calibration.txt` | Computing importance matrix for calibrated quantization only |
| Synthetic fixtures | `--sample fixture` | Automated scorer and CLI verification |
| Final test (to be frozen) | Fresh file (`--sample test`) | Formal evaluation only; never used in training, tuning, calibration, or model selection |

- Include unseen phrasings, held-out room/action combinations, and unsupported requests (e.g., requests outside available sensor/light tools).
- `evaluation/report.py` rejects the bundled dev file and byte-identical copies when run with `--sample test`. Document provenance and separation of the final test file before running it.
- Keep general benchmark cases (BFCL v3 sample) out of project training, calibration, and model selection. Record any uncertainty about whether a pretrained model's original training data overlapped public benchmarks.
- Fix the task-category mix (sensor reads, device commands, unsupported requests) before opening final test cases.

## Trial grouping and uncertainty estimation

- Every case JSONL line requires a unique string `id`, a schema-valid `expected` object, and (recommended) an explicit string `group` (missing `group` defaults to `id`).
- Assign the **same `group`** to related phrasings or perturbations of a task so correlated outcomes are not treated as independent observations.
- Trials may be interleaved, but every case must have the same repeat count within a run. Missing cases, unknown IDs, and unequal repeat counts raise an error.
- **First occurrence** of each case determines accuracy, failure counts, token efficiency, and prediction quality. Subsequent repeats contribute **zero** new accuracy observations and supply timing/resource distributions only.
- **Paired 95% confidence interval (`evaluation/report.py`, supported requests only):**
  - Computed strictly over supported requests (`expected.tool != "none"`); groups containing only unsupported requests are excluded, and mixed groups contribute only their supported-case count.
  - When all supported groups are singletons (i.i.d. task pairs): simultaneous exact Clopper–Pearson bounds on the two discordant probabilities (four one-sided 1.25% tails, Bonferroni Clopper–Pearson).
  - When any supported group has size > 1: conservative Hoeffding bound over independent group sums weighted by each group's supported-case count (estimand: case-weighted mean expected loss for the supplied supported-request group design).
- Justify independence across groups (or i.i.d. pairs for singletons) when freezing the final test design.

## Metrics and scoring

All four outcomes are reported separately:

1. **Task accuracy (unaided JSON schema):** Raw responses must parse as a single JSON object with exact fields and types (`temperature`/`humidity`: integer `room` in 1–3; `light`: integer `room` in 1–3 and boolean `on`; unsupported request: `{"tool":"none"}`). Extra text, Markdown fences, duplicate keys, wrong types, empty outputs, `timeout`, `error`, and `truncated` responses fail. Report supported calls, correct abstentions, and schema-valid wrong calls on unsupported requests separately; unsupported abstention failures are a mandatory disclosure and a bar to real actuation (with no separate quantitative criteria unless approved). Save raw outputs before parsing; report constrained/repaired/retried ("assisted") results separately from unaided calls.
2. **Token efficiency:** Report two distinct first-trial metrics: (a) **paired token totals** (`reference_tokens_on_joint_successes`, `candidate_tokens_on_joint_successes`), summing first-trial generated tokens (including retries) strictly on **supported** cases solved by both runs (`correct_call` in both runs); and (b) **tokens per success** (`first_trial_tokens_per_success`, diagnostic), dividing total generated tokens across **all** first-trial requests (including failed attempts and retries) by total first-trial successes across **all** cases (`correct_call + correct_abstention`, i.e., including correct abstentions on unsupported requests; `null` when zero successes). Compare token metrics only across identical tokenizers and comparable measurement coverage.
3. **Prediction quality:** Token-weighted negative log-likelihood (`token_nll` / `nll_tokens`) and perplexity on identical held-out text across first-trial `ok` responses with reported NLL. Compare only across identical tokenizers.
4. **Inference speed and device costs:** Time inference separately from USB transfer and scoring. Record TTFT, effective throughput, post-first-token throughput `(tokens − 1) / (latency − TTFT)` when both terms are positive, all-status and ok-status latency medians and nearest-rank P95, repeat-level medians, startup time, swap use, and load failures.

### Pareto frontier

Construct the Pareto frontier only among runs that **qualify on supported requests** and were executed on the **same device and workload** using three costs:
- model bytes on disk,
- median elapsed time across all recorded requests,
- peak Linux resident set size (max of run-level `getrusage` peak RSS and available trial-level observations).

Keep every non-dominated tradeoff; do not force a single winner. Flag strictly reversed latency rankings across corresponding repeats when runs share a device, workload, and repeat count. Mark non-qualifying or inconclusive runs separately from the frontier.

## Stop conditions

- **Baseline capability gate:** If an uncompressed candidate cannot reliably follow the single-step tool format on development cases, document the failure and either screen another permitted small tool-calling model or report the feasibility limit. Do not interpret compressed scores as retention evidence on a failing baseline.
- **Hardware feasibility gate:** Stage one model at a time on the UNO Q and check free memory and disk space before each run. If the board cannot run both sides of a comparison, record the load/OOM failure and keep any host comparison strictly separate from board results.
- **Budget gate:** Stop before incurring any paid compute, API cost, billable overage, or equipment purchase.
- **Scope protection:** If time tightens, drop optional model variants and extra repeats first; preserve (1) the paired comparison, (2) a resumable laptop training run, and (3) reproducible audit artifacts.
- **Claim boundary:** Report single-seed training results as exploratory only. Do not stop because of or hide negative or inconclusive findings.

## Logs and graphs protocol

Every run must receive a unique run ID and retain its manifest, logs, and raw JSONL output (one line per request trial with `id`, `response`, `latency_ms`, `tokens`, `status` in `{ok, timeout, error, truncated}`, and optional `peak_rss_kib`, `ttft_ms`, `token_nll`, `nll_tokens`).

- **Provenance fields:** Research question, code revision, random seed, build settings, device specs (CPU, RAM, free disk, OS), decoding/context/warm-up/timeout protocol, scoring rules, rerun command, and SHA-256 checksums for model weights, data, cases, and raw outputs. Preserve failed attempts.
- **Reproducible reports (Python 3.10+ standard library):** Generate deterministic outputs with:
  - `evaluation/report.py` → `report.md`, `report.json`, `accuracy-vs-size.svg`, `pareto.svg`
  - `evaluation/learning.py` (CSV header `phase,step,train_loss,dev_loss`) → `learning.svg`
- **Required figures:**
  1. Accuracy vs model size (with run IDs linked and non-qualifying/inconclusive runs distinguished).
  2. Training and development loss over steps per phase.
  3. Peak RAM vs latency with model size labeled (frontier marked clearly).
- Keep host, cloud, and UNO Q results in separate tables and figures. A second reader should be able to regenerate all reports and figures from saved records without retraining.

## Choices pending pilot evidence

The following parameters are intentionally **not yet frozen** and will be updated from pilot measurements before opening final test cases:

| Parameter | Current status | Needed to freeze |
| --- | --- | --- |
| Final test sample size (`n`) and group count | Pending pilot evidence | Pilot runtime and paired disagreement rate |
| Exact mix of sensor reads, commands, and unsupported requests | Pending pilot evidence | Pre-freeze task-design lock |
| Timing repeats per case and warm-up count | Pending pilot evidence | Pilot latency variance and throughput |
| Request timeout and context limit per device | Pending pilot evidence | UNO Q load and latency pilot |
| Final pretrained model selection | Pending pilot evidence | Dev-set format compliance (SmolLM2-135M-Instruct screened first) |
| Calibration corpus scope and size (currently 33 lines) | Pending pilot evidence | Pilot check for domain coverage |
| Decoding settings and unaided vs assisted policy | Pending pilot evidence | Dev screening |
| BFCL v3 subset IDs, size, and version | Pending pilot evidence | Pre-evaluation general-benchmark freeze |
| C/C++ model parameter count (~0.5–2M), corpus, training steps, and seeds | Pending pilot evidence | Host throughput pilot |
| Multistep and recovery task prompts and action/token budgets | Pending pilot evidence | Completion of single-step stage |

## Caveats and limitations

- **Formal proof scope:** `formal/Rounding.lean` proves half-step error bounds for exact mathematical integer rounding with ties toward `+∞` when no clipping occurs. It does **not** prove neural-network accuracy, floating-point behavior, or optimized-kernel correctness. `formal/rounding_reference.hpp` validates overflow-free `int64_t` code selection only.
- **Simulated environment:** Sensors and lights are simulated; real hardware actuation, sensor noise, and wiring faults are outside this study. Any unsupported abstention failure must be disclosed and is a bar to real actuation (no new quantitative threshold is added without approval).
- **Tokenizer sensitivity:** Token counts, NLL, and perplexity are comparable only under the same tokenizer and comparable measurement coverage.
- **Pretrained data contamination:** Overlap between third-party pretrained weights and public benchmarks cannot be ruled out and must be disclosed.
- **Hardware and free-compute variability:** Board free RAM and disk fluctuate; free cloud tiers have variable limits and unguaranteed GPU access.
- **Training variance:** Single-seed runs support exploratory claims only.
- **Assisted decoding:** Format constraints, repairs, or retries change the task difficulty and must be reported separately from unaided calls.
- **Prior-work scale gap:** Referenced low-bit quantization, error-propagation, and latent-recurrence papers evaluate much larger models or compute budgets; their applicability to tiny tool-calling models remains open.
