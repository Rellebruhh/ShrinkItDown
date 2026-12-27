# Room-tool evaluation

This Python 3.10+ standard-library tool scores single-step calls for simulated room sensors and lights. Run the commands from the repository root. The supplied [dev cases](data/dev.jsonl) are for screening and debugging. Keep them and the separate [calibration text](data/calibration.txt) out of fresh final evaluation samples.

## Generate a report

Use the run IDs, model file sizes, and Linux peak RSS measurements from the run manifests. Keep the run manifests and raw outputs with the report.

```sh
python3 evaluation/report.py \
  --cases evaluation/data/dev.jsonl \
  --reference original \
  --run original uno-q "$ORIGINAL_BYTES" "$ORIGINAL_PEAK_KIB" "$ORIGINAL_RAW" \
  --run calibrated-q4 uno-q "$Q4_BYTES" "$Q4_PEAK_KIB" "$Q4_RAW" \
  --out /tmp/shrinkitdown-report \
  --workload room-tool-single-step --threshold 80 --sample dev
```

Supply one `--run` for a reference-only report or repeat it for additional candidates. Use a device label that identifies the actual device and a workload label that identifies the shared request, warm-up, decoding, context and timeout protocol. A zero model size is allowed for a rule-based run. A zero peak means the run-level observation is unavailable.

The default sample is `dev` and the default milestone is 80%. Use `fixture` for synthetic inputs. Use `test` only for a frozen, fresh final sample. The reporter rejects the bundled dev file and byte-identical copies in test mode. The caller is responsible for documenting test-set provenance and separation.

The output directory receives `report.md`, `report.json`, `accuracy-vs-size.svg` and `pareto.svg`. The JSON includes the case and response file SHA-256 digests, input paths and run IDs. Each plotted point carries its run ID. The same inputs and arguments regenerate the same files.

## Input and scoring

The case JSONL requires a unique string `id` and a schema-valid `expected` object. Give related cases the same string `group`. A missing group defaults to the case ID. The supplied data also include the runner's `prompt` field.

Each raw JSONL line holds one request trial. The following line illustrates the format.

```json
{"id":"d01","response":"{\"tool\":\"temperature\",\"room\":2}","latency_ms":75.2,"tokens":12,"status":"ok"}
```

Record all cases, including timeouts, errors and truncated generations. The accepted statuses are `ok`, `timeout`, `error` and `truncated`. Record elapsed milliseconds and the total generated token count for the request, including any retry cost. Optional measurements include `peak_rss_kib`, `ttft_ms` and paired `token_nll` and `nll_tokens`. The latter fields contain the sum of negative natural-log probabilities and the number of tokens scored on identical held-out text. Additional runner fields are accepted.

Trials can be interleaved. Every case needs the same number of trials within a run. The first occurrence of each case determines accuracy and token efficiency. Remaining occurrences contribute repeat timing and resource observations. Unknown IDs, missing cases and unequal repeat counts within a run raise an error.

An `ok` response must parse as one JSON object with the exact fields for its tool. `temperature` and `humidity` require an integer `room` from 1 to 3. `light` also requires a JSON boolean `on`. A correct abstention is `{"tool":"none"}` for an unsupported request. Duplicate keys, Markdown fences, additional text and wrong types fail scoring. The report counts failures by cause and shows supported calls, correct abstentions and schema-valid wrong calls on unsupported requests separately, alongside overall diagnostic totals.

## Interpret the report

- **Accuracy and uncertainty.** Accuracy thresholds, paired loss, 95% confidence intervals, retention evidence, gate status and Pareto eligibility apply to supported requests alone (`expected.tool != "none"`). Overall totals, abstentions and wrong calls on unsupported requests are reported separately as diagnostics so refusals cannot inflate scores or hide failed device calls. Unsupported abstention failures (`wrong_call_on_unsupported` or other failures on unsupported requests) are a mandatory disclosure and a bar to real actuation; no separate quantitative threshold is applied without approval. Loss in percentage points is the reference supported success rate minus the candidate supported success rate. The reference itself must reach the milestone on supported requests to establish a qualifying baseline. If the reference fails the milestone on supported requests, it receives `below_milestone`, same-device candidates receive `accuracy_gate` and `retention_evidence` equal to `reference_below_milestone` (retention evidence is withheld; observed paired differences and intervals remain descriptive only), and neither is eligible for the Pareto frontier. When the reference meets the milestone, each same-device candidate must reach the milestone and the reference rate minus five points, and must also have a paired 95% loss interval whose upper endpoint is at most five points. An interval entirely above five points misses the retention target. An interval spanning the decision is inconclusive. If a sample has no supported requests, `supported.accuracy_pct`, `loss_pp`, `loss_interval_95_pp` and `interval_method` are `null`, `retention_evidence` and `accuracy_gate` are `no_supported_cases`, and `pareto` is `ineligible`. Development and fixture results are diagnostic.
- **Interval assumptions.** For independently and identically sampled singleton supported tasks, the interval uses simultaneous Clopper–Pearson bounds for the two discordant probabilities, with four one-sided 1.25% tails. With any repeated supported group, it uses a conservative Hoeffding bound on independent group sums, weighted by each group's supported-case count. Groups containing only unsupported requests are excluded. The estimand is the case-weighted mean expected loss for the supplied supported-request group design. Group members may be dependent. The study must justify independent groups or, for singleton exact bounds, independently and identically sampled task pairs. Repeated timing trials add zero accuracy observations.
- **Efficiency and latency.** As a diagnostic, `first_trial_tokens_per_success` divides total generated tokens across all first-trial requests (including failed requests and any retry cost) by total first-trial successes across all cases (`correct_call + correct_abstention`, including correct abstentions on unsupported requests; `null` when zero successes). Paired token totals (`reference_tokens_on_joint_successes`, `candidate_tokens_on_joint_successes`) sum first-trial tokens strictly on the supported cases where both runs achieve `correct_call`. For each run the JSON shows available time-to-first-token and throughput distributions, all-status and successful-status latency, and elapsed-time medians by repeat. P95 uses the nearest-rank rule. Effective throughput includes the first-token wait. Post-first-token throughput uses `(tokens - 1) / (latency - TTFT)` when both terms are positive. Prediction quality uses first trials with `ok` status and reported NLL, weighting by token count. Zero successes and missing metrics are represented with JSON null where a rate or distribution is undefined. Compare token-based metrics only with the same tokenizer and comparable measurement coverage.
- **Pareto membership.** Compare runs that qualified on supported requests on the same device and workload by model bytes, median elapsed time across all recorded requests and peak RSS. Peak RSS is the maximum of the run-level and available trial observations. A run is dominated when a qualifying peer is at least as good in every cost and strictly better in one. Equal-cost runs and tradeoffs remain on the frontier. Runs from a different device than the reference are shown with their measurements, have `paired_vs_reference: null`, `accuracy_gate: reference_on_other_device`, and `pareto: ineligible`, and are excluded from the paired comparison table and retention evidence. The JSON flags strictly reversed latency rankings across corresponding repeats where two runs share a device, workload and repeat count. `accuracy-vs-size.svg` plots first-trial supported accuracy against model size and omits points when no supported requests are present.

## Render a training curve

```sh
python3 evaluation/learning.py \
  --run-id laptop-tune-01 --input /path/to/learning.csv --out /tmp/learning.svg
```

The required CSV header is `phase,step,train_loss,dev_loss`. Each row must supply at least one finite, nonnegative loss. Steps are nonnegative integers and unique within each phase. Blank loss cells allow the two series to be logged at different intervals. The SVG shows a panel per phase with its recorded steps and run ID.

## Run the checks

```sh
python3 -m unittest discover -s evaluation
```

The CLI checks use synthetic trials and temporary output under `/tmp`.
