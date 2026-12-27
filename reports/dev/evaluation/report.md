# Development sample room-tool report

Workload **room-tool-single-step-5shot-t0-n40-c512-t2** · Reference **demo-host-f16**

The milestone is 80% and the retention limit is 5 percentage points on supported requests. Overall totals, abstentions, and unsupported wrong calls are diagnostics; unsupported abstention failures are a mandatory disclosure and a bar to real actuation (no separate quantitative threshold is applied).

| Run | Device | Overall (diagnostic) | Supported calls | Correct abstentions | Wrong calls on unsupported | Gate | Pareto |
| --- | --- | --- | --- | --- | --- | --- | --- |
| demo-host-f16 | laptop-x86_64-dev | 6/16 (37.50%) | 6/12 (50.00%) | 0/4 | 1/4 | below_milestone | ineligible |
| demo-host-q8 | laptop-x86_64-dev | 6/16 (37.50%) | 6/12 (50.00%) | 0/4 | 1/4 | reference_below_milestone | ineligible |
| demo-host-q4 | laptop-x86_64-dev | 2/16 (12.50%) | 2/12 (16.67%) | 0/4 | 1/4 | reference_below_milestone | ineligible |
| demo-host-q4cal | laptop-x86_64-dev | 5/16 (31.25%) | 5/12 (41.67%) | 0/4 | 1/4 | reference_below_milestone | ineligible |

| Run | Supported loss vs reference (pp) | Paired 95% interval (pp) | Became failures | Became successes | Retention evidence |
| --- | --- | --- | --- | --- | --- |
| demo-host-q8 | 0.00 | [-30.59, 30.59] | 0 | 0 | reference_below_milestone |
| demo-host-q4 | 33.33 | [-22.50, 68.71] | 4 | 0 | reference_below_milestone |
| demo-host-q4cal | 8.33 | [-30.49, 42.68] | 1 | 0 | reference_below_milestone |

Retention evidence is withheld because reference **demo-host-f16** is below the 80% milestone on supported requests; observed paired differences and intervals above are descriptive only.

| Run | Model bytes | Peak RSS (KiB) | Median latency (ms) | P95 latency (ms) | Repeats per case |
| --- | --- | --- | --- | --- | --- |
| demo-host-f16 | 270885952 | 323408 | 567.62 | 631.98 | 1 |
| demo-host-q8 | 144815936 | 199528 | 414.81 | 477.01 | 1 |
| demo-host-q4 | 77576000 | 207352 | 307.42 | 371.73 | 1 |
| demo-host-q4cal | 77576192 | 207528 | 393.86 | 493.86 | 1 |

No runs qualified for the Pareto frontier.

See [report.json](report.json) for case outcomes, interval methods, token efficiency, time to first token, prediction quality coverage, and repeat timing.

[Supported accuracy versus size](accuracy-vs-size.svg) · [Peak RSS versus latency](pareto.svg)
