# Development sample room-tool report

Workload **room-tool-initial-check-incompatible-prompt** · Reference **check-host-f16**

The milestone is 80% and the retention limit is 5 percentage points on supported requests. Overall totals, abstentions, and unsupported wrong calls are diagnostics; unsupported abstention failures are a mandatory disclosure and a bar to real actuation (no separate quantitative threshold is applied).

| Run | Device | Overall (diagnostic) | Supported calls | Correct abstentions | Wrong calls on unsupported | Gate | Pareto |
| --- | --- | --- | --- | --- | --- | --- | --- |
| check-host-f16 | laptop-x86_64-dev | 0/16 (0.00%) | 0/12 (0.00%) | 0/4 | 0/4 | below_milestone | ineligible |

| Run | Model bytes | Peak RSS (KiB) | Median latency (ms) | P95 latency (ms) | Repeats per case |
| --- | --- | --- | --- | --- | --- |
| check-host-f16 | 270885952 | 323020 | 646.54 | 718.04 | 1 |

No runs qualified for the Pareto frontier.

See [report.json](report.json) for case outcomes, interval methods, token efficiency, time to first token, prediction quality coverage, and repeat timing.

[Supported accuracy versus size](accuracy-vs-size.svg) · [Peak RSS versus latency](pareto.svg)
