# Does prose pretraining help the model learn room tools?

**Example development experiment.** This pilot is separate from the board compression comparison. Its purpose is to decide where the next training effort should go. All devices and tool calls are simulated.

## Design

Use the C++ character-level decoder and the same synthetic-v2 corpus in both conditions. Hold entire wording patterns out of training. Keep the 16 project screening requests and any future test set separate. Review the actual split exports for exact overlap before interpreting results.

| Condition | Prose updates | Tool updates | Purpose |
|---|---:|---:|---|
| Tuning alone | 0 | 1,500 | Estimate what tool examples teach by themselves |
| Pretraining followed by tuning | 1,000 | 1,500 | Estimate the effect of starting from prose-trained weights |

- Pair runs by seeds 7, 13 and 29. Use two layers, width 64, four attention heads and a 96-character context. Increase context to 128 in both conditions only if an example will not fit. This small model makes repeats affordable before scaling up.
- Match initial weights, tuning examples and their order within each pair. Start tuning with fresh Adam state in both conditions. Use the same sampling policy and learning rates. The treatment has 1,000 additional updates. This design estimates the benefit of adding that stage, without claiming superiority at equal compute.
- Use the fixed final checkpoint at 1,500 tuning steps. Plot earlier losses to diagnose overfitting. Do not pick the best checkpoint after seeing its task score. Record incomplete runs explicitly. Rerun an interrupted job from its verified checkpoint.
- Use one CPU thread per run and sequential execution. Save run settings, hashes, raw outputs, learning curves and observed time. No external training service or billable compute.

## What counts

The primary outcome is the percentage of supported, held-out tool requests answered correctly by greedy decoding. Require exact fields, types, tool and values under the common scorer. No JSON repair. For each seed subtract the tuning-only score from the pretrained score in percentage points. Report all pairs, including negative differences. Summarize with the mean difference only after all pairs finish.

Separately report correct abstentions, wrong actions, empty and malformed answers, and held-out character loss. A correct abstention never increases supported accuracy. Repeated seeds measure training variability on the same requests. They do not multiply the number of independent tasks. No formal significance, hardware performance, retention or general intelligence claim follows from this pilot.

If held-out loss improves and exact task accuracy stays low, inspect mistakes by tool and argument before spending more updates. If training loss falls while held-out loss rises, investigate coverage and overfitting. Any redesign gets a new run ID and fresh evaluation examples.

## Reproduce the comparison

Build from the repository root as described in the [quick start](../README.md).
Use an empty run directory. Each pair uses the same seed and tuning budget.

```sh
set -e
mkdir -p runs
mkdir runs/paired-demo
for seed in 7 13 29; do
  build/training/sid-train pilot "runs/paired-demo/scratch-s$seed" 0 1500 64 "$seed" 2 4 96 --corpus synthetic-v2
  build/training/sid-train pilot "runs/paired-demo/pretrain-s$seed" 1000 1500 64 "$seed" 2 4 96 --corpus synthetic-v2
done
python3 tools/compare_pretraining.py --root runs/paired-demo
```

Read `runs/paired-demo/report.md` with the individual predictions and learning
curves. The report withholds the mean when the planned pairs are incomplete.
