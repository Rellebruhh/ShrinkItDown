# Evaluating simulated tool calls

**Primary question.** How much supported-request accuracy changes when the
same model uses fewer bits per weight on the same device.

1. Separate training, calibration, development and final test cases. Audit for
   duplicates and shared templates. Freeze the final examples, scoring rule,
   settings and exclusion criteria before examining test outputs.
2. Compare each compressed model with its own F16 reference on identical
   requests. Match the prompt, context, decoding, runtime, hardware and workload.
   Record source revisions, input and model hashes, seeds, warm-ups and repeats.
3. Require valid JSON with exactly the expected tool, fields, types and values.
   Count errors and timeouts as failures. Score supported requests and correct
   abstentions separately. Disclose every unintended call on unsupported inputs.
4. Report the paired loss in percentage points as reference accuracy minus
   candidate accuracy. Show the paired 95% interval. For a five-point tolerance,
   an upper bound at or below five supports retention, a lower bound above five
   misses it, and an interval crossing five is inconclusive. Require the
   reference and candidate to meet the chosen absolute accuracy target too.
5. Report file bytes, peak memory, latency, generated tokens and speed separately.
   Repeated seeds on the same prompts measure variation in training. They do
   not increase the number of independent tasks.

Use the [evaluation tools](../evaluation/README.md) for raw-record formats,
uncertainty calculations and charts. A development screen cannot establish
deployment readiness. Keep failed and incomplete records alongside successes.
