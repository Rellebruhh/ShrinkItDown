# Rule-Based Baseline (`sid-baseline`)

A compact, transparent C++17 rule-based parser providing a zero-model control baseline for the ShrinkItDown single-step room-tool protocol defined in [evaluation/README.md](../evaluation/README.md).

It reads one English request per line from `stdin`, emits one strict JSON object line per request to `stdout` (no metrics, no extra text, no real device commands), and returns `{"tool":"none"}` when its rules detect an ambiguous, negated, incomplete, or unsupported request.

## Output Schema

- `{"tool":"temperature","room":1}` (`room` integer `1`–`3`)
- `{"tool":"humidity","room":1}` (`room` integer `1`–`3`)
- `{"tool":"light","room":1,"on":true}` (`room` integer `1`–`3`, `on` JSON boolean)
- `{"tool":"none"}` (abstention / rejection)

## Offline Build and Test

Requires CMake >= 3.20 and a C++17 compiler (standard library only, no network).

Standalone build:

```sh
cmake -S baseline -B /tmp/sid-baseline-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/sid-baseline-build --parallel 1
ctest --test-dir /tmp/sid-baseline-build --output-on-failure
```

Integrated via root `CMakeLists.txt`:

```sh
cmake -S . -B /tmp/sid-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/sid-build --parallel 1
ctest --test-dir /tmp/sid-build -R '^baseline\.' --output-on-failure
```

Run interactively or in a pipeline:

```sh
printf 'What is the temperature in room 2?\nTurn on the light in room 1.\n' \
  | /tmp/sid-baseline-build/sid-baseline
```

`--help` prints brief usage and exits `0`; unexpected CLI flags exit non-zero.

## Design Summary

- Normalizes ASCII text (and UTF-8 curly apostrophe `’`) to lowercase, trims trailing `\r`, and rejects control characters, embedded newlines, non-ASCII bytes, `%`, semicolons, and JSON/code delimiters.
- Requires exactly one tool intent (`temperature`/`temp`, `humidity`/`humid`, or `light`/`lights`/`lamp`/`lamps`), exactly one `room` reference, and exactly one numeric token in the input that directly attaches to `room` (`room 2`, `room no. 2`, `room num 2`, `room number 2`, `2nd room`, `second room`) with integer value `1`–`3`.
- For `light`, requires an unambiguous `on` or `off` cue and rejects status queries (since the protocol has no read-light tool).
- Conservatively rejects negations/cancellations (allowing `no` only in `room no. <N>`), conditionals, multi-clause conjunctions, plural/named/quantified locations, unsupported devices/actions/units, temporal/aggregate phrasing, and conflicting polarities.

## Known Limitations

- Purely lexical/positional rules: no coreference, paraphrase understanding, spell correction, or semantic disambiguation beyond explicit keyword checks.
- Requires an explicit `room` keyword adjacent to a single room identifier in `1`–`3`; bare numbers like `"turn on light 2"` and named rooms like `"kitchen"` are rejected.
- Intentionally rejects compound, conditional, or conjunction-bearing sentences (even benign ones containing `and`, `or`, `but`, or `not`) to favor conservative abstention over erroneous calls.
- Rejects non-ASCII text (other than UTF-8 `’`), embedded newlines, and requests that include units, extra numbers, or unsupported modifiers (for example, `"in Fahrenheit"` or `"for 3 minutes"`).
- Does not measure latency, tokens, or RSS, and performs no device actuation; evaluation runners must wrap its stdout lines with protocol timing/manifest metadata if scored with `evaluation/report.py`.
- Unit tests cover independent synthetic examples only; no dev/test dataset tuning or evaluation experiments are included.
