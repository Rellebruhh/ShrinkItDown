# ShrinkItDown

ShrinkItDown studies whether small language models can choose a tool and supply its
arguments on constrained devices. The target is the Linux processor of a 2 GB
Arduino UNO Q. Requests cover temperature, humidity and lights in three simulated
rooms. A model should decline ambiguous or unsupported requests. No tool controls
a physical device.

## First run on a Linux host

Install CMake 3.20 or later, C and C++17 compilers, and Python 3.10 or later.
The following checks run offline with the Python standard library. No board,
model download or GPU is required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build/training/sid-train export-corpus build/synthetic-v2 --corpus synthetic-v2
python3 tools/check_splits.py build/synthetic-v2
python3 tools/score_rules.py
```

Open `build/rules-dev/README.md` for scores and the category chart. Inspect
`outcomes.jsonl` alongside the [development cases](evaluation/data/dev.jsonl).
For example, an extra light switch field makes a temperature call invalid even
if the room is correct. The [rule parser](baseline/README.md) provides a
control without learned weights.

## Experiments

- **Training.** The [C++ decoder](training/README.md) learns the next character.
  [Synthetic v2](training/V2.md) separates training and development wording
  patterns. The [paired pilot](docs/pretraining-pilot.md) tests whether reading
  prose before tuning improves performance on unfamiliar tool requests.
- **Compression.** Follow the [quantization guide](docs/quantization.md) to
  compare formats derived from one checkpoint. The [board guide](docs/board.md)
  covers optional hardware checks.
- **Scoring.** Read the [protocol](docs/protocol.md) and
  [evaluator guide](evaluation/README.md) before interpreting scores. The bundled
  examples are for development. Use separate, unseen cases for final evaluation.
- **Formal check.** With the [pinned Lean toolchain](formal/README.md) installed,
  add `-DSID_TEST_LEAN=ON` when configuring CMake. The proof covers a rounding
  property. Model accuracy and runtime behavior require experiments.

## Keeping experiments local

Keep checkpoints, logs, manuscripts and raw outputs under ignored directories
such as `runs/`, `reports/`, `paper/`, `research/` and `.local/`. Review
`git diff --cached` before sharing. Logs can contain local paths, device
identifiers or prompts. Never commit credentials or private evaluation sets.
