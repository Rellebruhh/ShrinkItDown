# ShrinkItDown ~825K Synthetic Training Pilot (`scale-pilot-825k-s7`)

> **TINY SYNTHETIC PILOT — NOT CORRECTNESS OR DEPLOYMENT EVIDENCE**
>
> All training and development datasets used here are **tiny built-in synthetic corpora** from [`training/data.hpp`](../../training/data.hpp) (`builtin-synthetic-v1`: **24** pretrain train sentences, **4** pretrain dev sentences, **34** tune train pairs, **7** tune dev pairs). Project evaluation data is never loaded.
> - **Losses and synthetic dev outputs are not actual task correctness.** Decreasing training loss on 24–34 synthetic examples only exercises trainer execution, throughput, memory, checkpointing, and learning-curve generation.
> - **Laptop CPU only** (`x86_64` Linux, single CPU thread, `nice -n 19`) — not Arduino UNO Q target-hardware evidence.
> - **No binary checkpoints (`.sid`) are published.** Only SHA-256 digests and byte sizes are recorded.

## Configuration and Provenance

From [`config.json`](config.json) (exact copy from the run directory):

| Setting | Value |
| --- | --- |
| Run ID | `scale-pilot-825k-s7` |
| Corpus | `builtin-synthetic-v1` (tiny synthetic) |
| Shape | 4 layers, width 128, 4 heads, context 96, vocab 97 |
| Trainable parameters | `825,856` |
| Seed / optimizer / clip | `7` / `adam` / gradient-norm clip `1` |
| Schedule | `200` pretrain updates (`lr=0.002`), `400` tune updates (`lr=0.0015`), log interval `10` |
| Build | Release (`CMAKE_BUILD_TYPE=Release`), `c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`, CMake `4.2.3`, 1 CPU thread |
| Base git commit | `ea7c3e3526f553d59f94b682b2dc676064241573` (`training/` and `evaluation/` are untracked; exact versions pinned by SHA-256 below) |

Key source and binary SHA-256 digests (full list in [`manifest.json`](manifest.json)):

- `build/training/sid-train`: `c0c61ab07215f317a3189a37a357cb44af1dd9d9cc6ba0d2dd907d5140db4e0e`
- `training/model.cpp`: `31ee8c3ea25b6963b4f30b1d9be5080dc8b9df407085b2ccf067a5bd0b2d13c9`
- `training/train.cpp`: `8122bfe10d6d377bc8af7844bcb4f6ef2f5c7941b91a7e7e9bde9b303f34de8e`
- `training/data.hpp`: `16737020f1d1d1c64eebb8ef447645ab6571933a851e0176116a68730b6b8ea8`
- `evaluation/learning.py`: `581390f083cafc47b899cd776ca0a6e69bbd90a4c81598a21909290a71ae5a66`

## Commands, Throughput, and Resume Check

Executed on `x86_64` (`Linux 7.0.0-56-generic`, `11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz`, 1 thread, `nice -n 19`, `/usr/bin/time -v`), staying well under the 4-minute (`240 s`) cap. **0 timeouts, 0 failures.**

| Stage | Command | Updates | Wall (s) | User / Sys (s) | CPU % | Peak RSS (KiB) | Throughput | Exit |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| Probe (`0 → 10` pretrain) | `nice -n 19 build/training/sid-train pilot runs/scale-pilot-825k-s7 200 400 128 7 4 4 96 --max-updates 10` | 10 | 0.52 | 0.45 / 0.03 | 92% | 21,332 | incl. step-0 eval | 0 |
| Resume (`10 → 200` pretrain) | `nice -n 19 build/training/sid-train resume runs/scale-pilot-825k-s7 --max-updates 190` | 190 | 6.40 | 6.12 / 0.24 | 99% | 30,188 | 33.7 ms/update (`29.7/s`) | 0 |
| Resume (`0 → 400` tune) | `nice -n 19 build/training/sid-train resume runs/scale-pilot-825k-s7` | 400 | 31.13 | 29.79 / 1.30 | 99% | 48,116 | 77.8 ms/update (`12.8/s`) | 0 |
| **Total** | — | **600** | **38.05** | **36.36 / 1.57** | — | **48,116** | — | **0** |

Learning curve rendered with:

```sh
python3 evaluation/learning.py --run-id scale-pilot-825k-s7 --input runs/scale-pilot-825k-s7/learning.csv --out runs/scale-pilot-825k-s7/learning.svg
```

### Checkpoint Hashes (Binaries Excluded)

| Stage | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| After pretrain 10 | `progress.sid` | — | `5b515350f256ba66988983345c19dd8e5cfacc8ffe888806b86551fd28fea16a` |
| After pretrain 200 | `progress.sid` | — | `73b57148d930a37b15a2af1544d63ad0aefcc56a38767410583fb19864af0011` |
| After pretrain 200 | `pretrain.sid` | 9,910,300 | `2af1665c16d05a4ef60afabe42460c6e1b4dd728bcd2a3b058ac4a0604a4d513` |
| Final (tune 400) | `progress.sid` | 9,918,344 | `f28210bee3b1a8e799aa035bbd64f2610b0ebc57fc9c538bbff35ae5e3334cb4` |
| Final (tune 400) | `pretrain.sid` | 9,910,300 | `2af1665c16d05a4ef60afabe42460c6e1b4dd728bcd2a3b058ac4a0604a4d513` (unchanged) |
| Final (tune 400) | `tuned.sid` | 9,910,300 | `e9403aaa2cf33aadf8ebf740d40ff67ac4080ce94988cfc31cc7c272d0b7c1de` |

## Validation Losses and Learning Curve

From [`validation.csv`](validation.csv) and [`learning.csv`](learning.csv) (cross-entropy in nats per supervised token):

| Phase | Pretrain dev loss | Tune dev loss | Valid JSON objects (`n=7`) | Exact expected matches (`n=7`) |
| --- | ---: | ---: | ---: | ---: |
| `initial` | 4.9369 | 5.2138 | 0/7 | 0/7 |
| `pretrain` (200 steps) | 3.7113 | 7.4917 | 0/7 | 0/7 |
| `tune` (400 steps) | 8.0202 | 4.1219 | 1/7 | 0/7 |

- **Severe overfitting on tiny synthetic data:**
  - Pretrain train loss fell `4.9627 → 1.0401`, while pretrain dev loss bottomed at **`2.6413` (step 50)** and rose to **`3.7113` (step 200)**.
  - Tune train loss collapsed `7.2632 → 0.0760`, while tune dev loss bottomed at **`1.8357` (step 60)** and diverged to **`4.1219` (step 400)** (a `4.0458`-nat train–dev gap).
- **Forgetting of pretraining text:** Tuning drove `pretrain_dev_loss` from `3.7113` up to `8.0202` (worse than random init `4.9369`).
- **Curve:** [Training and development loss (`learning.svg`)](learning.svg) (`data-run-id="scale-pilot-825k-s7"`).

## Own Synthetic Dev Predictions (All 7 Cases, After Tune 400)

From [`predictions.jsonl`](predictions.jsonl) (which also stores `initial` and `pretrain` rows; all 7 tuned predictions matched `build/training/sid-train generate` byte-for-byte):

| # | Request | Expected JSON | Predicted raw greedy output | Status |
| --- | --- | --- | --- | --- |
| 1 | `Read the temperature in room 2.` | `{"tool":"temperature","room":2}` | `{"tool":"none"}` | valid JSON, wrong tool (`none`) |
| 2 | `Tell me the humidity for room 1.` | `{"tool":"humidity","room":1}` | `{"h:"l"nooone"toonon":2}` | malformed JSON |
| 3 | `Show the humidity reading for room 3.` | `{"tool":"humidity","room":3}` | `{":fafatum"room","rom":faalse}` | malformed JSON |
| 4 | `Please switch off the room 1 light.` | `{"tool":"light","room":1,"on":false}` | `` *(empty)* | empty output (immediate EOS) |
| 5 | `Make the light in room 3 come on.` | `{"tool":"light","room":3,"on":true}` | `` *(empty)* | empty output (immediate EOS) |
| 6 | `Could you darken room 2?` | `{"tool":"light","room":2,"on":false}` | `{"nonoool"":"huemidit","rom","n,"onue}` | malformed JSON |
| 7 | `Play a song in room 1.` | `{"tool":"none"}` | `{"nooone"tone"n":"nte}` | malformed JSON |

**Summary:** `0/7` exact expected matches (`0/6` supported, `0/1` unsupported), `1/7` valid JSON object (wrong abstention), `2/7` empty outputs, `4/7` malformed strings.

## Caveats and Timeouts/Failures

- **Timeouts / failures:** None (`0` timeouts, `0` non-zero exits across all 3 training segments and `evaluation/learning.py`).
- **Tiny synthetic corpus:** Scaling from 34K to 825K parameters on only 24 pretrain sentences and 34 tune pairs rapidly memorizes the training set; larger, more diverse data (not more updates on this corpus) is required before evaluating generalization or correctness.
- **Resume parity caveat:** `--max-updates` pause and `resume` worked cleanly at pretrain step `10` and the `200/0` phase boundary, and `pretrain.sid` stayed identical across tuning; no separate uninterrupted control run was executed here to verify byte-for-byte hash equivalence (covered by the trainer CLI test).
- **Single run, single seed (`7`):** No hyperparameter tuning or multi-seed variance estimate was performed.
- **Hardware scope:** Single-threaded CPU throughput (`33.7 ms/update` pretrain, `77.8 ms/update` tune, `47.0 MiB` peak RSS) applies only to this laptop CPU build, not deployment hardware.
- **Checksums:** Verify all published files in this directory with `(cd reports/training-pilot && sha256sum -c SHA256SUMS)`.
