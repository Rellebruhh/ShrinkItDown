# ShrinkItDown CPU trainer

Build with CMake 3.20 or later and a C++17 compiler. The trainer uses the C++ standard library and a single CPU thread.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 1 --target sid-train
build/training/sid-train pilot /tmp/sid-pilot 60 180 32 7
build/training/sid-train generate /tmp/sid-pilot/tuned.sid 'Read the temperature in room 2.'
```

The pilot arguments are output directory, pretraining updates, tuning updates, model width, and seed. Supply a new or empty output directory. The starter run uses two layers, four heads, a 96-token context, and 34,176 trainable parameters. The final three optional positional arguments set layers, heads, and context. This larger shape has 825,856 parameters. Its proposed update counts are a starting point for measuring a training budget.

```sh
build/training/sid-train pilot /tmp/sid-825k 200 400 128 7 4 4 96
```

Generation prints the raw greedy completion followed by a newline. The model can produce invalid JSON or the wrong call. Generation stops on EOS, after 64 new characters, or at the context limit. Requests use printable ASCII.

## Resume

Each phase saves progress at its baseline, every 10 updates, and at completion. After an interruption, training restarts from the last saved update. For a planned pause, add `--max-updates N` to either command to save after at most another `N` updates. Resume in the original output directory.

```sh
build/training/sid-train pilot /tmp/sid-interrupted 60 180 32 7 --max-updates 73
build/training/sid-train resume /tmp/sid-interrupted
```

`progress.sid` stores the weights, Adam moments and update count, sampler state, phase counters, configuration, and learning history. `pretrain.sid` and `tuned.sid` are the phase-end model snapshots accepted by `generate`. Checkpoints use native binary scalar representation. Use the same trainer build on the same platform for a deterministic resume and a single process per output directory.

## Model and data

The model uses learned token and position embeddings, pre-normalized residual blocks, scaled dot-product causal multihead attention, a 4× ReLU feed-forward network, and a linear output head. The vocabulary has 95 printable ASCII characters plus BOS and EOS. Each update uses one randomly sampled example, exact backpropagation, and Adam with global gradient-norm clipping. Pretraining predicts the next character through EOS in each synthetic sentence. Tuning continues from the pretrained weights and optimizer, attends to the entire preceding request and response prefix, and supervises the response and EOS.

The trainer uses only the built-in original synthetic data in [data.hpp](data.hpp). The held-out dev text uses separate sentences. Tool development requests use separate wording and include held-out combinations such as room 3 humidity and room 1 lights off. The project evaluation data is never loaded. Tool requests and predicted calls describe simulated devices.

The supervised targets are single JSON objects. Temperature and humidity take a numeric `room` from 1 through 3. Light takes the same `room` and a Boolean `on`. Unsupported requests target `{"tool":"none"}`.

## Outputs

| File | Contents |
| --- | --- |
| `config.json` | Model shape, training settings, and built-in corpus version |
| `learning.csv` | `phase,step,train_loss,dev_loss` |
| `validation.csv` | Held-out language and tool losses at initialization, after pretraining, and after tuning |
| `pretrain-dev.txt`, `tune-dev.jsonl` | Exact held-out development data |
| `pretrain.sid`, `tuned.sid`, `progress.sid` | Phase snapshots and resumable run state |
| `predictions.jsonl` | Each dev request, expected JSON object, raw greedy output, and model stage |

Loss is cross-entropy in nats per supervised token. At step zero, train loss is token-weighted across that phase's training corpus. Later rows average the per-example losses since the preceding logged step. Dev loss is always token-weighted across the held-out examples. The 60/180 starter run is a smoke test for the pipeline. With seed 7 it reduced held-out tool loss from 4.83 after pretraining to 1.68 after tuning and matched 0 of 7 held-out tool calls with greedy decoding.

## Tests

Use an out-of-tree build to keep generated files out of the repository. The standalone configuration puts `sid-train` at the build directory's root.

```sh
cmake -S training -B /tmp/sid-training-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/sid-training-build --parallel 1
ctest --test-dir /tmp/sid-training-build --output-on-failure -j1
```

The numerical test covers causal prefix invariance, shifted response-only cross-entropy, finite-difference gradients across every parameter tensor, an Adam loss reduction, and checkpoint round-trip and truncation behavior. The CLI test compares uninterrupted training with resumes from the middle of pretraining and tuning and checks that raw generation equals the saved dev prediction.
