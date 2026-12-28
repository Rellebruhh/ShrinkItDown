# Quantization & Model Provenance

This document records the pinned upstream artifacts, quantization commands, format verification, and known limitations for the local GGUF model variants.

## Model & Tool Provenance

All external binaries and base weights are fetched and SHA-256-verified by `tools/prepare.sh` into `.local/` (gitignored):

- **Toolchain**: `llama.cpp` release `b13729` (`1.2.0-dev`, commit `a7309679f`)
  - `x64`: `https://github.com/ggml-org/llama.cpp/releases/download/b13729/llama-b13729-bin-ubuntu-x64.tar.gz`
    - SHA-256: `13beb4f4e63e957da0488131eaf19358097f2870ecb690e42eac845575c65d9e`
  - `arm64`: `https://github.com/ggml-org/llama.cpp/releases/download/b13729/llama-b13729-bin-ubuntu-arm64.tar.gz`
    - SHA-256: `9529997e39e36e0be8deb77e5bcb1c932148e1c433cbb5008878c7ed8258e5c8`
- **Base F16 Model**: `SmolLM2-135M-Instruct-f16.gguf`
  - URL: `https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-f16.gguf`
  - Pinned commit: `09816acd5d99df7be770d85ea30822623dab342c`
  - Local path: `.local/models/f16.gguf`
  - Size: `270,885,952` bytes (tensor payload `256.63 MiB`, `16.0042 BPW`)
  - SHA-256: `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57`

## Pinned Quantization Commands

`tools/quantize.sh` runs on `x86_64` Linux, verifies `.local/models/f16.gguf` against its pinned SHA-256, and derives every quantized variant directly from `f16.gguf` (never re-quantizing an already quantized file):

```bash
# 1. Q8_0 baseline
.local/tools/x64/llama-quantize --pure .local/models/f16.gguf "$out/q8.gguf" Q8_0 2

# 2. Standard Q4_0
.local/tools/x64/llama-quantize --pure .local/models/f16.gguf "$out/q4.gguf" Q4_0 2

# 3. Importance matrix from local calibration text
.local/tools/x64/llama-imatrix \
  -m .local/models/f16.gguf \
  -f evaluation/data/calibration.txt \
  -c 128 -b 128 -ub 128 -t 2 -ngl 0 --no-ppl \
  -o "$out/importance.gguf"

# 4. Calibrated Q4_0 using importance matrix
.local/tools/x64/llama-quantize --pure --imatrix "$out/importance.gguf" \
  .local/models/f16.gguf "$out/q4cal.gguf" Q4_0 2
```

## GGUF v3 Format Verification

`tools/check_formats.py` verifies GGUF v3 headers without external dependencies:

```bash
python3 tools/check_formats.py .local/models/q4.gguf .local/models/q4cal.gguf
```

Record tensor types and dimensions, file sizes, and SHA-256 digests for each run.
Check the quantizer log for missing importance data. A tensor without an entry
can use ordinary Q4 rounding even in the calibrated model. The bundled calibration
text covers a small set of room requests. Use a separate test set.

## Optional development screen

On a fresh x86-64 Linux checkout, review the third-party sources and their
licenses before downloading. The scripts store weights and executables in
`.local/`. Use a fresh output location for a new study so the frozen prompt
and prior records stay intact.

```sh
./tools/prepare.sh
./tools/quantize.sh
python3 tools/screen_baseline.py preregister --server .local/tools/x64/llama-server \
  --cases evaluation/data/dev.jsonl --out reports/baseline-v2
python3 tools/screen_quantized.py run --revision "$(git rev-parse HEAD)"
python3 tools/screen_quantized.py package
```

The four-format screen includes its own F16 reference. If a separate F16
checkpoint screen exists beside the saved prompt, packaging also checks
whether its outputs match. Review the generated records under `reports/quantized-v2/`.
