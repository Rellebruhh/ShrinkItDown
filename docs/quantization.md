# Quantization & Model Provenance

This document records the pinned upstream artifacts, quantization commands, dev build readouts, format verification, and known limitations for the local GGUF model variants.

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

## Dev Preparation Readout

Recorded from the dev build (`variants-M4wqls99`):

| Artifact | Size (bytes) | Tensor payload / BPW | Quantize / Compute Time | SHA-256 |
| --- | ---: | --- | --- | --- |
| `evaluation/data/calibration.txt` | 1,444 | 33 lines, 178 words | — | `d90b876b8d648f3705d8cd2fcb1859bcde85f493032c2231822206efe2a8985b` |
| `.local/models/f16.gguf` | 270,885,952 | `256.63 MiB` (`16.0042 BPW`) | — | `f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57` |
| `q8.gguf` | 144,815,936 | `136.40 MiB` (`8.5061 BPW`) | `984.83 ms` | `b40f949f344303671dabddbc1b8907acf8d14f2dcb94c4d645b3eefdc33dcc21` |
| `q4.gguf` | 77,576,000 | `72.27 MiB` (`4.5072 BPW`) | `658.80 ms` | `2439c879e822c9326d9702d8d620e7397b6dd10b3ea2dc8f1a555a0ff1fd9e58` |
| `importance.gguf` | 1,289,216 | `210` entries, `3` chunks | `0.34 s/pass` | `504328b2e29a1678c6644bd04410426392a4edb61c0d1c71aeeb6870d5ec6e5f` |
| `q4cal.gguf` | 77,576,192 | `72.27 MiB` (`4.5072 BPW`) | `2165.70 ms` | `2007fb087a64d88db999346b31572905920ebacdf02b8c0fb7c11e87863771fc` |

### GGUF v3 Format Verification

`tools/check_formats.py` verifies GGUF v3 headers without external dependencies:

```bash
python3 tools/check_formats.py .local/models/q4.gguf .local/models/q4cal.gguf
```

For the dev artifacts, both `q4.gguf` (`33` metadata KV entries, `77,576,000` bytes) and `q4cal.gguf` (`37` metadata KV entries, `77,576,192` bytes) report `272` tensors with identical names, order, dimensions, and exact quant types (`F32=61`, `Q4_0=211`). The `+192`-byte difference comes solely from the extra imatrix metadata KV entries in `q4cal.gguf`.

## Calibration Limitations

1. **Tiny calibration excerpt**: `evaluation/data/calibration.txt` is only `33` lines (`1,444` bytes) of room-tool request/response pairs, which `llama-imatrix` processes in just `3` chunks (`n_ctx=128`, `batch_size=128`, `n_seq=1`). Activation statistics from 3 chunks are narrow and high-variance; `q4cal.gguf` reflects this small in-domain excerpt rather than a broad general-purpose calibration set.
2. **Missing `token_embd.weight` importance data**: During `q4cal.gguf` quantization, `llama-quantize` loaded `210` importance matrix entries and logged:
   `llama_model_quantize_impl: did not find imatrix data for token_embd.weight`.
   As a result, `token_embd.weight` (`[576, 49152, 1, 1]`, `54.00 MiB -> 15.19 MiB`) is quantized to `Q4_0` without imatrix weighting, while the remaining quantized tensors use the computed importance matrix.
