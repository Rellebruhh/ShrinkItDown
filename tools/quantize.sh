#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Each build starts from the same F16 artifact. Never re-quantize a smaller file.
root=.local/models
bin=.local/tools/x64
data=evaluation/data/calibration.txt
[[ $(uname -m) == x86_64 ]] || { echo 'Run on the x86-64 Linux host.' >&2; exit 1; }
printf '%s  %s\n' f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57 "$root/f16.gguf" | sha256sum -c -
mkdir -p "$root/builds"
out=$(mktemp -d "$root/builds/variants-XXXXXXXX")
echo "Quantizer logs: $out"
exec 3>&1
exec >"$out/prepare.log" 2>&1
set -x
"$bin/llama-quantize" --pure "$root/f16.gguf" "$out/q8.gguf" Q8_0 2
"$bin/llama-quantize" --pure "$root/f16.gguf" "$out/q4.gguf" Q4_0 2
"$bin/llama-imatrix" -m "$root/f16.gguf" -f "$data" -c 128 -b 128 -ub 128 -t 2 -ngl 0 --no-ppl -o "$out/importance.gguf"
"$bin/llama-quantize" --pure --imatrix "$out/importance.gguf" "$root/f16.gguf" "$out/q4cal.gguf" Q4_0 2
sha256sum "$data" "$root/f16.gguf" "$out"/*.gguf >"$out/SHA256SUMS"
for format in q8 q4 q4cal; do
    ln -sfn "${out#"$root/"}"/"$format.gguf" "$root/$format.gguf"
done
cat "$out/SHA256SUMS" >&3
