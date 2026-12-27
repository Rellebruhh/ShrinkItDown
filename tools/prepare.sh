#!/usr/bin/env bash
# Download only pinned, public assets. All outputs are local and ignored by Git.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local/{tools,models,cache}
fetch() {
    local path=$1 sha=$2 url=$3
    if [[ ! -e "$path" ]]; then
        curl -fLSs --retry 2 --proto '=https' --proto-redir '=https' "$url" -o "$path.partial"
        printf '%s  %s\n' "$sha" "$path.partial" | sha256sum -c -
        mv "$path.partial" "$path"
    fi
    printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
}
tag=b13729
for arch in x64 arm64; do
    sha=13beb4f4e63e957da0488131eaf19358097f2870ecb690e42eac845575c65d9e
    if [[ "$arch" == arm64 ]]; then
        sha=9529997e39e36e0be8deb77e5bcb1c932148e1c433cbb5008878c7ed8258e5c8
    fi
    fetch ".local/cache/$arch.tar.gz" "$sha" "https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-bin-ubuntu-$arch.tar.gz"
    mkdir -p ".local/tools/$arch"
    tar -xzf ".local/cache/$arch.tar.gz" --strip-components=1 -C ".local/tools/$arch"
done
fetch .local/models/f16.gguf f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57 \
    https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-f16.gguf
