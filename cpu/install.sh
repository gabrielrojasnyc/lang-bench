#!/usr/bin/env bash
# Downloads the C reference and the two small models. Run toolchain/install.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."
source cpu/versions.env
source toolchain/fetch.sh
mkdir -p .toolchains models

checkout https://github.com/karpathy/llama2.c "$LLAMA2C_COMMIT" .toolchains/llama2.c

MODELS=https://huggingface.co/karpathy/tinyllamas/resolve/$MODELS_COMMIT
fetch "$MODELS/stories15M.bin"              sha256 "$STORIES15M_SHA256"  models/stories15M.bin
fetch "$MODELS/stories260K/stories260K.bin" sha256 "$STORIES260K_SHA256" models/stories260K.bin
