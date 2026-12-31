#!/usr/bin/env bash
# Turns the downloads into the exact bytes and token ids that every language starts from.
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
source ../versions.env
STEPS=256
DATA=../data
mkdir -p "$DATA" build

if [[ ! -f $DATA/photos.rgb ]]; then
  uv run --quiet --frozen python photos.py "$LANG_BENCH/.downloads/coco-val2017.zip" "$DATA/photos.rgb"
fi
echo "$PHOTOS_SHA256  $DATA/photos.rgb" | sha256sum -c --quiet -

LLAMA_BIN="$LLAMA_ROOT/build/bin"
g++ -std=c++20 -O2 -Wall -Wextra -I "$LLAMA_ROOT/include" -I "$LLAMA_ROOT/ggml/include" -o build/prompts prompts.cpp \
  -L "$LLAMA_BIN" -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA_BIN"
build/prompts "$LANG_BENCH/models/qwen3-1.7b-q8_0.gguf" prompts.txt "$STEPS" "$DATA/prompts.txt" "$DATA/expected_tokens.txt"
