#!/usr/bin/env bash
# Builds one small shared library per engine.
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
mkdir -p build
FLAGS=(-std=c++20 -O3 -Wall -Wextra -shared -fPIC)
LLAMA_BIN="$LLAMA_ROOT/build/bin"

g++ "${FLAGS[@]}" -isystem "$ORT_INCLUDE" -o build/libdetector.so detector.cpp \
  -L "$ORT_LIB" -l:libonnxruntime.so.1 -Wl,-rpath,"$ORT_LIB"
g++ "${FLAGS[@]}" -isystem "$LLAMA_ROOT/include" -isystem "$LLAMA_ROOT/ggml/include" -o build/libgenerator.so generator.cpp \
  -L "$LLAMA_BIN" -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA_BIN"
