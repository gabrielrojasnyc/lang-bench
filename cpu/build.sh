#!/usr/bin/env bash
# Builds the reference and all six implementations with ordinary release settings.
set -euo pipefail
cd "$(dirname "$0")"
source ../toolchain/env.sh

mkdir -p reference/build
gcc -O3 -I "$LANG_BENCH/.toolchains/llama2.c" -o reference/build/reference reference/reference.c -lm

(cd implementations/cpp && cmake -S . -B build > /dev/null && cmake --build build -j > /dev/null)
(cd implementations/rust && cargo build --quiet --release && cargo bench --quiet --no-run)
(cd implementations/go && mkdir -p build && go build -o build/tokens ./cmd/tokens && go test -c -o build/bench .)
(cd implementations/java && mvn --quiet --batch-mode package)
(cd implementations/node && if [[ -f package-lock.json ]]; then npm ci --silent; else npm install --silent; fi)
(cd implementations/python && uv sync --quiet)
echo "built all implementations"
