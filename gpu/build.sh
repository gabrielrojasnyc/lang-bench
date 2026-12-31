#!/usr/bin/env bash
# Prepares the inputs, then builds the bridges and all six implementations with ordinary release settings.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh

bridge/build.sh
prepare/prepare.sh > /dev/null

(cd implementations/cpp && cmake -S . -B build > /dev/null && cmake --build build -j > /dev/null)
(cd implementations/rust && cargo bench --quiet --no-run)
(cd implementations/go && mkdir -p build && go test -c -o build/detection ./detection && go test -c -o build/generation ./generation)
(cd implementations/java && mvn --quiet --batch-mode package)
(cd implementations/node && npm ci --silent)
(cd implementations/python && uv sync --quiet --frozen)
echo "built all implementations"
