#!/usr/bin/env bash
# Verifies every implementation, times them all, and writes the report. Extra arguments go to harness/run.py.
set -euo pipefail
cd "$(dirname "$0")"
source ../toolchain/env.sh
source ../toolchain/versions.env

python=(uv run --no-project --python "$PYTHON_VERSION" python)
"${python[@]}" harness/verify.py
"${python[@]}" harness/run.py "$@"
"${python[@]}" harness/report.py
