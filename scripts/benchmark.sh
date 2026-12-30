#!/usr/bin/env bash
# Reproducible benchmark of the running compose deployment.
# Usage: scripts/benchmark.sh [--out results/<name>] [--label <text>]
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=.venv-test
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.13 "$VENV"
  uv pip install --python "$VENV" -r tests/integration/requirements.txt
fi

exec "$VENV/bin/python" tests/integration/bench.py "$@"
