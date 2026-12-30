#!/usr/bin/env bash
# Regenerate tests/fixtures/ with the upstream Python reference pipeline.
# Requires the pinned models in models/ (see models/manifest.json; run scripts/download-models.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=.venv-fixtures
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.13 "$VENV"
  uv pip install --python "$VENV" "onnxruntime==1.32.0" "numpy==2.6.0" "scipy==1.18.1" \
    "misaki==0.9.4" "espeakng-loader" "phonemizer-fork" "wyoming==1.12.0"
fi

exec "$VENV/bin/python" scripts/gen_fixtures.py "$@"
