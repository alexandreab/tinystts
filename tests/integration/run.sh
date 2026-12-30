#!/usr/bin/env bash
# Run the python integration test suite in a pinned virtualenv.
# Usage: tests/integration/run.sh [pytest args...]
set -euo pipefail
cd "$(dirname "$0")/../.."

VENV=.venv-test
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.13 "$VENV"
  uv pip install --python "$VENV" -r tests/integration/requirements.txt
fi

exec "$VENV/bin/python" -m pytest -c tests/integration/pytest.ini tests/integration "$@"
