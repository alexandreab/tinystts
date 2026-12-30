#!/usr/bin/env bash
# End-to-end smoke test against the compose deployment.
# Usage: scripts/smoke-test.sh [--no-build]
set -euo pipefail
cd "$(dirname "$0")/.."

NO_BUILD=0
if [ "${1:-}" = "--no-build" ]; then
  NO_BUILD=1
  shift
fi

if [ "$NO_BUILD" = "0" ]; then
  echo "==> docker compose up -d --build"
  docker compose up -d --build
else
  echo "==> docker compose up -d"
  docker compose up -d
fi

echo "==> waiting for both services to become healthy"
ok=0
for _ in $(seq 1 90); do
  s1=$(docker inspect -f '{{.State.Health.Status}}' wyoming-tinyasr 2>/dev/null || echo missing)
  s2=$(docker inspect -f '{{.State.Health.Status}}' wyoming-paradee 2>/dev/null || echo missing)
  if [ "$s1" = "healthy" ] && [ "$s2" = "healthy" ]; then
    ok=1
    break
  fi
  sleep 2
done
if [ "$ok" != "1" ]; then
  echo "error: services did not become healthy (tinyasr=$s1 paradee=$s2)" >&2
  docker compose logs --tail 40 || true
  exit 1
fi
echo "both services healthy"

echo "==> running pytest (all integration tests except network downloads)"
./tests/integration/run.sh -m "not network" "$@"

echo "==> smoke test passed"
