#!/usr/bin/env bash
# Provision the pinned model assets into ./models/<service> using the service's own provisioner.
# Usage: scripts/download-models.sh [tinyasr] [paradee]   (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."

SERVICES=("$@")
if [ ${#SERVICES[@]} -eq 0 ]; then
  SERVICES=(tinyasr paradee)
fi
for svc in "${SERVICES[@]}"; do
  case "$svc" in
    tinyasr|paradee) ;;
    *) echo "error: unknown service '$svc' (expected tinyasr or paradee)" >&2; exit 2 ;;
  esac
done

echo "==> building images (needed to run the provisioner)"
docker compose build "${SERVICES[@]}"

for svc in "${SERVICES[@]}"; do
  echo "==> provisioning models for $svc"
  # Compose passes explicit arguments straight to the container binary (overrides the default --serve CMD).
  docker compose run --rm --no-deps "$svc" --fetch-models
done

echo "==> installed model files:"
ls -l models/tinyasr models/paradee
