#!/bin/sh
# Entrypoint for the wyoming-tinyasr container.
# With explicit arguments (--fetch-models, --probe, --healthcheck, --version) the binary is
# executed directly; with no arguments it optionally provisions models and serves.
set -e
BIN=/app/wyoming-tinyasr
if [ "$#" -gt 0 ]; then
    exec "$BIN" "$@"
fi
if [ "${AUTO_DOWNLOAD:-true}" = "true" ]; then
    "$BIN" --fetch-models
fi
exec "$BIN" --serve
