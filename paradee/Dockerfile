# syntax=docker/dockerfile:1.7
# wyoming-paradee — Paradee-8M pt-BR TTS Wyoming server (multi-stage, amd64 + arm64)

FROM rust:1-slim-trixie AS builder
WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ libc6-dev libespeak-ng1 \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY models/manifest.json ./models/manifest.json
COPY tinyasr ./tinyasr
COPY paradee ./paradee
# ort-sys downloads the pinned ONNX Runtime static library during this build step.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p wyoming-paradee \
    && install -D -m 0755 target/release/wyoming-paradee /out/wyoming-paradee

FROM debian:trixie-slim
# espeak-ng (GPL-3.0-or-later) provides pt-BR G2P; libstdc++6/libatomic1 cover the static ONNX Runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libespeak-ng1 espeak-ng-data libstdc++6 libatomic1 \
    && rm -rf /var/lib/apt/lists/* \
    && D="$(dirname "$(ls /usr/lib/*-linux-gnu*/espeak-ng-data/pt_dict /usr/lib/espeak-ng-data/pt_dict 2>/dev/null | head -1)")" \
    && test -n "$D" \
    && find "$D" -mindepth 1 -maxdepth 1 ! -name phondata ! -name phondata-manifest ! -name phonindex \
         ! -name phontab ! -name intonations ! -name pt_dict ! -name en_dict ! -name voices ! -name lang \
         -exec rm -rf {} + \
    && find "$D/lang" -mindepth 1 -maxdepth 1 ! -name roa -exec rm -rf {} + \
    && find "$D/lang/roa" -mindepth 1 -maxdepth 1 ! -name pt ! -name pt-BR -exec rm -rf {} + \
    && useradd --system --uid 10001 --user-group --home-dir /tmp --shell /usr/sbin/nologin wyoming \
    && mkdir -p /app /models \
    && chown 10001:10001 /models
COPY --from=builder /out/wyoming-paradee /app/wyoming-paradee
COPY paradee/docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod 0755 /app/docker-entrypoint.sh /app/wyoming-paradee

ENV MODELS_DIR=/models \
    PORT=10200 \
    THREADS=2 \
    VOICES=pf_dora,pm_alex \
    VOICE=pf_dora \
    SPEED=1.0 \
    LOG_LEVEL=info \
    AUTO_DOWNLOAD=true
USER 10001:10001
EXPOSE 10200
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["/app/wyoming-paradee", "--healthcheck"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/app/docker-entrypoint.sh"]
