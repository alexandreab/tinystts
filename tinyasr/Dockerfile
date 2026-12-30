# syntax=docker/dockerfile:1.7
# wyoming-tinyasr — TinyASR STT Wyoming server (multi-stage, amd64 + arm64)

FROM rust:1-slim-trixie AS builder
WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY models/manifest.json ./models/manifest.json
COPY tinyasr ./tinyasr
COPY paradee ./paradee
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p wyoming-tinyasr \
    && install -D -m 0755 target/release/wyoming-tinyasr /out/wyoming-tinyasr

FROM debian:trixie-slim
RUN useradd --system --uid 10001 --user-group --home-dir /tmp --shell /usr/sbin/nologin wyoming \
    && mkdir -p /app /models \
    && chown 10001:10001 /models
COPY --from=builder /out/wyoming-tinyasr /app/wyoming-tinyasr
COPY tinyasr/docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod 0755 /app/docker-entrypoint.sh /app/wyoming-tinyasr

ENV MODELS_DIR=/models \
    PORT=10300 \
    LANGUAGE=pt-BR \
    THREADS=2 \
    BEAM=4 \
    LOG_LEVEL=info \
    AUTO_DOWNLOAD=true
USER 10001:10001
EXPOSE 10300
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/app/wyoming-tinyasr", "--healthcheck"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/app/docker-entrypoint.sh"]
