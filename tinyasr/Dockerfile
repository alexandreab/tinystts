# syntax=docker/dockerfile:1.7
# wyoming-tinyasr — TinyASR STT Wyoming server (multi-stage, amd64 + arm64)

FROM rust:1-slim-trixie AS builder
WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev git \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY models/manifest.json ./models/manifest.json
COPY tinyasr ./tinyasr
COPY paradee ./paradee
RUN cargo build --release --locked -p wyoming-tinyasr \
    && install -D -m 0755 target/release/wyoming-tinyasr /out/wyoming-tinyasr \
    && mkdir -p /out/models \
    && chown 10001:10001 /out/models

# Distroless cc-debian13 ships only glibc + libgcc_s + libstdc++ (~20 MB compressed) and no shell.
FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=builder --chown=10001:10001 /out/wyoming-tinyasr /app/wyoming-tinyasr
COPY --from=builder --chown=10001:10001 /out/models /models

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
ENTRYPOINT ["/app/wyoming-tinyasr"]
CMD ["--serve"]
