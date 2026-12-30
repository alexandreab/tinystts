# syntax=docker/dockerfile:1.7
# wyoming-paradee — Paradee-8M pt-BR TTS Wyoming server (multi-stage, amd64 + arm64)

FROM rust:1-slim-trixie AS builder
WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ libc6-dev git libespeak-ng1 espeak-ng-data \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY models/manifest.json ./models/manifest.json
COPY tinyasr ./tinyasr
COPY paradee ./paradee
# ort-sys downloads the pinned ONNX Runtime static library during this build step.
# Afterwards collect every shared library the binary needs plus the pruned espeak-ng data set.
RUN cargo build --release --locked -p wyoming-paradee \
    && install -D -m 0755 target/release/wyoming-paradee /out/wyoming-paradee \
    && mkdir -p /out/libs /out/models /out/espeak-data/lang/roa \
    && chown 10001:10001 /out/models \
    && for f in $(ldd /out/wyoming-paradee | awk '{ if ($2 == "=>") print $3; else if ($1 ~ /^\//) print $1 }' | grep -v 'ld-linux'); do cp -L "$f" /out/libs/; done \
    && D="$(dirname "$(ls /usr/lib/*-linux-gnu*/espeak-ng-data/pt_dict /usr/lib/espeak-ng-data/pt_dict 2>/dev/null | head -1)")" \
    && test -n "$D" \
    && cp -a "$D/phondata" "$D/phondata-manifest" "$D/phonindex" "$D/phontab" "$D/intonations" \
         "$D/pt_dict" "$D/en_dict" "$D/voices" /out/espeak-data/ \
    && cp -a "$D/lang/roa/pt" "$D/lang/roa/pt-BR" /out/espeak-data/lang/roa/

# Distroless cc-debian13 provides glibc/ld.so/libgcc/libstdc++ and no shell; espeak-ng and its
# dependencies sit in /opt/libs and are found through LD_LIBRARY_PATH.
FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=builder /out/libs /opt/libs
COPY --from=builder --chown=10001:10001 /out/espeak-data /opt/espeak-data
COPY --from=builder --chown=10001:10001 /out/wyoming-paradee /app/wyoming-paradee
COPY --from=builder --chown=10001:10001 /out/models /models

ENV MODELS_DIR=/models \
    PORT=10200 \
    THREADS=2 \
    VOICES=pf_dora,pm_alex \
    VOICE=pf_dora \
    SPEED=1.0 \
    LOG_LEVEL=info \
    AUTO_DOWNLOAD=true \
    ESPEAK_DATA_PATH=/opt/espeak-data \
    LD_LIBRARY_PATH=/opt/libs
USER 10001:10001
EXPOSE 10200
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["/app/wyoming-paradee", "--healthcheck"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["/app/wyoming-paradee"]
CMD ["--serve"]
