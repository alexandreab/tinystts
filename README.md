# wyoming-light-voice

Lightweight, fully local Wyoming-protocol voice services for Home Assistant, built for low-power
CPU-only machines (ARM64 SBCs and AMD64):

| Service | Engine | Port | Model |
|---|---|---|---|
| `wyoming-tinyasr` | [TinyASR](https://github.com/dkaraush/tinyasr) (Rust, INT4 Zipformer) | TCP 10300 | `TelegramMessenger/TinyASR` `en-es-it-pt` (Apache-2.0) |
| `wyoming-paradee` | [Paradee-8M Pt-BR](https://huggingface.co/eraldohug/Paradee-8M-PtBr) (ONNX Runtime INT8) + espeak-ng G2P | TCP 10200 | `eraldohug/Paradee-8M-PtBr` `pf_dora` / `pm_alex` (Apache-2.0) |

Both services are native Rust binaries with their own Wyoming TCP server (no gateway, no proxy, no
database), load their models once at startup (and never per request), run as non-root, and make
**zero outbound network requests** once the models are provisioned.

```text
Home Assistant Assist
        |
        |  Wyoming protocol (unencrypted TCP, LAN only)
        |
        +-- TCP 10300 --> wyoming-tinyasr   (STT, pt-BR)
        |
        +-- TCP 10200 --> wyoming-paradee   (TTS, pt-BR, voices pf_dora / pm_alex)
```

## Quick start

```bash
cp .env.example .env        # optional: adjust ports/threads
docker compose up -d --build
```

On first start each container downloads its pinned model files into `./models/<service>/`
(checksums verified, atomic install); later starts are offline. To provision manually instead:

```bash
AUTO_DOWNLOAD=false docker compose up -d --build
scripts/download-models.sh          # or copy files from models/manifest.json into ./models/<service>/
docker compose up -d
```

Verify:

```bash
scripts/smoke-test.sh               # builds, starts, waits for healthy, runs integration tests
```

### Home Assistant

1. Settings → Devices & services → **Add integration** → **Wyoming Protocol**.
2. Host: your Docker host IP, Port: **10300** → adds the TinyASR STT engine.
3. Add the integration again: Host: Docker host IP, Port: **10200** → adds the Paradee TTS engine.
4. Settings → Voice assistants → create/edit a pipeline → **Language: Portuguese (Brazil)** →
   Speech-to-text: *wyoming-tinyasr* → Text-to-speech: *wyoming-paradee* (voice `pf_dora` or `pm_alex`).
5. Voice: *Prefer handling commands locally* / your conversation agent as desired.

Auto-discovery (mDNS) is intentionally not implemented; manual configuration is supported and
documented. Step-by-step details and a sample `describe` output are in
[docs/home-assistant.md](docs/home-assistant.md).

## Configuration

All configuration is via environment variables (see `.env.example` for the full annotated list).

| Variable | Default | Services | Meaning |
|---|---|---|---|
| `TINYASR_PORT` / `PARADEE_PORT` | `10300` / `10200` | compose | Host port mapping |
| `PUID` / `PGID` | `1000` / `1000` | compose | Container uid:gid (must be able to write `./models/<svc>`) |
| `STT_LANGUAGE` (container `LANGUAGE`) | `pt-BR` | compose → STT | Default recognition language (pt-BR, en-US, es-ES, it-IT); compose maps it to the binary's `LANGUAGE` env var, avoiding the host `LANGUAGE` locale variable |
| `VOICES` / `VOICE` | `pf_dora,pm_alex` / `pf_dora` | TTS | Loaded voices and default voice |
| `SPEED` | `1.0` | TTS | Speech rate multiplier (0.25–4.0) |
| `THREADS` | `2` | both | Inference threads (0/1 = single-threaded) |
| `BEAM` | `4` | STT | Full-context beam width (1 = greedy, fastest) |
| `LOG_LEVEL` | `info` | both | `error|warn|info|debug|trace`; audio/text/transcripts are never logged |
| `AUTO_DOWNLOAD` | `true` | both | Provision pinned models at startup if missing/offline |
| `MAX_CONNECTIONS` | `4` | both | Concurrent Wyoming connections |
| `QUEUE_DEPTH` / `QUEUE_TIMEOUT` | `2` / `20` | both | Inference queue slots / wait seconds before `error{code:"busy"}` |
| `REQUEST_TIMEOUT` | `30` | both | Idle per-event read timeout (s) |
| `MAX_AUDIO_SECONDS` | `60` | STT | Maximum utterance length (s) |
| `MAX_TEXT_CHARS` / `CHUNK_SAMPLES` | `1000` / `2048` | TTS | Input cap / output chunk size (samples @ 24 kHz) |
| `BIND_ADDR` / `PORT` / `MODELS_DIR` | `0.0.0.0` / service port / `/models` | binary | Binding, port, models path inside the container |

## Models

Single source of truth: [`models/manifest.json`](models/manifest.json) (pinned URLs, HF revisions,
sizes, SHA-256 of downloaded bytes and of the installed file). Weights are never committed.

| Service | File | Size | SHA-256 (installed) | Source / revision | License |
|---|---|---|---|---|---|
| tinyasr | `en-es-it-pt.tzf` | 35.2 MiB | `93d31b58…afdf3` | `TelegramMessenger/TinyASR` @ `0b8ad96c` (gz 32.2 MB, sha256 `7f2dcfcf…2e20`) | Apache-2.0 |
| tinyasr | `silero_vad.onnx` | 2.1 MiB | `f6f4407b…9b31` | same repo (gz 1.9 MB, sha256 `4f4fd094…fbc13`) | MIT (Silero VAD) |
| paradee | `paradee_dora_int8.onnx` | 8.1 MiB | `2020d311…8e06` | `eraldohug/Paradee-8M-PtBr` @ `413c93ca` | Apache-2.0 |
| paradee | `paradee_alex_int8.onnx` | 8.1 MiB | `93651043…06b2` | same repo @ `413c93ca` | Apache-2.0 |
| paradee | `config.json` | 1.8 KiB | `b1d8b7ee…88b9` | same repo @ `413c93ca` | Apache-2.0 |

Runtime dependency: `libespeak-ng1` + `espeak-ng-data` (GPL-3.0-or-later) inside the TTS image,
pruned to the pt-BR phonemization assets (1.7 MiB instead of 25 MiB). ONNX Runtime 1.31 is linked
statically (MIT). See [docs/architecture.md](docs/architecture.md).

## Supported architectures & verification status

| Platform | Build | Runtime executed |
|---|---|---|
| linux/amd64 | ✅ built locally (podman/buildah) | ✅ full compose stack, 18/18 integration tests, benchmark |
| linux/arm64 | buildx cross-build (`--platform linux/arm64`, CI) | ⚠️ not executed here (no ARM64 host / QEMU binfmt); please run `scripts/smoke-test.sh` + `scripts/benchmark.sh` on your board |
| Home Assistant instance | — | ⚠️ not available in this environment; protocol flows verified with the reference `wyoming` python client (1.12.0) |

Both images are built from portable targets (no `-C target-cpu=native`); TinyASR detects AVX2/AVX-512/NEON/dotprod/i8mm
at runtime. The precise verification matrix is in [docs/benchmarking.md](docs/benchmarking.md) and the
final delivery report.

## Measured footprint (amd64, Xeon E5-2630L v3, THREADS=2)

| Asset | Size |
|---|---|
| STT image / models | 31.4 MiB / 37.3 MiB |
| TTS image / models | 71.8 MiB / 16.1 MiB |
| Total runtime assets | 156.7 MiB |
| Startup to healthy | 1.3 s STT, 2.7 s TTS |
| Idle RSS / post-inference peak | 51 → 64 MiB STT; 69 → 247 MiB TTS |
| STT RTF (7.14 s human clip) | 0.031 (≈32× realtime, 219 ms) |
| TTS RTF (4.20 s output) | 0.047 (≈21× realtime, 157 ms to first chunk) |

Runtime images are based on `gcr.io/distroless/cc-debian13:nonroot` (~29 MB: glibc, libgcc_s,
libstdc++, no shell): the 3.7 MB STT binary sits on that directly, and the TTS image adds the
espeak-ng shared libraries plus pruned espeak data (~1.8 MB). The earlier `debian:trixie-slim`
runtime (89.1 MB STT / 152 MB TTS) was replaced. Multi-stage builder is `rust:1-slim-trixie`; the
Dockerfiles use no BuildKit-only features (`RUN --mount`), so plain `docker build` and old Docker
versions work on ARM boards too.

Full table and caveats in [docs/benchmarking.md](docs/benchmarking.md).

## Repository layout

```
crates/wyoming-protocol   strict Wyoming wire codec + typed events (data/payload blocks, limits)
crates/wyoming-common     env config, TCP server loop, bounded inference queue, provisioning, healthcheck
tinyasr/                  wyoming-tinyasr service crate + Dockerfile
paradee/                  wyoming-paradee service crate (espeak FFI, text normalization, ONNX) + Dockerfile
models/manifest.json      pinned model manifest (no weights)
scripts/                  download-models.sh, smoke-test.sh, benchmark.sh, gen-fixtures.sh
tests/integration/        pytest + wyoming client e2e tests, docker CLI tests, bench.py
tests/fixtures/           PT-BR audio fixtures + goldens + PROVENANCE.md
docs/                     architecture, home-assistant, benchmarking, troubleshooting, security, compatibility
.github/workflows/        ci.yml (fmt/clippy/tests/compose) and docker.yml (buildx amd64+arm64 + smoke)
```

## Development

```bash
cargo test --workspace                # unit + protocol tests (paradee needs libespeak-ng + espeak-ng-data)
cargo test --release --workspace      # incl. real-model tests when models/{tinyasr,paradee} exist
scripts/gen-fixtures.sh               # regenerate tests/fixtures with the upstream python reference pipeline
./tests/integration/run.sh            # e2e tests against the running compose stack
scripts/benchmark.sh                  # measurements -> results/<timestamp>.{json,md}
```

## Known limitations

- STT accepts **16 kHz** audio only (mono/stereo, 8/16-bit PCM). No resampling: 48 kHz input returns
  `error{code:"unsupported_audio_format"}`. Home Assistant always sends 16 kHz mono s16le.
- Streaming transcripts (`transcript-start/chunk/stop`) and streaming TTS input
  (`synthesize-start/chunk`) are not implemented; both are advertised `false` and HA uses the
  request/response flow. TTS ignores streaming-input events.
- `transcript_names` / `transcript_terms` biasing terms are accepted and ignored.
- mDNS/Zeroconf discovery is not implemented (manual integration config is the supported path).
- The pt-BR text normalizer corrects espeak-ng's `R$` currency, `Nh` hours and unambiguous units
  (`kg`, `km`, `kWh`, `°C`, …). Ambiguous `m` is left to espeak-ng; other categories (%, dates,
  abbreviations) are delegated to espeak-ng unchanged.
- TinyASR writes the unit abbreviation for long unit names in some outputs, e.g. it transcribes
  "12 quilowatts-hora" as "12 kW" (the WER test normalizes this abbreviation).
- `espeak-ng` is GPL-3.0-or-later; the repository and images are therefore GPL-3.0-or-later.
- No Home Assistant instance was available here; compatibility is validated against
  `wyoming==1.12.0` (the library HA uses) and HA core 2026.12.4 source.

## Security

All processing is local; no telemetry. Wyoming TCP is **unencrypted** — restrict ports 10300/10200
to your Home Assistant host with your firewall and never expose them to the internet. See
[docs/security.md](docs/security.md).

## License

[GNU General Public License v3.0 or later](LICENSE). TinyASR, Paradee-8M-PtBr and Silero VAD remain
under their own licenses (Apache-2.0 / MIT). Publishing container images carries GPL source-offer
obligations; see [docs/security.md](docs/security.md#licensing).
