# Project: Lightweight Wyoming STT and TTS Services for Home Assistant

## 1. Objective

Implement a production-ready, lightweight, self-hosted voice processing stack for Home Assistant using:

- **TinyASR** as the Speech-to-Text (STT) engine.
- **Paradee-8M PT-BR** as the Text-to-Speech (TTS) engine.
- **Wyoming Protocol** as the communication interface.
- **Docker Compose** for building, deploying, and managing both services.

The final deliverable must be a repository that allows users to start both services with:

```bash
docker compose up -d --build
```

Both services must be independently discoverable or manually configurable through the standard Home Assistant Wyoming integration, without requiring modifications to Home Assistant itself.

## 2. Reference Projects

Study the following upstream projects before implementing anything:

- TinyASR: https://github.com/dkaraush/tinyasr
- TinyASR models: https://huggingface.co/TelegramMessenger/TinyASR
- Paradee-8M PT-BR: https://huggingface.co/eraldohug/Paradee-8M-PtBr
- Wyoming Protocol: https://github.com/OHF-Voice/wyoming
- Home Assistant Wyoming integration: https://www.home-assistant.io/integrations/wyoming/
- Wyoming Piper: https://github.com/rhasspy/wyoming-piper
- Wyoming Faster Whisper: https://github.com/rhasspy/wyoming-faster-whisper
- Crane Wyoming: https://github.com/cryptomilk/ha-crane-wyoming

Inspect the actual source code, documentation, model files, licenses, APIs, supported architectures, and runtime requirements.

Do not assume that previously documented APIs, model formats, file names, or command-line arguments are still valid. Verify them against upstream sources.

## 3. Target Hardware

The primary deployment targets are low-power ARM64 single-board computers:

- Orange Pi Zero 2W — Allwinner H618, Cortex-A53, 4 GB RAM.
- NanoPi M5 — Rockchip RK3576, Cortex-A72 and Cortex-A53.

Secondary deployment targets include:

- Intel N100.
- Intel Core i5-6500T.
- Generic Linux AMD64 systems.

The implementation must support:

- Linux ARM64 (`linux/arm64`).
- Linux AMD64 (`linux/amd64`).
- CPU-only inference.
- Fully offline operation after initial model provisioning.
- Low idle CPU utilization.
- Low peak memory consumption.
- Configurable inference thread counts.

Do not require CUDA, ROCm, GPU acceleration, NPU acceleration, or privileged containers.

## 4. Architectural Requirements

Implement two independent services:

| Service | Engine | Default port |
|---|---|---|
| wyoming-tinyasr | TinyASR | TCP 10300 |
| wyoming-paradee | Paradee-8M PT-BR | TCP 10200 |

Each service must implement its own Wyoming TCP server.

Do not introduce an additional gateway, proxy, message broker, database, or centralized Wyoming server unless strictly necessary.

The architecture should remain simple:

```text
Home Assistant Assist
        |
        | Wyoming Protocol
        |
        +-- TCP 10300 --> TinyASR STT
        |
        +-- TCP 10200 --> Paradee TTS
```

Both services must load their models once at startup and reuse them across requests.

Avoid launching a new inference process or reloading model weights for every request.

## 5. TinyASR Wyoming Adapter

Implement a Wyoming-compatible STT server using the TinyASR engine.

Prefer a native Rust implementation using the upstream Rust library or another officially supported native API.

If a different implementation language is selected, document the technical reasons and expected resource overhead.

The adapter must:

- Implement the Wyoming protocol events required for STT.
- Respond correctly to service description requests.
- Advertise its supported languages and model information.
- Support Brazilian Portuguese (`pt-BR`), mapping it to the appropriate upstream Portuguese model identifier.
- Accept incoming Wyoming audio streams.
- Handle audio sample rate, sample width, and channel metadata correctly.
- Perform audio conversion or resampling only when necessary.
- Support streaming inference when available through the upstream API.
- Return valid Wyoming transcript events.
- Correctly handle the end of an audio stream.
- Reset inference state between requests.
- Handle disconnected clients, malformed requests, timeouts, and inference failures gracefully.
- Support sequential requests and safe, bounded concurrent connections.

Evaluate TinyASR's built-in voice activity detection and endpoint detection.

Do not introduce redundant VAD processing if Home Assistant already provides the necessary utterance boundaries.

Ensure that the integration does not prematurely truncate speech or discard the final portion of an utterance.

## 6. Paradee Wyoming Adapter

Implement a Wyoming-compatible TTS server using the Paradee-8M Brazilian Portuguese model.

Prefer the smallest practical runtime supported by the actual upstream model.

Use ONNX Runtime or an equivalent lightweight native inference runtime if supported.

Avoid PyTorch, Transformers, and other heavyweight dependencies unless they are strictly required.

The adapter must:

- Implement the Wyoming protocol events required for TTS.
- Respond correctly to service description requests.
- Advertise Brazilian Portuguese and all supported voices.
- Accept Wyoming synthesis requests.
- Generate valid PCM audio.
- Return the appropriate Wyoming audio start, audio chunk, and audio stop events.
- Report the actual audio sample rate, sample width, and channel count.
- Support configurable voice selection.
- Support speech rate or other synthesis parameters when available upstream.
- Correctly process Unicode and Portuguese accented characters.
- Handle empty input, invalid requests, client disconnections, and inference failures.
- Reuse loaded models and inference sessions.

Pay particular attention to the pronunciation and normalization of:

- Numbers.
- Temperatures.
- Percentages.
- Dates.
- Times.
- Currency values.
- Measurement units.
- Common Brazilian Portuguese abbreviations.

Preserve upstream text normalization and phonemization behavior where appropriate.

Investigate whether the complete synthesis pipeline requires additional models, voice embeddings, phonemizers, tokenizers, dictionaries, or other runtime assets.

Do not assume that the ONNX model file alone is sufficient.

## 7. Performance and Resource Optimization

Resource efficiency is a primary project requirement, not an optional enhancement.

Implement the following wherever practical:

- Multi-stage Docker builds.
- Minimal runtime images.
- Native compilation with appropriate CPU optimizations.
- Quantized models where officially supported.
- Persistent inference sessions.
- Configurable inference thread counts.
- Bounded request queues.
- Bounded audio and text buffers.
- Minimal runtime dependencies.
- Efficient audio processing.
- No unnecessary busy-wait loops or polling.
- No unnecessary network requests during normal operation.

Ensure that CPU-specific optimizations do not cause illegal instruction failures on older ARM64 or AMD64 processors.

In particular, do not assume that every ARM64 CPU supports DOTPROD or I8MM instructions.

Provide portable builds or runtime CPU feature detection where necessary.

For the TTS service, evaluate the memory overhead of Python-based versus native ONNX inference. Prefer the simpler and more resource-efficient solution based on actual measurements.

Do not sacrifice correctness or maintainability for unverified performance improvements.

## 8. Docker and Docker Compose

Provide a complete Dockerfile for each service and a functional root-level `compose.yaml`.

The Compose configuration should follow this general structure:

```yaml
services:
  tinyasr:
    build:
      context: ./tinyasr
    container_name: wyoming-tinyasr
    restart: unless-stopped
    ports:
      - "10300:10300"
    volumes:
      - ./models/tinyasr:/models
    environment:
      LANGUAGE: pt-BR
      THREADS: "2"

  paradee:
    build:
      context: ./paradee
    container_name: wyoming-paradee
    restart: unless-stopped
    ports:
      - "10200:10200"
    volumes:
      - ./models/paradee:/models
    environment:
      LANGUAGE: pt-BR
      THREADS: "2"
```

This is an architectural example, not a mandatory implementation contract. Adjust it according to the actual runtime requirements.

The final configuration must include:

- Configurable host ports.
- Persistent model storage.
- Configurable language and voice selection.
- Configurable inference thread counts.
- Health checks that validate service readiness.
- Graceful shutdown.
- Non-root runtime users.
- Appropriate filesystem permissions.
- Log rotation.
- Configurable logging levels.
- Sensible resource limits or documented resource limit examples.
- An `.env.example` file.

Ensure compatibility with standard Docker Engine and Docker Compose v2.

Support multi-architecture builds using Docker Buildx.

## 9. Model Management

Implement a reliable model provisioning mechanism.

The default deployment should automatically obtain the required models if they are not already present, provided that upstream licensing permits this.

Requirements:

- Pin model versions or upstream revisions.
- Verify checksums when available.
- Cache downloaded models persistently.
- Avoid downloading models on every container restart.
- Support manually provisioned models.
- Support offline startup when all required assets are available.
- Provide clear error messages when required assets are missing.
- Avoid silently substituting a different model or language.
- Document model sources, sizes, revisions, and licenses.

Handle interrupted downloads safely.

Do not bundle model weights into the Git repository.

## 10. Security and Privacy

All speech processing must occur locally.

The services must not send audio, transcripts, text, or telemetry to external services.

Additionally:

- Run containers as non-root users.
- Do not require privileged mode.
- Do not mount the Docker socket.
- Do not require host networking.
- Validate incoming protocol messages.
- Enforce reasonable request size and timeout limits.
- Avoid logging audio, transcripts, or synthesized text by default.
- Restrict filesystem access where practical.
- Pin dependencies and upstream revisions.
- Document the security implications of Wyoming's unencrypted TCP communication.

Provide instructions for restricting access to trusted local network clients, particularly the Home Assistant instance.

Do not expose the Wyoming services directly to the public internet.

## 11. Repository Structure

Use a clean, maintainable repository structure similar to:

```text
wyoming-light-voice/
├── README.md
├── LICENSE
├── compose.yaml
├── .env.example
├── .gitignore
├── tinyasr/
│   ├── Dockerfile
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── src/
│   └── tests/
├── paradee/
│   ├── Dockerfile
│   ├── src/
│   ├── tests/
│   └── dependency-manifest
├── models/
│   ├── tinyasr/
│   └── paradee/
├── scripts/
│   ├── download-models.sh
│   ├── smoke-test.sh
│   └── benchmark.sh
├── tests/
│   ├── integration/
│   └── fixtures/
├── docs/
│   ├── architecture.md
│   ├── home-assistant.md
│   ├── benchmarking.md
│   └── troubleshooting.md
└── .github/
    └── workflows/
```

Adapt the structure as necessary to match the selected implementation languages and tooling.

## 12. Testing Requirements

Implement automated tests covering:

- Wyoming protocol serialization and parsing.
- Service discovery and description responses.
- STT audio stream handling.
- TTS synthesis request handling.
- Audio metadata correctness.
- Portuguese language advertisement.
- Voice selection.
- Sequential requests.
- Concurrent connections.
- Malformed requests.
- Client disconnections.
- Model loading failures.
- Container startup and shutdown.

Include end-to-end smoke tests using a Wyoming client.

The STT smoke test must send a Brazilian Portuguese audio fixture and validate the resulting transcript.

The TTS smoke test must send Brazilian Portuguese text and validate the returned PCM audio.

Use representative Portuguese phrases such as:

- "Acenda a luz da sala."
- "Desligue o ar-condicionado."
- "Qual é a temperatura do quarto?"
- "A temperatura atual é de 27,5 graus Celsius."
- "O consumo de energia hoje foi de 12 quilowatts-hora."

Use appropriately licensed audio fixtures or document how to generate them.

Test actual Wyoming communication, not only direct model inference.

## 13. Benchmarking

Provide a reproducible benchmarking tool for both services.

Measure:

- Container image size.
- Model storage size.
- Total runtime asset size.
- Startup time.
- Idle memory usage.
- Peak inference memory usage.
- Idle CPU utilization.
- Inference CPU utilization.
- STT real-time factor.
- STT latency after the end of speech.
- TTS real-time factor.
- TTS time to first audio chunk.
- TTS total synthesis time.
- Resource utilization under repeated requests.

Use container-level memory measurements and process-level RSS where available.

Report hardware, operating system, architecture, model revision, runtime version, and thread count alongside benchmark results.

Provide optional comparisons against:

- Wyoming Faster Whisper Tiny INT8.
- Wyoming Piper Low or Medium.

Distinguish actual measurements from upstream claims and theoretical estimates.

Do not invent benchmark results for hardware that is unavailable.

## 14. Home Assistant Integration

Document the complete integration procedure.

After starting the containers:

1. Open Home Assistant.
2. Navigate to Settings → Devices & Services.
3. Add the Wyoming Protocol integration.
4. Configure the Docker host IP and port 10300 for STT.
5. Configure the Docker host IP and port 10200 for TTS.
6. Open Settings → Voice Assistants.
7. Create or edit an Assist pipeline.
8. Select Brazilian Portuguese.
9. Select TinyASR as the STT engine.
10. Select Paradee as the TTS engine.

Verify that the advertised Wyoming metadata allows Home Assistant to select the services for a Brazilian Portuguese pipeline.

If automatic discovery is implemented, ensure that manual configuration remains supported.

## 15. Continuous Integration

Provide CI workflows that:

- Check formatting.
- Run linters.
- Run unit tests.
- Build both Docker images.
- Validate the Docker Compose configuration.
- Build for ARM64 and AMD64.
- Run integration and smoke tests where practical.
- Check dependency and license information.

If ARM64 runtime tests cannot be performed on native hardware, distinguish cross-compilation, emulated testing, and native execution testing.

## 16. Implementation Strategy

Work incrementally:

1. Inspect the upstream projects and verify their APIs, licenses, model assets, and runtime requirements.
2. Document the selected architecture and important technical decisions.
3. Implement and test direct TinyASR inference.
4. Implement the TinyASR Wyoming adapter.
5. Build and test the TinyASR container.
6. Implement and test direct Paradee inference.
7. Implement the Paradee Wyoming adapter.
8. Build and test the Paradee container.
9. Implement model provisioning.
10. Create the Docker Compose deployment.
11. Execute end-to-end Wyoming tests.
12. Implement benchmarking and resource optimization.
13. Complete the documentation and CI workflows.

Do not stop after generating a plan, scaffolding, pseudocode, or placeholder implementations.

Continue until the functional implementation and validation are complete, or until a genuine external blocker prevents further progress.

## 17. Acceptance Criteria

The project is considered complete when:

- Both services can be built and started using `docker compose up -d --build`.
- Required model assets are automatically provisioned or can be manually supplied.
- Both services expose functional Wyoming TCP endpoints.
- Both services correctly advertise Portuguese language support.
- TinyASR successfully transcribes Brazilian Portuguese audio.
- Paradee successfully synthesizes Brazilian Portuguese speech.
- Both services can be configured in Home Assistant without custom integrations.
- Both services operate without external network access after model provisioning.
- Both services support ARM64 and AMD64 builds.
- Models are not reloaded for every request.
- Automated integration tests pass.
- Resource usage can be measured using the provided benchmark tools.
- Deployment, configuration, security, and troubleshooting are documented.

## 18. Final Delivery

At the end of the implementation, provide:

- A summary of the implemented architecture.
- The final repository structure.
- Exact deployment commands.
- Supported architectures.
- Model versions and licenses.
- Actual test results.
- Actual benchmark results, where available.
- Known limitations.
- Outstanding issues.
- Any deviations from the original requirements and their justification.

Never claim that a build, test, hardware configuration, or Home Assistant integration has been validated unless it was actually executed and verified.

If an upstream project does not provide the expected functionality, investigate alternative implementation approaches before changing the selected model.

Do not silently replace TinyASR or Paradee with another engine.

The primary goal is a reliable, lightweight, fully local voice processing stack for Home Assistant, optimized for low-power ARM64 devices while maintaining compatibility with standard AMD64 Linux systems.
