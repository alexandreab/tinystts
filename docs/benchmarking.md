# Benchmarking

`scripts/benchmark.sh` measures the running compose deployment and writes raw JSON plus a markdown
table to `results/<timestamp>.{json,md}`. It records the hardware, OS, architecture, runtime
version, model revisions and checksums, ORT/espeak-ng versions and `THREADS` alongside every run
so results are attributable.

## What is measured

| Area | Metric | Source |
|---|---|---|
| Image size | `docker image inspect .Size` per service | container runtime |
| Model storage | sum of `./models/<service>` files | filesystem |
| Total runtime assets | both images + both model dirs | computed |
| Startup time | `docker start` → first successful `--healthcheck` (`describe` → `info`) | measured |
| Idle RSS | cgroup v2 `memory.current` + `/proc/<pid>/status VmRSS` + `docker stats` | container/process |
| Idle CPU | cgroup `cpu.stat` `usage_usec` delta over 10 s | cgroup |
| STT RTF / latency | wall time from `audio-stop` sent to `transcript` received, divided by audio duration | wyoming client |
| TTS time-to-first-chunk / total / RTF | wall time from `synthesize` to first `audio-chunk`, and to `audio-stop` | wyoming client |
| Peak memory | cgroup v2 `memory.peak` after inference | cgroup (where available) |
| Repeated requests | 20 sequential STT and 20 sequential TTS requests: mean latency, container CPU utilisation, RSS | measured |

All numbers are **measured on this machine**; upstream claims are labelled separately. No numbers
are produced for hardware that was not run (the ARM64 boards below are marked *not measured*).

## Measured results (this build, x86_64)

See the latest `results/*.md` file for the raw output. Summary of the run performed during
implementation (distroless runtime images, fresh container restart) is reproduced below:

- host: x86_64 Intel(R) Xeon(R) CPU E5-2630L v3 @ 1.80GHz (16 cpus), 31939.1 MiB RAM, kernel 6.12.122+deb13-amd64
- runtime: podman version 5.4.2
- ort=2.0.0-rc.15 espeak-ng=1.52.0 THREADS=2

| metric | value |
|---|---|
| STT image size | 31.4 MiB |
| TTS image size | 71.8 MiB |
| STT models size | 37.3 MiB |
| TTS models size | 16.1 MiB |
| Total runtime assets | 156.7 MiB |
| STT startup (start->healthy) | 1.33 s |
| TTS startup (start->healthy) | 2.69 s |
| STT idle RSS (cgroup) | 51.3 MiB |
| TTS idle RSS (cgroup) | 69.1 MiB |
| STT idle CPU (10 s) | 0.00 s |
| TTS idle CPU (10 s) | 0.00 s |
| STT latency after end-of-speech (1.75 s phrase) | 153 ms |
| STT RTF | 0.087 |
| STT latency (human 7.14 s clip) | 219 ms |
| STT RTF (human clip) | 0.031 |
| STT peak memory | 63.6 MiB |
| TTS time-to-first-chunk | 157 ms |
| TTS total (4.20 s audio) | 199 ms |
| TTS RTF | 0.047 |
| TTS peak memory | 246.8 MiB |
| STT 20 req mean latency | 155 ms |
| STT 20 req CPU utilization | 1.64 cores |
| TTS 20 req mean total | 54 ms |
| TTS 20 req CPU utilization | 1.57 cores |

Source files: `results/20261229-215451.md` and `.json`. Environment: Debian trixie host
(kernel 6.12.122), Intel Xeon E5-2630L v3 (16 logical CPUs), podman 5.4.2, `THREADS=2`; both
containers were freshly restarted before the run.

Reading the numbers:

* **Idle memory** is what the process holds after loading models and serving nothing: STT ~51 MiB,
  TTS ~69 MiB (cgroup `memory.current`; `/proc/<pid>/status` VmRSS agreed within a few MiB).
* **Peak memory** is cgroup v2 `memory.peak` after inference: STT ~64 MiB, TTS ~247 MiB. ONNX
  Runtime creates its CPU memory arena on the first inference and keeps it, so the TTS process
  sits around 250 MiB after its first synthesis rather than dropping back to ~70 MiB.
* In an earlier run immediately after the full concurrent e2e suite, TTS resident memory was
  ~525 MiB before a restart, i.e. ORT's arena can grow under concurrent requests and is not
  returned to the OS. On a 4 GB board this is acceptable, but cap the container with
  `mem_limit: 512m` if needed (see `compose.yaml`).
* **Startup** is measured from `docker start` to the first successful `--healthcheck`
  (`describe` → `info`): 1.3 s STT (37 MiB model load + checksum) and 2.7 s TTS (two INT8
  sessions + espeak); the binary itself now performs the `AUTO_DOWNLOAD` bootstrap.
* **RTF**: STT 0.031 on a 7.1 s human clip (≈32× realtime with 2 threads), 0.087 on the short
  1.75 s synthetic phrase (fixed overhead dominates); TTS 0.047 on a 4.2 s output (≈21× realtime).
* **CPU**: 20 sequential requests used 1.64 cores (STT) and 1.57 cores (TTS) while running — i.e.
  ~2 threads are genuinely used, and idle CPU is 0.00 s per 10 s.
* **Asset footprint**: images 31.4 MiB (STT) / 71.8 MiB (TTS), models 37.3 MiB / 16.1 MiB → 157 MiB
  total. The runtime images moved from `debian:trixie-slim` (previous run: 84.9 / 144.5 MiB) to
  `gcr.io/distroless/cc-debian13:nonroot` (29.2 MB base, no shell); the TTS image carries espeak-ng
  and its audio/dbus/X11 shared libraries in `/opt/libs` (`LD_LIBRARY_PATH`) plus pruned espeak data.
* A prior run of the debian-slim images measured essentially the same latency/memory (STT RTF
  0.034, TTS RTF 0.047, idle 51/72 MiB, peak 63/246 MiB), so the smaller base cost nothing in speed.

Note on `/models` size: the STT model dir originally also held the `.gz` downloads (69.9 MiB total);
those are not needed at runtime and were removed, leaving the 37.3 MiB reported here.

## ARM64 boards (not measured here)

The build environment is x86_64 only (no ARM64 hardware, no QEMU binfmt). The images are
cross-built for `linux/arm64` in CI; runtime numbers for these boards must be produced on the
devices themselves:

* Orange Pi Zero 2W — Allwinner H618, 4× Cortex-A53, 4 GB RAM
* NanoPi M5 — Rockchip RK3576, Cortex-A72 + Cortex-A53

On those boards:

```bash
git clone <this repo> && cd wyoming-light-voice
cp .env.example .env     # set THREADS=2 (A53 has no big cores) or 4 on the RK3576 big cluster
docker compose up -d --build
scripts/benchmark.sh --label "Orange Pi Zero 2W"
scripts/benchmark.sh --label "NanoPi M5"
```

Tips: keep `THREADS` to the number of fast cores (TinyASR's docs note that mixing big and little
cores can be slower than the big cores alone); set `mem_limit` in `compose.yaml` when sharing the
board with other workloads.

## Upstream claims (not measured here)

| Claim | Source |
|---|---|
| TinyASR: ~155× realtime on Apple M5 Pro (4 threads), ~48× on Galaxy Z Fold7, ~120 MiB RAM for models | TinyASR README (upstream) |
| TinyASR pt: FLEURS WER 6.5 / Common Voice 17 WER 9.1 (model card) | `TelegramMessenger/TinyASR` model card |
| Paradee-8M int8: ~25–50× realtime on a single CPU thread, 8.46 MB per voice, 24 kHz mono | `eraldohug/Paradee-8M-PtBr` model card |

Our local measurements are consistent with the order of magnitude: the release TinyASR binary
transcribed a 7.14 s human clip in ~0.22 s with 2 threads (RTF ≈ 0.031, ~32× realtime) and the
Rust Paradee pipeline measures RTF ≈ 0.047 on the Intel host used for development; exact figures
are in the results file.

## Optional baselines

To compare against the reference Home Assistant Wyoming stacks, run them next to this stack and
expose them on the auxiliary ports (the benchmark only reports baselines if they are running):

```bash
# examples (pin the image versions you actually use):
docker run -d --name wlv-baseline-stt -p 10301:10300 \
  -v /path/to/whisper-models:/data \
  rhasspy/wyoming-faster-whisper:latest --model tiny-int8 --language pt --uri tcp://0.0.0.0:10300
docker run -d --name wlv-baseline-tts -p 10201:10200 \
  -v /path/to/piper-voices:/data \
  rhasspy/wyoming-piper:latest --voice pt_BR-faber-medium --uri tcp://0.0.0.0:10200

scripts/benchmark.sh --compare
```

Those images/models are not pulled or measured by this repository's default run; if you run them,
record their model/version in the label so the comparison stays honest.

## Notes on measurement quirks observed

* **Waveform bitwise determinism**: ONNX Runtime's multi-threaded INT8 kernels are not bitwise
  deterministic across processes/runs. Even the upstream Python reference pipeline produces
  waveforms that differ by raw cosine ≈ 0.94 from another run of itself. TTS parity is therefore
  judged by duration (±0.5 %), RMS envelope correlation and log-STFT cosine (≈0.999 measured),
  not raw sample equality.
* **cgroup v2 availability**: `memory.peak` is only present on kernels/cgroup setups that expose
  it; the JSON records `null` when unavailable instead of inventing a value.
* **Podman emulation**: on the build host `docker` is podman 5.4.2 with docker-compose 2.26.1; the
  same commands work with Docker Engine and Docker Compose v2.
