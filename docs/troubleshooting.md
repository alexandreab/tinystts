# Troubleshooting

## Services do not start

`docker compose logs tinyasr` / `docker compose logs paradee` show the reason; common cases:

| Symptom | Cause / fix |
|---|---|
| `error: required model assets are missing or invalid in /models: ...` and exit code 2 | Models were not provisioned and `AUTO_DOWNLOAD=false`, or a file is corrupt. Run `scripts/download-models.sh` (or `docker compose run --rm tinyasr --fetch-models`) or set `AUTO_DOWNLOAD=true`. |
| `permission denied` writing `/models` during provisioning | The container user (`PUID:PGID`, default 1000) cannot write `./models/<service>`. `chown -R 1000:1000 models` or set `PUID`/`PGID` to your host uid/gid in `.env`. |
| `checksum mismatch for ...` | An interrupted or tampered download; re-run `--fetch-models` (it retries from zero and removes temp files). |
| `failed to load ONNX model ...` / `failed to load TinyASR models` | Corrupt model file. Delete the file in `./models/<service>` and re-provision (checksums are verified). |
| `espeak-ng failed to initialize` | `espeak-ng-data` missing in the image (custom image build). Rebuild `wyoming-paradee` from this repo; the data directory is discovered at `/usr/lib/*-linux-gnu/espeak-ng-data` or via `ESPEAK_DATA_PATH`. |
| `cannot bind 0.0.0.0:10300` | Port already in use on the host or inside a network. Change `TINYASR_PORT`/`PARADEE_PORT` in `.env`. |
| `docker compose build` fails: `Cannot connect to the Docker daemon` on a podman-only machine | Start the podman API socket: `systemctl --user start podman.socket` (and enable it if needed). |
| Logs repeat `request to https://huggingface.co/... failed: io: failed to lookup address information: Temporary failure in name resolution` | Container DNS resolution is broken (host has internet, container cannot resolve `huggingface.co`). The container's `/etc/resolv.conf` comes from the host; boards using a local stub resolver (e.g. `127.0.0.53`) or old Docker versions may hand containers an unreachable nameserver. Check with `cat $(docker inspect -f '{{.ResolvConfPath}}' wyoming-tinyasr)` on the host, then either fix the host's `/etc/resolv.conf` or set `dns:` in `compose.yaml` (both services have a commented block) e.g. your router IP and/or `1.1.1.1`, and `docker compose up -d --force-recreate`. Test without editing: `docker compose run --rm --dns 1.1.1.1 tinyasr --fetch-models`. Alternatively download the pinned files on the host into `./models/<service>/` (see `models/manifest.json`). |
| `the --mount option requires BuildKit` | This happened with an older Dockerfile that used `RUN --mount=type=cache`; it has been removed — pull/rebuild the current Dockerfiles. On very old engines you can also try `DOCKER_BUILDKIT=1`, but it is no longer required. |
| `docker exec … sh` fails / `executable file not found` | The runtime images are distroless (no shell, no `id`). Use `docker logs`, `docker compose run --rm <svc> --probe …`, or `docker exec <ctr> /app/wyoming-tinyasr --healthcheck` / `/app/wyoming-paradee --healthcheck`. |

## Home Assistant does not list the engine/language

* Add the Wyoming integration with the **host IP** and the mapped ports (10300 STT, 10200 TTS) —
  not `localhost` unless HA runs on the same host with host networking.
* The pipeline language must match what is advertised: STT advertises `pt-BR`, `en-US`, `es-ES`,
  `it-IT` (from `en-es-it-pt`); TTS voices advertise `pt-BR`. HA matches by language dialect.
* Check `describe` output directly:
  `./tests/integration/run.sh -k describe_both` or `docker exec wyoming-tinyasr /app/wyoming-tinyasr --healthcheck`.

## Running the binaries directly (outside containers)

`LANGUAGE` is also the GNU gettext locale variable on many Linux desktops (e.g. `LANGUAGE=en_US:en`).
The STT binary reads `LANGUAGE` for its default language, so when running it by hand without the
container environment set it explicitly (`LANGUAGE=pt-BR MODELS_DIR=./models/tinyasr ./wyoming-tinyasr --serve`)
or unset the locale variable. Compose maps `STT_LANGUAGE` (default `pt-BR`) to the binary's `LANGUAGE` variable,
so a host gettext `LANGUAGE` cannot leak into the container.

## Wrong or poor transcripts

* STT accepts 16 kHz PCM only (`rate != 16000` → `unsupported_audio_format`). HA sends 16 kHz
  mono s16le, so this only affects custom clients.
* TinyASR's built-in VAD/end-of-turn head segments sentences inside the utterance. HA cuts the
  utterance itself (`requires_external_vad=true`); no extra VAD is added on the server.
* Very quiet or clipped audio, or audio longer than `MAX_AUDIO_SECONDS` (60 s) is rejected or
  degraded. `LOG_LEVEL=debug` shows event lengths/timings only (never content).
* TinyASR may output unit abbreviations (e.g. "12 kW" for "12 quilowatts-hora").

## TTS is silent, garbled or sounds different from the reference

* The ONNX file alone is not enough: the G2P pipeline is `espeak-ng` (pt-br) + misaki-compatible
  post-processing. If `espeak-ng` on the system is not 1.52, phonemes change; the golden G2P test
  (`cargo test -p wyoming-paradee --test g2p_golden`) fails loudly on version drift.
* `LOG_LEVEL=warn` logs "N phoneme character(s) skipped: not in model vocabulary" when text
  contains phonemes outside the 114-symbol vocab (very unusual input).
* Check the direct probe: `docker compose run --rm --no-deps paradee --probe "Olá mundo" /tmp/out.wav`
  (writes inside the container; use `-v $PWD:/out` to retrieve the file).
* Text normalization intentionally rewrites `R$ 25,90`, `14h30`, `8h`, `kg`, `kWh`, `°C`, etc.
  Numbers, percentages, dates and abbreviations are otherwise left to espeak-ng. See
  `paradee/src/textnorm.rs` tests for the exact rules.

## Busy / timeout errors

`error{code:"busy"}` or `"timeout"` means more than `QUEUE_DEPTH` requests were waiting or an
inference took longer than `QUEUE_TIMEOUT` (default 20 s). Raise the limits or reduce
`MAX_AUDIO_SECONDS`; on low-power boards increase `THREADS` only up to the number of fast cores
(mixing big/little cores can be slower).

## ARM64 / illegal instruction

Both images are built without `-C target-cpu=native`. TinyASR detects NEON/dotprod/i8mm and
AVX2/AVX-512 at runtime, ONNX Runtime uses the portable CPU execution provider. If you see SIGILL
on an old ARM64 core, rebuild from source; do not add `target-cpu=native`.

## Logs

`LOG_LEVEL=error|warn|info|debug|trace`. Compose configures json-file log rotation
(`max-size 10m`, `max-file 3`). No audio, text or transcripts are ever written to logs.
