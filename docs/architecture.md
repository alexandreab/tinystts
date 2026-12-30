# Architecture

## Components

```
wyoming-light-voice/
├── crates/wyoming-protocol  Wyoming wire codec + typed events (shared)
├── crates/wyoming-common    server loop, inference queue, provisioning, healthcheck (shared)
├── tinyasr/                 wyoming-tinyasr binary (STT)
└── paradee/                 wyoming-paradee binary (TTS)
```

### `wyoming-protocol`

A strict, bounded implementation of the Wyoming wire format used by Home Assistant:

* header: one JSON line `{"type", "version", "data_length", "payload_length"}`;
* optional JSON `data` block whose keys are merged into `data`;
* optional binary payload (PCM audio chunks).

Hardening: header lines are read with a 64 KiB cap, declared lengths must be non-negative
integers bounded by 4 MiB (`data`) / 8 MiB (`payload`), truncated blocks are errors, unknown
event types are ignored while idle. Typed helpers cover `describe`, `info` (ASR/TTS programs,
voices, models), `transcribe`/`transcript`, `synthesize`, `audio-start/chunk/stop`, `error`.

### `wyoming-common`

* **`server`** — tokio accept loop. `MAX_CONNECTIONS` permits (default 4); excess connections
  wait for a permit up to `REQUEST_TIMEOUT` then are dropped. SIGTERM/SIGINT stops accepting,
  gives in-flight connections 5 s, then aborts. Also implements `--healthcheck`
  (`healthcheck::probe`: connect, send `describe`, expect `info` advertising `asr`/`tts`).
* **`queue`** — `InferenceQueue`: one dedicated std **worker thread** per service owns the engine
  and runs all CPU-bound work (TinyASR inference, ONNX Runtime, espeak-ng). Requests enter a
  bounded channel (`QUEUE_DEPTH`, default 2) and wait at most `QUEUE_TIMEOUT` (20 s) for both
  queue admission and completion; overflow/timeout maps to `error{code:"busy"|"timeout"}`.
  Tokio worker threads never run inference, and the inference slot is released as soon as the
  result is produced (TTS streams the generated PCM to the client *after* releasing it).
* **`provision`** — pinned manifest embedded at compile time from `models/manifest.json`.
  `--fetch-models` validates existing files by SHA-256 (zero network when valid), otherwise
  downloads to `<dest>.part`, verifies the download checksum, gunzips streaming to `<dest>.tmp`,
  verifies the final checksum, fsyncs and atomically renames. Up to 3 attempts from zero per file.
* **`config`** — env parsing helpers that fail with clear messages.

### `wyoming-tinyasr`

* Loads `en-es-it-pt.tzf` + `silero_vad.onnx` with TinyASR's `Models::load_file` (streams the
  `.tzf` tensor-by-tensor), sets `THREADS` runtime worker threads (TinyASR's own pool; SIMD
  kernels selected at runtime).
* Languages come from the model (`en, es, it, pt`), mapped to BCP-47 (`pt → pt-BR`, `en → en-US`,
  `es → es-ES`, `it → it-IT`) for advertisement and resolved case/separator-insensitively
  (`PT_br`, `pt`, `pt-BR`). Unsupported languages produce `error{code:"unsupported_language"}` —
  never a silent substitution.
* Per request: one fresh `Transcription::new(models, code, beam)` (state reset guaranteed by
  construction), audio pushed in 1 s slices, `finish()`, all pieces drained and words joined
  (respecting `Word.join`). TinyASR's internal Silero VAD + end-of-turn head segment sentences
  inside the utterance; **no extra VAD** is added and the full utterance is always passed to
  `finish()` so trailing speech is not truncated.
* Audio: 16 kHz only; width 1 (u8) or 2 (s16le); mono or stereo (averaged). A streaming
  converter keeps partial-frame bytes across `audio-chunk` boundaries and rejects trailing
  partial frames at `audio-stop`. Total length capped by `MAX_AUDIO_SECONDS` (60 s).
* Stream state machine: `transcribe` → `audio-start` → `audio-chunk`* → `audio-stop` →
  `transcript{text, language}`. Chunk metadata must match `audio-start` (`format_changed`
  otherwise). Out-of-order events → `error{code:"unexpected_event"}` + close. Connection stays
  usable after request-level errors (unsupported language/format, inference failure, busy).

### `wyoming-paradee`

* Loads `config.json` (114-symbol IPA vocab, 24 kHz) and one ONNX Runtime session per voice
  (`pf_dora`, `pm_alex`; INT8, 8.5 MB each) with `intra_op_num_threads = THREADS`,
  `inter_op_num_threads = 1`, CPU execution provider, all graph optimizations.
* G2P: direct `extern "C"` FFI to system `libespeak-ng` (voice `pt-br`), reproducing
  `misaki.espeak.EspeakG2P("pt-br")` exactly: phonemizer-style punctuation preservation (marks
  `;:,.!?¡¿—…"«»“”(){}[]`, decimal `,`/`.` between digits not split), espeak
  `phonememode = IPA | TIE | (U+0361 << 8)`, tie → `^`, the 10 diphthong/affricate merges
  (`e^ɪ→A`, `t^ʃ→ʧ`, …), `«»`→`()`. Verified byte-for-byte against 23 golden strings captured from
  Python misaki 0.9.4 + espeak-ng 1.52.0.
* Text normalization (single pass, token-anchored, ordered):
  `R$ 1.234,56` → `1234 reais e 56 centavos`; `14h30` → `14 horas e 30 minutos`, `8h` → `8 horas`;
  number-attached units `kW-h/kWh`, `kg`, `mg`, `g`, `km`, `cm`, `mm`, `mL/L`, `W`, `V`, `Hz`,
  `°C`, `°F`. Everything else (%, dates, ordinals, abbreviations, decimal comma) goes to espeak-ng
  unchanged; `m` stays ambiguous and is not rewritten.
* Synthesis: NFC normalization → sentence split (hand-rolled, abbreviation-guarded `Sr.`,
  `Dr.`, `etc.`, …) → per-sentence G2P → >510-phoneme chunks cut at the last space → token ids
  `[0] + vocab ids[:510] + [0]` → ONNX run (`input_ids [1,T] int64`, `speed [1] float32`,
  output `waveform [1,S]` float32 @ 24 kHz) → concatenated to s16le mono PCM (capped at 4 MiB).
  Phoneme characters missing from the vocab are skipped and counted in a warning log (no text).
* Replies `audio-start{rate:24000,width:2,channels:1}` → `audio-chunk`s (`CHUNK_SAMPLES`, default
  2048 = 85 ms) → `audio-stop`. Unknown voice → `unknown_voice`; empty text → `empty_text`;
  non-`"text"` format → `unsupported_text_format`; non-pt-BR language → `unsupported_language`.

## Memory / CPU budget (design intent)

| Component | Resident (measured, see docs/benchmarking.md) |
|---|---|
| TinyASR models (INT4) + VAD | idle 51 MiB, peak 64 MiB (60 s max audio budget) |
| Paradee (2 × 8.5 MB int8 sessions + ORT runtime + espeak tables) | idle 69 MiB, ~247 MiB after first inference (ORT arena retained), ~525 MiB worst case observed after concurrent load |
| Idle CPU | zero polling: tokio parks on epoll; no timers, no background threads besides the sleeping inference worker |

## Decisions and rejected alternatives

* **Rust for both services**: TinyASR is a native Rust crate; using Python for TTS would add a
  Python runtime, `onnxruntime`, `misaki`, `phonemizer`, `espeakng-loader` and ~60–100 MB RSS for
  no benefit. Native keeps one toolchain and small images.
* **Link `libespeak-ng`** rather than calling an `espeak-ng` CLI per request: no subprocess per
  request and exact parity with the misaki/phonemizer call sequence. Trade-off: GPL-3.0 license
  and the `espeak-ng-data` files (pruned to 1.7 MiB).
* **Own Wyoming codec** instead of the crates.io `wyoming` 0.2.1 crate: full control of limits,
  validation and error codes; the protocol is ~300 lines.
* **Batch `Transcription`** (TinyASR full-context pass) instead of the live `Session` streaming
  API: higher accuracy on recorded HA utterances and no second state machine; `Session` would
  only feed streaming transcript events that HA does not consume today.
* **No resampler**: HA always sends 16 kHz mono s16; rejecting other rates with a clear error is
  simpler and more predictable than resampling on a low-power CPU.
* **Distroless runtime images**: `gcr.io/distroless/cc-debian13:nonroot` (29 MB: glibc, libgcc_s,
  libstdc++, no shell) replaces `debian:trixie-slim` (82 MB) on both services. STT image: 91 MB →
  31 MiB (the 3.7 MB binary is the only layer on top of the base). TTS image: 152 MB → 72 MiB:
  espeak-ng and its transitive shared libraries are copied flat into `/opt/libs` by `ldd` in the
  builder stage and found via `LD_LIBRARY_PATH`, with pruned espeak data in `/opt/espeak-data`
  (`ESPEAK_DATA_PATH`). Consequences: no shell/`id`/`sh` inside containers (compose `healthcheck`
  and `docker compose run <svc> --probe` invoke the binary directly; container `user:` config is
  inspected instead of `docker exec id`); `AUTO_DOWNLOAD` bootstrap moved from the shell entrypoint
  into the binary's `--serve` path (same behavior: verify checksums, zero network when present,
  `AUTO_DOWNLOAD=false` fails with exit 2 if missing).
* **No BuildKit-only features**: `RUN --mount=type=cache` was removed from both Dockerfiles so
  plain `docker build` / `docker compose build` works with legacy Docker engines (reported on
  NanoPi M5: "the --mount option requires BuildKit"). Build caching is therefore provided only by
  Docker's normal layer cache.
* **In-container provisioning**: the default `docker compose up -d --build` must provision models
  without manual steps, so the binaries carry a small rustls-based fetcher (no curl in image,
  no ca-certificates package). `--serve` itself never touches the network.
* **pruned espeak-ng-data**: 25 MiB → 1.7 MiB (`phondata`, `phondata-manifest`, `phonindex`,
  `phontab`, `intonations`, `pt_dict`, `en_dict`, `voices/`, `lang/roa/pt` and `pt-BR`), validated
  by the full G2P golden suite and the real-model tests.

## Upstream facts (verified 2026-12-29)

| Item | Value |
|---|---|
| TinyASR repo commit | `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (crate v0.1.0, Apache-2.0, edition 2024) |
| TinyASR model repo rev | `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` |
| Paradee repo rev | `413c93ca4bb77182e5c1962b7a8aded331da8a6a` |
| Paradee ONNX I/O | `input_ids int64 [1,T]`, `speed float32 [1]` → `waveform float32 [1,S]` @ 24 kHz |
| ONNX Runtime | 1.31.0 static build (pykeio ort dist `ms@1.31.0`), `ort` crate 2.0.0-rc.15 (api-31) |
| espeak-ng | 1.52.0 (Debian trixie) — golden G2P tests fail loudly on version drift |
| Wyoming reference lib | python `wyoming==1.12.0` |
| Home Assistant | core 2026.12.4 (`components/wyoming/stt.py`, `tts.py`, `info.py` inspected) |
| Podman/docker compose used locally | podman 5.4.2 emulation + docker-compose 2.26.1 |
