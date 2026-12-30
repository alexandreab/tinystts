# Implementation Plan — Lightweight Wyoming STT (TinyASR) + TTS (Paradee-8M pt-BR)

Status: revised after independent review round 1 (see §15) — awaiting user approval. Scope: everything in `prompt.md`
(acceptance criteria: `prompt.md` §17; final delivery checklist: `prompt.md` §18).
Repo root: `/home/alexandre/projects/tiyttsstt` (becomes `wyoming-light-voice`).

---

## 1. Verified upstream facts (reconnaissance, 2026-12-29)

All of the following was checked against live upstream sources, not assumed.

### 1.1 TinyASR (`dkaraush/tinyasr`, commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`)

- Pure-Rust library crate, **zero runtime dependencies**, `#![deny(unsafe_code)]`, edition 2024, license Apache-2.0.
  Not yet published on crates.io → consume as pinned git dependency (`rev = "c2e03f26…"`).
- Public API (`src/lib.rs`): `Models::load(Files{asr,vad})` / `Models::load_file(asr,vad)`,
  `Models::set_threads(n)`, `Models::langs()`, `Models::chunk_ms()`,
  `Session::new/push/finish` (live streaming, emits `Commit/Replace/Partial/Eou`),
  `Transcription::new(&Models, lang, beam)` + `push(&[f32])`, `finish()`, `Iterator<Item=Vec<Word>>`
  (full-context pass over a finished recording, bounded RAM ~2–3 MiB, VAD + end-of-turn built in).
- Audio contract: **mono f32, 16 kHz, [-1,1]** (`SAMPLE_RATE = 16_000`).
- Model file contract: recognizer `.tzf` **uncompressed** (int4 TZF7) + `silero_vad.onnx` (v5/v6); host must gunzip the
  HF `.gz` files. Optional `tinypar` `.tpar` (paragraphing — not useful for single HA utterances, not fetched by default).
- **One language per recognition**; language codes come from the model file (`tinyasr_lang`). The PT model is the
  multilingual `models/en-es-it-pt.tzf.gz` → languages `en, es, it, pt`. `pt-BR` maps to `pt`.
- VAD/EOU are built in (Silero VAD + end-of-turn head) → no extra VAD layer; we must NOT add redundant VAD, and must
  feed the complete utterance to `finish()` so trailing speech is not truncated. The built-in VAD/EOU is used for
  sentence segmentation inside a batch transcription, not for endpointing on the wire (HA provides utterance bounds).
- CPU portability: `src/kernels.rs` uses `std::arch::is_aarch64_feature_detected!` / `is_x86_feature_detected!`
  runtime dispatch (AVX2/AVX512, NEON, dotprod, i8mm) → **no `-C target-cpu=native`**; default target features,
  runtime detection does the rest.
- Repo also ships the model files in `models/` (Apache-2.0) — same content as HF.

### 1.2 TinyASR model (`TelegramMessenger/TinyASR`, HF rev `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`)

| file | size | sha256 |
|---|---|---|
| `models/en-es-it-pt.tzf.gz` | 32 201 841 B | `7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20` |
| `models/silero_vad.onnx.gz` | 1 936 861 B | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` |
| `models/tinypar.tpar.gz` (optional, not fetched) | 714 826 B | `cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50` |

License Apache-2.0 (model card). Silero VAD MIT (used inside the pipeline).

### 1.3 Paradee-8M Pt-BR (`eraldohug/Paradee-8M-PtBr`, HF rev `413c93ca4bb77182e5c1962b7a8aded331da8a6a`)

- Kokoro-82M distillation, 7.88M params, ONNX, Apache-2.0. **One ONNX model per voice** (no voice input tensor):
  - `onnx/paradee_dora_int8.onnx` — 8 456 320 B — sha256 `2020d311195a3a73d2db8cf3e1637c92a1192cfee28766bd36fc1b6971d38e06` (voice `pf_dora`, female)
  - `onnx/paradee_alex_int8.onnx` — 8 461 438 B — sha256 `936510430f3c68d2965f610ffb0bb85583335cdc7f5652ca7de07aabd91f06b2` (voice `pm_alex`, male)
  - fp32 variants (34.7 MB) exist; int8 is the documented recommendation and will be the default.
  - `config.json` (1 796 B) — 114-symbol IPA `vocab`, `sample_rate: 24000`, `voices: [pf_dora, pm_alex]`.
- ONNX interface per model card: `input_ids int64 [1,T]` (phoneme IDs, **padded with 0 at both ends**, `T ≤ 512`),
  `speed float32 [1]`; output `waveform float32 [1, samples]` @ **24 kHz mono**. Exact tensor names/extra inputs are
  re-verified from model metadata as the first TTS step (risk R1).
- **G2P is part of the pipeline**: upstream (`astrowar/paradee_pt`, Apache-2.0; model card quickstart) phonemizes with
  **`misaki.espeak.EspeakG2P(language="pt-br")` → espeak-ng**, then `vocab[c]` per phoneme char. The ONNX file alone
  is NOT sufficient; espeak-ng (lib + `espeak-ng-data`) is required.
- Local probe via ctypes on `libespeak-ng.so.1` (1.52.0) confirms `pt-br` IPA maps into the 114-symbol vocab
  (`æ`, `y`, `ʧ`, `ʤ`, nasal `ɐ̃`, stresses `ˈ`/`ˌ`, …).
- espeak-ng pt-BR normalization probed: numbers (`27,5` → *vinte e sete vírgula cinco*), `45%`, dates `29/12/2026`,
  `14h30`, `TV` OK. **Gaps needing our pre-normalizer**: `R$ 25,90` → *"cheu dólar vinte e cinco vírgula noventa"*
  (wrong), `kg` → *"cagê"*, `8h` → *"oitava"*. These are exactly the categories `prompt.md` §6 names.
- misaki's `EspeakG2P` post-processing (replicated exactly in Rust): `«»`→`“”`, `(`/`)`→`«`/`»`, espeak phonemize,
  diphthong/affricate map (`a^ɪ`→`I`, `a^ʊ`→`W`, `d^z`→`ʣ`, `d^ʒ`→`ʤ`, `e^ɪ`→`A`, `o^ʊ`→`O`, `ə^ʊ`→`Q`, `s^s`→`S`,
  `t^s`→`ʦ`, `t^ʃ`→`ʧ`, `ɔ^ɪ`→`Y`), drop `^`, drop `-`, `«»`→`()`. Needs tie chars: call
  `espeak_TextToPhonemes(..., phonememode = IPA|TIE(0x80))`, map `͡`→`^`; voice `pt-br`.
  No usable pure-Rust pt-BR G2P exists (`misaki-rs` is English-only; crate `espeak-ng` is a piper wrapper without ties)
  → **direct `extern "C"` FFI to system `libespeak-ng`** (~60 lines).
- Text pipeline from upstream `paradee/tts.py`: sentence split, per-sentence phonemize, >510-phoneme chunks cut at last
  space, ids `[0] + vocab ids (unknown dropped) + [0]`, one ONNX run per chunk, concatenate; `speed` passed through.

### 1.4 Wyoming protocol (`OHF-Voice/wyoming`; python lib **1.12.0**; HA core **2026.12.4**)

- Wire format per event: one JSON line `{"type":…,"data":{…},"version":"…","data_length":N,"payload_length":M}` followed
  by `N` bytes JSON `data` (merged) and `M` bytes payload (PCM). Implemented by us in Rust (~300 lines + tests) for
  strict validation/limits; third-party `wyoming` 0.2.1 crate evaluated and not needed.
- STT flow in HA (`components/wyoming/stt.py`): connect → `transcribe{language:"pt-BR"}` → `audio-start` →
  `audio-chunk`* → `audio-stop` → server sends `transcript{text,language}` or `error{text,code}`. HA's receive loop
  waits for `transcript` (or `error`); other events are ignored.
- HA picks engines using `homeassistant.util.language.matches()` (dialect scoring, so advertised `pt-BR` matches a
  pipeline language `pt-BR`); language list = `asr.models[].languages` where `installed=true`.
- `requires_external_vad`: "True if the ASR program needs an external VAD to detect the end of voice commands"
  (pywyoming `AsrProgram` default `true`). Our batch endpoint requires `audio-stop` → advertise **`true`**.
- TTS flow in HA (`components/wyoming/tts.py`): `synthesize{text, voice{name,language,speaker}, text_format}` →
  `audio-start{rate,width,channels}` → `audio-chunk{rate,width,channels,payload}`* → `audio-stop`; HA assembles WAV;
  `error{text,code}` on failure. HA sends `synthesize-start/chunk/stop` streaming input only when
  `supports_synthesize_streaming=true` → advertise `false`, tolerate/ignore those events.
- Info (`describe` → `info`): shapes per pywyoming 1.12.0 `info.py` (asr/tts program + voice/model artifacts with
  `name, attribution{name,url}, installed, description, version`).
- Optional mDNS `_wyoming._tcp.local.` discovery NOT implemented (spec allows manual configuration; keeps idle CPU at 0).

### 1.5 Runtime environment facts (this machine)

- `docker` CLI = podman 5.4.2 emulation (`docker compose` = docker-compose 2.26.1 → podman; `docker buildx` = buildah).
  Verified rootless `docker build` and `docker run --network none` work. **No binfmt/qemu-user** installed → no local
  arm64 build/run; arm64 cross-built in CI (buildx/QEMU), documented as cross-compiled (never claimed natively tested).
- Host: x86_64, 16 cores, 31 GiB RAM, Rust 1.99, cargo, `libespeak-ng1`/`espeak-ng-data` 1.52.0 installed (library only,
  no CLI), `uv` present, network available.

---

## 2. Architecture decisions

| Topic | Decision | Why / rejected alternative |
|---|---|---|
| Language | **Rust for both services**, one cargo workspace | TinyASR is native Rust (no FFI); one toolchain, small binaries, low RSS; TTS stays native too (vs Python+onnxruntime+misaki, which adds ~60–100 MB RSS and several pip packages) |
| STT engine | `tinyasr` git dep, pinned rev; `Transcription` (full-context) per request | Highest accuracy for recorded HA utterances; `Session` streaming not used in v1 (§4.3) |
| TTS engine | `ort` 2.0.0-rc.15 crate (api-31 → ONNX Runtime 1.31) + two per-voice int8 ONNX sessions | Lightest practical runtime; no PyTorch/Transformers |
| TTS G2P | `extern "C"` FFI to system `libespeak-ng` (trixie 1.52) | Byte-for-byte matches upstream `misaki.EspeakG2P`; avoids Python stack |
| Text normalization | small rule-based pre-normalizer for R$ currency, unambiguous units, `Nh` hours; everything else delegated to espeak | espeak covers numbers/%/dates; correct only documented gaps, table-tested |
| Wyoming server | own minimal async TCP server on `tokio`; own protocol codec crate | control over limits/timeouts/validation |
| CPU work isolation | **dedicated inference worker thread** per service + bounded mpsc queue (`QUEUE_DEPTH` default 2, `QUEUE_TIMEOUT` 20 s) → `error{code:"busy"}` when full/expired; tokio tasks never run inference inline | avoids stalling accept loop/timers; explicit, testable overload semantics |
| Concurrency | tokio accept loop; `MAX_CONNECTIONS` semaphore (default 4); bounded audio buffer `MAX_AUDIO_SECONDS` 60 s, `MAX_TEXT_CHARS` 1000 | deterministic RAM; HA is practically sequential per pipeline |
| Model provisioning | single path: **container entrypoint** runs `binary --fetch-models` (no-op, zero network, when files verify) then execs `--serve`; `--serve` never touches network and exits 2 with a clear message if assets missing. `scripts/download-models.sh` = wrapper over `docker compose run --rm <svc> … --fetch-models` | `prompt.md` §9 requires the default deployment to auto-obtain models; Rust fetch avoids curl in the image, keeps TLS via rustls/webpki-roots (no ca-certificates); retry-from-zero only (no range resume) |
| ORT acquisition | primary: `ort` crate `download-binaries` (crate-pinned ORT 1.31, no URL drift); verify arm64 artifact exists; fallback: Dockerfile-fetched pinned tarball (`ORT_LIB_LOCATION`) | avoids crate/runtime version drift; risk R2 |
| Docker | two small multi-stage Dockerfiles (`tinyasr/Dockerfile`, `paradee/Dockerfile`), `rust:1-slim-trixie` builder → `debian:trixie-slim` runtime, non-root user, `HEALTHCHECK` via `--healthcheck`, `STOPSIGNAL SIGTERM` | spec asks a Dockerfile per service; TTS adds `libespeak-ng1`, `espeak-ng-data`, ORT |
| Multi-arch | `ARG TARGETARCH`; no `-C target-cpu=native`; buildx `--platform linux/amd64,linux/arm64` in CI | portable binaries; runtime SIMD detection in TinyASR; ORT CPU EP |
| Logging | `log` + `env_logger`, `LOG_LEVEL` default `info`; never log audio/text/transcripts (only lengths/timings at debug) | spec §10 |
| License | **GPL-3.0-or-later** (open decision 1, §14); README states GHCR images carry GPL source-offer obligations | `libespeak-ng` + data are GPLv3; linking makes the combined binary GPL |

**Dependency inventory (licenses checked in CI via `cargo-deny`)**: `tokio` (MIT), `serde`/`serde_json` (MIT/Apache-2.0),
`log` (MIT/Apache-2.0), `env_logger` (MIT/Apache-2.0), `ureq` + `rustls` + `webpki-roots` (MIT/Apache-2.0/ISC),
`sha2` (MIT/Apache-2.0), `flate2` (MIT/Apache-2.0), `ort` (MIT/Apache-2.0) + ONNX Runtime (MIT, binary),
`tinyasr` (Apache-2.0, git), `libespeak-ng` (GPL-3.0-or-later, system); dev: `tempfile`, local HTTP fixture server.
No Python runtime in images; Python only in `tests/integration` and fixture generation (dev/CI).

---

## 3. Repository layout

```
tiyttsstt/                          (repo root)
├── README.md, LICENSE (GPL-3.0-or-later), .gitignore, .dockerignore
├── Cargo.toml (workspace), Cargo.lock (committed), deny.toml
├── compose.yaml, .env.example
├── crates/
│   ├── wyoming-protocol/           codec: Event read/write, STT/TTS/Info event structs, limits, errors
│   └── wyoming-common/             env config, TCP accept loop, connection guard, healthcheck probe,
│                                   provision (manifest fetch/verify/gunzip), logging init, inference queue
├── tinyasr/                        crate `wyoming-tinyasr`
│   ├── src/{main,config,engine,handler,audio}.rs, tests/, Dockerfile
├── paradee/                        crate `wyoming-paradee`
│   ├── src/{main,config,engine,handler,g2p,espeak,textnorm,onnx}.rs, tests/, Dockerfile
├── models/
│   ├── manifest.json               pinned URLs/revisions/sha256/sizes (no weights committed)
│   └── tinyasr/.gitkeep, paradee/.gitkeep
├── scripts/
│   ├── download-models.sh, smoke-test.sh, benchmark.sh, gen-fixtures.sh
├── tests/
│   ├── integration/                pytest + pinned `wyoming` client (requirements.txt)
│   └── fixtures/                   PT-BR WAVs (16 kHz STT, 24 kHz TTS reference), expected texts, PROVENANCE.md
├── docs/
│   ├── architecture.md, home-assistant.md, benchmarking.md, troubleshooting.md, security.md
│   ├── PLAN_implementation.md (this file)
│   └── compatibility.md            pinned HA/wyoming versions tested
└── .github/workflows/              ci.yml, docker.yml
```

Deviations from `prompt.md` §11 sample tree: cargo workspace with shared `crates/`; `dependency-manifest` replaced by
`Cargo.lock` + `cargo-deny` report; added `docs/security.md`, `docs/compatibility.md`, `deny.toml`.

---

## 4. STT service — `wyoming-tinyasr` (TCP 10300)

### 4.1 Startup (`--serve`)
1. `LOG_LEVEL` init.
2. Resolve `MODELS_DIR` (default `/models`). Required files: `en-es-it-pt.tzf` (gunzipped) and `silero_vad.onnx`
   (gunzipped) — **VAD is required and always decompressed**, no `.gz` fallback at runtime. If missing → clear error
   naming files and how to provision, exit code 2. (`--serve` never downloads; the entrypoint runs `--fetch-models`
   first when `AUTO_DOWNLOAD=true`, §6.3.)
3. `Models::load_file(asr, vad)` → fail fast with the library's message. `set_threads(THREADS)` with `THREADS`
   default **2** (0/1 = caller thread only; same variable for both services, §5.1).
4. Language map: normalize request tags case/`_`/`-`-insensitively, then map `pt→pt-BR, en→en-US, es→es-ES, it→it-IT`
   for advertisement; recognize only codes reported by `Models::langs()`; never silently substitute another language
   (unsupported explicit request language → `error{code:"unsupported_language"}`).
5. Bind `BIND_ADDR:PORT` (default `0.0.0.0:10300`), log ready line, accept until SIGTERM/SIGINT → stop accepting,
   cancel in-flight connections, exit 0.

### 4.2 Request handling (per connection)
- Framing limits: max JSON line 64 KiB, max `data_length`/`payload_length` 8 MiB; per-read idle timeout
  `REQUEST_TIMEOUT` 30 s; unknown/oversized/malformed → `error` + close. Unknown event types while idle are ignored.
- `describe` → `info` (§4.4). Healthcheck probes use a separate lightweight path excluded from `MAX_CONNECTIONS`.
- `transcribe`: language validation as §4.1 (absent → configured default `LANGUAGE`, default `pt-BR`); note the
  *requested/normalized BCP-47 tag* for the reply and the tinyasr code (`pt`) for recognition. `transcript_names` /
  `transcript_terms` are accepted and ignored in v1 (documented; no fake support).
- Stream state machine: `audio-start` (rate/width/channels) → `audio-chunk`* → `audio-stop`. `audio-start` without a
  preceding `transcribe` → error; any event out of order → error+close. Every `audio-chunk`'s `rate/width/channels`
  must equal `audio-start`'s (mismatch → `error{code:"format_changed"}`).
- Audio format: supported `rate == 16000`, `width ∈ {1,2}`, `channels ∈ {1,2}`; anything else →
  `error{code:"unsupported_audio_format"}` with a clear message. **No resampler in v1** (HA always sends 16 kHz mono
  s16le; 48 kHz input is rejected and documented). Conversion: s16le→f32 `/32768`, u8→f32 `(x-128)/128`, stereo→mono
  average. Accumulate into bounded buffer (f32 vec) capped by `MAX_AUDIO_SECONDS` (60 s) → `error{code:"audio_too_long"}`.
- Inference: enqueue job on the inference worker thread (dedicated std thread, owns `Models`; bounded mpsc queue
  `QUEUE_DEPTH`=2, wait bounded by `QUEUE_TIMEOUT`=20 s → `error{code:"busy"}`). Worker creates a fresh
  `Transcription` per job (state reset guaranteed), pushes samples in chunks, `finish()`, drains pieces, joins words
  (respecting `Word.join`), trims; replies text. `language` field in `transcript` = normalized requested BCP-47 tag
  (e.g. `pt-BR`). Empty audio → `transcript{text:""}`. Inference error → `error{code:"inference_failed"}`; connection
  stays usable for another request until client closes.
- After replying, loop for the next request on the same connection (sequential requests supported).

### 4.3 Streaming transcription
Not implemented in v1. Rationale: HA's receive loop waits for the final `transcript` and ignores chunk events; TinyASR's
`Session` API exists but is a live-mic state machine (EOU/VAD re-decodes per pause) that adds a second STT state
machine and protocol surface for no HA benefit. Documented as future work (`supports_transcript_streaming:false`).

### 4.4 Advertised info

```json
{"asr":[{"name":"wyoming-tinyasr","attribution":{"name":"dkaraush/tinyasr","url":"https://github.com/dkaraush/tinyasr"},
"installed":true,"description":"TinyASR INT4 on-device speech recognition","version":"0.1.0",
"models":[{"name":"tinyasr-en-es-it-pt","attribution":{"name":"TelegramMessenger/TinyASR","url":"https://huggingface.co/TelegramMessenger/TinyASR"},
"installed":true,"version":"0b8ad96c","languages":["pt-BR","en-US","es-ES","it-IT"],
"description":"TinyASR multilingual en/es/it/pt (int4)"}],
"supports_transcript_streaming":false,"requires_external_vad":true,
"prefers_auto_gain_enabled":false,"prefers_noise_reduction_enabled":false}]}
```
`requires_external_vad=true` because the batch endpoint needs the client to mark utterance end (verified semantics:
pywyoming `AsrProgram` default, "needs an external VAD to detect the end of voice commands"). The two `prefers_*`
flags stay `false` until measured; HA then leaves mic audio untouched (TinyASR was trained without HA-side processing).

---

## 5. TTS service — `wyoming-paradee` (TCP 10200)

### 5.1 Startup
- Load `config.json` (vocab; manifest-verified); init espeak-ng (`espeak_Initialize` + data path; voice set per call
  inside the inference worker, global espeak state guarded by the single worker); create one ONNX session per voice in
  `VOICES` (default `pf_dora,pm_alex`) — loaded once, reused; `THREADS` (default 2) → `intra_op_num_threads`,
  `inter_op_num_threads=1`, CPU EP only. Fail fast on missing/corrupt assets (provisioning as §4.1/§6.3).
- `VOICE` default `pf_dora`, must be in `VOICES`.

### 5.2 Synthesis pipeline (`engine.rs`, runs on the inference worker thread)
1. Validate: NFC normalize, char cap `MAX_TEXT_CHARS` (1000), reject empty/whitespace → `error{code:"empty_text"}`;
   unknown `text_format` (only absent or `"text"`) → `error{code:"unsupported_text_format"}`.
2. `textnorm::normalize` (§5.3).
3. Sentence split (hand-rolled, no regex lookbehind): split after `. ! ? …` + whitespace or on newlines, with an
   abbreviation guard list (`Sr.`, `Sra.`, `Dr.`, `Dra.`, `Prof.`, `etc.`, `ex.`, `aprox.`, initials `A.`) so those do
   not split; mirrors upstream `(?<=[.!?…])\s+|\n+` behavior for normal text.
4. Per sentence: G2P (§5.4) → phoneme string; chunk >510 phonemes at last space that fits (else hard cut);
   ids `[0] + vocab[c] for c in phonemes if c in vocab (cap 510) + [0]`; count dropped chars, log `warn` (count only,
   no text); test asserts 0 drops on fixture set.
5. ONNX session of the selected voice: `input_ids [1,T] i64`, `speed [1] f32` (`SPEED` default 1.0); output
   `waveform f32 [1,S]` @ 24 kHz.
6. Concatenate sentence waveforms; convert to **s16le PCM** (24 kHz mono 16-bit); cap `MAX_AUDIO_BYTES` 4 MiB.

### 5.3 Text normalization contract (`textnorm.rs`)
Single pass over the original text, ordered rules, token-anchored (a number must be adjacent, never inside a word),
unmatched text passes through untouched (rules never re-scan inserted text → structurally idempotent):
1. `R$ 1.234,56` / `R$25` / `R$ 25,90` → `… reais e … centavos` (singular/plural `um real`, `… reais`, `… centavo(s)`).
2. Hours: `14h30`/`8h30` → `… horas e 30 minutos`; `8h`/`14h` → `… horas` (espeak reads `14h30` fine but `8h` as
   ordinal `oitava`; rewriting makes both consistent).
3. Units, number-attached and ordered longest-first: `kW-h`/`kWh`/`kwh` → `quilowatts-hora`, `kg` → `quilogramas`,
   `mg` → `miligramas`, `g` → `gramas`, `km` → `quilômetros`, `cm` → `centímetros`, `mm` → `milímetros`, `mL`/`ml` →
   `mililitros`, `L`/`l` → `litros`, `W` → `watts`, `V` → `volts`, `Hz` → `hertz`, `°C` → `graus Celsius`, `°F` →
   `graus Fahrenheit`. Ambiguous `m` is **not** rewritten (left to espeak). Decimal comma / thousands dot left to espeak.
4. Everything else (percentages, dates `dd/mm/yyyy`, ordinals `1º`, `Sr.`/`Sra.`/`Dr.`/`etc.`) delegated to espeak-ng.
Tests: `5m`, `500g`, `2L`, `18h`, `R$ 25,90`, `1.234,56 kg`, `27,5 °C`, `100 W`, plain text unchanged.

### 5.4 G2P (`g2p.rs` + `espeak.rs`)
- Port of misaki `EspeakG2P("pt-br")`: pre-replace `«»`→`“”`, `(`→`«`, `)`→`»`; call espeak
  `espeak_TextToPhonemes` loop (UTF-8 mode, `phonememode = IPA|TIE`) with voice `pt-br`; map ties `͡`→`^`; apply the 10
  diphthong/affricate replacements; drop `^`; drop `-`; map `«»` back to `()`. Stress kept (`with_stress=True`).
- Verified against golden fixtures generated from Python `misaki.EspeakG2P(pt-br)` with espeak-ng 1.52.

### 5.5 Request handling
- `describe` → `info` (§5.6).
- `synthesize`: voice: `voice.name` canonical (`pf_dora`/`pm_alex`; unknown → `error{code:"unknown_voice"}`), else
  `voice.language` matching `pt`/`pt-BR` (case-insensitive) → default voice, else default. `voice.speaker` ignored.
  Enqueue job (queue/busy semantics as §4.2) → worker runs pipeline and returns the **complete PCM buffer** → connection
  task releases the queue slot, then streams `audio-start{rate:24000,width:2,channels:1}` → `audio-chunk`s
  (`CHUNK_SAMPLES` default 2048 ≈ 85 ms) → `audio-stop`. A slow client can therefore never hold the inference queue.
  Write failure/disconnect → abort cleanly.
- `synthesize-start/chunk/stop` accepted and ignored (`supports_synthesize_streaming:false`). Errors →
  `error{text,code}`, connection remains usable for another request. Never log text.

### 5.6 Advertised info
`tts: [{name:"wyoming-paradee", attribution{eraldohug/Paradee-8M-PtBr}, installed:true, version:"0.1.0",
description, supports_synthesize_streaming:false, voices:[{name:"pf_dora", languages:["pt-BR"], installed:true,
description:"Paradee-8M int8 — female voice", version:"413c93ca"}, {name:"pm_alex", …"male"}]}]`

---

## 6. Docker, Compose, provisioning

### 6.1 Dockerfiles (two, multi-stage)
- Builder: `rust:1-slim-trixie` pinned digest; `cargo build --release --locked`; TTS adds `libespeak-ng-dev`;
  ORT via `ort` `download-binaries` (pinned by crate; arm64 artifact verified first, fallback: pinned tarball + sha256
  into `/usr/local/lib`).
- Runtime: `debian:trixie-slim` (amd64+arm64), TTS adds `libespeak-ng1` + `espeak-ng-data` (attempt prune to core +
  pt files with functional test, else keep 25 MB), `libonnxruntime.so*`; binary `/app/wyoming-*`; non-root user
  `wyoming` uid 10001 (compose may override with `user: "${PUID:-1000}:${PGID:-1000}"` so a host-owned `./models` bind
  mount is writable); `HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["/app/wyoming-…","--healthcheck"]`
  (TCP connect to 127.0.0.1:$PORT, `describe`, expect `info` naming the service; probe traffic is excluded from
  `MAX_CONNECTIONS` accounting); `STOPSIGNAL SIGTERM`; entrypoint script: optional `--fetch-models` when
  `AUTO_DOWNLOAD=true`, then `exec` binary `--serve`. No ca-certificates needed (rustls + webpki-roots).
  Read-only-rootfs compatible (`/models` + `/tmp` only).

### 6.2 `compose.yaml`
- `tinyasr` (container `wyoming-tinyasr`): ports `${TINYASR_PORT:-10300}:10300`, volume `./models/tinyasr:/models`,
  env `LANGUAGE=${LANGUAGE:-pt-BR}`, `THREADS=${THREADS:-2}`, `LOG_LEVEL`, `AUTO_DOWNLOAD`, `MAX_CONNECTIONS`, `QUEUE_DEPTH`,
  `QUEUE_TIMEOUT`, `MAX_AUDIO_SECONDS`, `user: "${PUID:-1000}:${PGID:-1000}"`, `restart: unless-stopped`, `logging:`
  json-file `max-size 10m max-file 3`, resource-limit examples documented (`.env.example`, docs).
- `paradee`: `${PARADEE_PORT:-10200}:10200`, `./models/paradee:/models`, `VOICES`, `VOICE`, `SPEED`, `THREADS`,
  `LOG_LEVEL`, `AUTO_DOWNLOAD`, `MAX_CONNECTIONS`, `QUEUE_DEPTH`, `QUEUE_TIMEOUT`, `MAX_TEXT_CHARS`, `CHUNK_SAMPLES`.
- `.env.example` lists every variable with defaults/comments. `.gitignore`: `/models/*/*.{tzf,onnx,tzf.gz,onnx.gz}`,
  `target/`, `results/`, `.venv/`, `*.part`.
- Verification target: podman-emulated `docker compose up -d --build` on this host (amd64).

### 6.3 Provisioning (`wyoming-common::provision`, `models/manifest.json`)
- Entry: `{service, file, dest, url (resolve/<HF rev>/<path>), sha256, size, gz: bool}`.
- `--fetch-models`: per entry: valid `dest` present (sha256 matches) → skip (zero network); else download to `dest.part`
  (retry from zero, max 3 attempts, timeouts), verify sha256, streaming gunzip to `dest.tmp`, fsync, atomic rename;
  clean temp on failure; aggregate errors → exit 1 with file list. Manifest also covers `paradee/config.json`.
- Entrypoint: if `AUTO_DOWNLOAD=true` run `--fetch-models` before `--serve`; offline start with all files present
  performs zero network calls (tested with `--network none`).
- `scripts/download-models.sh`: `docker compose run --rm --no-deps <svc> /app/wyoming-<svc> --fetch-models` with
  `--service` option; README documents manual placement for air-gapped provisioning.

---

## 7. Tests

### 7.1 Rust unit tests
- `wyoming-protocol`: round-trips; `data_length` merge; binary payloads; unicode; rejected oversized/negative/malformed
  lengths; all event structs serialized to shapes parsed by **python `wyoming` 1.12.0** (golden JSON produced by the
  Python lib, committed).
- `wyoming-common`: env parsing; provision state machine (present/ok, bad checksum, truncated `.part`, gz) against a
  local in-process HTTP fixture server; healthcheck; inference queue (order, busy, timeout, cancellation).
- `tinyasr/audio.rs`: s16le/u8→f32, stereo downmix, format validation/errors, buffer cap.
- `paradee/textnorm.rs`, `g2p.rs`: golden phoneme strings captured from Python `misaki.EspeakG2P(pt-br)` (generated by
  `scripts/gen-fixtures.sh` in a uv venv; espeak-ng version recorded in fixture header) for the 5 prompt phrases,
  numbers, decimal comma, %, dates, times, currency, units, abbreviations, accented Unicode, digits, empty,
  punctuation-only; vocab coverage (every emitted char in `config.json` vocab); id sequences equal to Python
  `paradee/tts.py` for golden phrases; chunking >510; textnorm contract cases (§5.3).

### 7.2 Service protocol tests (mock engine, real TCP, `#[tokio::test]`)
Both services: describe/info; sequential requests on one connection; concurrent connections & limit; queue full →
`busy`; malformed JSON; oversized payload; unknown event ignored; out-of-order events (`audio-start` before
`transcribe`, chunk metadata mismatch); wrong audio format; audio/text over caps; disconnect mid-stream; inference
error propagation; idle timeout; empty input; healthcheck; SIGTERM graceful exit 0; missing/corrupt model → non-zero
exit with message (temp `MODELS_DIR`).

### 7.3 Real-model tests (gated: run when `MODELS_DIR` populated; run in CI containerized unit job and smoke)
- STT: transcribe committed fixtures: 5 synthetic PT-BR WAVs + **2 human FLEURS pt_br test clips (CC-BY-4.0, attributed)**
  with **pre-registered** normalized thresholds (synthetic WER ≤ 15 %, human WER ≤ 25 % — fixed before measuring,
  recorded in fixtures README); `pt-BR` advertised; unsupported language → error; empty audio → empty transcript.
- TTS: 5 phrases × both voices: format 24 kHz/16-bit/mono, duration band, non-silent RMS; **waveform similarity
  (cosine ≥ 0.99) vs committed Python-reference WAV** for one phrase; round-trip synthesize → STT → transcript ≥ 80 %
  words; Dora vs Alex differ (correlation < 0.5); `speed=1.2` shorter than `speed=1.0` by > 5 %; unknown voice →
  `unknown_voice`; accents OK; empty text → `error{code:"empty_text"}`; dropped-vocab-char count == 0 on fixtures.

### 7.4 End-to-end (`tests/integration/` — Python, `pytest`, pinned `requirements.txt`: `wyoming==1.12.0`, `pytest`,
`numpy`, `scipy`)
Run against `docker compose up`; compatibility matrix pinned to HA core 2026.12.4 + wyoming 1.12.0 in
`docs/compatibility.md`. Tests: `describe` both ports parsed by `wyoming.info.Info.from_event`; STT flow with
`Transcribe(language="pt-BR")` + `AudioStart(16000,2,1)` + 16 kHz fixture chunks + `AudioStop` → `Transcript` (assert
text and `language` value); TTS flow collecting `AudioStart`/`AudioChunk`/`AudioStop` → WAV parses; sequential and 4
parallel connections; malformed frame; disconnect mid-audio/mid-chunk; `docker compose stop` prompt & clean, `start`
healthy; offline start (`docker run --network none` with provisioned models); missing-models error path; provisioning
from empty models dir. `scripts/smoke-test.sh`: optional `--no-build`, compose up, wait healthy, run e2e subset, print
transcript and synthesis stats, non-zero exit on failure.

### 7.5 Fixtures (`tests/fixtures/`, generated by `scripts/gen-fixtures.sh` before STT work)
- Generation runs the **upstream Python reference pipeline** in a uv venv (`onnxruntime`, `numpy`, `misaki[espeak]`,
  `phonemizer`, `soundfile`, `huggingface_hub`) → the 5 prompt sentences in Dora voice at 24 kHz (reference WAVs for
  TTS parity), plus 16 kHz mono s16 versions for STT.
- 2 FLEURS `pt_br` test clips (16 kHz mono s16, one utterance each) extracted from the `google/fleurs` parquet;
  provenance + CC-BY-4.0 attribution in `PROVENANCE.md`; expected transcripts from FLEURS annotations (normalized).
- The Rust TTS must reproduce the Python reference WAV (parity test §7.3), so asset pipelines are validated before the
  fixtures are trusted.

---

## 8. Benchmarking (`scripts/benchmark.sh` + `tests/integration/bench.py`)

- Measures: image sizes, model sizes, total runtime asset size, startup time (compose up → healthy), idle RSS
  (cgroup `memory.current` + `docker stats`), idle CPU over 30 s (`cpu.stat` delta), compute peak RSS (`memory.peak`
  where cgroup v2 allows), STT RTF and latency after `audio-stop`, TTS time-to-first-chunk & total time & RTF,
  resource use over 20 repeated requests (RSS/CPU), container CPU during inference.
- Metadata recorded in every result: arch, cpu model, kernel, RAM, container runtime version, model revisions + sha256,
  ORT & espeak-ng versions, `THREADS`, build flags. `docs/benchmarking.md` separates **measured here** from upstream
  claims; no numbers for hardware not run (ARM64 boards listed as `not measured`).
- Output `results/<timestamp>.{json,md}`. `--compare` (opt-in) runs the same probes against pinned
  `rhasspy/wyoming-faster-whisper` (tiny-int8) and `rhasspy/wyoming-piper` (low/medium) images when pulled; clearly
  labelled optional.

---

## 9. Security, privacy, licensing

- Local-only inference, zero outbound requests after provisioning; no telemetry/update checks. Non-root, no privileged,
  no docker socket, no host networking; read-only-rootfs recipe in docs.
- Protocol hardening: length caps, idle/write timeouts, bounded queues/connections/buffers, graceful errors.
  Unencrypted TCP limitation documented with firewall recipes (ufw/nftables allow from HA IP only) and bind-address
  option; "do not expose to the internet".
- No content logging (debug logs: lengths/timings only).
- Licenses: TinyASR + models Apache-2.0, bundled Silero VAD MIT, Paradee-8M-PtBr Apache-2.0, ONNX Runtime MIT,
  espeak-ng lib+data GPL-3.0-or-later → repo GPL-3.0-or-later; **README states that publishing GHCR images triggers GPL
  source-offer obligations**; `paradee_pt` used as reference only (not vendored).

---

## 10. CI (`.github/workflows`)

- `ci.yml`: `cargo fmt --check`; `cargo clippy --all-targets -D warnings`; `cargo test --workspace` in a
  `debian:trixie-slim` job with `libespeak-ng1`/`espeak-ng-data` 1.52 (golden G2P tests always match the pinned
  espeak; a version check fails loudly on drift); `cargo deny check`; `docker compose config -q`; python integration
  smoke against containers on amd64 (models downloaded/cached); license report artifact.
- `docker.yml`: setup-qemu + buildx build `linux/amd64,linux/arm64` for both images (push GHCR on main/tags when
  credentials exist); arm64 labeled cross-built; optional QEMU smoke job labeled emulated; amd64 smoke +
  `scripts/smoke-test.sh` with real models; optional scheduled benchmark artifact.

---

## 11. Documentation deliverables

- `README.md`: overview, quick start (`docker compose up -d --build` + HA steps), env reference, model table
  (sizes/revisions/sha256/licenses), offline operation, security warning, supported architectures, limitations,
  **verification matrix** (what was run here vs cross-compiled vs not run), GPL/image note.
- `docs/architecture.md`: components/data flow, protocol details, worker/queue model, memory budget, decisions and
  rejected alternatives, upstream fact table.
- `docs/home-assistant.md`: `prompt.md` §14 procedure mapped step by step, `pt-BR` pipeline setup, voice selection,
  sample `describe` output, expected UI.
- `docs/benchmarking.md`: method, measured results vs upstream claims, reproduce on Orange Pi Zero 2W / NanoPi M5.
- `docs/troubleshooting.md`: missing models, checksum failure, wrong arch/illegal instruction, espeak data, ports,
  language not shown, logs.
- `docs/security.md`: threat model, unencrypted Wyoming, firewall recipes, hardening options.
- `docs/compatibility.md`: pinned HA 2026.12.4 / wyoming 1.12.0 test matrix.

---

## 12. Execution order & verification gates

| # | Step | Gate |
|---|---|---|
| 0 | Dev venv + `scripts/gen-fixtures.sh`: upstream Python pipeline → 24 kHz reference WAVs, 16 kHz STT fixtures, FLEURS human clips, misaki golden phonemes, python-wyoming golden event JSON | files in `tests/fixtures/`; provenance recorded |
| 1 | Workspace + `wyoming-protocol` codec + tests | `cargo test -p wyoming-protocol`; golden JSON parses via python `wyoming` 1.12.0 |
| 2 | `wyoming-common` (config, server loop, queue worker, provision, healthcheck) + tests | `cargo test -p wyoming-common` |
| 3 | TTS direct inference probe (`--probe "text" out.wav`): verify ONNX I/O metadata; build `espeak.rs`/`g2p.rs`/`textnorm.rs`/`onnx.rs` | `cargo test -p wyoming-paradee` (g2p/textnorm goldens); `--probe` WAV within parity threshold vs Python reference; RMS/format OK |
| 4 | STT direct inference probe (`--probe file.wav`) on 16 kHz fixtures | transcript at/below threshold; RSS measured |
| 5 | TTS Wyoming handler + mock tests + real-model tests | `cargo test -p wyoming-paradee`; handler e2e over TCP with real model |
| 6 | STT Wyoming handler + mock tests + real-model tests | `cargo test -p wyoming-tinyasr` |
| 7 | Paradee Dockerfile + compose service | `docker compose up -d --build paradee` healthy; pytest TTS passes |
| 8 | TinyASR Dockerfile + compose service | `docker compose up -d --build tinyasr` healthy; pytest STT passes |
| 9 | Provisioning e2e (fresh `./models` → auto-fetch → offline restart, `--network none`) | fresh-dir `compose up`; offline `--healthcheck` OK |
| 10 | Fixtures + `scripts/smoke-test.sh` full run | `docker compose up -d --build && scripts/smoke-test.sh` exit 0 |
| 11 | Full integration suite (concurrency, errors, disconnects, restart) | `pytest tests/integration` green |
| 12 | Benchmark script + measured results | `results/*.json` written; numbers pasted into docs |
| 13 | Docs, CI, `cargo fmt/clippy/test`, `docker compose config` | all gates re-run clean; final report per `prompt.md` §18 |

Every gate is executed for real. Native ARM64 execution and a real Home Assistant instance are not available here and
will be reported as unverified, never claimed.

---

## 13. Risks

- **R1** Paradee HF per-voice ONNX tensor names/inputs: verify metadata before writing `onnx.rs`; adapt if a `voice`
  input exists. (Step 3, before any handler code.)
- **R2** ORT prebuilt availability for linux/arm64 incl. glibc on trixie: verify in step 3/CI; fallback pinned tarball.
- **R3** espeak-ng version drift (1.51 vs 1.52): base image + CI pinned to trixie 1.52; golden tests fail loudly on
  mismatch; golden header records espeak version.
- **R4** Rootless podman compose quirks (`healthcheck`, `user:`, `mem_limit`): verified while implementing; compose
  stays standard Docker Compose v2.
- **R5** No local qemu binfmt → arm64 only cross-built in CI; reported as such.
- **R6** `espeak-ng-data` 25 MB: try prune to needed files + functional test; else accept and report size.
- **R7** FLEURS parquet extraction size (~hundreds MB, once): fine with 212 GB free; fallback: ask user for a short
  recording.
- **R8** Synthetic fixture speech is easier than human speech: mitigated by the 2 FLEURS human clips.

---

## 14. Open decisions for the user

1. **License**: GPL-3.0-or-later (default, espeak-ng linkage) — confirm or choose alternative (separate-process
   espeak-ng CLI keeps Apache-2.0 but adds the `espeak-ng` package/data and a child process per request; or Apache-2.0
   `phonemas_ptbr` G2P which lacks number/currency expansion → we'd own all normalization).
2. **Default TTS voice** `pf_dora`, with `pm_alex` also advertised — confirm.
3. **Voice names exposed to HA**: canonical `pf_dora` / `pm_alex` only (no `dora`/`alex` aliases) — confirm.
4. **Fixtures**: 5 synthetic (upstream Python pipeline) + 2 FLEURS CC-BY-4.0 human clips — acceptable, or supply your
   own clip / prefer none?
5. **Advertise flags**: `requires_external_vad=true`, `prefers_auto_gain_enabled=false`,
   `prefers_noise_reduction_enabled=false` — confirm default (change only if measured).

---

## 15. Reconciliation log — independent review round 1

Reviewer verdict: REVISE (well-grounded, structurally sound). Resolution of each point:

**Blocking (all applied)**
1. Circular fixture/STT ordering → new Step 0 generates all fixtures via the upstream Python pipeline before any Rust
   service work; §12 reordered; independent FLEURS clips added.
2. Invalid Rust-regex lookbehind + abbreviation contradiction → hand-rolled sentence splitter with abbreviation guard
   list (§5.2 step 3).
3. CPU inference on tokio tasks / lock held while streaming → dedicated inference worker thread + bounded queue;
   TTS returns full PCM from worker, streams after releasing queue; busy error (§2, §4.2, §5.5).
4. `requires_external_vad:false` → corrected to `true` (pywyoming: "needs an external VAD to detect the end of voice
   commands"; batch endpoint needs `audio-stop`); `prefers_*` set `false` pending measurement.
5. espeak golden tests outside pinned container → CI runs workspace tests in `debian:trixie-slim` with espeak 1.52;
   version recorded in goldens (§10).
6. Fixture format mismatch → STT fixtures generated at 16 kHz mono s16; fixture formats explicit per service (§7.5).

**Important (all applied)**
- THREADS default unified to 2 (binary, compose, both services; 0/1 = single-thread).
- Resampler removed: STT accepts only 16 kHz, widths 1/2, channels 1/2, else clear error; "zero-copy" claim dropped.
- TTS content-level check: cosine ≥ 0.99 vs committed Python-reference WAV + STT round-trip check (§7.3).
- STT independent human clips (FLEURS pt_br, CC-BY-4.0) with pre-registered thresholds (§7.3).
- textnorm: ordered, token-anchored, single-pass contract; `m` not rewritten; tests for `5m`, `500g`, `2L`, `18h`.
- Vocab-drop accounting: warn log + zero-drop test on fixtures.
- Timeouts/queue: idle timeout vs queue timeout vs busy error defined (§4.2).
- Provisioning single path: entrypoint → `--fetch-models`; `--serve` never touches network.
- HA/pywyoming pinned: `wyoming==1.12.0`, HA core 2026.12.4, documented in `docs/compatibility.md`.
- `transcript.language` = normalized requested BCP-47 tag; per-chunk metadata consistency validated; `audio-start`
  without `transcribe` → error.
- `prefers_auto_gain/noise_reduction` → false (untested).
- ORT version pinned via `ort` `download-binaries` (no crate/lib drift); fallback documented.
- GPL GHCR source-offer obligation stated in README/§9.

**Minor (applied)**: §4.1 editorial residue fixed; dependency inventory added (§2); hardware speculation dropped;
language tag normalization case/separator-insensitive; advertised language mapping explicit (pt→pt-BR etc.); unknown
`text_format` rejected; tolerance-based Dora≠Alex and speed checks; pinned `requirements.txt` + WAV handling in gen
script; healthcheck interval/timeout + excluded from connection accounting; pointer to `prompt.md` §17/§18 added.

**Simplifications accepted**: streaming transcription deferred (§4.3, `stream.rs` dropped); biasing ignored in v1;
sinc resampler dropped; provisioning resume dropped; `SENTENCE_SILENCE_MS` dropped; voice aliases dropped.

**Simplifications rejected (with reason)**: host-side curl provisioning instead of in-container fetch — rejected
because `prompt.md` §9 requires the default `docker compose up -d --build` deployment to obtain models automatically
without manual steps; single shared Dockerfile — rejected because `prompt.md` §8 asks for a Dockerfile per service and
the two differ meaningfully (espeak/ORT, healthcheck names); dropping `--compare` baselines — kept as opt-in because
`prompt.md` §13 asks for optional comparisons against faster-whisper/piper.

## 16. Implementation & verification record

Everything in §§1–15 was implemented as specified with these deliberate deviations, each validated by real
tool output:

| Deviation | Reason | Evidence |
|---|---|---|
| Raw-waveform byte/cosine equality replaced by duration (±0.5 %), RMS-envelope correlation (≥0.97) and log-STFT cosine (≥0.998) | ONNX Runtime INT8 multi-threaded kernels are bitwise non-deterministic; the upstream Python reference differs from itself by raw cosine ≈ 0.94 | `paradee/tests/real_model.rs`; `tests/fixtures/PROVENANCE.md`; e2e `tts_parity` |
| `espeak-ng-data` pruned to 1.7 MiB in the TTS image | size; the full G2P golden suite and real-model tests pass with only the minimal file set | `paradee/Dockerfile`; `docs/architecture.md` |
| `requires_external_vad` advertised `true` for batch STT | HA's pipeline must endpoint the utterance and send `audio-stop`; matches pywyoming `AsrProgram` default | `tinyasr/src/handler.rs`; `docs/home-assistant.md`; `docs/compatibility.md` |
| WER normalisation expands unit abbreviations (kW, kWh, kg, km, …) | TinyASR emits "12 kW" for "12 quilowatts-hora" | `tinyasr/tests/real_model.rs`; `tests/fixtures/PROVENANCE.md` |
| G2P golden test checks espeak-ng version prefix and fails on drift | phoneme output is version-sensitive; container pins Debian trixie espeak-ng 1.52.0 | `paradee/tests/g2p_golden.rs`; `docs/compatibility.md` |
| Compose maps `STT_LANGUAGE` (default `pt-BR`) to the STT container's `LANGUAGE` | the host `LANGUAGE` gettext locale leaked into `${LANGUAGE:-pt-BR}` and selected `en-US`; caught in the live stack test | `compose.yaml`, `.env.example`; log now shows `default=pt (pt-BR)` |
| Explicit compose `healthcheck:` blocks added | podman OCI image format drops Dockerfile `HEALTHCHECK`; compose-level healthcheck works on Docker and podman | `compose.yaml`; `test_compose_services_running_and_healthy` |
| `paradee/Dockerfile` builder installs `g++` (libstdc++ dev) | static ORT links `-lstdc++` | successful `podman build` of the TTS image |
| `models/*` dockerignore rule uses `models/*` + `!models/manifest.json` and Dockerfiles copy the manifest | compile-time `include_str!` of the manifest | successful image builds |
| Runtime base `debian:trixie-slim` replaced by `gcr.io/distroless/cc-debian13:nonroot`; shell entrypoint scripts removed, `AUTO_DOWNLOAD` bootstrap moved into `--serve`; TTS libs copied to `/opt/libs` + `LD_LIBRARY_PATH`, espeak data to `/opt/espeak-data` | `prompt.md` "prefer the smallest practical runtime / minimal runtime images": debian slim was 82 MB of the 89 MB STT image | images 89.1→31.4 MiB (STT) and 152→71.8 MiB (TTS); 16/16 non-network + 2/2 network tests still pass; benchmark refreshed (`results/20261229-215451.*`) |
| `RUN --mount=type=cache` removed from Dockerfiles | legacy Docker engines without BuildKit fail with "the --mount option requires BuildKit" (reported by user building on a NanoPi M5) | `podman build` of both updated Dockerfiles succeeds; no BuildKit-only instructions remain |
| Integration tests inspect `Config.User` instead of `docker exec id -u`, `wait_healthy` uses `--healthcheck` only | distroless images have no shell/`id` | `tests/integration/run.sh -m "not network"`: 16 passed |

Verification results (real runs, 2026-12-29/30, amd64 host, podman 5.4.2):

* `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings` clean.
* `cargo test --workspace` and `cargo test --release --workspace`: all pass (unit, protocol, golden G2P,
  real-model TTS/STT).
* `podman build` of both images succeeds; `docker compose up -d` starts both containers, both become
  `healthy` (startup 1.46 s STT / 2.93 s TTS).
* `tests/integration/run.sh -m "not network"`: **16 passed** (wyoming protocol e2e incl. STT/TTS parity,
  errors, concurrency; docker CLI offline start/graceful shutdown/missing-models error; compose health, non-root).
* `tests/integration/run.sh -m network`: **2 passed** (provisioning from empty models dir inside containers,
  checksum verification, offline restart).
* `scripts/benchmark.sh`: results in `results/20261229-215451.{json,md}` (distroless images), summarised in
  `docs/benchmarking.md` and `README.md` (images 31.4 / 71.8 MiB, total assets 157 MiB, STT RTF 0.031,
  TTS RTF 0.047, idle 51 / 69 MiB, peak 64 / 247 MiB; a pre-distroless run gave the same speed with
  89 / 152 MiB images).
* `MODELS_DIR=… ./wyoming-{tinyasr,paradee} --fetch-models`: real HTTPS download, checksum verified,
  second run "present, checksum ok" with no network.
* Not verified here: runtime on ARM64 hardware (no board/QEMU), live Home Assistant instance, CI workflows
  (written but not executed in GitHub Actions). All three are flagged as such in README/docs.
