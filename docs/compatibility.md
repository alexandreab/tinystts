# Compatibility matrix

The protocol behaviour was validated against the exact library Home Assistant uses to talk to
Wyoming services.

| Component | Version | How it was used |
|---|---|---|
| Home Assistant core | 2026.12.4 (`components/wyoming/stt.py`, `tts.py`, `info.py`) | Source inspected to match the exact event sequences, `Info` shapes and `language_util.matches` behaviour; no live HA instance in the build environment |
| python `wyoming` | 1.12.0 (pinned in `tests/integration/requirements.txt`) | Reference client/server library used by the e2e tests (`describe` → `Info.from_event`, `Transcribe`/`AudioStart`/`AudioChunk`/`AudioStop`/`Transcript`, `Synthesize`/`AudioStart`/`AudioChunk`/`AudioStop`, `Error`) |
| Protocol version string emitted | `1.12.0` | Written in every outgoing event header (`version`) |
| espeak-ng | 1.52.0 (Debian trixie) | Golden G2P phoneme fixtures recorded with this version; the Rust FFI checks the version string and the golden test fails on drift |
| ONNX Runtime | 1.31.0 (static, via `ort` 2.0.0-rc.15 / `ort-sys`) | Model runs through the same `ort` API level (`api-31`) |
| Paradee-8M-PtBr | HF rev `413c93ca4bb77182e5c1962b7a8aded331da8a6a` | `pf_dora`, `pm_alex` INT8 ONNX + `config.json` |
| TinyASR | git rev `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`; HF model rev `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` | `en-es-it-pt.tzf` + `silero_vad.onnx` |

## Language tags

| TinyASR model code | Advertised to HA | Request matching |
|---|---|---|
| `pt` | `pt-BR` | `pt-BR`, `pt_BR`, `pt-br`, `pt` |
| `en` | `en-US` | `en-US`, `en`, `en-GB` (base match) |
| `es` | `es-ES` | `es-ES`, `es` |
| `it` | `it-IT` | `it-IT`, `it` |

Paradee TTS voices advertise `pt-BR`; `synthesize` accepts `voice.name` (`pf_dora`, `pm_alex`),
`voice.language` `pt`/`pt-BR`, or no voice (default `pf_dora`). Any other language tag returns
`error{code:"unsupported_language"}`.

## Service description flags

| Flag | wyoming-tinyasr | wyoming-paradee |
|---|---|---|
| `supports_transcript_streaming` | `false` | — |
| `supports_synthesize_streaming` | — | `false` |
| `requires_external_vad` | `true` | — |
| `prefers_auto_gain_enabled` | `false` | — |
| `prefers_noise_reduction_enabled` | `false` | — |

HA reads `requires_external_vad` to decide whether its pipeline performs endpointing; the batch
STT endpoint needs the client to send `audio-stop`, so `true` is the correct value (it is also the
pywyoming/library default).
