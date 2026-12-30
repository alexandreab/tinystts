# Home Assistant integration

Tested against the Home Assistant core 2026.12.4 Wyoming integration source and the reference
`wyoming==1.12.0` python library. A live Home Assistant instance was not available in the build
environment, so the steps below follow HA's documented flow; `scripts/smoke-test.sh` exercises the
exact protocol sequences HA uses (`describe`, `transcribe` + `audio-start/chunk/stop` +
`transcript`, `synthesize` + `audio-start/chunk/stop`).

## 1. Start the services

```bash
docker compose up -d --build
docker compose ps          # both containers should become "healthy"
```

Models are provisioned automatically into `./models/tinyasr` and `./models/paradee` on first start.
If your Docker host is not the machine running Home Assistant, note its IP address (e.g.
`192.168.1.10`).

## 2. Add the Wyoming integration (twice)

1. In Home Assistant: **Settings → Devices & services → Add integration**.
2. Search for **Wyoming Protocol**.
3. Enter **Host**: Docker host IP, **Port**: `10300` → the integration shows a **wyoming-tinyasr**
   Speech-to-text entity.
4. Repeat **Add integration → Wyoming Protocol** with **Host**: Docker host IP, **Port**: `10200` →
   **wyoming-paradee** Text-to-speech entity with voices `pf_dora` and `pm_alex`.

Manual configuration is the supported path; mDNS auto-discovery is not implemented.

## 3. Create the Assist pipeline

1. **Settings → Voice assistants → Add assistant** (or edit an existing pipeline).
2. **Language**: Portuguese (Brazil).
3. **Conversation agent**: your preferred agent.
4. **Speech-to-text**: *wyoming-tinyasr* — its language list must show `pt-BR` (also `en-US`,
   `es-ES`, `it-IT` from the multilingual model).
5. **Text-to-speech**: *wyoming-paradee*; choose voice `pf_dora` (female) or `pm_alex` (male).
6. Save and test with "Acenda a luz da sala." style phrases.

## What the services advertise

`wyoming-tinyasr` (`describe` → `info`):

```json
{"asr": [{
  "name": "wyoming-tinyasr",
  "installed": true,
  "version": "0.1.0",
  "description": "TinyASR INT4 on-device speech recognition",
  "models": [{
    "name": "tinyasr-en-es-it-pt", "installed": true, "version": "0b8ad96c",
    "languages": ["en-US", "es-ES", "it-IT", "pt-BR"],
    "attribution": {"name": "TelegramMessenger/TinyASR", "url": "https://huggingface.co/TelegramMessenger/TinyASR"}
  }],
  "supports_transcript_streaming": false,
  "requires_external_vad": true,
  "prefers_auto_gain_enabled": false,
  "prefers_noise_reduction_enabled": false
}]}
```

`requires_external_vad=true` tells Home Assistant's pipeline to cut the utterance with its own
voice-activity detection and then send `audio-stop`, which the batch STT endpoint requires.
`prefers_auto_gain_enabled` / `prefers_noise_reduction_enabled` are `false` because TinyASR was
trained on unprocessed audio and these client-side processing steps were not measured.

`wyoming-paradee` (`describe` → `info`):

```json
{"tts": [{
  "name": "wyoming-paradee", "installed": true, "version": "0.1.0",
  "description": "Paradee-8M pt-BR text-to-speech (ONNX Runtime + espeak-ng)",
  "supports_synthesize_streaming": false,
  "voices": [
    {"name": "pf_dora", "installed": true, "languages": ["pt-BR"], "version": "413c93ca",
     "description": "Paradee-8M int8 — female voice"},
    {"name": "pm_alex", "installed": true, "languages": ["pt-BR"], "version": "413c93ca",
     "description": "Paradee-8M int8 — male voice"}
  ]
}]}
```

(HA reads `name`, `attribution`, `installed`, `description`, `version`, `languages`.)

## Protocol sequences HA uses

STT:

```
-> transcribe {"language": "pt-BR"}
-> audio-start {"rate": 16000, "width": 2, "channels": 1}
-> audio-chunk {"rate": 16000, "width": 2, "channels": 1, "timestamp": null} + payload
-> audio-stop
<- transcript {"text": "...", "language": "pt-BR"}
```

TTS:

```
-> synthesize {"text": "...", "voice": {"name": "pf_dora"}}
<- audio-start {"rate": 24000, "width": 2, "channels": 1}
<- audio-chunk  {"rate": 24000, "width": 2, "channels": 1, "timestamp": null} + payload (85 ms)
<- audio-stop
```

Errors are reported as `error {"text": "...", "code": "..."}`; HA surfaces them as pipeline errors.
