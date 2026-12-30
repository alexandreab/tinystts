# Security and privacy

## Privacy

* All speech recognition and synthesis run locally inside the two containers.
* After models are provisioned the services make **no outbound network requests**: no telemetry,
  no update checks, no crash reporting, no remote logging.
* Audio, transcripts and synthesized text are never logged. `debug` logs contain only lengths,
  timings and event types. Model-loading and provisioning log file names and checksum status.
* Models are downloaded only on first start (or explicit `--fetch-models` / `AUTO_DOWNLOAD=true`)
  from the pinned Hugging Face URLs in `models/manifest.json`, verified by SHA-256.

## Wyoming protocol is unencrypted

Wyoming is plain TCP: audio, text and transcripts cross the network unencrypted. Run the services
on a trusted local network segment and allow only your Home Assistant host to reach ports 10300
and 10200. **Never publish these ports to the internet.**

Firewall examples:

```bash
# ufw (restrict to the Home Assistant host IP)
sudo ufw allow from 192.168.1.20 to any port 10300 proto tcp
sudo ufw allow from 192.168.1.20 to any port 10200 proto tcp
sudo ufw deny 10300/tcp
sudo ufw deny 10200/tcp
```

```nft
# nftables: only the HA host may reach the two services
table inet filter {
  chain input {
    tcp dport { 10300, 10200 } ip saddr 192.168.1.20 accept
    tcp dport { 10300, 10200 } drop
  }
}
```

Additional hardening options in `compose.yaml` (commented examples):

* bind published ports to a specific host address, e.g. `"192.168.1.10:10300:10300"`;
* `security_opt: ["no-new-privileges:true"]`;
* `read_only: true` with `tmpfs: [/tmp]` (the binaries only write to `/models` during
  provisioning and `/tmp` for nothing else at runtime);
* `mem_limit` / `cpus` resource limits.

Container properties:

* non-root runtime users; compose runs them as `${PUID}:${PGID}` (default 1000), the image default
  is uid 10001;
* no privileged mode, no Docker socket mount, no host networking;
* distroless runtime base images (`gcr.io/distroless/cc-debian13:nonroot`: no shell, no package manager) and small Rust binaries;
* dependencies pinned: `Cargo.lock`, `models/manifest.json` (HF revisions + SHA-256),
  `tests/integration/requirements.txt`, base image tags.

## Protocol hardening in the server

* header line ≤ 64 KiB; `data_length` ≤ 4 MiB; `payload_length` ≤ 8 MiB; malformed JSON or
  truncated blocks → `error` + disconnect;
* per-event idle timeout (`REQUEST_TIMEOUT`, default 30 s);
* bounded connections (`MAX_CONNECTIONS`, default 4) and bounded inference queue
  (`QUEUE_DEPTH`, default 2; `QUEUE_TIMEOUT`, default 20 s → `error{code:"busy"|"timeout"}`);
* bounded audio (`MAX_AUDIO_SECONDS`, default 60 s) and text (`MAX_TEXT_CHARS`, default 1000)
  inputs and bounded generated audio (4 MiB);
* strict stream state machine: out-of-order events or format changes are rejected.

## Licensing

The repository is licensed **GPL-3.0-or-later** because the TTS binary links `libespeak-ng`
(GPL-3.0-or-later) and ships its pruned `espeak-ng-data` (GPL-3.0-or-later).

| Component | License |
|---|---|
| this repository (crates, Dockerfiles, scripts, docs) | GPL-3.0-or-later |
| TinyASR library + TinyASR models (`en-es-it-pt`, …) | Apache-2.0 |
| Silero VAD (`silero_vad.onnx`) | MIT |
| Paradee-8M-PtBr ONNX models + config | Apache-2.0 |
| ONNX Runtime 1.31 (static library) | MIT |
| `libespeak-ng` + `espeak-ng-data` | GPL-3.0-or-later |
| Rust dependencies (tokio, serde, ureq, rustls/ring, flate2, sha2, ort, …) | MIT / Apache-2.0 / ISC, checked by `cargo-deny` |
| python `wyoming` (test-only) | Apache-2.0 |
| FLEURS test clips (`tests/fixtures/stt_human`) | CC-BY-4.0 (attribution in `tests/fixtures/PROVENANCE.md`) |

If you publish images built from this repository (e.g. to GHCR), the GPL requires making the
corresponding source available to recipients (this repository at the matching commit satisfies
that) and preserving the license notices.
