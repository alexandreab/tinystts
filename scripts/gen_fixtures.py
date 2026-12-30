#!/usr/bin/env python3
"""Generate test fixtures from the UPSTREAM reference pipeline (independent of our Rust code).

Outputs (all under tests/fixtures/):
  tts_ref/dora_phr{1..5}.wav   24 kHz mono s16 reference waveforms (upstream Paradee pipeline)
  tts_ref/alex_phr1.wav        24 kHz mono s16 reference waveform, male voice
  stt_synth/phr{1..5}.wav      16 kHz mono s16 downsampled copies for STT tests
  stt_human/fleurs_{1,2}.wav   16 kHz mono s16 real human PT-BR speech from FLEURS (CC-BY-4.0)
  g2p_golden.json              text -> phonemes captured from misaki.EspeakG2P("pt-br")
  info_golden.json             wyoming 1.12.0 serialized info shape (for protocol schema tests)
  expected.json                expected transcripts for every STT fixture
  PROVENANCE.md                provenance, versions, licenses
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
MODELS = ROOT / "models"

ESPEAK_LIB = "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1"
ESPEAK_DATA = "/usr/lib/x86_64-linux-gnu/espeak-ng-data"
EXPECTED_ESPEAK = (1, 52, 0)

PARADEE_REV = "413c93ca4bb77182e5c1962b7a8aded331da8a6a"
TINYASR_REV = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
FLEURS_REV = "main"

PHRASES = [
    "Acenda a luz da sala.",
    "Desligue o ar-condicionado.",
    "Qual é a temperatura do quarto?",
    "A temperatura atual é de 27,5 graus Celsius.",
    "O consumo de energia hoje foi de 12 quilowatts-hora.",
]

G2P_CASES = [
    "Acenda a luz da sala.",
    "Desligue o ar-condicionado.",
    "Qual é a temperatura do quarto?",
    "Olá, como você está?",
    "Bom dia!",
    "Boa noite.",
    "Por favor, aumente o volume da música.",
    "Feche as cortinas e apague a luz da cozinha.",
    "Ação, coração, não, avião, mamãe, pão.",
    "O rato roeu a roupa do rei de Roma.",
    "Três pratos de trigo para três tigres tristes.",
    "São Paulo, Rio de Janeiro, Belo Horizonte e Salvador.",
    "Ligue a televisão e coloque no canal sete.",
    "Choveu muito ontem à noite.",
    "O menino correu pela praia ao amanhecer.",
    "Amanhã eu vou ao mercado comprar frutas.",
    "Ele disse: «tudo bem» (eu acho).",
    "Xícara, ônibus, lâmpada, pêssego, você, índio.",
    "Primeiro, segundo; terceiro: quarto?",
    "Palavras com hífen como guarda-chuva e bem-estar.",
    "Casa",
    "   espaços   em volta   ",
    "!!!",
]

MAX_PHONEMES = 510
SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def load_g2p():
    """misaki EspeakG2P pinned to the system espeak-ng 1.52 shared library and data dir."""
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    from misaki import espeak  # module import pins espeakng_loader paths as a side effect

    # Override with the system library/data so golden output matches the Rust FFI build.
    EspeakWrapper.set_library(ESPEAK_LIB)
    EspeakWrapper.set_data_path(ESPEAK_DATA)
    version = EspeakWrapper().version
    if tuple(version) != EXPECTED_ESPEAK:
        raise SystemExit(f"espeak-ng version mismatch: {version} != {EXPECTED_ESPEAK}")
    return espeak.EspeakG2P(language="pt-br"), version


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return samples
    from scipy.signal import resample_poly

    g = np.gcd(src, dst)
    up, down = dst // g, src // g
    return resample_poly(samples, up, down).astype(np.float32)


def main() -> int:
    import onnxruntime as ort

    g2p, espeak_version = load_g2p()
    config = json.loads((MODELS / "paradee" / "config.json").read_text(encoding="utf-8"))
    vocab = config["vocab"]
    sample_rate = int(config["sample_rate"])
    assert sample_rate == 24000

    sessions = {}
    for name, path in (
        ("pf_dora", MODELS / "paradee" / "paradee_dora_int8.onnx"),
        ("pm_alex", MODELS / "paradee" / "paradee_alex_int8.onnx"),
    ):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        assert [i.name for i in s.get_inputs()] == ["input_ids", "speed"], [i.name for i in s.get_inputs()]
        assert [o.name for o in s.get_outputs()] == ["waveform"]
        sessions[name] = s

    def phonemize(text: str) -> str:
        ps = g2p(text)[0]
        return ps

    def synth(text: str, voice: str, speed: float = 1.0) -> np.ndarray:
        """Upstream paradee/tts.py pipeline, one sentence at a time."""
        parts = []
        for sentence in (s for s in SENTENCE_SPLIT.split(text.strip()) if s.strip()):
            ps = phonemize(sentence)
            chunks = []
            while len(ps) > MAX_PHONEMES:
                cut = ps.rfind(" ", 0, MAX_PHONEMES)
                cut = cut if cut > 0 else MAX_PHONEMES
                chunks.append(ps[:cut])
                ps = ps[cut:].lstrip()
            if ps:
                chunks.append(ps)
            for chunk in chunks:
                ids = [0] + [vocab[c] for c in chunk if c in vocab][:MAX_PHONEMES] + [0]
                wave_out = sessions[voice].run(
                    None,
                    {
                        "input_ids": np.array([ids], dtype=np.int64),
                        "speed": np.array([speed], dtype=np.float32),
                    },
                )[0][0]
                parts.append(wave_out.astype(np.float32))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    FIX.mkdir(parents=True, exist_ok=True)
    expected = {"synthetic": [], "human": []}

    # --- synthetic reference waveforms + STT fixtures -----------------------
    for i, phrase in enumerate(PHRASES, start=1):
        wav = synth(phrase, "pf_dora")
        write_wav(FIX / "tts_ref" / f"dora_phr{i}.wav", wav, sample_rate)
        write_wav(FIX / "stt_synth" / f"phr{i}.wav", resample(wav, sample_rate, 16000), 16000)
        expected["synthetic"].append(
            {
                "audio": f"stt_synth/phr{i}.wav",
                "reference_audio": f"tts_ref/dora_phr{i}.wav",
                "expected": phrase,
                "speaker": "synthetic (Paradee-8M pf_dora)",
            }
        )
        print(f"synthetic phrase {i}: {len(wav) / sample_rate:.2f}s -> {phrase}")

    wav = synth(PHRASES[0], "pm_alex")
    write_wav(FIX / "tts_ref" / "alex_phr1.wav", wav, sample_rate)
    print(f"reference alex phrase 1: {len(wav) / sample_rate:.2f}s")

    # --- g2p golden ---------------------------------------------------------
    cases = []
    missing_chars = set()
    for text in G2P_CASES:
        ps = phonemize(text)
        cases.append({"text": text, "phonemes": ps})
        for ch in ps:
            if ch not in vocab:
                missing_chars.add(ch)
    if missing_chars:
        raise SystemExit(f"phonemes outside vocab: {sorted(missing_chars)!r}")
    (FIX / "g2p_golden.json").write_text(
        json.dumps(
            {
                "espeak_version": ".".join(map(str, espeak_version)),
                "language": "pt-br",
                "cases": cases,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"g2p golden: {len(cases)} cases, all chars in vocab")

    # --- wyoming info schema golden ----------------------------------------
    try:
        from wyoming.info import AsrModel, AsrProgram, Attribution, Info, TtsProgram, TtsVoice

        info = Info(
            asr=[
                AsrProgram(
                    name="wyoming-tinyasr",
                    attribution=Attribution(name="dkaraush/tinyasr", url="https://github.com/dkaraush/tinyasr"),
                    installed=True,
                    description="TinyASR INT4 on-device speech recognition",
                    version="0.1.0",
                    models=[
                        AsrModel(
                            name="tinyasr-en-es-it-pt",
                            attribution=Attribution(
                                name="TelegramMessenger/TinyASR",
                                url="https://huggingface.co/TelegramMessenger/TinyASR",
                            ),
                            installed=True,
                            description="TinyASR multilingual en/es/it/pt (int4)",
                            version="0b8ad96c",
                            languages=["pt-BR", "en-US", "es-ES", "it-IT"],
                        )
                    ],
                    supports_transcript_streaming=False,
                    requires_external_vad=True,
                    prefers_auto_gain_enabled=False,
                    prefers_noise_reduction_enabled=False,
                )
            ],
            tts=[
                TtsProgram(
                    name="wyoming-paradee",
                    attribution=Attribution(
                        name="eraldohug/Paradee-8M-PtBr",
                        url="https://huggingface.co/eraldohug/Paradee-8M-PtBr",
                    ),
                    installed=True,
                    description="Paradee-8M pt-BR text-to-speech",
                    version="0.1.0",
                    voices=[
                        TtsVoice(
                            name="pf_dora",
                            attribution=Attribution(
                                name="eraldohug/Paradee-8M-PtBr",
                                url="https://huggingface.co/eraldohug/Paradee-8M-PtBr",
                            ),
                            installed=True,
                            description="Paradee-8M int8 female voice",
                            version="413c93ca",
                            languages=["pt-BR"],
                        ),
                        TtsVoice(
                            name="pm_alex",
                            attribution=Attribution(
                                name="eraldohug/Paradee-8M-PtBr",
                                url="https://huggingface.co/eraldohug/Paradee-8M-PtBr",
                            ),
                            installed=True,
                            description="Paradee-8M int8 male voice",
                            version="413c93ca",
                            languages=["pt-BR"],
                        ),
                    ],
                    supports_synthesize_streaming=False,
                )
            ],
        )
        golden = info.event().data
        (FIX / "info_golden.json").write_text(
            json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("info golden written")
    except ImportError:
        print("warning: python wyoming package not installed; skipping info golden")

    # --- FLEURS human clips -------------------------------------------------
    extra = {}
    extra_path = FIX / "PROVENANCE.extra.json"
    if extra_path.exists():
        extra = json.loads(extra_path.read_text())
    if (FIX / "stt_human" / "fleurs_1.wav").exists() and (FIX / "stt_human" / "fleurs_2.wav").exists():
        print("FLEURS human clips already present; skipping download")
        for entry in extra.get("fleurs", []):
            expected["human"].append(entry)
    else:
        try:
            human = extract_fleurs(2, FIX / "stt_human")
            for i, item in enumerate(human, start=1):
                expected["human"].append(
                    {
                        "audio": f"stt_human/fleurs_{i}.wav",
                        "expected": item["text"],
                        "speaker": f"FLEURS pt_br test, {item['speaker']}, id {item['id']}",
                    }
                )
            extra["fleurs"] = expected["human"]
            extra_path.write_text(json.dumps(extra, ensure_ascii=False, indent=2) + "\n")
        except Exception as e:  # pragma: no cover - network dependent
            print(f"warning: could not extract FLEURS clips: {e}")

    (FIX / "expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_provenance(espeak_version)
    return 0


def extract_fleurs(count: int, out_dir: Path):
    """Stream the FLEURS pt_br test tarball and extract `count` short utterances."""
    base = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/pt_br"
    tsv = urllib.request.urlopen(f"{base}/test.tsv", timeout=60).read().decode("utf-8")
    rows = [line.split("\t") for line in tsv.splitlines() if line.strip()]
    # columns: id, filename, raw_transcription, transcription, phonemes, num_samples, gender
    chosen = []
    for row in rows:
        if len(row) < 7:
            continue
        cid, fname, text, _trans, _ph, num_samples, gender = row[:7]
        try:
            samples = int(num_samples)
        except ValueError:
            continue
        if not (3 * 16000 <= samples <= 8 * 16000):
            continue
        if len(text) < 20:
            continue
        if not re.fullmatch(r"[\wÀ-ÿ ,.;:!?'\"()-]+", text):
            continue
        chosen.append({"id": fname, "file": fname, "text": text.strip(), "gender": gender})
        if len(chosen) == count:
            break
    if len(chosen) < count:
        raise SystemExit("not enough candidate FLEURS rows")
    wanted = {c["file"]: c for c in chosen}
    out_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    t0 = time.time()
    req = urllib.request.Request(f"{base}/audio/test.tar.gz")
    with urllib.request.urlopen(req, timeout=300) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                name = os.path.basename(member.name)
                if name in wanted:
                    f = tar.extractfile(member)
                    if f is None:
                        continue
                    data = f.read()
                    from scipy.io import wavfile

                    rate, arr = wavfile.read(io.BytesIO(data))
                    arr = np.asarray(arr)
                    if arr.dtype == np.int16:
                        pcm = arr.astype(np.float32) / 32768.0
                    elif arr.dtype == np.int32:
                        pcm = arr.astype(np.float32) / 2147483648.0
                    else:
                        pcm = arr.astype(np.float32)
                    if pcm.ndim > 1:
                        pcm = pcm.mean(axis=1)
                    pcm = resample(pcm, int(rate), 16000)
                    idx = [i for i, c in enumerate(chosen) if c["file"] == name][0]
                    write_wav(out_dir / f"fleurs_{idx + 1}.wav", pcm, 16000)
                    wanted[name]["speaker"] = "FEMALE" if wanted[name]["gender"] == "FEMALE" else "MALE"
                    found += 1
                    print(f"FLEURS {idx + 1}: {name} extracted after {time.time() - t0:.0f}s: {wanted[name]['text'][:60]}")
                    if found == count:
                        return [
                            {"id": c["id"], "text": c["text"], "speaker": c["speaker"] or c["gender"]}
                            for c in chosen
                        ]
    raise SystemExit("FLEURS archive ended before all clips were found")


def write_provenance(espeak_version):
    text = f"""# Fixture provenance

Generated by `scripts/gen-fixtures.sh` (`scripts/gen_fixtures.py`) on {time.strftime('%Y-%m-%d')} with
the **upstream Python reference pipeline**, independently of the Rust services.

| asset | source | license | notes |
|---|---|---|---|
| `tts_ref/*.wav`, `stt_synth/*.wav` | Paradee-8M-PtBr `onnx/paradee_*_int8.onnx` + `config.json` at rev `{PARADEE_REV}`, phonemized with `misaki 0.9.4` `EspeakG2P("pt-br")` + espeak-ng {".".join(map(str, espeak_version))} | Apache-2.0 (model) | synthetic speech; STT copies downsampled 24k→16k with `scipy.signal.resample_poly` |
| `stt_human/fleurs_*.wav` | Google FLEURS `pt_br` test split (huggingface `google/fleurs`) | CC-BY-4.0 | real human speech, 16 kHz mono s16, trimmed utterance as published |
| `g2p_golden.json` | `misaki 0.9.4` `EspeakG2P("pt-br")` linked to system `libespeak-ng {'.'.join(map(str, espeak_version))}` + `espeak-ng-data` | — | golden phoneme strings the Rust G2P must reproduce |
| `info_golden.json` | `wyoming==1.12.0` python library | Apache-2.0 | reference serialization shape of the `info` event |

Model revisions: TinyASR `{TINYASR_REV}` (Apache-2.0), Paradee-8M-PtBr `{PARADEE_REV}` (Apache-2.0).
Phrases are the representative PT-BR sentences from the project brief.

Thresholds (pre-registered before measuring Rust STT results, see plan): synthetic fixtures normalised
WER ≤ 15 %, FLEURS human clips ≤ 25 %. Expected texts are stored in `expected.json`.
WER scoring lowercases, turns punctuation into spaces, and expands common unit abbreviations the model
emits for spoken unit names (kW → quilowatts, kWh → quilowatts hora, kg/km/cm/mm/ml likewise).
TTS parity is judged by duration (±0.5 %), RMS-envelope correlation (≥ 0.97) and log-STFT cosine
(≥ 0.998) rather than raw waveform equality: ONNX Runtime INT8 kernels were measured to be bitwise
non-deterministic across runs (the reference python pipeline differs from itself by raw cosine ≈ 0.94).
"""
    (FIX / "PROVENANCE.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
