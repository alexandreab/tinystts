"""End-to-end tests of the running Wyoming services using the reference python `wyoming` client.

Prerequisites: `docker compose up -d` (both services healthy) and fixtures generated
(`scripts/gen-fixtures.sh`).
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import stft

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.asr import Transcribe, Transcript
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeVoice

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
TINYASR = (os.environ.get("TINYASR_HOST", "127.0.0.1"), int(os.environ.get("TINYASR_PORT", "10300")))
PARADEE = (os.environ.get("PARADEE_HOST", "127.0.0.1"), int(os.environ.get("PARADEE_PORT", "10200")))

PHRASES = [
    "Acenda a luz da sala.",
    "Desligue o ar-condicionado.",
    "Qual é a temperatura do quarto?",
    "A temperatura atual é de 27,5 graus Celsius.",
    "O consumo de energia hoje foi de 12 quilowatts-hora.",
]


def load_expected() -> dict:
    return json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def read_wav_bytes(path: Path) -> tuple[int, int, int, bytes]:
    with wave.open(str(path), "rb") as w:
        return (w.getframerate(), w.getsampwidth(), w.getnchannels(), w.readframes(w.getnframes()))


def wav_from_pcm(pcm: bytes, rate: int = 24000, width: int = 2, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setframerate(rate)
        w.setsampwidth(width)
        w.setnchannels(channels)
        w.writeframes(pcm)
    return buf.getvalue()


def pcm_to_f32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0


def envelope(samples: np.ndarray, frame: int = 480) -> np.ndarray:
    n = len(samples) // frame * frame
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt(np.mean(samples[:n].reshape(-1, frame) ** 2, axis=1))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def log_stft(samples: np.ndarray, rate: int) -> np.ndarray:
    _, _, z = stft(samples, fs=rate, nperseg=512, noverlap=384)
    return np.log(np.abs(z) + 1e-4)


def log_stft_cosine(a: np.ndarray, b: np.ndarray, rate: int = 24000) -> float:
    sa, sb = log_stft(a, rate), log_stft(b, rate)
    n = min(sa.shape[1], sb.shape[1])
    sa, sb = sa[:, :n], sb[:, :n]
    return float(np.dot(sa.ravel(), sb.ravel()) / (np.linalg.norm(sa) * np.linalg.norm(sb) + 1e-12))


def normalize_text(text: str) -> list[str]:
    """Lowercase, punctuation -> space, expand unit abbreviations emitted by the model."""
    table = {
        "kw": "quilowatts",
        "kwh": "quilowatts hora",
        "kg": "quilogramas",
        "km": "quilometros",
        "cm": "centimetros",
        "mm": "milimetros",
        "ml": "mililitros",
    }
    out: list[str] = []
    cleaned = "".join(c if c.isalnum() else " " for c in text.lower())
    for token in cleaned.split():
        out.extend(table.get(token, token).split())
    return out


def wer(reference: str, hypothesis: str) -> float:
    r, h = normalize_text(reference), normalize_text(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


class ServiceError(Exception):
    def __init__(self, error: Error):
        super().__init__(f"{error.code}: {error.text}")
        self.code = error.code
        self.text = error.text


async def recv(client: AsyncTcpClient, timeout: float = 30.0):
    ev = await asyncio.wait_for(client.read_event(), timeout)
    if ev is None:
        raise ConnectionError("service closed the connection")
    return ev


async def describe(host_port) -> Info:
    async with AsyncTcpClient(*host_port) as client:
        await client.write_event(Describe().event())
        ev = await recv(client, 5)
        assert Info.is_type(ev.type), ev.type
        return Info.from_event(ev)


async def transcribe_pcm(
    host_port,
    pcm: bytes,
    language: str | None = "pt-BR",
    rate: int = 16000,
    width: int = 2,
    channels: int = 1,
    chunk_bytes: int = 4096,
) -> tuple[str, str | None]:
    async with AsyncTcpClient(*host_port) as client:
        await client.write_event(Transcribe(language=language).event())
        await client.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
        for i in range(0, len(pcm), chunk_bytes):
            await client.write_event(
                AudioChunk(rate=rate, width=width, channels=channels, audio=pcm[i : i + chunk_bytes]).event()
            )
        await client.write_event(AudioStop().event())
        while True:
            ev = await recv(client, 60)
            if Transcript.is_type(ev.type):
                t = Transcript.from_event(ev)
                return t.text, t.language
            if Error.is_type(ev.type):
                raise ServiceError(Error.from_event(ev))


async def synthesize(host_port, text: str, voice: str | None = "pf_dora") -> tuple[int, int, int, bytes]:
    v = SynthesizeVoice(name=voice) if voice else None
    async with AsyncTcpClient(*host_port) as client:
        await client.write_event(Synthesize(text=text, voice=v).event())
        return await collect_audio(client)


async def collect_audio(client: AsyncTcpClient) -> tuple[int, int, int, bytes]:
    fmt = None
    pcm = bytearray()
    while True:
        ev = await recv(client, 30)
        if Error.is_type(ev.type):
            raise ServiceError(Error.from_event(ev))
        if AudioStart.is_type(ev.type):
            s = AudioStart.from_event(ev)
            fmt = (s.rate, s.width, s.channels)
        elif AudioChunk.is_type(ev.type):
            c = AudioChunk.from_event(ev)
            assert fmt is not None and (c.rate, c.width, c.channels) == fmt
            pcm.extend(c.audio)
        elif AudioStop.is_type(ev.type):
            assert fmt is not None
            return (*fmt, bytes(pcm))
        else:
            raise AssertionError(f"unexpected event {ev.type}")


# ---------------------------------------------------------------------------
# Discovery / metadata
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_describe_both_services():
    asr_info = asyncio.run(describe(TINYASR))
    assert asr_info.asr, "no asr programs advertised"
    prog = asr_info.asr[0]
    assert prog.name == "wyoming-tinyasr"
    assert prog.installed
    assert prog.requires_external_vad is True  # batch endpoint needs client-side endpointing
    assert prog.supports_transcript_streaming is False
    assert prog.prefers_auto_gain_enabled is False
    assert prog.prefers_noise_reduction_enabled is False
    langs = [lang for m in prog.models if m.installed for lang in m.languages]
    assert "pt-BR" in langs, langs

    tts_info = asyncio.run(describe(PARADEE))
    assert tts_info.tts, "no tts programs advertised"
    tprog = tts_info.tts[0]
    assert tprog.name == "wyoming-paradee"
    assert tprog.installed
    assert tprog.supports_synthesize_streaming is False
    voices = {v.name: v for v in tprog.voices if v.installed}
    assert set(voices) == {"pf_dora", "pm_alex"}, voices
    for v in voices.values():
        assert "pt-BR" in v.languages


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_stt_transcribes_all_fixtures():
    expected = load_expected()
    cases = [(f, 0.15) for f in expected["synthetic"]] + [(f, 0.25) for f in expected["human"]]
    assert len(cases) >= 7
    for fixture, limit in cases:
        rate, width, channels, pcm = read_wav_bytes(FIXTURES / fixture["audio"])
        assert (rate, width, channels) == (16000, 2, 1)
        text, language = asyncio.run(transcribe_pcm(TINYASR, pcm))
        score = wer(fixture["expected"], text)
        print(f"{fixture['audio']}: WER={score:.3f} expected={fixture['expected']!r} got={text!r}")
        assert language == "pt-BR"
        assert score <= limit, f"{fixture['audio']} WER {score:.3f} > {limit}: got {text!r}"


def test_stt_empty_audio_and_language_echo():
    text, language = asyncio.run(transcribe_pcm(TINYASR, b""))
    assert text == ""
    assert language == "pt-BR"
    rate, _, _, pcm = read_wav_bytes(FIXTURES / "stt_synth/phr1.wav")
    text, language = asyncio.run(transcribe_pcm(TINYASR, pcm, language="PT_br"))
    assert language == "pt-BR" and text
    text, language = asyncio.run(transcribe_pcm(TINYASR, pcm, language=None))
    assert language == "pt-BR" and text


def test_stt_errors_and_connection_reuse():
    async def run():
        async with AsyncTcpClient(*TINYASR) as client:
            # unsupported language -> error event, connection remains usable
            await client.write_event(Transcribe(language="fr-FR").event())
            ev = await recv(client, 5)
            assert Error.is_type(ev.type)
            assert Error.from_event(ev).code == "unsupported_language"

            # unsupported audio format -> error event, connection remains usable
            await client.write_event(Transcribe(language="pt-BR").event())
            await client.write_event(AudioStart(rate=48000, width=2, channels=1).event())
            ev = await recv(client, 5)
            assert Error.is_type(ev.type)
            assert Error.from_event(ev).code == "unsupported_audio_format"

            # still usable
            rate__, _, _, pcm = read_wav_bytes(FIXTURES / "stt_synth/phr1.wav")
            assert rate__ == 16000
            await client.write_event(Transcribe(language="pt-BR").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event())
            await client.write_event(AudioStop().event())
            ev = await recv(client, 30)
            assert Transcript.is_type(ev.type)
            assert wer("Acenda a luz da sala.", Transcript.from_event(ev).text) <= 0.15

    asyncio.run(run())


def test_stt_protocol_violations_and_disconnect():
    async def run():
        # audio-start without transcribe
        async with AsyncTcpClient(*TINYASR) as client:
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            ev = await recv(client, 5)
            assert Error.is_type(ev.type)
            assert Error.from_event(ev).code == "unexpected_event"
            ev2 = await asyncio.wait_for(client.read_event(), 5)
            assert ev2 is None, "connection should close after protocol violation"

        # malformed frame: server answers with an error event and closes
        from wyoming.event import async_read_event

        reader, writer = await asyncio.open_connection(*TINYASR)
        writer.write(b"{this is not json}\n")
        await writer.drain()
        ev = await asyncio.wait_for(async_read_event(reader), 5)
        assert ev is not None and Error.is_type(ev.type)
        assert Error.from_event(ev).code == "invalid_request"
        writer.close()
        await writer.wait_closed()

        # disconnect mid-stream must not break the server
        async with AsyncTcpClient(*TINYASR) as client:
            await client.write_event(Transcribe(language="pt-BR").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00" * 640).event())
        # new connection still works
        info = await describe(TINYASR)
        assert info.asr

    asyncio.run(run())


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_tts_synthesizes_all_phrases_both_voices():
    for voice in ("pf_dora", "pm_alex"):
        for phrase in PHRASES:
            rate, width, channels, pcm = asyncio.run(synthesize(PARADEE, phrase, voice))
            assert (rate, width, channels) == (24000, 2, 1)
            samples = pcm_to_f32(pcm)
            assert rms(samples) > 0.01, f"silent audio for {phrase!r}"
            duration = len(samples) / rate
            assert 0.5 <= duration <= 8.0, f"unexpected duration {duration} for {phrase!r}"
            # WAV assembly as HA does it:
            wav = wav_from_pcm(pcm, rate, width, channels)
            assert wav[:4] == b"RIFF"


def test_tts_reference_parity():
    """Our Rust pipeline must match the upstream python reference pipeline (duration + log-STFT)."""
    rate, width, channels, pcm = asyncio.run(synthesize(PARADEE, "Acenda a luz da sala.", "pf_dora"))
    got = pcm_to_f32(pcm)
    ref_rate, _, _, ref_pcm = read_wav_bytes(FIXTURES / "tts_ref/dora_phr1.wav")
    ref = pcm_to_f32(ref_pcm)
    assert rate == ref_rate == 24000
    dur_diff = abs(len(got) - len(ref)) / len(ref)
    assert dur_diff < 0.005, f"duration differs: {len(got)} vs {len(ref)} samples"
    cos = log_stft_cosine(got, ref, 24000)
    corr = pearson(envelope(got), envelope(ref))
    print(f"reference parity: log-stft cosine={cos:.5f} envelope corr={corr:.4f}")
    assert cos >= 0.998, f"log-STFT cosine vs python reference too low: {cos}"
    assert corr >= 0.97, f"envelope correlation too low: {corr}"


def test_tts_voices_differ_and_roundtrip_to_stt():
    dora = pcm_to_f32(asyncio.run(synthesize(PARADEE, PHRASES[0], "pf_dora"))[3])
    alex = pcm_to_f32(asyncio.run(synthesize(PARADEE, PHRASES[0], "pm_alex"))[3])
    assert pearson(envelope(dora), envelope(alex)) < 0.9, "voices should sound different"

    # Round-trip: TTS -> downsample to 16 kHz -> STT -> transcript.
    from scipy.signal import resample_poly

    pcm24 = asyncio.run(synthesize(PARADEE, PHRASES[2], "pf_dora"))[3]
    pcm16 = resample_poly(pcm_to_f32(pcm24), 2, 3).astype(np.float32)
    pcm16_i16 = np.clip(pcm16 * 32767, -32768, 32767).astype("<i2").tobytes()
    text, _ = asyncio.run(transcribe_pcm(TINYASR, pcm16_i16))
    score = wer(PHRASES[2], text)
    print(f"roundtrip TTS->STT: {text!r} WER={score:.3f}")
    assert score <= 0.2, f"round-trip transcript mismatch: {text!r}"


def test_tts_errors_keep_connection_usable():
    async def run():
        async with AsyncTcpClient(*PARADEE) as client:
            # unknown voice
            await client.write_event(Synthesize(text="olá", voice=SynthesizeVoice(name="nope")).event())
            ev = await recv(client, 10)
            assert Error.is_type(ev.type) and Error.from_event(ev).code == "unknown_voice"

            # empty text
            await client.write_event(Synthesize(text="   ").event())
            ev = await recv(client, 10)
            assert Error.is_type(ev.type) and Error.from_event(ev).code == "empty_text"

            # unsupported text format
            await client.write_event(Synthesize(text="olá", text_format="ssml").event())
            ev = await recv(client, 10)
            assert Error.is_type(ev.type) and Error.from_event(ev).code == "unsupported_text_format"

            # unsupported language
            await client.write_event(Synthesize(text="olá", voice=SynthesizeVoice(language="en-US")).event())
            ev = await recv(client, 10)
            assert Error.is_type(ev.type) and Error.from_event(ev).code == "unsupported_language"

            # ignored streaming-input events, then a normal request still works
            from wyoming.tts import SynthesizeStart

            await client.write_event(SynthesizeStart().event())
            await client.write_event(Synthesize(text="Bom dia.").event())
            rate, width, channels, pcm = await collect_audio(client)
            assert (rate, width, channels) == (24000, 2, 1) and len(pcm) > 1000

    asyncio.run(run())


def test_tts_disconnect_midstream_is_harmless():
    async def run():
        async with AsyncTcpClient(*PARADEE) as client:
            await client.write_event(Synthesize(text="Boa noite.").event())
            ev = await recv(client, 30)
            assert AudioStart.is_type(ev.type)
        # server still healthy
        info = await describe(PARADEE)
        assert info.tts

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Concurrency / sequential
# ---------------------------------------------------------------------------


def test_sequential_requests_on_one_connection():
    async def run():
        async with AsyncTcpClient(*PARADEE) as client:
            for _ in range(3):
                await client.write_event(Synthesize(text="Um dois três.").event())
                rate, width, channels, pcm = await collect_audio(client)
                assert (rate, width, channels) == (24000, 2, 1) and len(pcm) > 0
            await client.write_event(Describe().event())
            ev = await recv(client, 5)
            assert Info.is_type(ev.type)

        pcm = read_wav_bytes(FIXTURES / "stt_synth/phr1.wav")[3]
        async with AsyncTcpClient(*TINYASR) as client:
            for _ in range(2):
                await client.write_event(Transcribe(language="pt-BR").event())
                await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
                await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event())
                await client.write_event(AudioStop().event())
                ev = await recv(client, 30)
                assert Transcript.is_type(ev.type)

    asyncio.run(run())


def test_concurrent_connections():
    async def tts_one(phrase: str):
        rate, width, channels, pcm = await synthesize(PARADEE, phrase, "pf_dora")
        assert (rate, width, channels) == (24000, 2, 1) and len(pcm) > 1000

    async def stt_one():
        pcm = read_wav_bytes(FIXTURES / "stt_synth/phr3.wav")[3]
        text, language = await transcribe_pcm(TINYASR, pcm)
        assert language == "pt-BR"
        assert wer(PHRASES[2], text) <= 0.15

    async def run():
        await asyncio.gather(*(tts_one(PHRASES[i % len(PHRASES)]) for i in range(4)))
        await asyncio.gather(*(stt_one() for _ in range(4)))

    asyncio.run(run())
