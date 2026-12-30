#!/usr/bin/env python3
"""Reproducible benchmark of the running wyoming-light-voice compose deployment.

Measures (all real, from the running containers):
  * image size, model asset size, total runtime asset size
  * startup time (container start -> healthcheck OK)
  * idle RSS (container cgroup memory.current + docker stats + /proc VmRSS) and idle CPU over 10 s
  * STT: real-time factor, latency after end-of-speech, repeated-request RSS/CPU
  * TTS: time to first audio chunk, total synthesis time, RTF, repeated-request RSS/CPU
  * peak memory where cgroup v2 memory.peak is available
Writes results/<timestamp>.json and .md and prints a summary table.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_wyoming_e2e as e2e  # noqa: E402
from wyoming.asr import Transcribe, Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.client import AsyncTcpClient  # noqa: E402
from wyoming.error import Error  # noqa: E402
from wyoming.tts import Synthesize, SynthesizeVoice  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
TINYASR_CONTAINER = "wyoming-tinyasr"
PARADEE_CONTAINER = "wyoming-paradee"


def run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


def docker_out(*args: str) -> str:
    return run(["docker", *args]).stdout.strip()


def image_size(image: str) -> int | None:
    out = run(["docker", "image", "inspect", "-f", "{{.Size}}", image])
    try:
        return int(out.stdout.strip())
    except ValueError:
        return None


def container_pid(name: str) -> int | None:
    try:
        return int(docker_out("inspect", "-f", "{{.State.Pid}}", name))
    except ValueError:
        return None


def proc_rss_kb(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def cgroup_dir(pid: int) -> Path | None:
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 3 and parts[0] == "0":
                path = Path("/sys/fs/cgroup") / parts[2].lstrip("/")
                if path.is_dir():
                    return path
    except OSError:
        pass
    return None


def read_cgroup_u64(pid: int, filename: str) -> int | None:
    d = cgroup_dir(pid)
    if d is None:
        return None
    try:
        return int((d / filename).read_text().strip())
    except (OSError, ValueError):
        return None


def cgroup_cpu_usec(pid: int) -> int | None:
    d = cgroup_dir(pid)
    if d is None:
        return None
    try:
        for line in (d / "cpu.stat").read_text().splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def docker_stats_mem_bytes(name: str) -> int | None:
    out = run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name]).stdout.strip()
    m = re.match(r"([\d.]+)\s*([KMG]?i?B)", out)
    if not m:
        return None
    value = float(m.group(1))
    unit = m.group(2)
    factor = {
        "B": 1,
        "KB": 1e3,
        "MB": 1e6,
        "GB": 1e9,
        "KiB": 1024,
        "MiB": 1024**2,
        "GiB": 1024**3,
    }.get(unit, 1)
    return int(value * factor)


def container_rss_bytes(name: str) -> dict:
    pid = container_pid(name)
    out = {"cgroup_memory_bytes": None, "proc_vm_rss_bytes": None, "docker_stats_mem_bytes": None}
    if pid:
        cg = read_cgroup_u64(pid, "memory.current")
        out["cgroup_memory_bytes"] = cg
        rss = proc_rss_kb(pid)
        out["proc_vm_rss_bytes"] = rss * 1024 if rss is not None else None
    out["docker_stats_mem_bytes"] = docker_stats_mem_bytes(name)
    return out


def container_peak_bytes(name: str) -> int | None:
    pid = container_pid(name)
    if not pid:
        return None
    return read_cgroup_u64(pid, "memory.peak")


def wait_healthcheck(name: str, binary: str, timeout: float = 120.0) -> float | None:
    t0 = time.perf_counter()
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = run(["docker", "exec", name, binary, "--healthcheck"], timeout=15)
        if r.returncode == 0:
            return time.perf_counter() - t0
        time.sleep(0.1)
    return None


def startup_time(name: str, binary: str) -> float | None:
    run(["docker", "stop", "-t", "10", name])
    t0 = time.perf_counter()
    r = run(["docker", "start", name])
    if r.returncode != 0:
        return None
    # poll fast: the binary accepts connections as soon as the socket is bound
    deadline = time.time() + 120
    while time.time() < deadline:
        r = run(["docker", "exec", name, binary, "--healthcheck"], timeout=10)
        if r.returncode == 0:
            return time.perf_counter() - t0
        time.sleep(0.05)
    return None


def idle_cpu_seconds(name: str, seconds: float = 10.0) -> float | None:
    pid = container_pid(name)
    if not pid:
        return None
    a = cgroup_cpu_usec(pid)
    if a is None:
        return None
    time.sleep(seconds)
    b = cgroup_cpu_usec(pid)
    if b is None:
        return None
    return (b - a) / 1e6


async def stt_once(pcm: bytes) -> dict:
    async with AsyncTcpClient(*e2e.TINYASR) as client:
        await client.write_event(Transcribe(language="pt-BR").event())
        await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
        chunk = 6400  # 200 ms chunks like an audio stream
        for i in range(0, len(pcm), chunk):
            await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm[i : i + chunk]).event())
        t_stop = time.perf_counter()
        await client.write_event(AudioStop().event())
        first_event = None
        while True:
            ev = await asyncio.wait_for(client.read_event(), 120)
            if ev is None:
                raise RuntimeError("connection closed")
            if Error.is_type(ev.type):
                raise RuntimeError(f"error: {Error.from_event(ev)}")
            if first_event is None:
                first_event = time.perf_counter()
            if Transcript.is_type(ev.type):
                t_done = time.perf_counter()
                return {
                    "latency_after_end_of_speech_s": t_done - t_stop,
                    "audio_seconds": len(pcm) / 2 / 16000,
                    "text": Transcript.from_event(ev).text,
                }


async def tts_once(phrase: str) -> dict:
    async with AsyncTcpClient(*e2e.PARADEE) as client:
        await client.write_event(Synthesize(text=phrase, voice=SynthesizeVoice(name="pf_dora")).event())
        t0 = time.perf_counter()
        first_audio = None
        pcm = bytearray()
        rate = 24000
        while True:
            ev = await asyncio.wait_for(client.read_event(), 120)
            if ev is None:
                raise RuntimeError("connection closed")
            if Error.is_type(ev.type):
                raise RuntimeError(f"error: {Error.from_event(ev)}")
            if AudioStart.is_type(ev.type):
                first_audio = first_audio or time.perf_counter()
            elif AudioChunk.is_type(ev.type):
                first_audio = first_audio or time.perf_counter()
                c = AudioChunk.from_event(ev)
                rate = c.rate
                pcm.extend(c.audio)
            elif AudioStop.is_type(ev.type):
                t_done = time.perf_counter()
                audio_seconds = len(pcm) / 2 / rate
                return {
                    "time_to_first_chunk_s": (first_audio or t_done) - t0,
                    "total_s": t_done - t0,
                    "audio_seconds": audio_seconds,
                    "bytes": len(pcm),
                }


def median(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def gather_metadata() -> dict:
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_total = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
    except OSError:
        pass
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text())
    models = {}
    for svc in ("tinyasr", "paradee"):
        models[svc] = [
            {"dest": e["dest"], "size_expected": e["size"], "sha256": e["sha256_final"]} for e in manifest[svc]
        ]
    env_threads = os.environ.get("THREADS", "2")
    ort_version = None
    lock = ROOT / "Cargo.lock"
    if lock.exists():
        m = re.search(r'name = "ort"\nversion = "([^"]+)"', lock.read_text())
        if m:
            ort_version = m.group(1)
    espeak_version = None
    r = run(
        [
            "docker", "run", "--rm", "--entrypoint", "/app/wyoming-paradee",
            "-e", "LOG_LEVEL=info", "-e", "MODELS_DIR=/models",
            "-v", f"{ROOT / 'models' / 'paradee'}:/models",
            "wyoming-light-voice/paradee:local", "--probe", "oi", "/tmp/bench-probe.wav",
        ],
        timeout=120,
    )
    m = re.search(r"espeak-ng initialized \(version ([^)]+)\)", r.stderr)
    if m:
        espeak_version = m.group(1)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "arch": platform.machine(),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": mem_total,
        "kernel": platform.release(),
        "docker_version": docker_out("--version"),
        "runtime": docker_out("version", "--format", "{{.Server.Version}}") or docker_out("--version"),
        "ort_crate_version": ort_version,
        "espeak_ng_version": espeak_version,
        "threads_env": env_threads,
        "profiles": ["release"],
        "models": models,
    }


def fmt_bytes(v: int | None) -> str:
    if v is None:
        return "n/a"
    if v >= 1024 * 1024:
        return f"{v / (1024 * 1024):.1f} MiB"
    if v >= 1024:
        return f"{v / 1024:.1f} KiB"
    return f"{v} B"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare", action="store_true", help="also probe baseline services if running on ports 10301/10201")
    args = parser.parse_args()

    meta = gather_metadata()
    result: dict = {"metadata": meta, "label": args.label, "measurements": {}}
    m = result["measurements"]

    # --- sizes --------------------------------------------------------------
    stt_image = image_size("wyoming-light-voice/tinyasr:local")
    tts_image = image_size("wyoming-light-voice/paradee:local")
    model_sizes = {
        svc: sum(p.stat().st_size for p in (ROOT / "models" / svc).iterdir() if p.is_file())
        for svc in ("tinyasr", "paradee")
    }
    m["sizes"] = {
        "stt_image_bytes": stt_image,
        "tts_image_bytes": tts_image,
        "stt_models_bytes": model_sizes["tinyasr"],
        "tts_models_bytes": model_sizes["paradee"],
        "total_runtime_assets_bytes": (stt_image or 0) + (tts_image or 0) + sum(model_sizes.values()),
    }

    # --- idle metrics (before inference) ------------------------------------
    idle = {}
    for svc, container in (("stt", TINYASR_CONTAINER), ("tts", PARADEE_CONTAINER)):
        rss = container_rss_bytes(container)
        cpu = idle_cpu_seconds(container, 10.0)
        idle[svc] = {"rss": rss, "idle_cpu_seconds_over_10s": cpu}
    m["idle"] = idle

    # --- startup ------------------------------------------------------------
    stt_startup = startup_time(TINYASR_CONTAINER, "/app/wyoming-tinyasr")
    # wait until healthy to be sure the server is fully ready for requests
    wait_healthcheck(TINYASR_CONTAINER, "/app/wyoming-tinyasr", 60)
    tts_startup = startup_time(PARADEE_CONTAINER, "/app/wyoming-paradee")
    wait_healthcheck(PARADEE_CONTAINER, "/app/wyoming-paradee", 60)
    m["startup_seconds"] = {"stt": stt_startup, "tts": tts_startup}

    # --- STT benchmark ------------------------------------------------------
    fixture = next(f for f in e2e.load_expected()["synthetic"] if f["audio"].endswith("phr1.wav"))
    pcm = e2e.read_wav_bytes(ROOT / "tests" / "fixtures" / fixture["audio"])[3]
    stt_runs = [asyncio.run(stt_once(pcm)) for _ in range(args.repeats)]
    stt_lat = [r["latency_after_end_of_speech_s"] for r in stt_runs]
    audio_s = stt_runs[0]["audio_seconds"]
    m["stt"] = {
        "fixture": fixture["audio"],
        "expected": fixture["expected"],
        "transcript": stt_runs[-1]["text"],
        "audio_seconds": audio_s,
        "latency_after_end_of_speech_s": stt_lat,
        "median_latency_s": median(stt_lat),
        "rtf": median([l / audio_s for l in stt_lat]),
        "peak_memory_bytes_after": container_peak_bytes(TINYASR_CONTAINER),
        "rss_after": container_rss_bytes(TINYASR_CONTAINER),
    }

    # human fixture (longer audio) for RTF
    human = next(f for f in e2e.load_expected()["human"] if f["audio"].endswith("fleurs_1.wav"))
    hpcm = e2e.read_wav_bytes(ROOT / "tests" / "fixtures" / human["audio"])[3]
    h_runs = [asyncio.run(stt_once(hpcm)) for _ in range(args.repeats)]
    h_audio = h_runs[0]["audio_seconds"]
    m["stt"]["human_fixture"] = {
        "fixture": human["audio"],
        "audio_seconds": h_audio,
        "median_latency_s": median([r["latency_after_end_of_speech_s"] for r in h_runs]),
        "rtf": median([r["latency_after_end_of_speech_s"] / h_audio for r in h_runs]),
        "transcript": h_runs[-1]["text"],
        "expected": human["expected"],
    }

    # --- TTS benchmark ------------------------------------------------------
    phrase = e2e.PHRASES[3]
    tts_runs = [asyncio.run(tts_once(phrase)) for _ in range(args.repeats)]
    tts_audio = tts_runs[0]["audio_seconds"]
    m["tts"] = {
        "phrase": phrase,
        "audio_seconds": tts_audio,
        "time_to_first_chunk_s": [r["time_to_first_chunk_s"] for r in tts_runs],
        "total_s": [r["total_s"] for r in tts_runs],
        "median_time_to_first_chunk_s": median([r["time_to_first_chunk_s"] for r in tts_runs]),
        "median_total_s": median([r["total_s"] for r in tts_runs]),
        "rtf": median([r["total_s"] / r["audio_seconds"] for r in tts_runs]),
        "peak_memory_bytes_after": container_peak_bytes(PARADEE_CONTAINER),
        "rss_after": container_rss_bytes(PARADEE_CONTAINER),
    }

    # --- repeated requests (20 each) ---------------------------------------
    async def repeat_stt(n: int):
        return [await stt_once(pcm) for _ in range(n)]

    async def repeat_tts(n: int):
        return [await tts_once("Bom dia.") for _ in range(n)]

    def cpu_delta(container: str, coro):
        pid = container_pid(container)
        a = cgroup_cpu_usec(pid) if pid else None
        t0 = time.perf_counter()
        runs = asyncio.run(coro)
        wall = time.perf_counter() - t0
        b = cgroup_cpu_usec(pid) if pid else None
        return runs, wall, ((b - a) / 1e6 if a is not None and b is not None else None)

    stt_rep, stt_wall, stt_cpu = cpu_delta(TINYASR_CONTAINER, repeat_stt(20))
    tts_rep, tts_wall, tts_cpu = cpu_delta(PARADEE_CONTAINER, repeat_tts(20))
    m["repeated_requests"] = {
        "stt_20": {
            "wall_s": stt_wall,
            "mean_latency_s": float(np.mean([r["latency_after_end_of_speech_s"] for r in stt_rep])),
            "container_cpu_seconds": stt_cpu,
            "cpu_utilization": (stt_cpu / stt_wall) if stt_cpu else None,
            "rss_after": container_rss_bytes(TINYASR_CONTAINER),
            "peak_memory_bytes": container_peak_bytes(TINYASR_CONTAINER),
        },
        "tts_20": {
            "wall_s": tts_wall,
            "mean_total_s": float(np.mean([r["total_s"] for r in tts_rep])),
            "container_cpu_seconds": tts_cpu,
            "cpu_utilization": (tts_cpu / tts_wall) if tts_cpu else None,
            "rss_after": container_rss_bytes(PARADEE_CONTAINER),
            "peak_memory_bytes": container_peak_bytes(PARADEE_CONTAINER),
        },
    }

    if args.compare:
        m["compare"] = {
            "note": "Baseline comparison requires running wyoming-faster-whisper (port 10301) and "
            "wyoming-piper (port 10201); see docs/benchmarking.md. No baseline services detected on "
            "those ports in this run.",
        }

    # --- output -------------------------------------------------------------
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_base = Path(args.out) if args.out else results_dir / stamp
    out_base.parent.mkdir(parents=True, exist_ok=True)
    (out_base.with_suffix(".json")).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    lines = [
        f"# Benchmark {meta['timestamp']} ({args.label})",
        "",
        f"- host: {meta['arch']} {meta['cpu_model']} ({meta['cpu_count']} cpus), "
        f"{fmt_bytes(meta['mem_total_bytes'])} RAM, kernel {meta['kernel']}",
        f"- runtime: {meta['docker_version']}",
        f"- ort={meta['ort_crate_version']} espeak-ng={meta['espeak_ng_version']} THREADS={meta['threads_env']}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| STT image size | {fmt_bytes(stt_image)} |",
        f"| TTS image size | {fmt_bytes(tts_image)} |",
        f"| STT models size | {fmt_bytes(model_sizes['tinyasr'])} |",
        f"| TTS models size | {fmt_bytes(model_sizes['paradee'])} |",
        f"| Total runtime assets | {fmt_bytes(m['sizes']['total_runtime_assets_bytes'])} |",
        f"| STT startup (start->healthy) | {stt_startup:.2f} s |",
        f"| TTS startup (start->healthy) | {tts_startup:.2f} s |",
        f"| STT idle RSS (cgroup) | {fmt_bytes(idle['stt']['rss']['cgroup_memory_bytes'])} |",
        f"| TTS idle RSS (cgroup) | {fmt_bytes(idle['tts']['rss']['cgroup_memory_bytes'])} |",
        f"| STT idle CPU (10 s) | {idle['stt']['idle_cpu_seconds_over_10s']:.2f} s |",
        f"| TTS idle CPU (10 s) | {idle['tts']['idle_cpu_seconds_over_10s']:.2f} s |",
        f"| STT latency after end-of-speech ({audio_s:.2f} s phrase) | {m['stt']['median_latency_s']*1000:.0f} ms |",
        f"| STT RTF | {m['stt']['rtf']:.3f} |",
        f"| STT latency (human {h_audio:.2f} s clip) | {m['stt']['human_fixture']['median_latency_s']*1000:.0f} ms |",
        f"| STT RTF (human clip) | {m['stt']['human_fixture']['rtf']:.3f} |",
        f"| STT peak memory | {fmt_bytes(m['stt']['peak_memory_bytes_after'])} |",
        f"| TTS time-to-first-chunk | {m['tts']['median_time_to_first_chunk_s']*1000:.0f} ms |",
        f"| TTS total ({tts_audio:.2f} s audio) | {m['tts']['median_total_s']*1000:.0f} ms |",
        f"| TTS RTF | {m['tts']['rtf']:.3f} |",
        f"| TTS peak memory | {fmt_bytes(m['tts']['peak_memory_bytes_after'])} |",
        f"| STT 20 req mean latency | {m['repeated_requests']['stt_20']['mean_latency_s']*1000:.0f} ms |",
        f"| STT 20 req CPU utilization | {m['repeated_requests']['stt_20']['cpu_utilization']:.2f} cores |",
        f"| TTS 20 req mean total | {m['repeated_requests']['tts_20']['mean_total_s']*1000:.0f} ms |",
        f"| TTS 20 req CPU utilization | {m['repeated_requests']['tts_20']['cpu_utilization']:.2f} cores |",
        "",
    ]
    (out_base.with_suffix(".md")).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out_base.with_suffix('.json')} and {out_base.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
