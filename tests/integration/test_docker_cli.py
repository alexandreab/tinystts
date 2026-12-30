"""Container-level tests that shell out to the docker (or podman-emulated docker) CLI.

Marked `docker`; the provisioning test is also marked `network`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES = {
    "tinyasr": os.environ.get("TINYASR_IMAGE", "wyoming-light-voice/tinyasr:local"),
    "paradee": os.environ.get("PARADEE_IMAGE", "wyoming-light-voice/paradee:local"),
}
BINARIES = {"tinyasr": "/app/wyoming-tinyasr", "paradee": "/app/wyoming-paradee"}
SERVICE_FILES = {
    "tinyasr": ["en-es-it-pt.tzf", "silero_vad.onnx"],
    "paradee": ["paradee_dora_int8.onnx", "paradee_alex_int8.onnx", "config.json"],
}

pytestmark = pytest.mark.docker


def docker(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT)
    )


def wait_healthy(container: str, timeout: float = 180.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = docker("exec", container, "/bin/sh", "-c", "true", timeout=30)
        if r.returncode != 0:
            return False
        binary = BINARIES["tinyasr"] if "tinyasr" in container else BINARIES["paradee"]
        r = docker("exec", container, binary, "--healthcheck", timeout=30)
        if r.returncode == 0:
            return True
        time.sleep(1.5)
    return False


def test_missing_models_exits_with_clear_error(tmp_path):
    tmp_path.chmod(0o777)
    for svc, binary in BINARIES.items():
        r = docker(
            "run", "--rm", "--network", "none",
            "--entrypoint", binary,
            "-e", "AUTO_DOWNLOAD=false",
            "-v", f"{tmp_path}:/models",
            IMAGES[svc],
            "--serve",
        )
        assert r.returncode == 2, f"{svc}: rc={r.returncode} stderr={r.stderr}"
        assert "missing or invalid" in r.stderr, r.stderr
        assert "--fetch-models" in r.stderr


@pytest.mark.parametrize("svc", ["tinyasr", "paradee"])
def test_offline_start_and_graceful_shutdown(svc):
    name = f"wlv-offline-{svc}"
    docker("rm", "-f", name)
    models = ROOT / "models" / svc
    assert all((models / f).is_file() for f in SERVICE_FILES[svc]), f"models/{svc} not provisioned"
    r = docker(
        "run", "-d", "--name", name, "--network", "none",
        "-v", f"{models}:/models",
        IMAGES[svc],
    )
    assert r.returncode == 0, r.stderr
    try:
        assert wait_healthy(name, 60), f"{svc} did not become healthy offline"
        r = docker("stop", "-t", "10", name, timeout=60)
        assert r.returncode == 0, r.stderr
        state = docker("inspect", "-f", "{{.State.ExitCode}}", name)
        assert state.stdout.strip() == "0", f"expected graceful exit 0, got {state.stdout!r}"
    finally:
        docker("rm", "-f", name)


@pytest.mark.network
@pytest.mark.parametrize("svc", ["tinyasr", "paradee"])
def test_provisions_from_empty_models_dir(svc, tmp_path):
    name = f"wlv-provision-{svc}"
    docker("rm", "-f", name)
    models = tmp_path / "models"
    models.mkdir()
    models.chmod(0o777)
    uid = f"{os.getuid()}:{os.getgid()}"
    r = docker(
        "run", "-d", "--name", name,
        "--user", uid,
        "-v", f"{models}:/models",
        IMAGES[svc],
    )
    assert r.returncode == 0, r.stderr
    try:
        assert wait_healthy(name, 240), f"{svc} did not provision and become healthy"
        for f in SERVICE_FILES[svc]:
            assert (models / f).is_file(), f"{f} was not downloaded"
        # verify installed file checksums against the manifest
        manifest = json.loads((ROOT / "models" / "manifest.json").read_text())
        for entry in manifest[svc]:
            digest = hashlib.sha256((models / entry["dest"]).read_bytes()).hexdigest()
            assert digest == entry["sha256_final"], f"checksum mismatch for {entry['dest']}"
        # restart with AUTO_DOWNLOAD=false + no network -> must start offline using cached files
        docker("rm", "-f", name)
        r = docker(
            "run", "-d", "--name", name, "--network", "none",
            "--user", uid, "-e", "AUTO_DOWNLOAD=false",
            "-v", f"{models}:/models",
            IMAGES[svc],
        )
        assert r.returncode == 0, r.stderr
        assert wait_healthy(name, 60), f"{svc} did not start offline from cached models"
    finally:
        docker("rm", "-f", name)


def test_compose_services_running_and_healthy():
    r = docker("inspect", "-f", "{{.State.Health.Status}}", "wyoming-tinyasr")
    assert r.stdout.strip() == "healthy", f"wyoming-tinyasr status: {r.stdout!r} {r.stderr}"
    r = docker("inspect", "-f", "{{.State.Health.Status}}", "wyoming-paradee")
    assert r.stdout.strip() == "healthy", f"wyoming-paradee status: {r.stdout!r} {r.stderr}"
    # non-root runtime user
    r = docker("exec", "wyoming-tinyasr", "id", "-u")
    assert r.stdout.strip() not in ("0", "")
    r = docker("exec", "wyoming-paradee", "id", "-u")
    assert r.stdout.strip() not in ("0", "")
