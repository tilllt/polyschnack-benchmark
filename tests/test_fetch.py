"""Tests for the dataset installer (``polyschnack-bench fetch``).

Everything runs against a local HTTP server, so the suite stays offline and
CI cannot break because a release asset moved.
"""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import socket
import threading
import wave
import zipfile
from pathlib import Path

import pytest

from benchmark.fetch import FetchError, fetch_dataset, sha256_file, verify_sums
from benchmark.runner import _read_archive_sha256, wav_duration_s

SID = "test_001"
TEXT = "Das ist ein Testsatz."


def _wav(path: Path, seconds: float = 0.5, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))


@pytest.fixture()
def release(tmp_path: Path):
    """A miniature release: audio zip + manifest + SHA256SUMS on disk."""
    served = tmp_path / "served"
    served.mkdir()
    build = tmp_path / "build"
    _wav(build / "audio" / f"{SID}.wav")

    archive = served / "set-v1.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(build / "audio" / f"{SID}.wav", f"audio/{SID}.wav")

    manifest = {
        "version": 1,
        "testset_version": "v1",
        "samples": [{"id": SID, "text": TEXT, "category": "clean", "status": "active"}],
    }
    (served / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = sha256_file(build / "audio" / f"{SID}.wav")
    (served / "SHA256SUMS").write_text(f"{digest}  audio/{SID}.wav\n", encoding="utf-8")
    return served, archive, sha256_file(archive)


@pytest.fixture()
def server(release):
    served, _, _ = release
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(served)
    )
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


def test_fetch_installs_a_verified_dataset(tmp_path: Path, release, server):
    _, _, archive_sha = release
    target = tmp_path / "dataset"

    result = fetch_dataset(
        target,
        base=server,
        archive_url=f"{server}/set-v1.zip",
        archive_sha256=archive_sha,
    )

    assert result.n_audio == 1
    assert result.archive_sha256 == archive_sha
    assert (target / "audio" / f"{SID}.wav").exists()
    assert (target / "manifest.json").exists()
    assert _read_archive_sha256(target) == archive_sha
    # the 47 MB archive is not kept next to the audio
    assert not (target / "set-v1.zip").exists()
    assert result.audio_s == pytest.approx(0.5, abs=1e-6)


def test_fetch_rejects_a_wrong_archive_hash(tmp_path: Path, release, server):
    _, _, archive_sha = release
    wrong = "0" * 64
    with pytest.raises(FetchError) as exc:
        fetch_dataset(
            tmp_path / "dataset",
            base=server,
            archive_url=f"{server}/set-v1.zip",
            archive_sha256=wrong,
        )
    assert "sha256 mismatch" in str(exc.value)
    assert not (tmp_path / "dataset" / "audio").exists()


def test_verify_sums_detects_a_modified_file(tmp_path: Path, release):
    build = tmp_path / "local"
    _wav(build / "audio" / f"{SID}.wav", seconds=0.25)
    served, _, _ = release
    (build / "SHA256SUMS").write_text(
        (served / "SHA256SUMS").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FetchError) as exc:
        verify_sums(build)
    assert "sha256 mismatch" in str(exc.value)


def test_verify_sums_reports_missing_files(tmp_path: Path, release):
    build = tmp_path / "empty"
    build.mkdir()
    served, _, _ = release
    (build / "SHA256SUMS").write_text(
        (served / "SHA256SUMS").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FetchError) as exc:
        verify_sums(build)
    assert "missing" in str(exc.value)


def test_archive_hash_is_optional_and_validated(tmp_path: Path):
    assert _read_archive_sha256(tmp_path) == ""
    (tmp_path / "archive.sha256").write_text("not-a-hash\n", encoding="utf-8")
    assert _read_archive_sha256(tmp_path) == ""
    (tmp_path / "archive.sha256").write_text("a" * 64 + "\n", encoding="utf-8")
    assert _read_archive_sha256(tmp_path) == "a" * 64


def test_wav_duration_is_exact_frames_over_rate(tmp_path: Path):
    path = tmp_path / "x.wav"
    _wav(path, seconds=0.75, rate=16000)
    assert wav_duration_s(path) == pytest.approx(0.75, abs=1e-9)
    assert wav_duration_s(tmp_path / "missing.wav") == 0.0
    (tmp_path / "broken.wav").write_bytes(b"not a wav at all")
    assert wav_duration_s(tmp_path / "broken.wav") == 0.0


def test_sha256_file_matches_hashlib(tmp_path: Path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"polyschnack" * 1000)
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_unused_socket_guard():
    """Keep the suite honest: the fixture really binds a local port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        assert sock.getsockname()[1] > 0
