"""Install the pinned test set without a repository checkout.

``polyschnack-bench fetch`` builds a dataset directory from two public sources:

* ``manifest.json`` and ``SHA256SUMS`` come from the ``dataset/`` folder of the
  repository (default: branch ``main``; override with ``--base``, which is the
  URL prefix that ``/manifest.json`` is appended to),
* the audio archive comes from the release tag, verified by its own SHA256.

Nothing is written outside ``--dataset``. Verification is two-level on purpose:
the archive hash proves *which* build was downloaded, the per-file hashes prove
that every single WAV arrived intact.
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TAG = "benchmark-set-v2"
DEFAULT_ARCHIVE_SHA256 = (
    "0a4353ef019409e47299c8a6c2a93a85400c5530d5fb410cc0a7a8ebea06d131"
)
DEFAULT_BASE = (
    "https://raw.githubusercontent.com/tilllt/polyschnack-benchmark/main/dataset"
)


class FetchError(RuntimeError):
    """Raised when the test set cannot be installed or does not verify."""


@dataclass
class FetchResult:
    dataset: Path
    n_audio: int
    audio_s: float
    archive_sha256: str
    manifest_sha256: str


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, timeout_s: float = 120.0) -> Path:
    """Plain ``urllib`` download (no extra dependency, no auth, no cookies)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response, open(
            target, "wb"
        ) as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        raise FetchError(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network dependent
        raise FetchError(f"{url}: {exc.reason}") from exc
    return target


def extract_audio(archive: Path, audio_dir: Path) -> int:
    """Extract ``audio/*.wav`` and return how many files were written."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.startswith("audio/") and name.endswith(".wav"):
                with zf.open(name) as src, open(audio_dir / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                written += 1
    if not written:
        raise FetchError(f"{archive}: no audio/*.wav entries")
    return written


def verify_sums(dataset_dir: Path) -> tuple[int, float]:
    """Check every file in ``SHA256SUMS`` and return (count, seconds of audio)."""
    from .runner import wav_duration_s

    sums = dataset_dir / "SHA256SUMS"
    if not sums.exists():
        raise FetchError(f"{sums} missing")
    count = 0
    total = 0.0
    bad: list[str] = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, _, rel = line.partition("  ")
        rel = rel.strip().lstrip("./")
        path = dataset_dir / rel
        if not path.exists():
            bad.append(f"missing: {rel}")
            continue
        if sha256_file(path) != expected:
            bad.append(f"sha256 mismatch: {rel}")
            continue
        count += 1
        if rel.endswith(".wav"):
            total += wav_duration_s(path)
    if bad:
        head = "\n  ".join(bad[:10])
        raise FetchError(f"{len(bad)} file(s) failed verification:\n  {head}")
    return count, total


def fetch_dataset(
    dataset_dir: Path,
    tag: str = DEFAULT_TAG,
    base: str = DEFAULT_BASE,
    archive_url: str = "",
    archive_sha256: str = DEFAULT_ARCHIVE_SHA256,
) -> FetchResult:
    """Install manifest, checksums and audio into ``dataset_dir``."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    url = archive_url or (
        "https://raw.githubusercontent.com/tilllt/polyschnack-benchmark-data"
        f"/{tag}/{tag}.zip"
    )

    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        download(f"{base.rstrip('/')}/manifest.json", manifest_path)
    sums_path = dataset_dir / "SHA256SUMS"
    if not sums_path.exists():
        download(f"{base.rstrip('/')}/SHA256SUMS", sums_path)

    archive = dataset_dir / f"{tag}.zip"
    if not archive.exists():
        download(url, archive)

    actual = sha256_file(archive)
    if actual != archive_sha256:
        raise FetchError(
            "archive sha256 mismatch\n"
            f"  expected {archive_sha256}\n"
            f"  actual   {actual}"
        )

    n_audio = extract_audio(archive, dataset_dir / "audio")
    count, audio_s = verify_sums(dataset_dir)
    if count < n_audio:
        raise FetchError(
            f"SHA256SUMS covers {count} files but {n_audio} were extracted"
        )

    # recorded so a later `run` can publish the archive identity automatically
    (dataset_dir / "archive.sha256").write_text(actual + "\n", encoding="utf-8")
    archive.unlink()  # 47 MB of audio only: the zip is reproducible from the hash

    return FetchResult(
        dataset=dataset_dir,
        n_audio=n_audio,
        audio_s=audio_s,
        archive_sha256=actual,
        manifest_sha256=sha256_file(manifest_path),
    )
