"""Run one or more endpoints against the pinned test set.

Output: one JSON document per endpoint inside ``--output-dir`` — everything
needed to recompute every published number and to check provenance
(dataset hash, tool version, timestamps, GPU, hourly price, per-sample
hypotheses and latencies).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .client import Endpoint, probe, transcribe
from .metrics import (
    NORMALIZATION_VERSION,
    coverage_pct,
    normalize_text,
    sample_cer,
    sample_wer,
    summarize_rows,
)

SCHEMA_VERSION = 1

log = logging.getLogger("benchmark.run")


@dataclass
class Dataset:
    """A pinned test set: ``manifest.json`` + ``audio/<id>.wav``."""

    root: Path
    manifest: dict[str, Any]
    manifest_sha256: str

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"


def wav_duration_s(path: Path) -> float:
    """Duration in seconds, from the frame count when the file is a real WAV.

    ``wave`` is stdlib and only reads headers, so this is exact (frames/rate)
    and cheap. The raw-header fallback exists for truncated files that
    :mod:`wave` rejects.
    """
    try:
        import wave

        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
            if frames and rate:
                return frames / rate
    except Exception:
        pass
    try:
        with open(path, "rb") as handle:
            head = handle.read(64)
        if head[0:4] != b"RIFF":
            return 0.0
        import struct

        rate = struct.unpack("<I", head[24:28])[0]
        block_align = struct.unpack("<H", head[32:34])[0]
        riff_size = struct.unpack("<I", head[4:8])[0]
        if not rate or not block_align:
            return 0.0
        return (riff_size - 8) / (rate * block_align)
    except Exception:
        return 0.0


def load_dataset(dataset_dir: Path) -> Dataset:
    """Load a dataset directory (``manifest.json`` + ``audio/``).

    Accepts both shapes used in the wild: ``{"samples": [...]}`` and a bare
    JSON list of samples.
    """
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"{manifest_path} not found — run scripts/fetch_dataset.sh first"
        )
    raw = manifest_path.read_bytes()
    parsed = json.loads(raw)
    manifest = {"version": 1, "samples": parsed} if isinstance(parsed, list) else parsed
    return Dataset(
        root=dataset_dir,
        manifest=manifest,
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )


def _read_archive_sha256(dataset_dir: Path) -> str:
    """The archive hash `fetch` recorded, so runs carry it without a flag."""
    path = Path(dataset_dir) / "archive.sha256"
    try:
        value = path.read_text(encoding="utf-8").strip().split()[0]
    except (OSError, IndexError):
        return ""
    return value if len(value) == 64 else ""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def selected_samples(
    dataset: Dataset,
    limit: int | None = None,
    categories: set[str] | None = None,
    include_inactive: bool = False,
) -> list[dict[str, Any]]:
    samples = []
    for sample in dataset.manifest.get("samples") or []:
        if not include_inactive and sample.get("status", "active") != "active":
            continue
        if categories and sample.get("category") not in categories:
            continue
        samples.append(sample)
    return samples[:limit] if limit else samples


def run_endpoint(
    endpoint: Endpoint,
    dataset: Dataset,
    samples: Iterable[dict[str, Any]],
    *,
    gpu: str = "",
    price_usd_h: float | None = None,
    skip_health: bool = False,
    language: str | None = "de",
    region: str = "",
    archive_sha256: str = "",
) -> dict[str, Any]:
    """Measure one endpoint; returns the run document."""
    samples = list(samples)
    if not skip_health and not probe(endpoint):
        raise SystemExit(
            f"endpoint {endpoint.label!r} ({endpoint.host}) not reachable — "
            "refusing to score a dead service as WER 1.0 (use --skip-health to override)"
        )

    started_at = _now()
    rows: list[dict[str, Any]] = []
    t_start = time.monotonic()
    for index, sample in enumerate(samples, 1):
        sid = sample["id"]
        audio = dataset.audio_dir / f"{sid}.wav"
        if not audio.exists():
            log.warning("skip %s: %s missing", sid, audio)
            continue
        result = transcribe(endpoint, audio, language=language)
        reference = sample.get("text", "") or ""
        hypothesis = result.text
        duration = wav_duration_s(audio)
        ref_norm = normalize_text(reference)
        hyp_norm = normalize_text(hypothesis)
        rows.append(
            {
                "sample_id": sid,
                "category": sample.get("category"),
                "kanal": sample.get("kanal"),
                "inhalt": sample.get("inhalt"),
                "reference": reference,
                "hyp": hypothesis,
                "wer": sample_wer(reference, hypothesis),
                "wer_norm": sample_wer(ref_norm, hyp_norm) if ref_norm else None,
                "cer": sample_cer(reference, hypothesis),
                "cer_norm": sample_cer(ref_norm, hyp_norm) if ref_norm else None,
                "error": not hypothesis.strip(),
                "coverage_pct": coverage_pct(reference, hypothesis),
                "duration_s": duration,
                "latency_s": result.latency_s,
                "rtf": (result.latency_s / duration) if duration else None,
                "attempts": result.attempts,
                "transport_error": result.error,
            }
        )
        log.info(
            "[%d/%d] %-16s WER %s (norm %s)  %.2fs audio  RTF %.3f",
            index,
            len(samples),
            sid,
            "—" if rows[-1]["wer"] is None else f"{rows[-1]['wer']:.3f}",
            "—" if rows[-1]["wer_norm"] is None else f"{rows[-1]['wer_norm']:.3f}",
            duration,
            rows[-1]["rtf"] or 0.0,
        )

    wall = time.monotonic() - t_start
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{endpoint.label}-{int(time.time())}",
        "generated_at": _now(),
        "started_at": started_at,
        "tool": {
            "name": "polyschnack-benchmark",
            "version": __version__,
            "normalization": NORMALIZATION_VERSION,
            "python": platform.python_version(),
        },
        "dataset": {
            "manifest_sha256": dataset.manifest_sha256,
            "n_samples": len(rows),
            "audio_s": round(sum(r["duration_s"] for r in rows), 1),
            "version": dataset.manifest.get("version"),
            "testset_version": dataset.manifest.get("testset_version"),
            "release_url": dataset.manifest.get("release_url", ""),
            #: sha256 of the published release archive this audio came from,
            #: if known — the identity a reader can independently verify.
            #: `polyschnack-bench fetch` writes dataset/archive.sha256, so a run
            #: picks it up without the caller repeating the hash.
            "archive_sha256": archive_sha256
            or _read_archive_sha256(dataset.root),
        },
        "backend": {
            "label": endpoint.label,
            "model_id": endpoint.model_id,
            "runtime": endpoint.runtime,
            "settings": endpoint.settings,
            "endpoint_host": endpoint.host,
            "model_param": endpoint.model,
        },
        "hardware": {
            "gpu": gpu,
            "price_usd_h": price_usd_h,
            "region": region or os.environ.get("BENCH_REGION", ""),
        },
        "summary": summarize_rows(rows),
        "wall_s": round(wall, 1),
        "rows": rows,
    }


def run_dataset(
    dataset_dir: Path,
    endpoints: list[Endpoint],
    output_dir: Path,
    *,
    limit: int | None = None,
    categories: set[str] | None = None,
    include_inactive: bool = False,
    **kwargs: Any,
) -> list[Path]:
    dataset = load_dataset(dataset_dir)
    samples = selected_samples(dataset, limit, categories, include_inactive)
    if not samples:
        raise SystemExit("no samples selected — check --limit / --category")

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for endpoint in endpoints:
        log.info(
            "measuring %s (%s) on %d samples of dataset %s",
            endpoint.label,
            endpoint.host,
            len(samples),
            dataset.manifest_sha256[:12],
        )
        document = run_endpoint(endpoint, dataset, samples, **kwargs)
        out = output_dir / f"{endpoint.label}.json"
        out.write_text(
            json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        mean = document["summary"].get("wer_mean")
        log.info(
            "wrote %s — mean WER %s over %d samples",
            out,
            "—" if mean is None else f"{mean * 100:.2f} %",
            document["summary"].get("n_samples", 0),
        )
        written.append(out)
    return written
