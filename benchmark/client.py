"""Minimal client for OpenAI-compatible speech-to-text endpoints.

Works with anything that implements ``POST {base_url}/audio/transcriptions``
with multipart ``file`` + ``model`` and returns ``{"text": ...}``: OpenAI,
vLLM, faster-whisper servers, whisper.cpp servers, CrispASR, sherpa-onnx,
LiteLLM proxies, self-built wrappers.

Endpoints that need no key are supported (``api_key_env`` omitted).
"""
from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".webm": "audio/webm",
}


class TranscribeError(RuntimeError):
    """Raised when an endpoint fails after all retries."""


@dataclass
class Endpoint:
    """One system under test.

    ``label`` is what appears in results — use the model name, not an
    internal service id, so the tables stay comparable across operators.
    """

    label: str
    url: str
    model: str = "whisper-1"
    api_key_env: str | None = None
    #: free-form, published next to the numbers (runtime, prompt, beam size …)
    settings: str = ""
    #: extra human-readable facts: model weights, quantisation, punctuation model
    model_id: str = ""
    runtime: str = ""
    extra_headers: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 600.0
    retries: int = 2
    retry_backoff_s: float = 2.0

    @property
    def host(self) -> str:
        """Only the host part is published (never keys, never full URLs)."""
        return urlparse(self.url).hostname or ""

    def headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers


@dataclass
class Transcription:
    text: str
    latency_s: float
    attempts: int
    error: str | None = None


def probe(endpoint: Endpoint, timeout_s: float = 5.0) -> bool:
    """Cheap reachability check so a dead service is not scored as WER 1.0.

    A missing ``/health`` (404/405/401) counts as *reachable*: the service is
    up, it just does not expose a health route.
    """
    base = endpoint.url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(base + "/health", headers=endpoint.headers())
    except httpx.HTTPError:
        return False
    return resp.status_code < 500 or resp.status_code in (401, 404, 405)


def transcribe(endpoint: Endpoint, audio_path: Path, language: str | None = "de") -> Transcription:
    """Send one file, return the hypothesis and the wall-clock latency.

    Latency is measured around the HTTP call only (client-side), so RTF
    includes queueing and network but not file decoding.
    """
    url = endpoint.url.rstrip("/") + "/audio/transcriptions"
    data: dict[str, Any] = {"model": endpoint.model, "response_format": "json"}
    if language:
        data["language"] = language

    last_error: str | None = None
    started = time.monotonic()
    for attempt in range(1, endpoint.retries + 2):
        try:
            with open(audio_path, "rb") as handle:
                files = {
                    "file": (
                        audio_path.name,
                        handle,
                        _MIME.get(audio_path.suffix.lower(), "audio/wav"),
                    )
                }
                with httpx.Client(
                    timeout=httpx.Timeout(endpoint.timeout_s, connect=30.0)
                ) as client:
                    resp = client.post(
                        url, files=files, data=data, headers=endpoint.headers()
                    )
            resp.raise_for_status()
            body = resp.json()
            text = body.get("text")
            if text is None:
                text = (body.get("choices") or [{}])[0].get("text", "")
            return Transcription(
                text=(text or "").strip(),
                latency_s=time.monotonic() - started,
                attempts=attempt,
            )
        except (httpx.HTTPError, socket.error, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt <= endpoint.retries:
                time.sleep(endpoint.retry_backoff_s * attempt)
    return Transcription(
        text="",
        latency_s=time.monotonic() - started,
        attempts=endpoint.retries + 1,
        error=last_error,
    )
