#!/usr/bin/env python3
"""Deterministic fake ASR server — for testing the harness, not for measuring.

    python scripts/mock_asr_server.py --port 8765
    # then: polyschnack-bench run --dataset dataset \
    #           --endpoints endpoints.mock.json --output-dir /tmp/mock-run --limit 5

Returns a fixed string for every upload, so the resulting WER is meaningless
by construction — it only proves the pipeline (upload, retries, timing,
metrics, report) works end to end without a GPU.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_TEXT = "das ist ein test"


class Handler(BaseHTTPRequestHandler):
    text = DEFAULT_TEXT

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path.rstrip("/") in {"/health", ""}:
            self._json(200, {"status": "ok", "mock": True})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.endswith("/audio/transcriptions"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)  # drain the multipart body
        self._json(200, {"text": self.text})

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (http.server API)
        if "-v" in __import__("sys").argv:
            super().log_message(format, *args)


def serve(port: int, text: str) -> None:
    Handler.text = text
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"mock ASR on http://127.0.0.1:{port}/v1  (text={text!r})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    args = parser.parse_args()
    serve(args.port, args.text)
