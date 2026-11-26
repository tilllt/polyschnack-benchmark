"""End-to-end test: fixture dataset -> mock endpoint -> run -> aggregate -> report.

No GPU, no model, no network: a looping 440 Hz WAV and a stdlib HTTP server.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from benchmark.aggregate import aggregate
from benchmark.client import Endpoint, probe
from benchmark.report import write_report
from benchmark.runner import load_dataset, run_dataset

ROOT = Path(__file__).resolve().parents[1]
MOCK_PATH = ROOT / "scripts" / "mock_asr_server.py"

SAMPLES = [
    (
        "clean_001",
        "clean",
        "das ist ein test",
    ),
    (
        "telefon_001",
        "telefon",
        "bitte geben sie mir bescheid",
    ),
]


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> None:
    """Minimal 16-bit mono WAV (silence) with a valid header."""
    frames = int(seconds * rate)
    data = b"\x00\x00" * frames
    with open(path, "wb") as handle:
        handle.write(b"RIFF")
        handle.write(struct.pack("<I", 36 + len(data)))
        handle.write(b"WAVEfmt ")
        handle.write(struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16))
        handle.write(b"data")
        handle.write(struct.pack("<I", len(data)))
        handle.write(data)


@pytest.fixture()
def dataset_dir(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    (dataset / "audio").mkdir(parents=True)
    manifest = {"version": 1, "testset_version": "fixture", "samples": []}
    for sample_id, category, text in SAMPLES:
        _write_wav(dataset / "audio" / f"{sample_id}.wav")
        manifest["samples"].append(
            {
                "id": sample_id,
                "category": category,
                "status": "active",
                "text": text,
                "held_out": False,
            }
        )
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dataset


@pytest.fixture()
def mock_endpoint():
    spec = importlib.util.spec_from_file_location("mock_asr_server", MOCK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    module.Handler.text = "das ist ein test"
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    yield Endpoint(label="mock", url=f"http://127.0.0.1:{port}/v1", model="mock")
    server.shutdown()


def test_health_probe_sees_mock(mock_endpoint):
    assert probe(mock_endpoint) is True


def test_run_writes_reproducible_document(dataset_dir, mock_endpoint, tmp_path):
    written = run_dataset(
        dataset_dir,
        [mock_endpoint],
        tmp_path / "runs",
        gpu="none",
        price_usd_h=0.24,
    )
    assert len(written) == 1
    document = json.loads(written[0].read_text())

    # provenance is complete
    assert document["schema_version"] == 1
    assert len(document["dataset"]["manifest_sha256"]) == 64
    assert document["dataset"]["n_samples"] == 2
    assert document["backend"]["label"] == "mock"
    assert document["hardware"]["price_usd_h"] == 0.24

    # every sample measured, both WER flavours present
    assert len(document["rows"]) == 2
    first = document["rows"][0]
    assert first["reference"] == "das ist ein test"
    assert first["wer"] == 0.0  # mock returns exactly the reference
    assert first["rtf"] is not None and first["rtf"] > 0

    second = document["rows"][1]
    assert second["wer"] > 0  # mock output is wrong for this reference
    assert second["wer_norm"] is not None
    assert second["reference"] == "bitte geben sie mir bescheid"

    summary = document["summary"]
    assert summary["n_samples"] == 2
    assert summary["n_errors"] == 0
    assert summary["wer_mean"] == pytest.approx(second["wer"] / 2, abs=0.3)
    assert summary["wer_corpus"] is not None


def test_aggregate_and_report_from_fixture(dataset_dir, mock_endpoint, tmp_path):
    runs = tmp_path / "runs"
    run_dataset(dataset_dir, [mock_endpoint], runs)
    summary = aggregate(runs, tmp_path / "out")
    assert len(summary["batches"]) == 1
    assert summary["batches"][0]["n_backends"] == 1
    assert "| mock |" in (tmp_path / "out" / "summary.md").read_text()

    report = write_report(runs, tmp_path / "out" / "report.html")
    html = report.read_text()
    assert "<table>" in html
    assert "mock" in html
    assert "http://" not in html  # only the host is published


def test_limit_and_category_filter(dataset_dir, mock_endpoint, tmp_path):
    dataset = load_dataset(dataset_dir)
    from benchmark.runner import selected_samples

    assert len(selected_samples(dataset, limit=1)) == 1
    assert [s["id"] for s in selected_samples(dataset, categories={"telefon"})] == ["telefon_001"]


def test_dead_endpoint_is_not_scored(tmp_path, dataset_dir):
    dead = Endpoint(label="dead", url="http://127.0.0.1:9/v1", retries=0, timeout_s=1)
    with pytest.raises(SystemExit):
        run_dataset(dataset_dir, [dead], tmp_path / "runs")
