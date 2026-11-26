"""Aggregate run documents into ``summary.json`` + ``summary.md``.

Runs are grouped by the dataset hash they were measured on: numbers from two
different test-set builds are never mixed into one ranking. Within a group
the table is sorted by normalized (or raw) mean WER.

Rows may be minimal (``sample_id``, ``wer``, ``rtf``) — that is what the
earliest published runs contain, because hypotheses were not stored. Missing
fields degrade to ``None`` instead of being invented.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .metrics import (
    cost_per_1000_min,
    cost_per_audio_hour,
    fmt_pct,
    summarize_rows,
)

log = logging.getLogger("benchmark.aggregate")

_RICH_ROW_DEFAULTS: dict[str, Any] = {
    "hyp": None,
    "reference": None,
    "wer_norm": None,
    "cer": None,
    "cer_norm": None,
    "error": False,
    "coverage_pct": None,
    "duration_s": None,
    "latency_s": None,
}

METRIC_COLUMNS = (
    "wer_mean",
    "wer_median",
    "wer_p90",
    "wer_norm_mean",
    "wer_norm_median",
    "wer_norm_p90",
    "wer_corpus",
    "wer_corpus_norm",
    "n_failures",
    "error_rate",
    "rtf_mean",
    "realtime_factor",
    "usd_per_1000min",
)


def load_run(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in document.get("rows") or []:
        merged = dict(_RICH_ROW_DEFAULTS)
        merged.update(row)
        rows.append(merged)
    document["rows"] = rows
    document.setdefault("_source", path.name)

    summary = summarize_rows(rows)
    dataset_audio = (document.get("dataset") or {}).get("audio_s")
    if dataset_audio:
        summary["audio_s"] = dataset_audio
        summary["audio_s_scored"] = dataset_audio
    price = (document.get("hardware") or {}).get("price_usd_h")
    summary["usd_per_audio_h"] = cost_per_audio_hour(price, summary.get("rtf_mean"))
    summary["usd_per_1000min"] = cost_per_1000_min(price, summary.get("rtf_mean"))
    document["summary"] = summary
    return document


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    documents = []
    for path in sorted(runs_dir.rglob("*.json")):
        if path.name in {"summary.json", "summary.md"}:
            continue
        try:
            documents.append(load_run(path))
        except (json.JSONDecodeError, OSError) as exc:  # pragma: no cover
            log.warning("skipping %s: %s", path, exc)
    return documents


def dataset_key(document: dict[str, Any]) -> str:
    """Identity of the test set a run was measured on.

    Prefers the archive hash of the published release (that is what a reader
    can verify) and falls back to the hash of the manifest used locally.
    """
    dataset = document.get("dataset") or {}
    return (
        dataset.get("key")
        or dataset.get("archive_sha256")
        or dataset.get("manifest_sha256")
        or "unknown"
    )


def group_by_dataset(documents: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for document in documents:
        groups.setdefault(dataset_key(document), []).append(document)
    return groups


def build_summary(documents: list[dict[str, Any]]) -> dict[str, Any]:
    groups = group_by_dataset(documents)
    batches = []
    for dataset_hash, docs in groups.items():
        rows = []
        for doc in docs:
            backend = doc.get("backend") or {}
            hardware = doc.get("hardware") or {}
            summary = doc["summary"]
            rows.append(
                {
                    "label": backend.get("label") or doc["_source"],
                    "model_id": backend.get("model_id", ""),
                    "runtime": backend.get("runtime", ""),
                    "settings": backend.get("settings", ""),
                    "gpu": hardware.get("gpu", ""),
                    "region": hardware.get("region", ""),
                    "price_usd_h": hardware.get("price_usd_h"),
                    "generated_at": doc.get("generated_at"),
                    "hypotheses_stored": any(r.get("hyp") for r in doc["rows"]),
                    "notes": doc.get("notes"),
                    **{k: summary.get(k) for k in METRIC_COLUMNS},
                    "n_samples": summary.get("n_samples"),
                    "n_errors": summary.get("n_errors"),
                    "audio_s": summary.get("audio_s"),
                }
            )
        rows.sort(
            key=lambda r: (
                r["wer_norm_mean"] if r["wer_norm_mean"] is not None else r["wer_mean"],
                r["label"],
            )
        )
        first = docs[0]
        batches.append(
            {
                "dataset": first.get("dataset"),
                "dataset_key": dataset_key(first),
                "n_backends": len(rows),
                "rows": rows,
            }
        )
    # biggest batch first, so the main measurement leads
    batches.sort(key=lambda b: (-b["n_backends"], b.get("dataset_key") or ""))
    return {"schema_version": 1, "batches": batches}


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    return fmt_pct(value)


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Measured results\n")
    lines.append(
        "Generated by `polyschnack-bench aggregate` from the run files in "
        "`results/runs/`. **Compare only within a batch** — a batch is one "
        "dataset build measured on one rented GPU class in one session.\n"
    )
    for index, batch in enumerate(summary["batches"], 1):
        dataset = batch["dataset"] or {}
        lines.append(f"## Batch {index}\n")
        lines.append(f"- test set: `{batch.get('dataset_key') or '?'}`")
        if dataset.get("archive_sha256") and dataset.get("manifest_sha256"):
            lines.append(f"- local manifest sha256: `{dataset['manifest_sha256']}`")
        lines.append(
            f"- samples: {dataset.get('n_samples', '?')} · audio: "
            f"{_fmt(dataset.get('audio_s'), 1)} s · test set: "
            f"{dataset.get('testset_version') or dataset.get('version') or '?'}"
        )
        lines.append(f"- backends: {batch['n_backends']}\n")
        lines.append(
            "| backend | model | runtime | GPU | WER mean | median | p90 | "
            "raw WER | failures | RTF | ×real-time | USD / 1000 min |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in batch["rows"]:
            norm = row.get("wer_norm_mean")
            main_mean = norm if norm is not None else row["wer_mean"]
            main_median = (
                row.get("wer_norm_median") if norm is not None else row["wer_median"]
            )
            main_p90 = row.get("wer_norm_p90") if norm is not None else row["wer_p90"]
            lines.append(
                "| {label} | {model} | {runtime} | {gpu} | {mean} | {median} | {p90} | "
                "{raw} | {fail} | {rtf} | {rtf_x} | {cost} |".format(
                    label=row["label"],
                    model=row.get("model_id") or "—",
                    runtime=row.get("runtime") or "—",
                    gpu=row.get("gpu") or "—",
                    mean=_pct(main_mean),
                    median=_pct(main_median),
                    p90=_pct(main_p90),
                    raw=_pct(row["wer_mean"]) if norm is not None else "—",
                    fail=f"{_fmt(row.get('n_failures'))} / {_fmt(row.get('n_samples'))}",
                    rtf=_fmt(row.get("rtf_mean"), 3),
                    rtf_x=_fmt(row.get("realtime_factor"), 1),
                    cost=_fmt(row.get("usd_per_1000min"), 3),
                )
            )
        lines.append("")
        settings = [r for r in batch["rows"] if r.get("settings")]
        if settings:
            lines.append("Per-backend settings as measured:\n")
            for row in settings:
                lines.append(f"- **{row['label']}** — {row['settings']}")
            lines.append("")
        notes = [(r["label"], r["notes"]) for r in batch["rows"] if r.get("notes")]
        if notes:
            lines.append("Caveats recorded with these runs:\n")
            for label, note in notes:
                text = " ".join(note) if isinstance(note, list) else str(note)
                lines.append(f"- **{label}** — {text}")
            lines.append("")
    return "\n".join(lines) + "\n"


def aggregate(runs_dir: Path, output_dir: Path) -> dict[str, Any]:
    documents = load_runs(runs_dir)
    if not documents:
        raise SystemExit(f"no run files under {runs_dir}")
    summary = build_summary(documents)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (output_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    log.info("aggregated %d runs into %s", len(documents), output_dir)
    return summary
