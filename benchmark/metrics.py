"""Metric definitions for the benchmark.

Every published number is produced by the functions in this module — nothing
is computed by hand, so anyone can recompute a table from the raw run files
in ``results/runs/``.

Why two WER values
------------------
``jiwer.wer()`` on the raw strings counts capitalisation and punctuation as
errors. A backend that returns no punctuation at all is therefore punished
for a formatting choice, not for recognition quality::

    reference: "Bitte geben Sie mir Bescheid."
    hypothesis: "bitte geben sie mir bescheid"
    WER raw   = 0.60     (5 substitutions by punctuation/case)
    WER norm  = 0.00

Both numbers are reported. ``wer`` is the raw jiwer default (comparable with
older publications), ``wer_norm`` is lowercase + punctuation removed +
whitespace collapsed.

Corpus WER vs. mean WER
-----------------------
``wer_mean`` averages the per-sample WER, which over-weights short clips
(one wrong word in a 3-word sample is 33 %). ``wer_corpus`` is
``sum(edits) / sum(reference words)``, the number open ASR leaderboards
publish. It needs the hypotheses, so it is only available for runs that
store them.
"""
from __future__ import annotations

import statistics
import unicodedata
from typing import Any, Iterable, Sequence

from jiwer import cer as _jiwer_cer
from jiwer import process_words
from jiwer import wer as _jiwer_wer

NORMALIZATION_VERSION = "lowercase-punct-ws-v1"

#: A sample counts as a total failure at this WER (hypothesis empty or garbage).
FAILURE_WER = 0.999


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    Unicode-aware: German umlauts and ``ß`` survive (they are letters, not
    punctuation). Hyphens and dots inside numbers are removed, which is
    intentional — "1.000" and "1000" are the same number.
    """
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("P") or unicodedata.category(ch) == "Sm":
            out.append(" ")
        else:
            out.append(ch.lower())
    return " ".join("".join(out).split())


def sample_wer(reference: str, hypothesis: str) -> float | None:
    """Raw WER / CER for one sample; ``None`` when there is no reference."""
    if not reference.strip():
        return None
    return float(_jiwer_wer(reference, hypothesis or ""))


def sample_cer(reference: str, hypothesis: str) -> float | None:
    if not reference.strip():
        return None
    return float(_jiwer_cer(reference, hypothesis or ""))


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float | None:
    """``sum(edits) / sum(reference words)``; ``None`` if no reference words."""
    if not references:
        return None
    if not any(r.strip() for r in references):
        return None
    try:
        return float(process_words(list(references), list(hypotheses)).wer)
    except Exception:  # pragma: no cover - degenerate input
        return None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (no numpy dependency)."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if q <= 0:
        return vals[0]
    if q >= 100:
        return vals[-1]
    idx = max(0, min(len(vals) - 1, int(round((q / 100.0) * len(vals) + 0.5)) - 1))
    return vals[idx]


def coverage_pct(reference: str, hypothesis: str) -> float | None:
    """Word count ratio hypothesis/reference in percent (insertion detector)."""
    n_ref = len((reference or "").split())
    if not n_ref:
        return None
    return 100.0 * len((hypothesis or "").split()) / n_ref


def summarize_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample rows of one backend into the published KPIs.

    Rows are the dicts written by :mod:`benchmark.runner`. ``wer`` (raw) and
    ``wer_norm`` are independent: a run measured on pre-normalized text
    carries only ``wer_norm`` and the raw columns stay ``None`` instead of
    being filled with a value that was never computed.
    """
    rows = [
        r
        for r in rows
        if r.get("wer") is not None or r.get("wer_norm") is not None
    ]
    if not rows:
        return {
            "n_samples": 0,
            "n_errors": 0,
            "error_rate": None,
            "note": "no scorable samples",
        }

    ok = [r for r in rows if not r.get("error")]
    if not ok:
        ok = rows
    n_err = sum(1 for r in rows if r.get("error"))

    wers = [r["wer"] for r in ok if r.get("wer") is not None]
    wers_norm = [r["wer_norm"] for r in ok if r.get("wer_norm") is not None]
    cers = [r["cer"] for r in ok if r.get("cer") is not None]
    cers_norm = [r["cer_norm"] for r in ok if r.get("cer_norm") is not None]
    rtfs = [r["rtf"] for r in ok if r.get("rtf") is not None]
    covs = [r["coverage_pct"] for r in ok if r.get("coverage_pct") is not None]
    #: the series the failure count is based on: normalization-free if present
    primary = wers or wers_norm

    hyp_rows = [r for r in ok if r.get("hyp") is not None]
    wer_corpus = None
    wer_corpus_norm = None
    if hyp_rows:
        refs = [r.get("reference") or "" for r in hyp_rows]
        hyps = [r.get("hyp") or "" for r in hyp_rows]
        wer_corpus = corpus_wer(refs, hyps)
        wer_corpus_norm = corpus_wer(
            [normalize_text(t) for t in refs], [normalize_text(t) for t in hyps]
        )

    out: dict[str, Any] = {
        "n_samples": len(rows),
        "n_scored": len(ok),
        "n_errors": n_err,
        "error_rate": n_err / len(rows),
        # mean/median/p90 of the raw and the normalized per-sample WER
        "wer_mean": statistics.fmean(wers) if wers else None,
        "wer_median": statistics.median(wers) if wers else None,
        "wer_p90": percentile(wers, 90),
        "wer_norm_mean": statistics.fmean(wers_norm) if wers_norm else None,
        "wer_norm_median": statistics.median(wers_norm) if wers_norm else None,
        "wer_norm_p90": percentile(wers_norm, 90),
        # >= 0.999 means the sample was effectively not transcribed at all
        "n_failures": sum(1 for w in primary if w >= FAILURE_WER),
        "cer_mean": statistics.fmean(cers) if cers else None,
        "cer_norm_mean": statistics.fmean(cers_norm) if cers_norm else None,
        "wer_corpus": wer_corpus,
        "wer_corpus_norm": wer_corpus_norm,
        "coverage_pct": statistics.fmean(covs) if covs else None,
        "rtf_mean": statistics.fmean(rtfs) if rtfs else None,
        "rtf_median": statistics.median(rtfs) if rtfs else None,
        "audio_s": sum(r.get("duration_s") or 0 for r in rows),
        "audio_s_scored": sum(r.get("duration_s") or 0 for r in ok),
    }
    out["realtime_factor"] = (1.0 / out["rtf_mean"]) if out["rtf_mean"] else None
    return out


def cost_per_audio_hour(price_usd_h: float | None, rtf: float | None) -> float | None:
    """Self-hosting cost: renting the GPU for the time the audio takes."""
    if not price_usd_h or not rtf:
        return None
    return price_usd_h * rtf


def cost_per_1000_min(price_usd_h: float | None, rtf: float | None) -> float | None:
    c = cost_per_audio_hour(price_usd_h, rtf)
    return None if c is None else c * (1000.0 / 60.0)


def fmt_pct(value: float | None, digits: int = 2) -> str:
    """``0.1156`` -> ``"11.56 %"``; ``None`` -> ``"—"``."""
    return "—" if value is None else f"{value * 100:.{digits}f} %"


def category_breakdown(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Mean/median raw + normalized WER per category."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("wer") is None:
            continue
        buckets.setdefault(r.get("category") or "unknown", []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for cat, cat_rows in sorted(buckets.items()):
        ok = [r for r in cat_rows if not r.get("error")] or cat_rows
        wers = [r["wer"] for r in ok]
        wers_norm = [r["wer_norm"] for r in ok if r.get("wer_norm") is not None]
        out[cat] = {
            "n_samples": len(cat_rows),
            "wer_mean": statistics.fmean(wers),
            "wer_median": statistics.median(wers),
            "wer_norm_mean": statistics.fmean(wers_norm) if wers_norm else None,
            "n_failures": sum(1 for w in wers if w >= FAILURE_WER),
        }
    return out
