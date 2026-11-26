"""Metric unit tests — the definitions behind every published number."""
from __future__ import annotations

import pytest

from benchmark.metrics import (
    FAILURE_WER,
    category_breakdown,
    corpus_wer,
    coverage_pct,
    cost_per_1000_min,
    normalize_text,
    percentile,
    sample_wer,
    summarize_rows,
)


def test_normalization_keeps_umlauts_and_drops_punctuation():
    assert normalize_text("Grüße aus Köln!") == "grüße aus köln"
    assert normalize_text("Straße 5, 2. Etage…") == "straße 5 2 etage"
    assert normalize_text("  Bitte   geben  Sie Bescheid. ") == "bitte geben sie bescheid"


def test_punctuation_and_case_are_free_after_normalization():
    ref = "Bitte geben Sie mir Bescheid."
    hyp = "bitte geben sie mir bescheid"
    assert sample_wer(ref, hyp) == pytest.approx(0.6)  # 3 of 5 tokens differ
    assert sample_wer(normalize_text(ref), normalize_text(hyp)) == 0.0


def test_empty_hypothesis_is_maximum_error():
    assert sample_wer("ein kurzer satz", "") == pytest.approx(1.0)


def test_wer_is_none_without_reference():
    assert sample_wer("", "irgendwas") is None
    assert corpus_wer([""], ["irgendwas"]) is None


def test_corpus_wer_weights_by_reference_words():
    # sample A: 1 substitution in 1 word ("a" -> "x")
    # sample B: 1 substitution in 20 words
    refs = ["a", " ".join(["wort"] * 19) + " ende"]
    hyps = ["x", " ".join(["wort"] * 19) + " schluss"]
    # corpus WER = sum(edits) / sum(reference words) = 2 / 21
    assert corpus_wer(refs, hyps) == pytest.approx(2 / 21)
    # the unweighted mean of the two sample WERs is much higher, because the
    # one-word sample counts as much as the twenty-word sample
    mean_of_samples = (1.0 + 1 / 20) / 2
    assert abs(mean_of_samples - 2 / 21) > 0.4


def test_percentile_nearest_rank():
    values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert percentile(values, 0) == 0.0
    assert percentile(values, 100) == 0.9
    assert percentile(values, 90) == 0.9
    assert percentile(values, 50) == 0.5
    assert percentile([], 50) is None


def test_summarize_rows_separates_transport_failures_from_bad_recognition():
    rows = [
        {"wer": 0.0, "wer_norm": 0.0, "error": False, "rtf": 0.1, "duration_s": 2.0},
        {"wer": 0.1, "wer_norm": 0.05, "error": False, "rtf": 0.2, "duration_s": 2.0},
        {"wer": 1.0, "wer_norm": 1.0, "error": True, "rtf": 0.0, "duration_s": 2.0},
    ]
    summary = summarize_rows(rows)
    assert summary["n_samples"] == 3
    assert summary["n_errors"] == 1
    assert summary["error_rate"] == pytest.approx(1 / 3)
    # the failed request is excluded from the quality figures …
    assert summary["wer_mean"] == pytest.approx(0.05)
    assert summary["n_failures"] == 0
    # … but the row count still shows it
    assert summary["n_scored"] == 2
    assert summary["audio_s"] == pytest.approx(6.0)


def test_total_failures_counted_at_threshold():
    rows = [
        {"wer": FAILURE_WER, "error": False},
        {"wer": FAILURE_WER - 0.1, "error": False},
    ]
    assert summarize_rows(rows)["n_failures"] == 1


def test_category_breakdown_uses_normalized_value_when_present():
    rows = [
        {"category": "telefon", "wer": 0.5, "wer_norm": 0.1, "error": False},
        {"category": "telefon", "wer": 0.3, "wer_norm": 0.2, "error": False},
        {"category": "clean", "wer": 0.0, "wer_norm": 0.0, "error": False},
    ]
    breakdown = category_breakdown(rows)
    assert breakdown["telefon"]["n_samples"] == 2
    assert breakdown["telefon"]["wer_norm_mean"] == pytest.approx(0.15)
    assert breakdown["clean"]["wer_mean"] == 0.0


def test_coverage_detects_insertions():
    assert coverage_pct("eins zwei drei vier", "eins zwei drei vier fünf sechs") == pytest.approx(150.0)
    assert coverage_pct("", "text") is None


def test_cost_formula():
    # RTF 0.1 on a 0.24 USD/h GPU: 1000 min audio take 100 min -> 0.4 USD
    assert cost_per_1000_min(0.24, 0.1) == pytest.approx(0.4)
    assert cost_per_1000_min(None, 0.1) is None
