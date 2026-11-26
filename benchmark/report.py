"""Render a self-contained HTML report from run documents.

No CDN, no JavaScript framework, no external fonts: one file you can open
offline or commit next to the numbers.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .aggregate import group_by_dataset, load_run
from .metrics import category_breakdown, fmt_pct

CSS = """
:root { color-scheme: dark; --bg:#0d1117; --panel:#161b22; --line:#30363d;
        --fg:#e6edf3; --muted:#8b949e; --good:#2ea043; --warn:#d29922; --bad:#f85149; }
* { box-sizing:border-box; }
body { margin:0; padding:32px 20px; background:var(--bg); color:var(--fg);
       font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
main { max-width:1180px; margin:0 auto; }
h1 { font-size:26px; margin:0 0 4px; }
h2 { font-size:19px; margin:36px 0 8px; }
h3 { font-size:16px; margin:24px 0 6px; }
p.lead { color:var(--muted); margin:0 0 24px; max-width:70ch; }
table { width:100%; border-collapse:collapse; margin:12px 0; font-size:14px; }
th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase;
     letter-spacing:.04em; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
tr:hover td { background:#1b222b; }
code, .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; }
.muted { color:var(--muted); }
.win { color:var(--good); }
.bad { color:var(--bad); }
.warn { color:var(--warn); }
.note { background:var(--panel); border:1px solid var(--line); border-radius:8px;
        padding:12px 16px; margin:16px 0; color:var(--muted); font-size:13.5px; }
.bar { height:7px; border-radius:4px; background:var(--good); }
.bar.warn { background:var(--warn); }
.bar.bad { background:var(--bad); }
"""


def _bar(value: float | None, scale: float = 0.5) -> str:
    if value is None:
        return '<span class="muted">—</span>'
    width = max(1.0, min(100.0, value / scale * 100.0))
    cls = "bar" if value < 0.15 else ("bar warn" if value < 0.3 else "bar bad")
    return f'<div class="{cls}" style="width:{width:.1f}%"></div>'


def _num(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return '<span class="muted">—</span>'
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _verdict(wer_norm: float | None) -> str:
    if wer_norm is None:
        return ""
    if wer_norm < 0.10:
        return '<span class="win">usable</span>'
    if wer_norm < 0.20:
        return '<span class="warn">needs review</span>'
    return '<span class="bad">not usable as-is</span>'


def render(documents: list[dict[str, Any]]) -> str:
    groups = group_by_dataset(documents)
    out: list[str] = []
    out.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    out.append("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    out.append("<title>PolySchnack ASR benchmark</title>")
    out.append(f"<style>{CSS}</style></head><body><main>")
    out.append("<h1>German ASR benchmark</h1>")
    out.append(
        "<p class='lead'>Same audio, same references, same metric code for every "
        "system. WER is reported raw (jiwer default) and normalized "
        "(lowercase, punctuation removed) — the normalized value is the one to "
        "compare. Rows from different batches were measured on different dataset "
        "builds and must not be mixed.</p>"
    )

    for batch_index, (dataset_hash, docs) in enumerate(groups.items(), 1):
        dataset = docs[0].get("dataset") or {}
        out.append(f"<h2>Batch {batch_index}</h2>")
        out.append(
            "<p class='muted'>test set {ts} · {n} samples · {audio} s audio · "
            "dataset <span class='mono'>{sha}</span></p>".format(
                ts=html.escape(str(dataset.get("testset_version") or dataset.get("version") or "?")),
                n=dataset.get("n_samples", "?"),
                audio=f"{dataset.get('audio_s') or 0:.1f}",
                sha=html.escape(
                    str(
                        dataset.get("archive_sha256")
                        or dataset.get("manifest_sha256")
                        or dataset_hash
                    )[:16]
                ),
            )
        )
        out.append("<table><thead><tr><th>System</th><th>Model / runtime</th>"
                   "<th>GPU</th><th class='num'>WER mean</th>"
                   "<th class='num'>median</th><th class='num'>p90</th>"
                   "<th class='num'>raw WER</th><th>distribution</th>"
                   "<th class='num'>failures</th><th class='num'>RTF</th>"
                   "<th class='num'>USD/1000 min</th><th>verdict</th></tr></thead><tbody>")

        ordered = []
        for doc in docs:
            summary = doc["summary"]
            key = summary.get("wer_norm_mean")
            ordered.append((key if key is not None else summary.get("wer_mean"), doc))
        ordered.sort(key=lambda item: (item[0] is None, item[0] if item[0] is not None else 0.0))

        for _, doc in ordered:
            backend = doc.get("backend") or {}
            hardware = doc.get("hardware") or {}
            summary = doc["summary"]
            price = hardware.get("price_usd_h")
            rtf = summary.get("rtf_mean")
            cost = price * rtf * (1000 / 60) if price and rtf else None
            norm = summary.get("wer_norm_mean")
            main_mean = norm if norm is not None else summary.get("wer_mean")
            main_median = (
                summary.get("wer_norm_median") if norm is not None else summary.get("wer_median")
            )
            main_p90 = (
                summary.get("wer_norm_p90") if norm is not None else summary.get("wer_p90")
            )
            out.append(
                "<tr><td><strong>{label}</strong></td><td class='muted'>{model}"
                "{sep}{runtime}</td><td class='muted'>{gpu}</td>"
                "<td class='num'>{mean}</td><td class='num'>{median}</td>"
                "<td class='num'>{p90}</td><td class='num'>{raw}</td>"
                "<td>{bar}</td><td class='num'>{fail}</td><td class='num'>{rtf}</td>"
                "<td class='num'>{cost}</td><td>{verdict}</td></tr>".format(
                    label=html.escape(backend.get("label", "?")),
                    model=html.escape(backend.get("model_id") or ""),
                    sep=" · " if backend.get("runtime") else "",
                    runtime=html.escape(backend.get("runtime") or ""),
                    gpu=html.escape(hardware.get("gpu") or "?"),
                    mean=fmt_pct(main_mean),
                    median=fmt_pct(main_median),
                    p90=fmt_pct(main_p90),
                    raw=fmt_pct(summary.get("wer_mean")) if norm is not None else "—",
                    bar=_bar(main_mean),
                    fail=_num(summary.get("n_failures")),
                    rtf=_num(rtf, 3),
                    cost=_num(cost, 3),
                    verdict=_verdict(norm if norm is not None else main_mean),
                )
            )
        out.append("</tbody></table>")

        # per-category breakdown (only for runs that stored categories)
        cat_rows = [d for d in docs if any(r.get("category") for r in d["rows"])]
        if cat_rows:
            out.append("<h3>WER by category (raw mean)</h3>")
            out.append("<table><thead><tr><th>Category</th>")
            for doc in cat_rows:
                out.append(f"<th class='num'>{html.escape(doc['backend'].get('label','?'))}</th>")
            out.append("</tr></thead><tbody>")
            breakdowns = {
                doc["backend"].get("label", "?"): category_breakdown(doc["rows"])
                for doc in cat_rows
            }
            categories = sorted({c for b in breakdowns.values() for c in b})
            for category in categories:
                out.append(f"<tr><td class='mono'>{html.escape(category)}</td>")
                for label, breakdown in breakdowns.items():
                    entry = breakdown.get(category)
                    out.append(
                        "<td class='num'>{}</td>".format(
                            fmt_pct(entry["wer_mean"]) if entry else '<span class="muted">—</span>'
                        )
                    )
                out.append("</tr>")
            out.append("</tbody></table>")

        out.append("<h3>Provenance</h3><table><thead><tr><th>System</th><th>Settings</th>"
                   "<th>Endpoint host</th><th>Region</th><th class='num'>USD/h</th>"
                   "<th>Measured</th><th>Caveats</th></tr></thead><tbody>")
        for doc in docs:
            backend = doc.get("backend") or {}
            hardware = doc.get("hardware") or {}
            note = doc.get("notes") or ""
            if isinstance(note, list):
                note = " ".join(note)
            out.append(
                "<tr><td>{label}</td><td class='mono'>{settings}</td>"
                "<td class='mono'>{host}</td><td>{region}</td>"
                "<td class='num'>{price}</td><td class='mono'>{when}</td>"
                "<td class='muted'>{note}</td></tr>".format(
                    label=html.escape(backend.get("label", "?")),
                    settings=html.escape(backend.get("settings") or "—"),
                    host=html.escape(backend.get("endpoint_host") or "—"),
                    region=html.escape(hardware.get("region") or "—"),
                    price=_num(hardware.get("price_usd_h"), 4),
                    when=html.escape(str(doc.get("generated_at") or "?")),
                    note=html.escape(str(note) or "—"),
                )
            )
        out.append("</tbody></table>")

    out.append(
        "<div class='note'><strong>How to read this.</strong> WER is per-sample "
        "word error rate; <em>median</em> and <em>p90</em> come from the same "
        "samples. <em>failures</em> counts samples at WER ≥ 99.9 % (empty or "
        "garbage output) — a backend can keep a good mean while failing a whole "
        "channel. <em>RTF</em> is client-side latency / audio duration, so it "
        "contains queueing and network. <em>USD/1000 min</em> = hourly GPU price "
        "× RTF × 16.67 and only covers compute, not engineering.</div>"
    )
    out.append("</main></body></html>")
    return "".join(out)


def write_report(runs_dir: Path, output: Path) -> Path:
    documents = []
    for path in sorted(runs_dir.rglob("*.json")):
        if path.name in {"summary.json"}:
            continue
        try:
            documents.append(load_run(path))
        except (json.JSONDecodeError, OSError):
            continue
    if not documents:
        raise SystemExit(f"no run files under {runs_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(documents), encoding="utf-8")
    return output
