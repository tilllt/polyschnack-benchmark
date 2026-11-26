# PolySchnack Benchmark — German ASR, measured

A small, reproducible German speech-recognition benchmark: **207 samples, 20.3 minutes of
audio, 26 categories**, two axes (acoustic channel × speech content), one pinned test set,
and a harness that talks to any OpenAI-compatible transcription endpoint.

The point is not a leaderboard with a winner. It is a test set that behaves like German
speech in the wild (telephone, street noise, announcements, vinyl, accents, numbers, domain
vocabulary) plus a metric definition that is written down and testable, so that two systems
can be compared without arguing about normalization.

```
dataset (pinned, SHA256)  ->  polyschnack-bench run  ->  per-sample JSON  ->  summary + HTML
```

## Quick start

Two ways in. Both end with the same 207 files and the same archive hash.

**A — pip only (no clone):**

```bash
python -m venv .venv && source .venv/bin/activate
pip install git+https://github.com/tilllt/polyschnack-benchmark   # not on PyPI
polyschnack-bench fetch --dataset dataset   # manifest + checksums + 47 MB audio, verified
polyschnack-bench list --dataset dataset
```

**B — from the repository** (needed to change the harness or the test set):

```bash
git clone https://github.com/tilllt/polyschnack-benchmark.git
cd polyschnack-benchmark

uv venv .venv && source .venv/bin/activate
uv pip install -e '.[dev]'

./scripts/fetch_dataset.sh          # same download, shell version
polyschnack-bench list              # categories and sample counts
```

`fetch` verifies twice: the archive SHA256 pins *which* build you got, then every
single WAV is checked against `SHA256SUMS`. It writes `dataset/archive.sha256`, so
later runs record the archive identity without you repeating the hash.
Nothing is uploaded anywhere — the only network calls in the whole tool are the
dataset download and your own transcription endpoint.

Measure one system (here: a local whisper.cpp-style server on `/v1`):

```bash
cat > endpoints.json <<'JSON'
[{"label": "whisper-large-v3",
  "url": "http://localhost:8000/v1",
  "model": "whisper-1",
  "api_key_env": "OPENAI_API_KEY",
  "model_id": "whisper large-v3 (CTranslate2)",
  "runtime": "faster-whisper",
  "settings": "language=de, beam default"}]
JSON

export OPENAI_API_KEY=sk-...                       # omit for a keyless local server
polyschnack-bench run --dataset dataset --endpoints endpoints.json \
    --output-dir results/runs/$(date +%F) --gpu "RTX 4090" --price 0.34

polyschnack-bench aggregate --runs results/runs --output results
polyschnack-bench report    --runs results/runs --output results/report.html
open results/report.html
```

No model at hand? `./scripts/smoke_test.sh` runs the whole pipeline against a mock endpoint
(constant output, WER meaningless by construction) so you can check the plumbing first.

## What is measured

Per sample, on identical audio with identical references:

- **WER raw** — `jiwer.wer()` on the strings as returned: capitalisation and punctuation
  count as errors.
- **WER normalized** — lowercase, punctuation removed, whitespace collapsed. This is the
  value to compare: *"Bitte geben Sie mir Bescheid."* vs. *"bitte geben sie mir bescheid"* is
  **60 % raw** and **0 % normalized** — a formatting choice, not a recognition error.
- **median and p90** of the per-sample WER, plus **failures** (samples at WER ≥ 99.9 %,
  i.e. empty or garbage output). A system can keep a decent mean while failing a whole
  channel; the median/p90 split makes that visible.
- **corpus WER** — `sum(edits) / sum(reference words)`, the number open leaderboards publish.
  Requires stored hypotheses, so it only appears for runs that keep them.
- **RTF** — client-side latency / audio duration (includes queueing and network, so it is a
  deployment number, not a pure model number), and **USD per 1000 audio-minutes** =
  GPU hourly price × RTF × 16.67. Compute only, no engineering time.

Every number in `results/` is produced by `benchmark/metrics.py` — no value is typed by hand.

## Measured results

Full tables, provenance and caveats: **[results/summary.md](results/summary.md)** and
`results/report.html`. Same batch = same test-set build, same GPU class, same session.

207 samples, 1220.7 s audio, test set `benchmark-set-v2`, normalized WER, mean over samples:

- **parakeet-tdt-0.6b-v3 (ONNX)** — mean 10.07 %, median 0.00 %, p90 30.00 %, 14.1× realtime
- **parakeet-tdt-0.6b-v3 (CrispASR cpp, q8_0)** — mean 11.02 %, median 0.00 %, p90 36.36 %, 17.9× realtime
- **moonshine-base-de (q4_k)** — mean 19.03 %, median 8.33 %, p90 60.00 %, 13.7× realtime
- **qwen3-asr-0.6b (q8_0)** — mean 20.92 %, median 9.09 %, p90 63.64 %, 12.3× realtime
- **voxtral-mini-4b-realtime (q8_0)** — mean 21.54 %, median 10.00 %, p90 62.50 %, **0.5× realtime** (slower than realtime on the rental)
- **canary-1b-v2 (q4_k)** — mean 24.14 %, median 10.00 %, p90 83.33 %, 14.9× realtime
- **ark-asr-3b (q8_0)** — mean 88.75 %, 154/207 failures: the server returned malformed
  output in that build. Published for transparency, **not** a statement about model quality.
- whisper-large-v3 (faster-whisper), measured on the previous build of the test set — its own
  batch, 23.83 % mean / 7.69 % median / 22 failures. Not directly comparable to the batch above.

RTF was measured on a rented RTX 3060 (0.04–0.05 USD/h) and one RTX 3090; both are populated
with different backends, so use the median and the category table in the report rather than a
single mean. Mean WER is dominated by long-tail failures by design.

## Test set

- **207 samples / 1220.7 s**, 16 kHz mono WAV, uncompressed.
- **Real speakers** where it matters: 133 samples are Common Voice German clips (CC0);
  66 are synthetic (Piper TTS) for content categories where studio recordings are needed
  (medical, legal, numbers, code-switching); 4 are calibration sentences and 4 are excerpts
  from a published interview study for comparison with commercial tools.
- **Two axes** — channel (clean, telephone, noise, codec, transport, broadcast, reverb,
  vintage) × content (general, accent, youth, fast, numbers, domain vocabulary, code-switch,
  announcements). Channel categories are produced by degrading the *same* clean clips, so a
  channel result is not confounded by speaker or text. See
  [`benchmark/spec/taxonomy.json`](benchmark/spec/taxonomy.json).
- **Pinned**: `dataset/manifest.json` (references, category, axis) and `dataset/SHA256SUMS`
  (per-file hashes) are in this repository. Audio comes from one 47 MB archive — tag
  `benchmark-set-v2`, sha256 `0a4353ef019409e47299c8a6c2a93a85400c5530d5fb410cc0a7a8ebea06d131`.
  `polyschnack-bench fetch` (and `scripts/fetch_dataset.sh`) verify both levels and install
  the audio as `dataset/audio/<sample-id>.wav`, exactly the ids in the manifest.
- **Held-out**: a small set of own recordings is *not* published and never appears in
  results. If a system scores well here and collapses there, it is overfitted.

## Adding a system

1. Wrap the engine in an OpenAI-compatible server (`POST /v1/audio/transcriptions`,
   multipart `file`, returns `{"text": ...}`). whisper.cpp server, faster-whisper, vLLM,
   sherpa-onnx, CrispASR, LiteLLM — all of them do this.
2. Write one entry in `endpoints.json` (`label` = model name, plus `model_id`, `runtime`,
   `settings` for provenance).
3. `polyschnack-bench run` with `--gpu` and `--price` so the cost column means something, then
   `aggregate` + `report`.

A run is only comparable inside its batch: same dataset hash, same GPU class, same session.
The aggregator groups by dataset hash and refuses to average across batches.

## Repository layout

```
benchmark/
  client.py        OpenAI-compatible endpoint client (retries, health probe, timing)
  runner.py        run a system over the test set -> results/runs/<batch>/<label>.json
  metrics.py       normalization, WER/CER, median/p90, corpus WER, cost — the definitions
  aggregate.py     run files -> summary.json + summary.md (grouped by dataset hash)
  report.py        run files -> self-contained HTML report
  spec/taxonomy.json
  fetch.py         installs manifest + checksums + audio, verifies both levels
dataset/           manifest.json (references) + SHA256SUMS (audio hashes)
scripts/           fetch_dataset.sh, mock_asr_server.py, smoke_test.sh
results/           runs/ (measured), summary.md, summary.json, report.html
tests/             metric definitions + end-to-end pipeline against a mock server
```

## Known limitations

- **German only.** The taxonomy and references are German; the two English interview
  excerpts exist for a specific comparison.
- **20 minutes of audio.** Enough to separate 10 % from 20 % WER, not enough to resolve
  0.5 percentage points, and not enough per category (8–13 samples) for fine claims.
- **TTS is not a speaker.** Synthetic samples test vocabulary and channel handling, not
  human variability. Categories that are mostly TTS are marked by `quelle: "tts"` in the
  manifest.
- **Raw and normalized WER diverge a lot** for systems with or without a punctuation model
  (the same audio was 60 % vs. 0 % in the example above). Older run files in `results/runs/`
  contain only the normalized value, because that is what their harness computed — this is
  recorded in each file under `metric`.
- **RTF includes HTTP overhead** and one rental machine per run. Re-measure before quoting
  latency.
- **No commercial SaaS numbers** are included; adding them is possible through the same
  OpenAI-compatible interface.

## License

Code and test set: **MIT** (see `LICENSE`). Audio sources and their licenses:
see [`DATA.md`](DATA.md). If you use the test set in a publication, cite the archive hash and
the tag `benchmark-set-v2` so readers can check which audio you used.
