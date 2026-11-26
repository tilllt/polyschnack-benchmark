#!/usr/bin/env bash
# End-to-end smoke test without a model: mock server + 5 samples + aggregate.
#
#   ./scripts/smoke_test.sh            # needs ./dataset (scripts/fetch_dataset.sh)
#   DATASET=../data ./scripts/smoke_test.sh
#
# The WER values are meaningless (the mock returns a constant string); this
# only proves that upload, metrics, aggregation and the report work.
set -euo pipefail

PY="${PYTHON:-}"
if [ -z "${PY}" ]; then
  if [ -x .venv/bin/python ]; then PY=".venv/bin/python"; else PY="python3"; fi
fi

DATASET="${DATASET:-dataset}"
PORT="${PORT:-8765}"
WORK="$(mktemp -d)"
trap 'kill "${MOCK_PID:-0}" 2>/dev/null || true; rm -rf "$WORK"' EXIT

if [ ! -f "${DATASET}/manifest.json" ]; then
  echo "no dataset at ${DATASET} — run ./scripts/fetch_dataset.sh first" >&2
  exit 1
fi

"${PY}" scripts/mock_asr_server.py --port "${PORT}" >"${WORK}/mock.log" 2>&1 &
MOCK_PID=$!
sleep 1

cat >"${WORK}/endpoints.json" <<JSON
[{"label": "mock-asr", "url": "http://127.0.0.1:${PORT}/v1", "model": "mock",
  "model_id": "mock (constant output)", "runtime": "stdlib http.server",
  "settings": "returns 'das ist ein test' for every file"}]
JSON

"${PY}" -m benchmark run \
  --dataset "${DATASET}" \
  --endpoints "${WORK}/endpoints.json" \
  --output-dir "${WORK}/runs" \
  --limit 5 \
  --gpu "none (mock)"

"${PY}" -m benchmark aggregate --runs "${WORK}/runs" --output "${WORK}/summary"
"${PY}" -m benchmark report --runs "${WORK}/runs" --output "${WORK}/report.html"

test -s "${WORK}/summary/summary.md" || { echo "summary.md missing" >&2; exit 1; }
test -s "${WORK}/report.html" || { echo "report.html missing" >&2; exit 1; }

echo
echo "smoke test ok — summary:"
sed -n '1,20p' "${WORK}/summary/summary.md"
