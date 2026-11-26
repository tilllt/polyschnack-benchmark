#!/usr/bin/env bash
# Download the pinned test-set audio and verify every file.
#
#   ./scripts/fetch_dataset.sh [target-dir]      (default: ./dataset)
#
# The reference texts (manifest.json) and the per-file checksums
# (SHA256SUMS) are part of this repository. Only the audio is downloaded:
# 47 MB, one tag, one file, one SHA256 — identical bytes for everyone.
#
# Override DATASET_URL / DATASET_SHA256 to use a mirror or your own build.
set -euo pipefail

TAG="${DATASET_TAG:-benchmark-set-v2}"
URL="${DATASET_URL:-https://raw.githubusercontent.com/tilllt/polyschnack-benchmark-data/${TAG}/${TAG}.zip}"
SHA="${DATASET_SHA256:-0a4353ef019409e47299c8a6c2a93a85400c5530d5fb410cc0a7a8ebea06d131}"
TARGET="${1:-dataset}"

if [ -f "${TARGET}/manifest.json" ] && [ -f "${TARGET}/SHA256SUMS" ]; then
  sums="${TARGET}/SHA256SUMS"
else
  echo "run this script from the repository root (dataset/manifest.json missing)" >&2
  exit 1
fi

if [ -d "${TARGET}/audio" ] && [ "$(ls -1 "${TARGET}/audio" | wc -l)" -gt 0 ]; then
  echo "audio already present in ${TARGET}/audio ($(ls -1 "${TARGET}/audio" | wc -l) files)"
  echo "verifying checksums…"
  ( cd "${TARGET}" && sha256sum -c --quiet SHA256SUMS ) && echo "all files match SHA256SUMS"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "downloading ${URL}"
curl -fsSL --retry 3 --retry-delay 2 -o "${tmp}/dataset.zip" "${URL}"

actual="$(sha256sum "${tmp}/dataset.zip" | cut -d' ' -f1)"
if [ "${actual}" != "${SHA}" ]; then
  echo "SHA256 mismatch for the archive" >&2
  echo "  expected ${SHA}" >&2
  echo "  actual   ${actual}" >&2
  exit 1
fi
echo "archive sha256 ok: ${actual}"

mkdir -p "${TARGET}/audio"
# python instead of unzip: no extra package needed, and selective extraction
# of audio/*.wav keeps manifest copies out of the audio directory
python3 - "$tmp/dataset.zip" "${TARGET}/audio" <<'PY'
import sys, zipfile, os
archive, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(archive) as zf:
    n = 0
    for name in zf.namelist():
        if name.startswith("audio/") and name.endswith(".wav"):
            with zf.open(name) as src, open(os.path.join(out, os.path.basename(name)), "wb") as dst:
                dst.write(src.read())
            n += 1
print(f"extracted {n} wav files")
PY

echo "verifying $(ls -1 "${TARGET}/audio" | wc -l) audio files against SHA256SUMS…"
( cd "${TARGET}" && sha256sum -c --quiet SHA256SUMS )
echo "ok: $(du -sh "${TARGET}/audio" | cut -f1) of audio"
echo
echo "next: polyschnack-bench list --dataset ${TARGET}"
